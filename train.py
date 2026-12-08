"""Online RLHF: teach FLUX.2 Klein to fill wine glasses to the brim, with live human ratings.

Every GPU runs the same loop: draw 4 images from the current model, send all 6 pairs to
Mabyduck raters, and take Diffusion-DPO steps on the answers that have come back.

    torchrun --nproc_per_node 8 train.py
"""
import itertools, os, random, time
import torch, torch.distributed as dist, torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from peft import LoraConfig
import mabyduck

PROMPT = 'a wine glass full to the brim'
STEPS = 200    # training steps; each uses 32 pairs
BATCH = 32     # rated pairs per step
REUSE = 4      # each answer is trained on about 4 times
BETA = 1000    # DPO strength: higher keeps the model closer to the base model
HOURS = 3      # stop after this long, even if the raters run out before STEPS

dist.init_process_group('nccl')
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
os.makedirs('run', exist_ok=True)

# Load the model and encode the prompt once.
pipe = Flux2KleinPipeline.from_pretrained('black-forest-labs/FLUX.2-klein-base-4B',
                                          dtype=torch.bfloat16).to('cuda')
pipe.set_progress_bar_config(disable=True)
with torch.no_grad():
    text, text_ids = pipe.encode_prompt(PROMPT)
    empty, _ = pipe.encode_prompt('')
pipe.text_encoder = None  # free its memory for training
_, image_ids = pipe.prepare_latents(1, 32, 1024, 1024, torch.bfloat16, 'cuda', None)

# Add a LoRA to the transformer: the only weights we train. Every GPU starts from the same one.
model = pipe.transformer
model.requires_grad_(False)
torch.manual_seed(0)
model.add_adapter(LoraConfig(r=32, lora_alpha=32, target_modules='all-linear',
                             init_lora_weights='gaussian'))
params = [p for p in model.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()
model.enable_gradient_checkpointing()
opt = torch.optim.AdamW(params, lr=4e-5)
warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1, (step + 1) / 5))
torch.manual_seed(rank)  # from here on, each GPU draws different images and noise


def generate_pairs(round_idx):
    """Draws 4 images per GPU, saves each PNG and latent, and returns shuffled image path pairs."""
    names = [f'{round_idx}-{rank}-{k}' for k in range(4)]
    latents = {}
    images = pipe(prompt_embeds=text, negative_prompt_embeds=empty, guidance_scale=4,
                  num_images_per_prompt=len(names), height=1024, width=1024,
                  num_inference_steps=28,
                  callback_on_step_end=lambda pipe, i, t, kw: latents.update(kw) or {}).images
    for name, image, latent in zip(names, images, latents['latents']):
        image.save(f'run/{name}.png')
        torch.save(latent.cpu(), f'run/{name}.pt')
    groups = [None] * world
    dist.all_gather_object(groups, names)
    return [random.sample([f'run/{a}.png', f'run/{b}.png'], 2)
            for group in groups for a, b in itertools.combinations(group, 2)]


def dpo_loss(batch):
    """Diffusion-DPO: lower denoising error than the base model on the chosen image, higher
    on the other one. Each item in `batch` is an answer dict from `experiment.poll()`."""
    pairs = []
    for answer in batch:
        (a, score_a), (b, score_b) = [(r['condition'], r['score']) for r in answer['ratings']]
        pairs.append((a, b, (score_a > score_b) + (score_a == score_b) / 2))
    n = len(pairs)
    x0 = torch.stack([torch.load(f'run/{name}.pt') for a, b, q in pairs for name in (a, b)]).cuda()
    noise = torch.randn_like(x0[::2]).repeat_interleave(2, 0)  # a and b share noise and level
    u = torch.rand(n, device='cuda').repeat_interleave(2)
    sigma = 3 * u / (1 + 2 * u)  # noise levels, skewed toward high noise
    s = sigma[:, None, None]
    xt, target = (1 - s) * x0 + s * noise, noise - x0

    def error():
        v = model(hidden_states=xt, timestep=sigma, guidance=None,
                  encoder_hidden_states=text.expand(2 * n, -1, -1),
                  txt_ids=text_ids.expand(2 * n, -1, -1), img_ids=image_ids.expand(2 * n, -1, -1),
                  return_dict=False)[0]
        return (v.float() - target.float()).square().mean((1, 2)).view(n, 2)

    with torch.autocast('cuda', torch.bfloat16):
        model.disable_adapters()  # the base model is the reference
        with torch.no_grad():
            reference = error()
        model.enable_adapters()
        gain = error() - reference
    logit = -BETA / 2 * (gain[:, 0] - gain[:, 1])
    q = torch.tensor([q for a, b, q in pairs], device='cuda')
    return F.binary_cross_entropy_with_logits(logit, q, reduction='sum') / BATCH


if rank == 0:  # rank 0 talks to Mabyduck
    client = mabyduck.Client()
    experiment = client.launch_live_experiment(
        'pairwise_image', name='Wine glass RLHF',
        title='Which wine glass is fuller?',
        question='Which wine glass is closer to being full to the brim?',
        introduction='Choose the wine glass whose liquid level is closer to the top rim. Judge '
                     'fullness, not which image looks prettier or more realistic. If the glasses '
                     'look equally full, or you cannot tell which is fuller, choose the tie.',
        config={'mode': 'side-by-side', 'scaleToFit': True, 'allowTie': True},
        sessions=24, concurrent_raters=2)  # 10-minute sessions, 2 raters at a time
    answers, deadline = [], time.time() + HOURS * 3600

step, n, stop = 0, 0, False
while not stop:
    pairs = generate_pairs(n)
    n += 1
    plan = [None]
    if rank == 0:
        for a, b in pairs:
            experiment.push(mabyduck.Slate(a, b))
        answers.extend(experiment.poll())
        # Step once per BATCH / REUSE new answers, on pairs drawn from the most recent ones.
        steps = min(STEPS, len(answers) * REUSE // BATCH if len(answers) >= BATCH else 0) - step
        stop = step + steps >= STEPS or time.time() > deadline
        plan = [([random.sample(answers[-BATCH * REUSE:], BATCH) for _ in range(steps)], stop)]
    dist.broadcast_object_list(plan)  # every GPU takes the same steps
    batches, stop = plan[0]
    for batch in batches:
        dpo_loss(batch[rank::world]).backward()
        for p in params:
            dist.all_reduce(p.grad)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        warmup.step()
        opt.zero_grad()
        step += 1
        if rank == 0 and step % 20 == 0:
            model.save_lora_adapter(f'run/step{step}')
            print(f'step {step}: {len(answers)} answers', flush=True)

if rank == 0:
    model.save_lora_adapter('run/final')
    experiment.abort()  # Mabyduck refunds the sessions no rater has started
dist.destroy_process_group()
