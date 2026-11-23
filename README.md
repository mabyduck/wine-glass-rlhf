# Online RLHF in one file: filling wine glasses with live human ratings

Ask an image model for "a wine glass full to the brim" and you usually get a glass about half
full. This repo fixes that with online RLHF: [Mabyduck](https://mabyduck.com) raters compare
pairs of images while [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
trains on their answers, so every new pair comes from the latest model.

![The same 8 seeds before training (top) and after 200 steps on 1,632 human ratings (bottom)](assets/before_after.jpg)

*The same 8 seeds before training (top) and after 200 steps on 1,632 human ratings (bottom).*

`train.py` is the whole method, in 140 lines. Every GPU runs the same loop:

1. **Generate** 4 images of the prompt from the current model, keeping each image's latent.
2. **Ask raters**: one GPU sends all 6 pairs of each group to Mabyduck, in random order:
   "Which wine glass is closer to being full to the brim?" Raters may call a tie. Mabyduck
   gives each rater the newest pair, so raters always see the latest model.
3. **Train**: for every 8 new answers, take one [Diffusion-DPO](https://arxiv.org/abs/2311.12908)
   step on 32 pairs drawn from the 128 latest answers. The step lowers the model's denoising
   error on the chosen image, relative to the frozen base model, and raises it on the other.

Only a LoRA is trained. The base model, with the LoRA switched off, is the DPO reference.

## Running it

You need a machine with 8 GPUs of at least 40 GB, and a Mabyduck project with live
experiments turned on. We used one `a2-highgpu-8g` on Google Cloud (8 A100s). Fewer GPUs work,
but then generation and training fall behind the raters, who answer a pair every few seconds.

```bash
pip install -r requirements.txt
export MABYDUCK_API_KEY=...   # from the project's settings in the app
export MABYDUCK_PROJECT=...   # the project id, from its URL in the app
export MABYDUCK_POOL=...      # a crowd rater pool, from GET /rater-pools/?scope=available
torchrun --nproc_per_node 8 train.py
```

The run stops after 200 steps, or after 3 hours if the raters run out first, and then aborts
the experiment, which refunds the sessions no rater has started. It saves a LoRA every 20
steps in `run/stepN`, and next to them every image the raters saw. To compare a checkpoint
with the base model on the same seeds:

```bash
python sample.py run/step200   # writes before_after.jpg
```

`mabyduck/` is Mabyduck's Python client, version 0.3.2, copied in unchanged.

## Results

We ran `train.py` as it is here on 23 November 2026. Raters from Mabyduck's crowd pool
answered 1,632 pairs in 71 minutes, and the run reached 200 steps.

To measure fullness, the base model and each checkpoint drew the same 64 held-out seeds at the
same settings, and Gemini 3.7 Flash scored each image's fill level from 0 to 100%. This is the
scorer of the experiments this repo condenses, where it agreed with individual human raters
about as often as they agreed with each other.

| Model | Ratings used | Mean fill | At the brim |
|---|---|---|---|
| Base | 0 | 50% | 0% |
| Step 40 | 344 | 73% | 0% |
| Step 80 | 672 | 80% | 2% |
| Step 120 | 1,008 | 92% | 39% |
| Step 160 | 1,361 | 97% | 100% |
| Step 200 | 1,632 | 98% | 100% |

![The same 8 held-out seeds from the base model and at steps 80, 120 and 200](assets/progress.jpg)

*The same 8 held-out seeds from the base model (top) and at steps 80, 120 and 200.*

Fuller isn't the only change. The images also drift in style: darker or fizzier wine, plainer
backgrounds. In earlier experiments with the same settings, one run drifted to dark glasses on
dark backgrounds after about 750 ratings, and another briefly collapsed to empty glasses after
about 2,000. So look at the checkpoints and keep the best one.

## Cost

Our run cost about €45 of rater sessions (11 ten-minute sessions at €4.06; the other 13 were
refunded) and about 1.5 hours of the 8-GPU machine, about $45 at Google Cloud's on-demand price.

## The settings, and why

| Setting | Value | Why |
|---|---|---|
| Model | FLUX.2 Klein base 4B, 1024 px, 28 steps, guidance 4 | The undistilled model, which trains well with a LoRA |
| LoRA | rank 32 on every linear layer | Rank made no difference between 32 and 256 |
| Batch and learning rate | 32 pairs, AdamW at 4e-5, 5 warm-up steps, gradient clipping at 1 | Fast enough to keep up with the raters |
| DPO beta | 1000 | Lower values filled glasses faster but collapsed to one look |
| Noise levels | shift 3, skewed toward high noise | Shift 1 was worse |
| Reuse | each answer trained on about 4 times | Low reuse of fresh answers guards against drift |
| Ties | trained as 0.5 | Many pairs are close calls |
| Raters | 24 ten-minute sessions, 2 at a time | About as fast as 8 GPUs can train |
