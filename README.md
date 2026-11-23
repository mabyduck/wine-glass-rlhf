# Online RLHF in one file: filling wine glasses with live human ratings

Ask an image model for "a wine glass full to the brim" and you usually get a glass about half
full. This repo fixes that with online RLHF: [Mabyduck](https://mabyduck.com) raters compare
pairs of images while [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
trains on their answers, so every new pair comes from the latest model.

RESULTS_IMAGE

`train.py` is the whole method, about 120 lines. Every GPU runs the same loop:

1. **Generate** 4 images of the prompt from the current model, keeping each image's latent.
2. **Ask raters**: rank 0 sends all 6 pairs of each group to Mabyduck, in random order:
   "Which wine glass is closer to being full to the brim?" Raters may call a tie.
3. **Train**: for each `BATCH / REUSE` new answers, take one
   [Diffusion-DPO](https://arxiv.org/abs/2311.12908) step on a batch of 32 answered pairs. The
   step lowers the model's denoising error on the chosen image, relative to the frozen base
   model, and raises it on the other.

Only a LoRA is trained, and the base model with the LoRA switched off is the DPO reference.

## Running it

You need a machine with 8 GPUs of at least 40 GB (we used one `a2-highgpu-8g` on Google Cloud,
8 A100s) and a Mabyduck project with live experiments turned on. Fewer GPUs work, but then
generation and training fall behind the raters, who rate faster than one GPU can draw.

```bash
pip install -r requirements.txt
export MABYDUCK_API_KEY=...   # from the project's settings in the app
export MABYDUCK_PROJECT=...   # the project id, from its URL in the app
export MABYDUCK_POOL=...      # a crowd rater pool, from GET /rater-pools/?scope=available
torchrun --nproc_per_node 8 train.py
```

The run takes about RUN_TIME. It saves a LoRA every 20 steps in `run/stepN`, next to every
image the raters saw. To compare a checkpoint with the base model on the same seeds:

```bash
python sample.py run/step200   # writes before_after.jpg
```

`mabyduck/` is Mabyduck's Python client (version 0.3.2), copied in unchanged.

## Cost

COST_TEXT

## The settings, and why

| Setting | Value | Why |
|---|---|---|
| Model | FLUX.2 Klein base 4B, 1024 px, 28 steps, guidance 4 | The undistilled model, which trains well with a LoRA |
| LoRA | rank 32 on every linear layer | Rank made no difference between 32 and 256 |
| Batch and learning rate | 32 pairs, AdamW at 4e-5, 5 warm-up steps, gradient clipping at 1 | Fast enough to keep up with the raters |
| DPO beta | 1000 | Lower values filled glasses faster but drifted into one look (mode collapse) |
| Noise levels | shift 3, skewed toward high noise | Shift 1 was worse |
| Reuse | each answer trained on about 4 times | Higher reuse drifted |
| Ties | trained as 0.5 | Keeps the many close calls informative |

These come from the earlier experiments this repo condenses. In those, longer runs with
the same settings drifted toward dark glasses on dark backgrounds after about 2,000 ratings,
so look at the checkpoints and keep the best.

## Results

RESULTS_TEXT
