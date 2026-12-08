# Fill a wine glass with RLHF

Companion example for the Mabyduck blog post **Online RLHF with live experiments**.

A single 140-line script ([`train.py`](train.py)) fine-tunes [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) with online Diffusion-DPO and live human pairwise ratings from [Mabyduck](https://mabyduck.com), teaching the model to generate `"a wine glass full to the brim"`.

![Same 8 seeds generated before (top row) and after 200 steps of online Diffusion-DPO (bottom row)](assets/before_after.jpg)
*Same 8 seeds (0–7) before training (top row) and after 200 online Diffusion-DPO steps (bottom row).*

## Results

From the November 23, 2026 human-rated run:

- **Runtime & volume:** 71 minutes on 8×A100 GPUs, 1,632 pairwise ratings from Mabyduck's crowd pool, 200 DPO steps.
- **Cost:** Under $100 total — about $50 for rater sessions (11 ten-minute sessions used; 13 of 24 reserved sessions refunded via `experiment.abort()`) and about $45 for 1.5 hours on an 8×A100 machine.

Across 64 held-out seeds (scored 0–100% fill with Gemini 3.7 Flash), the base model tops out at 80% fill with most samples between 40% and 60%:

| Model | Ratings used | Mean fill |
|---|---:|---:|
| Base | 0 | 50% |
| Step 40 | 344 | 73% |
| Step 80 | 672 | 80% |
| Step 120 | 1,008 | 92% |
| Step 160 | 1,361 | 97% |
| Step 200 | 1,632 | 98% |

![Progression of 8 held-out seeds across training checkpoints from base model to step 200](assets/progress.jpg)
*Progression across training checkpoints on 8 held-out seeds (top to bottom: base model through step 200).*

**Style drift & checkpoint selection:** Because raters are instructed to judge fullness alone (not aesthetics), pushing training further eventually introduces style drift — darker backgrounds, sparkling textures, and slight shifts in glass shape. `BETA = 1000` in [`train.py`](train.py) anchors the policy to the frozen base model, and checkpoints are saved every 20 steps (`run/step20` … `run/step200`, plus `run/final`) so you can pick the best fill-to-style trade-off rather than blindly taking the last step.

## Repository layout

- [`train.py`](train.py) — 140-line multi-GPU online Diffusion-DPO training script.
- [`sample.py`](sample.py) — renders seeds `0..7` with the base model and a saved LoRA checkpoint into `before_after.jpg`.
- [`mabyduck/`](mabyduck/) — vendored Mabyduck live experiments client.
- [`requirements.txt`](requirements.txt) — Python dependencies.
- `assets/` — sample grids from the November 23, 2026 run (`before_after.jpg`, `progress.jpg`).

## Quickstart

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Mabyduck credentials:**

   ```bash
   export MABYDUCK_API_KEY="your-api-key"
   export MABYDUCK_PROJECT="your-project-id"
   ```

   Only `MABYDUCK_API_KEY` and `MABYDUCK_PROJECT` are required. `MABYDUCK_POOL` is not needed — `mabyduck.Client().launch_live_experiment()` automatically selects your project's default crowd rater pool.

3. **Run online RLHF training:**

   ```bash
   torchrun --nproc_per_node 8 train.py
   ```

   Adjust `--nproc_per_node` to match your GPU count. Images, latents, and LoRA checkpoints (`run/step20`, `run/step40`, …, `run/final`) are written to `run/`.

4. **Render before/after samples:**

   ```bash
   python sample.py run/step200
   ```

   This generates seeds `0..7` with the base model (top row) and the given LoRA adapter (bottom row), saving the 8×2 comparison grid to `before_after.jpg`.

## How the training loop works

[`train.py`](train.py) runs a single synchronous loop across all GPUs via PyTorch DDP (`nccl`), with rank 0 coordinating Mabyduck I/O:

1. **Setup & LoRA:** Loads `black-forest-labs/FLUX.2-klein-base-4B` in `bfloat16`, encodes `PROMPT = 'a wine glass full to the brim'` (and `''` for CFG) once, and drops `pipe.text_encoder` to free VRAM. The base transformer is frozen and a rank-32 LoRA (`r=32`, `lora_alpha=32`, `target_modules='all-linear'`, `init_lora_weights='gaussian'`) is trained in `float32` with gradient checkpointing, AdamW (`lr=4e-5`), a 5-step linear warmup, and gradient norm clipping (`1.0`).
2. **Generate & push pairs:** On each round, every GPU generates 4 images (`1024×1024`, 28 inference steps, `guidance_scale=4`) and saves both the PNG and final latent under `run/`. Rank 0 gathers all image names, forms all 6 pairwise combinations per 4-image group, randomizes left/right presentation order, and pushes them as `mabyduck.Slate` objects via `experiment.push()`.
3. **Poll ratings & schedule steps:** Rank 0 polls completed ratings with `experiment.poll()`, mapping each pair to `q = 1` (left wins), `q = 0` (right wins), or `q = 0.5` (tie). Once at least `BATCH = 32` answers are collected, it schedules one DPO step for every `BATCH / REUSE` (8) new answers (`REUSE = 4`), sampling each batch of 32 pairs from the most recent `BATCH * REUSE` (128) answers to stay on-policy.
4. **Diffusion-DPO update:** Rank 0 broadcasts the batch plan to all ranks. Each GPU computes `dpo_loss()` on its shard (`batch[rank::world]`): paired images share the same noise draw and timestep `sigma = 3 * u / (1 + 2 * u)`, and `model.disable_adapters()` evaluates the frozen base transformer as the DPO reference without keeping a second model in memory. Gradients are all-reduced across GPUs before each optimizer step.
5. **Checkpointing & refund:** Rank 0 saves a LoRA checkpoint every 20 steps and `run/final` on exit. Training stops after `STEPS = 200` or `HOURS = 3`, then calls `experiment.abort()` so Mabyduck refunds any of the 24 reserved 10-minute rater sessions (`concurrent_raters=2`) that no rater has started.

## Mabyduck live experiments SDK

For full documentation of the Mabyduck live experiments client, experiment types, autoscaling, and API options, see [mabyduck/mabyduck-live](https://github.com/mabyduck/mabyduck-live).
