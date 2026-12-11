# Fill a wine glass with RLHF

Companion example for the Mabyduck blog post **Online RLHF with live experiments**.

A single 140-line script ([`train.py`](train.py)) fine-tunes [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) with online Diffusion-DPO and live human pairwise ratings from [Mabyduck](https://mabyduck.com), teaching the model to generate `"a wine glass full to the brim"`.

![Same 8 seeds generated before (top row) and after 200 steps of online Diffusion-DPO (bottom row)](assets/before_after.jpg)
*Same 8 seeds (0–7) before training (top row) and after 200 online Diffusion-DPO steps (bottom row).*

## Results

From the November 23, 2026 human-rated run:

- **Runtime & volume:** 71 minutes on 8×A100 GPUs, 1,632 pairwise ratings from Mabyduck's crowd pool, 200 DPO steps.
- **Cost:** Under $100 total—about $50 for rater sessions (11 ten-minute sessions used; 13 of 24 reserved sessions refunded via `experiment.abort()`) and about $45 for 1.5 hours on an 8×A100 machine.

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

Because raters judge fullness alone, pushing training further eventually introduces style drift (darker backgrounds, fizzier wine, narrower glasses). `BETA = 1000` anchors the LoRA to the frozen base model, and checkpoints are saved every 20 steps so you can pick the best fill-to-style trade-off.

## Quickstart

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Set your Mabyduck credentials (`MABYDUCK_POOL` is not needed—the client picks your project's default crowd rater pool automatically):

   ```bash
   export MABYDUCK_API_KEY="your-api-key"
   export MABYDUCK_PROJECT="your-project-id"
   ```

3. Run online RLHF training (adjust `--nproc_per_node` to match your GPU count):

   ```bash
   torchrun --nproc_per_node 8 train.py
   ```

4. Render a before/after grid from any saved checkpoint:

   ```bash
   python sample.py run/step200
   ```

## How it works

[`train.py`](train.py) trains a rank-32 LoRA on `FLUX.2-klein-base-4B`, using the frozen base transformer as the DPO reference:

- Each round generates 4 images per GPU, shuffles all 6 pairwise combinations, and pushes them to raters via `experiment.push()`.
- As answers arrive via `experiment.poll()`, the script takes one Diffusion-DPO step per 8 new ratings, sampling batches of 32 from only the 128 most recent ratings (`REUSE = 4`) so updates stay on-policy.
- Checkpoints are saved every 20 steps under `run/`. After 200 steps (or 3 hours), `experiment.abort()` cancels and refunds any unused rater sessions.

## Mabyduck live experiments SDK

For full documentation of the Mabyduck live experiments client, experiment types, autoscaling, and API options, see [mabyduck/mabyduck-live](https://github.com/mabyduck/mabyduck-live).

## License

MIT. See [LICENSE](LICENSE).
