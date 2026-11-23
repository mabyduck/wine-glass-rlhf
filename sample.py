"""Draws the same 8 seeds before and after training, into before_after.jpg (top row: before).

    python sample.py run/step200
"""
import sys
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

pipe = Flux2KleinPipeline.from_pretrained('black-forest-labs/FLUX.2-klein-base-4B',
                                          dtype=torch.bfloat16).to('cuda')


def draw():
    return [pipe(prompt='a wine glass full to the brim', height=1024, width=1024, guidance_scale=4,
                 num_inference_steps=28, generator=torch.Generator('cuda').manual_seed(seed)
                 ).images[0] for seed in range(8)]


before = draw()
pipe.transformer.load_lora_adapter(sys.argv[1], prefix=None, use_safetensors=True)
after = draw()
grid = Image.new('RGB', (8 * 256, 2 * 256))
for i, image in enumerate(before + after):
    grid.paste(image.resize((256, 256)), (i % 8 * 256, i // 8 * 256))
grid.save('before_after.jpg')
