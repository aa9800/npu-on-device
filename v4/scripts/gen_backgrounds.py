"""SDXL 로 '과채류가 없는' 냉장고 내부 배경을 생성한다.

실행(.venv-gen): python gen_backgrounds.py <개수> [시작번호]
결과: C:/fridge_project/v4/synth/backgrounds_raw/bg_XXXXX.jpg + prompts.jsonl
과채류가 섞여 나온 배경은 뒤에서 검출기로 걸러낸다(filter_backgrounds.py).
"""
import json
import random
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline

OUT = Path("C:/fridge_project/v4/synth/backgrounds_raw")
OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0

VIEWS = [
    "interior of an open home refrigerator, straight-on view of empty glass shelves",
    "close-up of an empty refrigerator shelf, slightly from above",
    "top-down view looking into a completely empty clear plastic refrigerator bottom drawer",
    "inside of an open fridge seen from above at an angle, empty wire shelves",
    "refrigerator door shelves, empty plastic bins, side view",
    "wide photo of an open refrigerator interior with clean white walls and shelves",
    "completely empty clean refrigerator bottom drawer pulled out, bare plastic, view from above",
    "inside a refrigerator, lower shelves and transparent drawers, nothing on the shelves",
    "kitchen countertop next to an open refrigerator, empty wooden surface, view from above",
    "a hand reaching into an open refrigerator with empty shelves, first-person view",
]
CLUTTER = [
    "", "", "",
    ", a few glass jars and bottles at the back",
    ", milk cartons and plastic food containers on one side",
    ", stacked sealed plastic containers and a water bottle",
    ", some condiment bottles and a carton of eggs",
    ", kimchi containers and side dish boxes",
    ", canned drinks and a butter dish",
]
LIGHT = [
    "bright cool white LED light", "dim warm yellow light", "soft daylight from the kitchen",
    "harsh overhead light with shadows", "slightly underexposed, low light",
    "bluish fridge light, slight condensation on the glass",
]
STYLE = [
    "realistic smartphone photo", "photo taken with a wide-angle webcam, slight noise",
    "raspberry pi camera photo, slightly soft focus", "realistic DSLR photo, sharp",
    "casual amateur photo, slight motion blur",
]
NEG = ("fruit, berries, raspberry, grapes, herbs, greens, vegetable, vegetables, produce, apple, banana, orange, lemon, tomato, carrot, broccoli, "
       "cucumber, eggplant, pepper, strawberry, mushroom, potato, onion, cabbage, lettuce, salad, "
       "illustration, cartoon, drawing, 3d render, text, watermark, logo, person face")
SIZES = [(1024, 768), (1024, 768), (1024, 1024), (768, 1024), (1152, 896)]


def main():
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16,
        variant="fp16", use_safetensors=True)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    log = (OUT / "prompts.jsonl").open("a", encoding="utf-8")
    for i in range(START, START + N):
        fn = OUT / f"bg_{i:05d}.jpg"
        if fn.exists():
            continue
        rng = random.Random(1000 + i)
        prompt = f"{rng.choice(VIEWS)}{rng.choice(CLUTTER)}, {rng.choice(LIGHT)}, {rng.choice(STYLE)}"
        w, h = rng.choice(SIZES)
        g = torch.Generator("cuda").manual_seed(1000 + i)
        img = pipe(prompt=prompt, negative_prompt=NEG, width=w, height=h,
                   num_inference_steps=24, guidance_scale=6.0, generator=g).images[0]
        img.save(fn, quality=93)
        log.write(json.dumps({"file": fn.name, "seed": 1000 + i, "prompt": prompt, "size": [w, h]}) + "\n")
        log.flush()
        if i % 20 == 0:
            print("bg", i, prompt, flush=True)
    print("BG_DONE", flush=True)


if __name__ == "__main__":
    main()
