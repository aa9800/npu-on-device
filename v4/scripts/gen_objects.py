"""SDXL 로 단색 배경 위의 '통째' 과채류 사진을 생성한다(오려내기 재료).

실행(.venv-gen): python gen_objects.py <클래스당 개수>
결과: C:/fridge_project/v4/synth/objects_raw/<class>/*.jpg + prompts.jsonl
"""
import json
import random
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline

OUT = Path("C:/fridge_project/v4/synth/objects_raw")
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 120

VAR = {
    "apple": ["red apple", "green granny smith apple", "red and yellow fuji apple", "small red apple with stem"],
    "banana": ["single yellow banana", "bunch of yellow bananas", "slightly green unripe banana",
               "ripe banana with brown spots", "bunch of green bananas"],
    "orange": ["orange fruit", "navel orange", "orange fruit with slightly rough peel"],
    "broccoli": ["broccoli head", "fresh broccoli crown with stalk"],
    "carrot": ["carrot", "washed carrot without leaves", "carrot with green tops", "thick short carrot"],
    "tomato": ["red tomato", "tomato with green stem", "roma tomato", "slightly unripe orange-red tomato"],
    "cucumber": ["cucumber", "long thin korean cucumber", "short bumpy pickling cucumber", "dark green cucumber"],
    "eggplant": ["long purple asian eggplant", "globe eggplant", "dark purple eggplant with green stem"],
    "bell_pepper": ["red bell pepper", "green bell pepper", "yellow bell pepper", "orange bell pepper"],
    "lemon": ["yellow lemon", "green lemon", "small yellow lemon"],
    "strawberry": ["strawberry with green leaves", "ripe red strawberry", "large strawberry"],
    "mushroom": ["white button mushroom", "brown cremini mushroom", "shiitake mushroom",
                 "king oyster mushroom", "portobello mushroom"],
    "potato": ["brown potato", "yellow potato", "red skinned potato", "potato with some dirt on the skin"],
    "onion": ["yellow onion with dry skin", "red onion", "white onion", "brown onion"],
    "cabbage": ["round green cabbage head", "green cabbage with outer leaves", "pale green cabbage"],
}
VIEW = ["viewed from the side", "three-quarter view", "viewed from a slightly high angle", "front view"]
BG = ["plain light gray background", "plain white background", "plain pale blue background",
      "plain beige background"]
LIGHT = ["soft even lighting", "cool white lighting", "warm indoor lighting", "slightly dim lighting"]
NEG = ("pattern, repeated, many, pile, collage, wallpaper, extreme close-up, macro, refrigerator, kitchen, table edge, cut, sliced, half, peeled, cooked, dish, plate, bowl, basket, knife, hand, multiple different foods, "
       "illustration, cartoon, drawing, 3d render, text, watermark, logo, cropped, out of frame")


def main():
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16,
        variant="fp16", use_safetensors=True)
    pipe.to('cuda')  # 단독 실행 전제(다른 GPU 작업과 겹치면 VRAM 초과로 극단적으로 느려짐)
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log = (OUT / "prompts.jsonl").open("a", encoding="utf-8")
    # 클래스를 번갈아 생성해서 중간에 멈춰도 고르게 남도록 한다
    for i in range(PER):
        for ci, (cls, vs) in enumerate(VAR.items()):
            d = OUT / cls; d.mkdir(exist_ok=True)
            fn = d / f"{cls}_{i:04d}.jpg"
            if fn.exists():
                continue
            seed = 700000 + ci * 10000 + i
            rng = random.Random(seed)
            prompt = (f"a photo of one whole raw {rng.choice(vs)}, isolated, {rng.choice(VIEW)}, centered, entire object visible "
                      f"with empty space around it, "
                      f"{rng.choice(BG)}, {rng.choice(LIGHT)}, realistic photograph, sharp focus")
            g = torch.Generator("cuda").manual_seed(seed)
            img = pipe(prompt=prompt, negative_prompt=NEG, width=768, height=768,
                       num_inference_steps=22, guidance_scale=6.5, generator=g).images[0]
            img.save(fn, quality=93)
            log.write(json.dumps({"file": f"{cls}/{fn.name}", "seed": seed, "prompt": prompt}) + "\n")
            log.flush()
        if i % 5 == 0:
            print("obj round", i, flush=True)
    print("OBJ_DONE", flush=True)


if __name__ == "__main__":
    main()
