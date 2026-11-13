"""SDXL 로 '손에 든 과채류 한 개를 냉장고에 넣는 순간' 장면을 생성한다.

실행(.venv-gen, GPU 단독): python gen_handheld.py <클래스당 개수> [시작번호]
결과: C:/fridge_project/v5/synth/handheld_raw/<class>/*.jpg + prompts.jsonl
클래스는 프롬프트로 정해지고, 상자는 label_handheld.py 에서 텍스트 조건 검출기(OWLv2)로 찾는다.
"""
import json
import random
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline

OUT = Path("C:/fridge_project/v5/synth/handheld_raw")
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 150
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0

VAR = {
    "apple": ["red apple", "green apple", "red and yellow fuji apple"],
    "banana": ["yellow banana", "bunch of yellow bananas", "slightly green banana"],
    "orange": ["orange fruit", "navel orange"],
    "broccoli": ["head of broccoli", "broccoli crown"],
    "carrot": ["carrot", "washed carrot", "carrot with green tops"],
    "tomato": ["red tomato", "tomato with green stem"],
    "cucumber": ["cucumber", "long thin korean cucumber", "dark green cucumber"],
    "eggplant": ["long purple asian eggplant", "dark purple eggplant", "glossy purple globe eggplant"],
    "bell_pepper": ["red bell pepper", "green bell pepper", "yellow bell pepper", "orange bell pepper"],
    "lemon": ["yellow lemon", "green lemon"],
    "strawberry": ["large red strawberry", "strawberry with green leaves"],
    "mushroom": ["white button mushroom", "brown shiitake mushroom", "king oyster mushroom"],
    "potato": ["brown potato", "yellow potato", "red skinned potato"],
    "onion": ["yellow onion with dry skin", "red onion", "white onion"],
    "cabbage": ["round green cabbage", "head of green cabbage"],
}
SCENE = [
    "a hand holding one {v} in front of an open refrigerator",
    "a hand placing one {v} onto a refrigerator shelf",
    "a person's hand reaching into a fridge holding a single {v}",
    "view from inside a refrigerator of a hand bringing in one {v}",
    "top-down view from the fridge ceiling of a hand putting one {v} on a glass shelf",
    "a hand taking one {v} out of a refrigerator",
    "a hand holding one {v} wrapped in a clear plastic bag in front of an open fridge",
    "one {v} lying alone on an otherwise empty refrigerator shelf",
    "a hand holding one {v} in a kitchen, open refrigerator in the background",
    "a single {v} in a hand moving quickly past the camera in front of a fridge",
]
LOOK = [
    "realistic smartphone photo", "wide-angle webcam frame, slight noise", "raspberry pi camera frame, soft focus",
    "security camera style frame", "video frame with motion blur on the hand", "slightly blurry video still",
    "realistic photo, sharp focus",
]
LIGHT = ["cool white fridge light", "warm kitchen light", "dim light, slightly underexposed", "bright even light"]
NEG = ("many fruits, pile of vegetables, assorted produce, basket, bowl of fruit, sliced, cut in half, cooked, "
       "illustration, cartoon, comic, line art, sketch, painting, drawing, 3d render, text, watermark, logo, deformed hand, extra fingers")


def main():
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    pipe.to("cuda")
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log = (OUT / "prompts.jsonl").open("a", encoding="utf-8")
    for i in range(START, START + PER):
        for ci, (cls, vs) in enumerate(VAR.items()):
            d = OUT / cls; d.mkdir(exist_ok=True)
            fn = d / f"{cls}_{i:04d}.jpg"
            if fn.exists():
                continue
            seed = 900000 + ci * 10000 + i
            rng = random.Random(seed)
            prompt = f"{rng.choice(SCENE).format(v=rng.choice(vs))}, {rng.choice(LIGHT)}, {rng.choice(LOOK)}"
            w, h = rng.choice([(768, 640), (704, 704), (640, 768)])
            g = torch.Generator("cuda").manual_seed(seed)
            img = pipe(prompt=prompt, negative_prompt=NEG, width=w, height=h,
                       num_inference_steps=18, guidance_scale=6.0, generator=g).images[0]
            img.save(fn, quality=92)
            log.write(json.dumps({"file": f"{cls}/{fn.name}", "seed": seed, "prompt": prompt}) + "\n")
            log.flush()
        if i % 5 == 0:
            print("handheld round", i, flush=True)
    print("HANDHELD_DONE", flush=True)


if __name__ == "__main__":
    main()
