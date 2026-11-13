"""SDXL 로 '위에서 내려다본, 손에 든 과채류 한 개' 장면을 생성한다.

카메라가 냉장고 위쪽에 붙어 아래를 본다는 사용 조건(2026-11-11 사용자 설명)에 맞춘 시점.
실행(.venv-gen, GPU 단독): python gen_handheld_top.py <클래스당 개수> [시작번호]
결과: C:/fridge_project/v5/synth/handheld_raw_top/<class>/*.jpg + prompts.jsonl
"""
import json
import random
import sys
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline

from gen_handheld import LIGHT, NEG, VAR

OUT = Path("C:/fridge_project/v5/synth/handheld_raw_top")
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 100
START = int(sys.argv[2]) if len(sys.argv) > 2 else 0

SCENE = [
    "overhead top-down view of a hand holding one {v} above a refrigerator shelf",
    "bird's-eye view looking straight down at a hand placing one {v} into an open fridge drawer",
    "view from a camera mounted on the ceiling of a refrigerator looking straight down, a hand carrying one {v} passes below",
    "looking straight down from above at an arm reaching into a refrigerator with one {v} in the hand",
    "top-down view of a hand holding one {v} over a kitchen floor in front of an open fridge",
    "overhead shot of one {v} resting on a glass refrigerator shelf, seen from directly above",
    "top view of a hand holding one {v} wrapped in a clear plastic bag, refrigerator shelf below",
    "high-angle downward view of a hand quickly moving one {v} into a fridge",
    "overhead view of two hands putting one {v} into a refrigerator vegetable bin",
    "top-down view of a hand gripping one {v}, tiled kitchen floor far below, edge of a fridge shelf visible",
]
LOOK = [
    "realistic smartphone photo", "wide-angle webcam frame, slight noise", "raspberry pi camera frame, soft focus",
    "fisheye security camera frame", "video frame with motion blur on the hand", "slightly blurry video still",
    "realistic photo, sharp focus",
]
NEG2 = NEG + ", side view, eye-level view, purple light, neon"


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
            fn = d / f"{cls}_t{i:04d}.jpg"
            if fn.exists():
                continue
            seed = 1300000 + ci * 10000 + i
            rng = random.Random(seed)
            prompt = f"{rng.choice(SCENE).format(v=rng.choice(vs))}, {rng.choice(LIGHT)}, {rng.choice(LOOK)}"
            w, h = rng.choice([(768, 640), (704, 704), (640, 768)])
            g = torch.Generator("cuda").manual_seed(seed)
            img = pipe(prompt=prompt, negative_prompt=NEG2, width=w, height=h,
                       num_inference_steps=18, guidance_scale=6.0, generator=g).images[0]
            img.save(fn, quality=92)
            log.write(json.dumps({"file": f"{cls}/{fn.name}", "seed": seed, "prompt": prompt}) + "\n")
            log.flush()
        if i % 5 == 0:
            print("top round", i, flush=True)
    print("HANDHELD_TOP_DONE", flush=True)


if __name__ == "__main__":
    main()
