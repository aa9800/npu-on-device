"""CLIP 제로샷으로 오려내기 품질을 걸러낸다.

실행(.venv-gen): python clip_filter.py <cutouts 폴더 이름>
유지 조건: (1) 15종 중 CLIP 1순위가 라벨과 같거나 라벨 확률>=0.30
           (2) '통째' 문구 확률이 '조각/요리/일부' 문구 확률보다 높음
결과: synth/<폴더>/keep.json  {class: [파일...]} + 통계
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

SY = Path("C:/fridge_project/v4/synth")
NAMES = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
         "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
TXT = {"bell_pepper": "bell pepper", "lemon": "lemon or lime", "banana": "banana or bunch of bananas"}


def load(p):
    im = Image.open(p).convert("RGBA")
    s = 200 / max(im.size)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
    bg = Image.new("RGBA", (224, 224), (200, 200, 200, 255))
    bg.alpha_composite(im, ((224 - im.width) // 2, (224 - im.height) // 2))
    return bg.convert("RGB")


def feat(o):
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def main():
    folder = SY / sys.argv[1]
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").cuda().half().eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    cls_prompts = [f"a photo of a {TXT.get(n, n)}" for n in NAMES]
    keep, stats = {}, {}
    for ci, n in enumerate(NAMES):
        files = sorted((folder / n).glob("*.png"))
        if not files:
            continue
        t = TXT.get(n, n)
        q_prompts = [f"a photo of a whole raw {t}", f"a photo of whole raw {t}s",
                     f"a slice or small piece of {t}", f"cooked food containing {t}",
                     "a blurry unrecognizable fragment"]
        tk = proc(text=cls_prompts + q_prompts, return_tensors="pt", padding=True).to("cuda")
        tf = feat(model.get_text_features(**tk))
        tf = tf / tf.norm(dim=-1, keepdim=True)
        k = []
        for i in range(0, len(files), 64):
            chunk = files[i:i + 64]
            px = proc(images=[load(f) for f in chunk], return_tensors="pt")["pixel_values"].cuda().half()
            f = feat(model.get_image_features(pixel_values=px))
            f = f / f.norm(dim=-1, keepdim=True)
            sim = 100 * f @ tf.T
            pc = sim[:, :15].float().softmax(-1).cpu().numpy()
            pq = sim[:, 15:].float().softmax(-1).cpu().numpy()
            for fn, a, b in zip(chunk, pc, pq):
                ok_cls = (int(a.argmax()) == ci) or a[ci] >= 0.30
                ok_whole = (b[0] + b[1]) > (b[2] + b[3] + b[4])
                if ok_cls and ok_whole:
                    k.append(fn.name)
        keep[n] = k
        stats[n] = [len(k), len(files)]
        print(n, len(k), "/", len(files), flush=True)
    (folder / "keep.json").write_text(json.dumps(keep), encoding="utf-8")
    print("CLIP_DONE", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
