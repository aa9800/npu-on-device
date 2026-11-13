"""Open Images 상자를 CLIP 으로 '통째 생것' / '썰림·조리됨' 으로 나눠, 통째 낱개만 있는 사진 목록을 만든다.

실행(.venv-gen, CPU): python clip_oi.py
결과: metadata/oi_whole.json  {split: [이미지 경로...]}, datasets/oi13/whole_{val,test,train}.txt
'통째 사진' 조건: 그 사진의 모든 대상 상자가 (a) 통째 생것으로 판정, (b) 사진 면적의 1.5% 이상.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DS = Path("C:/fridge_project/v5/datasets/oi13")
NAMES = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
         "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
TXT = {"bell_pepper": "bell pepper", "orange": "orange fruit"}
DEV = "cpu"


def feat(o):
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(DEV).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    tf = {}
    for ci, n in enumerate(NAMES):
        t = TXT.get(n, n)
        tk = proc(text=[f"a photo of a whole raw {t}", f"a photo of whole raw {t}s", f"sliced or chopped {t}",
                        f"a cooked dish or meal with {t}", f"a {t} plant growing outdoors", "something else"],
                  return_tensors="pt", padding=True).to(DEV)
        f = feat(model.get_text_features(**tk))
        tf[ci] = f / f.norm(dim=-1, keepdim=True)
    out, stats = {}, {}
    for split in ("val", "test", "train"):
        whole, nb, nw = [], 0, 0
        files = sorted((DS / "images" / split).glob("*.jpg"))
        for k, f in enumerate(files):
            im = Image.open(f).convert("RGB")
            W, H = im.size
            crops, cls, small = [], [], False
            for line in (DS / "labels" / split / (f.stem + ".txt")).read_text().splitlines():
                c, x, y, w, h = line.split()
                c = int(c); x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
                if w * h < 0.015 * W * H:
                    small = True
                crops.append(im.crop((max(0, x - w / 2), max(0, y - h / 2), min(W, x + w / 2), min(H, y + h / 2))).resize((224, 224)))
                cls.append(c)
            nb += len(crops)
            px = proc(images=crops, return_tensors="pt")["pixel_values"].to(DEV)
            g = feat(model.get_image_features(pixel_values=px))
            g = g / g.norm(dim=-1, keepdim=True)
            ok = []
            for gi, c in zip(g, cls):
                p = (100 * gi @ tf[c].T).softmax(-1)
                ok.append(float(p[0] + p[1]) > 0.5)
            nw += sum(ok)
            if all(ok) and not small:
                whole.append(str(f).replace(chr(92), "/"))
            if k % 500 == 0:
                print(split, k, len(files), "whole imgs", len(whole), flush=True)
        out[split] = whole
        stats[split] = {"images": len(files), "boxes": nb, "whole_boxes": nw, "whole_images": len(whole)}
        (DS / f"whole_{split}.txt").write_text("\n".join(whole) + "\n")
        print("SPLIT", split, json.dumps(stats[split]), flush=True)
    Path("C:/fridge_project/v5/metadata/oi_whole.json").write_text(json.dumps({"stats": stats, "lists": out}))
    print("CLIP_OI_DONE", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
