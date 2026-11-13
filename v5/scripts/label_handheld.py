"""생성한 '손에 든 한 개' 장면에 상자 라벨을 단다.

실행(.venv-gen): python label_handheld.py
클래스는 생성 프롬프트(폴더 이름)로 이미 정해져 있다. 상자 위치만 텍스트 조건 검출기 OWLv2 로 찾는다
(우리 YOLO 모델의 예측을 라벨로 쓰지 않는다 → 자기 예측을 되먹이는 문제 회피).
결과: C:/fridge_project/v5/synth/handheld/images/*.jpg, labels/*.txt, label_stats.json, qa_sheet.jpg
"""
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.ops import nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

import sys
RAW = Path("C:/fridge_project/v5/synth") / sys.argv[1]
OUT = Path("C:/fridge_project/v5/synth") / sys.argv[2]
PFX = sys.argv[3]
NAMES = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
         "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
TXT = {"bell_pepper": "bell pepper", "orange": "orange fruit", "cabbage": "cabbage head"}


@torch.no_grad()
def main():
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").cuda().eval()
    post = getattr(proc, "post_process_grounded_object_detection", None) or proc.post_process_object_detection
    stats, qa = {}, []
    for ci, n in enumerate(NAMES):
        files = sorted((RAW / n).glob("*.jpg"))
        kept = 0
        for f in files:
            im = Image.open(f).convert("RGB")
            W, H = im.size
            S = max(W, H)
            inp = proc(text=[[f"a photo of a {TXT.get(n, n)}"]], images=im, return_tensors="pt").to("cuda")
            out = model(**inp)
            r = post(out, threshold=0.12, target_sizes=torch.tensor([[S, S]]))[0]
            b, s = r["boxes"].float().cpu(), r["scores"].float().cpu()
            if len(s) == 0:
                continue
            b[:, [0, 2]] = b[:, [0, 2]].clamp(0, W); b[:, [1, 3]] = b[:, [1, 3]].clamp(0, H)
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) / (W * H)
            ok = (area > 0.006) & (area < 0.8) & (s >= max(0.2, 0.6 * float(s.max())))
            b, s = b[ok], s[ok]
            if len(s) == 0:
                continue
            k = nms(b, s, 0.5)[:6]
            b = b[k]
            # 큰 상자가 작은 상자들을 감싸는 중복(무더기+낱개) 제거: 다른 상자를 90% 이상 포함하는 큰 상자는 버림
            keep = []
            for i in range(len(b)):
                contains = False
                for j in range(len(b)):
                    if i == j:
                        continue
                    ix = max(0, min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])) * max(0, min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1]))
                    aj = (b[j, 2] - b[j, 0]) * (b[j, 3] - b[j, 1])
                    ai = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1])
                    if ix / aj > 0.9 and ai > 1.8 * aj:
                        contains = True
                if not contains:
                    keep.append(i)
            b = b[keep]
            shutil.copy2(f, OUT / "images" / f"{PFX}_{f.name}")
            (OUT / "labels" / f"{PFX}_{f.stem}.txt").write_text("".join(
                f"{ci} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n"
                for x1, y1, x2, y2 in b.tolist()))
            kept += 1
            if kept <= 4:
                d = ImageDraw.Draw(im)
                for x1, y1, x2, y2 in b.tolist():
                    d.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=4)
                qa.append(np.asarray(im.resize((256, 256))))
        stats[n] = [kept, len(files)]
        print(n, kept, "/", len(files), flush=True)
    (OUT / "label_stats.json").write_text(json.dumps(stats))
    rows = [np.hstack(qa[i:i + 10]) for i in range(0, len(qa) - len(qa) % 10, 10)]
    Image.fromarray(np.vstack(rows)).save(OUT / "qa_sheet.jpg", quality=88)
    print("LABEL_DONE", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
