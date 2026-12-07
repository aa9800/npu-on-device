"""test 에서 정답(초록)과 s 모델 예측(빨강, conf>=0.25)을 겹쳐 그려 오류의 성격을 본다.
또한 상자 크기 구간별 재현율, 출처(LVIS/방글라데시)별 수치를 낸다."""
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

DS = Path("C:/fridge_project/v2/datasets/fridge15")
OUT = Path("C:/fridge_project/v4/diag")
OUT.mkdir(exist_ok=True)
N = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
     "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
m = YOLO("C:/fridge_project/v4/deliverables/yolov8s/best.pt")
files = sorted(glob.glob(str(DS / "images/test/*")))
print("n test", len(files), "sample names", [Path(f).name for f in files[:3]], [Path(f).name for f in files[-3:]])


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


size_tot, size_hit = defaultdict(int), defaultdict(int)
src_stat = defaultdict(lambda: [0, 0, 0])  # gt, tp, fp
fp_unmatched = defaultdict(int)
random.seed(0)
show = set(random.sample(files, 24))
cells = []
for i in range(0, len(files), 16):
    chunk = files[i:i + 16]
    for f, r in zip(chunk, m.predict(chunk, imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False)):
        im = r.orig_img
        H, W = im.shape[:2]
        gts = []
        lp = Path(f.replace("images", "labels")).with_suffix(".txt")
        for line in lp.read_text().splitlines() if lp.exists() else []:
            if not line.strip():
                continue
            c, x, y, w, h = line.split()[:5]
            x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
            gts.append((int(c), [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
        preds = [(int(c), b.tolist(), float(s)) for c, b, s in zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)]
        src = "bd" if (W, H) == (640, 360) else "lvis"
        used = set()
        for c, g in gts:
            a = (g[2] - g[0]) * (g[3] - g[1]) / (W * H)
            k = "<0.5%" if a < 0.005 else "0.5-2%" if a < 0.02 else "2-10%" if a < 0.1 else ">10%"
            size_tot[k] += 1
            src_stat[src][0] += 1
            best = max(((iou(g, p[1]), j) for j, p in enumerate(preds) if p[0] == c and j not in used), default=(0, -1))
            if best[0] >= 0.5:
                used.add(best[1]); size_hit[k] += 1; src_stat[src][1] += 1
        for j, p in enumerate(preds):
            if j not in used:
                src_stat[src][2] += 1
                # 어떤 정답과도 거의 안 겹치는 예측 = 라벨이 없는 물체일 가능성
                if all(iou(p[1], g[1]) < 0.1 for g in gts):
                    fp_unmatched[src] += 1
        if f in show:
            for c, g in gts:
                cv2.rectangle(im, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 220, 0), 2)
            for c, b, s in preds:
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
                cv2.putText(im, f"{N[c]} {s:.2f}", (int(b[0]), int(b[1]) + 12), 0, 0.45, (0, 0, 255), 1)
            cells.append(cv2.resize(im, (640, 480)))
for k in range(0, 24, 6):
    cv2.imwrite(str(OUT / f"test_gt_pred_{k // 6}.jpg"),
                np.vstack([np.hstack(cells[k:k + 3]), np.hstack(cells[k + 3:k + 6])]))
print("recall by box area:", {k: (size_hit[k], size_tot[k], round(size_hit[k] / size_tot[k], 3)) for k in size_tot})
print("by source [gt, tp, fp]:", dict(src_stat), "fp far from any gt:", dict(fp_unmatched))
