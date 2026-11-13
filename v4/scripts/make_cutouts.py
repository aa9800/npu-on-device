"""train 분할의 GT 상자를 SAM 프롬프트로 써서 클래스별 RGBA 오려내기(cutout) 은행을 만든다.

- train 이미지에서만 뽑는다(val/test/calib 미사용 → 평가 누수 없음).
- 결과: C:/fridge_project/v4/synth/cutouts/<class>/*.png, manifest.json
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import SAM

DS = Path("C:/fridge_project/v2/datasets/fridge15")
OUT = Path("C:/fridge_project/v4/synth/cutouts")
SAM_W = "C:/fridge_project/v4/weights/sam_b.pt"
NAMES = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
         "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
PER_CLASS = 900      # 클래스당 후보 상한
PER_IMAGE = 6        # 이미지당 후보 상한(다양성)
MIN_SIDE = 56        # 픽셀
random.seed(0)


def candidates():
    cands = defaultdict(list)
    for lab in sorted((DS / "labels/train").glob("*.txt")):
        txt = lab.read_text().strip()
        if not txt:
            continue
        img = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG"):
            p = DS / "images/train" / (lab.stem + ext)
            if p.exists():
                img = p
                break
        if img is None:
            continue
        with Image.open(img) as im:
            W, H = im.size
        for i, line in enumerate(txt.splitlines()):
            c, xc, yc, w, h = line.split()[:5]
            c = int(c); xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
            x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
            if min(w, h) < MIN_SIDE or w * h > 0.6 * W * H:
                continue
            if x1 < 3 or y1 < 3 or x2 > W - 3 or y2 > H - 3:   # 잘린 물체 제외
                continue
            cands[c].append((str(img), i, [x1, y1, x2, y2]))
    return cands


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cands = candidates()
    print("candidates", {NAMES[c]: len(v) for c, v in sorted(cands.items())}, flush=True)
    by_img = defaultdict(list)
    for c, lst in cands.items():
        random.shuffle(lst)
        for img, i, box in lst[:PER_CLASS]:
            by_img[img].append((c, i, box))
    sam = SAM(SAM_W)
    manifest, counts = [], defaultdict(int)
    for n, (img, items) in enumerate(sorted(by_img.items())):
        random.shuffle(items)
        items = items[:PER_IMAGE]
        bgr = cv2.imread(img)
        if bgr is None:
            continue
        try:
            res = sam(bgr, bboxes=[b for _, _, b in items], verbose=False, device=0)
        except Exception as e:  # noqa: BLE001
            print("sam fail", img, e, flush=True)
            continue
        if res[0].masks is None:
            continue
        masks = res[0].masks.data.cpu().numpy().astype(bool)
        for (c, i, box), m in zip(items, masks):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            bm = np.zeros_like(m); bm[max(y1, 0):y2, max(x1, 0):x2] = True
            m = m & bm
            # 가장 큰 연결 성분만
            num, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            if num < 2:
                continue
            k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = lab == k
            fill = m.sum() / max((x2 - x1) * (y2 - y1), 1)
            if fill < 0.35 or fill > 0.97:
                continue
            ys, xs = np.where(m)
            ty1, ty2, tx1, tx2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            if min(ty2 - ty1, tx2 - tx1) < MIN_SIDE * 0.7:
                continue
            rgba = np.dstack([bgr[ty1:ty2, tx1:tx2], (m[ty1:ty2, tx1:tx2] * 255).astype(np.uint8)])
            d = OUT / NAMES[c]; d.mkdir(exist_ok=True)
            fn = d / f"{Path(img).stem}_{i}.png"
            cv2.imwrite(str(fn), rgba)
            counts[c] += 1
            manifest.append({"file": str(fn), "cls": c, "src": img, "label_row": i, "fill": float(fill)})
        if n % 200 == 0:
            print(n, len(by_img), dict(sorted((NAMES[c], v) for c, v in counts.items())), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print("CUTOUTS_DONE", {NAMES[c]: v for c, v in sorted(counts.items())}, flush=True)


if __name__ == "__main__":
    main()
