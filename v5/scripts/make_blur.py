"""모션 블러 사본을 만든다(빠르게 지나가는 물체 대비). 라벨은 원본과 같다.

실행(.venv-fridge): python make_blur.py <이미지목록.txt> <출력이름> [비율]
결과: C:/fridge_project/v5/synth/<출력이름>/images, labels
직선 커널 길이 9~29px(긴 변 1024 기준), 임의 각도. 일부는 밝기도 낮춘다(냉장고 안 저조도).
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

lst, name = sys.argv[1], sys.argv[2]
frac = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
out = Path("C:/fridge_project/v5/synth") / name
(out / "images").mkdir(parents=True, exist_ok=True)
(out / "labels").mkdir(parents=True, exist_ok=True)
rng = random.Random(7)
files = [l.strip() for l in open(lst) if l.strip()]
files = [f for f in files if rng.random() < frac]
n = 0
for f in files:
    im = cv2.imread(f)
    if im is None:
        continue
    L = int(rng.uniform(9, 29) * max(im.shape[:2]) / 1024) | 1
    L = max(L, 5)
    k = np.zeros((L, L), np.float32)
    k[L // 2, :] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - 0.5, L / 2 - 0.5), rng.uniform(0, 180), 1), (L, L))
    k /= max(k.sum(), 1e-6)
    im = cv2.filter2D(im, -1, k)
    if rng.random() < 0.4:
        im = np.clip(im.astype(np.float32) * rng.uniform(0.55, 0.85), 0, 255).astype(np.uint8)
    p = Path(f)
    cv2.imwrite(str(out / "images" / f"mb_{p.stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(72, 92)])
    lab = Path(f.replace("/images/", "/labels/")).with_suffix(".txt")
    (out / "labels" / f"mb_{p.stem}.txt").write_text(lab.read_text() if lab.exists() else "")
    n += 1
print("BLUR_DONE", name, n)
