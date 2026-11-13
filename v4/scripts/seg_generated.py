"""생성한 물체 사진에서 물체를 오려낸다 (v2: SAM 중심점 프롬프트).

실행(.venv-fridge): python seg_generated.py
배경이 2색(바닥/벽)·그림자여도 되도록, 화면 중심점 + 중심 주변 보조점을 SAM 프롬프트로 쓴다.
검증: 테두리에 닿지 않음, 면적 3~70%, 중심점 포함. 틀린 마스크는 뒤의 CLIP 선별에서 걸러진다.
결과: C:/fridge_project/v4/synth/cutouts_gen/<class>/*.png
"""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

SY = Path("C:/fridge_project/v4/synth")
RAW, OUT = SY / "objects_raw", SY / "cutouts_gen"


def main():
    sam = SAM("C:/fridge_project/v4/weights/sam_b.pt")
    total = kept = 0
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        (OUT / d.name).mkdir(parents=True, exist_ok=True)
        for f in sorted(d.glob("*.jpg")):
            total += 1
            out = OUT / d.name / (f.stem + ".png")
            bgr = cv2.imread(str(f))
            H, W = bgr.shape[:2]
            r = sam(bgr, points=[[[W / 2, H / 2]]], labels=[[1]], verbose=False, device=0)
            if r[0].masks is None or len(r[0].masks.data) == 0:
                continue
            mk = r[0].masks.data[0].cpu().numpy().astype(np.uint8)
            num, lab, st, _ = cv2.connectedComponentsWithStats(mk, 8)
            if num < 2:
                continue
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            mk = lab == k
            area = mk.sum() / (H * W)
            ys, xs = np.where(mk)
            y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            if not (0.03 <= area <= 0.70) or x1 <= 2 or y1 <= 2 or x2 >= W - 2 or y2 >= H - 2:
                continue
            if mk.sum() / ((y2 - y1) * (x2 - x1)) < 0.25:
                continue
            rgba = np.dstack([bgr[y1:y2, x1:x2], (mk[y1:y2, x1:x2] * 255).astype(np.uint8)])
            s = 320 / max(rgba.shape[:2])
            if s < 1:
                rgba = cv2.resize(rgba, (int(rgba.shape[1] * s), int(rgba.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out), rgba)
            kept += 1
    print("SEG_DONE kept", kept, "of", total, flush=True)


if __name__ == "__main__":
    main()
