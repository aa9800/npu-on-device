"""새 데이터(cvf) train 이미지가 기존 평가 세트(legacy val/test, OI val/test)와 겹치는지 pHash 로 검사한다.

pHash(64bit) 해밍거리 <= 6 을 '겹침 의심' 으로 센다. 이어 붙인(mosaic) 증강본은 잡지 못하므로 하한 추정이다.
"""
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def phash(p):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    im = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(im)[:8, :8]
    b = (d > np.median(d)).flatten()
    return int("".join("1" if x else "0" for x in b), 2)


def hashes(files):
    with ThreadPoolExecutor(12) as ex:
        hs = list(ex.map(phash, files))
    return np.array([h for h in hs if h is not None], dtype=np.uint64), [f for f, h in zip(files, hs) if h is not None]


def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def main():
    train, tf = hashes(sorted(glob.glob("C:/fridge_project/v6/datasets/cvf15/images/train/*")))
    sets = {
        "legacy_val": sorted(glob.glob("C:/fridge_project/v2/datasets/fridge15/images/val/*")),
        "legacy_test": sorted(glob.glob("C:/fridge_project/v2/datasets/fridge15/images/test/*")),
        "oi_val": sorted(glob.glob("C:/fridge_project/v5/datasets/oi13/images/val/*")),
        "oi_test": sorted(glob.glob("C:/fridge_project/v5/datasets/oi13/images/test/*")),
    }
    out = {}
    for name, files in sets.items():
        h, ff = hashes(files)
        hit = []
        for i in range(len(h)):
            d = popcount64(train ^ h[i])
            j = int(d.argmin())
            if d[j] <= 6:
                hit.append((ff[i], tf[j], int(d[j])))
        out[name] = {"n": len(h), "overlap": len(hit), "examples": hit[:12]}
        print(name, len(h), "overlap", len(hit), flush=True)
    Path("C:/fridge_project/v6/metadata").mkdir(exist_ok=True)
    Path("C:/fridge_project/v6/metadata/leak_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
