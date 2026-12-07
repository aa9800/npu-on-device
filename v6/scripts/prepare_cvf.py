"""Roboflow 'Combined Vegetables & Fruits' (CC BY 4.0) 를 우리 15종으로 정리한다.

- 15종에 해당하는 클래스만 남기고 나머지 상자는 지운다(사진은 남겨 '배경'으로 쓴다).
  비슷한 다른 품목(mandarin, lime, hot pepper, green onion, vegetable marrow, garlic 등)은 지워져
  모델이 그것들에 반응하지 않도록 배우게 된다. 이 데이터셋 저자 라벨을 그대로 따른다.
- Roboflow 파일명 '<원본>_jpg.rf.<해시>.jpg' 의 <원본> 을 그룹으로 삼아, 같은 원본에서 나온 증강본이
  학습과 평가에 나뉘지 않게 그룹 단위로 train 85% / val 7.5% / test 7.5% 로 나눈다(seed 0).
- 결과: C:/fridge_project/v6/datasets/cvf15/{images,labels}/{train,val,test} (하드링크/복사), stats.json
"""
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

SRC = Path("C:/fridge_project/v6/raw/cvf/extracted")
OUT = Path("C:/fridge_project/v6/datasets/cvf15")
N = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
     "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
ALIAS = {"bell pepper": "bell_pepper"}


def main():
    names = yaml.safe_load((SRC / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    remap = {}
    for i, n in enumerate(names):
        t = ALIAS.get(n, n)
        if t in N:
            remap[i] = N.index(t)
    print("mapped", {names[i]: N[j] for i, j in remap.items()})
    imgs = []
    for sp in ("train", "valid", "test"):
        d = SRC / sp / "images"
        if d.exists():
            imgs += sorted(d.iterdir())
    groups = defaultdict(list)
    for p in imgs:
        g = re.split(r"_(jpg|jpeg|png|JPG|JPEG|PNG)\.rf\.", p.name)[0]
        groups[g].append(p)
    keys = sorted(groups)
    random.Random(0).shuffle(keys)
    n = len(keys)
    split_of = {}
    for k, g in enumerate(keys):
        split_of[g] = "train" if k < 0.85 * n else ("val" if k < 0.925 * n else "test")
    cnt = {s: Counter() for s in ("train", "val", "test")}
    nimg = Counter()
    for g, ps in groups.items():
        sp = split_of[g]
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for p in ps:
            lab = p.parent.parent / "labels" / (p.stem + ".txt")
            rows = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    f = line.split()
                    if len(f) != 5:
                        continue  # 다각형 등 형식이 다른 줄은 건너뜀
                    c = int(f[0])
                    if c in remap:
                        rows.append(f"{remap[c]} {' '.join(f[1:])}")
                        cnt[sp][N[remap[c]]] += 1
            dst = OUT / "images" / sp / ("cvf_" + p.name)
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    shutil.copy2(p, dst)
            (OUT / "labels" / sp / ("cvf_" + p.stem + ".txt")).write_text("\n".join(rows) + ("\n" if rows else ""))
            nimg[sp] += 1
    stats = {"groups": n, "images": dict(nimg), "boxes": {s: dict(c) for s, c in cnt.items()}}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print("CVF_DONE", json.dumps(stats))


if __name__ == "__main__":
    main()
