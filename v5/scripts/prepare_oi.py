"""Open Images V6/V7 상자 주석에서 과채류 13종을 뽑아 YOLO 형식 데이터로 만든다.

실행(.venv-fridge):
  python prepare_oi.py index      # CSV → 선택 목록(metadata/oi_index.json) + 통계
  python prepare_oi.py download   # 이미지 내려받기(긴 변 1024 로 줄여 저장) + 라벨 쓰기

선택 규칙
- 대상 13종(가지·양파는 Open Images 상자 클래스에 없음).
- 대상 클래스의 IsGroupOf(무더기 한 상자)·IsDepiction(그림/모형) 상자가 하나라도 있는 이미지는 제외.
  → 남는 것은 '낱개마다 상자' 인 실사 사진.
- train: 클래스당 이미지 상한을 두어 균형. validation/test: 조건을 만족하는 전부.
출처: https://storage.googleapis.com/openimages/web/download_v7.html (주석 CC BY 4.0, 이미지는 CC BY 2.0 표시)
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

RAW = Path("C:/fridge_project/v5/raw/openimages")
META = Path("C:/fridge_project/v5/metadata")
DS = Path("C:/fridge_project/v5/datasets/oi13")
MAP = {"/m/014j1m": 0, "/m/09qck": 1, "/m/0cyhj_": 2, "/m/0hkxq": 3, "/m/0fj52s": 4, "/m/07j87": 5,
       "/m/015x4r": 6, "/m/0jg57": 8, "/m/09k_b": 9, "/m/07fbm7": 10, "/m/052sf": 11, "/m/05vtc": 12,
       "/m/0fbw6": 14}
NAMES = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
         "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
CSVS = {"train": "oidv6-train-annotations-bbox.csv", "validation": "validation-annotations-bbox.csv",
        "test": "test-annotations-bbox.csv"}
PER_CLASS_TRAIN = 2500
MAX_BOXES = 40           # 한 장에 대상 상자가 너무 많은 사진(진열대 등)은 제외


def index():
    META.mkdir(parents=True, exist_ok=True)
    out, stats = {}, {}
    for split, fn in CSVS.items():
        boxes, bad = defaultdict(list), set()
        with open(RAW / fn, newline="") as f:
            r = csv.reader(f)
            h = next(r)
            ix = {k: h.index(k) for k in ("ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsGroupOf", "IsDepiction")}
            for row in r:
                c = MAP.get(row[ix["LabelName"]])
                if c is None:
                    continue
                iid = row[ix["ImageID"]]
                if row[ix["IsGroupOf"]] == "1" or row[ix["IsDepiction"]] == "1":
                    bad.add(iid)
                    continue
                x1, x2, y1, y2 = (float(row[ix[k]]) for k in ("XMin", "XMax", "YMin", "YMax"))
                if x2 - x1 <= 0.005 or y2 - y1 <= 0.005:
                    continue
                boxes[iid].append([c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        clean = {i: b for i, b in boxes.items() if i not in bad and len(b) <= MAX_BOXES}
        if split == "train":
            rng = random.Random(0)
            ids = sorted(clean)
            rng.shuffle(ids)
            per, chosen = Counter(), {}
            # 드문 클래스부터 채운다
            freq = Counter(c for i in ids for c in {b[0] for b in clean[i]})
            for c in sorted(freq, key=freq.get):
                for i in ids:
                    if per[c] >= PER_CLASS_TRAIN:
                        break
                    if i in chosen or c not in {b[0] for b in clean[i]}:
                        continue
                    chosen[i] = clean[i]
                    for cc in {b[0] for b in clean[i]}:
                        per[cc] += 1
            clean = chosen
        out[split] = clean
        stats[split] = {"images_with_target": len(boxes), "excluded_group_or_depiction": len(bad & set(boxes)),
                        "selected_images": len(clean),
                        "boxes": {NAMES[c]: n for c, n in sorted(Counter(b[0] for v in clean.values() for b in v).items())},
                        "images": {NAMES[c]: n for c, n in sorted(Counter(c for v in clean.values() for c in {b[0] for b in v}).items())}}
        print(split, json.dumps(stats[split]), flush=True)
    (META / "oi_index.json").write_text(json.dumps(out))
    (META / "oi_stats.json").write_text(json.dumps(stats, indent=2))


def fetch(args):
    import cv2
    import numpy as np
    split, iid, boxes = args
    sp = {"train": "train", "validation": "val", "test": "test"}[split]
    img = DS / "images" / sp / f"oi_{iid}.jpg"
    lab = DS / "labels" / sp / f"oi_{iid}.txt"
    if img.exists() and lab.exists():
        return 1
    try:
        data = urlopen(f"https://s3.amazonaws.com/open-images-dataset/{split}/{iid}.jpg", timeout=60).read()
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            return 0
        s = 1024 / max(im.shape[:2])
        if s < 1:
            im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(img), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        lab.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))
        return 1
    except Exception as e:  # noqa: BLE001
        return 0


def download():
    idx = json.loads((META / "oi_index.json").read_text())
    jobs = []
    for split, d in idx.items():
        sp = {"train": "train", "validation": "val", "test": "test"}[split]
        (DS / "images" / sp).mkdir(parents=True, exist_ok=True)
        (DS / "labels" / sp).mkdir(parents=True, exist_ok=True)
        jobs += [(split, i, b) for i, b in sorted(d.items())]
    ok = 0
    with ThreadPoolExecutor(24) as ex:
        for n, r in enumerate(ex.map(fetch, jobs)):
            ok += r
            if n % 1000 == 0:
                print(n, len(jobs), "ok", ok, flush=True)
    print("OI_DL_DONE ok", ok, "of", len(jobs), flush=True)


if __name__ == "__main__":
    {"index": index, "download": download}[sys.argv[1]]()
