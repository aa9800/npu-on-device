"""생성 배경 + train 오려내기 → 라벨이 정확한 합성 냉장고 이미지.

실행(.venv-fridge): python compose.py <개수> <출력이름> [seed]
결과: C:/fridge_project/v4/synth/<출력이름>/images/*.jpg, labels/*.txt (YOLO 형식)
"""
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

SY = Path("C:/fridge_project/v4/synth")
NAMES = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
         "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
# 약한 클래스를 더 자주 뽑는다
WEIGHT = {"eggplant": 2.0, "bell_pepper": 2.0, "lemon": 2.0, "onion": 1.8, "mushroom": 1.8,
          "potato": 1.6, "strawberry": 1.5, "cucumber": 1.4, "carrot": 1.2}
LONG = 960


def load_bank():
    """CLIP 선별(keep.json)을 통과한 실제 오려내기 + 생성 물체 오려내기."""
    bank = {}
    for folder in ("cutouts", "cutouts_gen"):
        kp = SY / folder / "keep.json"
        if not kp.exists():
            continue
        keep = json.loads(kp.read_text(encoding="utf-8"))
        for c, n in enumerate(NAMES):
            files = [SY / folder / n / f for f in keep.get(n, [])]
            if files:
                bank.setdefault(c, {})[folder] = files
    return bank


def pick(bank_c, rng):
    """실제/생성 출처를 반반 확률로 고른 뒤 그 안에서 뽑는다(한쪽이 적어도 묻히지 않게)."""
    src = rng.choice(sorted(bank_c))
    return rng.choice(bank_c[src])


def rotate_rgba(img, ang):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))


def prep_object(path, target_long, rng, bg_mean):
    o = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if o is None or o.shape[2] != 4:
        return None
    if rng.random() < 0.5:
        o = o[:, ::-1]
    o = rotate_rgba(np.ascontiguousarray(o), rng.uniform(-25, 25))
    ys, xs = np.where(o[..., 3] > 127)
    if len(ys) < 50:
        return None
    o = o[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sc = target_long / max(o.shape[:2])
    sc = min(sc, 2.0)  # 과도한 확대 방지
    nw, nh = max(8, int(o.shape[1] * sc)), max(8, int(o.shape[0] * sc))
    o = cv2.resize(o, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    rgb = o[..., :3].astype(np.float32)
    rgb *= rng.uniform(0.72, 1.15)                       # 밝기
    t = rng.uniform(0.0, 0.18)                           # 배경 색조 쪽으로 살짝
    rgb = rgb * (1 - t) + (rgb.mean() / max(bg_mean.mean(), 1) * bg_mean) * t
    a = o[..., 3]
    a = cv2.erode(a, np.ones((3, 3), np.uint8), iterations=1)
    hard = a > 127
    a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.6, 1.4)).astype(np.float32) / 255.0
    return np.clip(rgb, 0, 255), a, hard


def make_one(bg_path, bank, cls_ids, cls_w, rng):
    bg = cv2.imread(str(bg_path))
    h, w = bg.shape[:2]
    s = LONG / max(h, w)
    bg = cv2.resize(bg, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA).astype(np.float32)
    if rng.random() < 0.5:
        bg = bg[:, ::-1].copy()
    H, W = bg.shape[:2]
    bg_mean = bg.reshape(-1, 3).mean(0)
    idmap = np.zeros((H, W), np.int16)
    orig, vis, cls_of = {}, {}, {}
    n_obj = rng.randint(2, 14)
    kinds = rng.choices(cls_ids, weights=cls_w, k=rng.randint(1, 4))
    base = math.exp(rng.uniform(math.log(0.07), math.log(0.30))) * min(H, W)
    oid = 0
    for _ in range(n_obj):
        c = rng.choice(kinds)
        tl = base * rng.uniform(0.7, 1.4)
        pr = prep_object(pick(bank[c], rng), tl, rng, bg_mean)
        if pr is None:
            continue
        rgb, a, hard = pr
        oh, ow = hard.shape
        if oh >= H - 4 or ow >= W - 4:
            continue
        area = int(hard.sum())
        for _try in range(25):
            x, y = rng.randint(2, W - ow - 2), rng.randint(2, H - oh - 2)
            under = idmap[y:y + oh, x:x + ow][hard]
            ov = under[under > 0]
            if len(ov) > 0.25 * area:
                continue
            ok = True
            if len(ov):
                ids, cnt = np.unique(ov, return_counts=True)
                for i, k in zip(ids, cnt):
                    if vis[int(i)] - k < 0.7 * orig[int(i)]:
                        ok = False
                        break
            if not ok:
                continue
            # 그림자
            sh = cv2.GaussianBlur(a, (0, 0), max(2.0, tl * 0.04)) * rng.uniform(0.2, 0.4)
            dx, dy = rng.randint(-4, 6), rng.randint(2, 8)
            y1, y2, x1, x2 = max(0, y + dy), min(H, y + dy + oh), max(0, x + dx), min(W, x + dx + ow)
            shc = sh[y1 - (y + dy):y2 - (y + dy), x1 - (x + dx):x2 - (x + dx)]
            bg[y1:y2, x1:x2] *= (1 - shc)[..., None]
            # 물체
            roi = bg[y:y + oh, x:x + ow]
            roi[:] = roi * (1 - a[..., None]) + rgb * a[..., None]
            if len(ov):
                for i, k in zip(ids, cnt):
                    vis[int(i)] -= int(k)
            oid += 1
            idmap[y:y + oh, x:x + ow][hard] = oid
            orig[oid], vis[oid], cls_of[oid] = area, area, c
            break
    # 후처리: 블러·노이즈·JPEG
    img = np.clip(bg, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.5:
        img = np.clip(img.astype(np.float32) + np.random.default_rng(rng.randint(0, 1 << 30)).normal(
            0, rng.uniform(1.5, 6.0), img.shape), 0, 255).astype(np.uint8)
    labels = []
    for i in range(1, oid + 1):
        ys, xs = np.where(idmap == i)
        if len(ys) < 0.6 * orig[i]:
            continue
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        labels.append((cls_of[i], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
    return img, labels


def main():
    n = int(sys.argv[1]); name = sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rng = random.Random(seed)
    bank = load_bank()
    cls_ids = sorted(bank)
    cls_w = [WEIGHT.get(NAMES[c], 1.0) for c in cls_ids]
    bgs = sorted((SY / "backgrounds").glob("*.jpg"))
    assert bgs, "no backgrounds"
    out_i, out_l = SY / name / "images", SY / name / "labels"
    out_i.mkdir(parents=True, exist_ok=True); out_l.mkdir(parents=True, exist_ok=True)
    counts = [0] * len(NAMES)
    for k in range(n):
        img, labels = make_one(rng.choice(bgs), bank, cls_ids, cls_w, rng)
        stem = f"{name}_{k:05d}"
        cv2.imwrite(str(out_i / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
        (out_l / f"{stem}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels))
        for c, *_ in labels:
            counts[c] += 1
        if k % 500 == 0:
            print(k, flush=True)
    (SY / name / "summary.json").write_text(json.dumps(
        {"images": n, "seed": seed, "backgrounds": len(bgs), "boxes": dict(zip(NAMES, counts))}, indent=2))
    print("COMPOSE_DONE", dict(zip(NAMES, counts)), flush=True)


if __name__ == "__main__":
    main()
