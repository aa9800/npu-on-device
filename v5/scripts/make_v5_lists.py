"""V5 학습/평가 목록을 만든다.

train = 기존 실제(7208) + Open Images 낱개(5997) + OI 모션블러 사본 + V4 합성(6000)
        + 손에 든 장면(정면) + 손에 든 장면(위 시점, 2배 가중) + 위 시점 모션블러 사본
val   = 기존 val + OI val + 위 시점 보류분(val)   ← best.pt 선택용(학습 중)
위 시점 보류: 생성 번호 102~110 → hh_val, 111~119 → hh_test (학습에 쓰지 않음; 같은 생성기라 독립 평가는 아님)
"""
import glob
import re
from pathlib import Path

R = Path("C:/fridge_project/v5")
fx = lambda p: p.replace(chr(92), "/")
g = lambda pat: sorted(fx(p) for p in glob.glob(pat))
N = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
     "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]

legacy = g("C:/fridge_project/v2/datasets/fridge15/images/train/*")
oi = g(str(R / "datasets/oi13/images/train/*.jpg"))
oi_blur = g(str(R / "synth/oi_blur/images/*.jpg"))
v4syn = g("C:/fridge_project/v4/synth/syn[0-9]/images/*.jpg")
front = g(str(R / "synth/handheld_front/images/*.jpg"))
top = g(str(R / "synth/handheld_top/images/*.jpg"))
idx = lambda p: int(re.search(r"_t(\d+)\.jpg$", p).group(1))
top_tr = [p for p in top if idx(p) < 102]
top_val = [p for p in top if 102 <= idx(p) <= 110]
top_te = [p for p in top if idx(p) >= 111]
(R / "synth/hh_train.txt").write_text("\n".join(top_tr) + "\n")
(R / "synth/hh_val.txt").write_text("\n".join(top_val) + "\n")
(R / "synth/hh_test.txt").write_text("\n".join(top_te) + "\n")
print({"legacy": len(legacy), "oi": len(oi), "oi_blur": len(oi_blur), "v4syn": len(v4syn), "front": len(front),
       "top_train": len(top_tr), "top_val": len(top_val), "top_test": len(top_te)})
