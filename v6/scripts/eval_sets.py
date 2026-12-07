"""여러 평가 세트에서 같은 조건으로 평가한다.

실행: python eval_sets.py <val|test> <이름=가중치> [...]
세트
- legacy : 기존 V2 분할(시장·식탁 사진, 무더기 상자 포함)
- oi     : Open Images 공식 validation/test 중 대상 13종, 무더기·그림 상자 없는 사진
- oi_big : oi 중 모든 상자가 사진 면적 1.5% 이상이고 CLIP '통째' 판정을 통과한 사진(낱개·큰 물체)
- hh     : 생성한 '손에 든 한 개' 장면 중 학습에 쓰지 않은 것(합성, 라벨은 OWLv2) — 있을 때만
조건: GPU FP32 / batch16 / 640 / conf0.001 / NMS IoU0.7 / max_det300 / rect False
"""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

R = Path("C:/fridge_project/v6")
R5 = Path("C:/fridge_project/v5")
N = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
     "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
names = "nc: 15\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(N))


def yamls(split):
    d = R / "datasets"
    d.mkdir(exist_ok=True)
    out = {}
    (d / f"eval_legacy_{split}.yaml").write_text(
        f"path: C:/fridge_project/v2/datasets/fridge15\ntrain: images/train\nval: images/{split}\n" + names)
    out["legacy"] = d / f"eval_legacy_{split}.yaml"
    (d / f"eval_oi_{split}.yaml").write_text(
        f"path: C:/fridge_project/v5/datasets/oi13\ntrain: images/train\nval: images/{split}\n" + names)
    out["oi"] = d / f"eval_oi_{split}.yaml"
    (d / f"eval_oi_big_{split}.yaml").write_text(
        f"path: C:/fridge_project/v5/datasets/oi13\ntrain: images/train\nval: whole_{split}.txt\n" + names)
    out["oi_big"] = d / f"eval_oi_big_{split}.yaml"
    hh = R5 / "synth" / f"hh_{split}.txt"
    if hh.exists():
        (d / f"eval_hh_{split}.yaml").write_text(
            f"path: C:/fridge_project/v5/synth\ntrain: hh_{split}.txt\nval: hh_{split}.txt\n" + names)
        out["hh"] = d / f"eval_hh_{split}.yaml"
    (d / f"eval_cvf_{split}.yaml").write_text(
        f"path: C:/fridge_project/v6/datasets/cvf15\ntrain: images/train\nval: images/{split}\n" + names)
    out["cvf"] = d / f"eval_cvf_{split}.yaml"
    return out


def main():
    split = sys.argv[1]
    ys = yamls(split)
    (R / "metadata").mkdir(exist_ok=True)
    for arg in sys.argv[2:]:
        name, w = arg.split("=", 1)
        res = {}
        for s, y in ys.items():
            r = YOLO(w).val(data=str(y), split="val", imgsz=640, batch=16, conf=0.001, iou=0.7, max_det=300,
                            rect=False, half=False, device=0, plots=False, verbose=False,
                            project=str(R / "runs/eval"), name=f"{split}_{s}_{name}", exist_ok=True)
            b = r.box
            res[s] = {"P": float(b.mp), "R": float(b.mr), "mAP50": float(b.map50), "mAP50_95": float(b.map),
                      "per_class": {r.names[int(c)]: {"AP50": float(b.ap50[i]), "AP50_95": float(b.ap[i])}
                                    for i, c in enumerate(b.ap_class_index)}}
            print("EVAL", split, name, s, {k: round(v, 4) for k, v in res[s].items() if k != "per_class"}, flush=True)
        (R / "metadata" / f"eval_{split}_{name}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
