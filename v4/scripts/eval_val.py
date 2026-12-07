"""V3 선택 규칙과 같은 조건으로 val(또는 test)을 평가한다.

실행: python eval_val.py <split> <이름=가중치경로> [<이름=가중치경로> ...]
조건: GPU FP32 / batch16 / 640 / conf0.001 / NMS IoU0.7 / max_det300 / rect False
fitness = 0.1*mAP50 + 0.9*mAP50-95
"""
import json
import sys
from pathlib import Path

from ultralytics import YOLO

DATA = "C:/fridge_project/v2/datasets/fridge15/data.yaml"
OUT = Path("C:/fridge_project/v4/metadata")


def main():
    split = sys.argv[1]
    out = {}
    for arg in sys.argv[2:]:
        name, w = arg.split("=", 1)
        m = YOLO(w)
        r = m.val(data=DATA, split=split, imgsz=640, batch=16, conf=0.001, iou=0.7, max_det=300,
                  rect=False, half=False, device=0, plots=False, verbose=False,
                  project="C:/fridge_project/v4/runs/eval", name=f"{split}_{name}", exist_ok=True)
        b = r.box
        out[name] = {
            "weight": w, "P": float(b.mp), "R": float(b.mr), "mAP50": float(b.map50),
            "mAP50_95": float(b.map), "fitness": 0.1 * float(b.map50) + 0.9 * float(b.map),
            "per_class": {m.names[int(c)]: {"AP50": float(b.ap50[i]), "AP50_95": float(b.ap[i])}
                          for i, c in enumerate(b.ap_class_index)},
        }
        print("EVAL", split, name, json.dumps({k: v for k, v in out[name].items() if k != "per_class"}), flush=True)
        (OUT / f"eval_{split}_{name}.json").write_text(json.dumps(out[name], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
