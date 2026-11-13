"""V4: 정정 라벨(V2 데이터)로 COCO yolov8n.pt 에서 처음부터 재학습.

실행: python train_scratch.py [train|resume]
기존 V1~V3 산출물은 건드리지 않는다. 결과는 C:/fridge_project/v4/ 아래에만 쓴다.
"""
import json
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path("C:/fridge_project/v4")
DATA = "C:/fridge_project/v2/datasets/fridge15/data.yaml"
WEIGHT = "C:/fridge_project/v2/weights/yolov8n.pt"
NAME = "scratch_n_150"
RUN = ROOT / "runs" / "detect" / NAME

SETTINGS = dict(
    data=DATA, imgsz=640, epochs=150, patience=30, batch=16, device=0,
    workers=4, amp=True, seed=0, deterministic=True,
    project=str(ROOT / "runs" / "detect"), name=NAME, exist_ok=False,
    plots=True, verbose=False,
)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    (ROOT / "metadata").mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if mode == "resume":
        model = YOLO(str(RUN / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        (ROOT / "metadata" / "requested_settings.json").write_text(
            json.dumps({"weight": WEIGHT, **SETTINGS}, indent=2), encoding="utf-8")
        model = YOLO(WEIGHT)
        model.train(**SETTINGS)
    out = {
        "mode": mode,
        "seconds_this_process": time.perf_counter() - t0,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "best_pt": str(RUN / "weights" / "best.pt"),
    }
    (ROOT / "metadata" / f"run_{mode}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("V4_TRAIN_DONE", json.dumps(out))


if __name__ == "__main__":
    main()
