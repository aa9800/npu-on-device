"""범용 학습 실행기 (V6 실험용).

실행: python train_any.py <실행이름> <시작가중치> <data.yaml> [epochs] [patience]
설정은 V4 scratch 와 동일(640/batch16/AMP/seed0/optimizer auto). 결과는 v4/runs/detect/<실행이름>.
"""
import json
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path("C:/fridge_project/v6")
name, weight, data = sys.argv[1], sys.argv[2], sys.argv[3]
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 150
patience = int(sys.argv[5]) if len(sys.argv) > 5 else 30
S = dict(data=data, imgsz=640, epochs=epochs, patience=patience, batch=16, device=0, workers=4, amp=True,
         seed=0, deterministic=True, project=str(ROOT / "runs" / "detect"), name=name, exist_ok=False,
         plots=True, verbose=False)

if __name__ == "__main__":
    (ROOT / "metadata").mkdir(exist_ok=True)
    (ROOT / "metadata" / f"settings_{name}.json").write_text(json.dumps({"weight": weight, **S}, indent=2))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    YOLO(weight).train(**S)
    out = {"name": name, "seconds": time.perf_counter() - t0,
           "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
           "best_pt": str(ROOT / "runs" / "detect" / name / "weights" / "best.pt")}
    (ROOT / "metadata" / f"run_{name}.json").write_text(json.dumps(out, indent=2))
    print("TRAIN_DONE", json.dumps(out))
