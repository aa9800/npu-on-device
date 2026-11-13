"""최종 후보 2개(n, s)를 ONNX 로 내보내고 test 1273장에서 PT/ONNX 를 평가한다.

export: V3 와 같은 설정(format=onnx imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False cpu)
평가: CPU / FP32 / batch1 / 640 / conf0.001 / NMS IoU0.7 / max_det300 / rect False (V3 RESULTS 와 같은 조건)
"""
import hashlib
import json
import shutil
from pathlib import Path

import onnx
from ultralytics import YOLO

ROOT = Path("C:/fridge_project/v4")
DATA = "C:/fridge_project/v2/datasets/fridge15/data.yaml"
CANDS = {"n": ROOT / "runs/detect/syn_n_150/weights/best.pt",
         "s": ROOT / "runs/detect/syn_s_150/weights/best.pt"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ev(w, tag):
    r = YOLO(str(w)).val(data=DATA, split="test", imgsz=640, batch=1, conf=0.001, iou=0.7, max_det=300,
                         rect=False, half=False, device="cpu", plots=False, verbose=False,
                         project=str(ROOT / "runs/eval"), name=f"test_{tag}", exist_ok=True)
    b = r.box
    names = r.names
    return {"P": float(b.mp), "R": float(b.mr), "mAP50": float(b.map50), "mAP50_95": float(b.map),
            "per_class": {names[int(c)]: {"P": float(b.p[i]), "R": float(b.r[i]), "AP50": float(b.ap50[i]),
                                          "AP50_95": float(b.ap[i])} for i, c in enumerate(b.ap_class_index)}}


def main():
    out = {}
    for k, w in CANDS.items():
        d = ROOT / "deliverables" / f"yolov8{k}"
        d.mkdir(parents=True, exist_ok=True)
        pt = d / "best.pt"
        shutil.copy2(w, pt)
        ox = YOLO(str(pt)).export(format="onnx", imgsz=640, opset=11, batch=1, dynamic=False, half=False,
                                  simplify=False, nms=False, device="cpu")
        m = onnx.load(ox)
        onnx.checker.check_model(m)
        shp = lambda v: [x.dim_value for x in v.type.tensor_type.shape.dim]
        shutil.copy2("C:/fridge_project/v3/deliverables/classes.json", d / "classes.json")
        out[k] = {"pt": str(pt), "pt_sha256": sha(pt), "pt_bytes": pt.stat().st_size,
                  "onnx": str(ox), "onnx_sha256": sha(ox), "onnx_bytes": Path(ox).stat().st_size,
                  "input": {m.graph.input[0].name: shp(m.graph.input[0])},
                  "output": {m.graph.output[0].name: shp(m.graph.output[0])},
                  "opset": m.opset_import[0].version,
                  "test_pt": ev(pt, f"{k}_pt"), "test_onnx": ev(ox, f"{k}_onnx")}
        print("FINAL", k, json.dumps({a: out[k][a] for a in ("input", "output", "opset")}),
              {a: round(out[k]["test_pt"][a], 5) for a in ("P", "R", "mAP50", "mAP50_95")},
              {a: round(out[k]["test_onnx"][a], 5) for a in ("P", "R", "mAP50", "mAP50_95")}, flush=True)
    out["v3_reference"] = ev("C:/fridge_project/v3/deliverables/best.pt", "v3_pt")
    print("FINAL v3", {a: round(out["v3_reference"][a], 5) for a in ("P", "R", "mAP50", "mAP50_95")}, flush=True)
    (ROOT / "metadata" / "final.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
