"""V5 최종 모델(YOLOv8s) 전달 자료를 만든다.

1) ONNX 그래프 정보(검출 헤드 말단 노드)  2) 운영 임계값(conf) 추천
3) PC CPU ONNX 지연시간(참고용)          4) 양자화 calib 1024장(사용 장면 위주로 새로 구성)
5) HEF 비교용 고정 입력 24장 + PT/ONNX 기대 출력
결과: C:/fridge_project/v5/handoff/  (ZIP 은 package 단계에서)
"""
import glob
import hashlib
import json
import os
import random
import re
import shutil
import time
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = "C:/fridge_project/v2/yolo_config"
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

R = Path("C:/fridge_project/v5")
H = R / "handoff"
PT = R / "deliverables/yolov8s/best.pt"
OX = R / "deliverables/yolov8s/best.onnx"
N = ["apple", "banana", "orange", "broccoli", "carrot", "tomato", "cucumber", "eggplant",
     "bell_pepper", "lemon", "strawberry", "mushroom", "potato", "onion", "cabbage"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda f: [l.strip() for l in open(f) if l.strip()]


def graph_info():
    g = onnx.load(str(OX))
    onnx.checker.check_model(g)
    head = [n.name for n in g.graph.node if n.op_type == "Conv" and "/model.22/" in n.name]
    ends = [n for n in head if re.search(r"/model\.22/cv[23]\.[012]/cv[23]\.[012]\.2/Conv$", n)]
    shp = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    return {"nodes": len(g.graph.node), "opset": g.opset_import[0].version,
            "input": {g.graph.input[0].name: shp(g.graph.input[0])},
            "output": {g.graph.output[0].name: shp(g.graph.output[0])},
            "detector_final_conv_candidates": ends}


def threshold():
    """OI val + 위 시점 val 에서 클래스 평균 F1 이 최대인 conf."""
    out = {}
    m = YOLO(str(PT))
    for name, y in (("oi_val", R / "datasets/eval_oi_val.yaml"), ("hh_val", R / "datasets/eval_hh_val.yaml")):
        r = m.val(data=str(y), split="val", imgsz=640, batch=16, conf=0.001, iou=0.7, device=0, plots=False,
                  verbose=False, project=str(R / "runs/eval"), name=f"thr_{name}", exist_ok=True)
        f1 = np.asarray(r.box.f1_curve).mean(0)
        px = np.asarray(r.box.px)
        i = int(f1.argmax())
        out[name] = {"best_conf": float(px[i]), "mean_f1": float(f1[i]),
                     "f1_at_0.25": float(f1[int(np.abs(px - 0.25).argmin())]),
                     "f1_at_0.40": float(f1[int(np.abs(px - 0.40).argmin())])}
    return out


def latency():
    s = ort.InferenceSession(str(OX), providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, 640, 640).astype(np.float32)
    for _ in range(5):
        s.run(None, {"images": x})
    t = []
    for _ in range(30):
        a = time.perf_counter(); s.run(None, {"images": x}); t.append(time.perf_counter() - a)
    return {"device": "PC CPU (Ryzen 7 7800X3D), onnxruntime CPUExecutionProvider, batch1 640",
            "median_ms": float(np.median(t) * 1000), "note": "Hailo-8L/파이 성능이 아님"}


def calib():
    """사용 장면(위 시점 손에 든 장면) 위주 + 실제 사진. 학습 평가(val/test)에 쓰는 사진은 넣지 않는다."""
    d = H / "calib"
    d.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5)
    top = rd(R / "synth/hh_train.txt")
    oi = sorted(glob.glob(str(R / "datasets/oi13/images/train/*.jpg")))
    old = sorted(glob.glob("C:/fridge_project/v2/calib/*"))
    pick = rng.sample(top, 400) + rng.sample(oi, 400) + rng.sample(old, 224)
    man = []
    for i, p in enumerate(pick):
        p = p.replace(chr(92), "/")
        src = "hh_top" if "/handheld_top/" in p else ("openimages_train" if "/oi13/" in p else "v2_calib")
        dst = d / f"{i:04d}_{src}{Path(p).suffix.lower()}"
        shutil.copy2(p, dst)
        man.append({"file": dst.name, "source": p, "kind": src})
    (H / "calib_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return {"images": len(man), "hh_top": 400, "openimages_train": 400, "v2_calib": 224}


def reference():
    d = H / "hef_reference"
    (d / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    srcs = rng.sample(rd(R / "synth/hh_test.txt"), 12) + rng.sample(rd(R / "datasets/oi13/whole_test.txt"), 12)
    lb = LetterBox(new_shape=(640, 640), auto=False, scale_fill=False, scaleup=True, center=True)
    meta = []
    for i, p in enumerate(srcs):
        im = cv2.imread(p)
        t = lb(image=im)
        dst = d / "images" / f"{i:02d}.png"
        cv2.imwrite(str(dst), t)
        meta.append({"image": dst.name, "source": p.replace(chr(92), "/"), "original_hw": list(im.shape[:2]),
                     "prepared_sha256": sha(dst)})
    exp = {}
    for kind, w in (("pt", PT), ("onnx", OX)):
        m = YOLO(str(w), task="detect")
        recs = []
        for mm in meta:
            r = m.predict(source=str(d / "images" / mm["image"]), imgsz=640, conf=0.25, iou=0.7, max_det=300,
                          device="cpu", verbose=False)[0]
            recs.append({"image": mm["image"], "xyxy": r.boxes.xyxy.tolist(), "confidence": r.boxes.conf.tolist(),
                         "class_id": r.boxes.cls.to(torch.int64).tolist()})
        exp[kind] = recs
        (d / f"expected_{kind}.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
    same = sum(len(a["class_id"]) == len(b["class_id"]) and sorted(a["class_id"]) == sorted(b["class_id"])
               for a, b in zip(exp["pt"], exp["onnx"]))
    (d / "reference_manifest.json").write_text(json.dumps({
        "purpose": "HEF 출력 비교용 고정 입력. 정답(GT) 아님. 12장 위 시점 생성 장면(hh_test) + 12장 Open Images test 낱개",
        "preprocess": "OpenCV BGR 읽기 → Ultralytics LetterBox 640 (auto False, center True, 빈칸 114) → PNG. "
                      "ONNX 입력은 RGB, NCHW, float32, /255",
        "postprocess": {"conf": 0.25, "nms_iou": 0.7, "max_det": 300, "coords": "640 PNG 위 xyxy 픽셀"},
        "images": meta}, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"images": len(meta), "pt_dets": sum(len(r["class_id"]) for r in exp["pt"]),
            "onnx_dets": sum(len(r["class_id"]) for r in exp["onnx"]), "images_same_classes": same}


def main():
    H.mkdir(exist_ok=True)
    info = {"model": "YOLOv8s V5", "pt_sha256": sha(PT), "onnx_sha256": sha(OX)}
    info["graph"] = graph_info(); print("graph ok", flush=True)
    info["calib"] = calib(); print("calib ok", flush=True)
    info["reference"] = reference(); print("reference", info["reference"], flush=True)
    info["latency"] = latency(); print("latency", info["latency"], flush=True)
    info["threshold"] = threshold(); print("threshold", info["threshold"], flush=True)
    (H / "handoff_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("HANDOFF_DONE", flush=True)


if __name__ == "__main__":
    main()
