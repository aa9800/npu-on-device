"""ONNX 의 최종 출력 [1, 19, 8400] → 검출 목록. **PC 에서 ONNX 를 확인할 때만** 쓴다.

19 = 4(cx, cy, w, h; 640 입력 픽셀) + 15 클래스 점수(시그모이드 적용됨). 이 형식은 ONNX 끝단(DFL·좌표 디코딩 이후)이다.
HEF 출력에는 그대로 쓰지 않는다:
- Hailo NMS 포함으로 컴파일하면(기본 권장) 클래스별 [ymin,xmin,ymax,xmax,score] (보통 0~1) 가 나온다 → ×640 해서 xyxy 로 바꾼다.
- 6개 Conv 말단에서 NMS 없이 잘라 컴파일하면 원시 헤드 텐서가 나와 DFL·앵커 디코딩이 따로 필요하다(이 파일은 그 디코딩을 하지 않는다).

실행 예(PC):  python postprocess_raw.py ../model/best.onnx ../hef_reference/images/00.png --conf 0.25
기대 출력(hef_reference/expected_onnx.json)과 비교할 때는 conf 0.25 를 쓴다.
"""
import sys

import numpy as np


def letterbox(img, size=640):
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def nms(boxes, scores, iou=0.7):
    order, keep = scores.argsort()[::-1], []
    while len(order):
        i = order[0]; keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        b = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        order = order[1:][inter / (a + b - inter + 1e-9) < iou]
    return keep


def decode(out, conf=0.40, iou=0.7, max_det=300):
    """out: (1,19,8400) → [(class_id, conf, x1, y1, x2, y2)] 640 입력 좌표. 클래스별 NMS."""
    p = out[0].T                                   # (8400, 19)
    cls, sc = p[:, 4:].argmax(1), p[:, 4:].max(1)
    m = sc >= conf
    p, cls, sc = p[m], cls[m], sc[m]
    xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
    xyxy = np.clip(xyxy, 0, 640)  # Ultralytics 와 같이 입력 범위로 자름
    res = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        for k in nms(xyxy[idx], sc[idx], iou):
            j = idx[k]; res.append((int(c), float(sc[j]), *map(float, xyxy[j])))
    return sorted(res, key=lambda r: -r[1])[:max_det]


if __name__ == "__main__":
    import cv2
    import onnxruntime as ort
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx"); ap.add_argument("image"); ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    img = cv2.imread(a.image)
    lb, r, left, top = letterbox(img)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    for d in decode(sess.run(None, {"images": x})[0], conf=a.conf):
        print(d)
