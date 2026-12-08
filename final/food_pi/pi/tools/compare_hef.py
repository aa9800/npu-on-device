#!/usr/bin/env python3
"""파이에서 실행: HEF(NMS 포함)로 ref24 이미지를 추론하고 ONNX 기대 출력과 비교한다.

사용: python3 tools/compare_hef.py <hef 경로> <expected json> [출력 json]
  예) python3 ~/fridge/tools/compare_hef.py ~/fridge/models/fridge15_v5s_yolov8s_h8l.hef ~/fridge/ref24/expected_onnx.json

- 입력: ref24/images/*.png (이미 640 letterbox). BGR->RGB, uint8 그대로(HEF 안에서 /255).
- HEF NMS 출력 좌표 순서는 추측하지 않는다: [y1,x1,y2,x2] 와 [x1,y1,x2,y2] 두 해석을 모두 계산해 보고
  더 잘 맞는 쪽을 알려 준다.
- 매칭 기준: 같은 클래스, IoU >= 0.5, 1:1 최대 대응(순서 무관). 기대 검출이 50개 넘는 무더기 사진은 따로 집계.
- 이것은 양자화 전후 일치도 점검이지 정답(GT) 정확도가 아니다.
"""
import json
import sys
import time
from pathlib import Path

CONF = 0.25
IOU_THR = 0.5   # 매칭 기준(같은 클래스, IoU >= 0.5). 고정값.


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match(exp, got):
    """exp/got: list of (cls, box). 같은 클래스, IoU >= IOU_THR 인 1:1 대응의 최대 개수.

    검출 순서와 무관하도록 이분 매칭의 증가 경로(BFS)로 구한다(외부 패키지 없음).
    """
    adj = [[j for j, (c2, b2) in enumerate(got) if c2 == c and iou(b, b2) >= IOU_THR]
           for c, b in exp]
    got_of = [None] * len(exp)   # 기대 i 에 대응한 HEF 검출 j
    exp_of = [None] * len(got)   # HEF 검출 j 에 대응한 기대 i
    n = 0
    for s in range(len(exp)):
        prev, queue, free = {}, [s], None
        for i in queue:          # 반복 중에 queue 가 늘어난다(BFS)
            for j in adj[i]:
                if j in prev:
                    continue
                prev[j] = i
                if exp_of[j] is None:
                    free = j
                    break
                queue.append(exp_of[j])
            if free is not None:
                break
        if free is None:
            continue
        j = free
        while j is not None:     # 경로를 거꾸로 따라가며 대응을 바꾼다
            i = prev[j]
            j_old = got_of[i]
            got_of[i], exp_of[j] = j, i
            j = j_old
        n += 1
    return n


def parse(raw, order):
    import numpy as np
    dets = []
    for cid, arr in enumerate(raw):
        arr = np.asarray(arr)
        if arr.size == 0:
            continue
        for d in arr.reshape(-1, 5):
            if d[4] < CONF:
                continue
            if order == "yxyx":
                box = [d[1] * 640, d[0] * 640, d[3] * 640, d[2] * 640]
            else:
                box = [d[0] * 640, d[1] * 640, d[2] * 640, d[3] * 640]
            dets.append((cid, box, float(d[4])))
    return dets


def main():
    # Hailo/OpenCV/NumPy 는 추론에만 필요하다(match 는 이것 없이 시험할 수 있게 여기서 읽는다).
    import cv2
    import numpy as np
    from hailo_platform import (HEF, VDevice, ConfigureParams, HailoStreamInterface,
                                InputVStreamParams, OutputVStreamParams, InferVStreams, FormatType)

    hef_path, exp_path = sys.argv[1], sys.argv[2]
    out_path = sys.argv[3] if len(sys.argv) > 3 else str(Path(exp_path).with_name("hef_" + Path(hef_path).stem + ".json"))
    img_dir = Path(exp_path).parent / "images"
    expected = json.load(open(exp_path, encoding="utf-8"))
    hef = HEF(hef_path)
    in_info = hef.get_input_vstream_infos()[0]
    out_info = hef.get_output_vstream_infos()[0]
    print("input:", in_info.name, in_info.shape, "| output:", out_info.name, out_info.shape)

    results, times = [], []
    with VDevice() as target:
        cp = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
        ng = target.configure(hef, cp)[0]
        ip = InputVStreamParams.make(ng, format_type=FormatType.UINT8)
        op = OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)
        with InferVStreams(ng, ip, op) as pipe, ng.activate(ng.create_params()):
            for e in expected:
                img = cv2.cvtColor(cv2.imread(str(img_dir / e["image"])), cv2.COLOR_BGR2RGB)
                t = time.perf_counter()
                res = pipe.infer({in_info.name: np.expand_dims(img, 0).astype(np.uint8)})
                times.append(time.perf_counter() - t)
                raw = res[out_info.name][0]
                results.append((e, raw))

    summary = {}
    for order in ("yxyx", "xyxy"):
        tot_e = tot_g = tot_m = 0
        crowd = [0, 0, 0]
        per = []
        for e, raw in results:
            exp = list(zip(e["class_id"], e["xyxy"]))
            got = parse(raw, order)
            m = match(exp, [(c, b) for c, b, _ in got])
            per.append((e["image"], len(exp), len(got), m))
            if len(exp) > 50:
                crowd[0] += len(exp); crowd[1] += len(got); crowd[2] += m
            else:
                tot_e += len(exp); tot_g += len(got); tot_m += m
        summary[order] = {"expected": tot_e, "hef": tot_g, "matched": tot_m,
                          "match_rate": round(tot_m / tot_e, 4) if tot_e else None,
                          "crowd_expected_hef_matched": crowd, "per_image": per}
        print(f"[{order}] 일반 사진: 기대 {tot_e}, HEF {tot_g}, 대응 {tot_m} "
              f"({100 * tot_m / max(1, tot_e):.1f}%) | 무더기 사진(기대>50): {crowd}")
    best = max(summary, key=lambda k: summary[k]["matched"])
    print("더 잘 맞는 좌표 해석:", best)
    print("이미지별 [이름, 기대, HEF, 대응]:")
    for row in summary[best]["per_image"]:
        print("  ", row)
    print(f"HEF 추론 시간(1장, 동기 호출): 평균 {1000 * np.mean(times):.1f} ms, 중앙값 {1000 * np.median(times):.1f} ms")

    dets_out = []
    for e, raw in results:
        d = parse(raw, best)
        # numpy float32/int 값은 JSON으로 저장되지 않으므로 파이썬 float/int로 바꾼다
        dets_out.append({"image": e["image"], "xyxy": [[round(float(v), 2) for v in b] for _, b, _ in d],
                         "confidence": [round(float(s), 4) for _, _, s in d], "class_id": [int(c) for c, _, _ in d]})
    json.dump({"hef": hef_path, "coord_order_used": best, "summary": {k: {kk: vv for kk, vv in v.items() if kk != "per_image"} for k, v in summary.items()},
               "latency_ms_mean": float(1000 * np.mean(times)), "detections": dets_out},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
