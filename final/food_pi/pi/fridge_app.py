#!/usr/bin/env python3
"""냉장고 식재료 검출 + 추적 + 넣음/뺌 + 재고 + 유통기한 + 알레르기 표시 (파이 5 / Hailo 8L).

hailo-apps(읽기 전용으로 import)의 HailoInfer, ByteTracker, 입력/표시 도구를 재사용한다.
HEF/라벨만 바꾸면 우리 15종 모델로 교체된다.

예) COCO 8L 모델로 파이 카메라, 창 없이 20초:
  ~/hailo-apps/venv_hailo_apps/bin/python ~/fridge/fridge_app.py \
     -n /usr/share/hailo-models/yolov8s_h8l.hef -i rpi --no-display -t 20 --show-fps
교육용 시연이며 의료 조언이 아님.
"""
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from hailo_platform import HEF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path.home() / "hailo-apps"))

from hailo_apps.python.core.tracker.byte_tracker import BYTETracker  # noqa: E402
from hailo_apps.python.core.common.hailo_inference import HailoInfer  # noqa: E402
from hailo_apps.python.core.common.toolbox import (  # noqa: E402
    InputContext, VisualizationSettings, init_input_source, get_labels,
    preprocess, visualize, FrameRateTracker, stop_after_timeout,
)
from hailo_apps.python.core.common.defines import (  # noqa: E402
    MAX_INPUT_QUEUE_SIZE, MAX_OUTPUT_QUEUE_SIZE,
)
from hailo_apps.python.core.common.parser import get_standalone_parser  # noqa: E402
from hailo_apps.python.core.common.core import handle_and_resolve_args  # noqa: E402
from hailo_apps.python.core.common.hailo_logger import (  # noqa: E402
    get_logger, init_logging, level_from_args,
)
from hailo_apps.python.standalone_apps.object_detection.object_detection import infer  # noqa: E402
from hailo_apps.python.standalone_apps.object_detection.object_detection_post_process import (  # noqa: E402
    extract_detections, decode_multioutput_detections,
)

from fridge_logic import ShelfLife, GateCounter, ZoneCounter, Fridge  # noqa: E402

logger = get_logger(__name__)
APP_NAME = "object_detection"  # hailo-apps 설정 조회용 이름(자체 앱 이름 미등록)

# 프레임은 RGB (toolbox.visualize 가 나중에 BGR로 바꿈)
COLORS = {"O": (0, 200, 0), "T": (255, 200, 0), "X": (255, 0, 0)}
MARK_TEXT = {"O": "O", "T": "!", "X": "X"}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


class FridgeApp:
    def __init__(self, args, labels):
        self.args = args
        self.labels = labels
        self.config = {"visualization_params": {
            "score_thres": args.score_thres, "max_boxes_to_draw": 100}}
        self.tracker = BYTETracker(SimpleNamespace(
            track_thresh=0.1, track_buffer=30, match_thresh=0.9,
            aspect_ratio_thresh=2.0, min_box_area=100, mot20=False))
        shelf = ShelfLife(args.shelf)
        profile = {}
        if args.profile and os.path.exists(args.profile):
            with open(args.profile, encoding="utf-8") as f:
                profile = json.load(f)
        self.user_id = profile.get("user_id", "unknown")
        self.mode = args.mode
        if self.mode == "zone":
            self.gate = ZoneCounter((0, 0, 1, 1), (0, 0, 1, 1), min_age=3)
        else:
            self.gate = GateCounter(axis=args.gate_axis, pos=0, inside_side=args.inside_side,
                                    margin=args.margin, min_age=3)
        self.zone_mtime = None
        self.zone_norm = None
        self.last_zone_check = 0.0
        self.fridge = Fridge(shelf, self.gate, profile.get("allergies", []),
                             day_offset=args.day_offset)
        if args.seed:
            with open(args.seed, encoding="utf-8") as f:
                seed_items = json.load(f)
            seed_items = seed_items.get("items", seed_items) if isinstance(seed_items, dict) else seed_items
            n = self.fridge.seed(seed_items)
            logger.info(f"seed inventory: {n} items -> {self.fridge.inventory.counts()}")
        self.last_inject_check = 0.0
        self.inject_done = 0
        if args.inject and os.path.exists(args.inject):
            # 시작 전에 있던 줄은 다시 처리하지 않는다
            with open(args.inject, encoding="utf-8") as f:
                self.inject_done = len(f.read().splitlines())
        self.gate_ready = False
        self.frame_idx = 0
        self.last_json = 0.0
        self.recent_events = []
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    # --- 한 프레임 처리 -----------------------------------------------
    def on_result(self, frame, results):
        h, w = frame.shape[:2]
        if self.mode == "zone":
            self.reload_zones_if_changed(h, w)
        elif not self.gate_ready:
            span = h if self.args.gate_axis == "y" else w
            self.gate.pos = self.args.gate_pos * span
            self.gate_ready = True
        self.frame_idx += 1

        if isinstance(results, dict):
            det = decode_multioutput_detections(frame, results, self.config)
        else:
            det = extract_detections(frame, results, self.config)
        boxes = det["detection_boxes"]
        scores = det["detection_scores"]
        classes = det["detection_classes"]

        dets = np.array([[*b, s] for b, s in zip(boxes, scores)], dtype=float) \
            if boxes else np.zeros((0, 5), dtype=float)
        tracks = self.tracker.update(dets)

        obs, draw_items = [], []
        for t in tracks:
            tb = t.tlbr
            best, best_iou = None, 0.3
            for i, b in enumerate(boxes):
                v = iou(tb, b)
                if v > best_iou:
                    best, best_iou = i, v
            if best is None:
                continue
            ci = int(classes[best])
            cls = self.labels[ci] if ci < len(self.labels) else f"class{ci}"
            cx, cy = (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2
            obs.append((t.track_id, cls, (cx, cy)))
            draw_items.append((t.track_id, cls, float(scores[best]), tb))

        events = self.fridge.step(obs) + self.read_injections()
        for ev in events:
            self.recent_events.append(ev)
            self.recent_events = self.recent_events[-20:]
            with open(self.args.events_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            logger.info(f"EVENT {ev['type']} {ev['cls']} (track {ev['track_id']})")

        self.draw(frame, draw_items, h, w)
        self.write_json(draw_items)
        return frame

    # --- 직접 넣음/뺌 (inject.jsonl, 시연·서버 시험용) ------------------------
    def read_injections(self):
        """--inject 파일에 새 줄이 생기면 처리. 한 줄 예: {"type": "in", "cls": "eggplant"}"""
        if not self.args.inject:
            return []
        now = time.time()
        if now - self.last_inject_check < 1.0:
            return []
        self.last_inject_check = now
        try:
            with open(self.args.inject, encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError:
            return []
        if len(lines) < self.inject_done:      # 파일이 비워졌으면 처음부터
            self.inject_done = 0
        out = []
        for line in lines[self.inject_done:]:
            try:
                req = json.loads(line)
                etype, cls = req["type"], req["cls"]
                if etype not in ("in", "out") or cls not in self.labels:
                    raise ValueError("type은 in/out, cls는 라벨 이름")
                out.append(self.fridge.manual(etype, cls))
            except Exception as e:
                logger.warning(f"inject 줄 무시({e}): {line[:80]}")
        self.inject_done = len(lines)
        return out

    # --- 구역(zone.json) 실시간 다시 읽기 -----------------------------------
    def reload_zones_if_changed(self, h, w):
        now = time.time()
        first = self.zone_norm is None
        if not first and now - self.last_zone_check < 1.0:
            return
        self.last_zone_check = now
        path = self.args.zone
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = None
        if not first and mtime == self.zone_mtime and self.zone_norm is not None:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            outer, inner = data["outer"], data["inner"]
            assert len(outer) == 4 and len(inner) == 4
            self.zone_norm = (outer, inner)
            self.zone_mtime = mtime
            logger.info(f"zone loaded: outer={outer} inner={inner}")
        except Exception as e:  # 파일이 없거나 잘못되면 기본값/이전 값 유지
            if self.zone_norm is None:
                self.zone_norm = ([0.08, 0.10, 0.92, 0.40], [0.08, 0.60, 0.92, 0.92])
            logger.warning(f"zone.json 읽기 실패({e}); 이전/기본 구역 사용")
        o, i = self.zone_norm
        px = lambda r: (r[0] * w, r[1] * h, r[2] * w, r[3] * h)  # noqa: E731
        self.gate.set_zones(px(o), px(i))
        if not first:
            # 구역이 바뀌면 진행 중이던 추적의 '마지막 구역' 기록이 새 구역과 맞지 않으므로 초기화
            self.gate.tracks.clear()

    # --- 화면 ------------------------------------------------------------
    def draw(self, frame, draw_items, h, w):
        if self.mode == "zone":
            o, i = self.gate.outer, self.gate.inner
            cv2.rectangle(frame, (int(o[0]), int(o[1])), (int(o[2]), int(o[3])), (0, 200, 255), 2)
            cv2.putText(frame, "OUTSIDE", (int(o[0]) + 4, int(o[1]) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            cv2.rectangle(frame, (int(i[0]), int(i[1])), (int(i[2]), int(i[3])), (0, 255, 120), 2)
            cv2.putText(frame, "INSIDE (fridge)", (int(i[0]) + 4, int(i[1]) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
        elif self.args.gate_axis == "y":
            p = int(self.gate.pos)
            cv2.line(frame, (0, p), (w, p), (0, 255, 255), 2)
            cv2.putText(frame, "GATE (down = inside)" if self.args.inside_side == 1 else "GATE (up = inside)",
                        (5, max(15, p - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        else:
            p = int(self.gate.pos)
            cv2.line(frame, (p, 0), (p, h), (0, 255, 255), 2)
        shelf_on = self.args.shelf_life
        for tid, cls, score, tb in draw_items:
            x1, y1, x2, y2 = map(int, tb)
            if shelf_on:
                mark, _ = self.fridge.mark_for(cls)
                color, tag = COLORS[mark], f" {MARK_TEXT[mark]}"
            else:
                color, tag = (0, 200, 0), ""
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{cls} #{tid}{tag} {score*100:.0f}%",
                        (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        snap = self.fridge.snapshot()
        y = 18
        head = f"items:{len(snap['items'])}"
        if shelf_on:
            head = f"user:{self.user_id}  day+{self.args.day_offset:g}  " + head
        cv2.putText(frame, head, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if shelf_on:
            for row in snap["items"][:8]:
                y += 18
                rd = "-" if row["remaining_days"] is None else f"{row['remaining_days']:.1f}d"
                cv2.putText(frame, f"{MARK_TEXT[row['mark']]} {row['cls']} {rd} {row['reason']}",
                            (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[row["mark"]], 1)
        else:
            for cls, n in sorted(snap["inventory"].items())[:15]:  # 15종 모두 표시
                y += 18
                cv2.putText(frame, f"{cls} x{n}", (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1)
        cv2.putText(frame, "Educational demo - not medical advice",
                    (5, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # --- JSON 출력(팀 통합용) ---------------------------------------------
    def write_json(self, draw_items):
        now = time.time()
        if now - self.last_json < 1.0:
            return
        self.last_json = now
        snap = self.fridge.snapshot()
        shelf_on = self.args.shelf_life
        detections = []
        for tid, cls, score, tb in draw_items:
            d = {"cls": cls, "conf": round(score, 3), "track_id": tid,
                 "bbox": [int(v) for v in tb]}
            if shelf_on:
                d["mark"], d["reason"] = self.fridge.mark_for(cls)
            detections.append(d)
        if not shelf_on:
            # 신선도 끔(기본): 물건별로 번호, 종류, 넣은 시각만 보낸다
            snap["items"] = [{"item_id": r["item_id"], "cls": r["cls"],
                              "added_ts": r["added_ts"]} for r in snap["items"]]
        # 모든 클래스의 있음(1)/없음(0). 서버가 목록을 고정된 순서로 그리기 쉽게 한다.
        counts = snap["inventory"]
        presence = {name: (1 if counts.get(name, 0) > 0 else 0)
                    for name in self.labels if name != "unlabeled"}
        # frame_id: 팀 계획서(food_result 규격) 이름. frame은 이전 호환용으로 함께 둔다.
        out = {"ts": snap["ts"], "frame_id": self.frame_idx, "frame": self.frame_idx,
               "user_id": self.user_id,
               "presence": presence,
               "detections": detections, "inventory": snap["inventory"],
               "items": snap["items"], "recent_events": self.recent_events[-5:]}
        tmp = self.args.out_json + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        os.replace(tmp, self.args.out_json)


def parse_args():
    p = get_standalone_parser()
    p.description = "Fridge produce detection + tracking + inventory + shelf life"
    p.add_argument("--labels", "-l", type=str, default=None, help="클래스 이름 파일(한 줄에 하나). 없으면 COCO")
    p.add_argument("--score-thres", type=float, default=0.25)
    p.add_argument("--mode", choices=["zone", "line"], default="zone",
                   help="zone: 바깥/안쪽 구역 순서 판정(기본), line: 선 하나 판정")
    p.add_argument("--zone", default=str(HERE / "zone.json"), help="구역 설정 파일(실행 중 변경 가능)")
    p.add_argument("--gate-axis", choices=["x", "y"], default="y")
    p.add_argument("--gate-pos", type=float, default=0.5, help="입구 선 위치(프레임 비율 0~1)")
    p.add_argument("--inside-side", type=int, choices=[1, -1], default=1,
                   help="1: 선보다 큰 좌표 쪽이 냉장고 안")
    p.add_argument("--margin", type=int, default=15)
    p.add_argument("--inject", default=str(HERE / "inject.jsonl"),
                   help="직접 넣음/뺌 요청 파일. 한 줄에 {\"type\":\"in\",\"cls\":\"apple\"} (빈 문자열이면 끔)")
    p.add_argument("--seed", default=None,
                   help="시연용 시작 재고 JSON (예: seed_demo.json). 넣은 시각 = 지금 - days_ago일")
    p.add_argument("--shelf-life", action="store_true",
                   help="신선도(보관 기간 기준 O/세모/X) 켜기. 기본은 꺼짐(검출, 재고, 넣음/뺌만)")
    p.add_argument("--day-offset", type=float, default=0.0, help="시연용: 현재 시각에 더할 일수")
    p.add_argument("--shelf", default=str(HERE / "shelf_life.json"))
    p.add_argument("--profile", default=str(HERE / "profile_A.json"))
    p.add_argument("--out-json", default=str(HERE / "out" / "food_result.json"))
    p.add_argument("--events-log", default=str(HERE / "out" / "events.jsonl"))
    return p.parse_args()


def main():
    args = parse_args()
    init_logging(level=level_from_args(args))
    handle_and_resolve_args(args, APP_NAME)
    labels = get_labels(args.labels)
    app = FridgeApp(args, labels)

    input_context = InputContext(
        input_src=args.input, batch_size=args.batch_size,
        resolution=args.camera_resolution, frame_rate=args.frame_rate,
        video_unpaced=args.video_unpaced)
    input_context = init_input_source(input_context)
    vis = VisualizationSettings(
        output_dir=args.output_dir, save_stream_output=args.save_output,
        output_resolution=args.output_resolution, no_display=args.no_display)

    stop_event = threading.Event()
    fps_tracker = FrameRateTracker() if args.show_fps else None
    input_queue = queue.Queue(MAX_INPUT_QUEUE_SIZE)
    output_queue = queue.Queue(MAX_OUTPUT_QUEUE_SIZE)

    num_outputs = len(HEF(str(args.hef_path)).get_output_vstream_infos())
    output_type = "FLOAT32" if num_outputs > 1 else None
    hailo_inference = HailoInfer(args.hef_path, input_context.batch_size, output_type=output_type)
    height, width, _ = hailo_inference.get_input_shape()

    pre = threading.Thread(target=preprocess, args=(input_context, input_queue, width, height, None, stop_event),
                           name="preprocess-thread")
    inf = threading.Thread(target=infer, args=(hailo_inference, input_queue, output_queue, stop_event),
                           name="infer-thread")
    pre.start()
    inf.start()
    if fps_tracker:
        fps_tracker.start()
    if args.time_to_run is not None:
        threading.Thread(target=stop_after_timeout, args=(stop_event, args.time_to_run),
                         daemon=True, name="timer-thread").start()
    try:
        visualize(input_context, vis, output_queue, app.on_result, fps_tracker, stop_event)
    finally:
        stop_event.set()
        pre.join()
        inf.join()
    if fps_tracker:
        logger.info(fps_tracker.frame_rate_summary())
    logger.info(f"final inventory: {app.fridge.inventory.counts()}")


if __name__ == "__main__":
    main()
