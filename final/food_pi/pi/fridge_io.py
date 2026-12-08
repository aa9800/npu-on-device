"""음식 파이 앱의 파일 입출력 (Hailo/카메라와 무관, 순수 파이썬).

- ZoneFile          : zone.json 을 바뀔 때만 다시 읽고 검증. 잘못되면 이전/기본 구역 유지
- zones_to_px       : 비율 구역 -> 픽셀 구역
- write_json_atomic : 임시 파일에 쓰고 바꿔치기(서버가 반쯤 쓰인 파일을 읽지 않게)
- append_jsonl      : 이벤트 한 줄 추가
- build_food_result : 서버 파이로 보내는 food_result.json 내용
"""
import json
import logging
import os

DEFAULT_ZONES = ([0.08, 0.10, 0.92, 0.40], [0.08, 0.60, 0.92, 0.92])


def _parse_rect(name, r):
    if not isinstance(r, list) or len(r) != 4:
        raise ValueError(f"{name}: 숫자 4개 [x1, y1, x2, y2] 가 아님: {r!r}")
    for v in r:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name}: 숫자가 아닌 좌표: {r!r}")
        # 범위 비교는 NaN/무한대도 거르고, 아주 큰 정수도 float 변환 없이 비교한다
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{name}: 0~1 범위 밖: {r!r}")
    if not (r[0] < r[2] and r[1] < r[3]):
        raise ValueError(f"{name}: x1<x2, y1<y2 가 아님: {r!r}")
    return list(r)


def parse_zones(data):
    """zone.json 내용 -> (outer, inner). 잘못되면 ValueError."""
    if not isinstance(data, dict) or "outer" not in data or "inner" not in data:
        raise ValueError("outer/inner 키가 없음")
    return _parse_rect("outer", data["outer"]), _parse_rect("inner", data["inner"])


class ZoneFile:
    """zone.json 을 interval 초마다 확인해 파일이 바뀌었을 때만 다시 읽는다
    (수정 시각(ns)·inode·크기 중 하나라도 바뀌면 바뀐 것으로 본다).

    읽기/검증에 실패하면 경고를 남기고 이전 구역(처음이면 기본 구역)을 유지한다.
    실패한 파일도 이 서명을 기억하므로, 같은 파일을 매번 다시 읽어 경고를 반복하지 않는다.
    """

    def __init__(self, path, log=None, interval=1.0, default=DEFAULT_ZONES):
        self.path = path
        self.log = log or logging.getLogger(__name__)
        self.interval = interval
        self.default = default
        self.norm = None
        self.sig = None
        self.last_check = None

    def poll(self, now):
        """현재 구역 (outer, inner) 비율 좌표를 돌려준다."""
        if self.norm is not None and now - self.last_check < self.interval:
            return self.norm
        self.last_check = now
        try:
            st = os.stat(self.path)
            sig = (st.st_mtime_ns, st.st_ino, st.st_size)
        except OSError:
            sig = None
        if self.norm is not None and sig == self.sig:
            return self.norm
        self.sig = sig
        try:
            with open(self.path, encoding="utf-8") as f:
                self.norm = parse_zones(json.load(f))
            self.log.info(f"zone loaded: outer={self.norm[0]} inner={self.norm[1]}")
        except (OSError, ValueError) as e:
            if self.norm is None:
                self.norm = self.default
            self.log.warning(f"zone.json 읽기 실패({e}); 이전/기본 구역 사용")
        return self.norm


def zones_to_px(norm, w, h):
    px = lambda r: (r[0] * w, r[1] * h, r[2] * w, r[3] * h)  # noqa: E731
    return px(norm[0]), px(norm[1])


def ensure_parent_dir(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def write_json_atomic(path, obj):
    ensure_parent_dir(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def append_jsonl(path, obj):
    ensure_parent_dir(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def build_food_result(fridge, labels, frame_idx, user_id, draw_items, recent_events, shelf_on):
    """draw_items: [(track_id, cls, score, (x1, y1, x2, y2)), ...]"""
    snap = fridge.snapshot()
    detections = []
    for tid, cls, score, tb in draw_items:
        d = {"cls": cls, "conf": round(score, 3), "track_id": tid,
             "bbox": [int(v) for v in tb]}
        if shelf_on:
            d["mark"], d["reason"] = fridge.mark_for(cls)
        detections.append(d)
    if not shelf_on:
        # 신선도 끔(기본): 물건별로 번호, 종류, 넣은 시각만 보낸다
        snap["items"] = [{"item_id": r["item_id"], "cls": r["cls"],
                          "added_ts": r["added_ts"]} for r in snap["items"]]
    # 모든 클래스의 있음(1)/없음(0). 서버가 목록을 고정된 순서로 그리기 쉽게 한다.
    counts = snap["inventory"]
    presence = {name: (1 if counts.get(name, 0) > 0 else 0)
                for name in labels if name != "unlabeled"}
    # frame_id: 팀 계획서(food_result 규격) 이름. frame은 이전 호환용으로 함께 둔다.
    return {"ts": snap["ts"], "frame_id": frame_idx, "frame": frame_idx,
            "user_id": user_id,
            "presence": presence,
            "detections": detections, "inventory": snap["inventory"],
            "items": snap["items"], "recent_events": recent_events[-5:]}
