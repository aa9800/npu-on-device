"""냉장고 투입/꺼냄 이벤트 판정 (검출기 출력 → 이벤트). 모델·장치와 무관한 순수 파이썬.

사용 예 (프레임마다):
    ev = InsertionDetector(names=CLASSES, frame_h=640)
    for frame in camera:
        dets = run_model(frame)            # [(class_id, conf, x1, y1, x2, y2), ...]  픽셀 좌표
        for e in ev.update(dets, t=time.time()):
            print(e)                       # {'event': 'in'|'out', 'class': 'apple', 'conf': 0.81, ...}

판정 규칙(기본값은 실제 영상으로 다시 맞춰야 함)
- 한 프레임 검출을 믿지 않는다. 같은 클래스가 최근 window 프레임 중 min_hits 번 이상 conf>=conf_th 로 보이면 '트랙'으로 인정.
- 카메라가 위에서 아래를 본다. 물건이 화면 'inside_edge' 쪽(기본 아래쪽)으로 이동하다 사라지면 'in',
  그 반대면 'out'. 어느 쪽이 냉장고 안쪽인지는 설치 방향에 따라 바꾼다(inside_edge='bottom'|'top'|'left'|'right').
- 같은 클래스 이벤트는 cooldown 초 안에 중복 발행하지 않는다.
"""
from collections import deque


class InsertionDetector:
    def __init__(self, names, frame_h=640, frame_w=640, conf_th=0.40, window=8, min_hits=3,
                 lost_frames=4, min_travel=0.15, inside_edge="bottom", cooldown=2.0):
        self.names, self.H, self.W = names, frame_h, frame_w
        self.conf_th, self.window, self.min_hits = conf_th, window, min_hits
        self.lost_frames, self.min_travel, self.inside_edge, self.cooldown = lost_frames, min_travel, inside_edge, cooldown
        self.hist = {}          # class_id -> deque[(t, conf, cx, cy) | None]
        self.last_emit = {}

    def _pos(self, cx, cy):
        """inside_edge 쪽으로 갈수록 1 에 가까운 0~1 위치."""
        return {"bottom": cy / self.H, "top": 1 - cy / self.H,
                "right": cx / self.W, "left": 1 - cx / self.W}[self.inside_edge]

    def update(self, dets, t):
        best = {}
        for c, conf, x1, y1, x2, y2 in dets:
            if conf >= self.conf_th and conf > best.get(int(c), (0,))[0]:
                best[int(c)] = (conf, (x1 + x2) / 2, (y1 + y2) / 2)
        events = []
        for c in set(self.hist) | set(best):
            h = self.hist.setdefault(c, deque(maxlen=self.window + self.lost_frames))
            h.append((t, *best[c]) if c in best else None)
            seen = [x for x in h if x is not None]
            recent_missing = all(x is None for x in list(h)[-self.lost_frames:]) and len(h) >= self.lost_frames
            if len(seen) >= self.min_hits and recent_missing:
                p0, p1 = self._pos(*seen[0][2:]), self._pos(*seen[-1][2:])
                move = p1 - p0
                if abs(move) >= self.min_travel and t - self.last_emit.get(c, -1e9) >= self.cooldown:
                    events.append({"event": "in" if move > 0 else "out", "class_id": c, "class": self.names[c],
                                   "conf": max(x[1] for x in seen), "frames": len(seen), "t": t})
                    self.last_emit[c] = t
                h.clear()
            elif not seen:
                h.clear()
        return events


if __name__ == "__main__":  # 간단한 자기 점검: 사과가 위에서 아래로 지나가면 'in' 1건
    names = ["apple"]
    ev = InsertionDetector(names)
    out = []
    for k in range(12):
        dets = [(0, 0.8, 300, 40 + 40 * k, 360, 100 + 40 * k)] if k < 8 else []
        out += ev.update(dets, t=k * 0.1)
    assert len(out) == 1 and out[0]["event"] == "in", out
    print("self-test ok:", out)
