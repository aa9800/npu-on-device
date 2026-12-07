"""냉장고 투입/꺼냄 이벤트 판정 (검출기 출력 → 이벤트). 모델·장치와 무관한 순수 파이썬.

사용 예 (프레임마다):
    ev = InsertionDetector(names=CLASSES, frame_h=640)
    for frame in camera:
        dets = run_model(frame)            # [(class_id, conf, x1, y1, x2, y2), ...]  픽셀 좌표, class_id 0~14
        for e in ev.update(dets, t=time.time()):
            print(e)                       # {'event': 'in'|'out', 'class': 'apple', 'conf': 0.81, ...}

판정 규칙(기본값은 추정값이며 실제 영상으로 다시 맞춰야 함)
- 클래스마다 '트랙' 하나를 둔다. conf>=conf_th 인 검출이 보이면 트랙에 위치를 쌓는다.
- lost_frames 프레임 연속으로 안 보이면 트랙을 끝낸다. 끝날 때
  (1) 관측이 min_hits 번 이상이고 (2) 처음 위치에서 마지막 위치까지 inside_edge 쪽으로 min_travel(화면 비율) 이상
  움직였으면 'in', 반대로 움직였으면 'out' 이벤트를 낸다. 조건이 안 되면 이벤트 없이 버린다.
  트랙 전체(처음~마지막)를 보므로 천천히 움직여도 놓치지 않는다. 끊긴 관측끼리는 이어 붙이지 않는다.
- 카메라가 위에서 아래를 본다. 어느 쪽이 냉장고 안쪽인지는 설치 방향에 따라 inside_edge 로 정한다
  ('bottom'|'top'|'left'|'right').
- 같은 클래스 이벤트는 cooldown 초 안에 중복 발행하지 않는다.
- 한계: 같은 클래스 두 개가 동시에 움직이면 하나로 본다(클래스당 가장 확신 높은 검출 하나만 추적).
"""


class InsertionDetector:
    def __init__(self, names, frame_h=640, frame_w=640, conf_th=0.40, min_hits=3,
                 lost_frames=4, min_travel=0.15, inside_edge="bottom", cooldown=2.0):
        self.names, self.H, self.W = names, frame_h, frame_w
        self.conf_th, self.min_hits, self.lost_frames = conf_th, min_hits, lost_frames
        self.min_travel, self.inside_edge, self.cooldown = min_travel, inside_edge, cooldown
        self.tracks = {}        # class_id -> {"obs": [(t, conf, cx, cy)], "missing": int}
        self.last_emit = {}

    def _pos(self, cx, cy):
        """inside_edge 쪽으로 갈수록 1 에 가까운 0~1 위치."""
        return {"bottom": cy / self.H, "top": 1 - cy / self.H,
                "right": cx / self.W, "left": 1 - cx / self.W}[self.inside_edge]

    def _finish(self, c, tr, t):
        obs = tr["obs"]
        if len(obs) < self.min_hits:
            return None
        move = self._pos(*obs[-1][2:]) - self._pos(*obs[0][2:])
        if abs(move) < self.min_travel or t - self.last_emit.get(c, -1e9) < self.cooldown:
            return None
        self.last_emit[c] = t
        return {"event": "in" if move > 0 else "out", "class_id": c, "class": self.names[c],
                "conf": max(o[1] for o in obs), "frames": len(obs), "travel": round(move, 3), "t": t}

    def update(self, dets, t):
        best = {}
        for c, conf, x1, y1, x2, y2 in dets:
            c = int(c)
            if conf >= self.conf_th and conf > best.get(c, (0,))[0]:
                best[c] = (conf, (x1 + x2) / 2, (y1 + y2) / 2)
        events = []
        for c, (conf, cx, cy) in best.items():
            tr = self.tracks.setdefault(c, {"obs": [], "missing": 0})
            tr["obs"].append((t, conf, cx, cy))
            tr["missing"] = 0
        for c in list(self.tracks):
            if c in best:
                continue
            tr = self.tracks[c]
            tr["missing"] += 1
            if tr["missing"] >= self.lost_frames:
                e = self._finish(c, tr, t)
                if e:
                    events.append(e)
                del self.tracks[c]
        return events


if __name__ == "__main__":
    names = ["apple"]

    def run(seq):
        ev, out = InsertionDetector(names), []
        for k, d in enumerate(seq):
            out += ev.update(d, t=k * 0.1)
        return out

    box = lambda y: [(0, 0.8, 300, y, 360, y + 60)]
    # 1) 빠르게 위→아래: in 1건
    r = run([box(40 + 40 * k) for k in range(8)] + [[]] * 5)
    assert len(r) == 1 and r[0]["event"] == "in", r
    # 2) 천천히 40프레임 동안 400px 이동: in 1건 (예전 구현은 놓쳤음)
    r = run([box(40 + 10 * k) for k in range(40)] + [[]] * 5)
    assert len(r) == 1 and r[0]["event"] == "in", r
    # 3) 2회 관측 → 4회 미검출 → 먼 곳 1회 → 미검출: 이벤트 없음 (끊긴 관측을 잇지 않음)
    r = run([box(40), box(60)] + [[]] * 4 + [box(500)] + [[]] * 5)
    assert r == [], r
    # 4) 아래→위: out 1건
    r = run([box(500 - 40 * k) for k in range(8)] + [[]] * 5)
    assert len(r) == 1 and r[0]["event"] == "out", r
    print("self-test ok (4 cases)")
