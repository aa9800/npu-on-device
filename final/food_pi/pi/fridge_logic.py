"""냉장고 판정 로직 (모델/Hailo와 무관, 순수 파이썬).

- GateCounter : 추적된 물체가 입구 선을 지나가는 방향으로 넣음(in)/뺌(out) 이벤트 생성
- Inventory   : 클래스별 재고(넣은 시각 포함). 뺄 때는 가장 오래된 것부터 제거
- ShelfLife   : 클래스별 참고 보관 일수 -> ok / warn / expired / unknown
- judge       : 알레르기(최우선) + 신선도 -> O / 세모(warn) / X

주의: shelf_life.json 의 일수는 임시값(검증 전). 교육용 시연이며 의료 조언이 아님.
"""
import json
import time
from collections import Counter, deque

SECONDS_PER_DAY = 86400.0


class ShelfLife:
    def __init__(self, path=None, days=None, warn_ratio=0.3):
        if path:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            days = data.get("days", {})
            warn_ratio = data.get("warn_ratio", warn_ratio)
        self.days = dict(days or {})
        self.warn_ratio = warn_ratio

    def status(self, cls, added_ts, now):
        """returns (state, remaining_days or None). state: ok/warn/expired/unknown"""
        d = self.days.get(cls)
        if d is None:
            return "unknown", None
        total = d * SECONDS_PER_DAY
        remain = added_ts + total - now
        remain_days = remain / SECONDS_PER_DAY
        if remain <= 0:
            return "expired", remain_days
        if remain <= total * self.warn_ratio:
            return "warn", remain_days
        return "ok", remain_days


def judge(cls, state, allergies):
    """알레르기가 최우선. returns (mark, reason). mark: 'O' / 'T'(세모) / 'X'"""
    if cls in set(allergies or []):
        return "X", "allergy"
    if state == "expired":
        return "X", "expired"
    if state == "warn":
        return "T", "expiring"
    if state == "unknown":
        return "T", "unknown"
    return "O", "ok"


class Inventory:
    def __init__(self):
        self.items = []
        self._next_id = 1

    def add(self, cls, ts):
        item = {"item_id": self._next_id, "cls": cls, "added_ts": ts}
        self._next_id += 1
        self.items.append(item)
        return item

    def remove(self, cls):
        """가장 오래된 해당 클래스 1개 제거. 없으면 None."""
        cands = [it for it in self.items if it["cls"] == cls]
        if not cands:
            return None
        oldest = min(cands, key=lambda it: it["added_ts"])
        self.items.remove(oldest)
        return oldest

    def counts(self):
        return dict(Counter(it["cls"] for it in self.items))


class GateCounter:
    """입구 선(축 axis, 위치 pos 픽셀)을 지나가는 방향으로 이벤트를 만든다.

    inside_side=+1 : 좌표가 pos 보다 큰 쪽이 냉장고 안. (바깥 -> 안 = in)
    margin         : 선 근처 떨림 방지(이만큼 벗어나야 쪽을 바꾼 것으로 인정)
    min_age        : 추적이 이만큼(프레임) 이어져야 이벤트 인정
    lost_frames    : 이만큼 안 보이면 추적 기록 삭제
    한계: 추적 ID가 건너가는 도중 바뀌면 이벤트를 놓친다(발표/보고서에 명시).
    """

    def __init__(self, axis="y", pos=240, inside_side=1, margin=15,
                 min_age=3, lost_frames=30, min_votes=2):
        self.axis = axis
        self.pos = pos
        self.inside_side = inside_side
        self.margin = margin
        self.min_age = min_age
        self.lost_frames = lost_frames
        self.min_votes = min_votes
        self.tracks = {}
        self.frame_idx = 0

    def _coord(self, center):
        return center[1] if self.axis == "y" else center[0]

    def update(self, observations, ts):
        """observations: [(track_id, cls, (cx, cy)), ...] -> 이벤트 리스트"""
        self.frame_idx += 1
        events = []
        seen = set()
        for tid, cls, center in observations:
            seen.add(tid)
            tr = self.tracks.setdefault(
                tid, {"side": None, "age": 0, "votes": Counter(), "last": 0})
            tr["age"] += 1
            tr["last"] = self.frame_idx
            tr["votes"][cls] += 1
            c = self._coord(center)
            off = c - self.pos
            if abs(off) <= self.margin:
                continue
            side = 1 if off > 0 else -1
            if tr["side"] is None:
                tr["side"] = side
                continue
            if side != tr["side"]:
                tr["side"] = side
                best_cls, n = tr["votes"].most_common(1)[0]
                if tr["age"] >= self.min_age and n >= self.min_votes:
                    etype = "in" if side == self.inside_side else "out"
                    events.append({"ts": ts, "type": etype, "cls": best_cls,
                                   "track_id": tid})
        for tid in [t for t, tr in self.tracks.items()
                    if self.frame_idx - tr["last"] > self.lost_frames]:
            del self.tracks[tid]
        return events


def _in_rect(rect, c):
    x1, y1, x2, y2 = rect
    return x1 <= c[0] <= x2 and y1 <= c[1] <= y2


def _rect_center(rect):
    return ((rect[0] + rect[2]) / 2.0, (rect[1] + rect[3]) / 2.0)


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


class ZoneCounter:
    """바깥 구역(outer)과 안쪽 구역(inner) 두 개를 두고 지나간 순서로 판정한다.

    outer -> inner = 넣음(in),  inner -> outer = 뺌(out).
    두 구역 사이의 빈 띠(gap)에서는 아무 판정도 하지 않아 떨림에 강하다.
    보조 규칙(추정 이벤트): 추적이 끊겼을 때 마지막 위치가 상대 구역에 더 가깝고
    그쪽으로 다가가는 중이었다면 그 방향 이벤트를 추정해서 만든다(inferred=True).
    최소 관측(min_age)·표 수(min_votes)를 채우기 전의 통과는 대기시켰다가 채우는 순간
    실제 통과 시각으로 낸다. 채우기 전에 되돌아오면 왕복을 취소한다.
    rect 는 픽셀 좌표 (x1, y1, x2, y2). set_zones 로 실행 중에도 바꿀 수 있다.
    한계: 이벤트 직후 같은 클래스의 중복 이벤트를 dedupe_s 동안 무시하므로,
    아주 빠르게 연속으로 같은 물건을 넣으면 일부를 놓칠 수 있다.
    """

    def __init__(self, outer, inner, min_age=3, min_votes=2, lost_frames=8,
                 dedupe_s=0.8, hist=8):
        self.outer = tuple(outer)
        self.inner = tuple(inner)
        self.min_age = min_age
        self.min_votes = min_votes
        self.lost_frames = lost_frames
        self.dedupe_s = dedupe_s
        self.hist = hist
        self.tracks = {}
        self.frame_idx = 0
        self.recent = []

    def set_zones(self, outer, inner):
        """구역을 바꾼다. 실제로 바뀌었을 때만 진행 중인 추적을 비우고 True 를 돌려준다
        (추적의 '마지막 구역' 기록이 새 구역과 맞지 않으므로)."""
        outer, inner = tuple(outer), tuple(inner)
        if (outer, inner) == (self.outer, self.inner):
            return False
        self.outer, self.inner = outer, inner
        self.tracks.clear()
        return True

    def _zone_of(self, c):
        if _in_rect(self.inner, c):
            return "inner"
        if _in_rect(self.outer, c):
            return "outer"
        return None

    def _emit(self, tr, tid, etype, ts, inferred, out):
        cls, n = tr["votes"].most_common(1)[0]
        for r_ts, r_cls, r_type in self.recent:
            if r_cls == cls and r_type == etype and abs(ts - r_ts) < self.dedupe_s:
                tr["last_event"] = etype
                return
        self.recent.append((ts, cls, etype))
        self.recent = self.recent[-20:]
        tr["last_event"] = etype
        out.append({"ts": ts, "type": etype, "cls": cls, "track_id": tid,
                    "inferred": inferred})

    def update(self, observations, ts):
        self.frame_idx += 1
        events = []
        seen = set()
        for tid, cls, center in observations:
            seen.add(tid)
            tr = self.tracks.setdefault(tid, {
                "zone": None, "visited": set(), "age": 0, "votes": Counter(),
                "last": 0, "hist": deque(maxlen=self.hist), "last_event": None,
                "pending": None})
            tr["age"] += 1
            tr["last"] = self.frame_idx
            tr["votes"][cls] += 1
            tr["hist"].append(center)
            z = self._zone_of(center)
            if z is not None:
                tr["visited"].add(z)
                if tr["zone"] is None:
                    tr["zone"] = z
                elif z != tr["zone"]:
                    old, tr["zone"] = tr["zone"], z
                    etype = "in" if (old == "outer" and z == "inner") else "out"
                    if tr["pending"] and not self._mature(tr):
                        # 조건 미달인 채로 되돌아옴 = 왕복 취소. 추적을 돌아온 지점에서
                        # 새로 시작한 것처럼 방문 기록·좌표 이력·관측 수·표를 다시 쌓는다
                        # (남기면 추적 종료 때 추정 규칙이 이벤트를 만든다).
                        tr["pending"] = None
                        tr["visited"] = {z}
                        tr["hist"] = deque([center], maxlen=self.hist)
                        tr["age"] = 1
                        tr["votes"] = Counter({cls: 1})
                    else:
                        # 대기 중인 통과가 있으면 먼저 내고(in 다음 out), 이번 통과는
                        # 성숙했으면 바로, 아니면 통과 시각과 함께 대기시킨다.
                        self._flush_pending(tr, tid, events)
                        tr["pending"] = (etype, ts)
            if tr["pending"] and self._mature(tr):
                self._flush_pending(tr, tid, events)
        for tid in [t for t, tr in self.tracks.items()
                    if self.frame_idx - tr["last"] > self.lost_frames]:
            tr = self.tracks.pop(tid)
            self._infer_on_lost(tr, tid, ts, events)
        return events

    def _flush_pending(self, tr, tid, events):
        """대기 중인 통과를 실제 통과 시각으로 낸다(중복 제거도 그 시각 기준)."""
        if tr["pending"]:
            (etype, t_cross), tr["pending"] = tr["pending"], None
            self._emit(tr, tid, etype, t_cross, False, events)

    def _mature(self, tr):
        """최소 관측 수와 최다 클래스 표 수를 채웠는지."""
        return (tr["age"] >= self.min_age
                and tr["votes"].most_common(1)[0][1] >= self.min_votes)

    def _infer_on_lost(self, tr, tid, ts, events):
        if tr["last_event"] is not None or not self._mature(tr) or len(tr["hist"]) < 2:
            return
        first, last = tr["hist"][0], tr["hist"][-1]
        co, ci = _rect_center(self.outer), _rect_center(self.inner)
        d_in_last, d_out_last = _dist(last, ci), _dist(last, co)
        d_in_first, d_out_first = _dist(first, ci), _dist(first, co)
        if "outer" in tr["visited"] and d_in_last < d_out_last and d_in_last < d_in_first:
            self._emit(tr, tid, "in", ts, True, events)
        elif "inner" in tr["visited"] and d_out_last < d_in_last and d_out_last < d_out_first:
            self._emit(tr, tid, "out", ts, True, events)


class Fridge:
    """GateCounter/ZoneCounter + Inventory + ShelfLife 를 묶은 상위 객체."""

    def __init__(self, shelf, gate, allergies=None, day_offset=0.0, clock=time.time):
        self.shelf = shelf
        self.gate = gate
        self.allergies = list(allergies or [])
        self.day_offset = day_offset
        self.clock = clock
        self.inventory = Inventory()
        self.event_log = []

    def now(self):
        return self.clock() + self.day_offset * SECONDS_PER_DAY

    def seed(self, items):
        """시연용 시작 재고. items: [{"cls": "apple", "days_ago": 3}, ...]
        넣은 시각은 '지금 - days_ago일'. 이벤트(seq)는 만들지 않는다. 오래된 것부터 넣어 둔다."""
        now = self.now()
        rows = sorted(items, key=lambda it: -float(it.get("days_ago", 0)))
        for it in rows:
            self.inventory.add(it["cls"], now - float(it.get("days_ago", 0)) * SECONDS_PER_DAY)
        return len(rows)

    def step(self, observations):
        ts = self.now()
        applied = []
        for ev in self.gate.update(observations, ts):
            # 대기했다 늦게 확정된 통과는 ev["ts"] 가 실제 통과 시각이다.
            if ev["type"] == "in":
                item = self.inventory.add(ev["cls"], ev["ts"])
                ev = dict(ev, item_id=item["item_id"])
            else:
                removed = self.inventory.remove(ev["cls"])
                ev = dict(ev, removed=bool(removed),
                          item_id=removed["item_id"] if removed else None)
            # seq: 서버가 같은 이벤트를 두 번 세지 않게 하는 일련번호
            # wall_ts: day_offset을 더하지 않은 실제 시각(얼굴 파이 시각과 맞춰 볼 때 사용)
            ev = dict(ev, seq=len(self.event_log) + 1,
                      wall_ts=ev["ts"] - self.day_offset * SECONDS_PER_DAY)
            self.event_log.append(ev)
            applied.append(ev)
        return applied

    def manual(self, etype, cls):
        """카메라 없이 넣음/뺌을 직접 기록(시연·서버 연동 시험용). 이벤트에 manual=True."""
        ts = self.now()
        ev = {"ts": ts, "type": etype, "cls": cls, "track_id": None, "inferred": False, "manual": True}
        if etype == "in":
            item = self.inventory.add(cls, ts)
            ev["item_id"] = item["item_id"]
        else:
            removed = self.inventory.remove(cls)
            ev["removed"] = bool(removed)
            ev["item_id"] = removed["item_id"] if removed else None
        ev = dict(ev, seq=len(self.event_log) + 1, wall_ts=self.clock())
        self.event_log.append(ev)
        return ev

    def snapshot(self):
        ts = self.now()
        rows = []
        for it in self.inventory.items:
            state, remain = self.shelf.status(it["cls"], it["added_ts"], ts)
            mark, reason = judge(it["cls"], state, self.allergies)
            rows.append({"item_id": it["item_id"], "cls": it["cls"],
                         "added_ts": it["added_ts"], "state": state,
                         "remaining_days": None if remain is None else round(remain, 2),
                         "mark": mark, "reason": reason})
        return {"ts": ts, "inventory": self.inventory.counts(), "items": rows}

    def mark_for(self, cls):
        """화면의 검출 상자에 붙일 표시: 새 물체 기준(방금 넣은 것으로 가정)이 아니라
        재고에 있는 같은 클래스 중 가장 나쁜 판정. 알레르기는 항상 X."""
        if cls in set(self.allergies):
            return "X", "allergy"
        ts = self.now()
        worst = ("O", "ok")
        order = {"O": 0, "T": 1, "X": 2}
        found = False
        for it in self.inventory.items:
            if it["cls"] != cls:
                continue
            found = True
            state, _ = self.shelf.status(cls, it["added_ts"], ts)
            m = judge(cls, state, self.allergies)
            if order[m[0]] > order[worst[0]]:
                worst = m
        if not found:
            state, _ = self.shelf.status(cls, ts, ts)
            return judge(cls, state, self.allergies)
        return worst
