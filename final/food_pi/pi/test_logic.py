"""fridge_logic 시뮬레이션 테스트 (Hailo/카메라 불필요).  실행: python test_logic.py"""
import os
from fridge_logic import ShelfLife, GateCounter, Fridge, judge, SECONDS_PER_DAY

HERE = os.path.dirname(os.path.abspath(__file__))
shelf = ShelfLife(os.path.join(HERE, "shelf_life.json"))


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def make(allergies=None, day_offset=0.0):
    clk = Clock()
    gate = GateCounter(axis="y", pos=250, inside_side=1, margin=15, min_age=3)
    return Fridge(shelf, gate, allergies, day_offset, clk), clk


def walk(fr, tid, cls, ys, x=300):
    """한 물체가 y좌표 목록을 따라 프레임마다 이동. 발생한 이벤트를 모아 반환."""
    evs = []
    for y in ys:
        evs += fr.step([(tid, cls, (x, y))])
        fr.clock.t += 0.1
    return evs


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


# 1. 바깥(위, y 작음) -> 안(아래, y 큼) = 넣음
fr, _ = make()
evs = walk(fr, 1, "banana", [100, 150, 200, 260, 320, 380, 420])
check("넣음 이벤트 1회", [e["type"] for e in evs] == ["in"])
check("재고 banana=1", fr.inventory.counts() == {"banana": 1})

# 2. 선 근처 떨림은 이벤트 없음
fr, _ = make()
evs = walk(fr, 2, "apple", [100, 200, 240, 262, 238, 258, 241, 255, 245])
check("떨림은 이벤트 없음", evs == [])

# 3. 안 -> 바깥 = 뺌 (먼저 넣고 뺀다)
fr, _ = make()
walk(fr, 3, "carrot", [100, 160, 220, 280, 340, 400])
evs = walk(fr, 4, "carrot", [400, 340, 280, 220, 160, 100])
check("뺌 이벤트 1회", [e["type"] for e in evs] == ["out"] and evs[0]["removed"])
check("재고 비어 있음", fr.inventory.counts() == {})

# 4. 재고에 없는 것을 빼면 removed=False
fr, _ = make()
evs = walk(fr, 5, "orange", [400, 340, 280, 220, 160, 100])
check("없는 것 뺌 -> removed False", evs and evs[0]["removed"] is False)

# 5. 처음부터 안쪽에 있던 물체는 이벤트 없음(선을 안 지남)
fr, _ = make()
evs = walk(fr, 6, "apple", [300, 310, 305, 320, 330])
check("처음부터 안쪽 = 이벤트 없음", evs == [])

# 6. 너무 짧은 추적(min_age 미만)은 무시
fr, _ = make()
evs = walk(fr, 7, "apple", [200, 300])
check("짧은 추적 무시", evs == [])

# 7. 클래스는 다수결(깜빡임 완화)
fr, _ = make()
evs = []
for y, c in zip([100, 150, 200, 260, 320, 380], ["apple", "apple", "tomato", "apple", "apple", "apple"]):
    evs += fr.step([(8, c, (300, y))])
    fr.clock.t += 0.1
check("다수결 클래스 apple", evs and evs[0]["cls"] == "apple")

# 8. 유통기한: 사과 30일 -> 29일 후 warn, 31일 후 expired
fr, clk = make()
walk(fr, 9, "apple", [100, 160, 220, 280, 340, 400])
snap = fr.snapshot()
check("처음엔 ok / O", snap["items"][0]["state"] == "ok" and snap["items"][0]["mark"] == "O")
fr.day_offset = 29
snap = fr.snapshot()
check("29일 후 warn / 세모(T)", snap["items"][0]["state"] == "warn" and snap["items"][0]["mark"] == "T")
fr.day_offset = 31
snap = fr.snapshot()
check("31일 후 expired / X", snap["items"][0]["state"] == "expired" and snap["items"][0]["mark"] == "X")

# 9. 알레르기는 신선도와 무관하게 항상 X
fr, _ = make(allergies=["apple"])
walk(fr, 10, "apple", [100, 160, 220, 280, 340, 400])
snap = fr.snapshot()
check("알레르기 apple 신선해도 X", snap["items"][0]["mark"] == "X" and snap["items"][0]["reason"] == "allergy")
check("mark_for 알레르기 X", fr.mark_for("apple") == ("X", "allergy"))
check("mark_for 알레르기 아닌 것 O", fr.mark_for("banana")[0] in ("O", "T"))

# 10. 모르는 클래스는 세모(T, unknown)
check("모르는 클래스 T/unknown", judge("durian", "unknown", []) == ("T", "unknown"))

# 11. 가장 오래된 것부터 제거
fr, clk = make()
walk(fr, 11, "tomato", [100, 160, 220, 280, 340, 400])
clk.t += 3 * SECONDS_PER_DAY
walk(fr, 12, "tomato", [100, 160, 220, 280, 340, 400])
first_id = min(it["item_id"] for it in fr.inventory.items)
walk(fr, 13, "tomato", [400, 340, 280, 220, 160, 100])
left = [it["item_id"] for it in fr.inventory.items]
check("가장 오래된 토마토부터 제거", first_id not in left and len(left) == 1)

print("ALL PASS")
