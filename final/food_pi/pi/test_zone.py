"""ZoneCounter 시뮬레이션 테스트 (카메라/Hailo 불필요). 실행: python test_zone.py"""
import os
from fridge_logic import ShelfLife, ZoneCounter, Fridge

HERE = os.path.dirname(os.path.abspath(__file__))
shelf = ShelfLife(os.path.join(HERE, "shelf_life.json"))
OUTER = (50, 60, 590, 200)   # 바깥 구역(위쪽)
INNER = (50, 280, 590, 420)  # 안쪽 구역(아래쪽).  200~280 은 빈 띠(gap)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


def run(zc, tid, cls, ys, t0=0.0, dt=0.1, x=300):
    evs, t = [], t0
    for y in ys:
        evs += zc.update([(tid, cls, (x, y))], t)
        t += dt
    return evs, t


def lose(zc, t, n=10, dt=0.1):
    evs = []
    for _ in range(n):
        evs += zc.update([], t)
        t += dt
    return evs


def types(evs):
    return [e["type"] for e in evs]


# 1. 바깥 -> 안쪽 = 넣음
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 1, "cup", [100, 150, 190, 230, 300, 340, 360])
check("바깥->안쪽 넣음 1회", types(evs) == ["in"] and evs[0]["inferred"] is False)

# 2. 안쪽 -> 바깥 = 뺌
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 2, "cup", [360, 340, 300, 230, 190, 150, 100])
check("안쪽->바깥 뺌 1회", types(evs) == ["out"])

# 3. 빈 띠/구역 경계 떨림은 이벤트 없음
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 3, "cup", [210, 250, 270, 240, 260, 215, 255])
check("빈 띠에서 떨림 = 이벤트 없음", evs == [])
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 4, "cup", [190, 210, 195, 215, 192, 205])
check("바깥 구역 가장자리 떨림 = 이벤트 없음", evs == [])

# 4. 보조 규칙: 안쪽으로 다가가다 빈 띠에서 사라짐 -> 넣음(추정)
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 5, "bottle", [100, 140, 180, 220, 250, 270])
evs += lose(zc, t)
check("다가가다 사라짐 -> 넣음(추정)", types(evs) == ["in"] and evs[0]["inferred"] is True)

# 5. 보조 규칙: 안쪽에서 시작해 바깥으로 다가가다 사라짐 -> 뺌(추정)
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 6, "bottle", [380, 340, 300, 270, 240, 215])
evs += lose(zc, t)
check("바깥으로 다가가다 사라짐 -> 뺌(추정)", types(evs) == ["out"] and evs[0]["inferred"] is True)

# 6. 이미 이벤트를 낸 추적이 사라져도 중복 없음
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 7, "cup", [100, 150, 190, 300, 340, 360])
evs += lose(zc, t)
check("이벤트 후 사라져도 중복 없음", types(evs) == ["in"])

# 7. 너무 짧은 추적은 무시
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 8, "cup", [150, 330])
evs += lose(zc, t)
check("짧은 추적 무시", evs == [])

# 8. 같은 순간 같은 클래스 중복 제거(추적 ID 두 개가 같은 물체를 따라감)
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, y in enumerate([100, 150, 190, 300, 340, 360]):
    evs += zc.update([(10, "cup", (300, y)), (11, "cup", (302, y))], i * 0.1)
check("같은 순간 같은 클래스 중복 제거", types(evs) == ["in"])

# 9. 다른 클래스는 각각 기록
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, y in enumerate([100, 150, 190, 300, 340, 360]):
    evs += zc.update([(20, "banana", (200, y)), (21, "apple", (400, y))], i * 0.1)
check("다른 클래스는 각각 넣음", sorted(e["cls"] for e in evs) == ["apple", "banana"])

# 10. 실행 중 구역 변경(set_zones)
zc = ZoneCounter(OUTER, INNER)
zc.set_zones((50, 300, 590, 440), (50, 20, 590, 160))  # 위/아래를 뒤집음
evs, t = run(zc, 30, "cup", [400, 380, 350, 320, 200, 100, 80])
check("구역을 바꾸면 방향도 바뀜(아래->위 = 넣음)", types(evs) == ["in"])

# 11. Fridge 와 결합: 넣음 -> 재고, 뺌 -> 제거, 알레르기 우선
class Clock:
    t = 1_000_000.0
    def __call__(self):
        return self.t

clk = Clock()
fr = Fridge(shelf, ZoneCounter(OUTER, INNER), allergies=["tomato"], clock=clk)
for y in [100, 150, 190, 300, 340, 360]:
    fr.step([(40, "tomato", (300, y))])
    clk.t += 0.1
snap = fr.snapshot()
check("구역 방식 넣음 -> 재고 tomato 1", snap["inventory"] == {"tomato": 1})
check("알레르기 tomato 는 항상 X", snap["items"][0]["mark"] == "X")
for y in [360, 340, 300, 190, 150, 100]:
    fr.step([(41, "tomato", (300, y))])
    clk.t += 1.0   # dedupe 시간 지나도록
check("뺌 -> 재고 비어 있음", fr.snapshot()["inventory"] == {})

print("ALL PASS")
