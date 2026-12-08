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

# 12. 8/9 프레임 경계: 8프레임 안 보여도 같은 추적 유지, 9프레임째에 종료
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 50, "cup", [100, 150, 190])
evs += lose(zc, t, n=8)
check("8프레임 미관측 = 추적 유지", 50 in zc.tracks)
evs += zc.update([(50, "cup", (300, 330))], t + 1.0)
check("8프레임 뒤 다시 보이면 같은 추적으로 넣음", types(evs) == ["in"] and evs[0]["inferred"] is False)
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 51, "cup", [100, 150, 190])
evs += lose(zc, t, n=9)
check("9프레임 미관측 = 추적 종료", 51 not in zc.tracks)
evs += zc.update([(51, "cup", (300, 330))], t + 1.0)
check("종료 뒤 안쪽에서 다시 보이면 새 추적(이벤트 없음)", evs == [])

# 13. 같은 클래스·방향 중복 제거 창(0.8 s): 안이면 한 번, 지나면 다시 센다
zc = ZoneCounter(OUTER, INNER)
evs = []
for tid, t0 in [(60, 0.0), (61, 0.5), (62, 0.8)]:
    e, _ = run(zc, tid, "cup", [100, 150, 190, 300], t0=t0, dt=0.0)
    evs += e
check("0.8 s 안 중복은 한 번, 0.8 s 지나면 다시 셈", [e["track_id"] for e in evs] == [60, 62])

# 14. 클래스 투표: 가장 많이 나온 클래스로 기록
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, (y, c) in enumerate(zip([100, 150, 190, 300, 340], ["apple", "tomato", "apple", "apple", "tomato"])):
    evs += zc.update([(70, c, (300, y))], i * 0.1)
check("투표 클래스 apple", [(e["type"], e["cls"]) for e in evs] == [("in", "apple")])

# 15. 구역이 실제로 바뀔 때만 추적 초기화
zc = ZoneCounter(OUTER, INNER)
run(zc, 80, "cup", [100, 150])
zc.set_zones(OUTER, INNER)
check("같은 구역 다시 적용 = 추적 유지", 80 in zc.tracks)
zc.set_zones((50, 60, 590, 210), INNER)
check("구역이 바뀌면 추적 초기화", zc.tracks == {})

# 16. 두 번째 관측에서 통과(너무 어림) -> 최소 관측을 채우는 순간 넣음
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 90, "cup", [150, 330])
check("두 번째 관측 통과는 아직 안 셈", evs == [])
e, t = run(zc, 90, "cup", [340], t0=t)
check("세 번째 관측에서 넣음(추정 아님)", types(e) == ["in"] and e[0]["inferred"] is False)
e = lose(zc, t)
check("그 뒤 사라져도 중복 없음", e == [])

# 17. 대기 중 통과도 투표 조건을 채워야 센다
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, (y, c) in enumerate(zip([150, 330, 340, 350], ["apple", "tomato", "banana", "tomato"])):
    evs += zc.update([(91, c, (300, y))], i * 0.1)
    if i == 2:
        check("투표 미달(각 1표)이면 대기", evs == [])
check("투표가 채워지면 tomato 넣음", [(e["type"], e["cls"]) for e in evs] == [("in", "tomato")])

# 18. 어린 추적(투표 미달)이 넘어갔다 바로 돌아오면 대기 통과 취소
#     돌아온 프레임에서 3회·2표를 채우지 못하도록 클래스를 섞는다(채우면 21번처럼 in, out).
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, (y, c) in enumerate(zip([150, 330, 150, 150, 150], ["cup", "bowl", "plate", "cup", "cup"])):
    evs += zc.update([(92, c, (300, y))], i * 0.1)
evs += lose(zc, 0.5)
check("어릴 때 넘어갔다 돌아옴 = 이벤트 없음", evs == [])

# 19. 두 번만 보고 사라진 추적은 계속 버림(잡음 필터)
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 93, "cup", [150, 330])
evs += lose(zc, t)
check("두 번만 본 추적은 버림", evs == [])

# 20. 어린 왕복이 취소된 뒤 바깥 구역에 머물거나 움직여도 추정 out 을 만들지 않음
#     돌아온 세 번째 프레임에서는 투표 미달(각 1표)이어야 취소된다.
MIXED = ["cup", "bowl", "plate"] + ["cup"] * 6
for tid, ys in [(94, [150, 330] + [150] * 7), (95, [190, 330, 130]), (96, [150, 330, 150, 140])]:
    zc = ZoneCounter(OUTER, INNER)
    evs = []
    for i, (y, c) in enumerate(zip(ys, MIXED)):
        evs += zc.update([(tid, c, (300, y))], i * 0.1)
    evs += lose(zc, len(ys) * 0.1)
    check(f"취소된 왕복 뒤 추정 없음 {ys}", evs == [])

# 21. 같은 클래스로 바깥->안쪽->바깥: 돌아온 프레임에서 3회·2표를 채우므로 in 다음 out
zc = ZoneCounter(OUTER, INNER)
evs, t = run(zc, 97, "cup", [150, 330, 150])
evs += lose(zc, t)
check("성숙한 왕복은 in, out 순서로 기록", types(evs) == ["in", "out"]
      and [e["inferred"] for e in evs] == [False, False])

# 22. 취소된 왕복 뒤 좌표 이력도 돌아온 지점부터 다시 쌓는다(추정 in 없음)
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, (pt, c) in enumerate(zip([(50, 100), (320, 300), (320, 200), (500, 250)],
                                ["apple", "tomato", "banana", "apple"])):
    evs += zc.update([(98, c, pt)], i * 0.1)
evs += lose(zc, 0.4)
check("취소 뒤 안쪽 중심에서 멀어지면 추정 in 없음", evs == [])

# 23. 대기 통과의 중복 제거는 확정 시각이 아니라 실제 통과 시각 기준
zc = ZoneCounter(OUTER, INNER)
evs = []
evs += zc.update([(100, "cup", (300, 100))], 0.0)
evs += zc.update([(100, "cup", (300, 150)), (101, "cup", (310, 150))], 0.1)
evs += zc.update([(100, "cup", (300, 330)), (101, "cup", (310, 330))], 0.2)   # 둘 다 0.20 s 에 통과
evs += zc.update([(101, "cup", (310, 340))], 1.02)                            # 101 은 1.02 s 에 확정
check("같은 순간 통과한 두 추적은 한 번만(대기 통과 포함)", types(evs) == ["in"])
check("이벤트 시각은 실제 통과 시각", evs and abs(evs[0]["ts"] - 0.2) < 1e-9)

# 24. 취소된 왕복의 관측 수·표는 추정 이벤트에 쓰지 않음 (cup 바깥, bowl 안쪽, plate 바깥 취소, bowl 빈 띠)
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, (y, c) in enumerate(zip([150, 330, 150, 260], ["cup", "bowl", "plate", "bowl"])):
    evs += zc.update([(97, c, (300, y))], i * 0.1)
evs += lose(zc, 0.4)
check("취소된 왕복의 표로 추정 in 없음", evs == [])

# 25. 취소 뒤 바깥에서 2표를 채우고 끝나도 추정 없음
zc = ZoneCounter(OUTER, INNER)
evs = []
for i, (y, c) in enumerate(zip([190, 330, 130, 120], ["cup", "bowl", "plate", "plate"])):
    evs += zc.update([(98, c, (300, y))], i * 0.1)
evs += lose(zc, 0.4)
check("취소 뒤 바깥에서 성숙해도 추정 없음", evs == [])

# 26. 대기 통과가 늦게 확정돼도 재고에 넣은 시각은 실제 통과 시각
clk2 = Clock()
clk2.t = 1000.0
fr2 = Fridge(shelf, ZoneCounter(OUTER, INNER), clock=clk2, day_offset=2.0)
applied = []
for y, c in zip([150, 330, 340, 350], ["apple", "tomato", "banana", "tomato"]):
    applied += fr2.step([(99, c, (300, y))])
    clk2.t += 1.0
cross_ts = 1001.0 + 2.0 * 86400
check("늦게 확정된 넣음: 이벤트 ts = 통과 시각", len(applied) == 1 and applied[0]["ts"] == cross_ts)
check("늦게 확정된 넣음: added_ts = 통과 시각", fr2.inventory.items[0]["added_ts"] == cross_ts if hasattr(fr2.inventory, "items") else fr2.snapshot()["items"][0]["added_ts"] == cross_ts)
check("늦게 확정된 넣음: wall_ts = 통과 실제 시각", applied and applied[0]["wall_ts"] == 1001.0)

print("ALL PASS")
