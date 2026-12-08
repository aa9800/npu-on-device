"""fridge_io 테스트 (구역 파일, 출력 경로, food_result.json). Hailo/카메라 불필요. 실행: python test_io.py"""
import json
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
failed = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failed.append(name)


class Log:
    def __init__(self):
        self.warnings, self.infos = [], []

    def warning(self, msg):
        self.warnings.append(msg)

    def info(self, msg):
        self.infos.append(msg)


def write(path, text, mtime):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    os.utime(path, (mtime, mtime))


def test_zone_file():
    with tempfile.TemporaryDirectory() as d:
        _zone_file_cases(os.path.join(d, "zone.json"))


def _zone_file_cases(path):
    from fridge_io import ZoneFile, DEFAULT_ZONES
    log = Log()

    write(path, '{"outer": [0.1, null, 0.9, 0.4], "inner": [0.1, 0.6, 0.9, 0.9]}', 1000)
    zf = ZoneFile(path, log)
    check("null 좌표 -> 예외 없이 기본 구역", zf.poll(0.0) == DEFAULT_ZONES)
    check("null 좌표 -> 경고 1회", len(log.warnings) == 1)
    zf.poll(5.0)
    check("같은 mtime 의 실패 파일은 다시 읽지 않음", len(log.warnings) == 1)

    good = ([0.0, 0.0, 1.0, 0.3], [0.0, 0.7, 1.0, 1.0])
    write(path, json.dumps({"outer": good[0], "inner": good[1]}), 2000)
    check("파일이 바뀌면 새 구역", zf.poll(10.0) == good)

    for i, bad in enumerate(['{"outer": [0.1, 0.1, 0.9], "inner": [0, 0.6, 1, 1]}',
                             '{"outer": [0.9, 0.1, 0.1, 0.4], "inner": [0, 0.6, 1, 1]}',
                             '{"outer": [0.1, 0.1, 0.9, 1.4], "inner": [0, 0.6, 1, 1]}',
                             '{"outer": ["a", 0.1, 0.9, 0.4], "inner": [0, 0.6, 1, 1]}',
                             '[1, 2]', '{not json',
                             '{"outer": [0.1, 0.1, 0.9, 1' + "0" * 400 + '], "inner": [0, 0.6, 1, 1]}',
                             '{"outer": [0.1, 0.1, 0.9, NaN], "inner": [0, 0.6, 1, 1]}']):
        write(path, bad, 3000 + i)
        n = len(log.warnings)
        got = zf.poll(20.0 + 2 * i)
        check(f"잘못된 구역 {i} -> 이전 구역 유지 + 경고", got == good and len(log.warnings) == n + 1)

    os.remove(path)
    check("파일이 없어도 이전 구역 유지", zf.poll(40.0) == good)

    # 실패한 파일을 수정 시각이 같은 정상 파일로 바꿔치기해도 새 파일을 읽는다
    write(path, '{"outer": [0.1, null, 0.9, 0.4], "inner": [0, 0.6, 1, 1]}', 5000)
    zf.poll(50.0)
    other = ([0.0, 0.0, 1.0, 0.25], [0.0, 0.75, 1.0, 1.0])
    write(path + ".new", json.dumps({"outer": other[0], "inner": other[1]}), 5000)
    os.replace(path + ".new", path)
    check("같은 mtime 정상 파일로 바꿔치기 -> 새 구역", zf.poll(52.0) == other)


def test_zones_to_px():
    from fridge_io import zones_to_px
    check("비율 -> 픽셀", zones_to_px(([0.1, 0.2, 0.5, 0.5], [0, 0.5, 1, 1]), 640, 480)
          == ((64.0, 96.0, 320.0, 240.0), (0, 240.0, 640, 480)))


def test_paths():
    with tempfile.TemporaryDirectory() as d:
        cwd = os.getcwd()
        os.chdir(d)
        try:
            _path_cases()
        finally:
            os.chdir(cwd)   # 임시 디렉터리를 지우기 전에 작업 디렉터리 복구


def _path_cases():
    from fridge_io import append_jsonl, write_json_atomic
    write_json_atomic("food_result.json", {"a": 1})
    with open("food_result.json", encoding="utf-8") as f:
        check("디렉터리 없는 파일 이름으로 JSON 저장", json.load(f) == {"a": 1})
    check("임시 파일 남지 않음", not os.path.exists("food_result.json.tmp"))
    append_jsonl(os.path.join("new_dir", "sub", "events.jsonl"), {"type": "in"})
    append_jsonl(os.path.join("new_dir", "sub", "events.jsonl"), {"type": "out"})
    with open(os.path.join("new_dir", "sub", "events.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    check("없는 상위 디렉터리에 이벤트 기록", rows == [{"type": "in"}, {"type": "out"}])
    append_jsonl("events.jsonl", {"type": "in"})
    check("디렉터리 없는 이벤트 파일 이름", os.path.exists("events.jsonl"))


def test_food_result():
    from fridge_io import build_food_result
    from fridge_logic import ShelfLife, ZoneCounter, Fridge
    shelf = ShelfLife(os.path.join(HERE, "shelf_life.json"))
    fr = Fridge(shelf, ZoneCounter((0, 0, 1, 1), (0, 0, 1, 1)), allergies=["apple"], clock=lambda: 1000.0)
    fr.manual("in", "apple")
    fr.manual("in", "banana")
    labels = ["unlabeled", "apple", "banana", "carrot"]
    draw = [(7, "apple", 0.91234, (10.6, 20.2, 30.9, 40.0))]
    events = [{"seq": i} for i in range(1, 8)]

    out = build_food_result(fr, labels, 12, "user_a", draw, events, shelf_on=False)
    check("JSON 키", sorted(out) == sorted(["ts", "frame_id", "frame", "user_id", "presence", "detections",
                                           "inventory", "items", "recent_events"]))
    check("frame_id == frame", out["frame_id"] == out["frame"] == 12)
    check("presence 는 unlabeled 제외 모든 클래스", out["presence"] == {"apple": 1, "banana": 1, "carrot": 0})
    check("detections 형식", out["detections"] == [{"cls": "apple", "conf": 0.912, "track_id": 7,
                                                   "bbox": [10, 20, 30, 40]}])
    check("신선도 끔: items 는 번호·종류·넣은 시각만",
          out["items"] == [{"item_id": 1, "cls": "apple", "added_ts": 1000.0},
                           {"item_id": 2, "cls": "banana", "added_ts": 1000.0}])
    check("recent_events 는 마지막 5개", [e["seq"] for e in out["recent_events"]] == [3, 4, 5, 6, 7])
    check("inventory", out["inventory"] == {"apple": 1, "banana": 1})
    json.dumps(out)

    out = build_food_result(fr, labels, 12, "user_a", draw, events, shelf_on=True)
    check("신선도 켬: detection 에 mark/reason", out["detections"][0]["mark"] == "X"
          and out["detections"][0]["reason"] == "allergy")
    check("신선도 켬: items 에 state/mark", "state" in out["items"][0] and "mark" in out["items"][0])


for fn in (test_zone_file, test_zones_to_px, test_paths, test_food_result):
    try:
        fn()
    except Exception as e:  # 한 묶음이 실패해도 나머지는 실행
        check(f"{fn.__name__} 예외 없음 ({type(e).__name__}: {e})", False)

if failed:
    print(f"FAILED {len(failed)}")
    raise SystemExit(1)
print("ALL PASS")
