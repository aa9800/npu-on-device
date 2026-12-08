"""compare_hef.match 테스트 (Hailo 불필요). 실행: python tools/test_compare_hef.py"""
import inspect
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_hef  # noqa: E402
from compare_hef import match  # noqa: E402


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        raise SystemExit(1)


A = [0, 0, 100, 100]
X = [0, 0, 100, 100]          # A 와 IoU 1.0
Y = [0, 0, 100, 130]          # A 와 IoU 0.77
B_only_x = [0, 0, 100, 60]    # X 와 IoU 0.6, Y 와 IoU 0.46(<0.5)

# 탐욕 매칭이면 A 가 X 를 먼저 가져가 B 가 남는다(1개). 최적 대응은 A-Y, B-X 로 2개.
exp = [(1, A), (1, B_only_x)]
got = [(1, X), (1, Y)]
check("최대 대응 2", match(exp, got) == 2)
check("기대 순서를 바꿔도 2", match(exp[::-1], got) == 2)
check("검출 순서를 바꿔도 2", match(exp, got[::-1]) == 2)
check("다른 클래스는 대응 안 함", match([(1, A)], [(2, X)]) == 0)
check("IoU 0.5 미만은 대응 안 함", match([(1, [0, 0, 100, 100])], [(1, [0, 0, 100, 40])]) == 0)
check("IoU 정확히 0.5 는 대응", match([(1, [0, 0, 100, 100])], [(1, [0, 0, 100, 50])]) == 1)
check("1:1 (검출 하나는 한 번만)", match([(1, A), (1, A)], [(1, X)]) == 1)
check("빈 입력", match([], [(1, X)]) == 0 and match([(1, A)], []) == 0)
check("IoU 기준은 0.5 상수(인자로 바꿀 수 없음)",
      compare_hef.IOU_THR == 0.5 and list(inspect.signature(match).parameters) == ["exp", "got"])
check("매칭 시험에 NumPy 불필요", "numpy" not in sys.modules)
print("ALL PASS")
