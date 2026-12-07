#!/usr/bin/env bash
# run_food.sh 의 입력 인자 인식 시험(파이/카메라 불필요). 실행: bash test_run_food.sh
cd "$(dirname "$0")" || exit 1
eval "$(sed -n '/^has_input_arg()/,/^}/p' run_food.sh)"
fail=0
expect() {  # expect <0|1> <인자...>
  local want=$1; shift
  has_input_arg "$@"; local got=$?
  if [ "$got" = "$want" ]; then echo "PASS [$*] -> $got"; else echo "FAIL [$*] -> $got (기대 $want)"; fail=1; fi
}
expect 0 -i video.avi
expect 0 --input video.avi
expect 0 --input=video.avi
expect 0 --no-display --input=rpi
expect 1
expect 1 --no-display
expect 1 --inject x.jsonl
expect 1 --labels=-i
[ "$fail" = 0 ] && echo "ALL PASS"
exit "$fail"
