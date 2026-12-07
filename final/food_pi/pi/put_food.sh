#!/usr/bin/env bash
# 카메라 없이 음식 넣기/빼기 (실행 중인 음식 앱에 전달, 1초 안에 반영)
# 사용: ~/fridge/put_food.sh in eggplant     (넣기)
#       ~/fridge/put_food.sh out apple       (빼기)
# 이름은 15종 영문: apple banana orange broccoli carrot tomato cucumber eggplant
#                   bell_pepper lemon strawberry mushroom potato onion cabbage
T=${1:?in 또는 out}; C=${2:?음식 이름}
printf '{"type": "%s", "cls": "%s"}\n' "$T" "$C" >> ~/fridge/inject.jsonl
sleep 2
grep -E "EVENT|inject" /tmp/monitor_run.log | tail -2
