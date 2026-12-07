#!/usr/bin/env bash
# 음식 파이 한 번에 실행: 결과 HTTP 공개(포트 8001) + 음식 인식 앱(15종 HEF)
# 사용:
#   ~/fridge/run_food.sh              카메라, 화면 창 표시
#   ~/fridge/run_food.sh --no-display 카메라, 창 없이(SSH 접속 시)
#   ~/fridge/run_food.sh -i 영상.avi  영상 파일로 시연
# 끝내기: Ctrl+C (HTTP 서버도 같이 종료)
cd ~/fridge || exit 1
HEF=~/fridge/models/fridge15_v5s_yolov8s_h8l.hef
PY=~/hailo-apps/venv_hailo_apps/bin/python
PORT=8001
mkdir -p out

# 입력 인자(-i X, --input X, --input=X)가 있으면 0
has_input_arg() {
  local a
  for a in "$@"; do
    case "$a" in -i|--input|--input=*) return 0 ;; esac
  done
  return 1
}

# 입력을 따로 주지 않으면 파이 카메라 사용
INPUT=(-i rpi)
has_input_arg "$@" && INPUT=()

# 결과 폴더만 HTTP로 공개(이미 켜져 있으면 다시 켜지 않음)
if ! ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  (cd out && exec python3 -m http.server $PORT > /tmp/food_http.log 2>&1) &
  HTTP_PID=$!
  trap 'kill $HTTP_PID 2>/dev/null' EXIT
fi
IP=$(hostname -I | awk '{print $1}')
echo "서버에서 받는 주소: http://$IP:$PORT/food_result.json"

"$PY" fridge_app.py -n "$HEF" --labels fridge15.txt "${INPUT[@]}" "$@"
