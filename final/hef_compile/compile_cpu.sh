#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
work=/root/fridge15_v5s_hef.AFk07b
transfer=/mnt/c/fridge_project/hef_compile_20261114
docker=("$work/engine/docker/docker" "--host=unix://$work/docker.sock")
image=hailo8_ai_sw_suite_2025-10:1
archive="$transfer/suite_verified_size.zip"

ids=$("${docker[@]}" run --network none --pull never --entrypoint /bin/sh "$image" -c 'printf "%s:%s" "$(id -u)" "$(id -g)"')
[[ "$ids" =~ ^[0-9]+:[0-9]+$ ]]
mkdir "$work/s_compile_cpu"
chown "$ids" "$work/s_compile_cpu"
"${docker[@]}" run --network none --pull never --name fridge15-v5s-hef-cpu \
  -e CUDA_VISIBLE_DEVICES=-1 -e PYTHONUNBUFFERED=1 \
  --mount "type=bind,src=$work/model,dst=/fridge-model,readonly" \
  --mount "type=bind,src=$work/calib,dst=/fridge-calib,readonly" \
  --mount "type=bind,src=$work/s_compile_cpu,dst=/fridge-build" \
  --entrypoint /bin/bash "$image" -lc '
    set -euo pipefail
    cd /fridge-build
    command -v hailo
    command -v hailomz
    hailo --version
    hailomz --version
    sha256sum /fridge-model/best.onnx
    test "$(find /fridge-calib -maxdepth 1 -type f -name "*.jpg" | wc -l)" -eq 1024
    python - <<PY
from hailo_model_zoo.core.main_utils import resolve_alls_path
p = resolve_alls_path("yolov8s.alls", hw_arch="hailo8l", performance=False)
s = p.read_text()
print(f"ALLS script for hailo8l: {p}\n{s}")
assert "compiler_optimization_level=max" not in s.replace(" ", "")
assert "normalization(" in s and "nms_postprocess(" in s
PY
    start_epoch=$(date +%s)
    printf "COMPILE_START_EPOCH=%s\n" "$start_epoch"
    hailomz compile yolov8s --ckpt /fridge-model/best.onnx --hw-arch hailo8l --calib-path /fridge-calib --classes 15
    test -s yolov8s.hef
    printf "COMPILE_SECONDS=%s\n" "$(( $(date +%s) - start_epoch ))"
    if command -v hailortcli >/dev/null; then hailortcli parse-hef yolov8s.hef; fi
  '
out="$transfer/fridge15_v5s_yolov8s_h8l.hef"
test ! -e "$out"
cp --no-clobber "$work/s_compile_cpu/yolov8s.hef" "$out"
sha256sum "$out"
stat -c 'HEF_BYTES=%s' "$out"
