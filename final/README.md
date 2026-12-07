# Final food Pi (November 2026)

The code that ran on the food Pi in the finished course project, plus the HEF compile script and record. The food Pi watches the refrigerator opening from above, detects 15 kinds of produce with the V5 YOLOv8s model on a Hailo-8L NPU, tracks each item and counts it in or out, and publishes the inventory as `food_result.json` for the server Pi. The face Pi and the server Pi were built by teammates and are not here.

| Item | Value |
|---|---|
| Hardware | Raspberry Pi 5, Hailo-8L, IMX708 camera looking down (30 FPS) |
| Model | V5 YOLOv8s, 15 classes, INT8 HEF with NMS inside (`fridge15_v5s_yolov8s_h8l.hef`, 23,168,418 bytes, not in Git) |
| Classes (ID 0-14) | apple, banana, orange, broccoli, carrot, tomato, cucumber, eggplant, bell_pepper, lemon, strawberry, mushroom, potato, onion, cabbage |

## Results

| Measurement | Value |
|---|---:|
| HEF vs ONNX on the 24 fixed V5 images (same class, IoU ≥ 0.5), `tools/compare_hef.py` | 100 of 102 detections (98%) |
| Detection time per frame on the same Raspberry Pi 5 | CPU 391 ms, NPU 18.7 ms (21x) |
| Whole pipeline including camera | 30 FPS |
| Open Images test, single objects, 13 classes (GPU FP32, before compile) | mAP50 58.77% ([metadata/](metadata/eval_test_v5s.json), [../v5/RESULTS_V5.md](../v5/RESULTS_V5.md)) |

The HEF/ONNX agreement, latency and FPS were measured on the Pi during the project and are quoted from the project's submission summary; their logs are not in this repository. The stored V5 reference output (`v5/hef_reference/expected_onnx.json`, conf 0.25) has 94 detections, so the 102 come from a comparison run whose threshold was not recorded. [hef_compile/HEF_RESULT.md](hef_compile/HEF_RESULT.md) was written right after the compile, before these Pi measurements, so it still lists them as unverified.

## Pipeline (`food_pi/pi/run_food.sh`)

```
IMX708 (30 FPS) -> YOLOv8s HEF on Hailo-8L (score >= 0.25)
  -> ByteTrack: one track_id per item
  -> ZoneCounter (zone.json): outer zone -> inner zone = in, inner -> outer = out
  -> inventory: time each item went in; on "out", the oldest item of that class is removed
  -> out/food_result.json, written atomically once per second, served on HTTP port 8001
```

- Zones are frame fractions: outer `[0.08, 0.10, 0.92, 0.40]`, inner `[0.08, 0.60, 0.92, 0.92]`. The band between 0.40 and 0.60 makes no decision, so hand jitter does not flip in and out. Edits to `zone.json` apply within a second.
- An event needs a track of at least 3 observations and at least 2 votes for its most common class when it crosses from one zone to the other. A track unseen for more than 8 frames (9 frames) is closed; if it has no event yet, visited a zone and moved toward the other zone's centre, an event is inferred (`inferred: true`). The same class and direction within 0.8 s counts once, even across different tracks.
- `food_result.json` keys: `ts`, `frame_id` (and `frame`, the same value kept for compatibility), `user_id`, `presence` (class name → 1 or 0), `detections` (`cls`, `conf`, `track_id`, `bbox`), `inventory` (count per class), `items` (`item_id`, `cls`, `added_ts`), `recent_events` (last 5 events). With `--shelf-life`, detections and items get extra freshness keys. The file is rewritten about once per second while frames are processed.
- Demo without a camera: start the app on a video file (`run_food.sh -i video.avi`), then `bash put_food.sh in eggplant` or `bash put_food.sh out apple`. Requests are read while frames are processed; check the result in `out/food_result.json` (the script's last line reads a log file that `run_food.sh` does not create).

## Folders

| Path | Contents |
|---|---|
| `food_pi/pi/` | Pi app (`fridge_app.py`), in/out and inventory logic (`fridge_logic.py`), launcher, zone and label files, demo inventory and profile, logic tests |
| `food_pi/pi/tools/compare_hef.py` | HEF vs ONNX detection comparison |
| `hef_compile/` | `compile_cpu.sh` (Hailo AI SW Suite 2025-10 Docker, offline, CPU only) and the compile record |
| `metadata/` | V5 YOLOv8s evaluation JSON (validation, test, ONNX test) |

The training and data scripts are in [../v5/scripts/](../v5/scripts/).

## Running

On the Pi, with the files in `~/fridge/` and the model in `~/fridge/models/`:

```bash
~/fridge/run_food.sh                 # camera, window, HTTP 8001
~/fridge/run_food.sh --no-display    # over SSH
~/fridge/run_food.sh -i video.avi    # from a video file
```

It needs the `hailo-apps` virtual environment at `~/hailo-apps/venv_hailo_apps`; `fridge_app.py` imports its HailoInfer, BYTETracker and input/display helpers. The logic tests run anywhere with Python 3:

```bash
cd food_pi/pi && python3 test_logic.py && python3 test_zone.py
```

## Known issues (code kept as it ran)

The files in `food_pi/` are kept exactly as they ran in the demo, except for line endings. A code review after publication found these issues; they are listed here rather than fixed so the code stays a record of the demo.

- A crossing on the second observation is not counted at that moment (the track is too young); the event comes later as `inferred`, after the track is lost.
- `zone.json` errors: a `null` coordinate raises an error, and after a failed reload the tracks are cleared on every retry.
- `--out-json` given as a bare file name, or an `--events-log` in a missing folder, fails on start or on the first event.
- `run_food.sh` detects `-i` and `--input` only as separate words, not `--input=...`.
- `tools/compare_hef.py` matches greedily, so the match count can depend on detection order; its usage line shows an older path.
- `hef_compile/compile_cpu.sh` is a one-off record with the paths of that run hard-coded; it is not a reusable script.
- The logic tests do not cover the 8/9-frame boundary, re-counting after the 0.8 s window, class voting, or the app's JSON output.

## Limits

- Tested by showing photos on a phone screen to the camera, not with real food in a real refrigerator. Open Images has no eggplant or onion, so these two classes got no Open Images single-object photos in training and have no Open Images test result.
- Carrot, strawberry and potato are weak (Open Images test AP50 25 to 36%).
- The inventory is shared: the food Pi does not know who put an item in.
- The expiry hints in `shelf_life.json` and the demo profile are examples for the course demo, not food-safety or medical advice.

---

## 한국어 요약

최종 과제에서 음식 파이가 실행한 코드와 HEF 컴파일 기록이다. 위에서 냉장고 입구를 내려다보는 카메라로 과채류 15종을 Hailo-8L NPU에서 검출하고, 물체마다 추적해 넣음/뺌을 세며, 재고를 `food_result.json`으로 서버 파이에 넘긴다. 얼굴 파이와 서버 파이는 팀원이 만들었고 여기에 없다.

- HEF와 ONNX의 검출이 고정 입력 24장에서 102개 중 100개(98%) 일치했다.
- 같은 라즈베리파이에서 검출 1장이 CPU 391 ms, NPU 18.7 ms(21배)이고, 카메라를 포함한 전체 처리는 30 FPS다.
- 실제 냉장고와 실물로는 평가하지 않았다(휴대폰 화면 사진으로 시험). 당근, 딸기, 감자는 정확도가 낮고, 누가 넣었는지 모르므로 재고는 공용이다.
- 모델 파일(HEF, ONNX, PT)은 Git에 없다.
