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

[hef_compile/HEF_RESULT.md](hef_compile/HEF_RESULT.md) was written right after the compile, before the Pi measurements above, so it still lists them as unverified.

## Pipeline (`food_pi/pi/run_food.sh`)

```
IMX708 (30 FPS) -> YOLOv8s HEF on Hailo-8L (score >= 0.25)
  -> ByteTrack: one track_id per item
  -> ZoneCounter (zone.json): outer zone -> inner zone = in, inner -> outer = out
  -> inventory: time each item went in; on "out", the oldest item of that class is removed
  -> out/food_result.json, written atomically once per second, served on HTTP port 8001
```

- Zones are frame fractions: outer `[0.08, 0.10, 0.92, 0.40]`, inner `[0.08, 0.60, 0.92, 0.92]`. The band between 0.40 and 0.60 makes no decision, so hand jitter does not flip in and out. Edits to `zone.json` apply within a second.
- An event needs a track of at least 3 frames. If a track is lost for 8 frames, its direction of motion decides the event (marked `inferred`). The same class and direction within 0.8 s counts once.
- `food_result.json` fields: `ts`, `frame_id`, `presence` (15 flags), `detections` (class, confidence, track_id, box), `inventory` (count per class), `items` (item_id, class, time added), `recent_events` (last 5 in/out events).
- Demo without a camera: `put_food.sh in eggplant`, `put_food.sh out apple`.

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

## Limits

- Tested by showing photos on a phone screen to the camera, not with real food in a real refrigerator. Eggplant and onion have no real single-object photos in training or test.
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
