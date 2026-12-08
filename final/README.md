# Final Food Pi (November 2026)

On-device food-recognition code and HEF compile record from the finished course project. The Food Pi watches the refrigerator opening from above, detects 15 produce classes with **V5 (YOLOv8s)** on a **Hailo-8L NPU**, tracks items to count in/out events, and serves `food_result.json` to the Server Pi. **Not evaluated with real food in a real refrigerator.** Teammates built the Face Pi and Server Pi; their code is not in this repository.

[English](#results) · [한국어 요약](#한국어-요약) · [Main README](../README.md) · [Team System](../team/README.md)

| Item | Value |
|---|---|
| Hardware | Raspberry Pi 5, Hailo-8L, IMX708 camera looking down (30 FPS) |
| Model | V5 YOLOv8s, 15 classes, INT8 HEF with NMS inside (`fridge15_v5s_yolov8s_h8l.hef`, 23,168,418 bytes, not in Git) |
| Classes (ID 0–14) | `apple`, `banana`, `orange`, `broccoli`, `carrot`, `tomato`, `cucumber`, `eggplant`, `bell_pepper`, `lemon`, `strawberry`, `mushroom`, `potato`, `onion`, `cabbage` |

---

## Results

| Measurement | Value |
|---|---:|
| HEF vs ONNX on 24 fixed V5 images (same class, IoU ≥ 0.5; submission summary) | 100 of 102 detections (98%) |
| Detection time per frame on the same Raspberry Pi 5 | CPU 391 ms, NPU 18.7 ms (21x) |
| Whole pipeline including camera | 30 FPS |
| Open Images test, single objects, 13 classes (GPU FP32, before compile) | mAP50 58.77% ([eval_test_v5s.json](metadata/eval_test_v5s.json), [v5/RESULTS_V5.md](../v5/RESULTS_V5.md)) |

> **Measurement source & discrepancy note:** The HEF/ONNX agreement, latency, and FPS were measured on the Pi during the project and are quoted from the project's submission summary; their logs are not in this repository. The stored V5 reference output ([v5/hef_reference/expected_onnx.json](../v5/hef_reference/expected_onnx.json), conf 0.25) has 94 detections, so the 102 come from a comparison run whose threshold was not recorded. [hef_compile/HEF_RESULT.md](hef_compile/HEF_RESULT.md) was written right after the compile, before these Pi measurements, so it still lists them as unverified.

---

## Pipeline (`food_pi/pi/run_food.sh`)

```text
IMX708 (30 FPS) -> YOLOv8s HEF on Hailo-8L (score >= 0.25)
  -> ByteTrack: one track_id per item
  -> ZoneCounter (zone.json): outer zone -> inner zone = in, inner -> outer = out
  -> Inventory: timestamp per item; on "out", the oldest item of that class is removed
  -> out/food_result.json, written atomically once per second, served on HTTP port 8001
```

- **Zones:** Frame fractions — outer `[0.08, 0.10, 0.92, 0.40]`, inner `[0.08, 0.60, 0.92, 0.92]`. The neutral band (`0.40–0.60`) makes no decision so hand jitter does not flip in/out. Edits to `zone.json` take effect within a second.
- **Event rules:** A crossing requires a track with at least 3 observations and at least 2 votes for its most common class; a crossing seen earlier is held and counted once the track meets both. A track unseen for more than 8 frames (9 frames) is closed; if it has no event yet, meets those same observation/vote minimums, visited a zone, and moved toward the other zone's centre, an event is inferred (`inferred: true`). The same class and direction within 0.8 s counts once, even across different tracks.
- **Output (`food_result.json`):** Keys are `ts`, `frame_id` (plus `frame` with the same value for compatibility), `user_id`, `presence` (class name → 1 or 0), `detections` (`cls`, `conf`, `track_id`, `bbox`), `inventory` (count per class), `items` (`item_id`, `cls`, `added_ts`), and `recent_events` (last 5 events). With `--shelf-life`, detections and items include extra freshness keys. Rewritten about once per second while frames are processed.
- **Video demo without a camera:** Start with `run_food.sh -i video.avi`, then run `bash put_food.sh in eggplant` or `bash put_food.sh out apple`. Requests are processed while frames run; inspect `out/food_result.json` (the last line of `put_food.sh` reads a log file that `run_food.sh` does not create).

---

## Folders

| Path | Contents |
|---|---|
| `food_pi/pi/` | Pi app ([fridge_app.py](food_pi/pi/fridge_app.py)), in/out and inventory logic ([fridge_logic.py](food_pi/pi/fridge_logic.py)), zone file and output I/O ([fridge_io.py](food_pi/pi/fridge_io.py)), launcher ([run_food.sh](food_pi/pi/run_food.sh)), zone/label files, demo inventory/profile, logic tests |
| [food_pi/pi/tools/compare_hef.py](food_pi/pi/tools/compare_hef.py) | HEF vs ONNX detection comparison |
| `hef_compile/` | [compile_cpu.sh](hef_compile/compile_cpu.sh) (Hailo AI SW Suite 2025-10 Docker, offline, CPU only) and [HEF_RESULT.md](hef_compile/HEF_RESULT.md) |
| `metadata/` | V5 YOLOv8s evaluation JSONs (validation, test, ONNX test) |

Training and data scripts are in [../v5/scripts/](../v5/scripts/).

---

## Running

On the Pi, with the files in `~/fridge/` and the HEF model in `~/fridge/models/`:

```bash
~/fridge/run_food.sh                 # camera, display window, HTTP 8001
~/fridge/run_food.sh --no-display    # headless over SSH
~/fridge/run_food.sh -i video.avi    # from a video file
```

Requires the `hailo-apps` virtual environment at `~/hailo-apps/venv_hailo_apps` (`fridge_app.py` imports `HailoInfer`, `BYTETracker`, and input/display helpers).

The logic tests need Python 3 (standard library only; no NumPy, Hailo, or camera) and Bash for `test_run_food.sh` (from the repository root):

```bash
cd final/food_pi/pi && python3 test_logic.py && python3 test_zone.py && python3 test_io.py \
  && python3 tools/test_compare_hef.py && bash test_run_food.sh
```

---

## Fixed After the Demo

The code as it ran in the demo is preserved in commit `614b25f`. Issues found in a post-publication review were fixed afterwards; **the fixes were checked only with the logic tests on a PC and have not been re-verified on the Raspberry Pi, Hailo-8L, or camera.**

- **Young crossings:** A crossing seen before the track has 3 observations and 2 class votes is held as pending and counted as soon as the track meets both minimums. If the track already meets both minimums on the frame it crosses back, both crossings are counted in the order they happened (for example in, then out); if it crosses back before meeting them, the round trip is cancelled and the track restarts from where it came back (its observations and votes too), so the cancelled trip cannot lead to an inferred event; a track that never meets the minimums is still dropped as noise. The 0.8 s duplicate rule still applies, measured from the actual crossing time of a pending crossing, and that time is also used as the item's added time. Known remaining limits: the duplicate check keeps only the last 20 events, and a `zone.json` replaced between the check and the read is applied on the next check.
- **`zone.json`:** Coordinates are validated (four numbers in 0–1, `x1 < x2`, `y1 < y2`). An invalid or missing file keeps the previous (or default) zones with a warning, a failed file is not re-read until it changes (modification time, inode, or size), and tracks are cleared only when the zones actually change.
- **Output paths:** `--out-json` as a bare file name and `--events-log` in a missing directory now work (the parent directory is created only when the path has one).
- **`run_food.sh`:** `--input=...` is recognised along with `-i` and `--input`.
- **`tools/compare_hef.py`:** Matching is now a maximum one-to-one matching (same class, IoU ≥ 0.5), independent of detection order; the usage line shows the current path. The 100/102 figure above (submission summary) was not re-measured with the new matching.
- **`hef_compile/compile_cpu.sh`:** The work and transfer paths come from arguments or environment variables, defaulting to the paths of the original run; the compiler image tag, compile steps, and options stay fixed.
- **Tests:** Added cases for the 8/9-frame boundary, re-counting after the 0.8 s window, class voting, pending crossings, invalid `zone.json`, output paths, the `food_result.json` content, `compare_hef` matching, and `run_food.sh` input detection. The file I/O and JSON building moved from `fridge_app.py` to `fridge_io.py` so they can be tested without Hailo.

---

## Limits

- **Not evaluated in a real refrigerator:** Tested by showing photos on a phone screen to the camera, not with real food in a real refrigerator. Open Images has no eggplant or onion, so neither class had Open Images single-object training photos or an Open Images test result.
- **Weak classes:** Carrot, strawberry, and potato remain weak (Open Images test AP50 25% to 36%).
- **Shared inventory:** The food Pi does not know which user put an item in.
- **Demo-only hints:** Expiry hints in `shelf_life.json` and the demo profile are course-demo examples, not food-safety or medical advice.

---

## 한국어 요약

최종 과제에서 음식 파이가 실행한 코드와 V5(YOLOv8s) HEF 컴파일 기록이다. 위에서 냉장고 입구를 내려다보는 카메라로 과채류 15종을 Hailo-8L NPU에서 검출하고, ByteTrack과 구역 판정으로 넣음/뺌을 세며, 재고를 `food_result.json`으로 서버 파이에 넘긴다. 얼굴 파이와 서버 파이는 팀원이 만들었고 이 저장소에 없다.

- **일치율·속도:** 고정 입력 24장에서 HEF·ONNX 검출 102개 중 100개(98%) 일치, 같은 라즈베리파이에서 검출 1장 CPU 391 ms → NPU 18.7 ms(21배), 카메라 포함 전체 30 FPS.
- **출처 및 차이 주의:** 위 일치율·속도·FPS는 프로젝트 중 파이에서 잰 값을 제출 요약에서 옮긴 것이며 측정 기록은 저장소에 없다. 저장된 V5 기준 출력(`v5/hef_reference/expected_onnx.json`, conf 0.25)은 94개이므로 102개는 임계값이 기록되지 않은 비교 실행 결과다.
- **한계:** 실제 냉장고와 실물로는 평가하지 않았다(휴대폰 화면 사진으로 시험). 당근, 딸기, 감자는 정확도가 낮고(Open Images test AP50 25~36%), 가지·양파는 Open Images 낱개 평가가 없다. 누가 넣었는지 모르므로 재고는 공용이다.
- **데모 뒤 수정:** 데모 당시 코드는 커밋 `614b25f`에 그대로 있다. 이후 검토에서 찾은 문제(어린 추적의 통과 누락, `zone.json` 검증, 출력 경로, `--input=` 인식, `compare_hef` 최대 대응, 컴파일 스크립트 경로)를 고쳤으며, PC의 로직 테스트로만 확인했고 파이·Hailo·카메라에서는 다시 검증하지 않았다.
- **미포함 파일:** 모델 파일(HEF, ONNX, PT)은 Git에 없다.
