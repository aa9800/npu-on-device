# NPU On-Device: Refrigerator Produce Recognition

On-device object detector for 15 kinds of fruit and vegetables, built to run on a **Raspberry Pi 5 + Hailo-8L NPU** as the food-recognition node of a three-Pi refrigerator assistant. The deployed model is **V5 (YOLOv8s, INT8 HEF)** — 18.7 ms/frame on the NPU (391 ms on the Pi CPU) in a 30 FPS tracking and in/out counting pipeline; the earlier **V3 (YOLOv8n)** baseline and its PC tools are also documented below. **It has not been evaluated with real food in a real refrigerator.**

[English](#final-system-november-2026) · [한국어 요약](#한국어-요약) · [Final Food Pi](final/README.md) · [Three-Pi Team System](team/README.md)

---

## Final System (November 2026)

The finished university course project is a refrigerator assistant built on three Raspberry Pi 5 boards, each with a Hailo-8L NPU:

- **Face Pi** (teammate, not in this repo): identifies who is standing at the refrigerator.
- **Food Pi** (author, **this repo**): counts 15 produce classes going in and out and serves inventory JSON.
- **Server Pi** (teammate, not in this repo): checks each item against the user's dietary restrictions and suggests recipes with a local LLM.

Teammates built the face and server Pis; their code is not in this repository. See [team/README.md](team/README.md) for the full team system.

![System overview: face recognition and food recognition feed the server Pi, which finds the user, judges each item O/X, recommends recipes and drives the refrigerator screen](docs/images/system-architecture.png)

*System overview (team diagram; this repository contains only the food recognition part). The O/X dietary judgement uses made-up demo users and example rules (course demo, not medical advice). Note: although the diagram summarizes the refresh as 1 s, the server polls face and food inputs every 1 s and pushes screen updates over WebSocket on change, at least 0.2 s apart (see [team/README.md](team/README.md#inter-pi-communication)).*

### Food Pi Pipeline

```text
IMX708 top-down camera (30 FPS)
  -> V5 YOLOv8s INT8 HEF on Hailo-8L
  -> ByteTrack
  -> Zone crossing (outer -> inner = in, inner -> outer = out; neutral band absorbs hand jitter)
  -> Timestamped inventory -> food_result.json (HTTP, 1 Hz) -> Server Pi
```

### On-Device Measurements (Food Pi)

| Measurement | Value |
|---|---:|
| HEF vs ONNX detections on 24 fixed V5 images (same class, IoU ≥ 0.5) | 100 of 102 (98%) |
| Detection time per frame, same Raspberry Pi 5 | CPU 391 ms, Hailo-8L NPU 18.7 ms (21x) |
| Whole pipeline including camera | 30 FPS |

> **Measurement source & discrepancy note:** The HEF/ONNX agreement, latency, and FPS were measured on the Pi during the project and are quoted from the project's submission summary; their logs are not in this repository. The stored V5 reference output ([v5/hef_reference/expected_onnx.json](v5/hef_reference/expected_onnx.json), conf 0.25) has 94 detections, so the 102 come from a comparison run whose threshold was not recorded.

**HEF build:** Hailo DFC 3.33.0 and Model Zoo 2.17.0, `hailomz compile yolov8s --ckpt best.onnx --hw-arch hailo8l --calib-path <calib> --classes 15`, INT8 with 64 calibration images used by the compiler, NMS inside the HEF (score 0.20, IoU 0.70), 23.2 MB. Code, compile script, and record are in [final/README.md](final/README.md). Model weights and HEF files are not in Git.

---

## Tech Stack

| Layer | Details |
|---|---|
| Target hardware | Raspberry Pi 5, Hailo-8L NPU (`hailo8l`), IMX708 camera |
| Detection models | **V5** `YOLOv8s` (deployed INT8 HEF, 15 classes); **V3** `YOLOv8n` (earlier baseline with PC tools) |
| Training, evaluation & export | Windows PC (RTX 5070); Python 3.12 and PyTorch 2.7.1+cu128 (recorded for V3 in [ENV.md](ENV.md)); Ultralytics 8.3.161; exported ONNX: opset 11, static 640×640, no NMS |
| PC verification (V3) | ONNX Runtime 1.22.1 (verified in the V3 `.venv-fridge` PC environment), `pc_tools/` inference & output comparison |
| NPU compilation | Hailo DFC 3.33.0, Hailo Model Zoo 2.17.0 |
| On-device runtime | `hailo-apps` (`HailoInfer`, ByteTrack), zone-crossing inventory logic, HTTP JSON (`food_result.json`) |

---

## Model Evolution: V5 (Deployed) vs V3 (Baseline)

Two distinct model generations are documented in this repository:

- **V5 (YOLOv8s):** Retrained for top-down, hand-held items; compiled to INT8 HEF and deployed on the Food Pi.
- **V3 (YOLOv8n):** First complete baseline trained on public datasets (LVIS fruit/vegetable subset and Bangladesh vegetable dataset), paired with the PC verification tools.

### Latest Model: V5 (YOLOv8s — Compiled & Deployed)

Because the camera looks down into the refrigerator and items enter one at a time in a hand, V5 added Open Images single-object photos, motion-blurred copies, V4 synthetic refrigerator scenes, and generated top-down hand-held scenes (**26,685** training images total).

Evaluation settings: 640×640 input, FP32 PyTorch, conf 0.001, NMS IoU 0.7, max_det 300 (`mAP50 / mAP50-95`, %):

| Test set | Images | V4 YOLOv8s | V5 YOLOv8s |
|---|---:|---:|---:|
| Original test (market stalls and dishes, same set as V3) | 1,273 | 38.76 / 24.15 | 39.86 / 24.69 |
| Open Images test, single objects (13 classes) | 1,017 | 31.85 / 25.33 | 58.77 / 47.82 |
| Open Images test, single large objects (13 classes) | 451 | 32.98 / 27.92 | 68.87 / 60.91 |

Notes on V5 results:
- Open Images has no **eggplant** or **onion**, so both Open Images rows cover 13 of the 15 classes; those two classes have no real single-object evaluation.
- The Open Images test split was not used for training, but V5 trained on Open Images train images while V4 did not, so part of the gain comes from training on the same source.
- A fourth set of generated top-down hand-held scenes (V5 87.31%) is omitted from the table: it used the same generator as training and automatic labels, so it is only for model-to-model comparison.
- The model was selected on validation and evaluated once on test afterwards. ONNX export matches PyTorch mAP within 0.01 percentage points.
- A V6 experiment with extra Roboflow data was not adopted ([v6/leak_check.json](v6/leak_check.json), [STATE.md](STATE.md)). A backup YOLOv8n trained on the V5 data reaches 55.54% mAP50 on the Open Images single-object test.
- Full V5 details, per-class AP50, and checksums: [v5/RESULTS_V5.md](v5/RESULTS_V5.md). Compile and integration guides: [v5/COMPILE.md](v5/COMPILE.md), [v5/INTEGRATION.md](v5/INTEGRATION.md).

### Earlier Baseline: V3 (YOLOv8n — PC Tools Baseline)

- **Scope:** 15 produce classes (`apple`, `banana`, `orange`, `broccoli`, `carrot`, `tomato`, `cucumber`, `eggplant`, `bell pepper`, `lemon`, `strawberry`, `mushroom`, `potato`, `onion`, `cabbage`). Fine-tuned all 15 classes together from COCO-pretrained `yolov8n.pt` (the 5 existing COCO classes were fine-tuned, not frozen; retention/gain was checked only via the 5-class comparison below).
- **Why on-device:** Recognition must react when food goes in or out without cloud dependency, requiring a compact model (YOLOv8n for V3, YOLOv8s for V5; static 640×640 input, opset 11 ONNX) that compiles to a Hailo HEF.
- **Data:** Public datasets only (photographing a real refrigerator was not possible) — a LVIS-based fruit/vegetable subset and the Bangladesh vegetable dataset ([DATA_SOURCES.md](DATA_SOURCES.md)). Splits: train 7,208 / val 1,410 / test 1,273, plus a separate 1,024-image quantization calibration set. Images were grouped by source video and exact/near-duplicate hashes with verified zero overlap across splits (this does not guarantee that every similar place or background was separated, and overlap with COCO pretraining images was not checked).

Fixed test set of 1,273 images (640×640, FP32, batch 1, conf 0.001, NMS IoU 0.7, max_det 300):

| Metric (V3 YOLOv8n) | Evaluation | Value |
|---|---|---:|
| mAP50, 15 classes | 15-class evaluation, CPU | 33.55% |
| mAP50-95, 15 classes | 15-class evaluation, CPU | 19.72% |
| ONNX minus PyTorch mAP50 | 15-class evaluation, CPU | -0.000023 pp |
| Mean AP50 of the 5 COCO classes, original `yolov8n.pt` | 5-class comparison, GPU (only those 5 classes' labels and predictions) | 17.38% |
| Mean AP50 of the 5 COCO classes, V3 | 5-class comparison, GPU (same conditions) | 47.93% |

The 5-class rows come from a separate comparison and cannot be compared directly with the 15-class rows.

![Per-class AP50 bar chart of the V3 YOLOv8n model](docs/images/per-class-ap50.png)

*Per-class AP50 of the earlier **V3 (YOLOv8n)** model on the fixed 1,273-image test set. Plotted with matplotlib directly from [RESULTS.md](RESULTS.md); no other data.*

Notes on V3 results:
- The V2 → V3 gain is small, and AP50-95 dropped for apple, eggplant, bell pepper, lemon, and strawberry.
- Lemon, eggplant, and bell pepper stay weak (AP50-95: 6.37%, 6.75%, 7.58%). Bell pepper boxes are tiny (median 0.389% of image area).
- The test set is not a fully blind external benchmark: a label-mapping bug was found while inspecting V1 test predictions and fixed.
- V1 numbers were withdrawn due to that bug (`Green Banana` was unmapped and the author's `Lemon` labels had been wrongly excluded). They are excluded here and from [RESULTS.md](RESULTS.md); they remain in [Work_Logs/2026-11-08.md](Work_Logs/2026-11-08.md) marked as withdrawn history, and the V1 model, logs, evaluation JSON, and original report are preserved separately.

---

## Limits & Status

### Limits

- **Not evaluated in a real refrigerator:** Tested by showing photos on a phone screen to the camera; real refrigerator viewpoints, hands moving items, lighting, and packaging remain untested.
- **Weak and untested classes:** Carrot, strawberry, and potato remain weak in V5 (Open Images test AP50 25% to 36%); eggplant and onion have no real single-object test.
- **Shared inventory:** The food Pi does not know which user put an item in.
- **Hardware benchmarks:** Do not read published Hailo-8 benchmark tables as Hailo-8L measurements of this model.

### Status & Next Steps

- **Done (V3):** Data audit and label correction, V1–V3 training, test evaluation, COCO 5-class comparison, ONNX export and checks, PC inference/comparison tools ([pc_tools/README.md](pc_tools/README.md)), compile handoff package.
- **Done (V5):** Retraining for top-down hand-held scenes, real single-object evaluation, ONNX export, initial Pi event rule ([v5/pi_integration/fridge_events.py](v5/pi_integration/fridge_events.py)), PC ONNX output decoder (not for HEF output), compile handoff.
- **Done (Final system):** HEF compile for `hailo8l`, HEF vs ONNX comparison, live Pi camera pipeline with ByteTrack and zone counting, and integration with teammates' Pis ([final/README.md](final/README.md)). The final Pi app replaced `fridge_events.py`.
- **Not done / Next:** Photograph real produce in a real refrigerator from the mounted camera and add it to training and evaluation (starting with carrot, strawberry, potato, eggplant, and onion), and support per-user inventory.

---

## Team & Role

This was a university NPU course team project.

- **Author (this repository):** Owned the food recognition node ("Pi B" — data, training, evaluation, ONNX export, PC tools) and, in the final three-Pi system, also compiled the HEF and wrote the food Pi app.
- **Teammates (not in this repository):** Owned the Face Pi and Server Pi ([team/README.md](team/README.md)).
- **AI coding agents:** Most commands and documents were produced with AI coding agents under the author's direction; [Work_Logs/README.md](Work_Logs/README.md) records who did what.

---

## How to Run

### Food Pi App (V5 — Deployed)

See [final/README.md](final/README.md#running) for running the Hailo-8L camera pipeline on the Raspberry Pi 5 and running the Python 3 logic tests (`test_logic.py`, `test_zone.py`).

### PC Tools (V3 — Local Verification)

These tools and paths are for the **V3 YOLOv8n** model (for V5 files, see [v5/RESULTS_V5.md](v5/RESULTS_V5.md)). Models, datasets, the Python environment, and handoff ZIPs are **not in Git** and live in a local `<project-root>` folder:

```text
<project-root>/
  .venv-fridge/                                     Python 3.12 (ultralytics 8.3.161, onnxruntime 1.22.1, torch 2.7.1+cu128)
  v3/deliverables/best.onnx                         V3 model, opset 11, images[1,3,640,640] -> output0[1,19,8400], no NMS
  v3/deliverables/best.pt
  v3/deliverables/classes.json                      class IDs 0-14
  v3/deliverables/hef_reference/images/             fixed 24 comparison images (default demo input)
  v3/deliverables/hef_reference/expected_onnx.json  stored ONNX output (required by default demo)
  v2/calib/                                         1,024 calibration JPEGs
```

File sizes and SHA-256 checksums are in [RESULTS.md](RESULTS.md) and [PC_TOOLS.md](PC_TOOLS.md).

Run the demo on the 24 fixed images (Windows PowerShell, uses the existing environment, installs and downloads nothing):

```powershell
& '<project-root>/.venv-fridge/Scripts/python.exe' ./pc_tools/run_demo.py --project-root '<project-root>'
```

Each run writes annotated images and `predictions.json` to a new `pc_tools/runs/demo_<time>_<id>/` folder (ignored by Git). `reference_comparison.json` is written only for the default fixed folder `hef_reference/images`. Use `--source <folder>` for custom photos and `--model <project-root>/v3/deliverables/best.pt --device 0` for GPU. `pc_tools/infer_images.py` can run standalone but requires `ultralytics==8.3.161` and errors on other versions. A missing detection does not prove an object is absent, and output comparison checks conversion consistency rather than accuracy or HEF success. Details: [PC_TOOLS.md](PC_TOOLS.md).

Draft V3 HEF compile commands on the conversion VM (not run; for V5 use `yolov8s` and follow [v5/COMPILE.md](v5/COMPILE.md)):

```bash
hailomz parse yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l
hailomz compile yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l --classes 15 --calib-path /work/fridge/calib
```

---

## Repository Guide

| Path | Contents |
|---|---|
| [final/README.md](final/README.md) | Final food Pi app, logic tests, HEF compile script and record, V5 evaluation JSON |
| [team/README.md](team/README.md) | Three-Pi team system: face, food, and server parts, results, communication |
| [v5/RESULTS_V5.md](v5/RESULTS_V5.md) | V5 YOLOv8s results, compile steps, and pre-compile handoff |
| [RESULTS.md](RESULTS.md) | V3 final metrics, per-class table, COCO 5-class comparison, confusion pairs, checksums |
| [EXPERIMENTS.md](EXPERIMENTS.md) | V3 low learning rate experiment and pre-fixed selection rule |
| [DATA_SOURCES.md](DATA_SOURCES.md) | Datasets, licenses, label mapping, V1 bug and correction, split audit |
| [ENV.md](ENV.md) | Training environment |
| [VM_CHECK.md](VM_CHECK.md) | Steps to compare HEF output with ONNX |
| [PC_TOOLS.md](PC_TOOLS.md), [pc_tools/README.md](pc_tools/README.md) | PC inference and verification tools |
| [PERFORMANCE_RESEARCH.md](PERFORMANCE_RESEARCH.md) | Later food-list evaluation and improvement plan |
| [v4/RESULTS_V4.md](v4/RESULTS_V4.md), [v6/leak_check.json](v6/leak_check.json) | V4 synthetic-data experiment, V6 overlap check |
| [research_notes.md](research_notes.md) | Background research on models, Hailo toolchain, and datasets |
| [STATE.md](STATE.md), [HANDOFF_home_pc.md](HANDOFF_home_pc.md), [Work_Logs/README.md](Work_Logs/README.md) | Working state, handoff, and day-by-day logs (Korean) |

---

## 한국어 요약

냉장고 안 과채류 15종을 검출하는 온디바이스 AI 프로젝트다. Raspberry Pi 5와 Hailo-8L NPU(`hailo8l`)에서 동작하도록 설계했으며, 집 Windows PC(RTX 5070)에서 학습·평가·ONNX 준비를 하고 최신 배포 모델 **V5(YOLOv8s)**(위에서 내려다보는 카메라와 손에 든 장면에 맞춰 재학습)를 INT8 HEF로 컴파일해 파이에서 실행했다(이전 모델 **V3(YOLOv8n)**의 평가와 PC 도구도 함께 정리했다). **실제 냉장고와 실물로는 평가하지 않았다**(휴대폰 화면 사진으로 시험).

### 최종 시스템과 역할 (2026년 11월)

대학 NPU 수업의 3인 팀 최종 과제로, 라즈베리파이 5 세 대(각 Hailo-8L NPU)로 냉장고 어시스턴트를 구성했다.

- **얼굴 파이(팀원, 이 저장소에 없음):** 냉장고 앞에 선 사용자를 식별.
- **음식 파이(작성자, 이 저장소):** 과채류 15종의 넣음/뺌을 세고 재고를 `food_result.json`으로 전송.
- **서버 파이(팀원, 이 저장소에 없음):** 사용자 식이 제한에 따라 재료를 판정하고 로컬 LLM으로 요리를 추천.

작성자는 식재료 인식(파이 B: 데이터, 학습, 평가, 변환 준비, PC 도구)과 최종 3대 파이 시스템의 HEF 컴파일·음식 파이 앱을 맡았다. 얼굴 파이와 서버 파이는 팀원이 만들었고 이 저장소에 없다([team/README.md](team/README.md)). 명령 실행과 문서 작성의 대부분은 작성자 지시에 따라 AI 코딩 에이전트가 수행했고, 수행 주체는 [작업일지](Work_Logs/README.md)에 기록했다.

### 주요 측정 수치 (음식 파이, V5)

- **검출 속도 (같은 Raspberry Pi 5):** CPU 391 ms → Hailo-8L NPU **18.7 ms (21배)**, 카메라 포함 전체 **30 FPS**
- **HEF vs ONNX 일치율 (고정 입력 24장):** **102개 중 100개 (98%)**
- **출처 및 차이 주의:** 일치율·속도·FPS는 프로젝트 중 파이에서 잰 값을 제출 요약에서 옮긴 것이며, 측정 기록은 저장소에 없다. 저장소의 V5 기준 출력([v5/hef_reference/expected_onnx.json](v5/hef_reference/expected_onnx.json), conf 0.25)은 94개이므로, 102개는 임계값이 기록되지 않은 비교 실행 결과다.
- 최종 파이 코드와 컴파일 기록은 [final/README.md](final/README.md)에 있다. 과거 Hailo-8 공개 성능표를 Hailo-8L 실측으로 읽지 않는다.

### 모델별 결과와 한계 (V5 vs V3)

**V5 (YOLOv8s, 파이에 올린 최종 모델):**
- 기존 test 1,273장에서 mAP50 **39.86%**(mAP50-95 24.69%), 학습에 쓰지 않은 Open Images test 낱개 사진 1,017장에서 **58.77%**(V4 YOLOv8s 31.85%), 큰 물체 451장에서 **68.87%**.
- Open Images에는 가지와 양파가 없어 위 두 수치는 13종 기준이며, 가지·양파의 실제 낱개 평가는 없다. V5는 Open Images train을 학습했고 V4는 하지 않아 같은 출처 학습 이점이 포함된다.
- 생성한 위 시점 장면 세트(87.31%)는 학습 장면과 같은 생성기로 만들고 자동 라벨을 붙여 모델 비교용으로만 쓴다.
- V5 데이터로 학습한 예비 YOLOv8n은 Open Images 낱개 test 55.54%이고, Roboflow 데이터를 더한 V6는 채택하지 않았다. 상세 내용은 [v5/RESULTS_V5.md](v5/RESULTS_V5.md)에 있다.

**V3 (YOLOv8n, 이전 기준 모델 및 PC 도구 대상):**
- 고정 test 1,273장(640 입력)에서 mAP50 **33.55%**, mAP50-95 **19.72%**.
- 별도의 5종 비교(같은 test, GPU, 해당 5종 라벨·예측만)에서 기존 COCO 5종 평균 AP50은 **17.38%(원래 COCO 모델) → 47.93%(V3)**. 기존 5종도 함께 미세조정했으며, 15종 평가와 조건이 달라 직접 비교하지 않는다.
- V2→V3 개선 폭은 작고 일부 클래스(사과, 가지, 파프리카, 레몬, 딸기의 AP50-95)는 낮아졌으며, 레몬·가지·파프리카는 약하다.
- V1 결과에서 라벨 매핑 오류를 발견해 V1 수치는 철회하고 최종 보고에서 제외했다(작업일지에 철회 표시와 함께 이력 보존, 원본 데이터·이전 모델 보존). V1 test 표본을 본 뒤 매핑을 고쳤으므로 test는 완전 블라인드 외부 평가가 아니다.
- 분할 간 그룹/해시 교집합이 0임은 확인했지만, COCO 사전학습 이미지와의 겹침은 확인하지 않았다. 상세 내용은 [RESULTS.md](RESULTS.md)에 있다.

**공통 한계:**
- 공개 정지 이미지(V5는 모델 비교용 생성 장면 세트 포함) 평가와 휴대폰 화면 사진 시험 기준이며, 실제 냉장고 시점·손 가림·조명·포장은 검증하지 않았다.
- 당근, 딸기, 감자는 V5에서도 약하고(Open Images test AP50 25~36%), 누가 넣었는지 모르므로 재고는 공용이다.

### 완료한 작업과 진행 상황

- [x] 공개 데이터 출처·라이선스·다운로드·감사 정리([DATA_SOURCES.md](DATA_SOURCES.md)), 15종 매핑 정정(train 7,208 / val 1,410 / test 1,273 / 별도 calib 1,024)
- [x] Python 3.12 별도 환경·RTX 5070 실제 GPU 연산과 학습 검증([ENV.md](ENV.md)), V3 추가 학습 및 val 기준 채택([EXPERIMENTS.md](EXPERIMENTS.md)), test 평가·COCO 5종 비교·ONNX export/checker·출력 정합성 확인([RESULTS.md](RESULTS.md))
- [x] PC 추론·비교 및 모델/출력/ZIP 검사 도구(실제 24장 CPU/GPU 출력 500개 대응, 오류/좌표/구조 검사 15개 통과, 한 줄 데모, [pc_tools/README.md](pc_tools/README.md))와 모델·calib·비교 입력 전달 ZIP·체크섬([VM_CHECK.md](VM_CHECK.md))
- [x] V5: 위 시점·손에 든 장면 재학습(26,685장), 실제 낱개 사진 평가, ONNX export, 초기 파이 이벤트 규칙, 컴파일 인계([v5/RESULTS_V5.md](v5/RESULTS_V5.md))
- [x] 최종 시스템: DFC 3.33 / Model Zoo 2.17에서 V5 `yolov8s / hailo8l / 15종` HEF 컴파일([final/hef_compile/HEF_RESULT.md](final/hef_compile/HEF_RESULT.md)), HEF·ONNX 비교 98%(제출 요약 수치, 기록 없음), IMX708 실시간 인식(NPU 18.7 ms, 전체 30 FPS), ByteTrack·구역 판정·서버 파이 연동([final/README.md](final/README.md); 초기 `v5/pi_integration/fridge_events.py` 규칙 대체)
- [ ] 실제 냉장고와 실물 촬영으로 평가, 조명·가림 검증
- [ ] 사용자별 재고(현재는 공용 재고)

### 실행 방법 (V3 모델 PC 도구)

모델, 데이터, 가상환경, 대용량 ZIP은 Git에 없다. 로컬 프로젝트 폴더(`<project-root>`)를 위 영어 절의 구조로 두고, 저장소 폴더의 PowerShell에서 실행한다.

```powershell
& '<project-root>/.venv-fridge/Scripts/python.exe' ./pc_tools/run_demo.py --project-root '<project-root>'
```

기존 모델과 가상환경을 쓰며 새로 설치하거나 내려받지 않는다. 사진 24장의 표시 결과와 JSON을 매번 새 폴더에 저장한다. 기본 데모에는 `v3/deliverables/hef_reference/expected_onnx.json`이 필요하며, 저장된 ONNX 출력과의 비교는 기본 고정 입력 폴더를 쓸 때만 만든다. `infer_images.py`를 따로 쓸 때는 `ultralytics==8.3.161`이 필요하다. 미검출은 물체가 없다는 보장이 아니고, 출력 일치 검사는 정답 정확도나 HEF 성공 판정이 아니다. 자세한 실행법과 체크섬은 [PC_TOOLS.md](PC_TOOLS.md)와 [RESULTS.md](RESULTS.md)에 있다.

### 이어서 읽기

[STATE.md](STATE.md) → [v5/HANDOFF_FOR_AI.md](v5/HANDOFF_FOR_AI.md) → [v5/RESULTS_V5.md](v5/RESULTS_V5.md). V3 기록은 [HANDOFF_home_pc.md](HANDOFF_home_pc.md)와 [RESULTS.md](RESULTS.md), 조사 근거는 [research_notes.md](research_notes.md), 요청·결정·검증 이력은 [작업일지](Work_Logs/README.md)를 본다.
