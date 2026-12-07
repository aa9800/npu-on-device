# NPU On-Device: Refrigerator Produce Recognition

An object detector for 15 kinds of fruit and vegetables, trained to run on a Hailo-8L NPU attached to a Raspberry Pi 5 inside a refrigerator. The latest model is **V5 (YOLOv8s)**, retrained for a top-down camera and items held in a hand; the earlier V3 (YOLOv8n) is documented below with its PC tools. The V5 model was compiled to an INT8 HEF and runs on the Pi at 18.7 ms per frame on the NPU (391 ms on the Pi's CPU), with tracking and in/out counting, as one part of a three-Pi team project. **It has not been evaluated in a real refrigerator.**

![Per-class AP50 bar chart of the V3 YOLOv8n model](docs/images/per-class-ap50.png)

Per-class AP50 of the earlier V3 model (YOLOv8n) on the fixed 1,273-image test set. Chart drawn with matplotlib from the per-class table in [RESULTS.md](RESULTS.md); no other data.

## Final system (November 2026)

The finished course project is a refrigerator assistant built on three Raspberry Pi 5 boards, each with a Hailo-8L NPU: a face Pi recognises who is standing at the refrigerator, a food Pi (this repository) counts produce going in and out, and a server Pi checks each item against the user's dietary restrictions and suggests recipes with a local LLM. Teammates built the face and server Pis; their code is not in this repository. The whole team system is described in [team/](team/README.md).

Food Pi pipeline: IMX708 camera looking down at the refrigerator opening (30 FPS) → V5 YOLOv8s HEF on the Hailo-8L → ByteTrack → zone crossing (outer zone to inner zone = in, inner to outer = out, with an empty band in between to absorb hand jitter) → inventory with the time each item went in → `food_result.json`, published over HTTP once per second for the server Pi.

| Measurement (food Pi) | Value |
|---|---:|
| HEF vs ONNX detections on the 24 fixed V5 images (same class, IoU ≥ 0.5) | 100 of 102 (98%) |
| Detection time per frame, same Raspberry Pi 5 | CPU 391 ms, Hailo-8L NPU 18.7 ms (21x) |
| Whole pipeline including camera | 30 FPS |

The HEF/ONNX agreement, latency and FPS were measured on the Pi during the project and are quoted from the project's submission summary; their logs are not in this repository. The stored V5 reference output (`v5/hef_reference/expected_onnx.json`, conf 0.25) has 94 detections, so the 102 come from a comparison run whose threshold was not recorded.

HEF: Hailo DFC 3.33.0 and Model Zoo 2.17.0, `hailomz compile yolov8s --ckpt best.onnx --hw-arch hailo8l --calib-path <calib> --classes 15`, INT8 with 64 calibration images used by the compiler, NMS inside the HEF (score 0.20, IoU 0.70), 23.2 MB. Code, compile script and record: [final/](final/README.md). The model files are not in Git.

Limits: tested by showing photos on a phone screen to the camera, not with real food in a real refrigerator; carrot, strawberry and potato stay weak (Open Images test AP50 25 to 36%); the inventory is shared because the food Pi does not know who put an item in.

## Summary for reviewers

The What, Data and Results paragraphs describe V3 (YOLOv8n), the first complete model with PC tools. V5 (YOLOv8s), the latest model, follows after the V3 results.

**What.** One detector for 15 produce classes (apple, banana, orange, broccoli, carrot, tomato, cucumber, eggplant, bell pepper, lemon, strawberry, mushroom, potato, onion, cabbage). It starts from the COCO-pretrained `yolov8n.pt`, which already knows 5 of these classes, and fine-tunes all 15 classes together (the old 5 are fine-tuned too, not frozen). Whether the old 5 kept or gained accuracy was checked only by the 5-class comparison on the fixed test set below.

**Why on-device.** The target is a refrigerator camera: a Raspberry Pi 5 with a Hailo-8L NPU and an IMX708 camera. Recognition should react when food goes in or out and should not depend on a cloud service, so the model has to be small (YOLOv8n for V3, YOLOv8s for V5; static 640x640 input, opset 11 ONNX) and compile to a Hailo HEF.

**Data.** Public data only, since photographing a real refrigerator was not possible: a LVIS-based fruit and vegetable subset and the Bangladesh vegetable dataset (licenses and limits in [DATA_SOURCES.md](DATA_SOURCES.md)). Splits: train 7,208, val 1,410, test 1,273, plus a separate 1,024-image calibration set for quantization. Images were grouped by source video and by exact and near-duplicate hashes, and the group and hash overlap between all splits was checked to be zero. This does not guarantee that every similar place or background was separated, and overlap with the COCO images used for pretraining was not checked.

**Results.** The numbers below are for V3 (YOLOv8n). All use the same fixed test set of 1,273 images, 640x640 input, FP32, batch 1, conf 0.001, NMS IoU 0.7, max_det 300.

| Metric | Evaluation | Value |
|---|---|---:|
| mAP50, 15 classes | 15-class evaluation, CPU | 33.55% |
| mAP50-95, 15 classes | 15-class evaluation, CPU | 19.72% |
| ONNX minus PyTorch mAP50 | 15-class evaluation, CPU | -0.000023 percentage points |
| Mean AP50 of the 5 COCO classes, original COCO `yolov8n.pt` | 5-class comparison, GPU, only those 5 classes' labels and predictions | 17.38% |
| Mean AP50 of the 5 COCO classes, V3 | 5-class comparison, GPU, same conditions | 47.93% |

The 5-class rows come from a separate comparison and cannot be compared directly with the 15-class rows. Later models (V4 and V5) are summarised in the next section; V5 YOLOv8s is the model that was compiled and deployed.

Limits that matter when reading these numbers:

- The gain from the last training step (V2 to V3) is small, and some classes went down (AP50-95 fell for apple, eggplant, bell pepper, lemon and strawberry).
- Lemon, eggplant and bell pepper stay weak (AP50-95 6.37%, 6.75%, 7.58%). Bell pepper boxes are tiny: median 0.389% of the image area.
- The test set is not a fully blind external benchmark: a label-mapping bug was found while looking at V1 test predictions and then fixed.
- The V1 numbers were withdrawn because of that bug (Green Banana was not mapped to banana, and the author's Lemon labels had been wrongly excluded). Its numbers are excluded from this README and from the final report in RESULTS.md. They still appear in the day-by-day log ([Work_Logs/2026-11-08.md](Work_Logs/2026-11-08.md)) as history, marked as withdrawn; the V1 model and logs are kept.
- All evaluation is on public still images. Real refrigerator viewpoints, hands moving items, lighting and packaging have not been tested.

**Latest model: V5 (YOLOv8s).** The camera looks down into the refrigerator and items go in one at a time, held in a hand, so V5 added single-object photos from Open Images, motion-blurred copies, the V4 synthetic refrigerator scenes and generated top-down hand-held scenes (26,685 training images in total). Test results, 640 input, FP32, conf 0.001, NMS IoU 0.7, max_det 300 (mAP50 / mAP50-95, %):

| Test set | Images | V4 YOLOv8s | V5 YOLOv8s |
|---|---:|---:|---:|
| Original test (market stalls and dishes, same set as above) | 1,273 | 38.76 / 24.15 | 39.86 / 24.69 |
| Open Images test, single objects | 1,017 | 31.85 / 25.33 | 58.77 / 47.82 |
| Open Images test, single large objects | 451 | 32.98 / 27.92 | 68.87 / 60.91 |

- Open Images has no eggplant or onion, so both Open Images rows cover 13 of the 15 classes; eggplant and onion have no real single-object evaluation.
- The Open Images test split was not used for training, but V5 trained on Open Images train images and V4 did not, so part of the gain comes from training on the same source.
- A fourth set of generated top-down hand-held scenes (V5 87.31%) is left out of the table: it was made by the same generator as the training scenes and labelled automatically, so it only compares models.
- The model was selected on validation and the test sets were evaluated once afterwards. The table shows PyTorch results; the ONNX export gives the same mAP within 0.01 percentage points.
- A V6 with extra Roboflow data was not adopted; its overlap check against the evaluation images is in [v6/leak_check.json](v6/leak_check.json) and the decision in [STATE.md](STATE.md). A backup YOLOv8n trained on the V5 data reaches 55.54% mAP50 on the Open Images single-object test.
- Details, per-class AP50 and file checksums: [v5/RESULTS_V5.md](v5/RESULTS_V5.md). Compile steps and team integration: [v5/COMPILE.md](v5/COMPILE.md), [v5/INTEGRATION.md](v5/INTEGRATION.md).

**Status.**

- Done: data audit and label correction, training (V1 to V3), test evaluation, before/after comparison for the COCO classes, ONNX export and checks, PC inference and output-comparison tools ([pc_tools/](pc_tools/README.md)), a handoff package for compilation.
- Done for V5: retraining for the top-down hand-held use case, evaluation on real single-object photos, ONNX export, an in/out event rule for the Pi side ([v5/pi_integration/fridge_events.py](v5/pi_integration/fridge_events.py)), an ONNX output decoder for PC checks (not for HEF output), and a compile handoff.
- Done in the final system: HEF compile for `hailo8l`, HEF vs ONNX comparison, the camera pipeline on the Pi with ByteTrack and zone counting, and integration with the teammates' Pis ([final/](final/README.md)). The final Pi app replaced the earlier `fridge_events.py` rule.
- Not done: evaluation with real food in a real refrigerator, and per-user inventory.

**Next.** Photograph real produce in a real refrigerator from the mounted camera and add it to training and evaluation, starting with the weak classes (carrot, strawberry, potato) and the two classes with no real single-object test (eggplant, onion).

**Team and role.** This was a university NPU course team project. The author owned the food recognition part (the "Pi B" side: data, training, evaluation, export and the PC tools). In the final three-Pi system the author also compiled the HEF and wrote the food Pi app; teammates owned the face Pi and the server Pi, which are not in this repository ([team/](team/README.md)). Most commands and documents were produced with AI coding agents under the author's direction; [Work_Logs/](Work_Logs/README.md) records who did what.

## How to run the PC tools (V3 model)

These tools and paths are for the V3 YOLOv8n model; V5 files are listed in [v5/RESULTS_V5.md](v5/RESULTS_V5.md).

Models, datasets, the Python environment and the handoff ZIPs are **not in Git**. They live in a local project folder (written `<project-root>` below) with this layout:

```text
<project-root>/
  .venv-fridge/                     Python 3.12 environment (ultralytics 8.3.161, onnxruntime 1.22.1, torch 2.7.1+cu128)
  v3/deliverables/best.onnx         V3 model, opset 11, images[1,3,640,640] -> output0[1,19,8400], no NMS
  v3/deliverables/best.pt
  v3/deliverables/classes.json      class IDs 0-14
  v3/deliverables/hef_reference/images/              fixed 24 comparison images (default demo input)
  v3/deliverables/hef_reference/expected_onnx.json    stored ONNX output, required by the default demo
  v2/calib/                         1,024 calibration JPEGs
```

File sizes and SHA-256 checksums are in [RESULTS.md](RESULTS.md) and [PC_TOOLS.md](PC_TOOLS.md).

Demo on the 24 fixed images (Windows, uses the existing environment, installs and downloads nothing):

```powershell
& '<project-root>/.venv-fridge/Scripts/python.exe' ./pc_tools/run_demo.py --project-root '<project-root>'
```

Each run writes annotated images and `predictions.json` to a new `pc_tools/runs/demo_<time>_<id>/` folder (ignored by Git). The comparison with the stored ONNX output (`reference_comparison.json`) is written only when the input is the default fixed folder `hef_reference/images`. Use `--source <folder>` for your own photos and `--model <project-root>/v3/deliverables/best.pt --device 0` for the GPU. `pc_tools/infer_images.py` can also run on its own, but it requires `ultralytics==8.3.161` and raises an error with any other version. A missing detection does not prove the object is absent, and the output comparison checks conversion consistency, not accuracy or HEF success. Details: [PC_TOOLS.md](PC_TOOLS.md).

Draft HEF compile commands for the V3 model on the conversion VM (not run yet; for V5 use `yolov8s` and follow [v5/COMPILE.md](v5/COMPILE.md)):

```bash
hailomz parse yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l
hailomz compile yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l --classes 15 --calib-path /work/fridge/calib
```

## Documents

| File | Contents |
|---|---|
| [RESULTS.md](RESULTS.md) | Final metrics, per-class table, COCO 5-class comparison, confusion pairs, checksums |
| [EXPERIMENTS.md](EXPERIMENTS.md) | V3 low learning rate experiment and its pre-fixed selection rule |
| [DATA_SOURCES.md](DATA_SOURCES.md) | Datasets, licenses, label mapping, V1 bug and correction, split audit |
| [ENV.md](ENV.md) | Training environment |
| [VM_CHECK.md](VM_CHECK.md) | Steps to compare HEF output with ONNX |
| [PC_TOOLS.md](PC_TOOLS.md), [pc_tools/](pc_tools/README.md) | PC inference and verification tools |
| [PERFORMANCE_RESEARCH.md](PERFORMANCE_RESEARCH.md) | Later food-list evaluation and improvement plan |
| [team/](team/README.md) | The three-Pi team system: face, food and server parts, results, communication |
| [final/](final/README.md) | Final food Pi app, logic tests, HEF compile script and record, V5 evaluation JSON |
| [v5/](v5/RESULTS_V5.md) | V5 YOLOv8s results, compile steps and the pre-compile handoff |
| [v4/](v4/RESULTS_V4.md), [v6/](v6/leak_check.json) | V4 synthetic-data experiment, V6 overlap check |
| [research_notes.md](research_notes.md) | Background research on models, Hailo toolchain and datasets |
| [STATE.md](STATE.md), [HANDOFF_home_pc.md](HANDOFF_home_pc.md), [Work_Logs/](Work_Logs/README.md) | Working state, handoff and day-by-day logs (Korean) |

Do not read the published Hailo-8 benchmark tables as Hailo-8L measurements of this model.

---

## 한국어 요약

냉장고 안 과채류 15종을 찾는 검출 모델이다. 최신 모델은 위에서 내려다보는 카메라와 손에 든 물건에 맞춰 다시 학습한 **V5(YOLOv8s)**이고, 아래 "결과와 한계"는 이전 모델 V3(YOLOv8n) 기준이다. 대상 장치는 Raspberry Pi 5에 붙인 Hailo-8L NPU(`hailo8l`)다. 집 Windows PC(RTX 5070)에서 학습, 평가, ONNX 준비를 했고, V5를 INT8 HEF로 컴파일해 파이에서 실행했다. 같은 파이에서 검출 1장이 CPU 391 ms, NPU 18.7 ms(21배)이고, 카메라를 포함한 전체 처리는 30 FPS다. HEF와 ONNX의 검출은 고정 입력 24장에서 102개 중 100개(98%)가 일치했다. **실제 냉장고와 실물로는 평가하지 않았다**(휴대폰 화면 사진으로 시험). 일치율·속도·FPS는 프로젝트 중 파이에서 잰 값을 제출 요약에서 옮긴 것이고, 측정 기록은 저장소에 없다. 최종 파이 코드와 컴파일 기록은 [final/](final/README.md)에 있다.

최종 과제는 라즈베리파이 3대로 만든 냉장고 어시스턴트다. 얼굴 파이가 사용자를 알아보고, 음식 파이(이 저장소)가 넣고 뺀 과채류를 세며, 서버 파이가 사용자의 식이 제한에 따라 재료를 판정하고 로컬 LLM으로 요리를 추천한다. 얼굴 파이와 서버 파이는 팀원이 만들었고 이 저장소에 없다. 팀 전체 시스템 설명은 [team/](team/README.md)에 있다.

대학 NPU 수업의 팀 과제다. 작성자는 식재료 인식(파이 B: 데이터, 학습, 평가, 변환 준비, PC 도구)을 맡았고, 최종 3대 파이 시스템에서는 HEF 컴파일과 음식 파이 앱도 맡았다. 얼굴 파이와 서버 파이는 팀원이 맡았고 이 저장소에 없다([team/](team/README.md)). 명령 실행과 문서 작성의 대부분은 작성자 지시에 따라 AI 코딩 에이전트가 수행했고, 수행 주체는 작업일지에 기록했다.

### 완료한 작업

- 최종 시스템: V5 HEF 컴파일, 파이 카메라 실시간 인식(ByteTrack, 구역 판정), 서버 파이 연동 ([final/](final/README.md))
- 공개 데이터 출처, 라이선스, 다운로드, 감사 정리 ([DATA_SOURCES.md](DATA_SOURCES.md))
- 15종 매핑 정정, train 7,208장 / val 1,410장 / test 1,273장과 별도 calib 1,024장 구성
- Python 3.12 별도 환경 구성, RTX 5070 실제 연산과 학습 검증 ([ENV.md](ENV.md))
- V3 추가 학습과 val 기준 채택 ([EXPERIMENTS.md](EXPERIMENTS.md))
- 최종 test 평가, COCO 5종 전후 비교, ONNX export와 checker, 출력 정합성 확인 ([RESULTS.md](RESULTS.md))
- 사진 추론, 표시 사진과 JSON 저장, 모델/출력/ZIP 검사 코드 ([pc_tools/README.md](pc_tools/README.md))
- 실제 24장에서 CPU/GPU 출력 500개 대응, 오류/좌표/구조 검사 15개 통과, 한 줄 데모 확인
- 모델, calib, 비교 입력을 담은 전달 ZIP과 체크섬 준비 ([VM_CHECK.md](VM_CHECK.md))
- V5: 위 시점·손에 든 장면에 맞춘 재학습(26,685장), 실제 낱개 사진 평가, ONNX export, 파이용 넣음/뺌 이벤트 규칙 코드, 컴파일 인계 ([v5/RESULTS_V5.md](v5/RESULTS_V5.md))

### 결과와 한계

V3 기준으로 고정 test 1,273장, 640 입력에서 mAP50은 **33.55%**, mAP50-95는 **19.72%**다. 별도의 5종 비교(같은 test, GPU, 해당 5종 라벨과 예측만)에서 기존 COCO 5종의 평균 AP50은 **17.38%(원래 COCO 모델)에서 47.93%(V3)**가 됐다. 기존 5종도 함께 미세조정했으며, 15종 평가와 조건이 달라 직접 비교하지 않는다.

- 마지막 추가 학습(V2→V3)의 개선 폭은 작고, 일부 클래스(사과, 가지, 파프리카, 레몬, 딸기의 AP50-95)는 오히려 낮아졌다.
- 레몬, 가지, 파프리카는 여전히 약하다.
- V1 결과에서 라벨 매핑 오류를 발견해 V1 수치는 철회했고 최종 보고에서 제외했다. 작업일지에는 철회 표시와 함께 이력으로 남아 있다. 원본 데이터와 이전 모델은 보존했다.
- 분할 간 그룹/해시 교집합이 0임은 확인했지만, COCO 사전학습 이미지와의 겹침은 확인하지 않았다.
- 위 test 수치는 V3 모델 기준이다. 최신 V5 YOLOv8s는 같은 test 1,273장에서 mAP50 39.86%, 학습에 쓰지 않은 Open Images test 낱개 사진 1,017장에서 58.77%(V4 YOLOv8s 31.85%), 그중 큰 물체만 고른 451장에서 68.87%다. Open Images에는 가지와 양파가 없어 이 두 수치는 13종 기준이다. V5는 Open Images train을 학습했고 V4는 하지 않았으므로 이 차이에는 같은 출처를 학습한 이점이 포함된다. 생성한 위 시점 장면 세트(87.31%)는 학습 장면과 같은 생성기로 만들고 자동 라벨을 붙여 모델 비교용으로만 쓴다. V5 데이터로 학습한 예비 YOLOv8n은 Open Images 낱개 test에서 55.54%이고, Roboflow 데이터를 더한 V6는 채택하지 않았다. 자세한 내용은 [v5/RESULTS_V5.md](v5/RESULTS_V5.md)에 있고, HEF로 컴파일해 파이에 올린 모델이 V5다.
- V1 test 표본을 본 뒤 매핑을 고쳤으므로 test는 완전 블라인드인 외부 평가가 아니다.
- 공개 정지 이미지 평가이며, 실제 냉장고 시점, 손 가림, 조명, 포장은 검증하지 않았다.

V3 지표의 조건과 한계는 [RESULTS.md](RESULTS.md), V5 지표는 [v5/RESULTS_V5.md](v5/RESULTS_V5.md)에 있다.

### 실행 방법 (V3 모델 PC 도구)

모델, 데이터, 가상환경, 대용량 ZIP은 Git에 없다. 로컬 프로젝트 폴더(`<project-root>`)에 위 영어 절의 구조로 둔다. 저장소 폴더의 PowerShell에서 다음을 실행한다.

```powershell
& '<project-root>/.venv-fridge/Scripts/python.exe' ./pc_tools/run_demo.py --project-root '<project-root>'
```

기존 모델과 가상환경을 쓰며 새로 설치하거나 내려받지 않는다. 사진 24장의 표시 결과와 JSON을 매번 새 폴더에 저장한다. 기본 데모에는 `v3/deliverables/hef_reference/expected_onnx.json`이 필요하며, 저장된 ONNX 출력과의 비교는 기본 고정 입력 폴더를 쓸 때만 만든다. `infer_images.py`를 따로 쓸 때는 `ultralytics==8.3.161`이 필요하다. 내 사진 실행법, GPU 옵션, JSON 규격은 [PC_TOOLS.md](PC_TOOLS.md)를 본다. 미검출은 물체가 없다는 보장이 아니고, 출력 일치 검사는 정답 정확도나 HEF 성공 판정이 아니다. 체크섬과 정확한 파일 목록은 [RESULTS.md](RESULTS.md)와 [PC_TOOLS.md](PC_TOOLS.md)에 있다.

### 진행 상황

- [x] DFC 3.33 / Model Zoo 2.17에서 V5 **yolov8s / hailo8l / 15종** HEF 컴파일([final/hef_compile/HEF_RESULT.md](final/hef_compile/HEF_RESULT.md)), HEF·ONNX 검출 비교 98%(제출 요약 수치, 비교 기록은 저장소에 없음)
- [x] 파이: IMX708 카메라 실시간 인식, NPU 18.7 ms, 전체 30 FPS
- [ ] 실제 냉장고와 실물 촬영으로 평가, 조명/가림 검증
- [x] ByteTrack과 구역 판정으로 넣음/뺌 집계, 넣은 시각 기록, 서버 파이와 연동 ([final/](final/README.md)). 초기 `v5/pi_integration/fridge_events.py` 규칙은 최종 앱으로 대체됐다.
- [ ] 사용자별 재고(지금은 누가 넣었는지 모름)

과거 Hailo-8 공개 성능표를 Hailo-8L 실측으로 읽지 않는다.

### 이어서 읽기

[STATE.md](STATE.md) → [v5/HANDOFF_FOR_AI.md](v5/HANDOFF_FOR_AI.md) → [v5/RESULTS_V5.md](v5/RESULTS_V5.md). V3 기록은 [HANDOFF_home_pc.md](HANDOFF_home_pc.md)와 [RESULTS.md](RESULTS.md)에 있다. 조사 근거는 [research_notes.md](research_notes.md), 요청, 결정, 검증 이력은 [작업일지](Work_Logs/README.md)를 본다.
