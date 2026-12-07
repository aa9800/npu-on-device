# NPU On-Device: Refrigerator Produce Recognition

An object detector for 15 kinds of fruit and vegetables, trained to run on a Hailo-8L NPU attached to a Raspberry Pi 5 inside a refrigerator. The latest model is **V5 (YOLOv8s)**, retrained for a top-down camera and items held in a hand; the earlier V3 (YOLOv8n) is documented below with its PC tools. Training, evaluation, ONNX export and PC-side verification tools are done. **HEF compilation and the run on the Pi have not been done yet.**

![Per-class AP50 bar chart of the V3 YOLOv8n model](docs/images/per-class-ap50.png)

Per-class AP50 of the earlier V3 model (YOLOv8n) on the fixed 1,273-image test set. Chart drawn with matplotlib from the per-class table in [RESULTS.md](RESULTS.md); no other data.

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

The 5-class rows come from a separate comparison and cannot be compared directly with the 15-class rows. Later models (V4 and V5) are summarised in the next section; V5 YOLOv8s is the model handed over for HEF compilation.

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
- Not done: HEF compile for `hailo8l`, quantization accuracy, any run on the Raspberry Pi (FPS, latency), running the in/out event rule on the Pi with real refrigerator video, and the expiry and allergy display.

**Next.** Compile the V5 ONNX model (`yolov8s`) to a HEF with Hailo DFC 3.33 and Model Zoo 2.17 for `hailo8l` with 15 classes, then compare HEF and ONNX outputs on the V5 fixed 24 images ([v5/COMPILE.md](v5/COMPILE.md); [VM_CHECK.md](VM_CHECK.md) is the V3 version). After that, measure FPS and latency on the Pi with the IMX708 camera and add real refrigerator photos to the evaluation ([PERFORMANCE_RESEARCH.md](PERFORMANCE_RESEARCH.md)).

**Team and role.** This was a university NPU course team project. The author owned the food recognition part (the "Pi B" side: data, training, evaluation, export and the PC tools). A teammate owned face recognition and user information on a second Pi, which is not in this repository. Most commands and documents were produced with AI coding agents under the author's direction; [Work_Logs/](Work_Logs/README.md) records who did what.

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
| [v5/](v5/RESULTS_V5.md) | V5 YOLOv8s results, compile steps, Pi integration code and handoff |
| [v4/](v4/RESULTS_V4.md), [v6/](v6/leak_check.json) | V4 synthetic-data experiment, V6 overlap check |
| [research_notes.md](research_notes.md) | Background research on models, Hailo toolchain and datasets |
| [STATE.md](STATE.md), [HANDOFF_home_pc.md](HANDOFF_home_pc.md), [Work_Logs/](Work_Logs/README.md) | Working state, handoff and day-by-day logs (Korean) |

Do not read the published Hailo-8 benchmark tables as Hailo-8L measurements of this model.

---

## 한국어 요약

냉장고 안 과채류 15종을 찾는 검출 모델이다. 최신 모델은 위에서 내려다보는 카메라와 손에 든 물건에 맞춰 다시 학습한 **V5(YOLOv8s)**이고, 아래 "결과와 한계"는 이전 모델 V3(YOLOv8n) 기준이다. 대상 장치는 Raspberry Pi 5에 붙인 Hailo-8L NPU(`hailo8l`)다. 집 Windows PC(RTX 5070)에서 학습, 평가, ONNX 준비와 PC 검증 도구까지 마쳤다. **실제 HEF 컴파일과 파이 실행은 아직 하지 않았다.**

대학 NPU 수업의 팀 과제다. 작성자는 식재료 인식(파이 B: 데이터, 학습, 평가, 변환 준비, PC 도구)을 맡았고, 팀원이 다른 파이에서 얼굴 인식과 사용자 정보를 맡았다(이 저장소에 없음). 명령 실행과 문서 작성의 대부분은 작성자 지시에 따라 AI 코딩 에이전트가 수행했고, 수행 주체는 작업일지에 기록했다.

### 완료한 작업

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
- 위 test 수치는 V3 모델 기준이다. 최신 V5 YOLOv8s는 같은 test 1,273장에서 mAP50 39.86%, 학습에 쓰지 않은 Open Images test 낱개 사진 1,017장에서 58.77%(V4 YOLOv8s 31.85%), 그중 큰 물체만 고른 451장에서 68.87%다. Open Images에는 가지와 양파가 없어 이 두 수치는 13종 기준이다. V5는 Open Images train을 학습했고 V4는 하지 않았으므로 이 차이에는 같은 출처를 학습한 이점이 포함된다. 생성한 위 시점 장면 세트(87.31%)는 학습 장면과 같은 생성기로 만들고 자동 라벨을 붙여 모델 비교용으로만 쓴다. V5 데이터로 학습한 예비 YOLOv8n은 Open Images 낱개 test에서 55.54%이고, Roboflow 데이터를 더한 V6는 채택하지 않았다. 자세한 내용은 [v5/RESULTS_V5.md](v5/RESULTS_V5.md)에 있고, HEF 컴파일 대상은 V5다.
- V1 test 표본을 본 뒤 매핑을 고쳤으므로 test는 완전 블라인드인 외부 평가가 아니다.
- 공개 정지 이미지 평가이며, 실제 냉장고 시점, 손 가림, 조명, 포장은 검증하지 않았다.

모든 지표의 조건과 한계는 [RESULTS.md](RESULTS.md)에 있다.

### 실행 방법 (V3 모델 PC 도구)

모델, 데이터, 가상환경, 대용량 ZIP은 Git에 없다. 로컬 프로젝트 폴더(`<project-root>`)에 위 영어 절의 구조로 둔다. 저장소 폴더의 PowerShell에서 다음을 실행한다.

```powershell
& '<project-root>/.venv-fridge/Scripts/python.exe' ./pc_tools/run_demo.py --project-root '<project-root>'
```

기존 모델과 가상환경을 쓰며 새로 설치하거나 내려받지 않는다. 사진 24장의 표시 결과와 JSON을 매번 새 폴더에 저장한다. 기본 데모에는 `v3/deliverables/hef_reference/expected_onnx.json`이 필요하며, 저장된 ONNX 출력과의 비교는 기본 고정 입력 폴더를 쓸 때만 만든다. `infer_images.py`를 따로 쓸 때는 `ultralytics==8.3.161`이 필요하다. 내 사진 실행법, GPU 옵션, JSON 규격은 [PC_TOOLS.md](PC_TOOLS.md)를 본다. 미검출은 물체가 없다는 보장이 아니고, 출력 일치 검사는 정답 정확도나 HEF 성공 판정이 아니다. 체크섬과 정확한 파일 목록은 [RESULTS.md](RESULTS.md)와 [PC_TOOLS.md](PC_TOOLS.md)에 있다.

### 다음 작업 (미완료)

- [ ] 노트북 VM: DFC 3.33 / Model Zoo 2.17에서 V5 **yolov8s / hailo8l / 15종** HEF 컴파일, 양자화 전후 비교 ([v5/COMPILE.md](v5/COMPILE.md))
- [ ] 파이: IMX708 실영상 인식, FPS/지연, 조명/가림 검증
- [ ] 넣음/뺌 이벤트 규칙(코드는 `v5/pi_integration/`에 있음)의 파이 통합과 실영상 조정, 입고일과 참고 보관기간, 알레르기/미확인 표시 통합

집 PC에서 VM과 파이에는 접속하지 않았다. HEF 실제 출력과 SDK 원시 텐서 어댑터도 아직 없다. 과거 Hailo-8 공개 성능표를 Hailo-8L 실측으로 읽지 않는다.

### 이어서 읽기

[STATE.md](STATE.md) → [v5/HANDOFF_FOR_AI.md](v5/HANDOFF_FOR_AI.md) → [v5/RESULTS_V5.md](v5/RESULTS_V5.md). V3 기록은 [HANDOFF_home_pc.md](HANDOFF_home_pc.md)와 [RESULTS.md](RESULTS.md)에 있다. 조사 근거는 [research_notes.md](research_notes.md), 요청, 결정, 검증 이력은 [작업일지](Work_Logs/README.md)를 본다.
