# Current State — NPU On-Device

기준: 2026-11-08 23:22 KST · 수행자 Codex · 비공개 저장소 `aa9800/npu-on-device`.

## 추가 실험 진행 중 — 2026-11-08 사용자 후속 승인

같은YOLOv8n에서낮은학습률0.001/SGD/최대30epoch/patience10추가실험을시작했다. 기존V2최종본은보존하며후보교체는동일val1410장fitness로만결정한다. [EXPERIMENTS.md](EXPERIMENTS.md)에선택규칙을사전고정했다. 1epoch학습·검증149.61초와ONNX gate를통과했고현재본추가학습진행중이다. 후속pipeline `C:/fridge_project/v3/scripts/low_lr.py pipeline`, 진행 `v3/metadata/pipeline_state.json`, 학습진행 `v3/metadata/main_progress.json`, 로그 `v3/logs/pipeline.log`. 실행중작업을중복시작하지않는다.

## 기존 V2 집 PC 작업 완료

사용자 승인 범위의 공개 데이터 준비 → 15종 전이학습 → test 평가 → ONNX export·비교를 실제 완료했다. 최종 결과는 **V2 정정본**이다. [RESULTS.md](RESULTS.md)에 조건·전체 지표·클래스별 개수·전후 비교·체크섬을 기록했다.

- 학습 데이터: LVIS subset + Bangladesh 공개 v1. aicook은 HTTP403 접근 제한으로 미사용이며 로그인 필요 여부는 확인 못함이다.
- train **7,208장 / 141,762상자**, val **1,410장 / 21,707상자**, test **1,273장 / 18,442상자**, 별도 calib **1,024장**. 클래스0~14는 아래 순서 그대로다. 모두 train50상자 이상이다.
- V1은95epoch까지 실행한 후 최종 표본 검토에서 Green Banana 매핑 누락과 Lemon 제외 오류를 발견했다. **V1 평가 수치는 철회했다.** 원본/모델/보고서/로그는 보존했다.
- V1 초기 작업 중단 원인은 **토큰 부족**으로 정정한다(2026-11-08 사용자 직접 확인). 이전의 원인 미확인 기록은 당시 점검 시점의 상태다. V2의21epoch 조기종료·검증best1 및 최종 모델/평가 수치는 그대로다.
- V2는 같은 이미지·분할·그룹·ID를 유지하고 원본 XML로만 라벨을 정정했다. V1 마지막95epoch last.pt에서 같은 YOLOv8n 15종을 추가 미세조정했다. 예측 상자를 GT로 사용하지 않았다.
- V2 1epoch 학습·ONNX gate 통과 후 epochs100/patience20으로 시작해 **21epoch에서 정상 조기종료, val fitness 최고1epoch의 best 선택**. V2 학습·검증1192.48초; V1 기록시간과 합계7834.62초(시험/export/test/공백·유실계산 제외).
- 최종 test 전체15종 PT: **P41.02%, R38.92%, mAP50 33.33889%, mAP50-95 19.33428%**. 1273장 전체,640×640/batch1/FP32/conf0.001/NMS IoU0.7/max_det300/rect=False/CPU 조건이다. P/R은 최대 평균F1 운영점이다.
- 기존 COCO5종은 같은1273장·5종GT/예측·GPU FP32 조건으로 **평균AP50 17.38→47.64%, 평균AP50-95 11.28→30.43%**. 원본 모델 ID를 맞춰 따로 비교했다.
- ONNX checker 통과: opset11, `images[1,3,640,640]` → `output0[1,19,8400]`, static/FP32/NMS미포함. 같은 CPU test에서 ONNX−PT 차이 mAP50 **+0.000007%p**, mAP50-95 **−0.000008%p**.
- 최종 데이터10,915장 원본/사본SHA256, 이전판 이미지/분할/그룹 동일, 저장 라벨 유효성, 분할간 그룹/해시 교집합0 검사를 통과했다. 후속 파이프라인은 `V2_PIPELINE_COMPLETE`/exit0으로 종료됐다. 중복 학습을 시작하지 않는다.

## 최종 로컬 전달 위치

| 산출물 | 로컬 경로 |
|---|---|
| 최종 PT | `C:/fridge_project/v2/deliverables/best.pt` |
| 최종 ONNX | `C:/fridge_project/v2/deliverables/best.onnx` |
| 최종 YAML | `C:/fridge_project/v2/deliverables/data.yaml` |
| ID 확인표 | `C:/fridge_project/v2/deliverables/classes.json` |
| 캘리브레이션1024JPEG | `C:/fridge_project/v2/calib/` |
| 정확한 환경·근거·지표·로그 | `C:/fridge_project/v2/metadata/`, `logs/`, `runs/` |


전달용 로컬 ZIP(모델·문서·calib1024JPEG, 약154MB): **`C:/fridge_project/v2/handoff_fridge15_hailo8l.zip`**. 원본 학습 데이터/가상환경은 미포함이며 Git에 올리지 않는다. ZIP의 실제 크기·SHA256·CRC 검사 결과는 `C:/fridge_project/v2/metadata/transfer_archive.json`에 기록한다.

기존 `C:/fridge_project/deliverables/`는 V1이므로 최종 전달에 쓰지 않는다. 원본 데이터는 `C:/fridge_project/raw/`에 보존했다. 모델/데이터/가상환경/실행 스크립트는 Git에 올리지 않는다.

## 클래스 순서 — HANDOFF 그대로

```text
0 apple        1 banana       2 orange       3 broccoli     4 carrot
5 tomato       6 cucumber     7 eggplant     8 bell_pepper  9 lemon
10 strawberry  11 mushroom    12 potato      13 onion       14 cabbage
```

## 품질 한계와 다음 담당

- 약한 클래스 AP50-95: lemon6.94%, eggplant7.80%, bell_pepper7.88%. 완료는 학습/검증 산출물 완료이며 실제 냉장고에서 충분히 잘 인식한다는 판정이 아니다. Lemon의 식물 종, 가림/작은 물체·묶음 단위·라벨 완전성은 미확인이다.
- V1 test 예측 표본 열람 후 버그를 고쳐 재학습했으므로 V2 test는 완전히 블라인드인 신규 외부 평가가 아니다. V2 모델 선택·조기종료는 val로만 했으며 test로 하이퍼파라미터/임계값을 튜닝하지 않았다. LVIS/COCO 사전학습 이미지 겹침 목록 대조는 미수행이다.
- calib1024장은713분할그룹이며312장이 한BD영상이다. 파프리카는9장이고 실제 냉장고 시점 대표성이 부족하다.
- **노트북 Ubuntu VM 담당:** DFC3.33/Model Zoo2.17, `--hw-arch hailo8l --classes 15`로 컴파일 후 같은 이미지의 ONNX→HEF 정확도를 비교한다. 실제 HEF 성공/양자화 정확도는 **확인 못함**이다.
- **파이 담당:** Raspberry Pi5/HAILO8L/IMX708 실기 FPS·지연·인식·트래커·입출고·기한·알레르기 표시. 집 PC에서는 VM/파이 접속·HEF 생성·실시간 통합을 수행하지 않았다.
- 최신 표시 결정: 알레르기 음식은 신선도와 무관하게 항상×, 미확인은△. 해당 로직 구현은 이 학습 작업의 산출물에 포함되지 않는다.

## 이어서 읽을 문서

[HANDOFF_home_pc.md](HANDOFF_home_pc.md) → 이 STATE → [RESULTS.md](RESULTS.md), [ENV.md](ENV.md), [DATA_SOURCES.md](DATA_SOURCES.md). [research_notes.md](research_notes.md)의 과거 후보/Python3.11/HAILO8 수치와 충돌하면 최신 사용자 정정과 실제 실행 기록을 우선한다. 목표는 HAILO8L이다. [작업일지](Work_Logs/2026-11-08.md)에 중단 복원08·라벨 정정09·완료10을 보존한다.

계정 생성/새 로그인/비밀값 입력/보안·시스템·드라이버 변경은 하지 않았다. 기존 Python 패키지는 유지했지만 첫 Ultralytics import의 공용settings.json 초기화 부작용은 ENV에 별도로 기록했다.
