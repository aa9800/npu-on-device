# Current State — NPU On-Device

기준: **2026-11-14 KST**, 수행자 Claude Code(집 PC) · 저장소 `aa9800/npu-on-device`.

## V5 최종 모델과 Hailo-8L 컴파일 인계 — 2026-11-14

- 최종 모델 **V5 YOLOv8s**. Open Images test 낱개 실제 사진 mAP50 58.77%, 큰 물체만 68.87%, 기존 시장 사진 test 39.86%. 위 시점 생성 장면 87.31%는 부풀려진 비교용 수치.
- 전달 ZIP은 사용자가 Google 드라이브에 올렸다. 다음 단계는 노트북 VM에서 HEF 컴파일·출력 비교·속도 측정. 상세: [v5/HANDOFF_FOR_AI.md](v5/HANDOFF_FOR_AI.md).
- V6(Roboflow 데이터 추가)는 평가 사진 겹침을 발견해 제거 후 재학습했으나 실제 사진 평가에서 V5를 넘지 못해 불채택: [v6/leak_check.json](v6/leak_check.json).
- 예비 YOLOv8n(V5 데이터) 완료: Open Images test 낱개 mAP50 55.54%. 전달 ZIP `fridge15_v5n_yolov8n_hailo8l.zip` SHA256 25c014fa3dd9cb5256a59892dead8ea4c871ff71bf08ed6afaa3fd2146c32852.
- 확인 못함: 실제 냉장고 영상 성능, HEF 컴파일 성공, 양자화 후 정확도, 파이 FPS.

## 이전 기록 — 2026-11-11 (Codex)

## V4 로컬 산출물과 음식 목록 평가 — 2026-11-11

- 집 PC `C:/fridge_project/v4/deliverables/`에 YOLOv8n과 YOLOv8s의 PT·ONNX가 있고 두 모델의 파일 SHA256과 클래스 맵을 확인했다. 이전 V3 문서와 ZIP은 당시 결과이며, 이 ZIP에는 V4가 들어 있지 않다.
- V4 성능 조사에서 기존 네 체크포인트를 검증 1,410장으로 평가했다. 음식 이름 목록 기준에서 V4-n 실제 사진만 학습한 별도 실험 체크포인트의 고정 conf 0.25 F1은 78.7%, 전체 목록 완전 일치는 611/1,410이었다. 현재 검증의 장면을 나눠 임계값을 튜닝했을 때 고정값보다 낮았다. [실험 조건과 개선 순서](PERFORMANCE_RESEARCH.md)
- V4 실제 냉장고 인식, Hailo-8L 컴파일 및 파이 성능·서버 전송은 확인 못함이다. 배포 모델과 임계값은 이번 조사에서 확정하지 않았다.

## 완료 작업 Git 정리 — 2026-11-09

사용자가완료한작업을Git에정리해올리라고후속지시했다. 작은실행코드8개·사용법·버전/검증요약을 [pc_tools/](pc_tools/README.md)에포함했고README에완료/미완료목록을모았다. 기존모델·데이터·가상환경·대용량ZIP은계속제외한다. 저장소코드에서도실제24장500검출대응/검사15개를통과했다. --project-root로기존산출물경로를지정할수있으며한글경로로그는프로세스UTF-8로출력한다. 생성폴더는.gitignore에명시했다.

## 집 PC 후속 도구 완료 — 2026-11-09

[PC_TOOLS.md](PC_TOOLS.md)에 실행법을 기록했다. `C:/fridge_project/pc_tools/`의도구로 로컬이미지추론·표시사진/JSON저장, ONNX구조/클래스검사, 모델출력일대일비교, 전달ZIP무결성검사를실행할수있다. 모델과학습데이터는그대로V3/V2이며 추가학습/설치/기기접속없음.

- 실행: `C:/fridge_project/.venv-fridge/Scripts/python.exe C:/fridge_project/pc_tools/run_demo.py` (PowerShell에서는맨앞에 &).
- 도구ZIP: `C:/fridge_project/pc_tools_bundle.zip`(약23KB), 모델/사진/가상환경미포함. 원래166MB V3모델ZIP은변경하지않았다.
- 실제24장 ONNX/CPU·PT/CPU·PT/RTX5070 각각500검출, 같은클래스IoU≥0.95에서모두대응. 기본데모도성공했고표시사진24장을저장했다. 구조/변환/손상/오류단위검사15개통과.
- 세추론의Python소켓호출시도0건, 이번공용AppData설정파일SHA256불변. OS전체/네이티브네트워크감사를뜻하지않는다. 설정은도구자체runtime_config에격리했다.
- 실제HEF출력/원시텐서어댑터는아직없다. VM/파이에서후처리결과를정해진JSON으로저장하면비교할수있다. 입출고트래커·미확인객체검출·알레르기/기한로직은이번도구에포함하지않는다.

## 11월 9일 시점 모델 기록 — V3

11월8일 사용자 후속 승인으로 같은 YOLOv8n을 낮은 학습률로 추가 학습했다. **검증 분할에서 개선돼 V3를 최종 채택**했다. 데이터는 라벨 정정본 V2 그대로이며, 원본과 V2 모델/ZIP은 보존했다. [RESULTS.md](RESULTS.md), [EXPERIMENTS.md](EXPERIMENTS.md)에 실제 수치와 선택 근거를 기록했다.

- 데이터: LVIS subset + Bangladesh 공개v1. aicook 미사용. train7208장/141762상자, val1410장/21707상자, test1273장/18442상자, 별도calib1024장. 이미지·라벨·분할·ID0~14를 이번 실험에서 바꾸지 않았다.
- V3: V2 best.pt에서 SGD lr0=0.001/momentum0.9로 미세조정. 선행1epoch+ONNX gate 후 최대30epoch/patience10으로 시작해 **23epoch 정상 조기종료, 학습 중 best13epoch**. 시험 가중치는 본 학습에 쓰지 않았다.
- 채택 규칙을 실험 전에 고정했다. 동일val1410장/GPU FP32/batch16/640/conf0.001/NMS IoU0.7/max_det300/rectFalse에서 fitness가 **0.209364530→0.218897171**로 개선됐다. val mAP50 **33.19→34.42%**, mAP50-95 **19.57→20.50%**. 선택에는 test를 쓰지 않았다.
- 선택 확정 후 같은test1273장/CPU FP32/batch1/640/conf0.001/NMS IoU0.7/max_det300/rectFalse에서 최종 PT: **P41.06%, R38.94%, mAP50 33.55209%, mAP50-95 19.71610%**. V2는33.33889%/19.33428%였다. P/R은 최대 평균F1 운영점이다.
- 기존 COCO5종 평균AP50 **17.38%(학습 전)→47.64%(V2)→47.93%(V3)**, AP50-95 **11.28→30.43→31.01%**. 같은1273장·5종GT/예측만·GPU FP32 조건이다. 평균 향상이 모든 클래스 향상을 뜻하지는 않는다. V2대비 사과 AP50-95는 소폭 하락했다.
- ONNX checker 통과: opset11/static FP32/NMS미포함, images[1,3,640,640] → output0[1,19,8400]. 동일test의 ONNX−PT 차이는 mAP50 **−0.000023%p**, mAP50-95 **−0.000006%p**다.
- 추가 학습·검증1298.07초, torch최대할당3140058624bytes/예약5031067648bytes. 정확한 설정/로그/JSON은 `C:/fridge_project/v3/`에 보존했다. `LOW_LR_PIPELINE_COMPLETE`/exit0을 확인했다. 실행 중인 추가 학습은 없다.

## V3 전달 위치 (2026-11-09 기준, 최신 V5는 맨 위 절)

| 산출물 | 로컬 경로 |
|---|---|
| 최종 모델·ONNX·YAML·클래스표 | `C:/fridge_project/v3/deliverables/`의best.pt/best.onnx/data.yaml/classes.json |
| 전달 ZIP | `C:/fridge_project/v3/handoff_fridge15_hailo8l.zip` |
| 캘리브레이션1024JPEG | 기존 `C:/fridge_project/v2/calib/` 유지 |
| 고정 비교 입력24PNG·PT/ONNX기대출력 | `C:/fridge_project/v3/deliverables/hef_reference/` |
| 실제 실행 근거 | `C:/fridge_project/v3/metadata/`, `logs/`, `runs/`, `scripts/` |

모델/PT/ONNX/YAML 체크섬은 RESULTS, ZIP 실제크기·SHA256·CRC 검사는 `v3/metadata/transfer_archive.json`을 본다. ZIP은 원본 학습데이터/가상환경을 포함하지 않는다. 기존V2전달본은 보존하지만 이 절의 11월 9일 전달본에는 V3가 포함된다. V4 위치와 검증 상태는 문서 상단을 참고한다. Git에는 작은문서와PC도구소스/검증요약을올리고모델/데이터/가상환경은제외한다.

고정 비교 입력24장은 calib에서 골라640PNG로 준비했으며 원본 라벨 기준15종을 포함한다. conf0.25/NMS IoU0.7/max_det300/CPU에서 PT500개·ONNX500개가 동일클래스 IoU≥0.95로 모두 대응됐다. 이것은 float변환 정합성 점검이며 GT기반 정확도나 HEF 성공 판정이 아니다. [VM_CHECK.md](VM_CHECK.md)에 변환 비교 순서를 정리했다.

## 클래스 ID — 변경 없음

```text
0 apple        1 banana       2 orange       3 broccoli     4 carrot
5 tomato       6 cucumber     7 eggplant     8 bell_pepper  9 lemon
10 strawberry  11 mushroom    12 potato      13 onion       14 cabbage
```

## 한계와 다음 담당

- 개선 폭은 작다. 최종 AP50-95 하위는 lemon6.37%, eggplant6.75%, bell_pepper7.58%다. 사과·가지·파프리카·레몬·딸기의 test AP50-95는 V2보다 낮다. 이test결과로 다시 모델을 선택하거나 학습률을 재튜닝하지 않았다. 추가 반복 학습만으로 약한 클래스 문제가 해결됐다고 주장하지 않는다.
- V1 Green Banana 누락/Lemon 제외 오류는 원본XML로 고쳤고 V1 평가 수치는 철회했다. V1 초기 중단 원인은 **사용자 확인: 토큰 부족**이다. V1/V2/V3의 정상 조기종료와 구분한다.
- V1 test표본 열람 후 매핑을 고친 이력이 있어 완전 블라인드인 신규 외부 평가는 아니다. 사전학습COCO와LVIS의 원천 이미지 겹침 목록 대조도 미수행이다. 모든 실제 장소/배경 중복을 제거했다고 보장하지 않는다.
- calib는713분할그룹이며312장이 한BD영상이다. 파프리카9장 등 편중·실제 냉장고 시점 부족, Lemon 식물종 미확인과 불완전 라벨·가림/묶음 단위 차이 한계가 있다.
- **노트북VM 담당:** DFC3.33/Model Zoo2.17에서 `--hw-arch hailo8l --classes 15`로 컴파일, ONNX→HEF 정확도/전처리/출력 비교. 실제 HEF 성공·양자화 정확도는 **확인 못함**이다.
- **파이 담당:** IMX708 실영상·FPS/지연·손가림·입출고 트래커·기한·알레르기 표시. 집PC에서는 VM/파이 접속·HEF 생성·실시간 통합을 수행하지 않았다. 최신 표시 결정은 알레르기 항상×, 미확인△다.

[HANDOFF_home_pc.md](HANDOFF_home_pc.md)가 사용자 결정 정본이다. [ENV](ENV.md), [DATA_SOURCES](DATA_SOURCES.md), [연구 노트](research_notes.md), [11월8일 시작 일지](Work_Logs/2026-11-08.md), [11월9일 완료 일지](Work_Logs/2026-11-09.md)를 함께 본다. 기존Python패키지/드라이버는 유지했다. 최초Ultralytics import의 공용settings초기화 부작용은 ENV에 보존했다.
