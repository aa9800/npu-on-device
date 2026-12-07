# 냉장고 과채류 15종 — V5 결과 (2026-11-12)

사용 조건(2026-11-11 사용자 설명): 카메라는 냉장고 위쪽에서 아래를 내려다보고, 물건은 한 개씩 손에 들고 빠르게 넣는다. 우선순위는 **넣는 순간 인식**이다. V1~V4 산출물은 보존했다. HEF 컴파일·양자화·파이 실행·실제 냉장고 촬영 평가는 **미수행**이다.

## 전달 모델

`C:/fridge_project/v5/deliverables/yolov8s/` — YOLOv8s, 15종, 클래스 순서는 V3와 같다(`classes.json`).

| 파일 | bytes | SHA256 |
|---|---:|---|
| best.pt | 22,514,154 | `d7663c9855464feec289f6c2f37ca0e4ac49730889a861f8e95420dcd09c87e5` |
| best.onnx | 44,740,715 | `b4834e4cc843a06d8b890411f5819ec9c153730933c3524bfc8a5e3a683fefdb` |

ONNX: opset 11, static FP32 `images[1,3,640,640]` → `output0[1,19,8400]`, NMS 미포함, checker 통과. export 설정은 V3와 같다.

## 왜 데이터를 바꿨나 (진단)

V4-s의 test 예측을 정답과 겹쳐 보니(`v4/diag/`), 기존 평가 사진은 시장 좌판 무더기·가판대·썰어 놓은 접시가 대부분이고 방글라데시 데이터의 정답 상자는 무더기를 임의로 묶어 놓았다. 정답 상자의 47%가 사진 면적 0.5% 미만이다. 또 V4-s는 처음 보는 낱개 사진(Open Images)에서 버섯·감자·양배추를 거의 찾지 못했다(AP50 1~6%).

## 학습 데이터 (26,685장, 640 / batch16 / AMP / seed0 / optimizer auto / 최대 120epoch, patience 25 → 101epoch에서 종료)

| 재료 | 장수 | 출처·방법 |
|---|---:|---|
| 기존 실제 | 7,208 | V2 train (LVIS subset + Bangladesh) |
| Open Images 낱개 | 5,997 | OI V6 train 상자 주석, 대상 13종(가지·양파 없음). IsGroupOf·IsDepiction 상자가 있는 사진 제외, 클래스당 상한 2,500장 |
| OI 모션 블러 사본 | 2,709 | 큰 물체 사진에 직선 블러 |
| V4 합성 | 6,000 | SDXL 냉장고 배경 + 오려낸 물체 |
| 손에 든 장면(정면) | 721 | SDXL 생성, 상자는 OWLv2 |
| 손에 든 장면(위 시점) | 1,350 ×2 | SDXL 생성, 상자는 OWLv2. 2회 포함 |
| 위 시점 모션 블러 사본 | 1,350 | |

생성 장면의 클래스는 프롬프트로 정했고, 상자 위치만 텍스트 조건 검출기(OWLv2)로 찾았다. 우리 YOLO 예측을 라벨로 쓰지 않았다. 생성 장면 라벨에는 누락·오류가 섞여 있다(전수 검사 안 함).

## test 결과 (GPU FP32 / batch16 / 640 / conf0.001 / NMS IoU0.7 / max_det300, mAP50 / mAP50-95 %)

| 평가 세트 | 사진 | V4-s | V5-s PT | V5-s ONNX |
|---|---:|---|---|---|
| 기존 test (시장·식탁) | 1,273 | 38.76 / 24.15 | 39.86 / 24.69 | 39.86 / 24.69 |
| Open Images test 낱개 | 1,017 | 31.85 / 25.33 | 58.77 / 47.82 | 58.77 / 47.83 |
| Open Images test 낱개·큰 물체 | 451 | 32.98 / 27.92 | 68.87 / 60.91 | 68.87 / 60.91 |
| 위 시점 손에 든 장면(생성, 보류분) | 122 | 65.81 / 55.82 | 87.31 / 78.75 | 87.30 / 78.75 |

- Open Images test는 공식 test 분할이고 학습에 쓰지 않았다. V4-s는 Open Images를 본 적이 없으므로 이 차이에는 '같은 출처를 학습했다'는 이점이 포함된다.
- '낱개·큰 물체'는 모든 상자가 사진 면적 1.5% 이상이고 CLIP 판정을 통과한 사진이다. 반으로 자른 과일도 섞여 있어 '통째'만은 아니다.
- 위 시점 세트는 학습 데이터와 같은 생성기로 만든 이미지이고 라벨도 자동이다. 실제 카메라 성능이 아니라 모델 간 비교용이다.
- 모델 선택은 val로 했고 test는 선택 뒤 한 번 평가했다. 후보가 V5-s 하나뿐이라 test로 고른 것은 없다.

클래스별 AP50 (V4-s → V5-s): 
- Open Images test: apple 54→71, banana 65→74, orange 35→56, broccoli 42→64, carrot 16→25, tomato 55→68, cucumber 36→61, bell_pepper 22→70, lemon 47→75, strawberry 29→34, mushroom 1→73, potato 6→36, cabbage 4→55
- 위 시점: apple 68→97, banana 64→66, orange 79→94, broccoli 55→88, carrot 38→72, tomato 78→82, cucumber 80→100, eggplant 45→100, bell_pepper 73→92, lemon 98→97, strawberry 67→86, mushroom 36→78, potato 48→69, onion 79→89, cabbage 79→100

## 한계

- 실제 냉장고·실제 카메라(IMX708, 위에서 아래) 영상으로 평가한 적이 없다.
- 가지·양파는 실제 낱개 사진 보강이 없다(Open Images에 상자 클래스 없음). 위 시점 세트의 가지 100%는 클래스당 8장 안팎의 생성 이미지 결과라 신뢰도가 낮다.
- 당근·딸기·감자는 Open Images test에서 25~36%로 낮다.
- YOLOv8s의 Hailo-8L 컴파일·양자화 정확도·FPS 미확인.
- Open Images 이미지는 CC BY 2.0 표시이나 개별 이미지 권리는 확인하지 않았다. SDXL base 1.0은 OpenRAIL++-M 라이선스다.

## 재현

스크립트 `v5/scripts/`, 로그 `v5/logs/`, 수치 `v5/metadata/eval_*.json`, 학습 목록 `v5/datasets/v5.yaml`.
