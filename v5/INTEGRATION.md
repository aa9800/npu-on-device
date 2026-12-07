# 팀 통합 안내 — 냉장고 과채류 검출 모델 V5

## 한 줄 요약

위에서 내려다보는 카메라로 **손에 든 과채류 한 개를 냉장고에 넣고 빼는 순간**을 잡는 YOLOv8s 검출 모델이다. 모델은 프레임마다 "무엇이 어디에 있는지"만 알려 주고, **넣었는지/뺐는지 판단은 여러 프레임을 모아 하는 별도 코드**(`pi_integration/fridge_events.py`)가 한다.

## 역할 분담 제안

| 담당 | 할 일 | 이 ZIP에서 쓸 것 |
|---|---|---|
| 컴파일 (VM) | ONNX → HEF, 24장 출력 비교, 칩 속도 측정 | `COMPILE.md`, `model/`, `calib/`, `hef_reference/` |
| 파이 (카메라·추론) | IMX708 영상 → HEF 추론 → 검출 목록 | `model/labels_hailo.json`, 아래 "입출력 규격" |
| 이벤트 판정 | 검출 목록 → 넣음/뺌 이벤트 | `pi_integration/fridge_events.py` |
| 앱·서버 | 이벤트 → 재고·기한 표시 | 이벤트 형식(아래) |

## 클래스 (ID 순서 고정)

| ID | 이름 | ID | 이름 | ID | 이름 |
|---:|---|---:|---|---:|---|
| 0 | apple 사과 | 5 | tomato 토마토 | 10 | strawberry 딸기 |
| 1 | banana 바나나 | 6 | cucumber 오이 | 11 | mushroom 버섯 |
| 2 | orange 오렌지 | 7 | eggplant 가지 | 12 | potato 감자 |
| 3 | broccoli 브로콜리 | 8 | bell_pepper 파프리카 | 13 | onion 양파 |
| 4 | carrot 당근 | 9 | lemon 레몬 | 14 | cabbage 양배추 |

## 입출력 규격

- **입력:** 640×640 RGB. 원본 프레임을 비율 유지로 줄이고 남는 곳을 회색(114)으로 채우는 letterbox. HEF는 uint8 그대로 넣는다(/255는 HEF 안에서).
- **출력(HEF, NMS 포함 컴파일 시):** 클래스별 상자 목록. 형식은 컴파일 후 실제로 확인한다(`COMPILE.md` 3절).
- **출력(PC ONNX):** `[1,19,8400]` → `pi_integration/postprocess_raw.py` 의 `decode()` 로 변환. PC에서 Ultralytics 결과와 24장 모두 같은 클래스, 94개 상자 모두 1픽셀 이내로 확인했다. **HEF 출력에는 쓰지 않는다.** HEF를 NMS 없이 6개 Conv 말단에서 잘라 컴파일하면 원시 헤드 텐서가 나와 DFL·좌표 디코딩이 따로 필요하다. Hailo NMS 포함 컴파일(기본)을 권장한다.
- **좌표 되돌리기:** letterbox 비율 `r` 과 여백 `left, top` 으로 `x = (x640 - left) / r`.

## 권장 설정

| 항목 | 값 | 근거 |
|---|---|---|
| conf (한 프레임 단독 판단) | 0.50~0.55 | 검증 세트에서 평균 F1 최대: Open Images 0.55, 위 시점 0.53 |
| conf (여러 프레임 누적 판정) | 0.40 | 누적 판정이 한 프레임 오검출을 걸러 주므로 조금 낮춰 놓침을 줄인다 |
| NMS IoU | 0.7 | 학습·평가와 같은 값 |
| 누적 판정 | 3번 이상 보이고, 4프레임 연속 안 보이면 트랙 종료, 화면 15% 이상 이동 | `fridge_events.py` 기본값. **실제 영상으로 다시 맞춰야 함** |

## 이벤트 형식 (`fridge_events.py` 출력)

```json
{"event": "in", "class_id": 0, "class": "apple", "conf": 0.81, "frames": 6, "t": 1731474000.12}
```

- `event`: `in`(넣음) / `out`(뺌). 물건이 화면의 `inside_edge` 쪽으로 움직이다 사라지면 `in`. 카메라 설치 방향에 맞춰 `inside_edge` 를 `bottom/top/left/right` 중 하나로 정한다.
- 같은 클래스는 `cooldown`(기본 2초) 안에 한 번만 낸다.
- 자기 점검: `python fridge_events.py` → `self-test ok (4 cases)` (빠른/느린 이동, 끊긴 관측, 반대 방향).
- 클래스 ID는 0~14 (`classes.json`). `labels_hailo.json` 처럼 0번이 배경인 앱 출력은 1을 빼서 넘긴다.

## 성능 (정직하게)

| 평가 | mAP50 | 의미 |
|---|---:|---|
| Open Images test 낱개 실제 사진 (1,017장) | 58.8% | 실제 사진 기준. 가장 믿을 만한 수치 |
| 같은 세트 중 큰 물체만 (451장) | 68.9% | 손에 든 한 개에 가까운 조건 |
| 위 시점 손에 든 장면 (생성 이미지 122장) | 87.3% | 학습과 같은 생성기라 부풀려짐. 비교용 |
| 기존 시장·식탁 사진 test (1,273장) | 39.9% | 사용 장면과 다른 무더기 사진 |

- **약한 클래스:** 당근·딸기·감자(실제 사진 25~36%). 가지·양파는 실제 사진 평가 자체가 없다.
- **미검증:** 실제 냉장고 위 카메라 영상, Hailo 양자화 후 정확도, 파이 실제 FPS.
- 세부 수치와 데이터 출처는 `RESULTS_V5.md`.

## 실제 영상을 받으면 꼭 할 것

1. 넣는 장면 영상 몇 개로 `conf_th`, `min_hits`, `lost_frames`, `min_travel`, `inside_edge` 를 맞춘다.
2. 클래스별로 놓치는 것/헷갈리는 것을 기록해 학습 담당에게 보낸다. 실제 영상 일부를 학습에 넣는 것이 지금 가장 효과가 큰 개선이다.

## 라이선스·출처

Open Images(주석 CC BY 4.0, 이미지 CC BY 2.0 표시), LVIS 기반 공개 subset(MIT 표시), Bangladesh Mendeley v1(CC BY 4.0). 합성 이미지는 SDXL base 1.0(OpenRAIL++-M)으로 만들었고 상자는 OWLv2로 달았다. 발표·보고서에 출처를 밝힌다.
