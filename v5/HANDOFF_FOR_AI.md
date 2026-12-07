# 다른 AI(노트북)에게 넘기는 인계서 — V5 YOLOv8s, Hailo-8L 컴파일 단계

> **2026-12 추가:** 이 문서는 HEF 컴파일 전에 쓴 인계서다. 실제 컴파일 기록과 최종 파이 코드는 [../final/](../final/README.md)에 있다.

작성: 2026-11-14 KST, 집 Windows PC의 Claude Code. 읽는 대상: 노트북에서 이어서 작업할 AI(Claude, Codex 등)와 사람.
이 문서 하나만 읽고 내일 작업을 시작할 수 있도록 썼다. 숫자와 경로는 실제 실행 기록에서 옮겼다. 확인하지 못한 것은 "확인 못함"이라고 적었다.

---

## 0. 지금 해야 할 일 (요약)

> **주의:** 드라이브 ZIP 안의 문서(`COMPILE.md`, `INTEGRATION.md`)와 `pi_integration/` 코드는 2026-11-14 Codex 검수 전 판이다. 모델·calib·기대 출력은 그대로 유효하고, **문서와 코드는 이 저장소 `v5/` 판을 우선한다.** 고친 내용: HEF 출력에 `postprocess_raw.py` 를 쓰지 말 것, calib 일부 시험 시 앞 256장 금지, 예비 n 사용법, `labels_hailo.json` ID 차이, 이벤트 판정 버그 2개.

1. 사용자가 Google 드라이브에 올린 **`fridge15_v5_yolov8s_hailo8l.zip`** 을 노트북 VM으로 옮긴다.
   - 크기 197,125,974 bytes, SHA256 `bff42862aa675fc4884e0d62ed56c95c70dbc783c4bea52506946ca5b84ec7a3`
   - 풀면 `fridge15_v5/` 폴더. 그 안 `SHA256SUMS.txt` 로 `sha256sum -c SHA256SUMS.txt`.
2. 이 저장소의 `v5/COMPILE.md` 순서대로(ZIP 안의 판은 검수 전 판) ONNX → HEF 컴파일 (모델 이름 **yolov8s**, 대상 **hailo8l**, 15클래스).
3. 컴파일한 HEF로 `hef_reference/images/` 24장을 추론해 `expected_onnx.json` 과 비교 (양자화 손실 확인).
4. `hailortcli run` 으로 칩 처리량 측정, 파이 실제 파이프라인 FPS 측정.
5. s가 막히거나 느리면 **예비 YOLOv8n ZIP**(`fridge15_v5n_yolov8n_hailo8l.zip`)으로 같은 절차를 반복한다 (6절).
6. 파이 쪽은 `pi_integration/fridge_events.py` 로 넣음/뺌 이벤트를 만든다 (`INTEGRATION.md`).

**학습은 더 이상 할 수 없다.** 사용자가 집 PC(RTX 5070)를 내일부터 쓸 수 없다고 했다. 노트북에서 재학습을 시도하지 말고, 있는 모델(V5-s, 예비 V5-n) 안에서 해결한다.

---

## 1. 프로젝트와 사용 조건 (사용자가 직접 밝힌 것)

- 주제: 냉장고 과채류 15종을 온디바이스 NPU(라즈베리파이 5 + **Hailo-8L**)에서 인식.
- **카메라는 냉장고 위쪽에 붙여 아래를 내려다본다(top-down).** 넣는 동작을 인식하는 용도.
- 물건은 여러 개가 쌓인 채가 아니라 **한 개씩 손에 들고 빠르게** 들어간다 → 순간 포착, 모션 블러 내성이 중요.
- 우선순위는 **넣는 순간 인식**. 냉장고 안 재고 확인은 있으면 좋은 정도. 하나만 제대로 할 수 있다면 넣는 쪽.
- **15종 유지.** 클래스를 줄이는 것은 원하지 않았다("주제가 냉장고 과채류인데 너무 허접").
- 모델은 **s가 더 좋으면 s**. n 고정이 아니다.
- 실제 냉장고 사진·파이·Hailo 장치는 학습 기간에 없었다. 공개 데이터와 합성 데이터로 대체했다.

클래스 ID (V3부터 고정, 바꾸지 말 것):
`0 apple, 1 banana, 2 orange, 3 broccoli, 4 carrot, 5 tomato, 6 cucumber, 7 eggplant, 8 bell_pepper, 9 lemon, 10 strawberry, 11 mushroom, 12 potato, 13 onion, 14 cabbage`

---

## 2. 최종 모델 V5-s

| 항목 | 값 |
|---|---|
| 구조 | YOLOv8s (Ultralytics 8.3.161), 15클래스 |
| best.pt | 22,514,154 bytes, SHA256 `d7663c9855464feec289f6c2f37ca0e4ac49730889a861f8e95420dcd09c87e5` |
| best.onnx | 44,740,715 bytes, SHA256 `b4834e4cc843a06d8b890411f5819ec9c153730933c3524bfc8a5e3a683fefdb` |
| ONNX | opset 11, 입력 `images [1,3,640,640]` FP32, 출력 `output0 [1,19,8400]`, NMS 미포함, dynamic False, simplify False |
| 검출 헤드 말단 노드 | `/model.22/cv2.0/cv2.0.2/Conv`, `/model.22/cv3.0/cv3.0.2/Conv`, `/model.22/cv2.1/cv2.1.2/Conv`, `/model.22/cv3.1/cv3.1.2/Conv`, `/model.22/cv2.2/cv2.2.2/Conv`, `/model.22/cv3.2/cv3.2.2/Conv` |
| 학습 | COCO yolov8s.pt에서 시작, 26,685장, 640, batch16, AMP, seed0, optimizer auto, 최대 120epoch/patience 25 → 101epoch 종료 |
| 집 PC 위치 | `C:/fridge_project/v5/deliverables/yolov8s/` |

### 최종 test 평가 (GPU FP32, 640, conf 0.001, NMS IoU 0.7, max_det 300)

| 평가 세트 | 사진 | mAP50 | mAP50-95 | 신뢰도 |
|---|---:|---:|---:|---|
| Open Images test 낱개 실제 사진 | 1,017 | 58.77 | 47.82 | 높음. 학습에 안 쓴 공식 test 분할 |
| 같은 세트 중 큰 물체만(상자 모두 사진 면적 1.5% 이상) | 451 | 68.87 | 60.91 | 손에 든 한 개에 가까운 조건 |
| 위 시점 손에 든 장면(SDXL 생성, 학습에서 뺀 122장) | 122 | 87.31 | 78.75 | 낮음. 학습과 같은 생성기·같은 자동 라벨이라 부풀려짐. 모델 비교용 |
| 기존 시장·식탁 사진 test | 1,273 | 39.86 | 24.69 | 참고. 사용 장면과 다른 무더기 사진 |

- PT와 ONNX의 mAP 차이는 네 세트 모두 0.01%p 이하다(예: 47.82 vs 47.83).
- 클래스별 AP50 (Open Images test): apple 71, banana 74, orange 56, broccoli 64, carrot 25, tomato 68, cucumber 61, bell_pepper 70, lemon 75, strawberry 34, mushroom 73, potato 36, cabbage 55. **eggplant·onion은 Open Images에 없어 실제 사진 평가가 없다.**
- 위 시점(생성) AP50: apple 97, banana 66, orange 94, broccoli 88, carrot 72, tomato 82, cucumber 100, eggplant 100, bell_pepper 92, lemon 97, strawberry 86, mushroom 78, potato 69, onion 89, cabbage 100 (클래스당 8장 안팎이라 흔들림 큼).
- 운영 임계값: 검증 세트 평균 F1 최대 conf = Open Images val 0.55, 위 시점 val 0.53. 한 프레임 단독 판단은 0.50~0.55, 여러 프레임 누적 판정은 0.40 권장.
- PC CPU(ONNX Runtime, Ryzen 7 7800X3D) 지연 중앙값 약 60ms. **Hailo/파이 성능 아님.**

---

## 3. 전달 ZIP 안의 것

```
fridge15_v5/
  README.md            읽는 순서
  INTEGRATION.md       팀 통합 안내(역할, 입출력, 권장 설정, 이벤트 형식, 성능)
  COMPILE.md           VM 컴파일·비교·속도 측정 순서
  RESULTS_V5.md        학습 데이터·평가·한계
  model/               best.onnx, best.pt, classes.json, labels_hailo.json
  calib/               양자화 보정 JPEG 1,024장
  calib_manifest.json  calib 각 사진의 출처
  hef_reference/       고정 입력 24장(640 PNG) + expected_pt.json / expected_onnx.json / reference_manifest.json
  pi_integration/      fridge_events.py, postprocess_raw.py
  handoff_info.json    ONNX 노드·임계값·지연 기록
  SHA256SUMS.txt
```

- **calib 구성:** 위 시점 손에 든 장면 400(학습분에서) + Open Images train 400 + 기존 V2 calib 224. 평가(val/test) 사진은 넣지 않았다. V3 때 calib(`v2/calib`)와 다르다. **새 calib를 쓴다.**
- **hef_reference:** 위 시점 test 12장 + Open Images test 낱개 12장을 Ultralytics LetterBox 640(auto False, center True, 빈칸 114)으로 만든 PNG. 기대 출력은 conf 0.25, 클래스별 NMS IoU 0.7, 640 PNG 위 xyxy 픽셀. PT/ONNX 모두 검출 94개, 24장 모두 같은 클래스.
- `labels_hailo.json` 은 0번에 `unlabeled` 를 두는 hailo-apps 류 관례에 맞춘 것이다(클래스 k → 인덱스 k+1). 실제 쓰는 앱이 0번부터 클래스를 기대하면 `classes.json` 을 쓴다. **어느 쪽인지 확인 못함.** 이벤트 코드에는 항상 0~14 ID를 넘긴다.

이 저장소의 `v5/` 폴더에도 같은 문서·코드·기대 출력 JSON이 있다(사진·모델·calib는 Git에 없음).

---

## 4. 컴파일 절차 (초안, 실제 성공 확인 못함)

전제: 노트북 VM에 V3 때 쓰던 **DFC 3.33 / Model Zoo 2.17** 환경이 그대로 있다. 새 설치·드라이버 변경은 사용자 확인 없이 하지 않는다.

```bash
hailortcli fw-control identify
```
→ HAILO8L 인지 확인. Hailo-8용 HEF와 호환된다고 가정하지 않는다.

```bash
hailomz compile yolov8s --ckpt model/best.onnx --hw-arch hailo8l --calib-path calib --classes 15
```

- V3는 `yolov8n` 이었다. **이번은 `yolov8s`.**
- parse가 말단 노드 때문에 실패하면 위 6개 이름을 `--end-node-names` 로 준다. 모델 이름과 `--yaml` 은 동시에 쓰지 않는다(Model Zoo 2.17 CLI에서 상호 배타).
- Model Zoo 기본 설정에 `/255` 정규화가 들어 있다. 런타임에서 다시 나누지 않는다.
- `--classes 15` 가 NMS 설정에 반영됐는지 로그로 확인한다.
- 오래 걸리면 calib를 줄여 먼저 시험한다. 앞 256장은 모두 생성 장면이라 쓰지 않고, 4장마다 1장씩 고른다(이 저장소의 `v5/COMPILE.md` 방법).

### 출력 비교 (양자화 확인)

- 입력: `hef_reference/images/*.png` 는 이미 640×640. 크기를 다시 바꾸지 않는다. RGB uint8.
- Hailo NMS 출력은 보통 클래스별 `[ymin, xmin, ymax, xmax, score]` 0~1. 실제 형식을 확인하고 ×640, xyxy로 바꿔 `expected_onnx.json` 과 비교한다.
- **비교 실행 스크립트는 없다.** Hailo 런타임 API를 집 PC에서 확인할 수 없어 만들지 않았다. VM의 Hailo 예제 코드로 24장을 추론하고 결과를 JSON으로 저장해 비교하는 작은 스크립트를 노트북에서 만든다. 저장소 `pc_tools/compare_outputs.py` (V3 도구)는 **그대로 쓰면 실패한다**: V5 기대 출력은 최상위 배열이고 도구는 `{"records": [...]}` 객체를 요구한다. 쓰려면 `{"records": <배열>}` 로 감싸고, 이미지 크기 640×640과 `--match-iou 0.5` 를 지정한다(이 조합으로 실행해 보지는 않음).
- 판정 제안: 기대 검출 94개 중 같은 클래스·IoU 0.5 이상 대응 비율과 점수 차이. 절반 이상 사라지면 RGB/BGR, /255 중복, letterbox 차이부터 의심.

### 속도

```bash
hailortcli run yolov8s.hef
```
칩 단독 처리량이다. 카메라·전처리·후처리·이벤트 판정까지 포함한 FPS는 파이에서 따로 잰다.

---

## 5. 파이 통합

- 입력: IMX708 프레임 → 640 letterbox(비율 유지, 빈칸 114) → RGB uint8 → HEF.
- 좌표 되돌리기: `x = (x640 - left) / r`, `y = (y640 - top) / r`.
- 출력: Hailo NMS 포함으로 컴파일(권장)하면 클래스별 `[ymin,xmin,ymax,xmax,score]`가 나온다. 좌표 네 값(0~1)만 ×640 해서 xyxy로 바꾸고 `score`는 그대로 둔다. NMS 없이 원시 헤드로 컴파일하면 DFL·좌표 디코더가 따로 필요하다. `pi_integration/postprocess_raw.py`의 `decode()`는 ONNX 출력 `[1,19,8400]`을 PC에서 확인하는 용도이며 HEF 출력에는 쓰지 않는다.
- 이벤트: `pi_integration/fridge_events.py` 의 `InsertionDetector`.
  - 기본값 conf_th 0.40, min_hits 3, lost_frames 4(연속 미검출이면 트랙 종료), min_travel 0.15(트랙 처음~끝 화면 이동 비율), cooldown 2초.
  - 2026-11-14 Codex 검수로 고친 판(트랙 전체 이동 사용, 끊긴 관측 미연결). **전달 ZIP 안의 `fridge_events.py` 는 고치기 전 판이다. 이 저장소의 판을 쓴다.**
  - `inside_edge` (bottom/top/left/right): 화면의 어느 쪽이 냉장고 안쪽인지. **카메라 설치 방향에 맞춰 정한다.**
  - 출력: `{"event": "in"|"out", "class_id", "class", "conf", "frames", "t"}`
  - `python fridge_events.py` 로 자기 점검(`self-test ok`).
  - **기본값은 추정값이다.** 실제 넣는 영상으로 다시 맞춘다.

---

## 6. 예비 모델 V5-n (완료)

- 이유: Hailo-8L에서 s가 컴파일 실패하거나 너무 느릴 때를 위한 보험. 공개 속도표(Hailo 자체 자료, **Hailo-8 기준**)는 yolov8n 1,036 FPS, yolov8s 491 FPS. Hailo-8L은 더 느리고 정확한 값은 확인 못함.
- 같은 V5 데이터, COCO yolov8n.pt에서 시작, 같은 설정. 120epoch 완료(약 4.2시간).
- 전달 ZIP: **`fridge15_v5n_yolov8n_hailo8l.zip`** — 154,831,573 bytes, SHA256 `25c014fa3dd9cb5256a59892dead8ea4c871ff71bf08ed6afaa3fd2146c32852`. 사용자가 클라우드(드라이브)에 올린다. 풀면 `fridge15_v5n/`. 이 ZIP의 문서·코드는 Codex 검수 반영 후 판이다.
- best.pt SHA256 `52b41781fdb20bbd30782d196aafb9d05836997bf8e369b2ce645510f3c28a4a`, best.onnx SHA256 `e200b3cd9504bbf884c51868a687e84b445c5191bfaf345a61d4e8463e83d290`. 입출력·출력 노드 6개 이름·클래스 순서·calib는 V5-s와 같다.

| test 세트 | V5-n mAP50 / 50-95 | V5-s mAP50 / 50-95 |
|---|---|---|
| Open Images 낱개 실제 사진 (1,017) | 55.54 / 44.67 | 58.77 / 47.82 |
| 같은 세트 큰 물체만 (451) | 67.17 / 58.17 | 68.87 / 60.91 |
| 위 시점 손에 든 장면, 생성 (122) | 87.52 / 76.70 | 87.31 / 78.75 |
| 기존 시장·식탁 사진 (1,273) | 34.69 / 20.75 | 39.86 / 24.69 |

- 실제 사진 기준 n이 s보다 1.7~3.2%p 낮다. 손에 든 큰 물체 조건에서는 차이가 작다.
- 권장 conf: Open Images val 0.51, 위 시점 val 0.53 (평균 F1 최대). PC CPU ONNX 지연 약 24ms(s 약 60ms, Hailo 아님).
- hef_reference는 같은 24장, n 기대 검출 88개 (`v5/backup_n/expected_onnx_n.json`). PT/ONNX 모두 88개.
- 쓰는 법: `hailomz compile yolov8n --ckpt model/best.onnx --hw-arch hailo8l --calib-path calib --classes 15`. 나머지 절차는 s와 같다.
- 판단 기준(제안): s가 컴파일되고 실제 파이프라인 FPS가 넣는 순간을 잡기에 충분하면 s. 아니면 n. 정확도 차이는 위 표 수준이다.

## 7. 어떻게 여기까지 왔나 (실패 포함)

| 버전 | 한 일 | 결과 | 교훈 |
|---|---|---|---|
| V1~V3 | LVIS subset + Bangladesh 시장 영상으로 YOLOv8n 전이학습, 라벨 매핑 오류 정정 | test mAP50 33.6% | 데이터가 사용 장면(위 시점, 낱개)과 다름 |
| V4 | 정정 라벨로 처음부터 재학습 + 냉장고 배경에 물체 붙인 합성 6,000장 + YOLOv8s | n 35.7%, s 38.8% (같은 test) | 가장 큰 효과는 모델 크기(s). 붙여넣기 합성 효과는 작음 |
| 진단 | 예측을 정답과 겹쳐 봄 | 정답의 47%가 사진 면적 0.5% 미만, 무더기 상자. V4-s는 처음 보는 낱개 사진에서 버섯·감자·양배추 AP50 1~6% | 데이터 편향이 원인 |
| **V5** | Open Images 낱개 5,997장 + 모션블러 사본 + SDXL로 생성한 위 시점 손에 든 장면(OWLv2 자동 상자) | Open Images test 31.9 → 58.8% | **채택** |
| V6 | Roboflow "Combined Vegetables & Fruits"(CC BY 4.0, 41,985장) 추가 | 처음엔 기존 val 38.9 → 51.5%로 보였으나 **기존 평가 사진의 46~53%가 이 데이터에 들어 있었음**(pHash 확인). 겹침 1,338장 제거 후 재학습하니 Open Images 61.8 → 59.8%(하락), 위 시점 80.9 → 81.8% | **불채택.** 공개 데이터를 합칠 때는 평가 세트와 겹침 검사부터 할 것 |

- OmniObject3D(3D 스캔, CC BY 4.0)는 15종 중 12종(가지·파프리카·양배추 없음)이 있으나 중국 OpenXLab 가입이 필요해 사용자와 상의 후 보류했다.
- 기록 위치(집 PC): `C:/fridge_project/v4`, `v5`, `v6` (각 `scripts/`, `logs/`, `metadata/`). 겹침 검사 결과는 이 저장소 `v6/leak_check.json`, `v6/clean_cvf.json`.

---

## 8. 확인 못한 것 (단정하지 말 것)

- 실제 냉장고 위 카메라 영상에서의 성능. 지금까지 수치는 전부 공개 사진 또는 생성 이미지 기준.
- Hailo-8L 컴파일 성공 여부, 양자화 후 정확도, 칩·파이 FPS.
- eggplant·onion의 실제 사진 성능.
- `labels_hailo.json` 의 0번 배경 관례가 실제 쓰는 앱과 맞는지.
- 생성 장면 라벨(OWLv2)의 정확도. 전수 검사하지 않았다.
- Open Images·LVIS 원천 이미지별 권리. 공개 배포(예: 허깅페이스 공개 저장소)는 하지 않기로 했다.

---

## 9. 노트북 AI가 지킬 것

- 사용자는 한국어로 답을 받는다. 결론 먼저, 표로 정리, 확인 못한 것은 확인 못했다고 말한다.
- 설치·삭제·덮어쓰기 등 되돌리기 어려운 작업은 실행 전에 사용자에게 확인받는다. 설정 파일은 고치기 전에 백업한다.
- 모델 파일·클래스 순서·calib를 임의로 바꾸지 않는다. 바꿔야 하면 이유와 함께 사용자에게 묻는다.
- 성능 수치를 보고할 때는 어떤 세트·조건인지 함께 쓴다(87%는 생성 이미지 기준이라 실제 성능으로 말하지 않는다).
- 막히면 오류 메시지 원문과 실행한 명령을 그대로 기록한다. 다음 세션이 그걸로 바로 고칠 수 있다.

---

## 10. 실제 영상이 생기면 (가장 큰 개선)

1. 냉장고 위에서 아래로, 과채류를 하나씩 들고 넣는 짧은 영상을 찍는다(15종 중 일부라도).
2. 그 영상으로 `fridge_events.py` 의 conf_th, min_hits, lost_frames, min_travel, inside_edge를 맞춘다.
3. 놓치거나 헷갈리는 클래스를 기록한다.
4. 학습이 다시 가능해지면 그 영상 프레임 일부를 라벨링해 학습에 넣는다. 공개 데이터 어떤 것보다 효과가 클 것으로 본다(추측).
