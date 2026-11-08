# HANDOFF: 집 PC(Windows, RTX 5070)에서 바로 진행할 작업 — 식재료 15종 YOLOv8n 전이학습

작성: 2026-11-08 밤, 작성자: Claude(사용자 노트북 세션). 이 문서는 `STATE.md`, `research_notes.md`와 함께 읽는다. 충돌하면 이 문서(사용자의 최신 결정)가 우선한다.
역할 분담: **집 PC = 데이터 준비·학습·ONNX export**. **사용자 노트북(VM) = Hailo HEF 컴파일(hailo8l)**. **라즈베리파이 = 실행.** 집 PC에서 VM/파이를 만지지 않는다.

## 0. 사용자 승인 범위 (2026-11-08 사용자가 이 문서로 진행을 요청함)
- 승인: 아래 3개 공개 데이터셋 다운로드, 학습용 Python 가상환경(.venv-fridge) 설치(research_notes 6.2의 패키지), yolov8n.pt 가중치 다운로드, 학습/검증/ONNX export.
- 단, 각 다운로드 전에 **파일 크기를 확인해 사용자에게 알린다**(너무 크면 멈추고 묻는다).
- 금지(그대로 유지): 계정 생성, 새 로그인, 비밀번호·키·토큰 입력, 보안/시스템 설정 변경. 로그인이 필요하면 멈추고 사용자에게 직접 받아 달라고 요청한다.
- 가짜 수치·성공 주장 금지. 못 확인한 것은 "확인 못함"으로 기록.


### 2026-11-08 집 PC 사용자 직접 후속 승인
- Python 3.11 신규 설치 없이 **기존 Python 3.12의 별도 `.venv-fridge`**를 사용한다. 기존 환경 패키지는 변경하지 않는다.
- LVIS 약1.44GB 다운로드 및 학습/export 진행 승인. Bangladesh는 로그인 없이 받을 수 있으면 크기를 알리고 계속 진행한다. aicook은 접근/로그인이 필요하면 사용자가 직접 받고 우선 건너뛴다.
- 실제 타깃은 **HAILO8L / `--hw-arch hailo8l`**. 아래 과거 후보 버전/Python3.11·hailo8 표기보다 이 정정과 최신 ENV/STATE를 우선한다.
- 실제 집 PC 환경/수신/학습 검증 결과는 ENV.md / DATA_SOURCES.md / RESULTS.md / 작업일지에 기록한다. VM/파이 접속은 금지한다.

### 2026-11-09 완료 작업 Git 정리 후속 지시

사용자가완료한작업을Git에정리해올리라고지시했다. 집PC후속도구의소형실행코드·버전/검증요약도pc_tools/로관리한다. 이부분은이전의문서전용업로드범위에서확대된완료정리다. 모델/데이터/가상환경/대용량ZIP제외는유지한다. 모델·클래스·VM/파이역할은바꾸지않는다. 생성결과/설정/캐시는.gitignore로제외한다.

## 1. 목표
냉장고 안 과채류를 검출하는 **YOLOv8n 상자 검출 모델** 하나(15종). 기본 COCO 가중치(yolov8n.pt)에서 시작해 **기존 COCO 과채류 5종 + 추가 10종을 함께 미세조정**한다. 직접 촬영은 불가능하므로 **공개 데이터만** 쓴다. 사용자 핵심 요구: 냉장고에 물건을 넣고 뺄 때 바로 인식(실시간 검출 후 트래커로 넣음/뺌 판정은 파이 쪽에서 구현). 학습 단계는 우선 "정지 이미지에서 잘 인식하는지"를 검증한다.

## 2. 클래스 (최종, 이 순서가 ID 0~14. data.yaml의 nc: 15)
0 apple, 1 banana, 2 orange, 3 broccoli, 4 carrot, 5 tomato, 6 cucumber, 7 eggplant, 8 bell_pepper, 9 lemon, 10 strawberry, 11 mushroom, 12 potato, 13 onion, 14 cabbage
- COCO 기존 5종: apple, banana, orange, broccoli, carrot (기존 사전학습 활용, 학습 전후 성능 비교 필수).
- 제외(과채류 아님): egg, milk 등. 데이터가 빈약한 클래스는 아래 4절 기준으로 빼거나 교체.

## 3. 데이터 출처 (research_notes.md 2절 참고. 아래 매핑은 계획이며 실제 클래스명/개수는 받은 뒤 확인)
| 출처 | 용도 | 라이선스 표시 | 주의 |
|---|---|---|---|
| LVIS Fruits-And-Vegetables Detection subset (작성자 GitHub, YOLO 형식, 약 8,221장, 63항목) | COCO 5종 + 대부분의 추가 클래스 라벨 보충 | 저장소 MIT(원천 이미지 권리 미확정) | 작성자가 대소문자 중복 클래스(Tomato/tomato, Strawberry/strawberry)와 잘못 연결된 사진을 인정. 클래스별 표본 눈 검사 필수, 중복 클래스 병합 시 이미지 재검토 |
| aicook v1 (Roboflow, Karel Cornelis, 원본 516장: train 362/valid 103/test 51, 30종) | 실제 냉장고 시점 | MIT 표시 | v2~v4는 증강본(3,050장 등). **원본 v1 사용**. 원본+증강을 합쳐 재분할 금지 |
| Bangladesh Vegetable Detection v1 (3,534장, 22종, Pascal VOC) | 추가 채소 클래스 | CC BY 4.0 | 시장 사진. VOC를 YOLO로 변환. 출처 표기 기록 |
- FridgeFoodDetection/refrigerator manager 등 검증 못한 데이터는 쓰지 않는다.
- 매핑 예: aicook의 strawberries->strawberry, mushrooms->mushroom, Carrots->carrot(BD), Capsicum->bell_pepper(BD), LVIS 'bell pepper/capsicum'->bell_pepper 등. 실제 이름은 각 data.yaml/categories를 읽어 직접 확인(복사 금지).
- 원본 폴더는 보존하고 병합용 사본에서 작업. 출처별 라이선스/출처를 `DATA_SOURCES.md`에 기록.

## 4. 작업 순서
1. **환경 점검**(읽기만): nvidia-smi, Python 3.11 존재 여부, 디스크 여유. 기존에 잘 동작하는 환경이 있으면 보존.
2. **다운로드 전 크기 확인 → 사용자에게 보고 → 다운로드**: LVIS subset, aicook v1(YOLOv8 ZIP), Bangladesh. Roboflow ZIP이 로그인을 요구하면 멈추고 사용자에게 요청.
3. **데이터 감사**: 각 출처의 실제 클래스 목록, 클래스별 이미지/상자 수, 해상도, 라벨 샘플 눈 검사(클래스당 몇 장), 중복/누출 확인(장면 단위로 train/val/test 분리, 증강은 train에만).
4. **15종 확정**: 상자 수가 너무 적은 클래스(대략 50개 미만, 기준은 감사 후 조정)는 다른 클래스로 교체하거나 제외하고 사용자에게 알린다. 15종을 억지로 맞추지 않는다.
5. **병합 데이터셋 `fridge15`** 생성: 모든 라벨을 새 ID 0~14로 다시 매핑(YAML 이름만 바꾸지 말고 라벨 파일 숫자까지), VOC->YOLO 변환, `data.yaml`(path, train/val/test, nc, names). 클래스별 최종 개수 표 기록.
6. **캘리브레이션 이미지**: 학습/평가와 분리된 대표 이미지(가능하면 서로 다른 장면 1,024장 이하/가능한 만큼, 중복 복제 금지, 15종 골고루)를 `calib/`에 저장(JPEG).
7. **기준 성능(학습 전)**: 사전학습 yolov8n.pt가 COCO 5종 이미지에서 낸 결과를 기록(비교용).
8. **1 epoch 시험**: `yolo detect train model=yolov8n.pt data=.../data.yaml imgsz=640 epochs=1 batch=8 device=0 workers=0`로 환경/데이터가 돌아가는지 확인. 이어서 ONNX export가 되는지 확인(아래 7절). 시험본 낮은 정확도를 성능으로 보고하지 않는다.
9. **본 학습**: epochs=100 시작(조기종료/ patience 활용), batch 8 (메모리 부족 시 4), imgsz 640, 증강 기본값 + 모션 블러 증강은 가능하면 추가(검증 후). 시간·VRAM 기록.
10. **평가**: test 분할에서 전체 mAP50/mAP50-95, **클래스별 정밀도/재현율/AP**, 특히 COCO 기존 5종의 학습 전후 비교, 혼동 행렬. 가장 약한 클래스와 원인 추정(데이터 부족/라벨 오류 등) 기록.
11. **ONNX export** 및 PT-ONNX 성능 비교(7절).
12. **산출물 정리**(8절).

## 5. 학습 환경 (research_notes.md 6.2 참고, 승인 범위 내)
- RTX 5070(sm_120)은 PyTorch cu128 필요. 후보: Python 3.11 + torch 2.7.1/cu128 + torchvision 0.22.1 + ultralytics==8.3.161 + onnx==1.16.1 + onnxruntime.
- 설치 후 `torch.cuda.is_available()`만 보지 말고 실제 GPU 행렬 연산까지 확인. 호환 NVIDIA 드라이버 필요(드라이버 변경은 사용자에게 먼저 묻는다).
- 설치된 정확한 버전을 `ENV.md`에 기록.

## 6. 성능/품질 규칙
- test 분할은 모델 선택/튜닝에 쓰지 않는다. 증강은 train에만.
- 사용자가 직접 촬영 불가 -> 움직임(손에 든 채 넣고 빼는) 영상 데이터가 없다는 한계를 보고서에 명시. 증강으로 보완하되 효과는 측정해서 보고.
- 수치에는 조건(이미지 수, 분할, 임계값)을 같이 적는다.

## 7. ONNX export (Hailo v2.17 / DFC 3.33 용, research_notes.md 5.2 참고)
`yolo export model=<best.pt> format=onnx imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu`
- onnx.checker 통과, 입력 1x3x640x640, 출력 노드 이름 기록.
- PT 대비 ONNX 성능을 같은 test로 비교. 큰 차이가 있으면 export 문제부터 보고.

## 8. 산출물 (사용자 노트북으로 옮길 것 — 작은 파일 위주, 용량 큰 데이터셋 원본은 옮기지 않음)
- `best.pt`, `best.onnx`, `last.pt`(선택)
- `data.yaml`(최종), 클래스 순서(0~14) 확인표
- `calib/` 이미지 폴더(압축 가능)
- `RESULTS.md`: 데이터 클래스별 개수 표, 학습 설정, 학습 시간/VRAM, 클래스별 지표, COCO 5종 학습 전후 비교, 혼동 행렬 요약, 한계/미확인
- `ENV.md`, `DATA_SOURCES.md`(출처, 라이선스, 사용 방식)
- 이 저장소에는 **작은 문서/결과 요약(RESULTS.md 등)만 커밋**. 모델/데이터 대용량 파일은 커밋하지 말고 사용자에게 로컬 경로를 알린다.
- 완료되면 `STATE.md`와 작업일지를 갱신(실제 수행/미수행 구분).

## 9. 다음 단계(노트북 쪽, 참고)
VM에서 `hailomz parse/compile ... --hw-arch hailo8l --classes 15 --calib-path <calib>`. [정정 11/08 17:14] 파이의 Device Architecture는 HAILO8L(identify로 확인, Hailo-8용 HEF는 실행 불가). 문서의 hailo8 표기는 hailo8l로 읽을 것. 학습/ONNX에는 영향 없음. 컴파일 후 정확도 하락 가능성이 있어 PT -> ONNX -> HEF -> 파이 순서로 같은 이미지를 비교할 예정. VM의 GPU 가용성과 DFC의 RTX 5070 지원은 미확인.

## 10. 알아 둘 팀 맥락
- 파이 2대(또는 1대) 구성은 팀이 정함, 완전 온디바이스. 음식 파이가 입고일+참고 보관기간으로 신선도(O/세모/X)를 판정하고, **알레르기 음식은 신선도와 무관하게 항상 X(최우선)**. 미확인은 세모. "교육용 시연이며 의료 조언이 아님" 문구 표시.
- 이 파이는 보드 이름은 Hailo-8이지만 Device Architecture는 HAILO8L로 확인됨(HailoRT 4.23.0). [정정 11/08 17:14, 이전 문서의 "Hailo-8" 표기는 틀림]
