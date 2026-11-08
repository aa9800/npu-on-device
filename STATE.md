# Current State — NPU On-Device

기준일: 2026-11-08, Asia/Seoul · 수행자: Codex · 저장소: `aa9800/npu-on-device` (비공개).

## 지금 이어갈 때

1. **[HANDOFF_home_pc.md](HANDOFF_home_pc.md)** — 사용자 최신 결정과 작업 순서의 정본.
2. 이 문서 — 실제 진행 상태와 멈춘 위치.
3. **[ENV.md](ENV.md)** — 집 PC에서 직접 확인한 환경, 설치 전 확인 사항.
4. **[DATA_SOURCES.md](DATA_SOURCES.md)** — 데이터 출처·파일별 용량·접근 문제.
5. [research_notes.md](research_notes.md) — 조사 근거와 명령 초안. 과거 후보 클래스/YAML·승인 범위가 HANDOFF와 다르면 HANDOFF가 우선한다.

## 목표와 역할

공개 데이터만 이용해 **YOLOv8n 상자 검출 15종**을 전이학습한다. COCO 기존 과채류 5종도 함께 학습하고 전후 성능을 비교한다. 직접 촬영은 불가능하다.

- 집 Windows PC: 데이터 준비·학습·평가·ONNX export.
- 사용자 노트북 Ubuntu VM: DFC 3.33 / Model Zoo 2.17에서 Hailo-8L HEF 컴파일.
- Raspberry Pi 5 / Hailo-8L / IMX708: 실행. 집 PC에서 VM·파이에 접속하지 않는다.
- 최신 표시 규칙: 알레르기 음식은 신선도와 무관하게 항상 ×, 미확인은 △. 기타 팀 구성·입출고 추적은 HANDOFF와 팀 결정을 따른다.

## 클래스 순서 — HANDOFF 기준

```text
0 apple        1 banana       2 orange       3 broccoli     4 carrot
5 tomato       6 cucumber     7 eggplant     8 bell_pepper  9 lemon
10 strawberry  11 mushroom    12 potato      13 onion       14 cabbage
```

`egg`, `milk`를 포함했던 이전 조사표의 ID를 복사하지 않는다. 실제 데이터 감사에서 상자가 약 50개 미만인 등 빈약한 클래스는 사용자에게 알리고 교체/제외를 검토한다. 아직 라벨을 받지 않아 클래스별 충분성은 확인 못함이다.

## 실제 완료와 현재 진행

- 사용자는 질문 없이 다운로드·별도 Python3.12 환경 설치·학습·평가·ONNX export를 끝까지 진행하도록 승인했다. `hailo8` 타깃은 **`hailo8l`**로 정정했다. 최신 원격 HANDOFF 정정 커밋 `bdf5a40`을 fast-forward한 뒤 작업했다.
- `C:/fridge_project/.venv-fridge` 생성·지정 패키지 설치·pip check·RTX5070 실제 GPU 행렬 연산 통과. Python3.11 신규 설치·시스템/드라이버 변경 없음. 첫 Ultralytics import의 공용 설정 초기화 부작용과 이후 프로젝트 설정 격리는 ENV에 기록했다.
- LVIS 약1.435GB, Bangladesh v1 약227.4MB, 공식 yolov8n.pt 약6.55MB 수신·길이/해시 확인. aicook은 공개 접근 제한으로 건너뛰었다. 수동 수신 위치: `C:/fridge_project/incoming/aicook_v1/`.
- 데이터 감사: 22개 모호한 LVIS 이미지 격리, BD Lemon 6,023상자 매핑 제외, 영상/근접 이미지 그룹 분할, 클래스별 시각 표본60개 확인. 완전 동일 이미지 중복0그룹, pHash 근접772쌍 발견. 15종 모두 학습 상자50개 이상 확보.
- 최종 사본: train7,208 / val1,410 / test1,273 / 별도calib1,024 이미지. 그룹/해시 기준 분할 겹침 없음. 세부 조건·한계는 DATA_SOURCES 참고.
- **1 epoch 학습+검증+ONNX export+checker 통과**: 약189.82초, 입력1×3×640×640/opset11.
- 원본 COCO 사전학습 모델의 기존5종 기준 평가를 고정 test에서 기록했다. 본 학습 조건은 그 평가 전에 정했고 결과로 모델/분할을 바꾸지 않았다.
- **본 학습 실행 중**: `epochs=100`, `patience=20`, batch8, imgsz640, workers4, FP32, seed0. 진행 정보는 `C:/fridge_project/metadata/main_progress.json`, 로그는 `logs/train_main.log`. 시험 모델은 `runs/detect/smoke_1epoch/weights/`이며 최종 성능으로 보고하지 않는다.

## 미수행과 다음 작업

본 학습 완료, 최종 best.pt·ONNX, 최종 15종 test 성능·기존5종 전후 비교·PT/ONNX 차이는 아직 확정하지 않았다. 학습 완료 후 RESULTS를 실제 수치로 갱신한다. HEF 컴파일·파이 실행은 사용자 노트북/파이 담당이며 집 PC에서는 수행하지 않는다.

## 승인·보존 제약

사용자는 현재 다운로드·설치·학습·평가·export 진행을 승인했다. 각 다운로드 크기를 알리고 진행한다. 계정 생성·새 로그인·비밀값 입력·보안/시스템/드라이버 설정 변경은 금지한다. 원본 데이터는 `C:/fridge_project/raw/`에 보존하고 사본에서 작업한다. 기존 Python 패키지는 변경하지 않는다. 모델/데이터/가상환경/실행 스크립트는 Git에 올리지 않고 작은 문서·결과 요약만 저장한다.

## 이후 실행 순서와 평가 조건

데이터 원본 보존 → 클래스/라벨/중복/장면 누출 감사 → 새 ID로 사본 병합 및 train/val/test·별도 calib 구성 → 기존 COCO 5종 기준 평가 → **1 epoch 학습+ONNX export 시험** → 본 학습(100 epoch 시작) → 최종 test 평가·PT/ONNX 비교 → 산출물 정리.

- test는 모델 선택/튜닝에 쓰지 않고 증강은 train에만 적용한다.
- LVIS가 COCO 이미지에서 파생되므로 기본 COCO 사전학습과 평가 이미지 겹침 가능성을 평가 한계에 기록한다. 실제 겹침은 아직 감사하지 않았다.
- 실제 냉장고 상단 시점·물건을 넣고 빼는 영상에 대한 성능은 공개 정지 이미지 평가로 보장하지 않는다.
- ONNX: `imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu`. 실제 checker·입출력 노드·PT 대비 지표를 확인해야 한다.
- Git에는 작은 문서·결과 요약만 저장하고 모델/데이터/가상환경은 올리지 않는다. 커밋 전에 업로드 목록을 알린다.

## 기록

[2026-11-08 작업일지](Work_Logs/2026-11-08.md): 조사01, 전이학습 방향02, 초기 Git 저장03, 별도 저장소 이전04, 집 PC 사전 점검05, 점검 문서 Git 정리06, 실제 환경/데이터/시험/본학습 시작07. Git 업로드 성공은 push 후 원격 main·파일 SHA를 대조해 최종 응답에서 확인한다.
