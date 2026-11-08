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
- 사용자 노트북 Ubuntu VM: DFC 3.33 / Model Zoo 2.17에서 Hailo-8 HEF 컴파일.
- Raspberry Pi 5 / Hailo-8 / IMX708: 실행. 집 PC에서 VM·파이에 접속하지 않는다.
- 최신 표시 규칙: 알레르기 음식은 신선도와 무관하게 항상 ×, 미확인은 △. 기타 팀 구성·입출고 추적은 HANDOFF와 팀 결정을 따른다.

## 클래스 순서 — HANDOFF 기준

```text
0 apple        1 banana       2 orange       3 broccoli     4 carrot
5 tomato       6 cucumber     7 eggplant     8 bell_pepper  9 lemon
10 strawberry  11 mushroom    12 potato      13 onion       14 cabbage
```

`egg`, `milk`를 포함했던 이전 조사표의 ID를 복사하지 않는다. 실제 데이터 감사에서 상자가 약 50개 미만인 등 빈약한 클래스는 사용자에게 알리고 교체/제외를 검토한다. 아직 라벨을 받지 않아 클래스별 충분성은 확인 못함이다.

## 실제 완료

- 원격 main `12e63e5be3c253cc3aab72a665d4d643946fbedd`의 HANDOFF → STATE → research_notes를 지정 순서로 끝까지 읽고 로컬을 fast-forward했다.
- 읽기 전용 점검: RTX 5070 / VRAM 12,227 MiB / 드라이버 610.88 확인. Python 3.11은 등록 실행기에서 찾지 못했고 3.12·3.13·3.14는 등록되어 있다. C: 여유는 점검 시 약 362.6 GB였다.
- 기본 Python 3.12.10의 패키지 메타데이터를 조회했다. 기존 환경은 변경하지 않았고 실제 GPU 연산·학습 호환성은 시험하지 않았다. 정확한 버전은 ENV 참고.
- LVIS ZIP 4개의 실제 파일 크기를 Git LFS 포인터 텍스트로 확인했다. 학습/검증 ZIP 합계 **1,389,349,342 bytes**, 별도 test·YAML까지 합계 **1,435,277,957 bytes ≈ 1.435 GB**. ZIP 해제 후 총량·실제 LFS 수신 성공은 확인 못함.
- aicook v1 YOLOv8 ZIP은 공개 다운로드 페이지 HTTP 403으로 크기 확인 못함. Bangladesh v1도 공개 파일 목록에서 크기를 확보하지 못했다. 로그인 필요 여부는 확인 못함이며 버전을 임의 변경하지 않았다.
- 사용자 후속 요청에 따라 ENV·DATA_SOURCES와 현재 상태·작업일지를 Git 저장용 작은 문서로 정리했다. 과거 조사와 이전 기록은 research_notes 및 작업일지에 보존했다.

## 아직 하지 않은 일

데이터셋·패키지·가중치 다운로드, `.venv-fridge` 생성/설치, GPU 행렬 연산, 데이터 감사/병합, 학습·평가, ONNX export, VM/파이 접속은 **미수행**이다. `best.pt`, `best.onnx`, 최종 `data.yaml`, `calib/` 산출물은 아직 없다. 학습 성공·성능 수치·HEF 호환성을 주장할 근거도 아직 없다.

## 승인 범위와 지금 멈춘 위치

사용자는 HANDOFF의 공개 데이터 3종, 별도 `.venv-fridge`의 지정 패키지, yolov8n.pt, 학습·평가·ONNX export를 승인했다. 각 다운로드 전 파일 크기를 먼저 알려야 한다. 계정 생성·새 로그인·비밀번호/키/토큰 입력·보안/시스템/드라이버 설정 변경은 금지한다. 로그인이 필요하면 사용자에게 직접 받아 달라고 요청한다. 기존 Python/CUDA 환경과 원본 데이터는 보존한다.

**최신 직접 지시는 환경·용량을 보고한 뒤 답변을 기다리는 것이며, 이번 후속 지시는 기록을 정리해 Git에 올리는 것이다. 다운로드 진행 답변은 아직 받지 않았다.** 문서 업로드를 다운로드 시작으로 해석하지 않는다.

다음에는 사용자 답변을 받은 뒤 LVIS 약 1.44 GB 수신 여부, 나머지 두 데이터의 확보 경로, Python 3.11 부재의 처리 방식을 확정한다. 패키지·가중치도 각각 크기를 먼저 보고한다.

## 이후 실행 순서와 평가 조건

데이터 원본 보존 → 클래스/라벨/중복/장면 누출 감사 → 새 ID로 사본 병합 및 train/val/test·별도 calib 구성 → 기존 COCO 5종 기준 평가 → **1 epoch 학습+ONNX export 시험** → 본 학습(100 epoch 시작) → 최종 test 평가·PT/ONNX 비교 → 산출물 정리.

- test는 모델 선택/튜닝에 쓰지 않고 증강은 train에만 적용한다.
- LVIS가 COCO 이미지에서 파생되므로 기본 COCO 사전학습과 평가 이미지 겹침 가능성을 평가 한계에 기록한다. 실제 겹침은 아직 감사하지 않았다.
- 실제 냉장고 상단 시점·물건을 넣고 빼는 영상에 대한 성능은 공개 정지 이미지 평가로 보장하지 않는다.
- ONNX: `imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu`. 실제 checker·입출력 노드·PT 대비 지표를 확인해야 한다.
- Git에는 작은 문서·결과 요약만 저장하고 모델/데이터/가상환경은 올리지 않는다. 커밋 전에 업로드 목록을 알린다.

## 기록

[2026-11-08 작업일지](Work_Logs/2026-11-08.md): 조사01, 전이학습 방향02, 초기 Git 저장03, 별도 저장소 이전04, 집 PC 사전 점검05, 점검 문서 Git 정리06. Git 업로드 성공은 push 후 원격 main·파일 SHA를 대조해 최종 응답에서 확인한다.
