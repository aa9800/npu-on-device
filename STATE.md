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

`egg`, `milk`를 포함했던 이전 조사표의 ID를 복사하지 않는다. 실제 데이터 감사에서 상자가 약 50개 미만인 등 빈약한 클래스는 사용자에게 알리고 교체/제외를 검토한다. 현재 V2의 모든15종은 train50상자 이상이고 val/test/calib 예제가 있다. 클래스별 분포·장면 다양성의 편중은 DATA_SOURCES와 최종 RESULTS에 기록한다.

## 실제 상태 — 정정본 V2 진행 중

- 기존 환경/GPU 연산·공개자료 수신·15종 사본 구성·V1 학습95epoch/ONNX export는 실제 수행했다. V1은79epoch 후 프로세스 종료를 확인해80부터재개했으며 원본체크포인트/로그를백업했다. 기록된V1학습/검증합계6642.14초이며 유실부분/비활성공백은제외다.
- 최종예측표본검토에서 **BD Green Banana→banana 매핑 누락**과 **BD Lemon라벨을색상만으로제외한판단**을 발견해 정정했다. **앞서보고한V1평가수치는철회한다.** V1모델/로그/원본과 reports_history의보고서는보존한다.
- V2는프로젝트내부정정본이다. 공개원본Mendeleyv1을유지한다. **이미지·분할·그룹·클래스ID는같고**, 원본XML라벨매핑만정정했다. 예측상자를정답으로쓰지않았다. 저자Lemon라벨은사용하되실제레몬/라임종일치여부는미확인이다.
- V2: train7208장/141762상자, val1410장/21707상자, test1273장/18442상자, 별도calib1024장. 데이터경로 `C:/fridge_project/v2/datasets/fridge15/data.yaml`, calib `C:/fridge_project/v2/calib/`. 원본/사본해시·분할·그룹동일검사통과, 클래스0~14변경없음.
- **V2 1epoch 학습/검증155.18초 및ONNX export/checker통과**, 입력1×3×640×640/opset11. 원본COCO5종의정정GT기준baseline도다시기록했다.
- 현재V2추가미세조정중: V1의마지막95epoch last.pt에서동일YOLOv8n/15종을새optimizer로학습한다. V1의잘못된검증점수로초기모델을고르지않고마지막체크포인트를사용했다. 시험본은본학습에쓰지않는다. epochs100/patience20/batch8/imgsz640/workers4/FP32/seed0을적용하며 **V2 val로만best를선택**한다.
- 진행: `C:/fridge_project/v2/metadata/main_progress.json`, `v2/logs/train_main.log`, 전체후속순서 `v2/logs/pipeline.log`. 실행중인작업을중복시작하지않는다. 기존C:/fridge_project/deliverables는V1이므로최종전달본으로사용하지않는다.

## 아직 미완료

V2추가학습완료·최종best.pt/best.onnx·정정GT기준전체15종/COCO5종평가·PT/ONNX비교는진행중이다. 완료후RESULTS/ENV/STATE/일지를실제수치로갱신한다. HAILO8L HEF컴파일·파이실행·실제냉장고성능은집PC에서검증하지않았고VM/파이에접속하지않는다.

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

[2026-11-08 작업일지](Work_Logs/2026-11-08.md): 조사01, 전이학습 방향02, 초기 Git 저장03, 별도 저장소 이전04, 집 PC 사전 점검05, 점검 문서 Git 정리06, 실제 환경/데이터/시험/본학습 시작07, 중단 복원08, 라벨 매핑 정정·V2 진행09. Git 업로드 성공은 push 후 원격 main·파일 SHA를 대조해 최종 응답에서 확인한다.
