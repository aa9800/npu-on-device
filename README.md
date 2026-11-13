# NPU On-Device — 냉장고 과채류 인식

> **2026-11-14 최신: V5 YOLOv8s (15종, Hailo-8L).** 노트북에서 이어서 작업한다면 [v5/HANDOFF_FOR_AI.md](v5/HANDOFF_FOR_AI.md)부터 읽는다.
> 전달 ZIP `fridge15_v5_yolov8s_hailo8l.zip`(사용자 Google 드라이브, SHA256 `bff42862aa675fc4884e0d62ed56c95c70dbc783c4bea52506946ca5b84ec7a3`), 컴파일 순서 [v5/COMPILE.md](v5/COMPILE.md), 팀 통합 [v5/INTEGRATION.md](v5/INTEGRATION.md), 결과 [v5/RESULTS_V5.md](v5/RESULTS_V5.md).
> Open Images test 낱개 실제 사진 mAP50 58.8%(V4-s 31.9%). 아래 내용은 V3 시점 기록이다.

**최신 모델: YOLOv8n / 15종 / HAILO8L(`hailo8l`) 대상.** 집 Windows PC에서 학습·평가·ONNX 준비와 PC 검증 도구까지 완료했다. 실제 HEF 컴파일과 파이 실행은 다음 단계다.

## 완료한 집 PC 작업

- [x] 공개 데이터 출처·라이선스·다운로드·감사 정리 — [DATA_SOURCES.md](DATA_SOURCES.md)
- [x] 15종 매핑 정정, train7208/val1410/test1273장과 별도calib1024장 구성
- [x] Python3.12 별도환경, RTX5070 실제연산·학습 검증 — [ENV.md](ENV.md)
- [x] V3 추가 학습과 val기준 채택 — [EXPERIMENTS.md](EXPERIMENTS.md)
- [x] 최종 test평가·COCO5종 전후비교·ONNX export/checker·출력정합성 — [RESULTS.md](RESULTS.md)
- [x] 사진추론·표시사진/JSON·모델/출력/ZIP검사 코드 — [pc_tools/README.md](pc_tools/README.md)
- [x] 실제24장 CPU/GPU출력500개 대응, 오류/좌표/구조검사15개, 한줄데모 확인
- [x] 모델·calib·비교입력 전달ZIP 및 체크섬 준비 — [VM_CHECK.md](VM_CHECK.md)

고정test1273장·640입력 기준 최종 mAP50 **33.55%**, mAP50-95 **19.72%**다. 기존COCO5종 평균AP50은 **17.38%(학습 전)→47.93%**. 개선폭은 작고 일부클래스는하락했으며 레몬·가지·파프리카는 여전히 약하다. 모든지표의조건·한계는RESULTS를본다. V1라벨오류수치는철회했고원본/이전모델은보존했다.

## 바로 실행 — 저장소 폴더의 PowerShell

```powershell
& 'C:/fridge_project/.venv-fridge/Scripts/python.exe' './pc_tools/run_demo.py' --project-root 'C:/fridge_project'
```

기존모델·가상환경을사용하며새설치/다운로드는하지않는다. 사진24장의표시결과와JSON을매번새폴더에저장한다. 내사진실행법·GPU옵션·JSON규격은 [PC_TOOLS.md](PC_TOOLS.md)를본다. 미검출은물체없음을보장하지않고, 출력일치검사는정답정확도나HEF성공판정이아니다.

## 저장소에 있는 것

- `pc_tools/`: 작은 실행코드8개, 사용법, 기존버전과검증요약. 생성되는사진·로그·설정·캐시는Git에서제외한다.
- 결과·환경·데이터·실험·인계·작업일지 문서.
- **모델/데이터/가상환경/대용량ZIP은Git에없다.** 아래집PC로컬경로에보존한다.

## 전달 파일 — 집 PC 로컬

- 모델·ONNX·YAML·클래스표: `C:/fridge_project/v3/deliverables/`
- 모델/calib/고정비교입력24장 ZIP: `C:/fridge_project/v3/handoff_fridge15_hailo8l.zip`(약166MB)
- calib1024JPEG: `C:/fridge_project/v2/calib/`
- 소형 도구 ZIP: `C:/fridge_project/pc_tools_bundle.zip`(약23KB)

체크섬과정확한경로는 [RESULTS](RESULTS.md)와 [PC_TOOLS](PC_TOOLS.md)에기록했다. 다른PC에서쓰려면위전달물을별도로옮기고실제경로를지정해야한다.

## 다음 작업 — 아직 미완료

- [ ] 사용자 노트북VM: DFC3.33/Model Zoo2.17에서 **hailo8l / 15종** HEF컴파일·양자화전후비교
- [ ] 파이: IMX708 실영상 인식·FPS/지연·조명/가림 검증
- [ ] 입출고트래커·입고일/참고보관기간·알레르기/미확인 표시 통합

집PC에서VM/파이에접속하지않았다. HEF실제출력·SDK원시텐서어댑터도아직없다.

## 이어서 읽기

[HANDOFF_home_pc.md](HANDOFF_home_pc.md) → [STATE.md](STATE.md) → [RESULTS.md](RESULTS.md). 조사근거는 [research_notes.md](research_notes.md), 요청·결정·검증이력은 [작업일지](Work_Logs/README.md)를본다. 과거HAILO8공개성능표를HAILO8L실측으로읽지않는다.
