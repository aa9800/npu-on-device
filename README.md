# NPU On-Device

대학 NPU 수업의 냉장고 과채류 인식 프로젝트. **YOLOv8n 검출 15종**, Windows RTX5070에서 학습·ONNX export, 사용자 노트북 VM에서 **HAILO8L(`hailo8l`)** HEF 컴파일을 진행한다. 집 PC에서 VM/파이에는 접속하지 않는다.

- [HANDOFF_home_pc.md](HANDOFF_home_pc.md): 최신 사용자 결정·클래스 ID·실행 순서.
- [STATE.md](STATE.md): 실제 완료·진행·미수행과 이어갈 위치.
- [ENV.md](ENV.md): 별도 Python3.12 환경의 정확한 버전·GPU 연산·시험 검증.
- [DATA_SOURCES.md](DATA_SOURCES.md): 수신 원본·용량·라이선스·감사·분할·aicook 직접 받는 방법.
- [research_notes.md](research_notes.md): 조사 근거·Hailo 변환 초안. 과거 HAILO8 성능표와 후보 ID는 최신 HANDOFF와 구분한다.
- [PC_TOOLS.md](PC_TOOLS.md): 집PC 사진추론·표시사진/JSON·ONNX검사·출력비교·ZIP검사 실행법.
- [작업일지](Work_Logs/README.md): 요청·결정·실제 수행·검증 한계.

**추가 학습까지 완료(2026-11-09):** V2정정데이터를 그대로 쓰고 낮은 학습률로 V3를 추가 학습했다. 23epoch 조기종료/best13epoch 후보가 동일val에서 개선돼 채택됐다. 고정test1273장·640입력 기준 mAP50 **33.34→33.55%**, mAP50-95 **19.33→19.72%**로 소폭 개선됐다. 기존COCO5종 평균AP50은 **17.38%(학습 전)→47.93%**다. 일부클래스는V2보다낮고레몬·가지·파프리카는여전히약하다.

최종 [RESULTS](RESULTS.md), [추가 실험](EXPERIMENTS.md), [VM 변환 확인 순서](VM_CHECK.md)를본다. 최종모델은 `C:/fridge_project/v3/deliverables/`, 전달ZIP은 `C:/fridge_project/v3/handoff_fridge15_hailo8l.zip`, calib1024JPEG는기존 `C:/fridge_project/v2/calib/`다. 고정24입력과PT/ONNX기대출력도준비했다. 실제HEF컴파일·양자화정확도·파이실영상성능은미확인이다. Git에는작은문서만저장한다. 기존V2모델/자료는보존했다.

**집 PC 후속 도구도 완료:** 기존V3모델로사진24장을직접추론하는한줄데모와검증도구를준비했다. ONNX/CPU·PT/CPU·PT/RTX5070에서500검출이모두대응했고구조/변환/오류검사15개를통과했다. 실행법은PC_TOOLS.md를본다. 새도구코드는 C:/fridge_project/pc_tools, 별도약21KB ZIP에있다. 원본모델/데이터를바꾸거나HEF/파이를실행하지않았다.
