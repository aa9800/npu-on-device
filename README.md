# NPU On-Device

대학 NPU 수업의 냉장고 과채류 인식 프로젝트. **YOLOv8n 검출 15종**, Windows RTX5070에서 학습·ONNX export, 사용자 노트북 VM에서 **HAILO8L(`hailo8l`)** HEF 컴파일을 진행한다. 집 PC에서 VM/파이에는 접속하지 않는다.

- [HANDOFF_home_pc.md](HANDOFF_home_pc.md): 최신 사용자 결정·클래스 ID·실행 순서.
- [STATE.md](STATE.md): 실제 완료·진행·미수행과 이어갈 위치.
- [ENV.md](ENV.md): 별도 Python3.12 환경의 정확한 버전·GPU 연산·시험 검증.
- [DATA_SOURCES.md](DATA_SOURCES.md): 수신 원본·용량·라이선스·감사·분할·aicook 직접 받는 방법.
- [research_notes.md](research_notes.md): 조사 근거·Hailo 변환 초안. 과거 HAILO8 성능표와 후보 ID는 최신 HANDOFF와 구분한다.
- [작업일지](Work_Logs/README.md): 요청·결정·실제 수행·검증 한계.

**집 PC 작업 완료:** 공개 LVIS+Bangladesh 자료로 YOLOv8n15종 학습·평가·ONNX export를 완료했다. 라벨 매핑 오류가 있던 V1 수치는 철회했고 **V2 정정본**만 최종 결과로 사용한다. V2는21epoch에서 조기종료했고 검증best는1epoch다. 고정test1273장 기준 전체15종 mAP50 **33.34%**, mAP50-95 **19.33%**; 기존COCO5종 평균AP50 **17.38→47.64%**. PT/ONNX 차이는0.00001%p 미만이다.

[RESULTS.md](RESULTS.md)에 클래스별 수치·학습 이력·한계·파일 경로/체크섬을 기록했다. 레몬·가지·파프리카는 약하고 실제 냉장고 품질은 아직 검증하지 않았다. 최종 모델은 `C:/fridge_project/v2/deliverables/`, 캘리브레이션1024JPEG는 `C:/fridge_project/v2/calib/`다. Git에는 작은 문서만 저장한다. 다음 단계는 사용자 노트북VM에서 **hailo8l** 컴파일·양자화 정확도 확인이며 집 PC에서는 수행하지 않았다.
