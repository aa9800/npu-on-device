# NPU On-Device

대학 NPU 수업의 냉장고 과채류 인식 프로젝트. **YOLOv8n 검출 15종**, Windows RTX5070에서 학습·ONNX export, 사용자 노트북 VM에서 **HAILO8L(`hailo8l`)** HEF 컴파일을 진행한다. 집 PC에서 VM/파이에는 접속하지 않는다.

- [HANDOFF_home_pc.md](HANDOFF_home_pc.md): 최신 사용자 결정·클래스 ID·실행 순서.
- [STATE.md](STATE.md): 실제 완료·진행·미수행과 이어갈 위치.
- [ENV.md](ENV.md): 별도 Python3.12 환경의 정확한 버전·GPU 연산·시험 검증.
- [DATA_SOURCES.md](DATA_SOURCES.md): 수신 원본·용량·라이선스·감사·분할·aicook 직접 받는 방법.
- [research_notes.md](research_notes.md): 조사 근거·Hailo 변환 초안. 과거 HAILO8 성능표와 후보 ID는 최신 HANDOFF와 구분한다.
- [작업일지](Work_Logs/README.md): 요청·결정·실제 수행·검증 한계.

**최신: V1의 클래스 매핑 누락을 발견해 평가 수치를 철회했고, 같은 이미지·분할을 유지한 정정본 V2로 추가 학습/평가 중이다.** [정정·최종 결과](RESULTS.md), 현재 상태는 STATE를 확인한다. 본 학습·최종 평가가 끝나면 RESULTS.md에 15종 성능, 기존 COCO5종 비교, PT–ONNX 차이와 산출물 경로를 정리한다. Git에는 작은 문서만 저장하고 원본/모델/환경은 `C:/fridge_project/`에 보관한다.
