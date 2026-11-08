# 결과 정정 — V2 학습/평가 진행 중

V1 평가의 Bangladesh `Green Banana`→banana 매핑 누락과 `Lemon` 라벨 제외를 발견했다. **이전 mAP 수치는 최종 결과로 사용하지 않는다.** 해당 수치와 모델/로그는 C:/fridge_project/reports_history 및 기존 runs/metadata에 이력으로 보존했다.

V2는 동일한 이미지·분할·그룹·클래스ID를 유지하고 원본 XML 라벨로 매핑을 정정했다. 예측 상자를 정답으로 복사하지 않았다. 저자 `Lemon` 라벨을 사용하며 실제 레몬/라임 식물 종의 일치 여부는 확인 못함이다.

V1의 마지막95epoch 체크포인트에서 같은 YOLOv8n 15종을 추가 미세조정한다. V2에서 1epoch 학습+ONNX gate 후 epochs100/patience20으로 학습하고, 수정된 동일1273장 test에서 원본COCO5종 비교 및 PT/ONNX 평가를 다시 한다. 완료 후 이 문서를 실제 V2 결과로 갱신한다.
