# 냉장고 과채류 15종 — V5 예비 모델 (YOLOv8n, Hailo-8L)

**V5-s(YOLOv8s)가 컴파일되지 않거나 너무 느릴 때만 쓴다.** 데이터·설정은 V5-s와 같고 모델 크기만 작다.

V5-s와 다른 점
- 컴파일 명령의 모델 이름: `yolov8n`
  hailomz compile yolov8n --ckpt model/best.onnx --hw-arch hailo8l --calib-path calib --classes 15
- 출력 노드·입출력 규격·클래스 순서·calib는 V5-s와 같다(handoff_info.json 에 확인 기록).
- hef_reference 기대 검출 수는 88개(V5-s는 94개). 같은 24장이다.
- 권장 conf: 검증 세트 평균 F1 최대 Open Images 0.51, 위 시점 0.53.
- PC CPU ONNX 지연 약 24ms (V5-s 약 60ms). Hailo 성능 아님.

test 성능 (mAP50 / mAP50-95 %, V5-s 대비)
| 평가 세트 | V5-n | V5-s |
|---|---|---|
| Open Images test 낱개 실제 사진 (1,017장) | 55.54 / 44.67 | 58.77 / 47.82 |
| 같은 세트 큰 물체만 (451장) | 67.17 / 58.17 | 68.87 / 60.91 |
| 위 시점 손에 든 장면, 생성 (122장) | 87.52 / 76.70 | 87.31 / 78.75 |
| 기존 시장·식탁 사진 (1,273장) | 34.69 / 20.75 | 39.86 / 24.69 |

나머지 절차는 COMPILE.md, INTEGRATION.md 와 같다(문서 안의 yolov8s 를 yolov8n 으로 읽는다).
최신 문서·코드는 GitHub aa9800/npu-on-device 의 v5-yolov8s-handoff 브랜치 v5/ 를 우선한다.
