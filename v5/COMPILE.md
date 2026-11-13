# ONNX → HEF 컴파일 순서 (Hailo-8L, YOLOv8s, 15종)

집 PC에서는 HEF를 만들지 않았다. 아래 명령은 **초안**이며 실제 성공은 확인 못함이다. 노트북 VM의 기존 DFC 3.33 / Model Zoo 2.17 환경을 쓴다고 가정한다. 새 설치·드라이버 변경은 이 문서 범위가 아니다.

## 0. 준비물 (이 ZIP 안)

| 파일 | 내용 |
|---|---|
| `model/best.onnx` | YOLOv8s, opset 11, 입력 `images [1,3,640,640]` FP32, 출력 `output0 [1,19,8400]`, NMS 미포함 |
| `model/classes.json` | 클래스 ID 0~14 (V3와 같음). 검출 결과·이벤트 코드는 이 ID를 쓴다 |
| `model/labels_hailo.json` | 0번에 `unlabeled` 를 둔 hailo-apps 관례용 라벨 목록(클래스 k → 인덱스 k+1). 앱이 이 관례를 쓸 때만 사용하고, 결과를 이벤트 코드에 넘길 때는 1을 빼서 0~14로 맞춘다 |
| `calib/` | 양자화 보정용 JPEG 1,024장 (위 시점 손에 든 장면 400 + Open Images train 400 + 기존 calib 224) |
| `hef_reference/` | HEF 출력 비교용 고정 입력 24장 + PT/ONNX 기대 출력 |

SHA256은 `SHA256SUMS.txt`. VM에 옮긴 뒤 먼저 대조한다.

```bash
sha256sum -c SHA256SUMS.txt
```

## 1. 장치 확인

```bash
hailortcli fw-control identify
```

결과가 **HAILO8L** 인지 확인한다. Hailo-8용 HEF와 호환된다고 가정하지 않는다.

## 2. 파싱·최적화·컴파일

V3(YOLOv8n) 때와 달리 **모델 이름이 `yolov8s`** 다.

```bash
hailomz compile yolov8s --ckpt model/best.onnx --hw-arch hailo8l --calib-path calib --classes 15
```

- 검출 헤드 말단 6개 노드(실제 ONNX에서 확인한 이름):
  `/model.22/cv2.0/cv2.0.2/Conv`, `/model.22/cv3.0/cv3.0.2/Conv`, `/model.22/cv2.1/cv2.1.2/Conv`,
  `/model.22/cv3.1/cv3.1.2/Conv`, `/model.22/cv2.2/cv2.2.2/Conv`, `/model.22/cv3.2/cv3.2.2/Conv`.
  Model Zoo 2.17의 yolov8s 설정이 다른 이름을 기대해 parse가 실패하면, 이 이름을 `--end-node-names` 로 넘겨 본다(모델 이름과 `--yaml` 은 동시에 쓰지 않는다).
- Model Zoo 기본 설정에 `/255` 정규화가 들어 있다. 런타임에서 다시 나누지 않는다.
- `--classes 15` 가 NMS 설정에 반영됐는지 컴파일 로그로 확인한다.
- 시간이 오래 걸리거나 메모리가 부족하면 calib 장수를 줄여 시험한다. **앞 256장을 고르지 말 것**(파일이 종류별로 정렬돼 앞 400장이 모두 생성 장면이다). 4장마다 1장씩 고르면 세 종류가 고르게 섞인다:
  `mkdir calib256 && ls calib | awk 'NR%4==1' | xargs -I{} cp calib/{} calib256/`

## 3. 출력 비교 (양자화 손실 확인)

`hef_reference/images/*.png` 는 이미 640×640 letterbox 된 입력이다. 크기를 다시 바꾸지 않는다.

1. HEF로 24장을 추론한다(입력 RGB, uint8 0~255. HEF 안에서 /255 처리).
2. 출력을 `hef_reference/expected_onnx.json` 과 비교한다. 기대값은 conf 0.25, 클래스별 NMS IoU 0.7, 640 PNG 위 **xyxy 픽셀** 좌표다.
3. `pi_integration/postprocess_raw.py` 는 ONNX 끝단 출력용이라 HEF 출력에 그대로 쓰지 않는다. Hailo NMS 출력은 보통 클래스별 `[ymin, xmin, ymax, xmax, score]` 0~1 정규화다. 실제 형식을 확인한 뒤 ×640 해서 xyxy로 바꿔 비교한다.

판정 기준(제안): 기대 검출 94개 중 같은 클래스·IoU 0.5 이상으로 대응되는 비율, 그리고 점수 차이. 양자화 후 일부 검출이 빠지거나 점수가 바뀌는 것은 정상 범위일 수 있다. 크게 무너지면(예: 절반 이상 사라짐) 전처리(RGB/BGR, /255 중복)부터 의심한다.

## 4. 속도 측정

```bash
hailortcli run yolov8s.hef
```

이 값은 칩 단독 처리량이다. 카메라 입력·전처리·후처리·이벤트 판정까지 포함한 실제 FPS는 파이에서 따로 잰다. 참고로 PC CPU(ONNX Runtime) 지연은 약 60ms였다(Hailo 성능 아님).

YOLOv8s가 컴파일되지 않거나 실제 파이프라인에서 너무 느리면, 같은 데이터로 미리 학습해 둔 **예비 YOLOv8n ZIP**(`fridge15_v5n_yolov8n_hailo8l.zip`, 별도 전달)으로 같은 절차를 반복한다. 명령의 `yolov8s` 만 `yolov8n` 으로 바꾼다. 재학습은 하지 않는다.
