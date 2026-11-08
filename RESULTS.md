# YOLOv8n 과채류 전이학습 실제 결과 — V2 라벨 정정

기록: 2026-11-08 23:23 KST · 집 Windows/RTX5070 · 컴파일 타깃 **HAILO8L(`hailo8l`)**. 이 문서 수치는 V2의 실제 실행 로그/JSON/CSV에서 가져왔다. V1은 Green Banana 매핑 누락 및 Lemon 라벨 제외로 이전 평가 수치를 철회했다. V2는 이미지·분할·그룹·클래스ID를 그대로 유지하고 원본 XML로 라벨만 정정했다. 예측 상자를 정답으로 사용하지 않았다. HEF 컴파일·파이 실행 결과는 아니다.

## 데이터와 고정 평가 조건

공개 LVIS subset + Bangladesh v1을 감사·정제한 **15종**이다. aicook은 공개 다운로드 접근 제한으로 사용하지 않았다. [출처·라이선스·정제·분할 상세](DATA_SOURCES.md), [실제 환경](ENV.md).

| 분할 | 이미지 | 분할 그룹 | 용도 |
|---|---:|---:|---|
| train | 7,208 | 5,248 | 학습·train만 증강 |
| val | 1,410 | 880 | best 선택·조기종료 |
| test | 1,273 | 613 | 고정 최종 평가·선택/튜닝에 미사용 |
| calib | 1,024 | 713 | 학습/평가와 분리한 실제 JPEG |

그룹/해시 기준 분할 교집합은 0이다. pHash≤4·영상ID·수동 원본식별자로 묶었으며 모든 실제 장소/배경 중복을 완전히 제거했다는 뜻은 아니다. 캘리브레이션 1,024장 중312장은 한 영상에서 나와 독립 장면1,024개와 다르다. 원본/사본/분할 manifest와 체크섬은 로컬에 보존한다.

test 평가는 모든 모델에서 **1,273장 전체**, 입력640×640 고정, batch1, FP32, confidence 하한0.001, 클래스별 NMS IoU0.7, max_det300, rect=False를 사용했다. AP는 정답 매칭 IoU0.50:0.95에서 계산한다. P/R은 confidence0.25 고정 수치가 아니라 Ultralytics의 전체 PR 곡선에서 평균 F1이 최대인 운영점이다. 혼동행렬은 별도 confidence0.25·정답 매칭 IoU0.45다. confidence 하한·NMS IoU·정답 매칭 IoU는 서로 다른 값이다.

test 중2장은 정답 상자가300개보다 많고 최대405개다. 모든 비교에서 max_det300을 고정했으므로 이 밀집 장면의 재현율 상한에 영향을 준다. 결과를 본 뒤 max_det를 올려 점수를 선택하지 않았다. 다만 V1의 test 예측 표본을 열람한 뒤 매핑 버그를 발견해 데이터 파이프라인을 정정하고 재학습했다. 따라서 이번 V2 test는 완전히 블라인드인 신규 외부 평가가 아니다. 모델 선택은 V2 val로만 했으며, 오류 정정에는 원본 XML만 사용했다.

## 클래스별 실제 데이터 수

아래 값은 **상자 수**, 괄호 안은 해당 클래스가 있는 **이미지 수**다. 원본63/22종에서 라벨 숫자까지 새 ID0~14로 매핑했다. 선택15종 전체가 train50상자 이상이며 val/test/calib에도 예제가 있다.

train/val/test 상자는 float32 행 기준 중복을 제거한 V2 실사용 수다. 정정 전 V1의 상자 수와 다르다. calib는 학습에 사용하지 않는 원본 정답 분포 참고값이다. BD Green Banana는banana, 저자Lemon은lemon으로 반영했다. Lemon의 실제 식물 종은 확인 못함이며 데이터 저자 분류를 따른다.

| ID | 클래스 | train 상자(이미지) | val 상자(이미지) | test 상자(이미지) | calib 상자(이미지, 학습 미사용) |
|---:|---|---:|---:|---:|---:|
| 0 | apple | 11,511 (842) | 1,897 (111) | 1,657 (85) | 2,411 (181) |
| 1 | banana | 34,020 (1,250) | 4,131 (184) | 4,227 (223) | 8,759 (277) |
| 2 | orange | 8,337 (561) | 2,031 (101) | 800 (65) | 1,893 (104) |
| 3 | broccoli | 8,493 (910) | 1,418 (156) | 1,032 (117) | 1,253 (134) |
| 4 | carrot | 16,782 (1,477) | 2,106 (339) | 1,668 (336) | 438 (218) |
| 5 | tomato | 15,519 (1,873) | 3,654 (647) | 3,364 (579) | 1,535 (203) |
| 6 | cucumber | 11,455 (1,215) | 1,060 (135) | 1,049 (212) | 676 (123) |
| 7 | eggplant | 3,942 (842) | 497 (340) | 598 (162) | 585 (175) |
| 8 | bell_pepper | 6,157 (663) | 399 (36) | 382 (61) | 9 (9) |
| 9 | lemon | 5,436 (1,117) | 938 (411) | 908 (225) | 746 (226) |
| 10 | strawberry | 2,908 (227) | 341 (35) | 636 (31) | 556 (46) |
| 11 | mushroom | 4,254 (273) | 803 (57) | 387 (31) | 817 (47) |
| 12 | potato | 4,910 (477) | 1,051 (276) | 739 (142) | 629 (204) |
| 13 | onion | 7,370 (461) | 995 (81) | 636 (62) | 814 (48) |
| 14 | cabbage | 668 (276) | 386 (164) | 359 (186) | 179 (71) |

## 학습 설정·실제 시간

- 학습 이력: 공식 COCO yolov8n.pt에서 시작한 V1은95epoch로 종료됐지만 라벨 매핑 오류를 발견했다. V2는 V1의 **마지막95epoch last.pt**를 시작점으로 동일 YOLOv8n/15종을 추가 미세조정했다. V1의 잘못된 검증 점수로 V2 초기 모델을 고르지 않고 마지막 체크포인트를 사용했다. V2 시험본은 본 학습 시작점에 사용하지 않았다.
- V1 초기 작업 중단 원인은 **토큰 부족**으로 정정한다(2026-11-08 사용자 직접 확인). 이전의 원인 미확인 기록은 당시 점검 시점의 상태다. V2의21epoch 조기종료·검증best1 및 최종 모델/평가 수치는 그대로다.
- V2 선행 시험: 1epoch / batch8 / workers0 / FP32. 학습·검증 155.18초, ONNX export·checker 통과. 시험 mAP는 최종 성능으로 사용하지 않는다.
- V2 추가 미세조정: epochs100 시작, patience20, batch8, imgsz640, workers4, amp=False, seed0, deterministic=True, Ultralytics 기본 optimizer/증강. 추가 모션 블러 실험은 하지 않았다. 정확한 실제 전체 args는 `runs/detect/fridge15_n_100/args.yaml`.
- V2 단계 실제 완료 **21 epoch** (이전 V1 학습95epoch와 별도), 검증 fitness `0.1×mAP50 + 0.9×mAP50-95` 최고 epoch **1**. patience20 동안 최고값 갱신이 없어21epoch에서 정상 조기종료했다. 최종 best는 V1 마지막95epoch에 V2 1epoch가 반영된 모델이다. test로 모델 선택/하이퍼파라미터 튜닝을 하지 않았다.
- V2 단계 학습·검증 시간(이전 V1 단계 제외) **1192.48초 (0.331시간)**. export/후속 test 평가 시간은 별도다. 이전 V1의 실행 시간과 중단 공백은 이 V2 시간에 포함하지 않는다.
- 학습/검증 기록 합계: V1 6642.14초 + V2 1192.48초 = **7834.62초 (2.176시간)**. 두 선행1epoch 시험·다운로드·export·test 평가·비활성 공백과 V1 중단 당시 유실 계산 시간은 제외한 합계다. V1 중단 전 전체 메모리 최고값은 확인 못함이다.
- torch 최대 할당 메모리 **3,152,319,488 bytes**, 최대 예약 메모리 **5,031,067,648 bytes**. nvidia-smi의 전체 VRAM 점유와 구분한다. V2 학습 프로세스에서 측정했다.
- 실제 실행: `C:/fridge_project/.venv-fridge/Scripts/python.exe C:/fridge_project/v2/scripts/train_pipeline.py smoke`, 이어 `.../train_pipeline.py main`.

## 최종 test 성능 — 15종

아래 지표는 모두 **%**, 실측 test 결과다. PT와 ONNX의 최종 전체 평가는 CPU에서 같은 설정을 사용했다. 실제 파이 FPS나 Hailo 양자화 정확도를 나타내지 않는다.

| 형식 | P | R | mAP50 | mAP50-95 | 평가 시간(초) |
|---|---:|---:|---:|---:|---:|
| pt | 41.02 | 38.92 | 33.33889 | 19.33428 | 49.18 |
| onnx | 41.02 | 38.92 | 33.33890 | 19.33427 | 44.70 |

ONNX−PT 차이: mAP50 **+0.000007 %p**, mAP50-95 **-0.000008 %p**.

| ID | 클래스 | P | R | AP50 | AP50-95 |
|---:|---|---:|---:|---:|---:|
| 0 | apple | 57.19 | 55.46 | 53.43 | 37.52 |
| 1 | banana | 41.38 | 45.56 | 37.57 | 20.50 |
| 2 | orange | 59.51 | 59.50 | 58.59 | 43.11 |
| 3 | broccoli | 51.27 | 58.72 | 55.00 | 32.93 |
| 4 | carrot | 39.84 | 37.11 | 33.54 | 18.05 |
| 5 | tomato | 47.28 | 54.61 | 46.26 | 23.81 |
| 6 | cucumber | 43.98 | 23.42 | 27.90 | 12.62 |
| 7 | eggplant | 36.18 | 22.07 | 20.78 | 7.80 |
| 8 | bell_pepper | 23.27 | 21.47 | 13.33 | 7.88 |
| 9 | lemon | 18.62 | 34.91 | 14.91 | 6.94 |
| 10 | strawberry | 44.14 | 33.30 | 29.58 | 18.46 |
| 11 | mushroom | 31.25 | 26.10 | 19.88 | 11.45 |
| 12 | potato | 22.41 | 49.26 | 23.38 | 11.48 |
| 13 | onion | 25.87 | 25.47 | 17.87 | 9.50 |
| 14 | cabbage | 73.18 | 36.77 | 48.06 | 27.94 |

AP50-95가 낮은 세 클래스: lemon 6.94%, eggplant 7.80%, bell_pepper 7.88%. 원인을 확정하는 별도 오검출 전수 분석은 하지 않았다. 작은/가린/조리된 물체, 영상 장면 편중과 라벨 누락 등이 가능한 원인이며 검증된 인과관계가 아니다.

약한 클래스의 데이터 조건(원인 확정이 아닌 진단 단서):

- lemon: train 분할그룹 244개, test 정답의 사진면적 비율 중앙값 1.422%, 사진면적1% 미만 상자 비율 27.4%. 작은 물체 비중·촬영 장면 다양성의 영향을 후속 오검출 표본으로 확인해야 한다.
- eggplant: train 분할그룹 47개, test 정답의 사진면적 비율 중앙값 2.001%, 사진면적1% 미만 상자 비율 17.9%. 작은 물체 비중·촬영 장면 다양성의 영향을 후속 오검출 표본으로 확인해야 한다.
- bell_pepper: train 분할그룹 283개, test 정답의 사진면적 비율 중앙값 0.389%, 사진면적1% 미만 상자 비율 76.7%. 작은 물체 비중·촬영 장면 다양성의 영향을 후속 오검출 표본으로 확인해야 한다.

## 기존 COCO5종 학습 전후 비교

V1의 이전 비교 수치는 라벨 오류 때문에 철회했으며 이 표는 정정된 V2 GT로 다시 평가한 값이다. 원본80종 모델은 원래 COCO ID(apple47/banana46/orange49/broccoli50/carrot51)로 GT를 변환하고 예측도 이5종만 필터했다. 학습 모델도 같은 이미지와5종 GT/예측만 사용했다. 전체1,273장·GPU FP32·batch1·동일 전처리/임계값으로 비교했다. 전체15종 모델 평가 표와 평가 클래스 범위가 다르다.

| 클래스 | 전 AP50 | 후 AP50 | 전 AP50-95 | 후 AP50-95 |
|---|---:|---:|---:|---:|
| apple | 10.12 | 53.43 | 7.60 | 37.54 |
| banana | 11.09 | 37.57 | 5.55 | 20.51 |
| orange | 23.89 | 58.67 | 19.23 | 43.10 |
| broccoli | 27.63 | 55.00 | 16.15 | 32.94 |
| carrot | 14.19 | 33.51 | 7.88 | 18.05 |
| **5종 평균** | **17.38** | **47.64** | **11.28** | **30.43** |

AP50-95 하락 클래스: 이 고정 test 비교에서는 없음. 다른 실제 냉장고 환경에서도 유지된다는 보장은 아니다. COCO 원천 학습/평가 겹침 목록 대조는 미수행이며 이미지·라벨 정의 차이도 있어 이5종의 보편 성능으로 일반화하지 않는다.

## 혼동행렬 요약

confidence0.25·매칭IoU0.45에서 많이 혼동한 정답→예측 상위 쌍:

- tomato → carrot: 39개
- lemon → orange: 30개
- carrot → tomato: 30개
- apple → lemon: 30개
- strawberry → tomato: 28개

배경으로 누락(FN) 합계 10,200개, 배경에 대한 오검출(FP) 합계 8,606개. 원본 행렬/PR/F1 곡선과 표본은 `C:/fridge_project/v2/runs/eval/pt/`와 `metadata/eval_pt.json`에 보존했다.

## ONNX·로컬 전달 파일

실제 export: `format=onnx imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu`. checker 통과, 입력 `images: [1,3,640,640]`, 출력 `output0: [1,19,8400]`.

| 파일 | 로컬 경로 | bytes | SHA256 |
|---|---|---:|---|
| best.pt | `C:\fridge_project\v2\deliverables\best.pt` | 6,229,674 | `359832a4249a6b678126df97ec54dc04e091d642090e09a68979faeca6ee0616` |
| best.onnx | `C:\fridge_project\v2\deliverables\best.onnx` | 12,249,366 | `56bac60a7afcc407e57765ae0cfb8b4077a8e293f7ef3e1a4f9c70df4b135140` |
| data.yaml | `C:\fridge_project\v2\deliverables\data.yaml` | 334 | `3d77c489b6cf734f8622d2ae320092340b52c0a0c25d656fe836803c3fb9de75` |

- 클래스 ID 확인표: `C:/fridge_project/v2/deliverables/classes.json`.
- 캘리브레이션 JPEG 폴더: **`C:/fridge_project/v2/calib/`**. 학습 데이터 원본 전체를 VM으로 옮길 필요는 없다.
- 원 학습 체크포인트: `C:/fridge_project/v2/runs/detect/fridge15_n_100/weights/best.pt`, `last.pt`.
- 데이터 YAML: `C:/fridge_project/v2/datasets/fridge15/data.yaml`. 전달용 data.yaml의 path는 Windows 학습 경로이므로 다른 PC에서 재학습/평가할 때 바꿔야 한다. Hailo 컴파일의 `--classes 15`와 라벨 순서는 유지한다.
- 상세 실행 결과 JSON/분할 manifest/고정 패키지/로그는 `C:/fridge_project/v2/metadata/`, `logs/`, 실행 스크립트는 `scripts/`.

원본 가중치에서 다시 학습할 때의 CLI 초안(완료된 run 이름을 재사용하지 않는다):

```powershell
$env:YOLO_CONFIG_DIR = 'C:/fridge_project/yolo_config'
$env:YOLO_AUTOINSTALL = 'false'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& 'C:/fridge_project/.venv-fridge/Scripts/yolo.exe' detect train model=C:/fridge_project/weights/yolov8n.pt data=C:/fridge_project/v2/datasets/fridge15/data.yaml imgsz=640 epochs=100 patience=20 batch=8 device=0 workers=4 amp=False seed=0 deterministic=True project=C:/fridge_project/v2/runs/detect name=new_run
& 'C:/fridge_project/.venv-fridge/Scripts/yolo.exe' export model=C:/fridge_project/v2/deliverables/best.pt format=onnx imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu
```

위의 새 학습 명령은 실행하지 않았다. 실제 V2는 앞서 기록한 V1 last.pt를 시작점으로 썼다. 실제 실행 스크립트와 전체 args.yaml은 로컬에 보존한다. 전체15종 test 재평가 조건은 이 문서 첫 절의 고정값을 따른다.

노트북 VM에서 나중에 실행할 초안(여기서는 미실행):

```bash
hailomz parse yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l
hailomz compile yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l --classes 15 --calib-path /work/fridge/calib
```


전달용 로컬 ZIP(모델·문서·calib1024JPEG, 약154MB): **`C:/fridge_project/v2/handoff_fridge15_hailo8l.zip`**. 원본 학습 데이터/가상환경은 미포함이며 Git에 올리지 않는다. ZIP의 실제 크기·SHA256·CRC 검사 결과는 `C:/fridge_project/v2/metadata/transfer_archive.json`에 기록한다.

## 남은 한계·미수행

- 직접 촬영·실제 냉장고/손 이동 영상은 없고 aicook도 미포함. 정지 공개 이미지 test 결과는 실시간 입출고·가림·국내 품종·포장·조명 성능을 보장하지 않는다. 배경이 같은 시장 영상의 상관관계가 남는다.
- LVIS의 조리/절단 형태, 약한/누락 라벨 가능성, 원천 이미지별 권리 미확정, COCO 사전학습과의 이미지 겹침 가능성을 기록한다. 초기60상자와 정정 클래스의 train8상자 표본을 보았지만 전수 라벨 무결성을 보장하지 않는다. 정정 표본에도 바나나 묶음·부분 가림/잘림과 작은 상자가 있어 저자 라벨의 상자 단위가 항상 같다고 보장하지 않는다.
- 캘리브레이션은 실제 냉장고 대표성이 부족하며 완전히 독립 장면1,024개가 아니다. 반복 사진 복제는 하지 않았다. Hailo 양자화 정확도·컴파일 성공은 **확인 못함**.
- VM/파이 접속·HEF 생성·실제 IMX708 FPS/지연·입출고 트래커·알레르기 규칙·기한 표시 구현은 이 작업에서 **미수행**이다.
- Git에는 작은 문서와 결과 요약만 올리고 모델/데이터/환경/실행 스크립트는 올리지 않는다.
