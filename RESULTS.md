# 냉장고 과채류 YOLOv8n 최종 결과 — 추가 학습 후보 채택

사용자 후속 승인:2026-11-08 · 집 Windows/RTX5070 · 목표 **HAILO8L(`hailo8l`)**. V3는 같은 YOLOv8n을 낮은 학습률로 추가 미세조정한 단계 이름이며, 데이터는 라벨 정정본 V2 그대로다. HEF 컴파일·파이 실행 결과는 아니다.

**최종 선택: V3 low-LR candidate**. val1410장으로 선택을 확정하고, 그다음 test1273장을 평가했다. 기존V2 모델/로그/ZIP은 보존했다. V1의 라벨 오류 평가 수치는 철회 상태다. [실험 기록](EXPERIMENTS.md), [환경](ENV.md), [데이터 출처](DATA_SOURCES.md), [현재 상태](STATE.md), [VM 변환 확인 순서](VM_CHECK.md).

## 데이터와 고정 평가 조건

공개LVIS subset+Bangladesh v1을 사용했고 aicook은 미사용이다. 클래스ID0~14·이미지·라벨·분할·calib는 V2와 동일하며 추가 설치/다운로드가 없다. 모든15종은 train50상자 이상이다.

| 분할 | 이미지 | 그룹 | 상자 | 용도 |
|---|---:|---:|---:|---|
|train|7,208|5,248|141,762|train만 증강|
|val|1,410|880|21,707|best·조기종료·후보 선택|
|test|1,273|613|18,442|선택 확정 후 비교|
|calib|1,024|713|21,300|학습/평가 미사용|

그룹/해시 분할 교집합0과 원본/사본·저장 라벨 검사 기록을 유지한다. 모든 실제 장소/배경 중복을 제거했다는 뜻은 아니다. V1 test표본을 본 뒤 원본XML로 Green Banana/Lemon매핑 버그를 고쳤으므로 **완전 블라인드인 신규 외부 평가가 아니다**. 예측을GT로 쓰지 않았다. COCO사전학습과 LVIS 원천 이미지 겹침 목록 대조는 미수행이다.

최종15종 PT/ONNX는 **동일1273장/CPU/FP32/640×640/batch1/conf하한0.001/NMS IoU0.7/max_det300/rectFalse**. AP의 정답 매칭 IoU는0.50:0.95다. P/R은 PR곡선에서 최대 평균F1 운영점이며 conf0.25 고정 수치가 아니다. 혼동행렬은 conf0.25·매칭IoU0.45다. test중2장은 GT300개 초과(최대405개)로 max_det300의 제약이 있다. 최종 점수를 보고 임계값을 바꾸지 않았다.

## 추가 실험의 선택 규칙과 검증 결과

V2는 auto설정이 SGD/lr0.01을 선택했고 학습률 상승과 함께 검증값이 낮아졌다. 원인을 확정하지 않고 V2best에서 SGD0.001 실험1회를 수행했다. auto는 수동lr0를 무시하므로 SGD를 명시했다. [설치된8.3.161과 같은 버전 소스](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/engine/trainer.py), [공식 학습 문서](https://docs.ultralytics.com/modes/train/).

**사전 고정 규칙:** 기존/후보를 같은val1410장/GPU FP32/batch16/640/conf0.001/NMS IoU0.7/max_det300/rectFalse로 별도 평가한다. 후보 fitness(0.1×mAP50+0.9×mAP50-95)가 기존보다1e-6초과 높을 때만 채택한다. 이 standalone값끼리 비교하며 학습CSV값을 섞지 않는다. test수치는 선택에 미사용이다.

| 검증 모델 | P(%) | R(%) | mAP50(%) | mAP50-95(%) | fitness |
|---|---:|---:|---:|---:|---:|
|기존V2|39.85|39.95|33.19|19.57|0.209364530|
|추가 학습 후보|41.29|40.26|34.42|20.50|0.218897171|

판정: **추가 학습 후보 채택**, fitness차이 **+0.009532641**. 선택 근거는 `C:/fridge_project/v3/metadata/selection.json`에 보존한다.

## 학습 이력·시간·메모리

1. V1: 공식COCO yolov8n.pt에서95epoch 학습 후 매핑 오류 발견, 평가 수치 철회. 초기 중단 원인은 사용자 확인 **토큰 부족**이며79epoch 체크포인트에서 복원했다. 중단 때 유실된 부분 계산·공백 시간은 확인 못함이다.
2. V2: V1마지막95epoch last.pt에서 정정 라벨로21epoch 추가 학습, valbest1epoch. 시험 가중치를 본 학습에 쓰지 않았다.
3. V3: V2 최종best에서 추가 미세조정. 선행1epoch 학습·검증 **149.61초**, opset11 ONNX gate통과. 시험본을 버리고 다시 V2best에서 본 학습했다.

- V3설정: **SGD lr0=0.001/momentum0.9/lrf0.01/warmup_epochs3/warmup_bias_lr0.0**, epochs30 시작/patience10/batch8/640/workers4/FP32/seed0/deterministicTrue. 기본train증강, 추가 모션블러 실험 없음. 실제 초기3개 optimizer그룹의 lr0.001/momentum0.9를 확인했다.
- V3 실제완료 **23epoch**, 학습CSV상 후보best **13epoch**. 최종 채택 여부는 위 standalone val판정이다. 전체 실제 인자는 `C:/fridge_project/v3/runs/detect/low_lr_30/args.yaml`.
- V3 학습·검증 **1298.07초 (0.361시간)**. torch최대할당 **3,140,058,624bytes**, 최대예약 **5,031,067,648bytes**. nvidia-smi 전체VRAM점유와 다른 지표다.
- V1기록6642.14초+V2 1192.48초+V3 1298.07초 = **9132.69초 (2.537시간)**. 선행시험·별도평가·export·다운로드·비활성공백과V1중단 유실계산 제외. V1중단 전 전체peak메모리는 확인 못함이다.

## 최종 test 전체15종

지표는 모두%다. 시간은 이PC의 평가 전체시간이며 파이/Hailo FPS가 아니다. V2참고행은 사후 비교로, 후보 선택에 쓰지 않았다.

| 모델 | P | R | mAP50 | mAP50-95 | 평가초 |
|---|---:|---:|---:|---:|---:|
|이전V2 PT(참고)|41.02|38.92|33.33889|19.33428|49.18|
|최종PT|41.06|38.94|33.55209|19.71610|48.68|
|최종ONNX|41.06|38.94|33.55207|19.71610|44.59|

ONNX−PT 차이: mAP50 **-0.000023%p**, mAP50-95 **-0.000006%p**.

|ID|클래스|P|R|AP50|AP50-95|
|---:|---|---:|---:|---:|---:|
|0|apple|59.75|52.99|52.37|37.36|
|1|banana|41.24|46.79|38.07|21.06|
|2|orange|53.98|61.88|57.81|43.72|
|3|broccoli|52.06|59.59|56.76|34.24|
|4|carrot|41.27|41.37|34.57|18.65|
|5|tomato|44.84|55.92|46.33|24.04|
|6|cucumber|41.62|34.32|30.12|14.44|
|7|eggplant|37.24|19.15|19.14|6.75|
|8|bell_pepper|21.69|20.68|12.99|7.58|
|9|lemon|17.15|23.35|12.15|6.37|
|10|strawberry|42.55|35.85|27.22|16.88|
|11|mushroom|35.11|20.67|21.17|12.20|
|12|potato|27.39|43.44|23.67|11.99|
|13|onion|27.24|27.99|19.19|10.34|
|14|cabbage|72.76|40.11|51.71|30.13|

V2 대비 AP50-95가 낮아진 클래스: apple, eggplant, bell_pepper, lemon, strawberry. 전체 평균의 소폭 개선이 모든 클래스의 개선을 뜻하지 않는다. 이 test 결과로 후보를 다시 선택하거나 재튜닝하지 않았다.

AP50-95가 낮은3종: lemon 6.37%, eggplant 6.75%, bell_pepper 7.58%. 전수 오검출 검사·원인 인과관계 확정은 미수행이다.

- lemon: train그룹244개, test상자 사진면적 중앙값1.422%, 면적1%미만 비율27.4%. 원인 확정이 아닌 진단 단서다.
- eggplant: train그룹47개, test상자 사진면적 중앙값2.001%, 면적1%미만 비율17.9%. 원인 확정이 아닌 진단 단서다.
- bell_pepper: train그룹283개, test상자 사진면적 중앙값0.389%, 면적1%미만 비율76.7%. 원인 확정이 아닌 진단 단서다.

## 클래스별 실사용 데이터

상자수(이미지수). train/val/test는float32중복제거 후 실제저장값, calib는 학습미사용 정답 분포 참고다.

|ID|클래스|train|val|test|calib|
|---:|---|---:|---:|---:|---:|
|0|apple|11,511 (842)|1,897 (111)|1,657 (85)|2,411 (181)|
|1|banana|34,020 (1,250)|4,131 (184)|4,227 (223)|8,759 (277)|
|2|orange|8,337 (561)|2,031 (101)|800 (65)|1,893 (104)|
|3|broccoli|8,493 (910)|1,418 (156)|1,032 (117)|1,253 (134)|
|4|carrot|16,782 (1,477)|2,106 (339)|1,668 (336)|438 (218)|
|5|tomato|15,519 (1,873)|3,654 (647)|3,364 (579)|1,535 (203)|
|6|cucumber|11,455 (1,215)|1,060 (135)|1,049 (212)|676 (123)|
|7|eggplant|3,942 (842)|497 (340)|598 (162)|585 (175)|
|8|bell_pepper|6,157 (663)|399 (36)|382 (61)|9 (9)|
|9|lemon|5,436 (1,117)|938 (411)|908 (225)|746 (226)|
|10|strawberry|2,908 (227)|341 (35)|636 (31)|556 (46)|
|11|mushroom|4,254 (273)|803 (57)|387 (31)|817 (47)|
|12|potato|4,910 (477)|1,051 (276)|739 (142)|629 (204)|
|13|onion|7,370 (461)|995 (81)|636 (62)|814 (48)|
|14|cabbage|668 (276)|386 (164)|359 (186)|179 (71)|

## 기존 COCO5종 전후

같은1273장·해당5종GT/예측만·GPU FP32/batch1/640/conf0.001/NMS IoU0.7/max_det300/rectFalse. 원본80종 모델은COCO ID apple47/banana46/orange49/broccoli50/carrot51로GT를변환했다. 학습전baseline은같은데이터/조건에서이미실행한고정결과를재사용한다. 전체15종표와클래스범위가다르다.

|클래스|COCO전AP50|V2 AP50|최종AP50|COCO전AP50-95|V2 AP50-95|최종AP50-95|
|---|---:|---:|---:|---:|---:|---:|
|apple|10.12|53.43|52.39|7.60|37.54|37.36|
|banana|11.09|37.57|38.09|5.55|20.51|21.07|
|orange|23.89|58.67|57.83|19.23|43.10|43.73|
|broccoli|27.63|55.00|56.76|16.15|32.94|34.24|
|carrot|14.19|33.51|34.58|7.88|18.05|18.66|
|**5종평균**|17.38|47.64|47.93|11.28|30.43|31.01|

V2 대비 기존5종의 AP50-95 하락: apple.

사전학습 대비AP50-95 하락 클래스: 이test에서는없음. 특정 공개분할 비교이며 보편성능으로 일반화하지 않는다.

## 혼동행렬

conf0.25/매칭IoU0.45에서 정답→예측 상위쌍:

- lemon → orange: 47개
- tomato → carrot: 43개
- strawberry → tomato: 37개
- apple → orange: 30개
- bell_pepper → tomato: 29개

FN합계10,196, FP합계8,353. 원본행렬/PR/F1곡선/표본은 `C:/fridge_project/v3/runs/eval/pt/`에 보존한다.

## ONNX·전달 파일

실제export: `format=onnx imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu`. checker통과, static FP32 `images[1,3,640,640]` → `output0[1,19,8400]`.

|파일|로컬경로|bytes|SHA256|
|---|---|---:|---|
|best.pt|`C:\fridge_project\v3\deliverables\best.pt`|6,229,866|`a3d6c27d5760cc60eca4d68d719c96bb80d19d4bd57aa624b06eff36a29cce7d`|
|best.onnx|`C:\fridge_project\v3\deliverables\best.onnx`|12,249,366|`ff7157ea20cab83498fd9a540a4eaebb0101ecb563b0d5e81974985d0791af16`|
|data.yaml|`C:\fridge_project\v3\deliverables\data.yaml`|334|`3d77c489b6cf734f8622d2ae320092340b52c0a0c25d656fe836803c3fb9de75`|

- 클래스확인표: `C:/fridge_project/v3/deliverables/classes.json`.
- **calib는 기존 그대로 `C:/fridge_project/v2/calib/`의1024JPEG/136,392,500bytes**. 713그룹이며312장이 한BD영상이다. 파프리카9장 등 편중과 실제 냉장고 대표성 한계가 있다.
- 전달용ZIP: `C:/fridge_project/v3/handoff_fridge15_hailo8l.zip`(모델·문서·근거·calib·고정비교입력 포함). 실제크기/해시는 `v3/metadata/transfer_archive.json`에기록한다.
- data.yaml의path는 V2 Windows학습경로다. 다른PC재학습/평가시 실제데이터경로로 바꾼다. HEF컴파일에 원본train전체를 옮길 필요는 없다.
- 기존V2파일/ZIP과 공개원본은 보존한다. Git에는 작은문서만 저장한다.

실제실행: `C:/fridge_project/.venv-fridge/Scripts/python.exe C:/fridge_project/v3/scripts/low_lr.py pipeline`. 단계별로그/JSON은 v3의logs/metadata에보존한다. 완료run폴더를 재사용하지 않는다.

노트북VM에서 실행할 초안(집PC미실행):

```bash
hailomz parse yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l
hailomz compile yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l --classes 15 --calib-path /work/fridge/calib
```

## HEF 비교를 위한 고정 입력

calib에서 고른24장을 별도640PNG로 준비했다. 원본라벨 기준15종이 포함되며 학습/val/test에 추가하지 않았다. conf0.25/NMS IoU0.7/max_det300/CPU/FP32에서 PT와ONNX의500검출이 동일클래스 IoU≥0.95로 모두 대응됐다. GT기반 정확도나 HEF성공 판정은 아니다. 이미지·전처리·기대좌표는 전달물의 `hef_reference/`, 실제요약은 `v3/metadata/hef_reference_summary.json`, 비교절차는 [VM_CHECK.md](VM_CHECK.md)를 본다.

## 한계·미수행

공개정지이미지 평가이며 실제냉장고 상단시점/손이동/입출고/조명/국내품종·포장을 검증하지 않았다. aicook미포함. 작은/잘린/조리된물체·묶음상자정의·누락라벨·같은시장배경 편중과 LVIS원천이미지별 권리미확정 한계가 있다. Lemon의 실제 레몬/라임 식물종 일치는 확인못함이며 저자라벨을 따랐다. 초기60상자+정정8상자와 일부최종예측 표본을 보았지만 전수검사가아니다.

HEF생성/양자화정확도/파이IMX708 FPS·지연/실시간입출고트래커/알레르기·기한표시는 **미수행**. VM/파이에접속하지않았다. 더높은val을얻어도 실환경성공을보장하지않는다.
