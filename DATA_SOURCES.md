# 공개 데이터 확보·감사·매핑 정정본(V2)

확인일: 2026-11-08 KST · 수행자 Codex. **V2는 프로젝트 내부 정정 버전이며 Mendeley 공개 v2를 받았다는 뜻이 아니다.** 공개 원본은 아래 버전을 유지한다. 작업 기준은 [HANDOFF_home_pc.md](HANDOFF_home_pc.md), 실제 진행은 [STATE.md](STATE.md).

## 원본 출처와 실제 수신

| 출처 | 실제 원본 | 수신 용량 | 라이선스 표시 |
|---|---|---:|---|
| [Henning Heyen / LVIS subset](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset) | YOLO, train6721+val1500+수동test180=8401장,63항목 | 이미지/라벨/YAML1,435,277,957bytes; 출처문서 포함1,435,285,954bytes | 저장소MIT. 원천 이미지별 권리까지 모두MIT인지 확인 못함 |
| [Bangladesh / Mendeley v1](https://data.mendeley.com/datasets/gnc4s3z2mf/1) | JPEG3534장+VOC XML3534개,22종 | 227,353,483bytes | CC BY4.0 |
| [aicook 원본 v1](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) | 공개설명516장,train362/valid103/test51 | 크기 확인 못함·수신 없음 | MIT표시 |

공개 URL로 LVIS/Bangladesh를 로그인 없이 수신했다. LVIS ZIP4개는 LFS 포인터 SHA256과 실제 수신 파일 SHA256 일치를 확인했다. Bangladesh ZIP의 실제 길이/압축 내용/계산 SHA256을 확인했다. 원본과 수신 manifest는 `C:/fridge_project/raw/`, `metadata/`에 보존한다. 원본 파일은 수정/삭제하지 않았다. V2는 기존 수신 자료의 로컬 사본이며 추가 다운로드는 없다.

Bangladesh 공개 수신 경로: https://data.mendeley.com/public-api/zip/gnc4s3z2mf/download/1 . SHA256 `3d284d45d513cc77148288f072c05213d06e8c3a41ced5db528e98ddc58d3ef5`. 실제 배포 이미지는3534장 모두640×360이다. LVIS는22장 격리 후 가로240~2048px, 세로109~1920px 범위다(각 축 범위이며 한 이미지의 조합을 뜻하지 않음).

원 출처: Jahan,Sabrina; Rashid,Mohammad Rifat Ahmmad 외(2025), Vegetable Object Detection Dataset from Bangladesh, Mendeley Data V1, DOI10.17632/gnc4s3z2mf.1, CC BY4.0. 선택 클래스 매핑·VOC변환/경계보정·분할을 수행했으며 원저자의 보증/추천을 뜻하지 않는다. LVIS 제작자README/LICENSE도 원본 폴더에 보존했다.

## V1에서 발견해 정정한 문제

- **매핑 누락:** Bangladesh `Green Banana`를 목표 `banana`에 연결하지 않았다. 최종 예측 표본에서 실제 바나나 검출이 GT에 없는 것을 발견했고, 원본 XML의 해당 상자를 확인했다. 기존 시각 표본은 매핑된 클래스에서만 뽑아 이 별칭 누락을 놓쳤다.
- **잘못된 제외 판단:** 저자의 `Lemon` 표본이 녹색이라는 이유로 라벨을 제외했었다. 색상만으로 레몬/라임 종을 확정할 수 없으므로 그 판단을 철회했다. V2는 **저자Lemon 라벨을 사용**하며 실제 식물 종 일치 여부는 확인 못함으로 남긴다.
- **V1 평가 수치는 철회했다.** V1 모델/로그/JSON은 기존폴더, 보고서 원문은 `C:/fridge_project/reports_history/RESULTS_v1_mapping_error.md`에 보존한다. V1의 실제 학습/ONNX 실행 사실과 데이터 라벨의 결함을 구분한다.
- V2 정답은 원본 XML에서만 가져왔다. **모델 예측 상자를 GT로 복사하거나 가짜 라벨을 만들지 않았다.** 이미지·그룹·train/val/test/calib 분할은 V1과 완전히 동일하다. 모든 사본의 SHA256·분할·그룹 일치를 검사했다. 수정된 GT로 baseline/최종모델 평가를 다시 완료했다. 모델 선택·임계값 튜닝은 test로 하지 않는다. 다만 V1 test 예측 표본 열람 후 매핑 버그를 발견해 파이프라인을 정정한 것이므로, V2 test를 완전 블라인드인 신규 외부 평가라고 주장하지 않는다.

## 실제 적용한 V2 클래스 매핑

| ID | 이름 | LVIS 원래ID | Bangladesh 원래이름 |
|---:|---|---:|---|
|0|apple|1|—|
|1|banana|6|Green Banana|
|2|orange|44|—|
|3|broccoli|11|—|
|4|carrot|14|Carrots|
|5|tomato|59|Tomato|
|6|cucumber|24|Cucumber|
|7|eggplant|26|Eggplant|
|8|bell_pepper|8|Capsicum|
|9|lemon|37|Lemon|
|10|strawberry|57|—|
|11|mushroom|42|—|
|12|potato|52|Potato|
|13|onion|43|—|
|14|cabbage|—|Cabbage|

전체 원본 클래스 목록은 [research_notes.md 2.3](research_notes.md)에 보존했다. 원본에서 별도인 mandarin orange/clementine/lime/sweet potato/Spring Onion을 임의로 합치지 않았다. 품종/식물 종·바나나 낱개와 묶음 등 상자 단위의 완전한 일관성은 확인 못함이다. 모든 식재료/품종을 포괄한다고 주장하지 않는다.

## 감사·분할·보존

- 원본 이미지/라벨 형식·해상도·해시를 확인했다. 저자가 잘못 연결된 사진이라고 지적한 LVIS 대문자Strawberry/Tomato(ID30/35)가 있는22장은 격리하고 원본을 보존했다. 기본15종별4개,총60상자crop를 시각 검토했지만 전수 라벨 검사는 아니다.
- VOC는1-based 경계로 해석해YOLO 정규화 좌표로 변환했고 이미지 밖11317상자(선택외 포함)를 경계 안으로 제한했다. 원본XML은 보존했다.
- LVIS 원본YAML의 val/test가 같은images/test를 가리키는 문제를 그대로 복사하지 않았다. Bangladesh 원본무작위분할에는 같은10개 영상 프레임이 섞여 있어 영상단위로 다시 묶었다.
- 격리 후11913장의 SHA256 완전중복그룹0개. pHash해밍≤4·종횡비조건으로 근접772쌍을 연결하고 영상ID/수동원본식별자로 분할그룹을 구성했다. 모든 같은장소/유사배경을 찾아냈다고 보장하지는 않는다.
- 원래LVIS val을train으로 넣은 경우0, 원래수동test를다른분할로보낸경우0을 확인했다. train/val/test/calib 사이 그룹·해시 교집합은0이다. V2에서도 같은 이미지·분할·그룹을 유지했다.

| 분할 | 이미지 | 분할그룹 | V2 유효 상자 |
|---|---:|---:|---:|
|train|7208|5248|141762|
|val|1410|880|21707|
|test|1273|613|18442|
|calib|1024|713|21300(분포참고,학습미사용)|

V2는float32 행 기준으로train19개/val4개/test0개의 중복 상자를 제거해 저장했다. 모든15종이train50상자 이상이고 val/test/calib에도 예제가 있다. 클래스별 상자/이미지 수와 최종 지표는 [RESULTS.md](RESULTS.md)에 기록했다. 증강은train에만 적용한다. 실제 사용 이미지는LVIS7561장+Bangladesh3354장으로 수신 원본의 일부다.

캘리브레이션은 **C:/fridge_project/v2/calib/**의1024개 실제JPEG(136,392,500bytes)다. V1과 같은 픽셀/선택이며 복제 사진으로 수를 채우지 않았다. 713분할그룹 중312장은 한Bangladesh영상이므로 독립장면1024개가 아니다. 파프리카는calib9장뿐이며 실제 냉장고 대표성·클래스 다양성과 HAILO8L 양자화 성능은 제한/미검증이다.

V2 YAML: `C:/fridge_project/v2/datasets/fridge15/data.yaml`. 원본 유지, 라벨숫자0~14까지 매핑한 물리사본이다. 정정근거는 `v2/metadata/correction.json`, 분할manifest/집계/환경은같은metadata, 실제스크립트는 `v2/scripts/`에 보존한다. 같은COCO 원천의 사전학습/평가 이미지 겹침목록은 대조하지 않았다.

## aicook을 사용자가 직접 받는 방법

[원본v1](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) → Download → YOLOv8 → ZIP. 로그인이 필요하면 사용자가 직접 수행한다. v1 original-images 516장인지 확인하고 `C:/fridge_project/incoming/aicook_v1/`에 ZIP 원본을 보관한다. 에이전트 공개다운로드페이지 요청은HTTP403으로 막혔고 로그인 필요 여부는 확인 못함이다. 현재학습에는 포함하지 않는다. 새 파일이 와도 고정test를재분할하거나 현재학습에중간투입하지않는다.

추가 확인: 정정된 원본 클래스에서 train 바나나/Lemon 각4상자(총8개)를 crop로 확인했다. 바나나 묶음·일부만 보이는 형태와 작은 상자가 섞여 있고 식물 종 확정은 하지 않았다. `v2/metadata/corrected_source_samples.*`에 표본을 보존한다. 최종 전체10,915장의 사본과 원본 SHA256, 이전판 이미지/분할/그룹 동일, 저장 라벨 float32 일치·정규화·ID0~14·그룹/해시 분할교집합0 검사를 통과했다(`final_data_integrity.json`).

## V3 추가 학습에서의 사용 — 2026-11-09

같은V2 이미지·라벨·분할·ID를추가미세조정에그대로사용했고새데이터를받거나기존데이터를바꾸지않았다. calib경로도 C:/fridge_project/v2/calib 그대로다. 최종V3전달물의hef_reference는calib24장을복사·letterbox640PNG로준비한별도추론비교자료이며학습/평가분할에추가하지않는다. 원본라벨기준15종이포함됐지만GT기반정확도평가는아니다. 출처/권리는원본과같고원본JPEG를보존했다.
