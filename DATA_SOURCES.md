# 데이터 출처·다운로드 용량 — 수신 전

확인일: 2026-11-08 KST · 수행자 Codex. 데이터 구성의 정본은 [HANDOFF_home_pc.md](HANDOFF_home_pc.md)이다.

**데이터 파일은 아직 받지 않았다.** 공개 페이지·Git tree·Git LFS 포인터 텍스트만 확인했다. 이미지/상자 수는 공개 설명과 실제 전수 감사 결과를 구분한다. GB는 십진(1 GB = 1,000,000,000 bytes)이다.

## 1. LVIS Fruits-And-Vegetables subset

- 출처: [작성자 저장소](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset).
- 공개 설명: train 6,721장 + val 1,500장 = 8,221장, 별도 수동 test 180장, 63개 클래스 항목. YOLO 상자 형식.
- 사용 계획: COCO 기존 5종과 추가 과채류의 라벨 보충. 아직 클래스별 표본 수·라벨 품질을 감사하지 않았다.
- 라이선스: [저장소 MIT](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset/blob/main/LICENSE). 원천 LVIS/COCO 이미지별 권리가 전부 MIT인지는 **확인 못함**.

실제 ZIP 대신 Git LFS 포인터의 `size` 값을 읽었다. recursive tree는 `truncated=false`를 확인했다.

| 파일 | 전송 대상 파일 크기(bytes) |
|---|---:|
| [images/train/train.zip](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset/blob/main/LVIS_Fruits_And_Vegetables/images/train/train.zip) | 1,128,401,069 |
| [images/val/val.zip](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset/blob/main/LVIS_Fruits_And_Vegetables/images/val/val.zip) | 256,484,348 |
| [labels/train/train.zip](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset/blob/main/LVIS_Fruits_And_Vegetables/labels/train/train.zip) | 3,688,980 |
| [labels/val/val.zip](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset/blob/main/LVIS_Fruits_And_Vegetables/labels/val/val.zip) | 774,945 |
| **ZIP 4개 합계** | **1,389,349,342 ≈ 1.389 GB** |
| 별도 test JPEG 180개(tree 합계) | 45,718,892 |
| 별도 test TXT 180개(tree 합계) | 208,137 |
| data.yaml | 1,586 |
| **위 항목 전체 합계** | **1,435,277,957 ≈ 1.435 GB** |

HTTP 오버헤드·별도 라이선스 문서 전송량은 합계에서 제외했다. 압축 해제 후 용량과 실제 LFS 수신 성공/접근 권한은 **확인 못함**이다. Git tree의 ZIP blob 크기 132~135 bytes는 포인터 크기여서 실제 데이터 용량으로 쓰면 안 된다. 불필요한 발표 PDF·노트북·타 모델 가중치를 받는 전체 저장소 clone은 계획에 넣지 않았다.

작성자가 연결한 [Kaggle](https://www.kaggle.com/datasets/henningheyen/lvis-fruits-and-vegetables-dataset)은 이 PC의 공개 페이지/API/HEAD 요청에서 404였다. 로그인으로 우회하지 않았다.

주의: 작성자는 `Tomato`/`tomato`, `Strawberry`/`strawberry` 중복과 일부 잘못 연결된 사진을 인정한다. 이름만 병합하지 말고 이미지·상자를 감사한다. LVIS는 COCO에서 파생되므로 기본 COCO 사전학습 모델과 평가 이미지의 겹침 가능성도 확인해야 한다. 실제 겹침 목록은 아직 **확인 못함**이다.

## 2. aicook 원본 v1

- 출처: [Karel Cornelis / aicook v1](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1).
- 공개 설명: **516장**, train 362 / valid 103 / test 51, 30종 상자 라벨. 원본 v1에 증강 없음. v2~v4 증강본을 원본과 합쳐 재분할하지 않는다.
- 라이선스 표시: MIT. 사용 계획은 실제 냉장고 시점 보충이며 실제 클래스별 수·누락/오라벨/유사 장면 누출은 미감사다.
- [YOLOv8 다운로드 페이지](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1/download/yolov8): 이 PC 공개 요청에서 **HTTP 403**, 웹 도구도 fetch 실패.
- **ZIP 크기·압축 해제 후 크기·로그인 없이 실제 수신 가능한지: 확인 못함.** 403만으로 로그인 필수라고 단정하지 않는다.
- 현재 보류. 로그인이 필요하면 사용자가 직접 받도록 요청하며 API 키·토큰을 입력하거나 만들지 않는다.

## 3. Bangladesh Vegetable Detection v1

- 출처: [Mendeley Data v1 / DOI 10.17632/gnc4s3z2mf.1](https://data.mendeley.com/datasets/gnc4s3z2mf/1).
- 공개 설명: **3,534장**, 22종, Pascal VOC 상자, 노점/시장 배경. 라이선스 **CC BY 4.0**.
- 사용 계획: 추가 채소 보충. 받은 후 실제 VOC 클래스명·좌표를 읽어 최종 ID로 변환한다. 원저자/DOI/라이선스와 변환·병합 사실을 표기한다.
- 공개 페이지의 파일 목록은 loading/빈 배열이었고 공개 메타데이터 조회에서도 파일 크기를 확보하지 못했다.
- **다운로드 크기·압축 해제 후 크기·실제 로그인 필요 여부: 확인 못함.**
- [v3](https://data.mendeley.com/datasets/gnc4s3z2mf/3)가 존재하지만 승인된 v1을 임의로 교체하지 않았다. 버전별 파일 동일성은 확인 못함이다.

## 다음 단계와 보존 원칙

현재는 사용자에게 용량을 보고한 뒤 다운로드 진행 답변을 기다리는 상태다. 이번 Git 업로드 요청은 문서 저장에 해당한다.

수신이 허용되면 출처별 원본을 보존하고 해시/파일 목록을 남긴 뒤 사본에서 감사·변환·병합한다. 실제 클래스별 이미지/상자 수, 해상도, 표본 라벨, 중복/장면 누출을 확인한 후 분할을 정한다. test는 모델 선택에 쓰지 않고 증강은 train에만 적용한다. 별도 calib는 중복 복제로 수를 채우지 않는다. 모델/데이터/압축 파일은 Git에 커밋하지 않는다.

현재 원본 수신 경로, 병합 `data.yaml`, 실제 클래스별 집계, 학습/eval/calib 파일은 아직 생성하지 않았다.
