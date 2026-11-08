# 공개 데이터 확보·감사 기록

확인일: 2026-11-08 KST · 수행자 Codex · 정본 클래스/역할: [HANDOFF_home_pc.md](HANDOFF_home_pc.md).

## 실제 확보한 원본

| 출처 | 형식·원본 이미지 | 수신 용량 | 라이선스 표시·사용 |
|---|---|---:|---|
| [LVIS Fruits-And-Vegetables subset](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset) | YOLO 상자, train 6,721 + val 1,500 + 별도 test 180 = **8,401장** | 이미지/라벨/YAML 1,435,277,957 bytes, 출처 문서까지 **1,435,285,954 bytes** | 저장소 MIT. 원천 LVIS/COCO 이미지별 권리는 전부 MIT로 확인한 것이 아님. 과채류 14종 공급 |
| [Bangladesh v1](https://data.mendeley.com/datasets/gnc4s3z2mf/1) | VOC, JPEG **3,534장** + XML **3,534개** | **227,353,483 bytes** | CC BY 4.0. 채소 및 양배추 보충 |
| [aicook 원본 v1](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) | 공개 설명 516장, train362/valid103/test51 | 크기 **확인 못함**, 수신 없음 | MIT 표시. 공개 다운로드 페이지 HTTP403으로 이번 학습에서 제외 |

공개 URL로 로그인 없이 LVIS/Bangladesh를 받았다. 계정·새 로그인·키/토큰 입력은 하지 않았다. Bangladesh의 첫 GET은 403이었으나 통상 User-Agent를 넣은 공개 요청으로 HTTP200 수신했다. 헤더 조회만 성공한 것을 다운로드 성공으로 보고하지 않았으며 실제 수신 길이와 ZIP 내용을 검증했다. 다른 버전으로 교체하지 않았다.

- LVIS 원본: `C:/fridge_project/raw/lvis_subset/`. ZIP 4개는 LFS 포인터의 SHA256과 실제 파일 SHA256 일치 확인. `__MACOSX` 리소스는 해제 대상에서 제외. ZIP 해제 파일 크기 합계는 약 1.398 GB이며 원본 ZIP은 보존했다.
- Bangladesh 원본: `C:/fridge_project/raw/bangladesh_v1/bangladesh_v1.zip`. 공개 수신 경로: https://data.mendeley.com/public-api/zip/gnc4s3z2mf/download/1 . SHA256 `3d284d45d513cc77148288f072c05213d06e8c3a41ced5db528e98ddc58d3ef5`.
- 이미지/라벨/파일 해시 목록 및 수신 기록: `C:/fridge_project/metadata/lvis_downloads.json`, `bangladesh_download.json`. 전체 원본·사본·환경의 현재 디스크 점유는 개별 ZIP 전송 용량과 다르다.

## 감사·정제에서 확인한 내용

- LVIS 전체 63개 원본 ID와 Bangladesh의 실제 XML 이름을 읽어 HANDOFF 15종에 매핑했다. 원본 클래스 목록은 [research_notes.md 2.3](research_notes.md)에 보존했다. LVIS 대문자 `Strawberry`/`Tomato`(원본 ID30/35)가 섞인 **22장**은 이름만 합치지 않고 격리했다. 원본 삭제 없음.
- 클래스별 임의 표본 4개씩 **60개 상자 crop**를 3개 연락판으로 눈 검사했다. 전수 라벨 시각 검사는 하지 않았다. LVIS에는 날것뿐 아니라 조리/절단/작은/가린 물체도 많아 냉장고 실제 시점과 차이가 있다.
- Bangladesh `Lemon` 표본은 녹색 감귤류여서 레몬/라임의 의미 일치가 불명확했다. 해당 **6,023개 상자 매핑을 제외**, 레몬은 LVIS만 사용한다. 식물 종을 사진만으로 확정한 것이 아니다.
- Bangladesh VOC를 1-based 경계로 해석해 0-based 좌표 및 YOLO 정규화 좌표로 변환하고, 경계 밖 값을 이미지 안으로 제한했다. 경계 보정 대상 **11,317개 상자**(선택 외 클래스 포함). 원본 XML 보존. 퇴화/형식 오류는 별도 감사 대상으로 검사했다.
- 원본 LVIS YAML은 val과 test가 모두 `images/test`를 가리켜 그대로 쓰지 않았다. Bangladesh의 원본 무작위 train/valid/test에는 같은 10개 영상의 프레임이 섞여 있어 영상 단위로 다시 묶었다.
- 격리 후 **11,913장**을 해시·해상도·형식 검사했다. 완전 동일 SHA256 중복 그룹은 **0개**. pHash 해밍거리 ≤4, 종횡비 차이 제한으로 **772개 근접 쌍**을 연결하고, 영상 ID·수동 test의 원본 식별자를 함께 이용해 분할 그룹을 만들었다. 유사 장면 전부를 찾았다고 보장하지 않는다.
- LVIS 원래 val 장면은 학습에 넣지 않고 val/test로 나눴으며 원래 수동 test는 test로만 보냈다. 근접 그룹이 원본 분할을 가로지르면 같은 분할로 보냈다. Bangladesh는 영상 그룹 단위로 train/val/test/calib를 정했다. 분할 선택에는 모델 성능을 쓰지 않았다.
- 그룹/해시 단위 train/val/test/calib 겹침 없음 확인. SHA256/JSON manifest는 `metadata/split_manifest.json`, `dataset_summary.json`에 보존한다. pHash 임계값과 원본 식별자 기준 밖의 같은 시장/촬영 장소 누출 가능성은 남는다.

## 최종 사본과 분할

| 분할 | 이미지 | LVIS | Bangladesh | 분할 그룹 |
|---|---:|---:|---:|---:|
| train | 7,208 | 5,244 | 1,964 | 5,248 |
| val | 1,410 | 880 | 530 | 880 |
| test | 1,273 | 725 | 548 | 613 |
| calib | 1,024 | 712 | 312 | 713 |

모든 선택 클래스는 train 상자 50개 이상이고 val/test/calib에도 정답 예제가 있어 15종을 유지했다. 클래스별 정확한 이미지/상자 수는 RESULTS.md에 기록한다. 각 일반 분할에 타깃 없는 음성 이미지 최대100장을 포함했다. train/val/test는 `C:/fridge_project/datasets/fridge15/`, 최종 YAML은 그 아래 `data.yaml`이다. 원본과 분리된 물리 사본이며 새 ID를 라벨 TXT 숫자까지 적용했다.

캘리브레이션은 `C:/fridge_project/calib/`의 **1,024개 실제 JPEG**이며 학습/검증/test와 별도로 남겼다. 713개 분할 그룹이므로 1,024개의 독립 촬영 장면이라는 뜻은 아니다. 특히 312장은 한 Bangladesh 영상에서 나온 프레임이다. 동일 사진 복제로 숫자를 늘리지 않았지만 실제 냉장고 대표성과 다양성은 제한된다. HAILO8L 양자화 정확도는 아직 확인 못함이다.

증강은 Ultralytics의 train 처리에만 적용한다. test는 모델 선택/튜닝에 사용하지 않는다. LVIS가 COCO 이미지에서 파생되어 사전학습과 평가 이미지 겹침 가능성이 있으며 해당 원본 학습 목록 대조는 미수행이다.

## aicook을 사용자가 직접 받는 방법

[원본 v1 페이지](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) → Download → YOLOv8 → ZIP. 로그인이 필요하면 사용자가 직접 수행한다. **v1 original-images 516장**인지 확인하고 `C:/fridge_project/incoming/aicook_v1/`에 ZIP 원본을 보관한다. 받더라도 현재 학습에 중간 투입하거나 고정 test를 재분할하지 않고 후속 감사 대상으로 둔다. 에이전트는 로그인·키 입력을 하지 않는다.

## 재현 자료의 로컬 위치

`C:/fridge_project/scripts/prepare_downloads.py`, `audit_data.py`, `split_data.py`, `train_pipeline.py`, `evaluate_models.py` 및 `metadata/`에 실제 절차·분할 manifest·환경 목록을 보존한다. 이 스크립트/원본/모델/가상환경은 Git에 올리지 않고 작은 요약 문서만 저장한다.
