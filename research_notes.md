# 냉장고 식재료 인식 프로젝트 자료조사

조사일: **2026-11-08, 한국 시간** · 작성: Codex · 상태: **자료조사·명령 초안, 실행 검증 전**

이 문서는 Raspberry Pi 5 8GB + **HAILO8L(사용자 정정)** + IMX708을 사용하는 대학 NPU 과제의 파이 B 담당 범위를 다룬다. 파이 A는 팀원이 얼굴 인식과 사용자 정보를 담당한다. 학습은 집 Windows/RTX 5070, 변환은 기존 Ubuntu 22.04 VM의 DFC 3.33.0/Model Zoo 2.17.0, 추론은 파이 B에서 수행하는 사용자 설명을 기준으로 했다. 이전 MechaDog 장비 구성을 적용하지 않았다.

**수행 범위:** 공개 웹 문서·소스·메타데이터 열람과 이 문서 작성만 했다. 패키지 설치, 데이터셋·가중치·설치 파일 다운로드, 학습, 변환, 파이 접속, 계정 생성·로그인, 비밀번호·키·토큰 입력, 설정 변경, 외부 업로드는 하지 않았다. 아래 명령은 복사해 바로 실행하라는 뜻이 아니며, 다운로드·설치 단계는 용량과 범위를 확인하고 사용자 승인 후에만 실행해야 한다.

> **2026-11-08 사용자 정정·실행 승인:** 실제 파이 아키텍처는 **HAILO8L**, 컴파일 타깃은 `hailo8l`이다. 아래 HAILO8 공개 성능표는 과거 조사 참고값이며 HAILO8L 성능으로 읽으면 안 된다. 학습·ONNX 설정은 유지한다. Python 3.11 설치 없이 기존 Python 3.12의 별도 `.venv-fridge`에서 공개 데이터 다운로드·학습·평가·export 진행을 승인받았다. 최신 실제 상태는 STATE.md / ENV.md / DATA_SOURCES.md와 RESULTS.md(생성 후)를 본다. 아래 조사 시점의 ‘다운로드/학습 미승인’ 문구와 과거 후보 ID보다 최신 HANDOFF·사용자 지시가 우선한다.

## 1. 먼저 결정하기 위한 권장안

### 2026-11-08 사용자 후속 방향 — 사전학습 과채류 5종 활용

사용자는 YOLOv8이 현재 조건에 적합하다면 기존 과채류 5종의 인식 능력을 활용하고 나머지 식재료를 전이학습하는 방향을 요청했다. **현재 Hailo 수업 환경·제출 일정에서는 YOLOv8n 검출 사전학습 가중치에서 시작하는 안을 유지한다.** 모든 모델 중 최선이라는 실측 비교를 한 것은 아니다.

COCO 사전학습 YOLOv8의 해당 5종은 **바나나·사과·오렌지·브로콜리·당근**이다. [공식 COCO 클래스 목록](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/cfg/datasets/coco.yaml)

구현 방향은 **사전학습 가중치 → 기존 5종과 추가 식재료를 함께 포함한 데이터로 미세조정 → 하나의 최종 검출 모델 → Hailo-8L 변환**이다. 기존 시각 특징을 재활용하므로 처음부터 학습하지 않는다. 다만 새 클래스만 학습하면 원래 5종이 자동 보존되는 것은 아니다. 특히 문서의 고정 후보인 Ultralytics 8.3.161은 클래스 수 변경 시 모델 구성을 다시 만들고, 이름·형태가 호환되는 가중치를 옮긴다. 호환되지 않는 분류 출력 가중치까지 그대로 보존한다고 가정하면 안 된다. [해당 버전 모델 생성·가중치 로드](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/nn/tasks.py)

따라서 **기존 5종도 상자 라벨이 있는 학습·평가 예제를 포함**하고, 냉장고 상단 시점에서 학습 전후 성능을 따로 비교한다. 필요한 이미지 수·기존 성능 보존 여부는 아직 측정하지 않았다. 아래 3절과 YAML은 기존 5종+추가 10종의 **후보 초안**으로 갱신했다. 추가 10종의 최종 선택, 설치·다운로드·학습 실행은 아직 하지 않았다.

| 항목 | 권장안 | 이유와 조건 |
|---|---|---|
| 주 데이터 | **aicook 원본 v1, 516장** | 실제 냉장고 사진, 상자 라벨, MIT 표시. 증강된 3,050장을 독립 원본 수로 오해하지 않기. [원본 버전](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) |
| 보충 데이터 | **Vegetable Object Detection Dataset from Bangladesh v1, 3,534장** | 날것 채소 22종, 상자 라벨, CC BY 4.0. 단, 시장 사진이므로 냉장고 상단 시점과 다르다. [저자 공개 데이터](https://data.mendeley.com/datasets/gnc4s3z2mf/1) |
| 첫 모델 | **YOLOv8n detect, 640×640, batch 1 추론** | 사용자 1순위인 상자 검출을 먼저 끝내기 적절하다. n의 실제 식재료 성능이 부족할 때 동일 데이터로 s를 비교한다. Hailo-8용 n/s 공개 모델과 재학습 경로가 있다. [HAILO8 모델표](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/public_models/HAILO8/HAILO8_object_detection.rst) |
| 마스크 | **YOLOv8n-seg는 2단계 후보** | 원본 상자 라벨만으로는 마스크 지도학습을 할 수 없다. 마스크 라벨과 파이 CPU 후처리 검증이 추가된다. [재학습 문서](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/training/yolov8_seg/README.rst) |
| 클래스 수 | 아래 15종을 후보로 하되, 먼저 10종까지 완주 | 클래스별 실제 이미지·라벨 수는 다운로드 없이 확인하지 못했다. 숫자를 맞추려고 빈약한 클래스를 억지로 넣지 않는다. |
| 실제 냉장고 데이터 | 승인 후 상단 카메라 조건의 직접 촬영분으로 보완 | 위 공개 데이터만으로 국내 포장·위에서 본 모습·가림·조명 변화에 대한 성능을 보장할 수 없다. **조사에 근거한 제안**이며 촬영·수집은 미실행이다. |

**중요한 환경 차이:** RTX 5070의 PyTorch 학습 가능성과, DFC 3.33의 GPU 최적화 가능성은 별개다. Hailo v2.17 요구사항은 Pascal/Turing/Ampere 및 CUDA 12.5.1을 명시하며 Blackwell은 적혀 있지 않다. VM의 GPU 전달 여부와 DFC의 RTX 5070 지원은 **확인 못함**이다. 이 점이 변환 단계의 우선 확인 사항이다. [v2.17 요구사항](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/GETTING_STARTED.rst)

## 2. 데이터셋 비교

### 2.1 이미지 수·라벨·라이선스·적합성

이미지 수는 프로젝트 전체 업로드 수, 특정 버전 수, 증강 후 수를 구분했다. **품질 수치는 파일을 받지 않았으므로 직접 검사하지 않았다.**

| 후보 | 확인된 이미지 수 | 라벨 | 라이선스 표시 | 이번 과제 판단·근거 |
|---|---:|---|---|---|
| **aicook / Karel Cornelis** | 원본 v1 **516**: train 362/valid 103/test 51. v2~v4 **3,050** | 상자 검출, 30종 | MIT | **1순위.** 실제 냉장고 환경. 작은 원본 규모와 유사 장면 문제는 추가 검증 필요. [프로젝트](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d), [v1](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) |
| **FridgeFoodDetection** | **확인 못함** | 정확한 프로젝트·버전의 라벨 확인 못함 | **확인 못함** | 검색 색인에는 Afzals Workspace라는 소유자 단서가 있었으나 고유 상세 주소·버전 페이지를 검증하지 못했다. 라이선스 확인 전 추천에 포함하지 않는다. 공개 조사 대상: [Roboflow Universe](https://universe.roboflow.com/) |
| **refrigerator manager** | **확인 못함** | **확인 못함** | **확인 못함** | 정확한 이름·하이픈·밑줄 변형을 검색했지만 해당 Roboflow 프로젝트를 특정하지 못했다. 동명 앱·다른 냉장고 데이터셋의 수치를 가져오지 않았다. 공개 조사 대상: [Roboflow Universe](https://universe.roboflow.com/) |
| **FoodSeg103, 원저자판** | **7,118**: train 4,983/test 2,135 | **의미 분할** 픽셀 마스크, 식재료 103종 + 배경 | 공식 저장소 Apache-2.0 | 조리·접시 사진 중심. 같은 종류의 개체를 하나하나 구분하는 라벨은 아니다. YOLO instance-seg에 바로 대입 불가. [저자 저장소](https://github.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1), [논문](https://arxiv.org/abs/2105.05409) |
| **FoodInsSeg, 원저자판** | **7,118**, 같은 train/test 분할. **119,048**개 인스턴스 마스크 | COCO 형식 인스턴스 마스크와 bbox, 103종 | **CC BY-NC-SA 4.0**, 학술 연구 전용·영리 금지 안내 | 마스크 실험용 후보. FoodSeg103과 같은 원천 이미지이므로 서로 다른 독립 데이터로 합쳐 재분할하면 누출 위험. [저자 저장소](https://github.com/jamesjg/FoodInsSeg), [프로젝트](https://laura990501.github.io/FoodInsSeg_dataset/) |
| **Bangladesh Vegetable v1** | **3,534** | Pascal VOC 상자, 22종 | **CC BY 4.0** | **보충 1순위.** 날것 채소 위주. 노점/시장 배경·밀집 배치와 냉장고 환경 차이. [저자 공개본](https://data.mendeley.com/datasets/gnc4s3z2mf/1) |
| **LVIS Fruits-And-Vegetables Detection subset** | train 6,721 + val 1,500 = **8,221**. 별도 수동 test 180장 언급 | YOLO 상자, 클래스 항목 63개 | 저장소 MIT. **원천 이미지별 권리까지 MIT로 확인된 것은 아님** | 저자가 대소문자 Tomato/Strawberry 중복 클래스와 잘못 연결된 사진을 인정. 즉시 주 데이터로 쓰기보다 정제 후보. [작성자 README](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset), [LICENSE](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset/blob/main/LICENSE) |

FridgeFoodDetection와 refrigerator manager의 미확인은 “데이터셋이 존재하지 않는다”는 뜻이 아니다. 직접 상세 페이지를 검증하지 못했다는 뜻이다. Roboflow 검색 HTML 직접 열람에는 접근 제한이 있었고, 별도 브라우저 열람은 앱의 로컬 브라우저 사용 비활성화로 진행되지 않았다. 설정을 바꾸거나 로그인하여 우회하지 않았다. **두 후보의 상세 URL·전체 클래스·라이선스는 이번 조사에서 해결하지 못한 항목이다.**

### 2.2 다운로드 경로·로그인·파일 크기

| 데이터 | 나중에 받을 때의 방법 | 로그인 필요 여부 | 크기와 이번 확인 범위 |
|---|---|---|---|
| aicook | v1 페이지 → Download Dataset → **YOLOv8** ZIP 선택. 실제 라벨과 data.yaml을 함께 확인 | 공개 페이지는 로그인 없이 열람. ZIP 생성·수신까지 **로그인 없이 가능한지는 확인 못함** | ZIP/해제 크기 **확인 못함**. 다운로드 버튼 누르지 않음. [v1 형식 목록](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) |
| FridgeFoodDetection | 상세 프로젝트 주소·버전부터 확정 필요 | **확인 못함** | **확인 못함**. [공개 서비스](https://universe.roboflow.com/) |
| refrigerator manager | 상세 프로젝트 주소·버전부터 확정 필요 | **확인 못함** | **확인 못함**. [공개 서비스](https://universe.roboflow.com/) |
| FoodSeg103 | 원저자 README의 대학 서버 ZIP 링크. 공개된 압축 해제 암호가 필요하다고 안내됨 | README/다운로드 링크 열람은 공개. 실제 파일 수신 성공·서버의 현재 인증 요구는 **확인 못함** | 공식 ZIP 크기 확인 못함. 암호를 입력·기록하지 않음. [원저자 안내](https://github.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1) |
| FoodSeg103 HF 재배포 | EduardoPacheco/FoodSeg103의 Parquet 파일 | 공개 카드·파일 목록 열람 가능. 전체 수신은 미시험 | 카드의 download_size **1,254,703,923 bytes ≈ 1.25 GB**. 공식 ZIP과 다른 재포장본. [공개 카드](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103/blob/main/README.md) |
| FoodInsSeg | 원저자 README의 Google Drive/Baidu 경로, COCO Train.json/Test.json | 실제 저장소 파일 권한·다운로드 로그인 요구는 **확인 못함** | 이미지+라벨 전체 크기 확인 못함. 파일 수신 없음. [원저자 안내](https://github.com/jamesjg/FoodInsSeg) |
| Bangladesh Vegetable | Mendeley Data v1의 Download All, 또는 저자가 연결한 Roboflow 프로젝트에서 버전 확인 | 공개 설명은 로그인 불필요. 실제 ZIP 수신 시 인증 필요 여부 **확인 못함** | 전체 파일 크기 **확인 못함**. [Mendeley](https://data.mendeley.com/datasets/gnc4s3z2mf/1), [연결된 Roboflow](https://universe.roboflow.com/datascience-im8u4/vegetable-detection-54swy) |
| LVIS subset | 작성자 GitHub의 LVIS_Fruits_And_Vegetables 폴더 또는 연결된 Kaggle/HUB | GitHub 페이지 공개. Kaggle/HUB 실제 다운로드 로그인·전체 파일 수신은 **확인 못함** | 전체 크기 확인 못함. 원천 권리 확인도 남음. [작성자 경로](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset) |

Roboflow의 공식 ZIP 절차는 Dataset → Download Dataset → Download dataset → Continue → 형식 → ZIP이다. API 코드 예제는 키를 요구할 수 있으나 이번 프로젝트의 **온디바이스 추론에 Roboflow 클라우드 API는 필요하지 않다.** 공개 페이지 열람 가능과 다운로드의 무로그인 가능을 동일하게 단정하지 않았다. [공식 다운로드 안내](https://docs.roboflow.com/datasets/universe/universe/download-a-universe-dataset)

### 2.3 전체 클래스 목록

표기는 원문의 영문 철자를 유지했다. 이 목록의 순서가 곧 이번 프로젝트의 학습 ID는 아니다. 병합 시 선택한 15종을 **0~14로 새로 매핑**해야 한다.

**aicook — 30종 전체.** [소유자 공개 목록](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d)

apple, banana, tomato, carrot, chicken, potato, milk, bread, onion, cheese, corn, shrimp, butter, chocolate, beef, sugar, lime, blueberries, chicken_breast, eggs, flour, goat_cheese, green_beans, ground_beef, ham, heavy_cream, mushrooms, spinach, strawberries, sweet_potato.

**FridgeFoodDetection / refrigerator manager:** 전체 클래스 **확인 못함**. 유사 프로젝트나 검색 카드의 일부 단어를 전체 목록으로 대체하지 않았다. 상세 주소 확인 전 사용 보류. [공개 서비스](https://universe.roboflow.com/)

**Bangladesh Vegetable — 22종 전체.** Mendeley 저자가 연결한 Roboflow의 표기다. [전체 목록](https://universe.roboflow.com/datascience-im8u4/vegetable-detection-54swy)

Tomato, Lemon, Potato, Cucumber, Cauliflower, Cabbage, Eggplant, Pumpkin, Beetroot, Bitter Gourd, Bottle gourd, Capsicum, Carrots, Coriander leaves, Green Banana, Green Beans, Green Chilli, Green Papaya, Radish, Snake gourd, Spring Onion, Turnip.

**FoodSeg103 — 식품 103종 전체 + 배경.** 저자 계열 FoodSAM 공개 매핑 파일과 HF 카드의 목록을 대조했다. 공식 README의 “104” 표현은 배경을 포함한 매핑과 구분해서 읽는다. [공개 매핑 파일](https://github.com/jamesjg/FoodSAM/blob/main/FoodSAM/FoodSAM_tools/category_id_files/foodseg103_category_id.txt), [재배포 카드](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103/blob/main/README.md)

| 원래 ID | 클래스 이름 |
|---|---|
| 0 | background |
| 1~16 | candy; egg tart; french fries; chocolate; biscuit; popcorn; pudding; ice cream; cheese butter; cake; wine; milkshake; coffee; juice; milk; tea |
| 17~32 | almond; red beans; cashew; dried cranberries; soy; walnut; peanut; egg; apple; date; apricot; avocado; banana; strawberry; cherry; blueberry |
| 33~48 | raspberry; mango; olives; peach; lemon; pear; fig; pineapple; grape; kiwi; melon; orange; watermelon; steak; pork; chicken duck |
| 49~64 | sausage; fried meat; lamb; sauce; crab; fish; shellfish; shrimp; soup; bread; corn; hamburg; pizza; hanamaki baozi; wonton dumplings; pasta |
| 65~80 | noodles; rice; pie; tofu; eggplant; potato; garlic; cauliflower; tomato; kelp; seaweed; spring onion; rape; ginger; okra; lettuce |
| 81~96 | pumpkin; cucumber; white radish; carrot; asparagus; bamboo shoots; broccoli; celery stick; cilantro mint; snow peas; cabbage; bean sprouts; onion; pepper; green beans; French beans |
| 97~103 | king oyster mushroom; shiitake; enoki mushroom; oyster mushroom; white button mushroom; salad; other ingredients |

**FoodInsSeg — 103종:** FoodSeg103에 기반한 같은 식재료 분류 체계다. 위 **1~103의 클래스명 목록**을 참고할 수 있다. 다만 원본 Train.json/Test.json은 받지 않았으므로 **FoodInsSeg 원본 categories의 실제 ID·순서와 목록의 일대일 일치까지는 확인 못함**이다. 변환 시 JSON의 categories를 직접 읽어야 하며 FoodSeg103의 숫자를 복사하면 안 된다. [원저자 설명·COCO 구조](https://github.com/jamesjg/FoodInsSeg)

**추가 후보 LVIS subset — 63항목 전체.** `/`는 작성자 파일에 담긴 같은 항목의 별칭이다. `Strawberry`/`strawberry`, `Tomato`/`tomato`는 원본에서 별도 항목이다. [작성자 전체 매핑](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset/blob/main/fruits_vegetables_LVIS_dict.json)

almond; apple; apricot; artichoke; asparagus; avocado; banana; bean curd/tofu; bell pepper/capsicum; blackberry; blueberry; broccoli; brussels sprouts; cantaloup/cantaloupe; carrot; cauliflower; cayenne/cayenne spice/cayenne pepper/cayenne pepper spice/red pepper/red pepper; celery; cherry; chickpea/garbanzo; chili/chili vegetable/chili pepper/chili pepper vegetable/chilli/chilli vegetable/chilly/chilly; clementine; coconut/cocoanut; edible corn/corn/maize; cucumber/cuke; date/date fruit; eggplant/aubergine; fig/fig fruit; garlic/ail; ginger/gingerroot; Strawberry; gourd; grape; green bean; green onion/spring onion/scallion; Tomato; kiwi fruit; lemon; lettuce; lime; mandarin orange; melon; mushroom; onion; orange/orange fruit; papaya; pea/pea food; peach; pear; persimmon; pickle; pineapple; potato; prune; pumpkin; radish/daikon; raspberry; strawberry; sweet potato; tomato; turnip; watermelon; zucchini/courgette.

### 2.4 품질 문제: 확인된 사실과 미검사 구분

| 데이터 | 공개 근거로 확인한 내용 | 실제 사용할 때 해야 할 검사 — 아직 미실행 |
|---|---|---|
| aicook | v4의 train 2,896장은 **362×8**, valid 103/test 51. 증강은 회전·노출·블러·노이즈·cutout. v4 페이지는 640 stretch, 소개 본문은 416으로 설명하여 불일치 | 원본 v1 우선. 실제 해상도·라벨·연속 장면 중복 검사. 같은 냉장고의 비슷한 장면이 train/test에 섞였는지 확인. [v4](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/4) |
| aicook 라벨 | 제작 과정에 Label Assist 사용이 언급됨. **오류율을 뜻하지 않음** | 상자 누락·잘못된 클래스·포장만 보고 붙인 라벨을 표본 확인. [제작팀 사례](https://blog.roboflow.com/smart-fridge/) |
| FridgeFoodDetection / refrigerator manager | 파일·버전·라이선스·전체 목록 검증 못함 | 원본/증강 수, 중복률, 라벨 오류 모두 **확인 못함**. 검증 전 추천하지 않음. [조사 대상 서비스](https://universe.roboflow.com/) |
| FoodSeg103 | Recipe1M 음식 사진. 분류별 불균형·복잡한 맥락·조리 형태 차이를 논문이 다룸 | 잘게 썬 재료와 날것 전체가 같은 학습 목표인지 검사. 의미 마스크의 연결 영역을 곧바로 개체 정답으로 간주하지 않기. [원논문](https://arxiv.org/abs/2105.05409) |
| FoodInsSeg | SAM 기반 도구와 수동 라벨링 과정 소개. FoodSeg103과 같은 이미지 기반 | 마스크 분리·합쳐짐·경계 오류 표본 검사. “SAM 보조”를 “전부 자동 오라벨”로 단정할 근거는 없음. [저자 설명](https://laura990501.github.io/FoodInsSeg_dataset/) |
| FoodInsSeg 재배포 | KidAd판 7,070장·CC BY 4.0 표시가 **원저자판 7,118장·CC BY-NC-SA 4.0**과 다름 | 재배포 페이지 표시를 더 넓은 사용 허가로 간주하지 않기. 원본 우선, 누락 48장의 이유 확인 못함. [재배포판](https://universe.roboflow.com/kidad/foodinsseg/dataset/3), [원저자판](https://github.com/jamesjg/FoodInsSeg) |
| Bangladesh | 저자본 3,534장과 연결된 Roboflow의 현재 선택 모델 버전 736장은 범위가 다름 | 3,534장 전체가 어느 버전에 있는지 확인. 원본 VOC↔YOLO 좌표와 클래스 매핑 검증. 중복·증강·오류율은 확인 못함. [저자본](https://data.mendeley.com/datasets/gnc4s3z2mf/1), [Roboflow](https://universe.roboflow.com/datascience-im8u4/vegetable-detection-54swy) |
| LVIS subset | 저자가 두 대소문자 중복 클래스의 일부 사진이 해당 식품을 포함하지 않는다고 기재 | 이름만 합치지 말고 해당 이미지·상자 재검토. 클래스 불균형 확인. [저자 README의 Future Steps](https://github.com/henningheyen/Fruits-And-Vegetables-Detection-Dataset#future-steps) |

**권장 검사 방법(제안):** 다운로드 승인을 받은 뒤 클래스별 임의 표본을 눈으로 검토하고, 원본 이미지 기준 해시/유사 이미지 검사, 촬영 장면 단위 train/val/test 분리, 잘못된 클래스와 누락 상자 확인을 먼저 한다. 증강은 train에만 적용한다. 원본+증강본을 합친 뒤 무작위 재분할하지 않는다. 실제 중복률·오류율은 지금 **확인 못함**이다.

## 3. 권장 식재료 15종

아래는 **인식하기 쉬울 것이라는 설계상 판단**이지, 해당 데이터로 학습해 측정한 결과가 아니다. 자료의 원래 클래스 존재는 [aicook](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d)과 [Bangladesh 연결 목록](https://universe.roboflow.com/datascience-im8u4/vegetable-detection-54swy), 기존 5종은 [COCO 공식 클래스](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/cfg/datasets/coco.yaml)에서 확인했다. 사용자 후속 방향에 맞춰 바나나·오렌지·브로콜리를 후보에 포함했고, 이전 초안의 콜리플라워·옥수수·대파는 대체 후보로 남긴다.

| 새 ID | 클래스/한글 | 공개 데이터의 대응 | 추천 이유 | 범위·어려움 |
|---:|---|---|---|---|
| 0 | apple / 사과 | **COCO 기존**, aicook apple | 기존 사전학습 활용, 둥근 외형·껍질 | 국내 품종·색 다양성, 위에서 본 토마토와 혼동 |
| 1 | banana / 바나나 | **COCO 기존**, aicook banana | 기존 사전학습 활용, 굽은 길쭉한 형태 | 익음·낱개/송이 차이. 냉장 시연 여부는 팀 결정 |
| 2 | carrot / 당근 | aicook carrot, BD Carrots | 길쭉한 형태와 주황색 | 잘린 조각은 첫 범위에서 제외 권장 |
| 3 | cucumber / 오이 | BD Cucumber | 긴 초록 표면, 냉장 채소 | 국내 긴 오이와 데이터 품종 차이 |
| 4 | eggplant / 가지 | BD Eggplant | 자주색과 긴 형태 | 둥근 가지·가려진 꼭지 |
| 5 | broccoli / 브로콜리 | **COCO 기존**, FoodSeg103에도 클래스 존재 | 기존 사전학습 활용, 초록 꽃송이 형태 | 기존 5종 유지 학습용 상자 라벨 확보 필요. 조리 마스크 자료를 날것 상자 정답으로 대체하지 않기 |
| 6 | cabbage / 양배추 | BD Cabbage | 큰 둥근 잎 덩어리 | 반 통·잘린 단면은 별도 촬영 필요 |
| 7 | bell_pepper / 파프리카·피망 | BD Capsicum | 굴곡진 윤곽과 꼭지 | 색상은 같은 클래스로 묶되 학습에 골고루 포함 |
| 8 | lemon / 레몬 | BD Lemon | 노란 타원형, 표면 질감 | lime과 자동 합치지 않기. BD Lemon 실물 종류 표본 확인 필요 |
| 9 | strawberry / 딸기 | aicook strawberries | 씨·빨간 표면·꽃받침 | 투명 상자 뚜껑 반사, 여러 개가 붙어 보임 |
| 10 | mushroom / 버섯 | aicook mushrooms | 냉장 재료, 갓·줄기 특징 | 시작은 양송이처럼 한 형태로 제한할지 검토. 원본에 어떤 버섯이 있는지는 미검사 |
| 11 | egg / 껍데기 달걀 | aicook eggs | 타원형과 껍데기, 알레르기 시연 의미 | 달걀 자체/계란판을 같은 라벨로 섞지 않기 |
| 12 | milk / 우유 포장 | aicook milk | 흔한 냉장품, 우유 알레르기 시연 의미 | **내용물 대신 포장을 인식**. 상단은 뚜껑만 보여 주스와 혼동 가능. 국내 포장 추가 필요 |
| 13 | orange / 오렌지 | **COCO 기존**, FoodSeg103에도 클래스 존재 | 기존 사전학습 활용, 주황 껍질 | 유지 학습용 상자 라벨 확보 필요. 귤과 같은 클래스로 볼지는 미정 |
| 14 | tomato / 토마토 | aicook tomato, BD Tomato | 색·꼭지 특징, 실제 활용도 | 방울/큰 토마토 모두 포함할지 정의 |

**먼저 완주할 10종 제안(후속 방향 반영):** 기존 사과·바나나·오렌지·브로콜리·당근 + 추가 토마토·오이·파프리카·달걀·우유. 15종이면 표의 나머지 5종도 후보로 검토한다. **전체 구성은 확정 전**이다. aicook/BD는 추가 식재료의 공급원으로 활용하되, 기존 5종의 유지 학습·평가 예제도 필요하다. 특히 오렌지·브로콜리는 이 추천 두 데이터에 없어 직접 촬영분 등 상자 라벨 확보가 필요하다. COCO 전체를 받을 필요가 확정된 것은 아니며 아무 자료도 다운로드하지 않았다.

처음부터 생고기·생선·치즈를 주요 클래스로 권하지 않은 이유는 포장·절단·종류에 따른 외형 차이와 가림 때문이다. 감자·통양파는 인식 가능성만 보고 “냉장고 대표 식품”으로 넣지 않았다. **이 제외 판단은 과제 범위 제안이며 성능 측정 결과가 아니다.**

## 4. Hailo-8 모델 비교

### 4.1 Model Zoo v2.17 공개 수치

모두 입력 **640×640×3**, COCO 사전학습 모델, **HAILO8 표**의 값이다. 표의 `float`는 COCO mAP 수치이며 단순 정답률이 아니다. 검출 mAP와 마스크 mAP는 다른 평가라서 서로 직접 우열을 비교하지 않는다. `하락`은 Hardware Degradation 열, `차감값`은 공개 float에서 하락을 뺀 **계산값**이다.

| Model Zoo 이름 | 작업 | float mAP | 공개 하락(점) | 차감값(계산) | FPS batch=1 | FPS batch=8 |
|---|---|---:|---:|---:|---:|---:|
| yolov8n | 상자 검출 | 37.0 | 0.6 | 36.4 | **1,036** | 1,036 |
| yolov8s | 상자 검출 | 44.6 | 0.8 | 43.8 | **491** | 491 |
| yolov8n_seg | 인스턴스 마스크 | 30.3 | 0.6 | 29.7 | **528** | 528 |
| yolov8s_seg | 인스턴스 마스크 | 36.6 | 0.3 | 36.3 | **107** | 202 |

출처: [HAILO8 검출표](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/public_models/HAILO8/HAILO8_object_detection.rst), [HAILO8 인스턴스 분할표](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/public_models/HAILO8/HAILO8_instance_segmentation.rst). 표에는 DFC 3.33.0 컴파일임이 명시되어 있다.

**이 FPS가 파이 5의 카메라 화면 FPS는 아니다.** 촬영·색변환·전처리·PCIe 전송·후처리·마스크 그리기·화면 표시·사용자 정보 수신을 합친 실제 속도는 별도로 측정해야 한다. `hailortcli`의 성능 측정과 실제 카메라 파이프라인을 구분한다. [공식 벤치마크 방법](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/BENCHMARKS.rst)

### 4.2 파이 5·공식 예제·커뮤니티 사례

| 근거 | 확인한 내용 | 이번 과제에 주는 의미 |
|---|---|---|
| [hailo-rpi5-examples 기본 파이프라인](https://github.com/hailo-ai/hailo-rpi5-examples/blob/main/doc/basic-pipelines.md) | H8/H8L의 검출·분할 예제. 검출 기본 모델은 H8L에서 v8s, H8에서 v8m. HailoRT NMS 형식 모델을 사용하는 경로 소개 | n/s 커스텀 HEF를 넣을 때 출력·클래스 파일이 같은 형식인지 확인. 기본 예제가 반드시 n을 사용한다는 뜻은 아님 |
| [동 저장소 README](https://github.com/hailo-ai/hailo-rpi5-examples) | 현재 Outdated 안내와 hailo-apps 후속 저장소 링크 | 수업의 기존 동작 버전을 우선 확인. 최신 main으로 무조건 교체하거나 설치하지 않기 |
| [공식 standalone instance-seg 예제](https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/python/standalone_apps/instance_segmentation/README.md) | Hailo-8에서 HailoRT 4.23.0, YOLOv8 seg 지원. 호스트 후처리 v8s_seg 예시 수치가 camera 약 5 FPS/video 약 3 FPS | 모델표 107 FPS와 애플리케이션 체감 속도 차이를 보여줌. **해당 README에 정확한 Pi 5/IMX708 시험 조건이 모두 명시된 것은 아니므로 내 파이의 예측값으로 사용하지 않음** |
| [Pi 5 Hailo-8 성능 토론](https://community.hailo.ai/t/the-performance-on-the-raspberry-pi-5-with-the-hailo-8-chip-seems-not-good-as-he-official-results/17473) | 게시자가 전후처리 없는 C++ 경로에서 v8n 약 144/v8s 약 105 FPS 보고. 응답자는 HEF의 performance 버전 URL·컨텍스트·Pi의 PCIe 차이를 지적 | **타인 보고**, 현재 4.23/커스텀 식재료 모델 결과가 아님. 공식 표 대비 격차가 있다고 곧바로 하드웨어 고장으로 단정하지 않기 |
| [YOLOv8s 성능 토론](https://community.hailo.ai/t/yolov8s-performance-results/18146) | CLI는 임의 입력을 보내 성능 측정한다는 설명. 단일/여러 컨텍스트와 batch 영향 설명 | CLI FPS, 카메라 입력 FPS, 최종 표시 FPS를 각각 기록할 것 |

기존 분할 예제의 [callback 코드](https://github.com/hailo-ai/hailo-rpi5-examples/blob/main/basic_pipelines/instance_segmentation.py)에는 `frame_skip = 2`와 callback 조기 반환이 있다. 이것은 코드에 보이는 처리 경로 설명이며 NPU 추론 자체가 절반만 수행된다고 입증한 것은 아니다. 사용자 원칙상 이 동작을 성능 개선안으로 임의 도입하지 않는다.

**모델 추천 결론:** v8n 검출로 데이터→HEF→실물 카메라→기한 표시까지 먼저 검증한다. 같은 테스트셋에서 작거나 가린 식재료의 재현율이 부족하면 v8s를 비교한다. 마스크는 개체 경계를 줄 뿐, 용기 내부·보이지 않는 재료·신선도를 알아내 주지는 않는다.

## 5. 버전 호환과 변환 설정

### 5.1 확인된 것 / 확인되지 않은 것

| 항목 | 확인 결과 | 근거 |
|---|---|---|
| Model Zoo 2.17 ↔ DFC 3.33.0 ↔ HailoRT 4.23.0 | **공식 변경 이력과 README가 일치** | [CHANGELOG v2.17](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/CHANGELOG.rst), [README](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/README.rst) |
| AI SW Suite 2025-10의 정확한 배포 패키지 구성 | 위 버전 조합은 확인. **2025-10 배포본 자체·VM 내부 설치 상태는 확인 못함** | 사용자 보고와 위 공개 문서만 대조, VM 접속 안 함 |
| 컴파일 OS | Ubuntu 22.04 64비트가 v2.17 공개 요구사항에 있음 | [GETTING_STARTED](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/GETTING_STARTED.rst) |
| 타깃 | 사용자가 확인한 실제 장치 HAILO8L에 맞춰 `--hw-arch hailo8l` | [v2.17 CLI 정의](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/base_parsers.py) |
| Hailo-8L 수업 명령 재사용 | `hailo8l`과 HEF를 그대로 혼용하지 않기. 장치 확인 후 타깃별 컴파일 | 같은 CLI가 두 아키텍처를 별도 선택값으로 정의 |
| ONNX export 기준 | **opset 11, imgsz 640**를 v2.17 검출/분할 재학습 문서가 명시 | [detect](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/training/yolov8/README.rst), [seg](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/training/yolov8_seg/README.rst) |
| Hailo 공식 재학습 환경 | v2.17 Dockerfile은 `hailo-ai/ultralytics` fork 사용. 해당 fork는 8.0.55, requirements는 torch 2.0.0 등 오래된 버전을 고정 | [Dockerfile](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/training/yolov8/Dockerfile), [fork 버전](https://github.com/hailo-ai/ultralytics/blob/main/ultralytics/__init__.py), [requirements](https://github.com/hailo-ai/ultralytics/blob/main/requirements.txt) |
| RTX 5070에서 위 fork 환경을 그대로 설치 | **권하지 않음.** 그 torch/CUDA 설정은 아래 Blackwell 학습 기준과 다름 | Windows 학습과 기존 변환 VM의 환경을 분리. 실제 checkpoint 호환은 미시험 |

Hailo-8에는 Model Zoo **v2.x/DFC v3.x 계열** 문서를 사용한다. 조사 시점의 최신 문서·직접 `format=hailo` 내보내기 경로를 수업의 고정된 ONNX→Model Zoo 2.17 경로와 섞지 않는다. 이 문서의 명령은 후자를 따른다.

### 5.2 ONNX 설정 초안

| 옵션 | 초안 | 설명 |
|---|---|---|
| 모델 | yolov8n.pt 또는 학습한 best.pt | 마스크라면 yolov8n-seg.pt. task를 섞지 않기 |
| 입력 | `imgsz=640 batch=1 dynamic=False` | ONNX 입력 NCHW `1×3×640×640` 고정. Hailo 측 형식은 별도 확인 |
| 연산 규격 | `opset=11` | **Hailo v2.17 문서 기준**. 최신 Ultralytics 기본값에 맡기지 않기 |
| 정밀도 | `half=False` | FP32 ONNX에서 시작. DFC에서 양자화 |
| NMS | `nms=False` | ONNX에 최종 NMS를 넣지 않고 Model Zoo의 지원 경로 사용 |
| 그래프 단순화 | 우선 `simplify=False` | 이 문서의 보수적 초안. Hailo 필수값으로 확인된 것은 아님. 파서 실패 때 로그·노드를 확인하고 별도 출력으로 True와 비교 |
| export 장치 | `device=cpu` | export가 RTX GPU 의존 문제를 추가하지 않게 함. GPU 학습과 별개 |
| 클래스 | 데이터 YAML의 `nc: 15`, names 15개, 라벨 ID 0~14 | **학습 때 모델 헤드가 바뀜.** export 옵션이나 `--classes`만 바꿔 80종 모델을 15종으로 재학습할 수는 없음 |

opset/imgsz는 [Hailo 재학습 문서](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/training/yolov8/README.rst), 나머지 export 인수의 존재·동작은 [Ultralytics 8.3.161 exporter](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/engine/exporter.py)를 근거로 한 초안이다. **이 upstream 버전이 DFC 3.33과 공식 검증된 조합인지는 확인 못함**이다. 전체 학습 전에 짧은 학습본으로 export·parse·HEF 경로를 먼저 확인하는 것을 권한다.

### 5.3 클래스 수와 출력 노드의 함정

- 검출: `hailomz compile ... --classes 15`는 NMS 구성의 클래스 수를 조정한다. 실제 학습 헤드·names·파이 라벨 순서도 15종으로 맞아야 한다. [공식 CLI](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/base_parsers.py)
- 분할: v2.17 기본 `yolov8n_seg.alls`에는 `nms_postprocess`가 없다. 코드상 NMS 명령이 없으면 `--classes`를 **무시하고 경고**한다. 따라서 분할에 `--classes 15`만 붙여 문제가 해결된다고 쓰면 안 된다. 모델 헤드 외에 **호스트 디코더의 num_classes=15와 라벨 목록**, Model Zoo 평가용 YAML의 `evaluation.classes: 15`를 별도로 맞춰야 한다. [classes 처리 코드](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/core/main_utils.py), [seg ALLS](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/alls/generic/yolov8n_seg.alls)
- 분할 YAML의 실제 파일명은 **`yolov8n_seg.yaml`**이다. 재학습 README의 하이픈 예시 파일명을 그대로 믿지 말고 실제 v2.17 설정 파일을 사용한다. [실제 YAML](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/networks/yolov8n_seg.yaml)
- 해당 seg YAML은 bbox/score/mask 계수 3묶음과 prototype, 총 10개 끝 노드를 선택한다. 학습/내보내기 버전에 따라 노드명이 바뀔 수 있으므로 parser 로그와 실제 ONNX를 대조한다. `name1` 같은 문서 자리표시자를 명령에 복사하지 않는다. [parser 설정](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/networks/yolov8n_seg.yaml)

## 6. Windows RTX 5070 학습 환경과 단계별 명령 초안

**이 절 전체는 미실행 초안이다.** Python/드라이버가 없으면 설치가 필요하지만 이번에 설치 여부·현재 버전을 조사하지 않았다. 기존에 잘 동작하는 환경이 있다면 먼저 버전을 확인하고 보존한다. PowerShell의 실행 정책 변경 없이 가상환경 Python을 직접 지정하는 방식이다.

### 6.1 Blackwell 호환 결론

RTX 5070은 NVIDIA 표에서 compute capability **12.0 (sm_120)**이다. PyTorch는 **2.7에서 Blackwell 지원과 CUDA 12.8 wheel**을 도입했다. 따라서 이 과제의 재현 가능한 출발 후보로 **Python 3.11 64비트 + PyTorch 2.7.1/cu128 + torchvision 0.22.1**을 제안한다. 최신 버전이라는 뜻은 아니며, 이 PC에서 학습을 재현한 조합도 아니다. **CUDA Toolkit만 12.8로 설치하고 구형 torch wheel을 유지하는 것으로는 해결되지 않는다.** [NVIDIA GPU 표](https://developer.nvidia.com/cuda/gpus), [PyTorch 2.7 발표](https://pytorch.org/blog/pytorch-2-7/), [공식 과거 버전 설치 명령](https://pytorch.org/get-started/previous-versions/#v271)

공식 PyTorch wheel은 자체 CUDA 런타임을 사용한다. 일반 학습에는 별도 CUDA Toolkit 전체 설치가 선행 필수인 것은 아니고, **호환되는 NVIDIA 드라이버**가 필요하다. 확장 연산을 직접 빌드하는 경우는 다르다. `nvidia-smi`의 CUDA 표시는 드라이버가 지원하는 상한이며 `torch.version.cuda`와 같은 뜻이 아니다. [PyTorch 관리자 설명](https://discuss.pytorch.org/t/how-does-pytorch-pick-cuda-versions/137941)

CUDA 12.8 GA의 Windows Toolkit 대응 드라이버 표는 ≥570.65를 제시하지만, 이것만으로 RTX 5070 지원 드라이버를 고르면 안 된다. **해당 카드 지원이 명시된 드라이버**를 확인해야 한다. 지금 드라이버를 바꾸지는 않았다. [NVIDIA 12.8 릴리스 노트](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/)

### 6.2 1단계 — 별도 학습 가상환경 준비 (설치·다운로드 발생, 승인 전 실행 금지)

초안의 `ultralytics==8.3.161`은 오래된 YOLOv8 경로와 export 인수를 고정하기 위한 **호환성 시험 후보**다. Hailo 공식 fork와 동일한 패키지가 아니다. 이 버전은 ONNX `>=1.12,<1.18`을 요구하므로 ONNX 1.16.1을 후보로 고정했다. [패키지 조건](https://github.com/ultralytics/ultralytics/blob/v8.3.161/pyproject.toml), [exporter 조건](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/engine/exporter.py)

```powershell
# 기존 Python 3.11 64비트가 있다는 전제. 모두 초안이며 미실행.
py -3.11 -m venv .venv-fridge
& .\.venv-fridge\Scripts\python.exe -m pip install --upgrade pip
& .\.venv-fridge\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& .\.venv-fridge\Scripts\python.exe -m pip install ultralytics==8.3.161 onnx==1.16.1 onnxruntime
& .\.venv-fridge\Scripts\python.exe -m pip check

# 승인 후 설치했다면 버전과 실제 GPU 연산을 확인하는 명령
& .\.venv-fridge\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0)); x=torch.randn(256,256,device='cuda'); y=x@x; torch.cuda.synchronize(); print(y.shape)"
```

예상 확인 사항: torch의 CUDA 빌드가 12.8, GPU 이름 RTX 5070, capability `(12, 0)`, CUDA 행렬 연산 성공. `is_available=True`만으로 학습 연산 호환을 확정하지 않는다. 패키지/의존성 전체 다운로드·설치 크기는 **확인 못함**이다. 승인 전 정확한 Windows/Python wheel 목록과 용량 확인이 필요하다.

### 6.3 2단계 — 데이터 구성과 새 ID 확정

승인 후 받은 aicook/BD 원본을 보존하고 별도 학습용 사본을 만든다는 전제다. BD의 Pascal VOC는 YOLO 상자 형식으로 변환해야 한다. 공통 names에 맞춰 라벨 파일 숫자까지 바꿔야 하며 **YAML의 이름만 수정하면 안 된다**. [Ultralytics 데이터 형식](https://docs.ultralytics.com/datasets/detect/)

```text
fridge_project/
  datasets/fridge15/
    data.yaml
    images/train/   images/val/   images/test/
    labels/train/   labels/val/   labels/test/
  calib/           # 대표 JPEG/PNG 이미지, 평가 test와 분리
  runs/
```

`data.yaml` 초안:

```yaml
path: C:/fridge_project/datasets/fridge15
train: images/train
val: images/val
test: images/test
nc: 15
names:
  0: apple
  1: banana
  2: carrot
  3: cucumber
  4: eggplant
  5: broccoli
  6: cabbage
  7: bell_pepper
  8: lemon
  9: strawberry
  10: mushroom
  11: egg
  12: milk
  13: orange
  14: tomato
```

검출 txt 한 줄은 `class_id center_x center_y width height`, 좌표는 이미지 가로·세로 기준 **0~1 정규화**다. 10종으로 먼저 진행한다면 names를 10개로 줄이고 라벨 ID를 0~9로 다시 매핑하며 `nc: 10`과 컴파일의 `--classes 10`을 함께 적용한다. 마스크 라벨은 다각형 좌표 형식으로 별도 준비한다. **미확인**을 고정된 16번째 클래스로 추가하는 안은 이번 권장안에 포함하지 않았다. 알 수 없는 모든 물건을 하나의 학습 클래스로 정의할 수 있는 것도 아니다.

### 6.4 3단계 — 학습과 PyTorch 기준 성능 확보

```powershell
# 가중치가 없으면 자동 다운로드가 발생한다. 사용자 승인 후에만 실행.
& .\.venv-fridge\Scripts\yolo.exe detect train model=yolov8n.pt data=C:/fridge_project/datasets/fridge15/data.yaml imgsz=640 epochs=100 batch=8 device=0 workers=0 project=runs/detect name=fridge15_n

# 학습 후 기준 성능: test는 모델 선택·튜닝에 사용하지 않은 최종 평가분
& .\.venv-fridge\Scripts\yolo.exe detect val model=runs/detect/fridge15_n/weights/best.pt data=C:/fridge_project/datasets/fridge15/data.yaml split=test imgsz=640 batch=1 device=0
```

100 epoch/batch 8은 **시작 초안**이다. 실제 VRAM·학습 시간을 측정하지 않았으므로 보장하지 않는다. 메모리 부족이면 입력 크기를 임의로 바꾸기 전에 batch 4 등으로 낮추는 방안을 검토한다. Windows `workers=0`은 첫 실행의 데이터 로더 문제를 줄이기 위한 초안이며 최고 성능 설정은 아니다. 공식 학습 흐름: [Hailo v2.17 재학습](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/training/yolov8/README.rst), [Ultralytics 학습 안내](https://docs.ultralytics.com/modes/train/)

긴 학습 전에 1 epoch의 별도 시험본으로 아래 export/parse/compile이 되는지 확인하는 편이 일정 위험을 줄인다. 시험본의 낮은 정확도를 최종 성능으로 보고하지 않는다. 이 선행 시험도 이번에는 하지 않았다.

### 6.5 4단계 — FP32 ONNX export와 검사

```powershell
& .\.venv-fridge\Scripts\yolo.exe export model=runs/detect/fridge15_n/weights/best.pt format=onnx imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu

# ONNX 문법·입력·opset 검사. 검사 통과가 Hailo 지원을 뜻하지는 않음.
& .\.venv-fridge\Scripts\python.exe -c "import onnx; m=onnx.load('runs/detect/fridge15_n/weights/best.onnx'); onnx.checker.check_model(m); print([(o.domain,o.version) for o in m.opset_import]); print(m.graph.input[0]); print([o.name for o in m.graph.output])"

# PyTorch와 같은 test 데이터에서 ONNX 결과 비교
& .\.venv-fridge\Scripts\yolo.exe detect val model=runs/detect/fridge15_n/weights/best.onnx data=C:/fridge_project/datasets/fridge15/data.yaml split=test imgsz=640 batch=1 device=cpu
```

640 입력 15종의 일반적인 v8 detect 최종 출력은 `(1, 4+15, 8400)` 형태를 기대할 수 있지만 **실제 그래프를 확인해야 한다**. Hailo parser는 최종 출력 이전의 지원 노드를 선택할 수 있으므로 이 출력 전체를 그대로 HEF 출력이라고 가정하지 않는다. export 후 PT↔ONNX에서 큰 성능 차이가 나면 양자화 이전 문제부터 해결한다.

### 6.6 5단계 — 기존 Ubuntu VM에서 버전 확인·parse·compile

아래는 **기존 Suite 환경이 이미 준비되어 있고** `best.onnx`, 대표 calibration 이미지가 `/work/fridge` 아래에 전달되어 있다는 전제의 Bash 초안이다. 설치·파일 전달은 이번 작업에 포함하지 않았다.

```bash
# 기존 Hailo 가상환경/Suite 안에서 실행할 점검 초안
hailomz --version
python -m pip show hailo-model-zoo hailo-dataflow-compiler
hailomz compile --help

mkdir -p /work/fridge/build_detect
cd /work/fridge/build_detect

# 파서가 custom ONNX를 지원하는지 먼저 확인
hailomz parse yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l

# ONNX에서 시작해 optimize와 compile까지 진행하는 기본 명령
hailomz compile yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l --calib-path /work/fridge/calib --classes 15
```

모델명 `yolov8n` 대신 `--yaml /실제경로/yolov8n.yaml`을 쓰는 방식도 있다. **v2.17 CLI에서는 모델명과 --yaml이 상호 배타적**이므로 둘을 동시에 지정하지 않는다. n/s를 바꾸면 학습 모델·ONNX·설정 이름도 함께 맞춘다. `--start-node-names`/`--end-node-names`는 실제 그래프와 로그로 확인할 때만 추가한다. [CLI 소스](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/base_parsers.py), [공식 컴파일 초안](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/training/yolov8/README.rst)

처음부터 `--performance`를 붙이지 않았다. 기본 변환·정확도 검증 후 속도/컨텍스트가 문제일 때 검토한다. 최적화 옵션은 실행 시간·정확도·자원 배치를 바꿀 수 있으므로 근거 없이 추가하지 않는다.

### 6.7 6단계 — 파이 장치와 HEF 검증

```bash
# 기존 파이 환경에서 나중에 실행할 읽기/측정 초안
hailortcli --version
hailortcli fw-control identify
hailortcli parse-hef /path/to/yolov8n.hef
hailortcli benchmark /path/to/yolov8n.hef
```

그 다음은 수업에서 이미 실행한 검출 예제의 **실제 버전·--help**를 확인해 커스텀 HEF와 15종 라벨 파일을 연결한다. 파이의 파일 경로·실행 스크립트·IMX708 입력 옵션은 접속하지 않아 **확인 못함**이다. 현재 설치본을 보지 않고 최신 예제의 옵션을 확정 명령으로 쓰지 않았다. CLI benchmark는 카메라·알레르기 수신·화면까지 검증하지 않는다. [공식 benchmark 안내](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/BENCHMARKS.rst)

**최종 기록 항목 제안:** 동일 test 이미지에서 클래스별 정밀도/재현율·mAP·놓친 물체, 실제 카메라에서 입력/표시 FPS·처리 지연·CPU/RAM·온도, Wi-Fi 수신 지연·끊김 후 사용자 정보 상태를 각각 기록한다. 완료 판정 수치는 팀과 정할 사항이며 임의로 “90%면 성공” 같은 기준을 만들지 않았다.

### 6.8 선택 — YOLOv8n-seg 초안

마스크 데이터·후처리·클래스 수 처리까지 준비된 경우에만 진행한다.

```powershell
& .\.venv-fridge\Scripts\yolo.exe segment train model=yolov8n-seg.pt data=C:/fridge_project/datasets/fridge15_seg/data.yaml imgsz=640 epochs=100 batch=8 device=0 workers=0 project=runs/segment name=fridge15_n_seg
& .\.venv-fridge\Scripts\yolo.exe export model=runs/segment/fridge15_n_seg/weights/best.pt format=onnx imgsz=640 opset=11 batch=1 dynamic=False half=False simplify=False nms=False device=cpu
```

```bash
# 검출과 별도 출력 폴더에서 실행할 초안. 모델명은 밑줄 사용.
hailomz compile yolov8n_seg --ckpt /work/fridge/best_seg.onnx --hw-arch hailo8l --calib-path /work/fridge/calib
```

이 컴파일 명령만으로 15종 마스크 앱이 완성되지 않는다. 앞 절의 `--classes` 무시 조건, 10개 출력 노드, 호스트의 클래스 수·mask 계수·prototype·라벨 매핑을 확인해야 한다. v2.17 Model Zoo에서 평가하려면 원본 설정을 보존하고 별도 YAML의 `evaluation.classes` 등을 수정해야 하며, COCO 기본 정답으로 식재료 성능을 평가해서는 안 된다. [seg 설정](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/networks/yolov8n_seg.yaml), [호스트 후처리 구현](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/core/postprocessing/instance_segmentation_postprocessing.py)

## 7. 컴파일 후 정확도 하락: 사례와 대처

**캘리브레이션**은 학습된 모델을 Hailo의 정수 표현으로 옮길 때 실제 입력값 범위를 추정하는 절차다. `--calib-path`의 JPEG/PNG 이미지 자체에는 상자 라벨이 필요하지 않지만, 실제 사용 환경을 대표해야 한다.

| 확인된 사실·실패 형태 | 확인/대처 순서 | 근거 |
|---|---|---|
| 공식 v2.17은 GPU와 **최소 1,024장** 규모를 권장 | 가능한 한 서로 다른 실제 장면을 준비. 클래스·조명·위치·포장·가림·빈 냉장고 포함. **같은 사진을 복제해 1,024장으로 만들지 않기** | [공식 OPTIMIZATION](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/OPTIMIZATION.rst) |
| aicook 원본 train은 362장 | 이것만으로 권장 1,024개의 다양한 장면을 충족한다고 주장하지 않기. 보충 데이터·직접 촬영분 확보 검토. 고정 크기 권장은 품질 보증이 아님 | [aicook v1 분할](https://universe.roboflow.com/karel-cornelis-q2qqg/aicook-lcv4d/dataset/1) |
| GPU 없는 최적화에서 level 0으로 낮아지는 사례 | 로그의 GPU 인식·optimization level·사용한 calibration 수를 기록. **VM에 GPU가 보인다고 가정하지 않기** | [Hailo 커뮤니티의 실제 경고 로그](https://community.hailo.ai/t/cant-optimize-or-compile-yolov8-with-trained-on-custom-dataset/2995) |
| 2026-11-01, DFC 3.33.0/Hailo-8/v8n 변환 성공 후 성능 하락 보고 | 게시자는 PT mAP50 약 0.85, 변환 실험 약 0.29 등을 보고했고 calibration 3,963장이라고 기재. **타인 보고·해결 확정 아님**. 숫자만 늘리면 해결된다고 단정하지 않기 | [원문 사례](https://community.hailo.ai/t/hailo-8-yolov8n-hef-export-succeeds-but-accuracy-drops-significantly-after-conversion-looking-for-help-debugging-the-conversion-pipeline/19926) |
| 입력 정규화 중복 | 기본 ALLS는 `/255` 정규화를 포함한다. 파이에서 이미 0~1로 만든 값을 다시 나눠 넣지 않기. 실제 HEF 입력 형식에 맞춰 확인 | [v8n ALLS](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/alls/generic/yolov8n.alls), [v8n_seg ALLS](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/alls/generic/yolov8n_seg.alls) |
| 색 순서·resize·좌표 복원 불일치 | RGB/BGR, letterbox/stretch, padding 114, 종횡비·padding 제거와 원본 좌표 역변환을 PT/ONNX/calibration/파이에서 대조 | [v2.17 yolo 전처리 설정](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/cfg/base/yolo.yaml) |
| 클래스 수/순서 또는 threshold 차이 | 0~14 매핑·HEF/NMS 클래스 수·런타임 라벨·confidence/IoU를 대조. 낮은 점수를 숨겨 성능을 좋게 보이게 하지 않기 | [classes 처리](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/core/main_utils.py) |

**단계별 원인 분리:** `PyTorch → ONNX → 파싱 후 FP32 → 양자화 에뮬레이터 → HEF 실장치` 순서로 같은 이미지와 평가 기준을 비교한다. PT→ONNX에서 이미 나쁘면 export 문제, FP32는 좋고 양자화에서만 나쁘면 calibration/최적화 문제, 에뮬레이터는 좋고 파이에서만 나쁘면 입출력·전후처리·런타임 문제를 우선 의심한다. 이는 **진단 순서 제안**이며 특정 실패의 원인을 확정한 것은 아니다. [공식 검증 순서](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/docs/OPTIMIZATION.rst)

주의: 커뮤니티 답변에 보이는 `--calibration-size`를 v2.17 `hailomz compile`에 그대로 붙이지 않는다. 이번에 확인한 v2.17 CLI에는 그 인수가 없다. 실제 사용 수와 최적화 설정은 Suite 버전의 도움말·로그·ALLS 설정으로 확인해야 한다. [실제 v2.17 인수 정의](https://github.com/hailo-ai/hailo_model_zoo/blob/v2.17/hailo_model_zoo/base_parsers.py)

## 8. 선택 조사: 냉장 보관 기간과 표시의 의미

기간 표는 **현재 식품이 상했는지 판정하는 센서**가 아니다. 구입 전 이력·냉장 온도·개봉·세척·절단·포장 조건에 따라 달라진다. 표시를 구현할 때 ○는 “설정한 참고 기간 이내”, △는 “확인 필요/기한 임박”, ×는 “설정 기간 경과”로 설명하는 것이 적절하다. “먹어도 안전함/실제로 부패함”의 확정 표현은 피한다.

아래 USDA 연계 FoodSafety.gov 표의 기준은 **4°C 이하 냉장**이다. 한국 제품의 포장 소비기한·보관 지시를 대체하지 않는다. [공식 냉장 보관표](https://www.foodsafety.gov/food-safety-charts/cold-food-storage-charts)

| 식재료·상태 | 공식 표의 냉장 참고 기간 | 날짜를 셀 때 주의 |
|---|---|---|
| 껍데기 생달걀 | **3~5주** | 냉장고에 넣은 날에 신선도가 초기화되지 않음 |
| 삶은 달걀 | **1주** | 조리일 기준 정보가 필요. 생달걀과 다른 상태 |
| 생닭·생칠면조 | **1~2일** | 냉장 이력과 포장 표시 확인 |
| 다진 고기 | **1~2일** | 덩어리 생고기와 구분 |
| 생 쇠고기·돼지고기 스테이크/찹/로스트 | **3~5일** | 조리 후에는 다른 기준 |
| 조리한 고기·가금류 남은 음식 | **3~4일** | 조리일과 냉장 보관 시작 이력 필요 |

15종 전체에 대한 일수 표를 이 표만으로 채울 수는 없다. 우유·채소·과일의 구체적인 형태별 기간은 USDA FoodKeeper에서 추가 확인해야 한다. FoodKeeper의 개발 주체와 용도는 확인했으나 이 조사 환경에서 **해당 15종의 개별 항목 기간은 확인 못함**이다. 이를 임의의 일수로 채우지 않았다. [FoodKeeper 공식 안내](https://www.foodsafety.gov/keep-food-safe/foodkeeper-app)

추가로 FDA는 딸기·잎채소·허브·버섯 같은 부패하기 쉬운 농산물을 냉장 보관하도록 안내한다. 그렇다고 모든 채소의 보관기간이 같다는 뜻은 아니다. [FDA 농산물 보관 안내](https://www.fda.gov/food/buy-store-serve-safe-food/selecting-and-serving-produce-safely)

## 9. 구현 전에 남은 위험·확인 목록

이 절은 사용자 구조를 바꾸는 승인 없이 코드를 작성하지 않기 위한 확인 목록이다. **모두 구현 전·미실험 상태**다.

| 우선 | 확인할 것 | 이유와 다음 확인 방법 |
|---|---|---|
| 최우선 | 실제 NPU가 HAILO8인지, 파이 runtime/firmware 버전 | 수업은 8L 가정. 장치 identify와 버전 출력으로 확인 후 `hailo8` 선택 |
| 최우선 | 기존 VM에서 calibration/optimize GPU 사용 가능 여부 | Windows PyTorch 5070 학습 성공이 VM DFC GPU 호환을 입증하지 않음. DFC 3.33은 Blackwell 지원을 공개 요구사항에 명시하지 않음 |
| 최우선 | 선택 학습 패키지로 만든 ONNX가 DFC 3.33에서 parse/compile되는지 | Hailo fork와 최신 upstream 차이. 전체 학습 전 짧은 경로 시험 |
| 높음 | FridgeFoodDetection·refrigerator manager의 고유 URL·버전·라이선스 | 확인 못함. 검증된 두 데이터로 먼저 판단 가능 |
| 높음 | 공개 원본의 실제 클래스별 수·상자 품질·중복 | 다운로드 전 확인 못함. 15종 모두 충분한 표본이 있다고 보장하지 않음 |
| 높음 | 카메라가 냉장고 내부 어느 선반을 실제로 보는지 | 상단 시점에서 높은 우유팩·선반·반찬통이 아래 물체를 가릴 수 있음. 통/가려진 영역의 미확인 처리 유지 |
| 높음 | “미확인”을 언제 생성하는지 | YOLO의 낮은 confidence만으로 모든 미지 물체를 찾을 수 없음. **아예 검출되지 않은 물체에는 미확인 상자도 나오지 않는다.** 영역/재고 단위 보류나 수동 등록 방식은 팀이 결정할 사항 |
| 높음 | 같은 식재료의 개체별 입고일 저장 방식 | 새 검출 프레임마다 날짜를 갱신하면 안 됨. 같은 우유 2개·한 개 꺼냈다가 재입고·가림·재시작 시 식별을 어떻게 유지할지 미정 |
| 높음 | 신선도 표시와 알레르기/질병 표시의 관계 | 달걀이 참고 보관기간 이내여도 달걀 알레르기 사용자에게 적합하다는 뜻은 아님. 같은 ○/△/×가 무엇을 뜻하는지 팀 내 규칙 필요 |
| 높음 | 우유/가공품의 내용물·알레르겐 | 외관 인식으로 숨은 성분·교차 접촉을 확인할 수 없음. **미확인+알레르기 사용자→△**라는 사용자 결정 유지. 원재료 라벨 확인을 대신하는 판정으로 만들지 않기. [FDA 알레르기 설명](https://www.fda.gov/food/nutrition-food-labeling-and-critical-foods/food-allergies) |
| 높음 | 질병별 음식 규칙 | 데이터셋·검출 클래스만으로 의료 규칙을 만들 수 없음. 팀이 제공/승인한 명시적 규칙 외에 임의 금기·섭취 권장 생성 금지 |
| 높음 | 파이 A 정보가 끊기거나 오래된 경우 | 이전 사용자 정보를 새 사용자에게 적용하거나 ○로 조용히 전환하지 않도록 유효기간·미수신 상태를 정해야 함. 통신 형식·타임아웃은 아직 미정 |
| 보통 | 추론·규칙·저장·화면의 완전 온디바이스 동작 | 시연 때 PC/클라우드 추론·Roboflow API 의존이 없는지 실제로 확인. 날짜/개봉일·기한 표도 로컬에 있어야 함 |
| 보통 | 영구 재고 ID와 tracker ID 구분 | 영상 tracker ID는 재시작·가림 후 유지되는 재고 ID를 보장하지 않음. 기능을 추가하기 전 최소 입출고 시연 절차를 결정 |
| 보통 | 데이터·코드·가중치 라이선스 구분 | aicook MIT/BD CC BY는 원출처·고지를 기록. FoodInsSeg는 NC-SA. Ultralytics upstream은 AGPL-3.0 표시. 저장소 MIT로 원천 이미지 전체 권리를 단정하지 않기 |
| 보통 | 성능 수치의 조건 | 공개 Hailo FPS, 내 HEF benchmark, 실물 영상 FPS·지연을 구분해 제출 |

### 승인 후 필요한 준비물·용량 확인 상태

| 준비 대상 | 용량 확인 | 실행 전 해야 할 일 |
|---|---|---|
| aicook 원본 v1 YOLOv8 ZIP | **확인 못함** | 형식별 ZIP 크기와 해제 후 크기 확인·사용자 승인 |
| Bangladesh 원본/VOC 자료 | **확인 못함** | 실제 전체 파일 목록·크기·원본 버전 확인·사용자 승인 |
| PyTorch cu128 + torchvision + Ultralytics/ONNX 환경 | 전체 다운로드·설치 크기 **확인 못함** | 기존 Python·드라이버·패키지 확인 후 필요한 항목만 목록화하고 용량 확인·승인 |
| yolov8n.pt / 선택 시 yolov8n-seg.pt | 선택 릴리스의 파일 크기 **확인 못함** | 자동 다운로드 전에 정확한 릴리스·가중치 파일·용량 확인·승인 |
| 선택용 FoodSeg103 HF 재포장 | 카드 download_size **1,254,703,923 bytes** | 지금은 비추천 주 데이터. 필요해질 때만 별도 승인·원본 라벨 구조 확인 |
| FoodInsSeg 이미지+COCO JSON | **확인 못함** | 연구용 라이선스·실제 링크 권한·전체 용량부터 확인 |

**이번 조사에서 확인한 것:** 공개 페이지·버전별 소스·수치·명령 인수의 대조. **아직 확인하지 않은 것:** 데이터 원본 전수 품질, 현재 PC/VM/파이 환경, 학습 성능, ONNX/HEF 변환 성공, 실물 인식·Wi-Fi·날짜 저장·온디바이스 시연. 문서 초안과 실제 구현·검증 완료를 구분한다.
