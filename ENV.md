# 집 PC 환경·설치·검증 기록

점검: 2026-11-08 17:07~17:10 KST · Windows · 수행자 Codex.

**최신 상태:** 아래 사전 점검 이후 사용자 실행 승인을 받아 별도 Python3.12 환경 설치·GPU 연산·1 epoch 학습/ONNX 시험을 통과했다. V2 정정 학습·test 평가·ONNX 비교까지 완료했다. 최종 수치는 RESULTS.md를 본다. 정확한 실제 설치 버전과 부작용은 이 문서의 마지막 실행 환경 섹션을 본다. 앞부분 사전 점검은 당시 기록이다. 작업 정본은 [HANDOFF_home_pc.md](HANDOFF_home_pc.md)이며 진행 상태는 [STATE.md](STATE.md)를 본다.

## 직접 확인한 환경

- GPU: NVIDIA GeForce RTX 5070, WDDM. `nvidia-smi` 총 VRAM **12,227 MiB**, 당시 사용량 **1,702 MiB**, GPU 사용률 0%.
- 드라이버/KMD: **610.88**. `nvidia-smi` CUDA UMD 표시는 **13.3**이다. 이것을 설치된 CUDA Toolkit 또는 torch 런타임 버전으로 해석하지 않는다.
- Python launcher 등록: **3.12 / 3.13 / 3.14**. `py -3.11 --version`은 `No suitable Python runtime found`. 등록 외 위치까지 전수 조사하지 않았으므로 Python 3.11의 절대 부재를 단정하지 않는다.
- 기본 `py -3.12` 실행 버전: **3.12.10, 64비트**.
- C: 전체 **998,984,642,560 bytes**, 여유 **362,598,506,496 bytes ≈ 362.6 GB**. 시점별로 변하는 수치다.

기본 Python 3.12의 `importlib.metadata`로 읽은 기존 패키지:

| 패키지 | 메타데이터 버전 |
|---|---|
| torch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| ultralytics | 8.4.130 |
| onnxruntime | 1.29.0 |
| onnx | 발견 못함 |

조회한 명령은 `nvidia-smi`, `py -0p`, `py -3.11 --version`, `Get-CimInstance Win32_LogicalDisk`, `py -3.12`를 통한 버전/패키지 메타데이터 조회다. 패키지를 설치하거나 기존 버전을 바꾸지 않았다. 메타데이터 존재가 해당 패키지 import·GPU 실행 성공을 입증하지는 않는다.

## 승인된 별도 환경의 후보 — 아직 설치하지 않음

[research_notes.md 6.2](research_notes.md)의 후보는 Python 3.11 + torch 2.7.1/cu128 + torchvision 0.22.1 + ultralytics 8.3.161 + onnx 1.16.1 + onnxruntime이다. 현재 기본 환경과 버전이 다르다.

- 기존 Python/CUDA 환경은 보존하고 `.venv-fridge`를 별도로 만든다.
- Python 3.11을 등록 실행기에서 찾지 못했으므로 별도 설치 승인 또는 다른 Python 버전의 별도 환경 사용 여부를 먼저 정한다. Python 설치는 실행하지 않았다.
- 패키지별 Windows wheel/의존성과 다운로드·설치 용량은 **확인 못함**. 각 다운로드 전에 크기를 먼저 보고한다.
- 설치 후 `pip check`, 정확한 버전, `torch.cuda.is_available()`와 실제 GPU 행렬 연산, 1 epoch 학습·ONNX export를 확인해야 한다.
- 드라이버 변경, 시스템/보안 설정 변경, VM·파이 접속은 하지 않는다.

위 내용은 설치 전 점검 기록이다. 승인 후 GPU 연산·학습·ONNX export의 실제 검증은 아래에 누적한다. Hailo 컴파일·실기 호환성은 확인 못함이다.

## 실행 환경 확정 — 2026-11-08 사용자 진행 승인 후

Python 3.11을 설치하지 않고 **기존 Python 3.12.10**으로 `C:/fridge_project/.venv-fridge`를 새로 만들었다. 아래 패키지는 이 가상환경에만 설치했다.

| 패키지 | 실제 설치 버전 |
|---|---|
| torch | 2.7.1+cu128 |
| torchvision | 0.22.1+cu128 |
| ultralytics | 8.3.161 |
| onnx | 1.16.1 |
| onnxruntime | 1.22.1 |
| numpy | 1.26.4 |
| opencv-python | 4.11.0.86 |

- 의존성 포함 44개 wheel의 HEAD 크기 합계: **3,442,416,691 bytes ≈ 3.442 GB**. pip dry-run 단계도 wheel을 캐시에 수신했으며 실제 설치는 같은 캐시를 재사용했다. 설치 목록/크기 사전 보고 후 진행했다. 설치 후 `pip check`: **No broken requirements found**.
- 실제 torch CUDA 빌드 **12.8**, `cuda_available=True`, GPU RTX 5070, compute capability **(12, 0)**. GPU 난수 행렬 `512×512` 곱셈·동기화·모든 결과 유한값 확인: **통과**.
- Ultralytics import 버전 확인 및 **1 epoch 학습·검증·opset 11 ONNX export·onnx.checker 통과**. 입력 `[1,3,640,640]`, 입력명 `images`, 출력명 `output0`.
- 시험 학습·검증 시간 **189.82초**. torch 측 최대 할당 메모리 **2,725,643,264 bytes**, 최대 예약 메모리 **5,179,965,440 bytes**. nvidia-smi 전체 점유 VRAM과 다른 지표다.
- 시험: `workers=0`, 본 학습: `workers=4`; 모두 `batch=8`, `imgsz=640`, `amp=False`, `seed=0`, `deterministic=True`. FP32로 시작했고 Ultralytics 내장 AMP 검사에서 요구하는 다른 모델 가중치는 받지 않았다. 시스템/드라이버 변경 없음.
- 기존 Python 패키지는 변경하지 않았다. 다만 첫 Ultralytics import가 공용 `AppData/Roaming/Ultralytics/settings.json`을 기본값으로 초기화했다는 경고를 냈고 파일 갱신을 확인했다. 이전 설정 백업은 없어 원래 값 복원은 확인 못함이다. 사용자에게 이 부작용을 알렸다. 이후 실행은 프로세스별 `YOLO_CONFIG_DIR=C:/fridge_project/yolo_config`, `YOLO_AUTOINSTALL=false`로 격리했다.
- 정확한 전체 패키지 고정 목록: `C:/fridge_project/metadata/requirements-resolved.txt`, `pip-freeze.txt`. 설치/점검 로그: `C:/fridge_project/logs/pip_install.log`, `environment_check.log`.
- 원본 사전학습 가중치: `C:/fridge_project/weights/yolov8n.pt`, 공식 assets v8.3.0, **6,549,796 bytes**, SHA256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`.

컴파일 타깃은 사용자 정정에 따라 **HAILO8L / `hailo8l`**이다. 학습과 ONNX export 설정은 유지한다. VM/파이에는 접속하지 않았으며 HEF 컴파일·런타임 성공은 아직 확인 못함이다. 최종 V2 본 학습 결과는 RESULTS.md에 기록했다.

## V2 데이터 정정 후 실행 — 2026-11-08

Python/패키지/드라이버는 변경하지 않았다. 동일 C:/fridge_project/.venv-fridge를 사용한다. V1의실제95epoch/ONNX실행과라벨결함을구분한다. Green Banana와Lemon매핑을정정하고같은YOLOv8n/15종을V1 last.pt에서추가미세조정을완료했다. V2 1epoch학습/검증155.18초, ONNX export/checker통과(1×3×640×640,opset11). V1평가수치는철회했고V2에서모든평가를다시한다. 모델구조/클래스ID/ONNX설정은동일하며원본데이터와기존환경을보존한다.

## 최종 실행 확인 — 2026-11-08 23:22 KST

V2 본 학습은100epoch/patience20으로 시작해21epoch에서 정상 조기종료했고 val fitness 최고1epoch의 best를 선택했다. V1 마지막95epoch에서 시작했다는 이력과 V1 라벨 오류/수치 철회는 RESULTS와 DATA_SOURCES에 명시했다.

- V2 학습·검증 **1192.4808845초**, torch 최대할당 **3,152,319,488bytes**, 최대예약 **5,031,067,648bytes**. V2 전체프로세스 측정값이며 nvidia-smi 전체 VRAM과 다르다.
- V1 기록6642.1389355초 + V2 = **7834.6198200초**. 선행시험·export·test·중단공백/유실계산을 제외한 합계다. V1 중단 전 전체peak메모리는 확인 못함이다.
- ONNX opset11/static/FP32/NMS미포함, 입력images[1,3,640,640], 출력output0[1,19,8400], checker통과. PT/ONNX는 동일1273장/CPU 조건으로 최종평가했다. mAP50 차이+0.000007%p, mAP50-95 차이−0.000008%p.
- 마지막 `pip check` 통과. 기본Python3.12의 torch2.11.0+cu128/torchvision0.26.0+cu128/ultralytics8.4.130/onnxruntime1.29.0 메타데이터가 최초점검과 같음을 다시 확인했다. 기존 환경 전체파일의 비트동일성 검사라는 뜻은 아니다.
- 최종 재현근거: `C:/fridge_project/v2/metadata/main_run.json`, `smoke_run.json`, `eval_*.json`, `final_summary.json`, `final_data_integrity.json`; 전체args는 `v2/runs/detect/fridge15_n_100/args.yaml`.
- VM/파이 접속·Hailo 컴파일·실기 검증은 미수행이다.

## 중단 원인 후속 정정 — 2026-11-08 사용자 확인

V1 초기 작업 중단 원인은 **토큰 부족**으로 정정한다(2026-11-08 사용자 직접 확인). 이전의 원인 미확인 기록은 당시 점검 시점의 상태다. V2의21epoch 조기종료·검증best1 및 최종 모델/평가 수치는 그대로다.

## V3 낮은 학습률 추가 실험 완료 — 2026-11-09 KST

같은Python3.12.10/torch2.7.1+cu128/Ultralytics8.3.161 별도환경을 사용했으며 새 설치/다운로드/드라이버·시스템 변경은 없다. V2best에서SGD lr0.001/momentum0.9를명시했고초기3개그룹의실제설정을검사했다. 1epoch시험149.61초/ONNX gate 후본학습최대30epoch/patience10을시작해23epoch조기종료, best13epoch후보를standalone val로채택했다.

V3학습·검증1298.0714161초, torch최대할당3140058624bytes/예약5031067648bytes. PT/ONNX1273장CPU FP32비교의mAP50차이−0.000023%p/mAP50-95차이−0.000006%p. 정적batch1/opset11/640/출력[1,19,8400] checker통과. 기존환경전체비트동일성검사와Hailo검증을뜻하지않는다.

추가고정입력24장에ONNX batch1모델을검사할때 `predict(source=list,batch=1)`이리스트24장을한배치로묶는오류를발견해파일명한개씩호출했다. 수정후PT/ONNX500검출모두동일클래스IoU≥0.95대응. 이오류는별도reference생성에만있었고전체test는처음부터batch1로정상완료했다. 로그/정정근거는 `v3/logs/prepare_reference_first_attempt.log`, `metadata/reference_batch_fix.json`에보존했다.

## 집 PC 추론·비교 도구 실제 점검 — 2026-11-09

읽기점검: CPU Ryzen7 7800X3D(8코어16논리), OS가보고한물리메모리32565172KiB/점검시여유16064356KiB, GPU RTX5070 12227MiB/당시점유1646MiB. 기존.venv-fridge를사용했고새패키지/드라이버/시스템설치·설정변경은없다. numpy1.26.4/scipy1.17.1/psutil등기존의존성을활용했다.

로컬사진24장·640·batch1·FP32·conf0.25/NMS IoU0.7/max_det300/PyTorch CPUthreads8(ORT별도자동설정)조건에서ONNX CPU/PT CPU/PT CUDA0각각500검출. 모두동일클래스IoU≥0.95로대응했다. Windows프로세스peak working set은순서대로667684864/632573952/1429450752bytes, GPU PT의torch할당peak67599360bytes. 이는torch예약/전체VRAM과다르고작은기능검사수치로서표준속도벤치마크·파이FPS가아니다.

각실행은YOLO_OFFLINE=true/YOLO_AUTOINSTALL=false를사용했고Python소켓API차단검사에서호출시도0건이었다. 이번전후공용AppData/Ultralytics/settings.json SHA256동일을확인했다. 도구설정은C:/fridge_project/pc_tools/runtime_config에격리했다. Python검사이며네이티브/OS전체트래픽감사는아니다. 이전V1초기공용설정초기화이력은위기록을그대로유지한다.

설치8.3.161소스와실제동작으로검증했으며최신Ultralytics문서의새모델/인자에맞춰패키지를업그레이드하지않았다. 단위검사15개·기본데모·누락모델/손상사진실패·덮어쓰기방지·빈검출레코드처리를확인했다. 실제JSON/로그는pc_tools/verification과verification_summary.json을본다.

도구의최종세션조회에서ONNX Runtime CPUExecutionProvider와intra_op_num_threads0(기본자동설정)을직접확인했다. --threads8은PyTorch CPU전용이며ORT를8로제한한설정이아니다. 이구분을코드/설명서/검증JSON에반영하고새ONNX24장500검출대응·Python소켓시도0을다시확인했다.

Git소스정리후저장소경로에서도실제24장500검출대응과단위검사15개를확인했다. 기존모델/환경루트는--project-root로지정하고한글경로로그는프로세스stdout/stderr UTF-8로보완했다. OS코드페이지·패키지·모델은변경하지않았다.
