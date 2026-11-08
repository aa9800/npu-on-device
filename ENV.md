# 집 PC 환경 점검 — 설치 전

점검: 2026-11-08 17:07~17:10 KST · Windows · 수행자 Codex.

**읽기 전용 사전 점검 결과다. 학습 환경 설치·GPU 연산·학습 성공 기록이 아니다.** 작업 정본은 [HANDOFF_home_pc.md](HANDOFF_home_pc.md)이며 진행 상태는 [STATE.md](STATE.md)를 본다.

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

실제 GPU 연산·VRAM 최고 사용량·학습 시간·export 성공·Hailo 호환성은 **확인 못함**이다.
