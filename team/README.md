# Team System: On-Device Recipe Assistant for a Refrigerator

Three-person university course project on on-device AI with NPUs (November 2026). Three Raspberry Pi 5 boards — each with a Hailo-8L NPU — recognize who is at the refrigerator, count 15 produce classes going in and out, apply example dietary rules (health conditions, medicines, allergies) to made-up demo profiles to mark items O/X, and suggest recipes from O items with a local LLM. All processing stays on-device so camera images and health information never leave the boards.

> **Repository scope:** This repository contains **only the Food Pi (author's part)**. The Face Pi and Server Pi were built by teammates; their code is not in this repository, and their sections below are summarized from the team's joint project summary.

[English](#architecture--responsibilities) · [한국어 요약](#한국어-요약) · [Main README](../README.md) · [Final Food Pi](../final/README.md)

![System overview: face recognition and food recognition feed the server Pi, which finds the user, judges each item O/X, recommends recipes and drives the refrigerator screen](../docs/images/system-architecture.png)

*System overview (team diagram). The three Pis share one Wi-Fi network. Note: although the diagram summarizes the screen refresh as 1 s, the server polls face and food inputs every 1 s and pushes screen updates over WebSocket on change, at least 0.2 s apart (see [Inter-Pi Communication](#inter-pi-communication)).*

---

## Architecture & Responsibilities

| Part | Owner | Model & Software | Output |
|---|---|---|---|
| Face Pi | Teammate *(not in repo)* | SCRFD-500M face detector + ArcFace MobileFaceNet embeddings (both INT8 HEF on Hailo-8L) | User label (`user1`, `user2`, or `other`) after 10 consecutive matches (5 s), sent only on change |
| Food Pi | Author ([../final/README.md](../final/README.md)) | V5 YOLOv8s (15 produce classes, INT8 HEF) + ByteTrack + zone crossing | `food_result.json` with inventory and in/out events, served over HTTP once per second |
| Server Pi | Teammate *(not in repo)* | FastAPI, MariaDB, Ollama (`EXAONE 3.5 2.4B`) | Rule-based O/X for 15 classes, 3 dish suggestions and recipes, kiosk screen over WebSocket |

The Face Pi sends only a label such as `user1`; health information stays in the Server Pi's database, and the server sends the screen only what it displays.

---

## Subsystem Details

### Face Pi (Teammate — Not in This Repo)

Uses pretrained models with no custom training: cosine similarity against each registered user's mean embedding with a threshold of `0.3` (a face whose best similarity is below `0.3` is labelled `other` rather than forced to a known user). Each user is registered from 10 photos augmented with 3 rotations and 3 brightness levels (90 embeddings averaged).

| Measurement (30 test images: 10 each for `user1`, `user2`, `other`) | PC ONNX (FP32, CPU) | Pi HEF (INT8, NPU) |
|---|---:|---:|
| Accuracy | 100% (30/30) | 100% (30/30) |
| Same-person similarity, mean / min | 0.724 / 0.610 | 0.709 / 0.563 |
| Different-person similarity, max | 0.229 | 0.225 |
| Time per image, mean / p95 | 32.6 / 61.2 ms | 17.9 / 19.3 ms |

After quantization the margin remains (`different max 0.225 < threshold 0.3 < same min 0.563`). The test condition is easy (two people of different sexes, 30 images); side views and backlight were not tested.

### Food Pi (Author — This Repo)

| Measurement | Value |
|---|---:|
| Open Images test, single objects, 13 classes (GPU FP32) | mAP50 58.8% (V4 YOLOv8s 31.9%; only V5 trained on Open Images train images) |
| HEF vs ONNX detections on 24 fixed V5 images | 100 of 102 (98%) |
| Detection time per frame, same Raspberry Pi 5 | CPU 391 ms, NPU 18.7 ms (21x) |
| Whole pipeline including camera | 30 FPS |

> **Measurement source & limits:** The agreement, latency, and FPS were measured on the Pi and are quoted from the submission summary; their logs are not in this repository (the stored V5 reference output `v5/hef_reference/expected_onnx.json` at conf 0.25 has 94 detections, so the 102 come from a run whose threshold was not recorded). **Not evaluated with real food in a real refrigerator** (tested with photos on a phone screen). Details: [../README.md](../README.md), [../final/README.md](../final/README.md).

### Server Pi (Teammate — Not in This Repo)

- **Rule-based O/X judgement (immediate):** Checks allergy, condition, medicine, and personal restriction in order for each of the 15 classes; any match marks the item `X`. Example rules: diabetes excludes ≥ 10 g sugar / 100 g; chronic kidney disease excludes ≥ 300 mg potassium / 100 g; warfarin excludes high vitamin K items. Rule values are approximate and their sources still need verification.
- **Local LLM recipes:** Uses `EXAONE 3.5 2.4B` via Ollama (chosen over `gemma3:1b`, `qwen2.5:1.5b`, and `qwen2.5:3b` for dish-name quality). Prompts list safe items, seasonings removed per condition, and cooking guidance; suggestions using forbidden or missing items are dropped, and recipes mentioning an `X` item are rejected.
- **Latency:** Measured on a laptop — 10 to 17 s for suggestions, 15 to 21 s for recipes (may be slower on the Pi). Repeated inputs reuse a cache.
- **Demo disclaimer:** Demo users and health conditions were made up for the demonstration. This is a course demo, not medical advice.

---

## Inter-Pi Communication

| Link | Method | Data | Timing |
|---|---|---|---|
| Face Pi → Server | SSH file write | One label line | When confirmed user changes; server polls every 1 s |
| Server ← Food Pi | HTTP GET | `food_result.json` | Every 1 s; marked stale after 5 s without change |
| Server → Screen | WebSocket | User, inventory, O/X, suggestions, recipe | On change, at least 0.2 s apart |
| Screen → Server | HTTP POST | Request text, recipe choice, manual entry | On user input |

---

## 한국어 요약

대학 NPU 온디바이스 AI 수업의 3인 팀 최종 과제다(2026년 11월). 라즈베리파이 5 세 대(각 Hailo-8L NPU)에서 얼굴 인식, 과채류 15종 집계, 가상 시연 사용자의 질환·복용 약·알레르기 예시 규칙에 따른 재료별 O/X 판정(교육용 시연이며 의료 조언이 아님), O로 판정된 재료만 사용한 로컬 LLM 요리·레시피 추천까지 모두 기기 안에서 처리해 카메라 영상과 건강정보가 외부로 나가지 않는다.

- **얼굴 파이(팀원, 이 저장소에 없음):** 사전학습 SCRFD + ArcFace INT8 HEF. 등록자 2명(`user1`, `user2`)과 외부인(`other`) 각 10장씩 총 30장 시험에서 정확도 100%, 1장 17.9 ms. 성별이 다른 2명이라 쉬운 조건이며 옆얼굴·역광은 시험하지 않았다.
- **음식 파이(작성자, 이 저장소):** V5 YOLOv8s 15종. Open Images 낱개 사진 13종(가지·양파 없음) mAP50 58.8%, HEF·ONNX 일치 98%(102개 중 100개; 저장된 기준 출력은 94개), NPU 18.7 ms(CPU 391 ms), 전체 30 FPS. 일치율·속도·FPS는 제출 요약 수치이고 측정 기록은 저장소에 없다. **실제 냉장고와 실물로는 평가하지 않았다**(휴대폰 화면 사진으로 시험).
- **서버 파이(팀원, 이 저장소에 없음):** FastAPI + MariaDB, 규칙 기반 O/X 판정, Ollama EXAONE 3.5 2.4B로 요리·레시피 추천.

얼굴 파이와 서버 파이 코드는 팀원 소유라 이 저장소에 없으며, 위 수치는 팀 공동 요약 문서에서 옮겼다. 시연 사용자의 질환 설정은 가상이며, 교육용 시연이고 의료 조언이 아니다.
