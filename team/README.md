# Team system: on-device recipe assistant for a refrigerator

The finished project of a university course on on-device AI with NPUs (November 2026), built by a team of three. A refrigerator assistant recognises who is standing in front of it, counts the produce going in and out, marks each item O or X for that person by applying example rules for health conditions, medicines and allergies to made-up demo profiles, and suggests dishes and recipes from the O items with a local language model. Everything runs on three Raspberry Pi 5 boards, each with a Hailo-8L NPU, so camera images and health information never leave the devices.

This repository holds the food recognition part (the author's part). The face and server parts were built by teammates; this page describes them from the team's joint project summary, and their code is not here.

![System overview: face recognition and food recognition feed the server Pi, which finds the user, judges each item O/X, recommends recipes and drives the refrigerator screen](../docs/images/system-architecture.png)

System overview (team diagram). The three Pis share one Wi-Fi network. The server reads the face and food inputs once per second and pushes changes to the screen over WebSocket (see Communication).

## Parts

| Part | Built by | Model and software | Output |
|---|---|---|---|
| Face Pi | Teammate | SCRFD-500M face detector + ArcFace MobileFaceNet embeddings, both INT8 HEF on Hailo-8L | A user label (`user1`, `user2` or `other`) after 10 matching checks in a row (5 s), sent to the server only when it changes |
| Food Pi | Author ([../final/](../final/README.md)) | V5 YOLOv8s, 15 produce classes, INT8 HEF + ByteTrack + zone crossing | `food_result.json` with inventory and in/out events, served over HTTP once per second |
| Server Pi | Teammate | FastAPI, MariaDB, Ollama with EXAONE 3.5 2.4B | Rule-based O/X for the 15 classes, three dish suggestions and recipes, kiosk screen over WebSocket |

The face Pi sends only a label such as `user1`; health information stays in the server Pi's database, and the server sends the screen only what it displays (see Communication).

### Face Pi (teammate)

No training: pretrained models, cosine similarity to each registered user's mean embedding, and a threshold of 0.3: a face whose best similarity is below 0.3 is labelled `other` instead of being forced into a known user. Each user is registered from 10 photos, each augmented with three rotations and three brightness levels (90 embeddings averaged).

| Measurement (30 test images: 10 per user1, user2, other) | PC ONNX, FP32, CPU | Pi HEF, INT8, NPU |
|---|---:|---:|
| Accuracy | 100% (30/30) | 100% (30/30) |
| Same-person similarity, mean / min | 0.724 / 0.610 | 0.709 / 0.563 |
| Different-person similarity, max | 0.229 | 0.225 |
| Time per image, mean / p95 | 32.6 / 61.2 ms | 17.9 / 19.3 ms |

After quantization the gap remains (different max 0.225 < threshold 0.3 < same min 0.563). The test is easy: two people of different sexes and 30 images; side views and backlight were not tested.

### Food Pi (author)

| Measurement | Value |
|---|---:|
| Open Images test, single objects, 13 classes (GPU FP32) | mAP50 58.8% (V4 YOLOv8s 31.9%; only V5 trained on Open Images train images) |
| HEF vs ONNX detections on 24 fixed images | 100 of 102 (98%) |
| Detection time per frame, same Raspberry Pi 5 | CPU 391 ms, NPU 18.7 ms (21x) |
| Whole pipeline including camera | 30 FPS |

The agreement, latency and FPS were measured on the Pi and are quoted from the submission summary; their logs are not in this repository. Not evaluated with real food in a real refrigerator (tested with photos on a phone screen). Details: [../README.md](../README.md), [../final/README.md](../final/README.md).

### Server Pi (teammate)

- O/X judgement is rule-based and immediate: for each of the 15 classes, allergy, condition, medicine and personal restriction are checked in that order, and any reason marks the item X. Example rules: diabetes excludes items with 10 g or more sugar per 100 g; chronic kidney disease excludes items with 300 mg or more potassium per 100 g; warfarin excludes items high in vitamin K. The rule values are approximate and their sources still need checking.
- Recipes come from EXAONE 3.5 2.4B through Ollama, chosen over gemma3:1b, qwen2.5:1.5b and qwen2.5:3b for the quality of dish names. The prompt lists the safe items, seasonings removed per condition and cooking guidance; suggestions that use a forbidden or missing item are dropped, and a recipe that mentions an X item is rejected.
- Response time, measured on a laptop: suggestions 10 to 17 s, recipes 15 to 21 s; it may be slower on the Pi. Repeated inputs reuse a cache.
- The demo users and their conditions were made up for the demonstration. This is a course demo, not medical advice.

## Communication

| Link | Method | Data | Timing |
|---|---|---|---|
| Face Pi → server | SSH file write | one label line | when the confirmed person changes; server polls every 1 s |
| Server ← food Pi | HTTP GET | `food_result.json` | every 1 s; marked stale after 5 s without change |
| Server → screen | WebSocket | user, inventory, O/X, suggestions, recipe | on change, at least 0.2 s apart |
| Screen → server | HTTP POST | request text, recipe choice, manual entry | on user input |

---

## 한국어 요약

대학 NPU 온디바이스 AI 수업의 3인 팀 최종 과제다(2026년 11월). 냉장고 앞에 선 사람을 얼굴로 알아보고, 넣고 뺀 과채류 15종을 세고, 가상 시연 사용자의 질환·복용 약·알레르기에 예시 규칙을 적용해 재료마다 O/X를 표시한 뒤(교육용 시연이며 의료 조언이 아님), O인 재료로 요리와 레시피를 로컬 LLM으로 추천한다. 라즈베리파이 5 세 대(각각 Hailo-8L NPU)에서 모두 처리하므로 카메라 영상과 건강정보가 기기 밖으로 나가지 않는다.

- 얼굴 파이(팀원): 사전학습 SCRFD + ArcFace를 INT8 HEF로 실행, 등록자 2명과 외부인을 포함한 30장 시험에서 정확도 100%, 1장 17.9 ms. 성별이 다른 2명이라 쉬운 조건이고 옆얼굴·역광은 시험하지 않았다.
- 음식 파이(작성자, 이 저장소): YOLOv8s 15종, Open Images 낱개 사진 13종(가지·양파 없음) mAP50 58.8%, HEF·ONNX 일치 98%, NPU 18.7 ms(CPU 391 ms), 전체 30 FPS. 일치율·속도·FPS는 제출 요약 수치이고 측정 기록은 저장소에 없다. 실제 냉장고와 실물로는 평가하지 않았다(휴대폰 화면 사진으로 시험).
- 서버 파이(팀원): FastAPI + MariaDB, 규칙 기반 O/X 판정, Ollama EXAONE 3.5 2.4B로 요리 추천과 레시피.

얼굴 파이와 서버 파이 코드는 팀원 소유라 이 저장소에 없다. 위 수치는 팀 공동 요약 문서에서 옮겼다. 시연 사용자의 질환 설정은 가상이며, 교육용 시연이고 의료 조언이 아니다.
