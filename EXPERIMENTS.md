# 추가 실험 — 낮은 학습률 미세조정(V3, 완료)

2026-11-08 사용자 "더 할 것이 있으면 작업이나 학습" 승인에 따라 같은 YOLOv8n 15종을 추가 시험한다. V2 최종 모델/데이터/ZIP을 보존한다. V3는 모델 추가 학습 단계 이름이며 데이터 라벨/분할을 바꾸는 작업이 아니다.

## 근거·사전 고정 계획

V2는 optimizer=auto에서 초기SGD lr0=0.01을 골랐고, CSV상 학습률이0.00333→0.00660→0.00980으로 커질 때 검증 성능이 낮아졌다. 인과관계는 아직 확정하지 않았다. 설치된Ultralytics8.3.161 trainer.py에서 auto가lr0를무시하는코드를직접확인했다. [고정 버전 소스](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/engine/trainer.py), [공식 학습 인자](https://docs.ultralytics.com/modes/train/).

- 시작점: V2 best.pt SHA256 `359832a4249a6b678126df97ec54dc04e091d642090e09a68979faeca6ee0616`.
- 데이터: 같은V2 train7208/val1410/test1273/calib1024; 클래스ID0~14·라벨·분할·이미지 유지.
- 설정: SGD lr0=0.001, momentum0.9, lrf0.01, warmup_epochs3, warmup_bias_lr0.0. 최대30epoch/patience10/batch8/640/FP32/workers4/seed0/deterministicTrue. 나머지기본증강은train에만적용한다.
- 선행1epoch학습+ONNX gate를통과한뒤, 시험가중치를버리고같은V2best에서본학습을시작한다.
- **선택 규칙 사전 고정:** 기존/후보를동일val1410장·GPU FP32·batch16·640/conf0.001/NMS IoU0.7/max_det300/rectFalse로평가한다. 후보fitness(0.1×mAP50+0.9×mAP50-95)가기존보다1e-6초과높을때만교체한다. 같거나낮으면V2를유지한다. 학습중best선택과조기종료도val만사용한다. test수치는선택에쓰지않는다.
- 기존모델의새standalone val기준: mAP50 33.19387%,mAP50-95 19.57452%,fitness0.2093645301. 이전학습CSV검증값과섞어비교하지않는다.
- test는선택확정후기존1273장에서최종PT/ONNX/COCO5를평가한다. 이미V1라벨정정때표본을보았으므로완전블라인드외부평가는아니다.
- 추가설치/다운로드/로그인/VM·파이접속없음. 실행파일·로그·체크포인트·사전계획은 `C:/fridge_project/v3/`에보관한다.

## 실제 상태

새설정SGD의전체3개parameter-group초기학습률0.001/momentum0.9를직접확인했다. 1epoch학습·검증149.61초와ONNX gate를통과했다. 23epoch에서정상조기종료했고best13epoch후보를동일val로비교해채택했다. 최종평가도완료했다. 기존V2모델/로그/ZIP은보존한다.

## 최종 판정 — 2026-11-09 KST

- 완료23epoch/best13epoch. val1410장 같은조건의fitness **0.209364530→0.218897171**로 사전규칙을 통과해V3를채택했다. val mAP50 **33.19→34.42%**, mAP50-95 **19.57→20.50%**. 선택시각은11월8일23:58KST로 test보다앞선다.
- 선택후고정test1273장/CPU/FP32/640/batch1/conf0.001/NMS IoU0.7/max_det300에서 mAP50 **33.33889→33.55209%**, mAP50-95 **19.33428→19.71610%**. 평균개선은작으며일부클래스는하락했다. 이점수로후보를다시선택/튜닝하지않았다.
- COCO5종 같은test/GPU FP32비교: 평균AP50 **47.64→47.93%**, AP50-95 **30.43→31.01%**. 사과AP50-95는소폭하락했다.
- V3학습·검증1298.07초, torch할당peak3140058624bytes/예약peak5031067648bytes. 1epoch시험149.61초는별도다.
- ONNX checker/전체test비교완료, 최대mAP차이0.000024%p미만. calib고정24입력에서PT/ONNX500검출모두같은클래스IoU≥0.95매칭. reference생성의list배치오류는한장씩추론해수정했으며최종모델/전체test평가와무관하다.
- 최종모델은 `C:/fridge_project/v3/deliverables/`, calib는기존V2그대로다. 헤드말단6개실제노드와정합성입력을VM_CHECK/metadata에기록했다. HEF/파이성공은미확인이다.
