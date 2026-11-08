# 노트북 VM에서 ONNX → HEF를 확인하는 순서

대상은 **HAILO8L / hailo8l, 15클래스**다. 이 문서는 다음 담당자를 위한 초안이며, 집PC에서 VM·파이에 접속하거나 HEF를 생성하지 않았다. 최종 채택 모델·실제 정확도는 RESULTS.md와 EXPERIMENTS.md를 먼저 확인한다.

## 옮길 파일

`C:/fridge_project/v3/handoff_fridge15_hailo8l.zip`에 최종best.onnx/best.pt/data.yaml/classes.json, calib1024JPEG, 환경·출처·결과 문서와 비교용 hef_reference를 넣는다. 공개 학습 원본 전체와 가상환경은 옮기지 않는다. ZIP의 실제 크기·SHA256은 집PC의 `v3/metadata/transfer_archive.json`, 내부 파일 해시는SHA256SUMS.json을 본다. ZIP이 준비됐는지는 STATE.md를 확인한다.

## 1. 실제 장치와 컴파일 타깃 확인

사용자가 확인한 장치는HAILO8L이며 Hailo-8용HEF와 호환된다고 가정하지 않는다. 실제 장치에서 `hailortcli fw-control identify`로 아키텍처를 확인하고, 노트북VM에서는 기존 DFC3.33/ModelZoo2.17 환경을 사용한다. 새 환경/드라이버 설치는 이 문서의 작업에 포함하지 않는다.

## 2. ONNX를 파싱·컴파일

ONNX는 static FP32 입력images[1,3,640,640], 출력output0[1,19,8400], opset11, NMS미포함이다. 최종 모델의체크섬은RESULTS에기록한다.

```bash
hailomz parse yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l
hailomz compile yolov8n --ckpt /work/fridge/best.onnx --hw-arch hailo8l --classes 15 --calib-path /work/fridge/calib
```

위 명령의 실제 성공은 확인 못함이다. parser가 검출헤드 말단을 요구하면 최종ONNX에기록된실제노드이름을확인하고ModelZoo2.17의yolov8n설정과대조한다. 다른버전의노드이름을그대로복사하지않는다. 컴파일설정의클래스수15와classes.json순서를함께유지한다.

Model Zoo 공개소스의릴리스태그는 `v2.17`이다(설치버전표기2.17.0과구분). 기본ALLS에/255정규화가포함됨을다시확인했다. `--classes 15`가실제NMS설정에반영됐는지로그와컴파일설정을확인한다. 사용자지정ALLS를추가하면classes플래그처리가달라질수있으므로 [research_notes.md의변환함정](research_notes.md)을함께본다.

calib는1024개JPEG/713분할그룹이며312장이한BD영상이다. 파프리카9장과실제냉장고시점부족이라는한계가있다. 반복사진복제로개수를늘리지않는다.

## 3. 고정 입력 24장으로 출력 비교

전달물의 `hef_reference/images/`는calib에서골라미리letterbox처리한640×640PNG24장이다. 이사진들은학습/val/test에포함되지않으며참고정답기반성능평가용이아니다. 실제파일/출처해시·원본크기·클래스범위는reference_manifest.json에기록한다. 기대검출은expected_pt.json/expected_onnx.json이다.

- 고정 전처리: 원본JPEG를OpenCV로읽고Ultralytics LetterBox640(autoFalse,scale_fillFalse,scaleupTrue,centerTrue,빈영역114) 후PNG로저장했다. ONNX추론시RGB/NCHW/FP32와1/255정규화를사용한다. PNG는이미640이므로다시비율을바꾸지않는다.
- **HEF 입력의dtype·RGB채널순서·HEF내장정규화 여부는실제설정으로확인**한다. ONNX의/255를HEF에그대로중복적용하지않는다. 이부분은집PC에서검증하지않았다.
- 비교용후처리: confidence0.25,클래스별NMS IoU0.7,max_det300. test의AP계산용conf0.001과용도가다르다. HEF내NMS/호스트NMS중실제로사용한설정을기록한다. HEF의클래스별/전체검출수제한도확인하고UL의max_det300과같다고가정하지않는다.
- 기대좌표는준비된640PNG위의**xyxy픽셀좌표**,ID0~14와confidence다. HEF가정규화좌표나yxyx등다른형식을내면실제출력포맷을확인한뒤같은표현으로환산한다. 출력형식을추측하지않는다.
- PT/ONNX의동일클래스IoU≥0.95매칭검사는float변환정합성점검이며양자화HEF의합격기준이아니다. 양자화에서는검출수·점수·좌표가달라질수있다. 이24장결과를정확도나실제냉장고성능으로보고하지않는다.

집PC에서 이24장의 PT/ONNX 검출500개가 모두 같은클래스 IoU≥0.95로 대응됨을 확인했다. 실제 요약은 `metadata/hef_reference_summary.json`에 있다. 원본라벨기준15종이 입력에포함됐다는뜻이며 모델이15종을모두잘인식했다는뜻은아니다.

정적ONNX는batch1이므로 한파일씩추론한다. 실제사용8.3.161에서는 `predict(source=이미지리스트,batch=1)`도24장을한배치로묶어오류가났고, 파일명을하나씩전달해수정했다. 전체test평가에는이오류가없었다. 실제검출헤드말단6개후보노드는 `metadata/selected_onnx_graph.json`에기록했다. 이목록이모든DFC설정에서그대로성공한다는보장은아니다.

## 4. 차이가 있으면 원인을 분리

먼저같은PNG·같은클래스순서·같은기하변환·채널순서·정규화·좌표계·NMS를맞춘다. 그다음양자화전후/HEF와ONNX를비교한다. 실제정확도를재려면고정test1273장과정답18442상자로별도평가하고조건을기록한다. calib24장참고출력을GT로사용하지않는다.

최종단계는파이IMX708실영상의인식/FPS·지연·손가림·입출고검증이다. 이모든HEF·파이검증은아직미수행이다.

## 근거

- [Hailo Model Zoo v2.17.0](https://github.com/hailo-ai/hailo_model_zoo/tree/v2.17)
- [공식 YOLOv8 학습 안내](https://github.com/hailo-ai/hailo_model_zoo/tree/v2.17/training/yolov8)
- [사용한 Ultralytics8.3.161 LetterBox 구현](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/data/augment.py)

정확한집PC실행근거는ENV/RESULTS와로컬metadata/logs에보존한다. 문서의명령초안과실제컴파일성공을구분한다.

## 집 PC에서 준비한 실행형 검사 도구 — 2026-11-09

[PC_TOOLS.md](PC_TOOLS.md)에소형도구ZIP과실행법을추가했다. inspect_model.py로실제ONNX규격/클래스를, verify_zip.py로전달파일SHA256/CRC를, compare_outputs.py로실제출력차이를검사한다. 실제HEF출력은없고Hailo SDK원시텐서어댑터도미구현이다. VM/파이에서후처리출력을JSON records(image,width,height,xyxy,confidence,class_id)로저장해야한다. 실제좌표형식을확인해yxyx/정규화변환을명시하며누락이미지·ID오류를조용히무시하지않는다. 준비한툴의PC검증은HEF컴파일·양자화성공이나GT기반정확도를뜻하지않는다. 완료정리후속지시에따라소형도구소스는pc_tools/에관리하고모델/데이터는별도전달한다.
