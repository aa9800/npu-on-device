# 집 PC 추론·출력 비교 도구

완성된 YOLOv8n 15종 모델을 사진에 실행하고, ONNX/PT 및 나중의 HEF 출력 차이를 확인하는 **오프라인 일괄처리 도구**다. 모델·클래스·데이터를 바꾸지 않으며 실시간 입출고 트래커는 구현하지 않았다.

## 가장 쉬운 실행

PowerShell에서 아래 한 줄을 실행한다. 설치 명령이 아니다.

```powershell
& 'C:/fridge_project/.venv-fridge/Scripts/python.exe' 'C:/fridge_project/pc_tools/run_demo.py'
```

기본 제공 사진24장을 ONNX/CPU로 인식하고, 매번 새 `pc_tools/runs/demo_날짜_식별자/`를 만든다.

- `annotated/`: 클래스·점수·상자를 표시한 사진24장.
- `predictions.json`: 이미지별 크기·검출 상자·점수·ID·파일해시.
- `reference_comparison.json`: 기존 ONNX 출력과의 대응 결과.
- `run.json`: 완료/실패·실행 조건. 기존 결과는 덮어쓰지 않는다.

내 사진 폴더를 쓰려면 같은 명령 뒤에 `--source 'C:/내사진폴더'`를 붙인다. 카메라·URL·영상 입력은 지원하지 않는다. 폴더의 하위 폴더까지 처리하려면 개별 infer_images.py의 `--recursive`를 사용한다. 기본값은 confidence0.25/NMS IoU0.7/max_det300/640/FP32/batch1이다. ONNX가정적batch1이므로 한파일씩추론한다.

GPU에서는 `--model 'C:/fridge_project/v3/deliverables/best.pt' --device 0`을 붙인다. 승인 환경의 onnxruntime은CPU버전이므로 ONNX에GPU를지정하면오류로안내한다. Python/패키지 추가 설치나 드라이버 변경은 하지 않는다.

## 개별 도구

- `infer_images.py`: 로컬사진→JSON/표시사진. 클래스ID0~14를검사하고 ONNX는모양/자료형/메타데이터도확인한다. 손상사진은건너뛰어성공처리하지않고실패로기록한다.
- `inspect_model.py`: ONNXchecker, opset11, FP32 static입력[1,3,640,640]/출력[1,19,8400], 클래스이름순서를검사한다. HEF컴파일검증이아니다.
- `compare_outputs.py`: 같은이미지·같은클래스의상자를일대일대응시키고IoU/점수차이/누락을기록한다. 출력순서가달라도비교하며누락이미지·잘못된좌표·ID·NaN은거부한다.
- `verify_zip.py`: 압축을풀지않고모든파일의크기·SHA256·ZIP CRC를검사한다. `--expected-sha256`에신뢰한별도해시를주면전체ZIP해시도대조한다.

각 도구에 `--help`를 주면 전체 인자가 나온다. 실행은 위에서 쓴 기존 .venv-fridge의python으로한다.

예: 기존V3모델전달ZIP 검사

```powershell
& 'C:/fridge_project/.venv-fridge/Scripts/python.exe' 'C:/fridge_project/pc_tools/verify_zip.py' --zip 'C:/fridge_project/v3/handoff_fridge15_hailo8l.zip' --report 'C:/fridge_project/pc_tools/new_zip_check.json' --expected-sha256 d16f4ac170f1cb9011df937782fff4ee4ab8286738b6cb5daeb651e565d19821
```

리포트 파일이 이미 있으면 다른 이름을 사용한다.

## HEF 출력 비교에 사용할 형식

도구는HEF를실행하거나기기에접속하지않는다. VM/파이담당자가 **실제후처리출력**을JSON으로저장한뒤비교한다. 존재하지않는HEF결과를만들어넣지않았다.

JSON최상위의`records`는이미지별목록이다. 각항목에는`image`(입력파일상대이름),`width`,`height`,`xyxy`(상자4좌표목록),`confidence`(0~1점수목록),`class_id`(정수0~14목록)가있다. 검출이없는사진도빈배열로포함한다. image는상대경로이며하위폴더구분은/를쓴다. 절대경로·../·중복ID는거부한다. 실제예시는기본데모의predictions.json을본다.

기준24PNG는640×640이다. 기존expected_onnx.json에는크기필드가없어다음명령에서명시한다.

```powershell
& 'C:/fridge_project/.venv-fridge/Scripts/python.exe' 'C:/fridge_project/pc_tools/compare_outputs.py' --reference 'C:/fridge_project/v3/deliverables/hef_reference/expected_onnx.json' --actual 'C:/실제출력/hef_results.json' --classes 'C:/fridge_project/v3/deliverables/classes.json' --image-width 640 --image-height 640 --match-iou 0.95 --report 'C:/fridge_project/pc_tools/new_hef_comparison.json'
```

실제출력이0~1정규화yxyx라면 `--actual-normalized --actual-box-format yxyx`를붙인다. 실제출력포맷을확인한경우에만쓴다. NMS의빈패딩상자는실제유효개수에맞춰제거하고기록한다. Hailo SDK의원시텐서→이JSON을만드는어댑터는아직없다.

`--match-iou 0.95`는float변환정합성확인에쓴값이다. HEF의합격기준으로정한것은아니다. `--require-all`은미대응검출이있을때exit3을내는선택적회귀검사다. 일반비교는리포트를만들고, 누락/추가검출이있어도그사실을그대로기록한다.

## 해석과 범위

미검출은물체가없다는보장이아니다. 15종밖의식재료를자동으로미확인상자로찾는OOD검출, 알레르기·날짜·입출고판정은포함하지않는다. 이도구가출력하는일치도는GT정확도/mAP/알레르기안전성/실제냉장고성능을뜻하지않는다.

Ultralytics8.3.161에YOLO_OFFLINE=true/YOLO_AUTOINSTALL=false를적용하고설정은pc_tools/runtime_config에격리한다. Python소켓호출을차단한실제실행에서네트워크시도0건을확인했다. 이검사는Python수준이며OS전체/네이티브라이브러리트래픽감사를뜻하지않는다. 방화벽/시스템/드라이버설정은바꾸지않았다.

기존패키지를사용한다: torch2.7.1+cu128,ultralytics8.3.161,numpy1.26.4,scipy1.17.1,onnx1.16.1,onnxruntime1.22.1,opencv4.11.0.86. 새환경설치는이도구의작업범위가아니다. Ubuntu/파이실행은미검증이다.

스레드 인자 `--threads 8`은PyTorch CPU에만적용된다. ONNX Runtime은별도스레드풀을쓰며실제세션은CPUExecutionProvider/intra_op_num_threads0(자동설정)이었다. 실행JSON에이구분을기록한다.

## 직접 수행한 검사

- 실제24장: ONNX/CPU·PT/CPU·PT/RTX5070 각각500검출. 동일클래스IoU≥0.95에서500개모두대응.
- 세실행모두Python소켓호출시도0건. 이번실행전후공용AppData/Ultralytics/settings.json SHA256동일.
- 구조/변환/오류단위검사15개통과. 수정된검사입력은음성단위검사용이며실제추론/HEF결과로보고하지않았다.
- 기존결과덮어쓰기방지,누락모델·손상사진실패,실제한사진의confidence1.0으로검출0개인경우빈레코드보존을확인. confidence1.0은기능검사용이며운영권장값이아니다.
- V3 ZIP1106파일의SHA256/크기/CRC검사통과. 모델·클래스·이미지·학습성과는변경하지않았다.

실행조건과검증요약은verification_summary.json을본다. 저장된실행시간은작은기능검사에서준비/저장등이포함된값이며표준속도벤치마크나파이FPS가아니다.

## 참고

[Ultralytics 예측문서](https://docs.ultralytics.com/modes/predict/), [사용8.3.161 오프라인설정구현](https://github.com/ultralytics/ultralytics/blob/v8.3.161/ultralytics/utils/__init__.py), [SciPy 일대일대응 API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).

## Git 저장소에서 실행하기

작은 실행코드와 버전/검증요약도 저장소의 pc_tools/에 포함했다. 모델·데이터·가상환경은 포함하지 않는다. 저장소 폴더에서 PowerShell로 실행한다.

```powershell
& 'C:/fridge_project/.venv-fridge/Scripts/python.exe' './pc_tools/run_demo.py' --project-root 'C:/fridge_project'
```

--project-root는이미모델과기존가상환경이있는폴더다. 기본탐색순서는FRIDGE_PROJECT_ROOT환경변수가있으면그경로,도구옆의모델폴더,집Windows의C:/fridge_project다. 새설치/다운로드는하지않고파일이없으면오류로안내한다. 명시한--project-root가우선한다.

검사실행: `C:/fridge_project/.venv-fridge/Scripts/python.exe -m unittest discover -s pc_tools -p test_tools.py -v`. 실제모델전달물의reference사진/JSON이있어야하며없는경우검사를성공으로넘기지않는다. 다른경로라면실행프로세스의FRIDGE_PROJECT_ROOT를지정한다. run_demo의기본출력pc_tools/runs와runtime_config는Git에서제외했다. 한글경로로그는프로세스의UTF-8출력으로처리하며OS코드페이지를바꾸지않는다.
