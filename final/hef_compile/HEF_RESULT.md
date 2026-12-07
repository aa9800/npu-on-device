# 2026-11-14 KST — V5 YOLOv8s Hailo-8L compile

- Compiled locally from the V5-s ONNX (SHA256 b4834e4cc843a06d8b890411f5819ec9c153730933c3524bfc8a5e3a683fefdb). Source model, calibration images and reference files verified against the source manifest.
- The course Drive archive was 9,292,249,255 bytes. The extracted Hailo-8/8L suite image passed ZIP member CRC. Docker Desktop failed while initializing its local Secrets Engine socket. A separate Docker 29.1.3 engine in WSL2 Ubuntu 24.04 was used, with an offline container and job-local storage. The initial container run hit an output-folder permission error. The retry used a new output folder owned by the existing image user.
- DFC 3.33.0, Model Zoo 2.17.0, HailoRT 4.23.0. CPU-only. Generic yolov8s ALLS, no compiler optimization max and no --performance. Model optimization selected level 0 without GPU. Calibration folder held 1,024 images; DFC reported 64 used.
- Command: hailomz compile yolov8s --ckpt /fridge-model/best.onnx --hw-arch hailo8l --calib-path /fridge-calib --classes 15
- Successful command wall time: 495 seconds including parse and optimize, excluding setup and upload. Mapping took 6 minutes 43 seconds. HailoRT parse-hef verified HAILO8L, 4 contexts, UINT8 NHWC 640x640x3, FLOAT32 class-wise NMS with 15 classes, score 0.20, IoU 0.70.
- fridge15_v5s_yolov8s_h8l.hef: 23,168,418 bytes. SHA256 40ac2ef60709075aa33b02752a2577583bbd70906c80a0522e8460465d570751.
- Pi runtime, camera FPS and post-quantization accuracy remain unverified. YOLOv8n was outside this compile request.
