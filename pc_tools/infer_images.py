"""Offline local-image inference using the approved environment and model."""
import os
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parent
os.environ['YOLO_CONFIG_DIR'] = str(TOOL_ROOT / 'runtime_config')
os.environ['YOLO_OFFLINE'] = 'true'
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_VERBOSE'] = 'false'

import argparse
import importlib.metadata
import time
from common import NAMES, check_classes, sha256, write_json, configure_console

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def images_at(source, recursive):
    source = source.resolve(strict=True)
    if source.is_file():
        paths = [source] if source.suffix.lower() in EXTENSIONS else []
        base = source.parent
    else:
        paths = sorted((source.rglob('*') if recursive else source.iterdir()),
                       key=lambda p: p.as_posix())
        paths = [p for p in paths if p.is_file() and p.suffix.lower() in EXTENSIONS]
        base = source
    if not paths:
        raise ValueError('No supported local images found')
    return base, paths


def draw(image, boxes, confidences, classes):
    import cv2
    canvas = image.copy()
    for box, score, cid in zip(boxes, confidences, classes):
        x1, y1, x2, y2 = [round(x) for x in box]
        palette = [(255, 220, 0), (50, 220, 50), (0, 165, 255), (240, 120, 240),
                   (255, 140, 60), (80, 80, 255), (220, 255, 80), (255, 100, 180),
                   (80, 220, 255), (180, 160, 255), (80, 255, 180), (255, 180, 150),
                   (160, 220, 80), (200, 180, 80), (150, 150, 255)]
        color = palette[cid]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f'{NAMES[cid]} {score:.2f}'
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .5, 1)
        tx = max(0, min(x1, canvas.shape[1] - tw - 6))
        ty = max(th + 6, min(y1, canvas.shape[0] - baseline - 2))
        cv2.rectangle(canvas, (tx, ty - th - 5), (tx + tw + 6, ty + baseline),
                      (0, 0, 0), -1)
        cv2.putText(canvas, label, (tx + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run(args):
    if importlib.metadata.version('ultralytics') != '8.3.161':
        raise ValueError('Use the approved .venv-fridge (ultralytics8.3.161); no auto-install')
    import cv2
    import torch
    from ultralytics import YOLO, settings
    from ultralytics.utils import ONLINE
    if ONLINE:
        raise RuntimeError('Ultralytics offline mode was not applied')
    settings.update({'sync': False})
    torch.set_num_threads(args.threads)
    if args.device == '0' and not torch.cuda.is_available():
        raise ValueError('CUDA not available; use --device cpu')
    if args.device == '0' and args.model.suffix.lower() == '.onnx':
        raise ValueError('Approved ONNX Runtime is CPU-only; use --device cpu')
    if args.device == '0':
        torch.cuda.reset_peak_memory_stats()
    model = YOLO(str(args.model), task='detect')
    if {int(k): v for k, v in model.names.items()} != dict(enumerate(NAMES)):
        raise ValueError('Loaded model class order is not the approved 15 classes')
    result = {'schema_version': 1, 'status': 'running',
              'model': {'path': str(args.model), 'sha256': sha256(args.model)},
              'settings': {'imgsz': 640, 'batch': 1, 'half': False,
                           'conf': args.confidence, 'iou': args.iou,
                           'max_det': args.max_det, 'rect': False,
                           'agnostic_nms': False, 'device': args.device,
                           'torch_cpu_threads': args.threads, 'offline': not ONLINE},
              'coordinate_system': 'xyxy_pixels_on_original_image',
              'classes': NAMES, 'records': []}
    if args.model.suffix.lower() == '.onnx':
        session = model.predictor.model.session
        result['settings']['onnxruntime_providers'] = session.get_providers()
        result['settings']['onnxruntime_intra_op_num_threads'] = session.get_session_options().intra_op_num_threads
        result['settings']['onnxruntime_thread_note'] = '0 means runtime automatic setting; not controlled by torch.set_num_threads'
    write_json(args.output / 'run.json', {'status': 'running', 'images': len(args.paths)})
    start = time.perf_counter()
    for i, path in enumerate(args.paths):
        tick = time.perf_counter()
        predictions = model.predict(source=str(path), imgsz=640, rect=False,
                                    batch=1, conf=args.confidence, iou=args.iou,
                                    max_det=args.max_det, half=False,
                                    agnostic_nms=False, device=args.device,
                                    verbose=False, save=False, augment=False)
        if args.device == '0':
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        if len(predictions) != 1 or predictions[0].boxes is None:
            raise RuntimeError(f'Expected one detection result for {path}')
        pred = predictions[0]
        h, w = map(int, pred.orig_shape)
        boxes = pred.boxes.xyxy.cpu().tolist()
        scores = pred.boxes.conf.cpu().tolist()
        ids = pred.boxes.cls.cpu().to(torch.int64).tolist()
        name = path.relative_to(args.base).as_posix()
        record = {'image': name, 'width': w, 'height': h,
                  'source_sha256': sha256(path), 'xyxy': boxes,
                  'confidence': scores, 'class_id': ids,
                  'inference_seconds_including_setup_if_first': elapsed}
        result['records'].append(record)
        if not args.no_annotate:
            dest = args.output / 'annotated' / (name + '.jpg')
            dest.parent.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode('.jpg', draw(pred.orig_img, boxes, scores, ids))
            if not ok:
                raise RuntimeError(f'Could not encode annotation for {path}')
            encoded.tofile(str(dest))
        if (i + 1) % 10 == 0 or i + 1 == len(args.paths):
            print(f'Inferred {i + 1}/{len(args.paths)}', flush=True)
    result['status'] = 'complete'
    result['images'] = len(result['records'])
    result['detections'] = sum(len(r['class_id']) for r in result['records'])
    result['end_to_end_seconds_after_model_load'] = time.perf_counter() - start
    import psutil
    result['process_peak_working_set_bytes'] = getattr(
        psutil.Process().memory_info(), 'peak_wset', None)
    result['gpu_peak_allocated_bytes'] = (torch.cuda.max_memory_allocated()
                                           if args.device == '0' else None)
    result['package_versions'] = {n: importlib.metadata.version(n) for n in
                                  ['torch', 'ultralytics', 'onnxruntime', 'opencv-python']}
    write_json(args.output / 'predictions.json', result)
    write_json(args.output / 'run.json', {k: v for k, v in result.items() if k != 'records'})
    print(f'COMPLETE: {result["images"]} images, {result["detections"]} detections -> {args.output}')


def main():
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--classes', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', '0'], default='cpu')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.7)
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--threads', type=int, default=8,
                        help='PyTorch CPU threads only; ONNX Runtime uses its own defaults')
    parser.add_argument('--recursive', action='store_true')
    parser.add_argument('--no-annotate', action='store_true')
    args = parser.parse_args()
    created = False
    try:
        args.model = args.model.resolve(strict=True)
        if args.model.suffix.lower() not in ('.pt', '.onnx'):
            raise ValueError('Use an existing local .pt or .onnx model')
        if not 0 < args.confidence <= 1 or not 0 < args.iou <= 1:
            raise ValueError('confidence and iou must be in (0,1]')
        if args.max_det <= 0 or not 1 <= args.threads <= 16:
            raise ValueError('max-det must be positive; threads must be 1..16')
        check_classes(args.classes)
        args.base, args.paths = images_at(args.source, args.recursive)
        args.output = args.output.resolve()
        if args.source.is_dir() and (args.output == args.base or args.base in args.output.parents):
            raise ValueError('Keep output outside the source image directory')
        if args.output.exists():
            raise ValueError('Output exists; choose a new directory (nothing overwritten)')
        if args.model.suffix.lower() == '.onnx':
            from inspect_model import inspect
            inspect(args.model, args.classes)
        args.output.mkdir(parents=True, exist_ok=False)
        created = True
        run(args)
    except Exception as exc:
        if created:
            write_json(args.output / 'run.json', {'status': 'failed',
                       'error_type': type(exc).__name__, 'error': str(exc)})
        parser.exit(2, f'ERROR: {type(exc).__name__}: {exc}\n')


if __name__ == '__main__':
    main()
