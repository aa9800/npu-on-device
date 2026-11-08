"""Run the shipped24-image example locally without downloading anything."""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import uuid
from common import default_project_root, configure_console


def main():
    configure_console()
    root = Path(__file__).resolve().parent
    project = default_project_root()
    default_source = project / 'v3/deliverables/hef_reference/images'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=project, help='Existing model/environment root; does not install anything')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--classes', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['cpu', '0'], default='cpu')
    args = parser.parse_args()
    project = args.project_root.expanduser().resolve()
    default_source = project / 'v3/deliverables/hef_reference/images'
    args.source = args.source or default_source
    args.model = args.model or project / 'v3/deliverables/best.onnx'
    args.classes = args.classes or project / 'v3/deliverables/classes.json'
    python = project / '.venv-fridge/Scripts/python.exe'
    if not python.is_file():
        parser.error('Approved home-PC .venv-fridge not found; use individual tools with an existing compatible interpreter')
    output = args.output or root / 'runs' / (
        'demo_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6])
    command = [str(python), str(root / 'infer_images.py'), '--model', str(args.model),
               '--classes', str(args.classes), '--source', str(args.source),
               '--output', str(output), '--device', args.device]
    subprocess.run(command, check=True)
    if args.source.resolve() == default_source.resolve():
        subprocess.run([str(python), str(root / 'compare_outputs.py'),
                        '--reference', str(default_source.parent / 'expected_onnx.json'),
                        '--actual', str(output / 'predictions.json'),
                        '--classes', str(args.classes), '--image-width', '640',
                        '--image-height', '640', '--report', str(output / 'reference_comparison.json'),
                        '--match-iou', '.95'], check=True)
    print(f'Open annotated images: {output / "annotated"}')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode)
