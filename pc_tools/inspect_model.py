"""Read-only preflight for this project's static YOLOv8n ONNX."""
import argparse
import ast
from pathlib import Path
from common import NAMES, check_classes, sha256, write_json, configure_console


def inspect(path, classes):
    import onnx
    path = Path(path).resolve(strict=True)
    check_classes(classes)
    if path.suffix.lower() != '.onnx':
        raise ValueError('inspect_model accepts an existing .onnx file')
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    shape = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise ValueError('Expected one input and one output')
    inp, out = model.graph.input[0], model.graph.output[0]
    if shape(inp) != [1, 3, 640, 640] or shape(out) != [1, 19, 8400]:
        raise ValueError(f'Unexpected static shapes: {shape(inp)} -> {shape(out)}')
    if inp.type.tensor_type.elem_type != 1 or out.type.tensor_type.elem_type != 1:
        raise ValueError('Expected FP32 ONNX input and output')
    if not any(x.domain == '' and x.version == 11 for x in model.opset_import):
        raise ValueError('Expected default-domain opset 11')
    props = {p.key: p.value for p in model.metadata_props}
    names = ast.literal_eval(props.get('names', 'None'))
    if not isinstance(names, dict) or {str(k): v for k, v in names.items()} != {
            str(i): n for i, n in enumerate(NAMES)}:
        raise ValueError('ONNX names metadata does not match classes.json')
    convs = [n.name for n in model.graph.node
             if n.op_type == 'Conv' and '/model.22/' in n.name]
    return {'status': 'passed', 'path': str(path), 'bytes': path.stat().st_size,
            'sha256': sha256(path), 'checker': 'passed',
            'input': {'name': inp.name, 'shape': shape(inp), 'dtype': 'float32'},
            'output': {'name': out.name, 'shape': shape(out), 'dtype': 'float32'},
            'opset': 11, 'classes': NAMES, 'head_conv_nodes': convs,
            'hef_compile_verified': False}


def main():
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--classes', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Report exists; choose a new filename')
    try:
        result = inspect(args.model, args.classes)
        write_json(args.report, result)
    except Exception as exc:
        parser.exit(2, f'ERROR: {type(exc).__name__}: {exc}\n')
    print(f'ONNX preflight passed: {result["sha256"]}')


if __name__ == '__main__':
    main()
