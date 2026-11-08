"""Small shared helpers; never download or install anything."""
from pathlib import Path, PurePosixPath, PureWindowsPath
import hashlib
import json
import math
import os
import sys

NAMES = ['apple', 'banana', 'orange', 'broccoli', 'carrot', 'tomato',
         'cucumber', 'eggplant', 'bell_pepper', 'lemon', 'strawberry',
         'mushroom', 'potato', 'onion', 'cabbage']


def reject_constant(value):
    raise ValueError(f'Non-finite JSON number: {value}')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),
                      parse_constant=reject_constant)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding='utf-8')
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_classes(path):
    value = read_json(path)
    expected = {str(i): n for i, n in enumerate(NAMES)}
    if value != expected:
        raise ValueError('classes.json must contain the approved IDs 0..14 in order')
    return expected


def relative_name(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ValueError('Image/member name must be a nonempty relative POSIX path')
    path = PurePosixPath(value)
    if (path.is_absolute() or PureWindowsPath(value).drive
            or any(p in ('..', '.') for p in value.split('/'))
            or ':' in value or '//' in value or '\x00' in value):
        raise ValueError(f'Unsafe relative name: {value!r}')
    return path.as_posix()


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{label} must be finite')
    return value


def default_project_root():
    """Locate existing artifacts only; never fetch models or create an environment."""
    explicit = os.environ.get('FRIDGE_PROJECT_ROOT')
    if explicit:
        return Path(explicit).expanduser().resolve()
    sibling = Path(__file__).resolve().parent.parent
    if (sibling / 'v3/deliverables/best.onnx').is_file():
        return sibling
    home_pc = Path('C:/fridge_project')
    if os.name == 'nt' and (home_pc / 'v3/deliverables/best.onnx').is_file():
        return home_pc
    return sibling


def configure_console():
    """Use UTF-8 for piped Windows CLI output, without changing OS settings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
