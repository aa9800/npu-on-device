"""Verify an existing project ZIP in place; no extraction or installation."""
import argparse
from pathlib import Path
import hashlib
import json
import re
import zipfile
from common import relative_name, reject_constant, sha256, write_json, configure_console


def verify(path):
    with zipfile.ZipFile(path) as archive:
        members = [i for i in archive.infolist() if not i.is_dir()]
        names = [relative_name(i.filename) for i in members]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate ZIP member names')
        if sum(i.file_size for i in members) > 2 * 1024 ** 3:
            raise ValueError('Expanded ZIP exceeds this tool limit (2GiB)')
        manifest = json.loads(archive.read('SHA256SUMS.json').decode('utf-8-sig'),
                              parse_constant=reject_constant)
        if not isinstance(manifest, dict):
            raise ValueError('Invalid SHA256SUMS.json')
        for name in manifest:
            relative_name(name)
        if set(manifest) != set(names) - {'SHA256SUMS.json'}:
            raise ValueError('Manifest/member file sets differ')
        info = {m.filename: m for m in members}
        for name, expected in manifest.items():
            if (not isinstance(expected, dict)
                    or not re.fullmatch(r'[0-9a-f]{64}', str(expected.get('sha256', '')))
                    or type(expected.get('bytes')) is not int
                    or expected['bytes'] != info[name].file_size):
                raise ValueError(f'Invalid size/hash manifest entry: {name}')
            digest = hashlib.sha256()
            with archive.open(name) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            if digest.hexdigest() != expected['sha256']:
                raise ValueError(f'File checksum mismatch: {name}')
        return {'status': 'passed', 'archive': str(Path(path).resolve()),
                'bytes': Path(path).stat().st_size, 'sha256': sha256(path),
                'manifest_files_verified': len(manifest),
                'calib_jpegs': sum(n.startswith('calib/') and n.endswith('.jpg') for n in names),
                'reference_pngs': sum(n.startswith('hef_reference/images/') and n.endswith('.png') for n in names),
                'verification': 'Every listed file SHA256/size and ZIP stream CRC checked',
                'hef_compile_verified': False}


def main():
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--expected-sha256', help='Optional trusted archive digest from your handoff receipt')
    args = parser.parse_args()
    try:
        if args.report.exists():
            raise ValueError('Report exists; choose a new filename')
        report = verify(args.zip.resolve(strict=True))
        if args.expected_sha256 and report['sha256'] != args.expected_sha256.lower():
            raise ValueError('Archive digest differs from the supplied trusted SHA256')
        write_json(args.report, report)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, RuntimeError) as exc:
        parser.exit(2, f'ERROR: {exc}\n')
    print(f'ZIP verified: {report["manifest_files_verified"]} files, {report["sha256"]}')


if __name__ == '__main__':
    main()
