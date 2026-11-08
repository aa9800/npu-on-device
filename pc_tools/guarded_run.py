"""Test helper: forbid Python socket APIs for one local command.

This is a process-only test, not an OS firewall or native traffic capture.
"""
import argparse
from pathlib import Path
import runpy
import socket
import sys
from common import write_json, configure_console


def main():
    configure_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('script', type=Path)
    args, rest = parser.parse_known_args()
    if args.report.exists():
        parser.error('Choose a new report path')
    calls = []

    def blocked(method):
        def deny(*a, **kw):
            calls.append(method)
            raise RuntimeError(f'Python network access forbidden in this test: {method}')
        return deny

    socket.socket.connect = blocked('socket.connect')
    socket.socket.connect_ex = blocked('socket.connect_ex')
    socket.create_connection = blocked('socket.create_connection')
    socket.getaddrinfo = blocked('socket.getaddrinfo')
    sys.argv = [str(args.script)] + rest
    code = 0
    try:
        runpy.run_path(str(args.script), run_name='__main__')
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 2)
    except Exception:
        code = 2
        raise
    finally:
        write_json(args.report, {'command_exit_code': code,
                   'python_network_attempts': len(calls), 'blocked_methods': calls,
                   'scope': 'Python socket APIs only; no OS/network settings modified',
                   'passed': code == 0 and not calls})
    raise SystemExit(code if code else (3 if calls else 0))


if __name__ == '__main__':
    main()
