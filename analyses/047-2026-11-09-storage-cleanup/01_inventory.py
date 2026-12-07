"""Read-only Windows storage inventory for the authorized November cleanup."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path(__file__).resolve().parent
LONG_ROOT = Path(chr(92) * 2 + '?' + chr(92) + str(ROOT))
API = ctypes.WinDLL('kernel32', use_last_error=True)
GET_SIZE = API.GetCompressedFileSizeW
GET_SIZE.argtypes = [ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_ulong)]
GET_SIZE.restype = ctypes.c_ulong


def allocated(path: Path) -> int:
    high = ctypes.c_ulong()
    ctypes.set_last_error(0)
    low = GET_SIZE(str(path), ctypes.byref(high))
    error = ctypes.get_last_error()
    if low == 0xFFFFFFFF and error:
        raise OSError(error, str(path))
    return (high.value << 32) + low


def main() -> None:
    started = time.monotonic()
    tracked = set(subprocess.check_output(
        ['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0'))
    summaries: dict[str, list[int]] = {}
    files = []
    errors = []
    links = []
    seen = set()
    stack = [LONG_ROOT]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = Path(entry.path)
                    rel = path.relative_to(LONG_ROOT).as_posix()
                    try:
                        stat = entry.stat(follow_symlinks=False)
                        if entry.is_symlink() or stat.st_file_attributes & 0x400:
                            links.append(rel)
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(path)
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        physical = allocated(path)
                        actual = os.stat(path, follow_symlinks=False)
                        identity = (actual.st_dev, actual.st_ino)
                        unique = 0 if identity in seen else physical
                        seen.add(identity)
                        parts = rel.split('/')
                        keys = ['.', parts[0]]
                        if len(parts) > 2 and parts[0] in ('runs', 'tmp', '.tmp'):
                            keys.append('/'.join(parts[:2]))
                        for key in dict.fromkeys(keys):
                            row = summaries.setdefault(key, [0, 0, 0])
                            row[0] += stat.st_size
                            row[1] += unique
                            row[2] += 1
                        files.append({'path': rel, 'bytes': stat.st_size,
                                      'allocated': physical, 'mtime_ns': actual.st_mtime_ns,
                                      'links': actual.st_nlink, 'inode': actual.st_ino,
                                      'tracked': rel in tracked})
                    except OSError as error:
                        errors.append([rel, str(error)])
        except OSError as error:
            errors.append([str(directory), str(error)])
    output = AUDIT / 'working' / (sys.argv[1] if len(sys.argv) > 1 else 'inventory.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {'disk': shutil.disk_usage(ROOT)._asdict(), 'summaries': summaries,
              'files': files, 'errors': errors, 'reparse_paths_skipped': links,
              'seconds': round(time.monotonic() - started, 2)}
    output.write_text(json.dumps(result), encoding='utf-8')
    print(json.dumps({'output': str(output.relative_to(ROOT)), 'files': len(files),
                      'logical_GiB': summaries['.'][0] / 2**30,
                      'allocated_GiB': summaries['.'][1] / 2**30,
                      'free_GiB': result['disk']['free'] / 2**30,
                      'errors': len(errors), 'seconds': result['seconds']}), flush=True)


if __name__ == '__main__':
    main()
