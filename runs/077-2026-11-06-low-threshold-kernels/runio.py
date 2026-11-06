"""Run-local identities; historical runs remain read-only."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DEPS = Path(os.environ.get("RUN077_DEPS", str(REPO)))


def fs(path):
    value = str(Path(path).absolute())
    return Path("\\\\?\\" + value) if os.name == "nt" and not value.startswith("\\\\?\\") else Path(value)


def read(path):
    return json.loads(fs(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with fs(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def record(path, root=ROOT):
    path = Path(path).resolve()
    return {"path": path.relative_to(Path(root).resolve()).as_posix(),
            "bytes": fs(path).stat().st_size, "sha256": sha(path)}


def verify(row, root=ROOT):
    path = (Path(root) / row["path"]).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Path outside input root")
    if fs(path).stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
        raise ValueError("Identity mismatch: " + row["path"])
    return path


def input_path(row):
    if (ROOT / row["path"]).exists():
        return verify(row)
    return verify({**row, "path": row["local_source"]}, REPO)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def event(dest, stage, **fields):
    row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stage": stage, **fields}
    with (dest / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
    write(dest / "status.json", row)
    print(json.dumps(row), flush=True)


def source_identity():
    return [record(p) for p in sorted(ROOT.glob("*.py"))] + [record(ROOT / "config.json")]
