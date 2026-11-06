"""Verify retained inputs and assemble a small inference-only deployment."""
import argparse
import io
import json
import tarfile
from runio import ROOT, REPO, read, write, sha, record, fs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", action="store_true")
    a = p.parse_args()
    paths = {}
    checkpoints = []
    root31 = REPO / "runs/054-2026-09-24-pythia31m-t2-ph"
    for row in read(root31 / "artifacts/verification.json")["conditions"]:
        condition = row["condition"]["id"]
        folder = root31 / "artifacts/attempts" / row["attempt"] / row["final_checkpoint"]["path"]
        expected = read(root31 / f"latency/artifacts/attempts/final-001-{condition}-r1/manifest.json")["checkpoint_files"]
        kappa = row["condition"]["gate_threshold"]
        checkpoints.append(add_checkpoint(paths, "31m", kappa, folder, expected, row["final_loss"]))
    source70 = read(REPO / "runs/051-2026-09-22-pythia70m-frozen-kernel-grid/provenance/inputs.json")
    for row in source70["checkpoints"]:
        if row["id"] not in ("c00", "c22", "c23", "c24", "c25", "c26"):
            continue
        catalog = "047-2026-09-20-pythia70m-t2-kappa05-optimized-latency" if row["id"] == "c26" else "045-2026-09-20-pythia70m-kernel-grid"
        folder = REPO / "runs" / catalog / row["checkpoint"]
        expected = [{**f, "path": f["path"].rsplit("/", 1)[-1]} for f in row["files"]]
        checkpoints.append(add_checkpoint(paths, "70m", row["dose"], folder, expected, None))
    validation = REPO / "data/tokenized/minipile-pythia-14m-full/validation/tokens.int32.bin"
    v = add(paths, validation, "inputs/validation.int32.bin")
    assert v["sha256"] == "51cd758fda72f14383da30c358a895d0223c0d1d80b31455d2d842c3656d0451"
    train = REPO / "data/tokenized/minipile-pythia-14m-full/train/tokens.int32.bin"
    assert sha(train) == "da82a2ea2e0080c7fd681c7a93b07d3d9ff3d5357a8640895a82d536a1eaf97c"
    sample = ROOT / "inputs/training128.int32.bin"
    sample.parent.mkdir(exist_ok=True)
    with train.open("rb") as handle:
        payload = handle.read(128 * 2048 * 4)
    if sample.exists() and sample.read_bytes() != payload:
        raise ValueError("Existing training sample changed")
    sample.write_bytes(payload)
    t = add(paths, sample, "inputs/training128.int32.bin")
    t.update(parent_sha256=sha(train), source_blocks=[0, 128], purpose="Training-only development/confirmation; not validation")
    reuse = read(REPO / "runs/065-2026-10-07-larger-model-forward-decomposition/provenance/reuse.json")
    for row in reuse["files"]:
        if not row["copy"]["path"].startswith("dependencies/"):
            continue
        source = REPO / row["source"]["path"]
        if record(source, REPO) != row["source"]:
            raise ValueError("Historical source changed: " + str(source))
        paths[row["copy"]["path"]] = source
    lock = REPO / "runs/063-2026-10-07-pythia14m-tile-specialized-kernel/provenance/pip-freeze.txt"
    add(paths, lock, "provenance/pip-freeze.txt")
    for source in (REPO / "src").rglob("*.py"):
        paths["dependencies/repository/" + source.relative_to(REPO).as_posix()] = source
    manifest = {"checkpoints": checkpoints, "validation": v, "training": t,
                "initialization_seed": 1234, "data_order_seed": 1234,
                "training_updates": 712, "new_training_updates": 0}
    write(ROOT / "provenance/inputs.json", manifest)
    write(ROOT / "provenance/dependencies.json", {"files": [
        {"source": record(path, REPO), "destination": name} for name, path in sorted(paths.items())
        if name.startswith("dependencies/")]})
    for path in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("*.sh")) + [ROOT / "config.json"] + list((ROOT / "provenance").glob("*.json")):
        paths[path.relative_to(ROOT).as_posix()] = path
    inventory = [{"path": name, "bytes": fs(path).stat().st_size, "sha256": sha(path)} for name, path in sorted(paths.items())]
    write(ROOT / "prelaunch/input-inventory.json", {"files": inventory, "payload_bytes": sum(r["bytes"] for r in inventory)})
    if a.bundle:
        dest = ROOT / "bundles/input-001.tar"
        dest.parent.mkdir(exist_ok=True)
        with tarfile.open(dest, "x") as out:
            for name, path in sorted(paths.items()):
                out.add(fs(path), arcname=name, recursive=False)
            data = json.dumps({"files": inventory}).encode()
            info = tarfile.TarInfo("prelaunch/bundle-inventory.json")
            info.size = len(data)
            out.addfile(info, io.BytesIO(data))
        write(ROOT / "prelaunch/bundle-receipt.json", record(dest))
    print(json.dumps({"checkpoints": len(checkpoints), "files": len(inventory), "payload_bytes": sum(r["bytes"] for r in inventory)}))


def add(paths, source, destination):
    row = record(source, REPO)
    paths[destination] = source
    return {**row, "local_source": row["path"], "path": destination}


def add_checkpoint(paths, size, kappa, folder, expected, loss):
    cid = size + "-" + ("base" if kappa is None else "k" + str(float(kappa)).replace(".", "p"))
    files = []
    for spec in expected:
        if spec["path"] not in ("model.safetensors", "config.json", "generation_config.json", "checkpoint_metadata.json"):
            continue
        source = folder / spec["path"]
        if source.stat().st_size != spec["bytes"] or sha(source) != spec["sha256"]:
            raise ValueError("Checkpoint mismatch: " + str(source))
        files.append(add(paths, source, f"inputs/checkpoints/{cid}/{source.name}"))
    if len(files) != 4:
        raise ValueError("Incomplete checkpoint")
    return {"id": cid, "size": size, "kappa": kappa, "files": files,
            "original_checkpoint": folder.relative_to(REPO).as_posix(), "canonical_fp16_loss": loss}


if __name__ == "__main__":
    main()
