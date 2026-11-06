"""One detached, bounded sequential experiment; no resource creation."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from runio import ROOT, read, write, event


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="001")
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    if not args.tag.isalnum():
        raise ValueError("Safe tag required")
    dest = ROOT / "artifacts" / ("pipeline-" + args.tag)
    dest.mkdir(parents=True, exist_ok=False)
    lock = open(ROOT / "runtime/exclusive-gpu.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    children = []
    cfg = read(ROOT / "config.json")

    def run(script, arguments, reserve=1200):
        remaining = args.deadline_epoch - time.time() - reserve
        if remaining < 300:
            raise TimeoutError("Work cutoff reached; preserve retrieval reserve")
        command = [sys.executable, "-u", str(ROOT / script), *arguments]
        log = dest / f"{len(children):02d}-{script}.log"
        event(dest, "start", command=command, remaining_seconds=remaining)
        started = time.monotonic()
        with log.open("x") as handle:
            proc = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                raise TimeoutError("Detached child stopped at experiment cutoff")
        children.append({"command": command, "exit_code": code, "elapsed_seconds": time.monotonic()-started})
        write(dest / "children.json", children)
        if code:
            raise RuntimeError("Failed: " + script)

    try:
        operator = "operators-"+args.tag
        run("02_operator_check.py", ["--attempt", operator])
        for size in cfg["sizes"]:
            selection = "screen-"+size+"-"+args.tag
            run("03_screen.py", ["--size", size, "--attempt", selection, "--operators", operator])
            manifest = read(ROOT / "provenance/inputs.json")
            cohort = [r for r in manifest["checkpoints"] if r["size"] == size]
            # Excluded training-only full-model smoke before any final measurement.
            sentinel = next(r for r in cohort if r["kappa"] == 0)
            smoke = "smoke-"+sentinel["id"]+"-"+args.tag
            run("04_benchmark.py", ["--condition", sentinel["id"], "--selection", selection,
                                    "--attempt", smoke, "--smoke"])
            smoke_result = read(ROOT / "artifacts" / smoke / "result.json")
            if not all(smoke_result["qualified"].values()):
                raise RuntimeError("Full-model smoke unqualified; no final measurement launched")
            for replicate in range(1, cfg["process_replicates"]+1):
                # Reverse order in alternating fresh-process rounds.
                for row in cohort if replicate % 2 else list(reversed(cohort)):
                    run("04_benchmark.py", ["--condition", row["id"], "--selection", selection,
                        "--attempt", f"final-{row['id']}-r{replicate}-{args.tag}", "--replicate", str(replicate)])
        write(dest / "result.json", {"status": "complete", "children": children})
        event(dest, "complete")
    except Exception as exc:
        write(dest / "result.json", {"status": "failed", "error": str(exc), "children": children})
        event(dest, "failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
