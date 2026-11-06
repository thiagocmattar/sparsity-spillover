"""Reconcile complete qualified cohorts; retain failures and all thresholds."""
import argparse
import csv
import math
from pathlib import Path
from runio import ROOT, read, write, record


def geomean(values):
    return math.exp(sum(map(math.log, values))/len(values))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    manifest = read(ROOT / "provenance/inputs.json")
    rows, sources, identities = [], [], set()
    for checkpoint in manifest["checkpoints"]:
        results = []
        for replicate in (1, 2, 3):
            paths = list(a.artifacts.glob(f"final-{checkpoint['id']}-r{replicate}-*/result.json"))
            if len(paths) != 1:
                raise ValueError("Exactly one retained final process required: " + checkpoint["id"])
            result = read(paths[0])
            if result["status"] != "complete" or not result["scientific_measurement"] or result["validation_blocks"] != 338:
                raise ValueError("Incomplete or smoke evidence: " + str(paths[0]))
            if result["checkpoint"] != checkpoint:
                raise ValueError("Checkpoint provenance mismatch")
            quality = read(paths[0].parent / "quality.json")
            if quality["input_tokens"] != 692224 or quality["prediction_tokens"] != 691886 or quality["excluded_tail_tokens"] != 1444:
                raise ValueError("Full validation coverage mismatch")
            if any(v["samples"] != 448 for v in result["timing"].values()):
                raise ValueError("Timing cohort incomplete")
            identities.add(result["runtime"]["uuid"])
            results.append(result)
            sources.append(record(paths[0], a.artifacts))
        if len({r["selection_sha256"] for r in results}) != 1:
            raise ValueError("Policy changed between replicates")
        for mode in results[0]["timing"]:
            times = [r["timing"][mode]["geomean_host_ms"] for r in results]
            rows.append({"condition": checkpoint["id"], "size": checkpoint["size"], "kappa": checkpoint["kappa"],
                         "mode": mode, "latency_ms": geomean(times), "process_min_ms": min(times), "process_max_ms": max(times),
                         "loss_bf16": sum(r["loss"][mode+"_graph"] for r in results)/3,
                         "qualified": all(r["qualified"][mode+"_graph"] for r in results),
                         "canonical_fp16_loss": checkpoint["canonical_fp16_loss"]})
    if len(identities) != 1:
        raise ValueError("Final cohort must share one physical GPU")
    for row in rows:
        base = [r for r in rows if r["size"] == row["size"] and r["kappa"] is None and r["qualified"]]
        native_base = next(r for r in base if r["mode"] == "native")
        best_base = min(base, key=lambda r: r["latency_ms"])
        row["loss_delta_vs_base"] = row["loss_bf16"] - native_base["loss_bf16"]
        row["speedup_vs_native_base"] = native_base["latency_ms"] / row["latency_ms"] if row["qualified"] else None
        row["speedup_vs_best_base"] = best_base["latency_ms"] / row["latency_ms"] if row["qualified"] else None
    write(a.output / "complete-results.json", {"rows": rows, "sources": sources, "gpu_uuid": list(identities)[0]})
    with (a.output / "complete-results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = ["# Lower-threshold kernel comparison", "", "BF16, B1/T2048, full50304 logits, RTX5090; three fresh processes, 1344 paired samples per mode/checkpoint. Full338-block numerical qualification. Loss is BF16 and differs from canonical FP16 paper loss.", "",
            "| Size | kappa | Mode | Loss | ms | x native Base | Qualified |", "|---|---:|---|---:|---:|---:|:---:|"]
    for r in rows:
        ratio = f"{r['speedup_vs_native_base']:.3f}" if r["qualified"] else "—"
        text.append(f"| {r['size']} | {r['kappa']} | {r['mode']} | {r['loss_bf16']:.6f} | {r['latency_ms']:.6f} | {ratio} | {r['qualified']} |")
    text += ["", "No-skip retains conversion overhead and is diagnostic. Native Base, strongest qualified Base, same-checkpoint native, efficient dense and previous implementations remain distinct comparisons. A positive sparse-versus-dense effect is required for a sparse-execution claim. Historical and new sessions are not pooled."]
    (a.output / "complete-results.md").write_text("\n".join(text)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
