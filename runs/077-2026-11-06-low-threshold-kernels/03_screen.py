"""Training-only screen; confirmation may veto but never retune a choice."""
import argparse
from collections import defaultdict
import gc
import math
import time
import traceback
from runio import ROOT, read, write, input_path, event, source_identity
from policy import candidates, choose


def summarize(values):
    return {key: {name: {"host_ms": math.exp(sum(v["logs"]) / len(v["logs"])),
                          "qualified": v["qualified"], "observations": len(v["logs"]),
                          "max_abs": v["max_abs"], "max_relative_l2": v["max_relative_l2"]}
                  for name, v in group.items() if v["logs"]} for key, group in values.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["31m", "70m"], required=True)
    p.add_argument("--attempt", required=True)
    p.add_argument("--operators", required=True)
    p.add_argument("--local", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    dest = ROOT / "artifacts" / a.attempt
    dest.mkdir(parents=True, exist_ok=False)
    cfg = read(ROOT / "config.json")
    manifest = read(ROOT / "provenance/inputs.json")
    import bindings
    replay, previous, old_ops = bindings.setup(a.size, a.local)
    import torch
    import numpy as np
    from kernels import Linear
    import sys
    from runio import DEPS, module
    structure = module("run077_structure", DEPS / "runs/051-2026-09-22-pythia70m-frozen-kernel-grid/structure.py")
    sys.path.insert(0, str(ROOT))
    eligible = read(ROOT / "artifacts" / a.operators / "result.json")["eligible"]
    specs = [s for s in candidates() if s["id"] in eligible]
    data = np.memmap(input_path(manifest["training"]), dtype=np.int32, mode="r").reshape(128, 2048)
    blocks = [("development", i) for i in range(*cfg["training_development_blocks"])]
    blocks += [("confirmation", i) for i in range(*cfg["training_confirmation_blocks"])]
    if a.smoke:
        blocks = [("development", 0), ("confirmation", 64)]
    aggregate = defaultdict(lambda: defaultdict(lambda: {"logs": [], "qualified": True, "max_abs": 0., "max_relative_l2": 0.}))
    selected = [r for r in manifest["checkpoints"] if r["size"] == a.size and r["kappa"] in cfg["selection_thresholds"]]
    if a.smoke:
        selected = selected[:1]
    started = time.monotonic()
    done = 0
    write(dest / "source.json", {"files": source_identity(), "inputs": selected, "specs": specs, "smoke": a.smoke})
    with torch.inference_mode():
        for row in selected:
            event(dest, "capture", condition=row["id"])
            model = bindings.load(row)
            previous(model)
            captured, old, runners = {}, {}, {}
            stats = {"development": structure.Structure(), "confirmation": structure.Structure()}
            class Observe:
                def __init__(self, op, i):
                    self.op, self.i = op, i
                def __call__(self, h, z, residual):
                    captured[f"h.{self.i}"] = h
                    captured[f"z.{self.i}"] = z
                    return self.op(h, z, residual)
            for i, layer in enumerate(model.gpt_neox.layers):
                old[i] = layer._run026_joint
                layer._run026_joint = Observe(old[i], i)
            loss_sum, prediction_tokens = 0., 0
            for split, index in blocks:
                ids = torch.tensor(data[index].copy(), device="cuda", dtype=torch.long)[None]
                logits = replay.scaffold.forward(model, ids)
                loss_sum += float(torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, 50304), ids[:, 1:].reshape(-1), reduction="sum"))
                prediction_tokens += 2047
                del logits
                for key, raw in captured.items():
                    site, layer_id = key.split(".")
                    joint = old[int(layer_id)]
                    linear = joint.w2 if site == "h" else joint.wo
                    threshold = joint.th if site == "h" else joint.tz
                    x = raw.reshape(2048, -1)
                    t = float(torch.tensor(threshold, dtype=torch.bfloat16))
                    gated = x.masked_fill(x < t, 0)
                    stats[split].add(key, gated)
                    if key not in runners:
                        group = {}
                        for spec in specs:
                            try:
                                op = Linear(linear, threshold, spec, old_ops)
                                runner = replay.dense.DenseRunner(op, x.clone(), "graph")
                                runner.prepare()
                                group[spec["id"]] = runner
                            except Exception as exc:
                                event(dest, "candidate_failure", condition=row["id"], site=key,
                                      candidate=spec["id"], error=str(exc), traceback=traceback.format_exc())
                        if not {"dense_native", "dense_fused"}.issubset(group):
                            raise RuntimeError("Dense anchor failed")
                        runners[key] = group
                    group = runners[key]
                    reference = torch.nn.functional.linear(gated, linear.weight, linear.bias)
                    cell = row["id"] + ":" + split + ":" + key
                    for name, runner in group.items():
                        runner.stage(x)
                        actual = runner()
                        err = (actual.float() - reference.float()).abs()
                        rel = float(err.norm() / reference.float().norm().clamp_min(1e-20))
                        ok = bool(torch.isfinite(actual).all()) and bool((err <= .25 + .02 * reference.abs()).all()) and rel <= .02
                        d = aggregate[cell][name]
                        d["qualified"] &= ok
                        d["max_abs"] = max(d["max_abs"], float(err.max()))
                        d["max_relative_l2"] = max(d["max_relative_l2"], rel)
                    def sink(sample):
                        aggregate[cell][sample["mode"]]["logs"].append(math.log(sample["host_ms"]))
                        with (dest / "timings.jsonl").open("a") as handle:
                            handle.write(__import__("json").dumps({**sample, "cell": cell, "training_block": index}) + "\n")
                    replay.dense.paired_probe(group, [x], passes=cfg["component_passes"], seed=cfg["timing_seed"] + index, sink=sink)
                done += 1
                elapsed = time.monotonic() - started
                event(dest, "screen", condition=row["id"], completed_blocks=done, total_blocks=len(selected)*len(blocks),
                      loss=loss_sum/prediction_tokens, input_tokens_per_second=done*2048/elapsed,
                      remaining_seconds=(len(selected)*len(blocks)-done)*elapsed/done)
                write(dest / "summary-progress.json", summarize(aggregate))
            write(dest / f"structure-{row['id']}.json", {k: v.result() for k, v in stats.items()})
            del model, runners, old, captured, stats, group, runner, op, raw, x, gated, reference, actual, ids
            gc.collect()
            torch.cuda.empty_cache()
    summary = summarize(aggregate)
    policies = {}
    for site in ("h", "z"):
        for i in range(6):
            key = f"{site}.{i}"
            cells = [{"split": cell.split(":")[1], "metrics": values} for cell, values in summary.items() if cell.endswith(":"+key)]
            policies[key] = choose(cells, specs, cfg["component_promotion_ratio"])
    write(dest / "summary.json", summary)
    write(dest / "selection.json", {"size": a.size, "policies": policies, "files": source_identity(),
                                    "training_only": True, "smoke": a.smoke, "operator_attempt": a.operators,
                                    "selection_rule": "Development minimax; independent confirmation veto; fixed per-size/per-layer policy across all kappas"})
    write(dest / "result.json", {"status": "complete", "elapsed_seconds": time.monotonic()-started, "smoke": a.smoke})


if __name__ == "__main__":
    main()
