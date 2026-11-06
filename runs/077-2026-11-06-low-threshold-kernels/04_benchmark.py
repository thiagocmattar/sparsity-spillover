"""Frozen-policy full-forward evidence with same-session strong controls."""
import argparse
import math
import time
import traceback
from runio import ROOT, read, write, input_path, event, source_identity, sha, module


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--selection", required=True)
    p.add_argument("--attempt", required=True)
    p.add_argument("--replicate", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--local", action="store_true")
    p.add_argument("--modes", default="native,previous,dense,new,no_skip,h_dense,z_dense")
    a = p.parse_args()
    dest = ROOT / "artifacts" / a.attempt
    dest.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = {"status": "running", "arguments": vars(a), "scientific_measurement": not a.smoke and not a.local,
              "source": source_identity()}
    write(dest / "result.json", result)
    try:
        cfg = read(ROOT / "config.json")
        manifest = read(ROOT / "provenance/inputs.json")
        row = next(r for r in manifest["checkpoints"] if r["id"] == a.condition)
        selection_path = ROOT / "artifacts" / a.selection / "selection.json"
        selection = read(selection_path)
        if selection["size"] != row["size"] or (selection["smoke"] and not a.smoke):
            raise ValueError("Selection size or evidence scope mismatch")
        if selection["files"] != source_identity():
            raise ValueError("Source changed after policy selection; rerun training-only selection")
        import bindings
        replay, previous, old_ops = bindings.setup(row["size"], a.local)
        import torch
        import numpy as np
        import transformers
        data_spec = manifest["training"] if a.smoke else manifest["validation"]
        data = np.memmap(input_path(data_spec), dtype=np.int32, mode="r")
        if not a.smoke and divmod(len(data), 2048) != (338, 1444):
            raise ValueError("Validation coverage mismatch")
        indices = np.arange(4) if a.smoke else np.random.default_rng(cfg["timing_seed"]).choice(338, cfg["timing_inputs"], replace=False)
        inputs = [torch.tensor(data[i*2048:(i+1)*2048].copy(), device="cuda", dtype=torch.long)[None] for i in indices]
        modes = a.modes.split(",")
        if "native" not in modes or "new" not in modes:
            raise ValueError("Native and new implementation required")
        if not a.smoke and set(modes) != {"native", "previous", "dense", "new", "no_skip", "h_dense", "z_dense"}:
            raise ValueError("Complete final comparison required")
        models, runners, implementations = {}, {}, {}
        with torch.inference_mode():
            for mode in modes:
                event(dest, "load_capture", mode=mode)
                model = bindings.load(row)
                if mode != "native":
                    implementations[mode] = bindings.install(model, previous, old_ops, selection["policies"], mode)
                else:
                    eager = replay.dense.DenseRunner(lambda ids, m=model: m(input_ids=ids, use_cache=False).logits, inputs[0].clone(), "native")
                    eager.prepare()
                    runners["native"] = eager
                runner = replay.dense.DenseRunner(lambda ids, m=model: replay.scaffold.forward(m, ids), inputs[0].clone(), "graph")
                runner.prepare()
                runners[mode+"_graph"] = runner
                models[mode] = model
            free, total = torch.cuda.mem_get_info()
            if not a.local and free < 8*1024**3:
                raise ValueError("Insufficient 8GiB safety headroom")
            result.update(checkpoint=row, cache=data_spec, selection_sha256=sha(selection_path), implementation=implementations,
                          runtime={"gpu": torch.cuda.get_device_name(), "uuid": str(torch.cuda.get_device_properties(0).uuid),
                                   "torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda},
                          setup_seconds={n: r.setup_seconds for n, r in runners.items()}, free_bytes=free, total_bytes=total)
            for runner in runners.values():
                for ids in inputs:
                    runner.stage(ids)
                    runner()
            torch.cuda.synchronize()
            event(dest, "timing", inputs=len(inputs))
            with (dest / "samples.jsonl").open("x") as handle:
                samples = replay.dense.paired_probe({n: r for n, r in runners.items() if n.endswith("_graph")}, inputs,
                    passes=2 if a.smoke else cfg["timing_passes"], seed=cfg["timing_seed"]+a.replicate-1,
                    sink=lambda r: handle.write(__import__("json").dumps(r)+"\n"))
            timing = {}
            for mode in modes:
                values = [r["host_ms"] for r in samples if r["mode"] == mode+"_graph"]
                timing[mode] = {"geomean_host_ms": math.exp(sum(map(math.log, values))/len(values)), "samples": len(values)}
            write(dest / "timing.json", {"indices": indices.tolist(), "summary": timing})
            blocks = 8 if a.smoke else 338
            vs = time.monotonic()
            def progress(**fields):
                elapsed = time.monotonic()-vs
                done = fields["blocks"]
                event(dest, "qualification", **fields, input_tokens_per_second=done*2048/elapsed,
                      remaining_seconds=(blocks-done)*elapsed/done)
            stream = (torch.tensor(data[i*2048:(i+1)*2048].copy(), device="cuda", dtype=torch.long)[None] for i in range(blocks))
            quality = replay.dense.compare_inputs(runners, stream, cfg["numerical_bounds"], progress=progress)
            quality.update(blocks=blocks, documents=500 if not a.smoke else None, input_tokens=blocks*2048,
                           excluded_tail_tokens=1444 if not a.smoke else None)
            write(dest / "quality.json", quality)
            result.update(qualified=quality["pass"], loss=quality["loss"], timing=timing, validation_blocks=blocks)
            # A failing candidate remains visible; it is never labeled a usable speedup.
            if a.replicate == 1:
                diagnostics = module("run077_full_validation_diagnostics", ROOT / "diagnostics.py")
                diagnostics.profiles(runners, inputs, dest)
                diagnostics.collect(models["new"], replay.scaffold.forward, data, dest, blocks)
            result.update(status="complete", peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated())
            event(dest, "complete", loss=result["loss"], qualified=result["qualified"], timing=timing)
    except Exception as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        event(dest, "failed", error=str(exc))
    finally:
        result["elapsed_seconds"] = time.monotonic()-started
        write(dest / "result.json", result)
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
