"""Untimed full-validation support/work counters and compiler evidence."""
import sys
import time
from runio import ROOT, DEPS, module, write, event


def collect(model, forward, data, dest, blocks):
    import torch
    from work import check_operator
    structure = module("run077_diagnostic_structure", DEPS / "runs/051-2026-09-22-pythia70m-frozen-kernel-grid/structure.py")
    sys.path.insert(0, str(ROOT))
    stats = structure.Structure()
    counters, saved, compiler = {}, [], {}
    started = time.monotonic()
    class Observe:
        def __init__(self, joint, index):
            self.joint, self.index = joint, index
        def __call__(self, h, z, residual):
            result = self.joint(h, z, residual)
            for site, raw, op in (("h", h, self.joint.h), ("z", z, self.joint.z)):
                key = f"{site}.{self.index}"
                x = raw.reshape(2048, -1)
                stats.add(key, x.masked_fill(x < op.t, 0))
                work = check_operator(op, x)
                row = counters.setdefault(key, {})
                for name, value in work.items():
                    if isinstance(value, int):
                        row[name] = row.get(name, 0) + value
                    else:
                        row[name] = value
                if key not in compiler:
                    compiler[key] = []
                    for j, kernel in enumerate(op.compiled):
                        for extension in ("ptx", "llir"):
                            if extension in kernel.asm:
                                path = dest / "compiler" / f"{key}-{j}.{extension}"
                                path.parent.mkdir(exist_ok=True)
                                path.write_text(kernel.asm[extension])
                        compiler[key].append({"name": kernel.name, "registers": kernel.n_regs,
                                              "metadata": str(kernel.metadata)})
            return result
    for i, layer in enumerate(model.gpt_neox.layers):
        saved.append(layer._run026_joint)
        layer._run026_joint = Observe(saved[-1], i)
    try:
        for i in range(blocks):
            ids = torch.tensor(data[i*2048:(i+1)*2048].copy(), device="cuda", dtype=torch.long)[None]
            forward(model, ids)
            if (i+1) % 16 == 0 or i+1 == blocks:
                elapsed = time.monotonic()-started
                event(dest, "diagnostics", blocks=i+1, target_blocks=blocks,
                      input_tokens_per_second=(i+1)*2048/elapsed, remaining_seconds=(blocks-i-1)*elapsed/(i+1))
    finally:
        for layer, joint in zip(model.gpt_neox.layers, saved):
            layer._run026_joint = joint
    for row in counters.values():
        denominator = row.get("same_tiling_dense_product_positions")
        if denominator:
            row["tensorcore_work_bypass_fraction"] = 1 - row["padded_tensorcore_product_positions"] / denominator
    weights = {name: {"elements": p.numel(), "finite": int(torch.isfinite(p).sum()),
                      "l2": float(p.double().norm())} for name, p in model.named_parameters()}
    write(dest / "diagnostics.json", {"coverage": {"blocks": blocks, "input_tokens": blocks*2048,
          "documents": 500 if blocks == 338 else None, "excluded_tail_tokens": 1444 if blocks == 338 else None},
          "activations": stats.result(), "weights": weights, "work": counters, "compiler": compiler,
          "interpretation": "Count-pooled actual h/z support and padded tensor-core work. Dynamic list lengths are read back and checked. No hardware DRAM transactions or directly sampled MMA instruction count is claimed; inspect retained PTX before mapping work to instruction counts. Not model-wide R_model."})


def profiles(runners, inputs, dest):
    import torch
    import json
    summaries = {}
    for name, runner in runners.items():
        if name == "native":
            continue
        runner.stage(inputs[0])
        for _ in range(3):
            runner()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            for ids in inputs[:4]:
                runner.stage(ids)
                torch.cuda.synchronize()
                runner()
                torch.cuda.synchronize()
        path = dest / f"profile-{name}.json"
        prof.export_chrome_trace(str(path))
        trace = json.loads(path.read_text())["traceEvents"]
        kernels = [e for e in trace if e.get("cat") == "kernel"]
        groups = {}
        for e in kernels:
            row = groups.setdefault(e["name"], {"count": 0, "total_us": 0.})
            row["count"] += 1
            row["total_us"] += e["dur"]
        summaries[name] = {"replays": min(4, len(inputs)), "kernels": groups,
                           "boundary": "CUPTI kernel durations; input staging memcopies excluded. Instrumented, not rescaled to host latency."}
    write(dest / "profiles.json", summaries)
