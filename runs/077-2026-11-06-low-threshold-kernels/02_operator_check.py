"""Production shapes plus changing-support CUDA-graph correctness checks."""
import argparse
import sys
import time
from runio import ROOT, DEPS, read, write, module, event, source_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    dest = ROOT / "artifacts" / args.attempt
    dest.mkdir(parents=True, exist_ok=False)
    import torch
    folder = DEPS / "runs/051-2026-09-22-pythia70m-frozen-kernel-grid"
    sys.path.insert(0, str(folder))
    old_ops = module("run077_check_old_ops", folder / "primitives.py")
    sys.path.insert(0, str(ROOT))
    from kernels import Linear
    from policy import candidates
    from work import check_operator
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    start = time.monotonic()
    specs = candidates()
    specs += [{**s, "id": s["id"] + "_no_skip", "no_skip": True}
              for s in candidates() if s["family"] != "dense"]
    results, eligible = [], {s["id"]: True for s in specs}
    shapes = [(256, 256), (1024, 256), (512, 512), (2048, 512)]
    bounds = read(ROOT / "config.json")["numerical_bounds"]
    with torch.inference_mode():
        for k, n in shapes:
            m = 32 if args.quick else 2048
            layer = torch.nn.Linear(k, n, device="cuda", dtype=torch.bfloat16)
            for spec in specs:
                try:
                    op = Linear(layer, .01, spec, old_ops, m)
                    x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            op(x)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        y = op(x)
                    for pattern in ("zero", "last_feature", "sparse", "dense", "threshold_equality", "zero_again"):
                        x.zero_()
                        if pattern == "last_feature":
                            x[:, -1] = 1
                        elif pattern == "sparse":
                            x.copy_(torch.randn_like(x))
                            x.masked_fill_(torch.rand_like(x) > .03, 0)
                        elif pattern == "dense":
                            x.copy_(torch.rand_like(x) + .1)
                        elif pattern == "threshold_equality":
                            t = torch.tensor(.01, device="cuda", dtype=torch.bfloat16)
                            x[:, ::3] = t
                            x[:, 1::3] = torch.nextafter(t, torch.zeros_like(t))
                            x[:, 2::3] = -t
                        graph.replay()
                        reference = torch.nn.functional.linear(x.masked_fill(x < op.t, 0), layer.weight, layer.bias)
                        error = (y.float() - reference.float()).abs()
                        relative = float(error.norm() / reference.float().norm().clamp_min(1e-20))
                        passed = bool(torch.isfinite(y).all()) and bool((error <= bounds["logit_atol"] + bounds["logit_rtol"] * reference.abs()).all()) and relative <= bounds["logit_relative_l2"]
                        work = check_operator(op, x)
                        results.append({"shape": [m, k, n], "candidate": spec["id"], "pattern": pattern,
                                        "passed": passed, "max_abs": float(error.max()), "relative_l2": relative, "work": work})
                        eligible[spec["id"]] &= passed
                    del op, graph, y, x
                except Exception as exc:
                    import traceback
                    eligible[spec["id"]] = False
                    results.append({"shape": [m, k, n], "candidate": spec["id"], "passed": False,
                                    "error": str(exc), "traceback": traceback.format_exc()})
                event(dest, "operator", shape=[m, k, n], candidate=spec["id"], eligible=eligible[spec["id"]], elapsed_seconds=time.monotonic()-start)
    result = {"status": "complete", "eligible": [n for n, ok in eligible.items() if ok], "checks": results,
              "quick": args.quick, "gpu": torch.cuda.get_device_name(), "source": source_identity(),
              "elapsed_seconds": time.monotonic()-start, "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    write(dest / "result.json", result)
    if not {"dense_native", "dense_fused"}.issubset(result["eligible"]):
        raise RuntimeError("Dense correctness anchor failed")


if __name__ == "__main__":
    main()
