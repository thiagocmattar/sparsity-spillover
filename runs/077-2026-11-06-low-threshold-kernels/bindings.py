"""Use each size's frozen non-h/z scaffold, in separate Python processes."""
import os
import platform
import sys
from runio import ROOT, DEPS, read, module, input_path


def setup(size, local=False):
    import torch
    import numpy as np
    import transformers
    import triton
    cfg = read(ROOT / "config.json")
    got = {"python": ".".join(platform.python_version().split(".")[:2]),
           "torch": torch.__version__.split("+")[0], "transformers": transformers.__version__,
           "numpy": np.__version__, "cuda": torch.version.cuda, "triton": triton.__version__}
    if got != cfg["runtime"]:
        raise ValueError(f"Pinned runtime mismatch: {got}")
    if not local and torch.cuda.get_device_name() != cfg["gpu"]:
        raise ValueError("Final evidence requires RTX5090")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise ValueError("Default cuBLAS workspace required")
    torch.manual_seed(cfg["runtime_seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    base = DEPS / "runs" / ("045-2026-09-20-pythia70m-kernel-grid" if size == "31m"
                            else "049-2026-09-22-pythia70m-short-row-limits")
    sys.path.insert(0, str(base))
    import replay
    if size == "31m":
        port = module("run077_port31", DEPS / "runs/054-2026-09-24-pythia31m-t2-ph/latency/port.py")
        previous = port.install
    else:
        folder = DEPS / "runs/051-2026-09-22-pythia70m-frozen-kernel-grid"
        sys.path.insert(0, str(folder))
        import adapter
        selection = read(folder / "provenance/selection-final.json")
        previous = lambda model: adapter.install(model, selection["policies"]["sparse_c"])
    folder = DEPS / "runs/051-2026-09-22-pythia70m-frozen-kernel-grid"
    sys.path.insert(0, str(folder))
    old_ops = module("run077_historical_primitives", folder / "primitives.py")
    sys.path.insert(0, str(ROOT))
    return replay, previous, old_ops


def load(row):
    import torch
    import transformers
    from sparsity_research.pythia import load_checkpoint_pythia
    paths = [input_path(f) for f in row["files"]]
    model = load_checkpoint_pythia(transformers.AutoModelForCausalLM, paths[0].parent, torch=torch)
    model = model.to("cuda", dtype=torch.bfloat16).eval()
    model.set_attn_implementation("sdpa")
    model.config.use_cache = False
    return model


def install(model, previous, old_ops, policies, mode):
    import torch
    import triton
    from kernels import Linear, combine
    from policy import candidates
    metadata = previous(model)
    if mode == "previous":
        return {"previous": metadata}
    specs = {s["id"]: s for s in candidates()}
    choices = []

    class Joint:
        def __init__(self, old, index):
            for name in ("w2", "wo", "gh", "gz", "th", "tz"):
                setattr(self, name, getattr(old, name))
            h = policies[f"h.{index}"]
            z = policies[f"z.{index}"]
            hname = h["dense"] if mode in ("dense", "h_dense") else h["selected"]
            zname = z["dense"] if mode in ("dense", "z_dense") else z["selected"]
            # Base uses the exact same efficient dense choices, with gates disabled.
            if not self.gh:
                hname = h["dense"]
            if not self.gz:
                zname = z["dense"]
            hs, zs = dict(specs[hname]), dict(specs[zname])
            if mode == "no_skip":
                hs["no_skip"] = zs["no_skip"] = True
            self.h = Linear(self.w2, self.th if self.gh else None, hs, old_ops)
            self.z = Linear(self.wo, self.tz if self.gz else None, zs, old_ops)
            self.out = torch.empty((1, 2048, model.config.hidden_size), device="cuda", dtype=torch.bfloat16)
            choices.append({"layer": index, "h": hs, "z": zs})

        def __call__(self, h, z, residual):
            yh, yz = self.h(h), self.z(z)
            combine[(triton.cdiv(self.out.numel(), 1024),)](yh, yz, residual, self.out, self.out.numel(), 1024)
            return self.out

    for i, layer in enumerate(model.gpt_neox.layers):
        layer._run026_joint = Joint(layer._run026_joint, i)
    return {"previous_scaffold": metadata, "mode": mode, "choices": choices}
