"""Independent support oracle and count-first work accounting."""
import numpy as np


def oracle(x, gm, family, bk=32, n=256, bn=128, no_skip=False):
    m, k = x.shape
    if m % gm or k % 16:
        raise ValueError("Partial groups unsupported")
    support = x != 0
    union = support.reshape(m // gm, gm, k).any(1)
    units = union if family in ("packed", "c") else union.reshape(m // gm, k // 16, 16).any(2)
    indices = [np.flatnonzero(row).tolist() for row in units]
    lengths = units.sum(1) * (1 if family in ("packed", "c") else 16)
    iterations = np.full(m // gm, (k + bk - 1) // bk) if no_skip else (lengths + bk - 1) // bk
    nt = (n + bn - 1) // bn
    positions = int(iterations.sum()) * bk * 16 * nt * bn
    dense = (m // gm) * ((k + bk - 1) // bk) * bk * 16 * nt * bn
    return {"indices": indices, "counts": units.sum(1).tolist(),
            "consumer_tile_iterations": int(iterations.sum()) * nt,
            "padded_tensorcore_product_positions": positions,
            "same_tiling_dense_product_positions": dense,
            "row_padding_product_positions": int(iterations.sum()) * bk * (16 - gm) * nt * bn,
            "logical_nonzero_products": int(support.sum()) * n,
            "logical_dense_products": m * k * n,
            "metadata_entries": int(units.sum())}


def check_operator(op, raw):
    import torch
    spec = op.spec
    if spec["family"] == "dense":
        return {"backend": spec["id"], "logical_dense_products": raw.numel() * op.n,
                "instruction_counts": "not measured for vendor/dense operation"}
    old = op.old if hasattr(op, "old") else op
    x = raw.reshape(op.m, op.k)
    x = torch.where(x >= op.t, x, 0)
    data = x.float().cpu().numpy()
    expected = oracle(data, spec["gm"], spec["family"], spec["bk"], op.n, spec["bn"], spec.get("no_skip", False))
    if old.count.cpu().tolist() != expected["counts"]:
        raise AssertionError("Runtime count does not match independent operand support")
    idx = old.idx.cpu().numpy()
    for g, wanted in enumerate(expected["indices"]):
        if idx[g, :len(wanted)].tolist() != wanted:
            raise AssertionError("Runtime index list lost, added, or reordered features")
        if spec["family"] == "packed":
            packed = op.a[g * spec["gm"]:(g + 1) * spec["gm"], :len(wanted)].float().cpu().numpy()
            np.testing.assert_array_equal(packed, data[g * spec["gm"]:(g + 1) * spec["gm"]][:, wanted])
    return {"backend": spec["id"], **{k: v for k, v in expected.items() if k not in ("indices", "counts")},
            "counter_basis": "actual conversion buffers verified against independent operand masks; padded work, not hardware traffic"}
