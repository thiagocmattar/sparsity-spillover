"""Loss-preserving grouped sparse projections; conversion executes every call.

packed: compact the union of active features AND their gated row values once.
blocks: compact nonempty 16-feature blocks, retaining contiguous weight reads.
Neither algorithm introduces a new activation threshold or drops survivors.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def pack_union(X, A, I, C, K: tl.constexpr, T: tl.constexpr, GM: tl.constexpr):
    g = tl.program_id(0)
    r = tl.arange(0, GM)
    k = tl.arange(0, K)
    x = tl.load(X + (g * GM + r[:, None]) * K + k[None, :])
    x = tl.where(x.to(tl.float32) >= T, x, 0)
    active = tl.sum((x != 0).to(tl.int32), 0) > 0
    p = tl.cumsum(active.to(tl.int32)) - 1
    tl.store(I + g * K + p, k, active)
    tl.store(A + (g * GM + r[:, None]) * K + p[None, :], x, active[None, :])
    tl.store(C + g, tl.sum(active.to(tl.int32)))


@tr.jit
def block_index(X, I, C, K: tl.constexpr, T: tl.constexpr, GM: tl.constexpr):
    g = tl.program_id(0)
    r = tl.arange(0, GM)
    k = tl.arange(0, K)
    x = tl.load(X + (g * GM + r[:, None]) * K + k[None, :])
    alive = (x.to(tl.float32) >= T) & (x != 0)
    union = tl.sum(alive.to(tl.int32), 0) > 0
    blocks = tl.sum(tl.reshape(union.to(tl.int32), (K // 16, 16)), 1) > 0
    pos = tl.cumsum(blocks.to(tl.int32)) - 1
    tl.store(I + g * (K // 16) + pos, tl.arange(0, K // 16), blocks)
    tl.store(C + g, tl.sum(blocks.to(tl.int32)))


@tr.jit
def consume(X, A, W, Bias, I, C, Y, K: tl.constexpr, N: tl.constexpr,
            T: tl.constexpr, GM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
            PACKED: tl.constexpr, NO_SKIP: tl.constexpr):
    g = tl.program_id(0)
    rr = tl.arange(0, 16)
    rows = g * GM + rr
    nn = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    count = tl.load(C + g)
    length = count if PACKED else count * 16
    if NO_SKIP:
        length = K
    acc = tl.full((16, BN), 0, tl.float32)
    for it in range(tl.cdiv(length, BK)):
        p = it * BK + kk
        if NO_SKIP:
            k = p
            a = tl.load(X + rows[:, None] * K + k[None, :],
                        (rr[:, None] < GM) & (p[None, :] < K), 0)
            a = tl.where(a.to(tl.float32) >= T, a, 0)
        elif PACKED:
            k = tl.load(I + g * K + p, p < length, 0)
            a = tl.load(A + rows[:, None] * K + p[None, :],
                        (rr[:, None] < GM) & (p[None, :] < length), 0)
        else:
            block = tl.load(I + g * (K // 16) + p // 16, p < length, 0)
            k = block * 16 + p % 16
            a = tl.load(X + rows[:, None] * K + k[None, :],
                        (rr[:, None] < GM) & (p[None, :] < length), 0)
            a = tl.where(a.to(tl.float32) >= T, a, 0)
        w = tl.load(W + k[:, None] * N + nn[None, :],
                    (p[:, None] < length) & (nn[None, :] < N), 0)
        acc = tl.dot(a, w, acc)
    acc += tl.load(Bias + nn, nn < N, 0).to(tl.float32)[None, :]
    tl.store(Y + rows[:, None] * N + nn[None, :], acc,
             (rr[:, None] < GM) & (nn[None, :] < N))


@tr.jit
def combine(H, Z, R, Y, S: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    h = tl.load(H + i, i < S, 0).to(tl.float32)
    z = tl.load(Z + i, i < S, 0).to(tl.float32)
    r = tl.load(R + i, i < S, 0).to(tl.float32)
    branch_sum = (h + z).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, branch_sum + r, i < S)


class Linear:
    def __init__(self, linear, threshold, spec, old_ops, m=2048):
        self.spec, self.raw, self.m = spec, linear, m
        self.k, self.n = linear.in_features, linear.out_features
        self.t = float(torch.tensor(threshold, dtype=torch.bfloat16)) if threshold is not None else -float("inf")
        self.compiled = []
        if spec["family"] not in ("packed", "blocks"):
            self.old = old_ops.Linear(linear, threshold, spec, m)
            return
        gm = spec["gm"]
        if m % gm or self.k % 32:
            raise ValueError("Whole row groups and feature chunks required")
        self.w = linear.weight.t().contiguous()
        self.out = torch.empty((m, self.n), dtype=torch.bfloat16, device=self.w.device)
        self.a = torch.empty((m, self.k), dtype=torch.bfloat16, device=self.w.device)
        width = self.k if spec["family"] == "packed" else self.k // 16
        self.idx = torch.empty((m // gm, width), dtype=torch.int32, device=self.w.device)
        self.count = torch.empty((m // gm,), dtype=torch.int32, device=self.w.device)

    def __call__(self, x):
        if hasattr(self, "old"):
            result = self.old(x)
            self.compiled = self.old.compiled
            return result
        x = x.reshape(self.m, self.k)
        s = self.spec
        gm, bn, bk = s["gm"], s["bn"], s["bk"]
        packed = s["family"] == "packed"
        if packed:
            prepare = pack_union[(self.m // gm,)](x, self.a, self.idx, self.count, self.k, self.t, gm, num_warps=8)
        else:
            prepare = block_index[(self.m // gm,)](x, self.idx, self.count, self.k, self.t, gm, num_warps=8)
        compute = consume[(self.m // gm, tr.cdiv(self.n, bn))](
            x, self.a, self.w, self.raw.bias, self.idx, self.count, self.out,
            self.k, self.n, self.t, gm, bk, bn, packed, s.get("no_skip", False), num_warps=4)
        self.compiled = [prepare, compute]
        return self.out
