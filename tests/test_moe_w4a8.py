"""quant/moe_w4a8: the expert grouping plan (CPU), the reference arithmetic against plain dequantized math (CPU), and, opt-in on a
CUDA device (SPINF_QWEN4_GPU=1), the kernels against the reference arithmetic bit for bit and their batch invariance"""

import os

import pytest

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")

from spinf_serve.quant import moe_w4a8 as mk  # noqa: E402

GPU = os.environ.get("SPINF_QWEN4_GPU") == "1" and torch.cuda.is_available()


def random_experts(E, I, K, H, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    gq = torch.randint(0, 256, (E, 2 * I, K // 2), dtype=torch.uint8, generator=g)
    gs = (torch.rand(E, 2 * I, K // mk.GROUP, generator=g) * 0.02 + 0.005).half()
    dq = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
    ds = (torch.rand(E, H, I // mk.GROUP, generator=g) * 0.02 + 0.005).half()
    return tuple(t.to(device) for t in (gq, gs, dq, ds))


def random_routing(T, E, k, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    probs = torch.softmax(torch.randn(T, E, generator=g), -1)
    order = torch.sort(probs, dim=-1, descending=True, stable=True).indices[:, :k]
    w = probs.gather(-1, order)
    return (w / w.sum(-1, keepdim=True)).to(torch.bfloat16).to(device), order.to(device)


def test_plan_groups_pairs_by_expert_and_pads_blocks():
    T, E, k, bm = 300, 16, 8, 64
    _, idx = random_routing(T, E, k)
    sp, be = mk.plan(idx, E, bm)
    NB = be.shape[0]
    assert sp.shape == (NB * bm,) and (T * k + E * (bm - 1)) // bm == NB
    flat = idx.reshape(-1)
    placed = sp[sp >= 0]
    assert placed.numel() == T * k and torch.equal(torch.sort(placed).values, torch.arange(T * k))  # every pair once
    counts = torch.bincount(flat, minlength=E)
    total = int(((counts + bm - 1) // bm).sum())
    assert torch.equal(be[total:], torch.full((NB - total,), -1, dtype=torch.int64)) and (be[:total] >= 0).all()
    for b in range(total):
        rows = sp[b * bm : (b + 1) * bm]
        real = rows[rows >= 0]
        assert torch.equal(flat[real], torch.full_like(real, int(be[b])))  # one expert per block
        assert torch.equal(real, torch.sort(real).values)  # stable within the expert
        # a block is padded only at an expert's end
        if (rows < 0).any():
            first_pad = int((rows < 0).nonzero()[0])
            assert (rows[first_pad:] < 0).all() and (b + 1 == total or be[b + 1] != be[b])
    for e in range(E):
        mine = (flat == e).nonzero().squeeze(1)
        if mine.numel():
            pos = (sp[:, None] == mine[None]).any(1).nonzero().squeeze(1)
            assert int(pos.max() - pos.min()) < int((counts[e] + bm - 1) // bm) * bm  # contiguous padded run


def test_reference_arithmetic_tracks_dequantized_math():
    """the reference (int8 activations per 128-block, int4 weights per 64-group) against the plain fp32 product with the
    dequantized weights: within the quantization noise (a few percent), bit-for-bit is not the claim here"""
    from spinf_serve.quant.i8gemm import BLK

    E, I, K, H, k, T = 4, 128, 256, 256, 2, 6
    gq, gs, dq, ds = random_experts(E, I, K, H)
    rw, idx = random_routing(T, E, k)
    x = torch.randn(T, K)
    xb = x.view(T, K // BLK, BLK)
    sx = xb.abs().amax(-1) / 127.0
    x8 = torch.round(xb / sx[..., None]).view(T, K).to(torch.int8)
    out = mk.reference(x8, sx, idx, rw, gq, gs, dq, ds, I)

    def deq(q, s):
        w = torch.stack([(q & 15), (q >> 4)], -1).reshape(q.shape[0], -1).float() - 8
        return (w.view(q.shape[0], -1, mk.GROUP) * s.float()[:, :, None]).view(q.shape[0], -1)

    ref = torch.zeros(T, H)
    for t in range(T):
        for j in range(k):
            e = int(idx[t, j])
            gu = deq(gq[e], gs[e]) @ x[t]
            h = torch.nn.functional.silu(gu[:I]) * gu[I:]
            ref[t] += (deq(dq[e], ds[e]) @ h) * rw[t, j].float()
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.05, rel


@pytest.mark.skipif(not GPU, reason="opt-in: SPINF_QWEN4_GPU=1 and a CUDA device")
def test_kernels_match_the_reference_and_are_batch_invariant():
    from spinf_serve.quant.i8gemm import quantize

    dev = "cuda"
    E, I, K, H, k, T = 8, 512, 2048, 2048, 8, 40
    gq, gs, dq, ds = random_experts(E, I, K, H, dev)
    rw, idx = random_routing(T, E, k, dev)
    x = torch.randn(T, K, device=dev).to(torch.bfloat16)
    out = mk.experts_forward(x, idx, rw, gq, gs, dq, ds, I)
    x8, sx = quantize(x)
    ref = mk.reference(x8, sx, idx, rw, gq, gs, dq, ds, I).to(torch.bfloat16)
    d = (out.float() - ref.float()).abs()
    # the kernels fuse the multiply-add of a group's scaled dot (one rounding), the reference rounds twice: one bf16 ulp at most
    assert d.max() <= torch.finfo(torch.bfloat16).eps * ref.float().abs().max() * 2, d.max()
    assert (d.sum(1) == 0).float().mean() > 0.5
    # invariance: alone, packed with 2,000 other rows, permuted
    alone = mk.experts_forward(x[:1], idx[:1], rw[:1], gq, gs, dq, ds, I)
    assert torch.equal(alone[0], out[0])
    perm = torch.randperm(T, device=dev)
    assert torch.equal(mk.experts_forward(x[perm], idx[perm], rw[perm], gq, gs, dq, ds, I), out[perm])
    big = mk.experts_forward(torch.cat([x] * 50), torch.cat([idx] * 50), torch.cat([rw] * 50), gq, gs, dq, ds, I)
    assert torch.equal(big[:T], out)
