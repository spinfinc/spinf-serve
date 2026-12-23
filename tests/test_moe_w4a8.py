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


def test_pair_pack_puts_a_blocks_two_groups_in_the_low_and_high_nibbles():
    """pair_pack (QWEN4.md §12): byte kb BLK / 2 + t of a row holds input kb BLK + t in its low nibble and input kb BLK + BLK / 2 + t
    in its high one, so the kernels' two K = GROUP dots per block read the tiles straight from memory"""
    g = torch.Generator().manual_seed(1)
    K = 4 * mk.BLK
    q = torch.randint(0, 256, (3, 5, K // 2), dtype=torch.uint8, generator=g)
    nat = torch.stack([q & 15, q >> 4], -1).reshape(3, 5, K)  # the checkpoint's order: input i = nibble i
    p = mk.pair_pack(q)
    assert p.shape == q.shape and p.dtype == torch.uint8
    for kb in range(K // mk.BLK):
        b = p[..., kb * mk.GROUP : (kb + 1) * mk.GROUP]
        assert torch.equal(b & 15, nat[..., kb * mk.BLK : kb * mk.BLK + mk.GROUP])
        assert torch.equal(b >> 4, nat[..., kb * mk.BLK + mk.GROUP : (kb + 1) * mk.BLK])


@pytest.mark.skipif(not GPU, reason="opt-in: SPINF_QWEN4_GPU=1 and a CUDA device")
def test_packed_nibble_dequant_matches_the_elementwise_form():
    """_lo4 / _hi4 (four nibbles per register, inline PTX) against (q & 15) - 8 and (q >> 4) - 8 on every byte value"""
    import triton.language as tl

    @triton.jit
    def k(q, lo, hi, N: tl.constexpr):
        o = tl.arange(0, N)
        v = tl.load(q + o)
        tl.store(lo + o, mk._lo4(v))
        tl.store(hi + o, mk._hi4(v))

    q = torch.arange(256, dtype=torch.uint8, device="cuda").repeat(4)
    lo, hi = torch.empty_like(q, dtype=torch.int8), torch.empty_like(q, dtype=torch.int8)
    k[(1,)](q, lo, hi, N=q.numel())
    assert torch.equal(lo, (q & 15).to(torch.int8) - 8) and torch.equal(hi, (q >> 4).to(torch.int8) - 8)


@pytest.mark.skipif(not GPU, reason="opt-in: SPINF_QWEN4_GPU=1 and a CUDA device")
def test_kernels_compute_the_shipped_arithmetic_bit_for_bit():
    """the round-3 kernels against a torch transcription of the 0.1.5 kernels' arithmetic in fp32 (exact int32 group dots, the
    group scales applied with one fma each in group order, the block's activation scale, the slots' bf16 rows), which the fp64
    `reference` (two roundings) cannot show: the down kernel bit for bit, gate_up up to the sigmoid's last bit. Small shapes,
    every (token, slot) pair checked"""
    from spinf_serve.quant.i8gemm import quantize

    dev = "cuda"
    E, I, K, H, k, T = 4, 256, 512, 256, 2, 37
    gq, gs, dq, ds = random_experts(E, I, K, H, dev, seed=3)
    rw, idx = random_routing(T, E, k, dev, seed=3)
    x = torch.randn(T, K, device=dev).to(torch.bfloat16)
    x8, sx = quantize(x)
    sp, be = mk.plan(idx, E)
    h8, sh = mk.gate_up(x8, sx, sp, be, mk.pair_pack(gq), gs, I, k)
    y = mk.down(h8, sh, sp, be, mk.pair_pack(dq), ds, rw, k)

    def nib(q):  # [N, K / 2] -> [N, K] int32 in -8 .. 7
        return torch.stack([(q & 15), (q >> 4)], -1).reshape(q.shape[0], -1).to(torch.int32) - 8

    def fma(a, b, c):  # fp32 fma: the exact product and sum in fp64, one rounding (the products and sums here fit fp64 exactly)
        return (a.double() * b.double() + c.double()).float()

    def gemm(a8, sa, wq, ws):  # a8 [P, K] int8, sa [P, K / BLK], wq [N, K / 2], ws [N, K / GROUP] -> [P, N] fp32, the kernels' order
        w = nib(wq)
        acc = torch.zeros(a8.shape[0], wq.shape[0], device=dev)
        for kb in range(a8.shape[1] // mk.BLK):
            t = torch.zeros_like(acc)
            for j in range(mk.BLK // mk.GROUP):
                g = kb * (mk.BLK // mk.GROUP) + j
                lo, hi = g * mk.GROUP, (g + 1) * mk.GROUP
                d = (a8[:, lo:hi].double() @ w[:, lo:hi].t().double()).float()  # exact: |a| <= 127, |w| <= 8, 64 terms
                t = fma(d, ws[:, g].float()[None, :], t)
            acc = fma(t, sa[:, kb][:, None], acc)
        return acc

    pairs = torch.arange(T * k, device=dev)
    tok = pairs // k
    pos = torch.empty(T * k, dtype=torch.int64, device=dev)
    pos[sp[sp >= 0]] = torch.nonzero(sp >= 0).squeeze(1)  # the padded position of each pair
    ex = idx.reshape(-1)
    for e in range(E):
        mine = (ex == e).nonzero().squeeze(1)
        if not mine.numel():
            continue
        gu = gemm(x8[tok[mine]], sx[tok[mine]], gq[e], gs[e])
        g, u = gu[:, :I], gu[:, I:]
        h = g * torch.sigmoid(g) * u
        hb = h.view(-1, I // mk.BLK, mk.BLK)
        sc = hb.abs().amax(-1).clamp(min=1e-12) / 127.0
        q = hb / sc[..., None]
        want8 = torch.where(q >= 0, torch.floor(q + 0.5), torch.ceil(q - 0.5)).to(torch.int8).view(-1, I)
        # gate_up: the dots and scalings are exact by construction; only tl.sigmoid's rounding (not torch's) separates the two,
        # so the block scales may differ in their last bit and a quantized value by one step where it sits on a rounding edge
        assert torch.allclose(sh[pos[mine]], sc, rtol=2**-22, atol=0), e
        assert (h8[pos[mine]].int() - want8.int()).abs().max() <= 1, e
        # down from the kernel's own h8 / sh: no transcendental, bit for bit
        yy = gemm(h8[pos[mine]], sh[pos[mine]], dq[e], ds[e]) * rw.reshape(-1)[mine].float()[:, None]
        assert torch.equal(y.view(T * k, H)[mine], yy.to(torch.bfloat16)), e


@pytest.mark.skipif(not GPU, reason="opt-in: SPINF_QWEN4_GPU=1 and a CUDA device")
def test_down_int8_output_is_the_bf16_output_quantized_per_block():
    """down(..., y_int8=True): each (pair, 32-column block) scaled by absmax / 127 in fp16, the codes rounded half away from
    zero against the stored scale: dequantized, within half a step of the fp32 output the bf16 form rounds"""
    device = "cuda"
    torch.manual_seed(5)
    T, E, I, H, k = 300, 16, 128, 256, 4
    dq = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    ds = (torch.rand(E, H, I // mk.GROUP, device=device) * 0.02 + 0.005).half()
    h8 = torch.randint(-127, 128, (mk.BM * 40, I), dtype=torch.int8, device=device)
    sh = (torch.rand(mk.BM * 40, I // mk.BLK, device=device) * 0.01 + 0.001).float()
    idx = torch.argsort(torch.rand(T, E, device=device), dim=-1)[:, :k].contiguous()
    rw = torch.softmax(torch.rand(T, k, device=device), -1).to(torch.bfloat16).contiguous()
    sp, be = mk.plan(idx, E)
    assert be.shape[0] <= 40
    y = mk.down(h8, sh, sp, be, mk.pair_pack(dq), ds, rw, k)
    y8, sy = mk.down(h8, sh, sp, be, mk.pair_pack(dq), ds, rw, k, y_int8=True)
    assert y8.dtype == torch.int8 and sy.dtype == torch.float16 and y8.shape == (T, k, H) and sy.shape == (T, k, H // mk.YBLK)
    YB = mk.YBLK
    deq = (y8.float().view(T, k, H // YB, YB) * sy.float()[..., None]).view(T, k, H)
    step = sy.float().repeat_interleave(YB, -1)
    ulp = y.float().abs() * 2**-8  # the bf16 form's own rounding
    assert ((deq - y.float()).abs() <= step / 2 + ulp + 1e-6).all()
    assert torch.allclose(sy.float(), (y.float().abs().view(T, k, H // YB, YB).amax(-1) / 127).half().float(), rtol=2**-7, atol=1e-7)
    assert y8.abs().max() <= 127
    c, c8 = mk.combine(y), mk.combine(y8, sy)
    assert (c.float() - c8.float()).abs().max() <= (step.max() * k / 2 + 1e-3)
    assert torch.equal(c8, deq.sum(1).to(torch.bfloat16))  # combine dequantizes to fp32 and sums there
