"""The Triton kernels of the Qwen4 MoE fast path (models/qwen4moe/hc_kernels.py, gdn_kernels.py) and the device-side expert plan.
On the CPU: the weight layouts and the torch-level plumbing they replace. With SPINF_QWEN4_GPU=1 and a CUDA device: each kernel
against the compiled (torch.compile, the engine's inductor options) functions of fused.py it stands in for, bit for bit, at a few
row counts and strides (the kernels must keep the shipped numerics: docs/QWEN4.md)"""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from spinf_serve.models.qwen4moe import fused, gdn_kernels, hc_kernels, moe  # noqa: E402
from spinf_serve.quant import i8gemm, moe_w4a8, rowgemm  # noqa: E402

gpu = pytest.mark.skipif(
    not (os.environ.get("SPINF_QWEN4_GPU") == "1" and torch.cuda.is_available()), reason="opt-in: SPINF_QWEN4_GPU=1 and a CUDA device"
)


def test_padded_down_inject_weight_layout():
    R, S, SH = 8, 4, 24
    down = torch.randn(R, SH, dtype=torch.bfloat16)
    inject = torch.randn(S, SH, dtype=torch.bfloat16)
    w = hc_kernels.pad_down_inj(torch.cat([down, inject]), R, S)
    assert w.shape == (R + hc_kernels.NI, SH) and w.is_contiguous()
    assert torch.equal(w[:R], down) and torch.equal(w[R : R + S], inject) and not w[R + S :].any()


def test_route_from_logits_is_the_router():
    torch.manual_seed(0)
    x = torch.randn(13, 32, dtype=torch.bfloat16)
    gate_w = torch.randn(16, 32, dtype=torch.bfloat16)
    sg_w = torch.randn(1, 32, dtype=torch.bfloat16)
    want_w, want_i = moe.route(x, gate_w, 4, True)
    logits = torch.nn.functional.linear(x, torch.cat([gate_w, sg_w]))  # [T, E + 1]: the merged GEMM of the fast path
    w, i = moe.route_logits(logits[:, :16], 4, True)  # a strided view
    assert torch.equal(w, want_w) and torch.equal(i, want_i)
    assert logits[:, 16:].shape == (13, 1) and torch.equal(logits[:, 16:], torch.nn.functional.linear(x, sg_w))


def test_expert_plan_histogram_without_bincount():
    torch.manual_seed(1)
    idx = torch.randint(0, 6, (37, 2))
    sp, be = moe_w4a8.plan(idx, 6, bm=4)
    counts = torch.bincount(idx.reshape(-1), minlength=6)
    for e in range(6):
        blocks = (be == e).nonzero().flatten()
        assert len(blocks) == (int(counts[e]) + 3) // 4
        pairs = sp.view(-1, 4)[blocks].flatten()
        pairs = pairs[pairs >= 0]
        assert len(pairs) == int(counts[e]) and torch.equal(pairs, torch.sort(pairs).values) and (idx.reshape(-1)[pairs] == e).all()
    assert (be[len(sp) // 4 - (be == -1).sum() :] == -1).all()


@pytest.fixture(scope="module")
def dev():
    from spinf_serve.config import EngineConfig
    from spinf_serve.models.base import compile_options

    return "cuda:0", compile_options(EngineConfig())


@gpu
@pytest.mark.parametrize("T", [1, 5, 64, 1000])
def test_hc_down_and_inject_norm_moe_match_the_compiled_path(dev, T):
    device, opts = dev
    torch.manual_seed(T)
    S, H, R, k = 4, 256, 64, 8
    x = (torch.randn(T, S * H, device=device) * 2).to(torch.bfloat16)
    norm_w = torch.randn(S * H, device=device).to(torch.bfloat16)
    down = (torch.randn(R, S * H, device=device) * 0.05).to(torch.bfloat16)
    inject = (torch.randn(S, S * H, device=device) * 0.05).to(torch.bfloat16)
    normed = hc_kernels.norm(x, norm_w, S, 1e-6)
    want_dl = rowgemm.linear(normed, torch.cat([down, inject]))
    want_u, want_inj = torch.compile(fused.hc_mid_inj, dynamic=True, options=opts)(want_dl, R, S)
    u, inj = hc_kernels.down(normed, hc_kernels.pad_down_inj(torch.cat([down, inject]), R, S), R, S)
    assert torch.equal(u, want_u) and torch.equal(inj, want_inj)
    u2, inj2 = hc_kernels.down(normed, down, R, S)
    assert torch.equal(u2, want_u) and inj2 is None  # the final mixer: no inject rows
    y = torch.randn(T, k, H, device=device).to(torch.bfloat16)
    shared = torch.randn(T, H, device=device).to(torch.bfloat16)
    sgl = torch.randn(T, 2, device=device).to(torch.bfloat16)[:, 1:]  # a strided column, as sliced from the merged router GEMM
    out = torch.compile(fused.moe_out, dynamic=True, options=opts)(y, shared, sgl)
    want = hc_kernels.inject_norm(x, out, inj, norm_w, S, 1e-6)
    got = hc_kernels.inject_norm_moe(x, y, shared, sgl, inj, norm_w, S, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


@gpu
def test_inject_norm_moe_sums_the_slots_in_the_compiled_order(dev):
    # the compiled fused.moe_out adds the k expert slots from the last to the first (an LLVM artifact, see _inject_norm_moe);
    # the order shows in the bf16 output only when the fp32 sums differ in the last bit AND that bit decides the rounding, so
    # the slots get spread magnitudes and the check runs over many elements: with the slots added in source order about a
    # hundred of these elements differ
    device, opts = dev
    torch.manual_seed(0)
    T, S, H, k = 8192, 4, 2048, 8
    y = torch.randn(T, k, H, device=device) * torch.exp2(torch.randint(-6, 7, (T, k, 1), device=device).float())
    y = y.to(torch.bfloat16)
    shared = torch.randn(T, H, device=device).to(torch.bfloat16)
    sgl = torch.randn(T, 1, device=device).to(torch.bfloat16)
    x = torch.randn(T, S * H, device=device).to(torch.bfloat16)
    inj = torch.rand(T, S, device=device).to(torch.bfloat16)
    norm_w = torch.randn(S * H, device=device).to(torch.bfloat16)
    out = torch.compile(fused.moe_out, dynamic=True, options=opts)(y, shared, sgl)
    forward = y[:, 0].float()
    for j in range(1, k):
        forward = forward + y[:, j].float()
    forward = (forward + torch.sigmoid(sgl.float()) * shared.float()).to(torch.bfloat16)
    assert not torch.equal(out, forward)  # the test has teeth: source order is not the compiled order
    want = hc_kernels.inject_norm(x, out, inj, norm_w, S, 1e-6)
    got = hc_kernels.inject_norm_moe(x, y, shared, sgl, inj, norm_w, S, 1e-6)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


@gpu
@pytest.mark.parametrize("T", [1, 5, 64, 1000])
def test_gdn_kernels_match_the_compiled_path(dev, T):
    device, opts = dev
    torch.manual_seed(T)
    hk, hv, dk, dv = 2, 4, 128, 128
    C = 2 * hk * dk + hv * dv
    y = (torch.randn(T, C + hv * dv, device=device) * 2).to(torch.bfloat16)  # the in_proj output: q k v then z
    ba = torch.randn(T, 2 * hv, device=device).to(torch.bfloat16)
    ar = torch.arange(T, device=device)
    idx = torch.stack([ar - 3, ar - 2, ar - 1, ar], 1)
    idx = torch.where(idx < 0, torch.full_like(idx, T), idx).contiguous()  # T: the zero row
    cw = (torch.randn(C, 4, device=device) * 0.3).contiguous()
    A_log, dt_bias = torch.randn(hv, device=device).to(torch.bfloat16), torch.randn(hv, device=device).to(torch.bfloat16)
    norm_w = torch.randn(dv, device=device).to(torch.bfloat16)
    want = torch.compile(fused.gdn_pre, dynamic=True, options=opts)(y[:, :C], ba, idx, cw, A_log, dt_bias, hk, hv, dk, dv)
    q, k, v = gdn_kernels.pre(y[:, :C], idx, cw, hk, hv, dk, dv)
    beta, g = gdn_kernels.gates(ba, A_log, dt_bias, hv)
    for got, ref in zip((q, k, v, g, beta), want, strict=True):
        assert got.is_contiguous() and torch.equal(got, ref.contiguous())
    o = (torch.randn(T, hv, dv, device=device) * 2).to(torch.bfloat16)
    post = torch.compile(fused.gdn_post, dynamic=True, options=opts)(o, y[:, C:], norm_w, 1e-6)
    x8, sx = gdn_kernels.post_q(o, y[:, C:], norm_w, 1e-6)
    want8, wants = i8gemm.quantize(post)
    assert torch.equal(x8, want8) and torch.equal(sx, wants)


def test_quantize_w8_is_block_scaled_int8():
    """hc_kernels.quantize_w8: per output channel and block of 128 inputs, absmax / 127, round half away from zero, exact on a
    weight that is already a grid"""
    torch.manual_seed(0)
    w = (torch.randn(6, 512) * 0.1).to(torch.bfloat16)
    q, s = hc_kernels.quantize_w8(w)
    assert q.shape == w.shape and q.dtype == torch.int8 and s.shape == (6, 4) and s.dtype == torch.float32
    wf = w.float().view(6, 4, 128)
    assert torch.equal(s, (wf.abs().amax(-1) / 127.0).clamp(min=1e-12))
    assert (q.view(6, 4, 128).abs().amax(-1) == 127).all()
    err = (q.float().view(6, 4, 128) * s[..., None] - wf).abs()
    assert (err <= s[..., None] / 2 + 1e-7).all()  # within half a step
    grid = torch.randint(-127, 128, (3, 256)).to(torch.bfloat16) * 0.5  # exact in bf16, absmax 127 -> a step of 0.5
    grid[:, 0], grid[:, 128] = 63.5, -63.5
    q2, s2 = hc_kernels.quantize_w8(grid)
    assert torch.equal(q2.float() * s2.repeat_interleave(128, 1), grid.float())


@gpu
@pytest.mark.parametrize("T", [1, 5, 64, 1000])
def test_int8_hyper_connection_kernels(dev, T):
    """the hc_int8 kernels (QWEN4.md §12): the quantized norm against its torch form, up_mix8 rebuilds the bf16 normed values bit
    for bit, down8 / up_mix8 against an fp64 transcription of their arithmetic, the whole GatedResidual within quantization
    noise of the bf16 kernels, and batch invariance (rows alone == rows in the batch)"""
    device, _ = dev
    torch.manual_seed(T)
    S, H, R, k = 4, 256, 128, 8
    eps = 1e-6
    x = (torch.randn(T, S * H, device=device) * 2).to(torch.bfloat16)
    nw = (torch.randn(S * H, device=device) * 0.5).to(torch.bfloat16)
    down = (torch.randn(R, S * H, device=device) * 0.03).to(torch.bfloat16)
    inject = (torch.randn(S, S * H, device=device) * 0.03).to(torch.bfloat16)
    up = (torch.randn(S * H, R, device=device) * 0.05).to(torch.bfloat16)
    QB = hc_kernels.QBLK
    # the quantized norm
    n8, sn, rs = hc_kernels.norm8(x, nw, S, eps)
    xf = x.float().view(T, S, H)
    r = torch.rsqrt(xf.pow(2).mean(-1) + eps)
    assert torch.allclose(rs, r, rtol=1e-6, atol=0)
    g = (xf * rs[..., None] * (1.0 + nw.float().view(S, H))).view(T, S * H)  # with the kernel's own r: up_mix8's rebuild
    normed = hc_kernels.norm(x, nw, S, eps)
    assert torch.equal(g.to(torch.bfloat16), normed)  # ... which is the bf16 kernel's value bit for bit
    deq = (n8.float().view(T, -1, QB) * sn[..., None]).view(T, S * H)
    assert (deq - g).abs().max() <= (sn.repeat_interleave(QB, 1) / 2 * 1.001).max()
    assert (n8.view(T, -1, QB).abs().amax(-1) == 127).all()
    # down8 against fp64 on the dequantized operands (one bf16 rounding of the GEMM output, / S, silu, the block quantization)
    wdi = hc_kernels.pad_down_inj(torch.cat([down, inject]), R, S)
    w8, sw = hc_kernels.quantize_w8(wdi)
    uw8, usw = hc_kernels.quantize_w8(up)
    u8, su, inj8 = hc_kernels.down8((n8, sn, rs), w8, sw, R, S)
    wdeq = (w8.float().view(w8.shape[0], -1, QB) * sw[..., None]).view(w8.shape)
    d = (deq.double() @ wdeq.double().t()).float().to(torch.bfloat16).float() / S
    uu = d[:, :R] / (torch.exp(-d[:, :R]) + 1)
    want_su = uu.view(T, -1, QB).abs().amax(-1).clamp(min=1e-12) / 127.0
    assert torch.allclose(su, want_su, rtol=1e-5, atol=0)
    assert (u8.float() - torch.round(uu / su.repeat_interleave(QB, 1))).abs().max() <= 1
    assert torch.allclose(inj8.float(), (2 * torch.sigmoid(d[:, R : R + S])), atol=2e-2, rtol=0)
    # up_mix8 against fp64 on its own operands
    out8 = hc_kernels.up_mix8(u8, su, uw8, usw, x, (n8, sn, rs), nw, S)
    udeq = (u8.float().view(T, -1, QB) * su[..., None]).view(T, R)
    uwdeq = (uw8.float().view(S * H, -1, QB) * usw[..., None]).view(S * H, R)
    upv = (udeq.double() @ uwdeq.double().t()).float()
    want = (torch.sigmoid(upv).view(T, S, H) * normed.float().view(T, S, H)).mean(1)
    assert (out8.float() - want).abs().max() <= 1e-2 * want.abs().max() + 1e-3
    # the whole GatedResidual against the bf16 kernels: quantization noise, not more
    u, inj = hc_kernels.down(normed, wdi, R, S)
    out = hc_kernels.up_mix(u, up, normed, S)
    rel = (out8.float() - out.float()).norm() / out.float().norm()
    assert rel < 0.02, rel
    assert (inj8.float() - inj.float()).abs().max() < 0.05
    # the fused forms and batch invariance
    h = torch.randn(T, H, device=device).to(torch.bfloat16)
    xo, (n8b, snb, rsb) = hc_kernels.inject_norm8(x, h, inj8, nw, S, eps)
    xo_ref, _ = hc_kernels.inject_norm(x, h, inj8, nw, S, eps)
    assert torch.equal(xo, xo_ref)
    n8c, snc, rsc = hc_kernels.norm8(xo, nw, S, eps)
    assert torch.equal(n8b, n8c) and torch.equal(snb, snc) and torch.equal(rsb, rsc)
    y = torch.randn(T, k, H, device=device).to(torch.bfloat16)
    shared = torch.randn(T, H, device=device).to(torch.bfloat16)
    sgl = torch.randn(T, 1, device=device).to(torch.bfloat16)
    xo2, (n8d, _, _) = hc_kernels.inject_norm_moe8(x, y, shared, sgl, inj8, nw, S, eps)
    xo2_ref, _ = hc_kernels.inject_norm_moe(x, y, shared, sgl, inj8, nw, S, eps)
    assert torch.equal(xo2, xo2_ref) and torch.equal(n8d, hc_kernels.norm8(xo2, nw, S, eps)[0])
    if T > 1:
        m = min(T, 3)
        n8a, sna, rsa = hc_kernels.norm8(x[:m], nw, S, eps)
        assert torch.equal(n8a, n8[:m]) and torch.equal(sna, sn[:m]) and torch.equal(rsa, rs[:m])
        u8a, sua, inja = hc_kernels.down8((n8a, sna, rsa), w8, sw, R, S)
        assert torch.equal(u8a, u8[:m]) and torch.equal(sua, su[:m]) and torch.equal(inja, inj8[:m])
        assert torch.equal(hc_kernels.up_mix8(u8a, sua, uw8, usw, x[:m], (n8a, sna, rsa), nw, S), out8[:m])


@gpu
@pytest.mark.parametrize("T", [1, 7, 1000])
def test_route_kernel_picks_the_same_experts_as_route_logits(dev, T):
    """route_kernel.route_logits against moe.route_logits: the same expert indices in the same order (ties included: a row of
    equal logits, a row with a repeated top value), the weights equal after the bf16 rounding up to a last-bit flip"""
    from spinf_serve.models.qwen4moe import route_kernel

    device, _ = dev
    torch.manual_seed(T)
    E, k = 256, 8
    logits = (torch.randn(T, E + 1, device=device) * 3).to(torch.bfloat16)  # + the shared gate's column, as the merged GEMM
    if T >= 7:
        logits[1] = 0.5  # all equal: the k lowest indices
        logits[2, 10] = logits[2, 200] = logits[2, 3] = 9.0  # ties at the top: lower index first
        logits[3, :k] = 7.0
    want_w, want_idx = moe.route_logits(logits[:, :E], k, True)
    w, idx = route_kernel.route_logits(logits[:, :E], k, True)
    assert torch.equal(idx, want_idx)
    assert w.dtype == want_w.dtype == torch.bfloat16
    d = (w.float() - want_w.float()).abs()
    ulp = torch.finfo(torch.bfloat16).eps * want_w.float().abs()
    assert (d <= ulp * 1.01).all(), d.max()
    assert (d == 0).float().mean() > 0.95
    assert torch.allclose(w.float().sum(-1), torch.ones(T, device=device), atol=2e-2)
    if T > 1:  # batch invariance: a row alone
        w1, i1 = route_kernel.route_logits(logits[2:3, :E], k, True)
        assert torch.equal(w1, w[2:3]) and torch.equal(i1, idx[2:3])


@gpu
@pytest.mark.parametrize("T", [3, 500])
def test_inject_norm_moe8_reads_the_int8_slots(dev, T):
    """the MoE tail on (int8 codes, fp16 block scales): with power-of-two scales the dequantized slot is exact in bf16, so the
    result must equal the bf16-slot kernel on that bf16 tensor bit for bit (the slots are summed in the same order)"""
    from spinf_serve.quant.moe_w4a8 import YBLK

    device, _ = dev
    torch.manual_seed(T)
    S, H, k = 4, 2048, 8
    y8 = torch.randint(-127, 128, (T, k, H), dtype=torch.int8, device=device)
    sy = torch.ldexp(torch.ones(T, k, H // YBLK, device=device), torch.randint(-12, -2, (T, k, H // YBLK), device=device)).half()
    y = (y8.float().view(T, k, H // YBLK, YBLK) * sy.float()[..., None]).view(T, k, H).to(torch.bfloat16)
    assert torch.equal(y.float().view(T, k, H // YBLK, YBLK), y8.float().view(T, k, H // YBLK, YBLK) * sy.float()[..., None])
    x = (torch.randn(T, S * H, device=device) * 2).to(torch.bfloat16)
    shared = torch.randn(T, H, device=device).to(torch.bfloat16)
    sgl = torch.randn(T, 1, device=device).to(torch.bfloat16)
    inj = torch.rand(T, S, device=device).to(torch.bfloat16)
    nw = torch.randn(S * H, device=device).to(torch.bfloat16)
    xo, (n8, sn, rs) = hc_kernels.inject_norm_moe8(x, y, shared, sgl, inj, nw, S, 1e-6)
    xo8, (n8b, snb, rsb) = hc_kernels.inject_norm_moe8(x, y8, shared, sgl, inj, nw, S, 1e-6, sy=sy)
    assert torch.equal(xo, xo8) and torch.equal(n8, n8b) and torch.equal(sn, snb) and torch.equal(rs, rsb)
