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
