"""The hyper-connection's GatedResidual (hc.py) as three fixed-tile Triton kernels for the fast path (docs/QWEN4.md §10.3):

  norm      normed = hc_norm(x): one row per program, the four streams' RMS in fp32, (1 + w), bf16 out
  inject_norm  x' = x + out x inject weights per stream (hc.inject), written back, and hc_norm(x') for the next GatedResidual in
            the same pass over the row (the residual is read and written once per block instead of read twice)
  rowgemm   d | inject logits = normed @ [down_w; inject_w]^T   (quant/rowgemm.linear, one GEMM of N = R + S)
  up_mix    mixed = mean over streams of sigmoid(u @ up_w^T) x normed, per (row tile, hidden tile): the up GEMM's [T, S H] output
            is never written; each program computes its S x [BM, BH] slices of it with tl.dot and reads normed once

The reference computes up, sigmoid and the products in bf16 and the mean in fp32; here the chain stays in fp32 and rounds once
at the store (rounding-level, as the compiled version). Every program's arithmetic is a fixed function of its own rows: the
reductions over H and S run in a fixed order, the dots in ascending K order, so a row's result does not depend on the batch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _norm(x, w, out, sxm, eps, S: tl.constexpr, H: tl.constexpr):
    # row pid: x [S H] -> per stream g = x * rsqrt(mean(x^2) + eps), out = g * (1 + w) in bf16
    pid = tl.program_id(0)
    oh = tl.arange(0, H)
    base = x + pid.to(tl.int64) * sxm
    for s in tl.static_range(S):
        v = tl.load(base + s * H + oh).to(tl.float32)
        r = tl.rsqrt(tl.sum(v * v, 0) / H + eps)
        g = v * r * (1.0 + tl.load(w + s * H + oh).to(tl.float32))
        tl.store(out + pid.to(tl.int64) * (S * H) + s * H + oh, g.to(tl.bfloat16))


def norm(x, w, S: int, eps: float):
    """x [T, S H] bf16, w [S H] -> the per-stream RMS norm with (1 + w), bf16 [T, S H] (hc.group_rms_norm)"""
    T, SH = x.shape
    H = SH // S
    assert x.stride(1) == 1 and (H & (H - 1)) == 0
    out = torch.empty_like(x)
    _norm[(T,)](x, w, out, x.stride(0), eps, S=S, H=H, num_warps=8)
    return out


@triton.jit
def _inject_norm(x, h, inj, w, xo, no, sxm, eps, S: tl.constexpr, H: tl.constexpr):
    # row pid: x [S H] + h [H] * inj[s] -> xo (bf16, the new residual) and its per-stream norm with (1 + w) -> no
    pid = tl.program_id(0)
    oh = tl.arange(0, H)
    row = pid.to(tl.int64)
    hv = tl.load(h + row * H + oh).to(tl.float32)
    for s in tl.static_range(S):
        a = tl.load(inj + row * S + s).to(tl.float32)
        v = tl.load(x + row * sxm + s * H + oh).to(tl.float32)
        v = (v + (hv * a).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)  # hc.inject's bf16 product and sum
        tl.store(xo + row * (S * H) + s * H + oh, v)
        vf = v.to(tl.float32)
        r = tl.rsqrt(tl.sum(vf * vf, 0) / H + eps)
        g = vf * r * (1.0 + tl.load(w + s * H + oh).to(tl.float32))
        tl.store(no + row * (S * H) + s * H + oh, g.to(tl.bfloat16))


def inject_norm(x, h, inj, w, S: int, eps: float):
    """x [T, S H] bf16, h [T, H] bf16 (the block's output), inj [T, S] bf16, w [S H] (the next norm's weight) -> (x + inject,
    its norm): hc.inject then hc.group_rms_norm, one pass"""
    T, SH = x.shape
    H = SH // S
    assert x.stride(1) == 1 and h.is_contiguous() and inj.is_contiguous() and h.shape == (T, H) and inj.shape == (T, S)
    xo = torch.empty_like(x)
    no = torch.empty_like(x)
    _inject_norm[(T,)](x, h, inj, w, xo, no, x.stride(0), eps, S=S, H=H, num_warps=8)
    return xo, no


@triton.jit
def _up_mix(u, up_w, normed, out, M, S: tl.constexpr, H: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr):
    # u [M, R] bf16, up_w [S H, R] bf16, normed [M, S H] bf16 -> out [M, H] bf16: mean over s of sigmoid(u @ up_w[s H + h]^T) *
    # normed[s H + h]; tile (BM rows, BH hidden columns), the dot's K = R in one step
    pid_m, pid_h = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    oh = pid_h * BH + tl.arange(0, BH)
    orr = tl.arange(0, R)
    mm = om < M
    ut = tl.load(u + om[:, None].to(tl.int64) * R + orr[None, :], mask=mm[:, None], other=0.0)  # [BM, R]
    acc = tl.zeros((BM, BH), dtype=tl.float32)
    for s in tl.static_range(S):
        wt = tl.load(up_w + (s * H + oh)[None, :].to(tl.int64) * R + orr[:, None])  # [R, BH]
        up = tl.dot(ut, wt)
        n = tl.load(normed + om[:, None].to(tl.int64) * (S * H) + (s * H + oh)[None, :], mask=mm[:, None], other=0.0)
        acc += tl.sigmoid(up) * n.to(tl.float32)
    tl.store(out + om[:, None].to(tl.int64) * H + oh[None, :], (acc / S).to(tl.bfloat16), mask=mm[:, None])


UP_MIX_TILE = {"BM": 64, "BH": 64, "warps": 4, "stages": 2}


def up_mix(u, up_w, normed, S: int):
    """u [T, R] bf16 (silu(down / S)), up_w [S H, R] bf16, normed [T, S H] bf16 -> the block input [T, H] bf16"""
    T, R = u.shape
    SH = normed.shape[1]
    H = SH // S
    assert up_w.shape == (SH, R) and u.is_contiguous() and normed.is_contiguous() and up_w.is_contiguous()
    out = torch.empty(T, H, dtype=torch.bfloat16, device=u.device)
    BM, BH = UP_MIX_TILE["BM"], UP_MIX_TILE["BH"]
    _up_mix[(triton.cdiv(T, BM), H // BH)](
        u, up_w, normed, out, T, S=S, H=H, R=R, BM=BM, BH=BH, num_warps=UP_MIX_TILE["warps"], num_stages=UP_MIX_TILE["stages"]
    )
    return out
