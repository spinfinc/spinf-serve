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
from triton.language.extra import libdevice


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


@triton.jit
def _inject_norm_moe(x, y, shared, sgl, inj, w, xo, no, sxm, ssg, eps, S: tl.constexpr, H: tl.constexpr, TOPK: tl.constexpr):
    # row pid: the MoE block's output first (fused.moe_out's arithmetic: the TOPK slots of y [T, TOPK, H] summed in fp32,
    # + sigmoid(sgl) x shared as one fma, one bf16 rounding), then _inject_norm on it. The slots are summed from the LAST
    # to the first: that is the order the compiled fused.moe_out ends up with (its source adds them in slot order, but the
    # LLVM backend turns the chain into an ordered vector reduction whose elements it gathers in reverse), and the sum of
    # eight fp32 values is order dependent in its last bit, which shows in the bf16 output about once per 10^7 elements
    pid = tl.program_id(0)
    oh = tl.arange(0, H)
    row = pid.to(tl.int64)
    acc = tl.load(y + row * (TOPK * H) + (TOPK - 1) * H + oh).to(tl.float32)
    for j in tl.static_range(TOPK - 2, -1, -1):
        acc = acc + tl.load(y + row * (TOPK * H) + j * H + oh).to(tl.float32)
    sg = tl.sigmoid(tl.load(sgl + row * ssg).to(tl.float32))
    t = sg * tl.load(shared + row * H + oh).to(tl.float32)
    hv = (acc + t).to(tl.bfloat16).to(tl.float32)
    for s in tl.static_range(S):
        a = tl.load(inj + row * S + s).to(tl.float32)
        v = tl.load(x + row * sxm + s * H + oh).to(tl.float32)
        v = (v + (hv * a).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(xo + row * (S * H) + s * H + oh, v)
        vf = v.to(tl.float32)
        r = tl.rsqrt(tl.sum(vf * vf, 0) / H + eps)
        g = vf * r * (1.0 + tl.load(w + s * H + oh).to(tl.float32))
        tl.store(no + row * (S * H) + s * H + oh, g.to(tl.bfloat16))


def inject_norm_moe(x, y, shared, sgl, inj, w, S: int, eps: float):
    """inject_norm with the MoE combine fused in: y [T, k, H] bf16 (the routed experts' outputs times their routing weights),
    shared [T, H] bf16, sgl [T, 1] bf16 (the shared gate's logits, any row stride) -> (x + inject(moe_out(y, shared, sgl)), its
    norm). The
    [T, H] block output is never written: bit-identical to fused.moe_out followed by inject_norm"""
    T, SH = x.shape
    H = SH // S
    k = y.shape[1]
    assert x.stride(1) == 1 and y.is_contiguous() and shared.is_contiguous() and inj.is_contiguous()
    assert y.shape == (T, k, H) and shared.shape == (T, H) and sgl.shape == (T, 1) and inj.shape == (T, S)
    xo = torch.empty_like(x)
    no = torch.empty_like(x)
    _inject_norm_moe[(T,)](x, y, shared, sgl, inj, w, xo, no, x.stride(0), sgl.stride(0), eps, S=S, H=H, TOPK=k, num_warps=8)
    return xo, no


@triton.jit
def _hc_down(
    x,
    w,
    u,
    inj,
    M,
    sxm,
    S: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    INJ: tl.constexpr,
):
    # u [M, R] = silu((x @ w[:R]^T) / S), inj [M, S] = 2 sigmoid((x @ w[R : R + S]^T) / S): the GatedResidual's down and inject
    # projections (w [R + NI, K] bf16, rows R + S .. R + NI zero) with fused.hc_mid_inj's epilogue; one program per BM rows
    # computes every column, so x is read once. The GEMM's arithmetic is rowgemm's (fp32 accumulation over BK steps in ascending
    # K order, bf16 rounding of the product), the epilogue inductor's (the bf16 logits upcast, / S, x / (1 + exp(-x)))
    pid_m = tl.program_id(0)
    om = pid_m * BM + tl.arange(0, BM)
    on = tl.arange(0, R)
    oi = tl.arange(0, NI)
    ok = tl.arange(0, BK)
    mm = om < M
    px = x + om[:, None].to(tl.int64) * sxm + ok[None, :]
    pw = w + on[None, :].to(tl.int64) * K + ok[:, None]
    pwi = w + (R + oi)[None, :].to(tl.int64) * K + ok[:, None]
    acc = tl.zeros((BM, R), dtype=tl.float32)
    acci = tl.zeros((BM, NI), dtype=tl.float32)
    for _ in range(0, K // BK):
        a = tl.load(px, mask=mm[:, None], other=0.0)
        acc = tl.dot(a, tl.load(pw), acc)
        if INJ:
            acci = tl.dot(a, tl.load(pwi), acci)
        px += BK
        pw += BK
        pwi += BK
    d = acc.to(tl.bfloat16).to(tl.float32) / S
    uu = d / (libdevice.exp(-d) + 1.0)
    tl.store(u + om[:, None].to(tl.int64) * R + on[None, :], uu.to(tl.bfloat16), mask=mm[:, None])
    if INJ:
        di = acci.to(tl.bfloat16).to(tl.float32) / S
        tl.store(
            inj + om[:, None].to(tl.int64) * S + oi[None, :], (tl.sigmoid(di) * 2.0).to(tl.bfloat16), mask=mm[:, None] & (oi < S)[None, :]
        )


DOWN_TILE = {"BM": 64, "BK": 64, "warps": 4, "stages": 2}  # 0.32 ms at 6,400 rows on a 4090 (8 warps: 0.55)
NI = 16  # the inject rows of the padded down_inj weight (S = 4 real ones): the smallest tl.dot width


def pad_down_inj(w, R: int, S: int):
    """[R + S, K] (down then inject rows, model.build_model) -> [R + NI, K] with zero rows after the S inject rows, for down()"""
    assert w.shape[0] == R + S and S <= NI
    out = w.new_zeros(R + NI, w.shape[1])
    out[: R + S] = w
    return out.contiguous()


def down(x, w, R: int, S: int):
    """x [T, S H] bf16 (normed), w [R + NI, S H] bf16 (pad_down_inj) or [R, S H] (the final mixer: no injection) -> (u [T, R]
    bf16 = silu(down / S), inj [T, S] bf16 = 2 sigmoid(inject / S) or None): rowgemm.linear + fused.hc_mid_inj in one kernel"""
    T, K = x.shape
    has_inj = w.shape[0] > R
    assert x.stride(1) == 1 and w.is_contiguous() and w.shape[1] == K and (w.shape[0] == R + NI or not has_inj) and (R & (R - 1)) == 0
    u = torch.empty(T, R, dtype=torch.bfloat16, device=x.device)
    inj = torch.empty(T, S, dtype=torch.bfloat16, device=x.device) if has_inj else u
    t = DOWN_TILE
    _hc_down[(triton.cdiv(T, t["BM"]),)](
        x, w, u, inj, T, x.stride(0),
        S=S, K=K, R=R, NI=NI, BM=t["BM"], BK=t["BK"], INJ=has_inj, num_warps=t["warps"], num_stages=t["stages"],
    )  # fmt: skip
    return u, (inj if has_inj else None)
