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


# ------------------------------------------------------------------------------------------- the int8 GatedResidual (§12)
# Qwen4Options.hc_int8: the two HC GEMMs on the int8 tensor cores. The norm kernels write the normed streams as int8 per (row,
# block of 128 channels) with fp32 scales (`n8`, `sn`) plus each stream's rsqrt factor (`rs`) instead of the bf16 `normed`:
# `down8` runs the down / inject GEMM on n8 against the int8 block-quantized weights (quantize_w8) and quantizes its silu output
# per block for `up_mix8`, which rebuilds the bf16 normed values it mixes from the residual and rs (bit for bit the values the
# bf16 kernels read). Every reduction stays in a fixed order per row: batch-invariant as before; the numerics differ from the
# bf16 GEMMs by the int8 quantization of the HC GEMM inputs and weights (the gate of QWEN4.md §12).

QBLK = 128  # channels per activation / weight scale (= i8gemm.BLK)


@triton.jit
def _round(x):  # half away from zero (i8gemm._round)
    return tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))


@triton.jit
def _quant_row(g, n8, sn, row, s, S: tl.constexpr, H: tl.constexpr, QB: tl.constexpr):
    # g [H] fp32 (stream s of one row) -> int8 per block of QB channels at n8[row, s H ..], the scales at sn[row, s H / QB ..]
    g2 = tl.reshape(g, (H // QB, QB))
    sc = tl.maximum(tl.max(tl.abs(g2), 1), 1e-12) / 127.0
    ob = tl.arange(0, H // QB)
    oq = tl.arange(0, QB)
    tl.store(sn + row * (S * H // QB) + s * (H // QB) + ob, sc)
    tl.store(n8 + row * (S * H) + s * H + ob[:, None] * QB + oq[None, :], _round(g2 / sc[:, None]).to(tl.int8))


@triton.jit
def _norm8(x, w, n8, sn, rs, sxm, eps, S: tl.constexpr, H: tl.constexpr, QB: tl.constexpr):
    pid = tl.program_id(0)
    oh = tl.arange(0, H)
    row = pid.to(tl.int64)
    for s in tl.static_range(S):
        v = tl.load(x + row * sxm + s * H + oh).to(tl.float32)
        r = tl.rsqrt(tl.sum(v * v, 0) / H + eps)
        tl.store(rs + row * S + s, r)
        _quant_row(v * r * (1.0 + tl.load(w + s * H + oh).to(tl.float32)), n8, sn, row, s, S, H, QB)


@triton.jit
def _inject_norm8(x, h, inj, w, xo, n8, sn, rs, sxm, eps, S: tl.constexpr, H: tl.constexpr, QB: tl.constexpr):
    # _inject_norm with the normed streams quantized (per row and block) instead of stored in bf16
    pid = tl.program_id(0)
    oh = tl.arange(0, H)
    row = pid.to(tl.int64)
    hv = tl.load(h + row * H + oh).to(tl.float32)
    for s in tl.static_range(S):
        a = tl.load(inj + row * S + s).to(tl.float32)
        v = tl.load(x + row * sxm + s * H + oh).to(tl.float32)
        v = (v + (hv * a).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(xo + row * (S * H) + s * H + oh, v)
        vf = v.to(tl.float32)
        r = tl.rsqrt(tl.sum(vf * vf, 0) / H + eps)
        tl.store(rs + row * S + s, r)
        _quant_row(vf * r * (1.0 + tl.load(w + s * H + oh).to(tl.float32)), n8, sn, row, s, S, H, QB)


@triton.jit
def _slot(y, sy, row, j, oh, H: tl.constexpr, TOPK: tl.constexpr, Y8: tl.constexpr, YB: tl.constexpr):
    # slot j of row: the bf16 row, or the int8 row times its fp16 block scales (moe_w4a8.down(..., y_int8=True))
    if Y8:
        q = tl.load(y + row * (TOPK * H) + j * H + oh).to(tl.float32)
        sc = tl.load(sy + row * (TOPK * (H // YB)) + j * (H // YB) + oh // YB).to(tl.float32)
        return q * sc
    else:
        return tl.load(y + row * (TOPK * H) + j * H + oh).to(tl.float32)


@triton.jit
def _inject_norm_moe8(
    x, y, sy, shared, sgl, inj, w, xo, n8, sn, rs, sxm, ssg, eps,
    S: tl.constexpr, H: tl.constexpr, TOPK: tl.constexpr, QB: tl.constexpr, Y8: tl.constexpr, YB: tl.constexpr,
):  # fmt: skip
    # _inject_norm_moe with the normed streams quantized; Y8: the slots arrive as int8 with fp16 block scales
    pid = tl.program_id(0)
    oh = tl.arange(0, H)
    row = pid.to(tl.int64)
    acc = _slot(y, sy, row, TOPK - 1, oh, H, TOPK, Y8, YB)
    for j in tl.static_range(TOPK - 2, -1, -1):
        acc = acc + _slot(y, sy, row, j, oh, H, TOPK, Y8, YB)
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
        tl.store(rs + row * S + s, r)
        _quant_row(vf * r * (1.0 + tl.load(w + s * H + oh).to(tl.float32)), n8, sn, row, s, S, H, QB)


def _normed8_buffers(T: int, SH: int, S: int, device):
    n8 = torch.empty(T, SH, dtype=torch.int8, device=device)
    sn = torch.empty(T, SH // QBLK, dtype=torch.float32, device=device)
    rs = torch.empty(T, S, dtype=torch.float32, device=device)
    return n8, sn, rs


def norm8(x, w, S: int, eps: float):
    """x [T, S H] bf16 -> (n8 [T, S H] int8, sn [T, S H / 128] fp32, rs [T, S] fp32): the per-stream RMS norm with (1 + w)
    quantized per block of 128 channels, and each stream's rsqrt factor"""
    T, SH = x.shape
    H = SH // S
    assert x.stride(1) == 1 and (H & (H - 1)) == 0 and H % QBLK == 0
    n8, sn, rs = _normed8_buffers(T, SH, S, x.device)
    _norm8[(T,)](x, w, n8, sn, rs, x.stride(0), eps, S=S, H=H, QB=QBLK, num_warps=8)
    return n8, sn, rs


def inject_norm8(x, h, inj, w, S: int, eps: float):
    """inject_norm with the next norm quantized: -> (x + inject, (n8, sn, rs))"""
    T, SH = x.shape
    H = SH // S
    assert x.stride(1) == 1 and h.is_contiguous() and inj.is_contiguous() and h.shape == (T, H) and inj.shape == (T, S)
    xo = torch.empty_like(x)
    n8, sn, rs = _normed8_buffers(T, SH, S, x.device)
    _inject_norm8[(T,)](x, h, inj, w, xo, n8, sn, rs, x.stride(0), eps, S=S, H=H, QB=QBLK, num_warps=8)
    return xo, (n8, sn, rs)


def inject_norm_moe8(x, y, shared, sgl, inj, w, S: int, eps: float, sy=None):
    """inject_norm_moe with the next norm quantized: -> (x + inject(moe_out(...)), (n8, sn, rs)); y [T, k, H] bf16, or int8 with
    its fp16 block scales sy [T, k, H / YBLK] (moe_w4a8.down(..., y_int8=True)): each slot dequantized as it is read"""
    from spinf_serve.quant.moe_w4a8 import YBLK

    T, SH = x.shape
    H = SH // S
    k = y.shape[1]
    assert x.stride(1) == 1 and y.is_contiguous() and shared.is_contiguous() and inj.is_contiguous()
    assert y.shape == (T, k, H) and shared.shape == (T, H) and sgl.shape == (T, 1) and inj.shape == (T, S)
    y8 = sy is not None
    if y8:
        assert y.dtype == torch.int8 and sy.shape == (T, k, H // YBLK) and sy.is_contiguous()
    else:
        sy = y
    xo = torch.empty_like(x)
    n8, sn, rs = _normed8_buffers(T, SH, S, x.device)
    _inject_norm_moe8[(T,)](
        x, y, sy, shared, sgl, inj, w, xo, n8, sn, rs, x.stride(0), sgl.stride(0), eps,
        S=S, H=H, TOPK=k, QB=QBLK, Y8=y8, YB=YBLK, num_warps=8,
    )  # fmt: skip
    return xo, (n8, sn, rs)


def quantize_w8(w):
    """[N, K] bf16 weight -> (int8 [N, K], fp32 scales [N, K / 128]): per output channel and block of 128 inputs, absmax / 127,
    rounded half away from zero (the block-scaled int8 format of i8gemm.gemm_blk, made at load for the HC GEMMs)"""
    N, K = w.shape
    assert K % QBLK == 0
    wf = w.float().view(N, K // QBLK, QBLK)
    sc = (wf.abs().amax(-1) / 127.0).clamp(min=1e-12)
    q = wf / sc[..., None]
    q8 = torch.where(q >= 0, torch.floor(q + 0.5), torch.ceil(q - 0.5)).to(torch.int8).view(N, K)
    return q8.contiguous(), sc.contiguous()


@triton.jit
def _down8(
    n8, sn, w8, sw, u8, su, inj, M, S: tl.constexpr, K: tl.constexpr, R: tl.constexpr, NI: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, QB: tl.constexpr, BK: tl.constexpr, INJ: tl.constexpr,
):  # fmt: skip
    # program (pid_m, pid_n): rows pid_m BM .., the down columns pid_n BN .. (one quantization block of u); the last column
    # program also computes the NI (padded) inject columns. Per K block of QB channels: BK-wide exact int32 dots, then
    # acc += part * (sa[m] sw[n]) in fp32, ascending K (gemm_blk's arithmetic). Epilogue: d = bf16(acc) / S, u = silu(d)
    # quantized per (row, BN block) -> u8, su; inj = 2 sigmoid(bf16(acci) / S) in bf16
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    oi = tl.arange(0, NI)
    ok = tl.arange(0, BK)
    mm = om < M
    nkb = K // QB
    pa = n8 + om[:, None].to(tl.int64) * K + ok[None, :]
    psa = sn + om * nkb
    pw = w8 + on[None, :].to(tl.int64) * K + ok[:, None]
    psw = sw + on * nkb
    pwi = w8 + (R + oi)[None, :].to(tl.int64) * K + ok[:, None]
    pswi = sw + (R + oi) * nkb
    last = pid_n == tl.num_programs(1) - 1
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    acci = tl.zeros((BM, NI), dtype=tl.float32)
    for kb in range(0, nkb):
        part = tl.zeros((BM, BN), dtype=tl.int32)
        for j in tl.static_range(QB // BK):
            part = tl.dot(tl.load(pa + j * BK, mask=mm[:, None], other=0), tl.load(pw + j * BK), part)
        s_a = tl.load(psa + kb, mask=mm, other=0.0)
        acc += part.to(tl.float32) * (s_a[:, None] * tl.load(psw + kb)[None, :])
        if INJ:  # noqa: SIM102 (a constexpr branch around a runtime one)
            if last:
                parti = tl.zeros((BM, NI), dtype=tl.int32)
                for j in tl.static_range(QB // BK):
                    parti = tl.dot(tl.load(pa + j * BK, mask=mm[:, None], other=0), tl.load(pwi + j * BK), parti)
                acci += parti.to(tl.float32) * (s_a[:, None] * tl.load(pswi + kb)[None, :])
        pa += QB
        pw += QB
        pwi += QB
    d = acc.to(tl.bfloat16).to(tl.float32) / S
    uu = d / (libdevice.exp(-d) + 1.0)
    sc = tl.maximum(tl.max(tl.abs(uu), 1), 1e-12) / 127.0
    tl.store(su + om * (R // BN) + pid_n, sc, mask=mm)
    tl.store(u8 + om[:, None].to(tl.int64) * R + on[None, :], _round(uu / sc[:, None]).to(tl.int8), mask=mm[:, None])
    if INJ:  # noqa: SIM102
        if last:
            di = acci.to(tl.bfloat16).to(tl.float32) / S
            mi = mm[:, None] & (oi < S)[None, :]
            tl.store(inj + om[:, None].to(tl.int64) * S + oi[None, :], (tl.sigmoid(di) * 2.0).to(tl.bfloat16), mask=mi)


DOWN8_TILE = {"BM": 64, "BN": 128, "warps": 4, "stages": 2}
DOWN8_STEP = 64  # the K of one int8 dot (i8gemm.BLK_STEP)


def down8(normed8, w8, sw, R: int, S: int):
    """normed8 = (n8 [T, S H] int8, sn [T, S H / 128] fp32, rs) from the norm kernels; w8 [R + NI, S H] int8 + sw [R + NI, S H / 128]
    fp32 (quantize_w8 of pad_down_inj's weight; [R, S H] for the final mixer) -> (u8 [T, R] int8, su [T, R / 128] fp32: silu(down /
    S) quantized per block for up_mix8; inj [T, S] bf16 = 2 sigmoid(inject / S), or None)"""
    n8, sn, _ = normed8
    T, K = n8.shape
    has_inj = w8.shape[0] > R
    t = DOWN8_TILE
    assert n8.is_contiguous() and w8.is_contiguous() and sw.is_contiguous() and w8.shape[1] == K and sw.shape == (w8.shape[0], K // QBLK)
    assert (w8.shape[0] == R + NI or not has_inj) and R % t["BN"] == 0 and t["BN"] == QBLK
    u8 = torch.empty(T, R, dtype=torch.int8, device=n8.device)
    su = torch.empty(T, R // QBLK, dtype=torch.float32, device=n8.device)
    inj = torch.empty(T, S, dtype=torch.bfloat16, device=n8.device) if has_inj else u8
    _down8[(triton.cdiv(T, t["BM"]), R // t["BN"])](
        n8, sn, w8, sw, u8, su, inj, T,
        S=S, K=K, R=R, NI=NI, BM=t["BM"], BN=t["BN"], QB=QBLK, BK=DOWN8_STEP, INJ=has_inj, num_warps=t["warps"], num_stages=t["stages"],
    )  # fmt: skip
    return u8, su, (inj if has_inj else None)


@triton.jit
def _up_mix8(
    u8, su, w8, sw, x, rs, nw, out, M, sxm, S: tl.constexpr, H: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr,
    QB: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    # u8 [M, R] int8 + su [M, R / QB]; w8 [S H, R] int8 + sw [S H, R / QB]; x [M, S H] bf16 (the residual), rs [M, S] fp32, nw
    # [S H] (the norm weight) -> out [M, H] bf16 = mean over s of sigmoid(up_s) x normed_s, where up_s = the block-scaled int8
    # GEMM (exact int32 dots of BK, fp32 scaling per QB block in ascending order) and normed_s = bf16(x_s r_s (1 + nw_s)), the
    # value the bf16 norm kernels store. Tile (BM rows, BH hidden columns)
    pid_m, pid_h = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    oh = pid_h * BH + tl.arange(0, BH)
    ok = tl.arange(0, BK)
    mm = om < M
    nkb: tl.constexpr = R // QB
    acc = tl.zeros((BM, BH), dtype=tl.float32)
    for s in tl.static_range(S):
        rows = (s * H + oh).to(tl.int64)
        up = tl.zeros((BM, BH), dtype=tl.float32)
        for kb in tl.static_range(nkb):
            part = tl.zeros((BM, BH), dtype=tl.int32)
            for j in tl.static_range(QB // BK):
                a = tl.load(u8 + om[:, None].to(tl.int64) * R + kb * QB + j * BK + ok[None, :], mask=mm[:, None], other=0)
                b = tl.load(w8 + rows[None, :] * R + kb * QB + j * BK + ok[:, None])
                part = tl.dot(a, b, part)
            s_a = tl.load(su + om * nkb + kb, mask=mm, other=0.0)
            up += part.to(tl.float32) * (s_a[:, None] * tl.load(sw + rows * nkb + kb)[None, :])
        v = tl.load(x + om[:, None].to(tl.int64) * sxm + (s * H + oh)[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        r = tl.load(rs + om * S + s, mask=mm, other=0.0)
        n = (v * r[:, None] * (1.0 + tl.load(nw + s * H + oh).to(tl.float32))[None, :]).to(tl.bfloat16)
        acc += tl.sigmoid(up) * n.to(tl.float32)
    tl.store(out + om[:, None].to(tl.int64) * H + oh[None, :], (acc / S).to(tl.bfloat16), mask=mm[:, None])


UP_MIX8_TILE = {"BM": 64, "BH": 64, "warps": 4, "stages": 2}


def up_mix8(u8, su, w8, sw, x, normed8, nw, S: int):
    """u8 / su from down8, w8 [S H, R] int8 + sw [S H, R / 128] fp32 (quantize_w8 of up_w), x [T, S H] bf16 (the residual the
    norm kernel read), normed8 (for rs), nw [S H] the norm weight -> the block input [T, H] bf16"""
    _, _, rs = normed8
    T, R = u8.shape
    SH = w8.shape[0]
    H = SH // S
    t = UP_MIX8_TILE
    assert w8.shape == (SH, R) and sw.shape == (SH, R // QBLK) and u8.is_contiguous() and su.shape == (T, R // QBLK)
    assert x.shape == (T, SH) and x.stride(1) == 1 and rs.shape == (T, S) and rs.is_contiguous() and R % QBLK == 0
    out = torch.empty(T, H, dtype=torch.bfloat16, device=u8.device)
    _up_mix8[(triton.cdiv(T, t["BM"]), H // t["BH"])](
        u8, su, w8, sw, x, rs, nw, out, T, x.stride(0),
        S=S, H=H, R=R, BM=t["BM"], BH=t["BH"], QB=QBLK, BK=DOWN8_STEP, num_warps=t["warps"], num_stages=t["stages"],
    )  # fmt: skip
    return out


def gated_residual8(x, normed8, down_w8, down_sw, up_w8, up_sw, nw, R: int, S: int):
    """the GatedResidual on the int8 kernels: -> (block input [T, H] bf16, inject weights [T, S] bf16 or None)"""
    u8, su, inj = down8(normed8, down_w8, down_sw, R, S)
    return up_mix8(u8, su, up_w8, up_sw, x, normed8, nw, S), inj
