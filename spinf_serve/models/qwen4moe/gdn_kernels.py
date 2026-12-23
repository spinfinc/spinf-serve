"""The Gated DeltaNet's elementwise work as Triton kernels (docs/QWEN4.md §11), replacing the compiled fused.gdn_pre / gdn_post:

  pre   per (row tile, head): the 4-tap causal conv along the path (masked gathers, fp32, tap order), silu, and for the q / k heads
        the l2 normalisation; q, k, v written contiguous ([R, heads, 128] bf16, no copies before the recurrent kernels)
  post  per (row tile, head): RMS norm of the delta rule's output x norm_w x sigmoid(z) -> bf16, and the block int8 quantization of
        the out_proj's input (the block is the head: one absmax per (row, head))

Bit-identical to the inductor kernels they replace (checked on random data and in the parity run): the same fp32 expression order,
libdevice's exp / rsqrt / log1p as inductor emits them, no bf16 rounding of the silu value before the norm (inductor keeps a fused
chain in fp32: fused.py), the tap sum written as inductor's expression tree (so the compiler's fma contraction falls the same
way), and the 128-wide reductions as tl.sum, whose result over 128 fp32 values measured the same for every tile and warp count
tried (Triton reduces in a fixed tree). Every program's arithmetic depends on its own rows only (batch invariance)."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _sum128(sq):
    # sq [BM, 128] fp32 -> [BM]: the sum in the association order of the compiled gdn_pre's reduction kernel (inductor, the
    # engine's deterministic config: a [XBLOCK, 128] tile on two warps with one element per lane, lane t of warp w holding
    # columns 32 w + t and 32 w + t + 64, added first; then the xor butterfly over the 32 lanes of a warp with offsets 16, 8, 4,
    # 2, 1; the two warps last). Written as sums over axes of size 2 (one fp32 add each), so this kernel's own tile and warp
    # count do not change the result. (The compiled gdn_post's persistent kernel reduces in another order: _post.)
    BM: tl.constexpr = sq.shape[0]
    s = tl.sum(tl.reshape(sq, (BM, 2, 64)), 1)  # [BM, 64]: t + (t + 64)
    s = tl.sum(tl.reshape(s, (BM, 2, 2, 16)), 2)  # per warp: l + (l + 16)
    s = tl.sum(tl.reshape(s, (BM, 2, 2, 8)), 2)
    s = tl.sum(tl.reshape(s, (BM, 2, 2, 4)), 2)
    s = tl.sum(tl.reshape(s, (BM, 2, 2, 2)), 2)
    s = tl.sum(tl.reshape(s, (BM, 2, 2, 1)), 2)
    return tl.sum(tl.reshape(s, (BM, 2)), 1)  # warp 0 + warp 1


@triton.jit
def _tap(qkv, idx, cw, om, od, mm, R, sxm, j: tl.constexpr):
    t = tl.load(idx + om * 4 + j, mask=mm, other=R)
    ok = (t < R).to(tl.float32)
    tc = tl.minimum(t, R - 1)
    x = tl.load(qkv + tc[:, None].to(tl.int64) * sxm + od[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    w = tl.load(cw + od * 4 + j)
    return (x * ok[:, None]) * w[None, :]


@triton.jit
def _pre(qkv, idx, cw, q, k, v, R, C, sxm, NQK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr):
    # qkv [R, C] bf16 (q heads, k heads, v heads of D), idx [R, 4] int64 tap rows (R = none), cw [C, 4] fp32; head slot pid_h:
    # the columns [pid_h D, (pid_h + 1) D); slots < NQK are q / k heads (normalised), the rest v
    pid_m, pid_h = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    mm = om < R
    od = pid_h * D + tl.arange(0, D)
    # the taps as inductor's chain: t_j = (x_j * ok_j) * w_j, y = ((t_0 + t_1) + t_2) + t_3 (the same expression tree, so the
    # compiler's fma contraction falls the same way)
    y = _tap(qkv, idx, cw, om, od, mm, R, sxm, 0)
    for j in tl.static_range(1, 4):
        y = y + _tap(qkv, idx, cw, om, od, mm, R, sxm, j)
    a = y / (libdevice.exp(-y) + 1.0)  # silu, as inductor lowers it
    if pid_h < NQK:
        # the squares masked as inductor's accumulator is (a select between the adds and the multiplies: without it the
        # compiler contracts the tree's first adds with the squares into fmas, and the sum differs in the last bit)
        sq = tl.where(mm[:, None], a * a, 0.0)
        r = libdevice.rsqrt(_sum128(sq) + 1e-6)
        out = (a * r[:, None]).to(tl.bfloat16)
        if pid_h < NQK // 2:
            tl.store(q + om[:, None].to(tl.int64) * (NQK // 2 * D) + od[None, :], out, mask=mm[:, None])
        else:
            tl.store(k + om[:, None].to(tl.int64) * (NQK // 2 * D) + (od - NQK // 2 * D)[None, :], out, mask=mm[:, None])
    else:
        tl.store(v + om[:, None].to(tl.int64) * (C - NQK * D) + (od - NQK * D)[None, :], a.to(tl.bfloat16), mask=mm[:, None])


PRE_TILE = {"BM": 16, "warps": 4}


def pre(qkv, conv_idx, conv_wf, hk: int, hv: int, dk: int, dv: int):
    """qkv [R, 2 hk dk + hv dv] bf16 (the in_proj's q k v columns, any row stride), conv_idx [R, 4] int64 (plan.conv), conv_wf
    [C, 4] fp32 ->
    q, k [R, hk, dk] (l2-normalised), v [R, hv, dv] bf16, all contiguous (fused.gdn_pre's first three outputs)"""
    R, C = qkv.shape
    assert dk == dv == 128 and 2 * hk * dk + hv * dv == C and qkv.stride(1) == 1 and conv_idx.shape == (R, 4)
    assert conv_idx.is_contiguous()
    assert conv_wf.shape == (C, 4) and conv_wf.is_contiguous() and conv_wf.dtype == torch.float32
    q = torch.empty(R, hk, dk, dtype=torch.bfloat16, device=qkv.device)
    k = torch.empty(R, hk, dk, dtype=torch.bfloat16, device=qkv.device)
    v = torch.empty(R, hv, dv, dtype=torch.bfloat16, device=qkv.device)
    BM = PRE_TILE["BM"]
    _pre[(triton.cdiv(R, BM), 2 * hk + hv)](
        qkv, conv_idx, conv_wf, q, k, v, R, C, qkv.stride(0), NQK=2 * hk, D=dk, BM=BM, num_warps=PRE_TILE["warps"]
    )
    return q, k, v


@triton.jit
def _gates(ba, A_log, dt_bias, beta, g, R, HV: tl.constexpr, BM: tl.constexpr):
    # ba [R, 2 HV] bf16 (b then a) -> beta [R, HV] bf16 = sigmoid(b), g [R, HV] fp32 = -exp(A_log) softplus(a + dt_bias)
    pid = tl.program_id(0)
    om = pid * BM + tl.arange(0, BM)
    mm = om < R
    oh = tl.arange(0, HV)
    b = tl.load(ba + om[:, None] * (2 * HV) + oh[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    a = tl.load(ba + om[:, None] * (2 * HV) + HV + oh[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    tl.store(beta + om[:, None] * HV + oh[None, :], tl.sigmoid(b).to(tl.bfloat16), mask=mm[:, None])
    x = a + tl.load(dt_bias + oh).to(tl.float32)[None, :]
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    tl.store(g + om[:, None] * HV + oh[None, :], (-libdevice.exp(tl.load(A_log + oh).to(tl.float32)))[None, :] * sp, mask=mm[:, None])


def gates(ba, A_log, dt_bias, hv: int):
    """ba [R, 2 hv] bf16 -> (beta [R, hv] bf16, g [R, hv] fp32): fused.gdn_pre's last two outputs"""
    R = ba.shape[0]
    assert ba.shape == (R, 2 * hv) and ba.is_contiguous()
    beta = torch.empty(R, hv, dtype=torch.bfloat16, device=ba.device)
    g = torch.empty(R, hv, dtype=torch.float32, device=ba.device)
    BM = 32
    _gates[(triton.cdiv(R, BM),)](ba, A_log, dt_bias, beta, g, R, HV=hv, BM=BM, num_warps=4)
    return beta, g


@triton.jit
def _post(o, z, w, out8, sx, R, sz, eps, HV: tl.constexpr, D: tl.constexpr, BM: tl.constexpr):
    # o [R, HV, D] bf16, z [R, HV D] bf16, w [D] bf16 -> y = (w * (o * rsqrt(mean(o^2) + eps))) * sigmoid(z) in bf16 (fused.gdn_post
    # as inductor lowers it), then i8gemm._quant's block quantization of y with the head as the block: out8 [R, HV D] int8, sx
    # [R, HV] fp32
    pid_m, pid_h = tl.program_id(0), tl.program_id(1)
    om = pid_m * BM + tl.arange(0, BM)
    mm = om < R
    od = tl.arange(0, D)
    off = om[:, None].to(tl.int64) * (HV * D) + pid_h * D + od[None, :]
    of = tl.load(o + off, mask=mm[:, None], other=0.0).to(tl.float32)
    sq = tl.where(mm[:, None], of * of, 0.0)  # as in _pre: no fma contraction into the reduction tree
    # tl.sum over this tile ([BM, 128] bf16 rows on POST_TILE's warps: two rows per warp) adds in the order of the compiled
    # gdn_post's persistent reduction kernel (inductor's deterministic config: XBLOCK 8 on two warps); the tree follows the
    # layout Triton gives the tile, so another tile / warp count changes it ([16, 128] on 4 warps does not match, [2, 128] on
    # one warp does; tests/test_qwen4_kernels.py checks the pair)
    r = libdevice.rsqrt(tl.sum(sq, 1) / D + eps)
    zo = om[:, None].to(tl.int64) * sz + pid_h * D + od[None, :]
    y = (tl.load(w + od).to(tl.float32)[None, :] * (of * r[:, None])) * tl.sigmoid(
        tl.load(z + zo, mask=mm[:, None], other=0.0).to(tl.float32)
    )
    v = y.to(tl.bfloat16).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(v), 1), 1e-12) / 127.0
    q = v / sc[:, None]
    q = tl.where(q >= 0, tl.floor(q + 0.5), tl.ceil(q - 0.5))
    tl.store(out8 + off, q.to(tl.int8), mask=mm[:, None])
    tl.store(sx + om * HV + pid_h, sc, mask=mm)


POST_TILE = {"BM": 16, "warps": 8}  # fixed: the reduction order (see _post)


def post_q(o, z, norm_w, eps: float):
    """o [R, hv, dv] bf16 (the delta rule's output), z [R, hv dv] bf16 (any row stride), norm_w [dv] -> the out_proj's int8 input:
    (x8 [R, hv dv]
    int8, sx [R, hv] fp32) = i8gemm.quantize(fused.gdn_post(o, z, norm_w, eps)) in one pass (dv = the quantization block)"""
    R, hv, dv = o.shape
    assert dv == 128 and o.is_contiguous() and z.shape == (R, hv * dv) and z.stride(1) == 1 and norm_w.shape == (dv,)
    out8 = torch.empty(R, hv * dv, dtype=torch.int8, device=o.device)
    sx = torch.empty(R, hv, dtype=torch.float32, device=o.device)
    BM = POST_TILE["BM"]
    _post[(triton.cdiv(R, BM), hv)](o, z, norm_w, out8, sx, R, z.stride(0), eps, HV=hv, D=dv, BM=BM, num_warps=POST_TILE["warps"])
    return out8, sx
