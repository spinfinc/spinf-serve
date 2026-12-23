"""Grouped W4A8 GEMMs for the routed experts of a MoE layer (models/qwen4moe, docs/QWEN4.md §10): the GPTQ int4 group-64 expert
weights read as nibbles (repacked once at load so that a 128-block's two groups are the low and the high nibbles of the same bytes,
`pair_pack`; sign-shifted to int8 four at a time in registers, `_lo4` / `_hi4`) against int8 activations with a scale per token and
block of 128 input channels (quant/i8gemm.quantize), on the int8 tensor cores. Two kernels per layer:

  gate_up   per (token, slot) pair, sorted by expert: g = x W_gate^T, u = x W_up^T, h = silu(g) u in fp32, then h quantized to
            int8 per (pair, block of 128 intermediate channels) in the same program (one program's BN = 128 columns are one block)
  down      per pair: y = h W_down^T times the pair's routing weight, written in bf16 to its (token, slot) row of a [T, k, H] buffer;
            `combine` sums a token's k slots in slot order in fp32 (no atomics)

Numerics (the batch-invariance argument of i8gemm, per 64-group): the dot product of a 64-group is exact in int32 (|x| <= 127,
|w| <= 8, 64 terms); the two groups of an activation block are scaled by their weight group scales and summed, the sum scaled by
the pair's activation scale and added to the fp32 accumulator, in ascending block order. A pair's row of the result therefore
depends on its own activations and its expert only: not on which other pairs share its tile, on the tile shape, or on how many
tokens the batch holds. No split-K, no atomics, fixed constexpr tiles (never tuned by shape at run time). The round-3 form
(QWEN4.md §12: two K = 64 dots per block instead of four of K = 32, the packed dequant) computes the same numbers as the 0.1.4
and 0.1.5 kernels bit for bit.

The pairs are grouped by expert on the device without a host synchronisation (`plan`): each expert's pairs are padded to a multiple
of BM rows (vLLM's moe_align_block_size idea), a program handles BM consecutive padded positions of one expert, padding rows are
masked loads and ignored stores. The grid is sized for the worst case (every expert padded), programs past the last padded block
exit at once.
"""

import torch
import triton
import triton.language as tl

GROUP = 64  # input channels per weight scale (the checkpoint's int4 group)
BLK = 128  # input channels per activation scale (= i8gemm.BLK, = the gate_up kernel's BN: one block of h per program)
BM = 64  # pairs per program (the padding unit of plan)
GATE_UP_TILE = {"BN": BLK, "warps": 8, "stages": 2}  # measured on a 4090 (QWEN4.md §10, §12); fixed, never tuned by shape
DOWN_TILE = {"BN": 128, "warps": 4, "stages": 2}


def plan(idx: torch.Tensor, n_experts: int, bm: int = BM):
    """idx [T, k] int64 expert choices -> (sorted_pairs [NB bm] int64: the pair index t k + j at each padded position, -1 at a
    padding row; blk_expert [NB] int64: the expert of each block of bm positions, -1 past the last block). Pairs are sorted by
    expert (stable: by pair index within an expert), each expert's run padded to a multiple of bm. Device-side only (no sync);
    NB = the worst case for T k pairs over n_experts experts, so the shapes depend on T alone."""
    T, k = idx.shape
    P = T * k
    dev = idx.device
    NB = (P + n_experts * (bm - 1)) // bm
    flat = idx.reshape(-1)
    e_sorted, perm = torch.sort(flat, stable=True)
    # a histogram without bincount: bincount sizes its output from the data's max, a device-to-host read per call that
    # stalls the launch queue once per layer (the whole plan is otherwise sync-free)
    counts = torch.zeros(n_experts, dtype=torch.int64, device=dev).scatter_add_(0, e_sorted, torch.ones_like(e_sorted))
    padded = (counts + bm - 1) // bm * bm
    pstart = torch.cumsum(padded, 0) - padded
    ustart = torch.cumsum(counts, 0) - counts
    pos = pstart[e_sorted] + (torch.arange(P, device=dev) - ustart[e_sorted])
    sorted_pairs = torch.full((NB * bm,), -1, dtype=torch.int64, device=dev)
    sorted_pairs[pos] = perm
    # the expert of each block: a mark (e + 1) at the first block of every expert with pairs, carried forward by a cummax; blocks
    # at or past the total exit in the kernel. Experts without pairs write 0 (amax keeps the real mark on a shared start).
    marks = torch.zeros(NB + 1, dtype=torch.int64, device=dev)
    vals = torch.where(counts > 0, torch.arange(1, n_experts + 1, device=dev), torch.zeros((), dtype=torch.int64, device=dev))
    marks.scatter_reduce_(0, pstart // bm, vals, reduce="amax")
    blk_expert = torch.cummax(marks[:NB], 0).values - 1
    total_blocks = padded.sum() // bm
    blk_expert = torch.where(torch.arange(NB, device=dev) < total_blocks, blk_expert, torch.full_like(blk_expert, -1))
    return sorted_pairs, blk_expert


@triton.jit
def _round(x):  # half away from zero (i8gemm._round)
    return tl.where(x >= 0, tl.floor(x + 0.5), tl.ceil(x - 0.5))


def pair_pack(q, blk: int = BLK):
    """the kernels' weight layout, made once at load: [..., K / 2] uint8 with adjacent inputs in one byte (the checkpoint: input
    2 j in the low nibble of byte j, 2 j + 1 in the high one) -> [..., K / 2] uint8 where, for the block kb of `blk` inputs, byte
    kb blk / 2 + t holds input kb blk + t (low nibble) and input kb blk + blk / 2 + t (high nibble): the low nibbles of a
    block's bytes are its first group of GROUP inputs, the high nibbles its second, so a block is two K = GROUP dots on tiles
    read straight from memory, against activations in their natural order (QWEN4.md §12)"""
    *lead, K2 = q.shape
    K = 2 * K2
    assert K % blk == 0 and blk == 2 * GROUP
    nib = torch.stack([q & 15, q >> 4], -1).reshape(*lead, K // blk, 2, blk // 2)  # natural order, split into the two groups
    return (nib[..., 0, :] | (nib[..., 1, :] << 4)).reshape(*lead, K2).contiguous()


@triton.jit
def _lo4(q):
    # four packed uint8 in one 32-bit register -> their low nibbles as four int8 (nibble - 8) in one register: per byte
    # m = (q & 0x0F) ^ 0x08 is nibble - 8 in 4-bit two's complement; its sign (bit 3, set when the nibble was < 8) is spread
    # to bits 4-7 by adding 30 x bit 3 (= 0xF0 when set, no carry between bytes). lop3 0x6A = (a & b) ^ c
    return tl.inline_asm_elementwise(
        "{ .reg .b32 m, b; lop3.b32 m, $1, 0x0F0F0F0F, 0x08080808, 0x6A; and.b32 b, m, 0x08080808; mad.lo.u32 $0, b, 30, m; }",
        "=r,r", [q], dtype=tl.int8, is_pure=True, pack=4,
    )  # fmt: skip


@triton.jit
def _hi4(q):
    # as _lo4 for the high nibbles
    return tl.inline_asm_elementwise(
        "{ .reg .b32 m, b, s; shr.u32 s, $1, 4; lop3.b32 m, s, 0x0F0F0F0F, 0x08080808, 0x6A; and.b32 b, m, 0x08080808; "
        "mad.lo.u32 $0, b, 30, m; }",
        "=r,r", [q], dtype=tl.int8, is_pure=True, pack=4,
    )  # fmt: skip


@triton.jit
def _gate_up(
    x8, sx, sorted_pairs, blk_expert, wq, ws, h8, sh,
    K, I, TOPK: tl.constexpr, G: tl.constexpr, BLKA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    # x8 [T, K] int8, sx [T, K / BLKA] fp32; wq [E, 2 I, K / 2] uint8 in pair_pack order (gate rows then up rows), ws
    # [E, 2 I, K / G] fp16; h8 [NB BM, I] int8, sh [NB BM, I / BN] fp32 (BN == BLKA: a program's columns are one activation
    # block of the down kernel). Per activation block (two groups): the two groups' exact int32 dots are scaled by their weight
    # group scales, summed, scaled by the block's activation scale and added to the fp32 accumulator
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    e = tl.load(blk_expert + pid_m)
    if e < 0:
        return
    om = pid_m * BM + tl.arange(0, BM)
    pair = tl.load(sorted_pairs + om)
    valid = pair >= 0
    tok = tl.where(valid, pair // TOPK, 0).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN)
    og = tl.arange(0, G)
    nkb = K // BLKA
    pa = x8 + tok[:, None] * K + og[None, :]
    psa = sx + tok * nkb
    wrow = e.to(tl.int64) * (2 * I) + on
    pg = wq + wrow[None, :] * (K // 2) + og[:, None]  # [G bytes, BN]: block kb's bytes at + kb G
    pu = pg + I * (K // 2)
    psg = ws + wrow * (K // G)
    psu = psg + I * (K // G)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        sa = tl.load(psa + kb, mask=valid, other=0.0)
        a0 = tl.load(pa + kb * BLKA, mask=valid[:, None], other=0)  # the block's first group of inputs
        a1 = tl.load(pa + kb * BLKA + G, mask=valid[:, None], other=0)  # its second
        qg = tl.load(pg + kb * G)
        qu = tl.load(pu + kb * G)
        tg = tl.zeros((BM, BN), dtype=tl.float32)
        tg += tl.dot(a0, _lo4(qg)).to(tl.float32) * tl.load(psg + 2 * kb).to(tl.float32)[None, :]
        tg += tl.dot(a1, _hi4(qg)).to(tl.float32) * tl.load(psg + 2 * kb + 1).to(tl.float32)[None, :]
        tu = tl.zeros((BM, BN), dtype=tl.float32)
        tu += tl.dot(a0, _lo4(qu)).to(tl.float32) * tl.load(psu + 2 * kb).to(tl.float32)[None, :]
        tu += tl.dot(a1, _hi4(qu)).to(tl.float32) * tl.load(psu + 2 * kb + 1).to(tl.float32)[None, :]
        acc_g += tg * sa[:, None]
        acc_u += tu * sa[:, None]
    h = acc_g * tl.sigmoid(acc_g) * acc_u
    sc = tl.maximum(tl.max(tl.abs(h), 1), 1e-12) / 127.0
    tl.store(sh + om * (I // BN) + pid_n, sc, mask=valid)
    tl.store(h8 + om[:, None].to(tl.int64) * I + on[None, :], _round(h / sc[:, None]).to(tl.int8), mask=valid[:, None])


@triton.jit
def _down(
    h8, sh, sorted_pairs, blk_expert, wq, ws, rw, y, sy,
    I, H, TOPK: tl.constexpr, G: tl.constexpr, BLKA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, Y8: tl.constexpr, YB: tl.constexpr,
):  # fmt: skip
    # h8 [NB BM, I] int8, sh [NB BM, I / BLKA] fp32 (padded positions); wq [E, H, I / 2] uint8 in pair_pack order, ws
    # [E, H, I / G] fp16; rw [T TOPK] routing weights (any float dtype); y [T TOPK, H]: row pair = y_pair * rw[pair], in bf16,
    # or with Y8 as int8 per block of YB columns with the fp16 scales sy [T TOPK, H / YB] (absmax / 127, half away from zero)
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    e = tl.load(blk_expert + pid_m)
    if e < 0:
        return
    om = pid_m * BM + tl.arange(0, BM)
    pair = tl.load(sorted_pairs + om)
    valid = pair >= 0
    on = pid_n * BN + tl.arange(0, BN)
    og = tl.arange(0, G)
    nkb = I // BLKA
    pa = h8 + om[:, None].to(tl.int64) * I + og[None, :]
    psa = sh + om * nkb
    wrow = e.to(tl.int64) * H + on
    pw = wq + wrow[None, :] * (I // 2) + og[:, None]
    psw = ws + wrow * (I // G)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        sa = tl.load(psa + kb, mask=valid, other=0.0)
        a0 = tl.load(pa + kb * BLKA, mask=valid[:, None], other=0)
        a1 = tl.load(pa + kb * BLKA + G, mask=valid[:, None], other=0)
        q = tl.load(pw + kb * G)
        t = tl.zeros((BM, BN), dtype=tl.float32)
        t += tl.dot(a0, _lo4(q)).to(tl.float32) * tl.load(psw + 2 * kb).to(tl.float32)[None, :]
        t += tl.dot(a1, _hi4(q)).to(tl.float32) * tl.load(psw + 2 * kb + 1).to(tl.float32)[None, :]
        acc += t * sa[:, None]
    r = tl.load(rw + tl.where(valid, pair, 0), mask=valid, other=0.0).to(tl.float32)
    out = acc * r[:, None]
    prow = tl.where(valid, pair, 0).to(tl.int64)
    if Y8:
        o3 = tl.reshape(out, (BM, BN // YB, YB))
        sc = tl.maximum(tl.max(tl.abs(o3), 2), 1e-12) / 127.0  # [BM, BN / YB]
        sc16 = sc.to(tl.float16)
        q = _round(o3 / sc16.to(tl.float32)[:, :, None])  # quantized against the stored (fp16) scale
        ob = pid_n * (BN // YB) + tl.arange(0, BN // YB)
        tl.store(sy + prow[:, None] * (H // YB) + ob[None, :], sc16, mask=valid[:, None])
        tl.store(y + prow[:, None] * H + on[None, :], tl.reshape(q, (BM, BN)).to(tl.int8), mask=valid[:, None])
    else:
        tl.store(y + prow[:, None] * H + on[None, :], out.to(tl.bfloat16), mask=valid[:, None])


def gate_up(x8, sx, sorted_pairs, blk_expert, wq, ws, inter: int, top_k: int):
    """x8 [T, K] int8, sx [T, K / BLK] fp32 (i8gemm.quantize), the plan, wq [E, 2 I, K / 2] uint8 (pair_pack), ws [E, 2 I, K / G]
    fp16 -> (h8 [NB BM, I] int8, sh [NB BM, I / BLK] fp32) at the padded positions"""
    T, K = x8.shape
    E, N2, K2 = wq.shape
    assert 2 * inter == N2 and K2 * 2 == K and K % BLK == 0 and inter % BLK == 0
    assert ws.shape == (E, N2, K // GROUP) and sx.shape == (T, K // BLK) and sx.is_contiguous() and x8.is_contiguous()
    NB = blk_expert.shape[0]
    assert sorted_pairs.shape[0] == NB * BM
    h8 = torch.empty(NB * BM, inter, dtype=torch.int8, device=x8.device)
    sh = torch.empty(NB * BM, inter // BLK, dtype=torch.float32, device=x8.device)
    BN = GATE_UP_TILE["BN"]
    _gate_up[(NB, inter // BN)](
        x8, sx, sorted_pairs, blk_expert, wq, ws, h8, sh, K, inter,
        TOPK=top_k, G=GROUP, BLKA=BLK, BM=BM, BN=BN, num_warps=GATE_UP_TILE["warps"], num_stages=GATE_UP_TILE["stages"],
    )  # fmt: skip
    return h8, sh


YBLK = 32  # columns per scale of the int8 expert output (down(..., y_int8=True)): small, so an outlier channel's block is small


def down(h8, sh, sorted_pairs, blk_expert, wq, ws, rw, top_k: int, y_int8: bool = False):
    """h8 / sh from gate_up, the plan, wq [E, H, I / 2] uint8 (pair_pack), ws [E, H, I / G] fp16, rw [T, k] routing weights -> y
    [T, k, H]: each pair's expert output times its routing weight, in bf16 (y_int8=False: the 0.1.4 / 0.1.5 numerics) or as
    (int8 [T, k, H], fp16 scales [T, k, H / YBLK]) quantized per pair and block of YBLK columns (QWEN4.md §12: half the traffic of
    the largest intermediate; the slots are summed from these by hc_kernels.inject_norm_moe8). Rows of pairs that do not exist
    are left as allocated: the combine reads the T k real pairs only, which the plan all places"""
    E, H, I2 = wq.shape
    I = 2 * I2
    assert h8.shape[1] == I and ws.shape == (E, H, I // GROUP) and I % BLK == 0
    NB = blk_expert.shape[0]
    T, k = rw.shape
    assert k == top_k and rw.is_contiguous()
    BN = DOWN_TILE["BN"]
    if y_int8:
        assert BN % YBLK == 0
        y = torch.empty(T * k, H, dtype=torch.int8, device=h8.device)
        sy = torch.empty(T * k, H // YBLK, dtype=torch.float16, device=h8.device)
    else:
        y = torch.empty(T * k, H, dtype=torch.bfloat16, device=h8.device)
        sy = y
    _down[(NB, H // BN)](
        h8, sh, sorted_pairs, blk_expert, wq, ws, rw, y, sy, I, H,
        TOPK=top_k, G=GROUP, BLKA=BLK, BM=BM, BN=BN, Y8=y_int8, YB=YBLK,
        num_warps=DOWN_TILE["warps"], num_stages=DOWN_TILE["stages"],
    )  # fmt: skip
    if y_int8:
        return y.view(T, k, H), sy.view(T, k, H // YBLK)
    return y.view(T, k, H)


def combine(y, sy=None):
    """y [T, k, H] bf16 (down) -> [T, H] bf16: the k slots summed in slot order in fp32; with sy (the int8 form) each slot is
    dequantized first"""
    if sy is not None:
        T, k, H = y.shape
        y = (y.float().view(T, k, H // YBLK, YBLK) * sy.float()[..., None]).view(T, k, H)
    return y.float().sum(1).to(torch.bfloat16)


def experts_forward(x, idx, rw, gate_up_q, gate_up_s, down_q, down_s, inter: int, y_int8: bool = False):
    """the routed experts of one layer on x [T, K] bf16 with the router's idx [T, k] / weights rw [T, k] -> [T, H] bf16; the
    weights in the checkpoint's layout (pair_pack is applied here; the model does it once at load)"""
    from spinf_serve.quant.i8gemm import quantize

    x8, sx = quantize(x)
    sp, be = plan(idx, gate_up_q.shape[0])
    h8, sh = gate_up(x8, sx, sp, be, pair_pack(gate_up_q), gate_up_s, inter, idx.shape[1])
    if y_int8:
        return combine(*down(h8, sh, sp, be, pair_pack(down_q), down_s, rw.contiguous(), idx.shape[1], y_int8=True))
    return combine(down(h8, sh, sp, be, pair_pack(down_q), down_s, rw.contiguous(), idx.shape[1]))


# ------------------------------------------------------------------------------------------------ the arithmetic, in torch
def reference(x8, sx, idx, rw, gate_up_q, gate_up_s, down_q, down_s, inter: int):
    """the kernels' arithmetic in plain torch (fp64 accumulation stands in for the exact int32 dots; the same fp32 scaling and
    group order; the same int8 requantization of h) -> [T, H] fp32 before the final bf16 rounding; for tests, any device"""
    T, K = x8.shape
    k = idx.shape[1]
    G, A = GROUP, BLK
    out = torch.zeros(T, down_q.shape[1], dtype=torch.float32, device=x8.device)
    for t in range(T):
        acc_t = torch.zeros(down_q.shape[1], dtype=torch.float32, device=x8.device)
        for j in range(k):
            e = int(idx[t, j])
            wgu = torch.stack([(gate_up_q[e] & 15), (gate_up_q[e] >> 4)], -1).reshape(2 * inter, K).to(torch.int32) - 8
            gu = torch.zeros(2 * inter, dtype=torch.float32, device=x8.device)
            for kb in range(K // A):
                tb = torch.zeros(2 * inter, dtype=torch.float32, device=x8.device)
                for kg in range(kb * (A // G), (kb + 1) * (A // G)):
                    d = (wgu[:, kg * G : (kg + 1) * G].to(torch.int64) * x8[t, kg * G : (kg + 1) * G].to(torch.int64)[None]).sum(1)
                    tb = tb + d.to(torch.float32) * gate_up_s[e, :, kg].float()
                gu = gu + tb * sx[t, kb]
            g, u = gu[:inter], gu[inter:]
            h = g * torch.sigmoid(g) * u
            hb = h.view(inter // A, A)
            sc = hb.abs().amax(1).clamp(min=1e-12) / 127.0
            q = hb / sc[:, None]
            h8 = torch.where(q >= 0, torch.floor(q + 0.5), torch.ceil(q - 0.5)).to(torch.int8).view(-1)
            wd = torch.stack([(down_q[e] & 15), (down_q[e] >> 4)], -1).reshape(down_q.shape[1], inter).to(torch.int32) - 8
            y = torch.zeros(down_q.shape[1], dtype=torch.float32, device=x8.device)
            for kb in range(inter // A):
                tb = torch.zeros(down_q.shape[1], dtype=torch.float32, device=x8.device)
                for kg in range(kb * (A // G), (kb + 1) * (A // G)):
                    d = (wd[:, kg * G : (kg + 1) * G].to(torch.int64) * h8[kg * G : (kg + 1) * G].to(torch.int64)[None]).sum(1)
                    tb = tb + d.to(torch.float32) * down_s[e, :, kg].float()
                y = y + tb * sc[kb]
            acc_t = acc_t + (y * rw[t, j].float()).to(torch.bfloat16).float()
        out[t] = acc_t
    return out
