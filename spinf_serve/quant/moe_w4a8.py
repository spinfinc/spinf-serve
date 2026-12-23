"""Grouped W4A8 GEMMs for the routed experts of a MoE layer (models/qwen4moe, docs/QWEN4.md §10): the GPTQ int4 group-64 expert
weights read as stored (nibbles, sign-shifted to int8 in registers) against int8 activations with a scale per token and block of
128 input channels (quant/i8gemm.quantize), on the int8 tensor cores. Two kernels per layer:

  gate_up   per (token, slot) pair, sorted by expert: g = x W_gate^T, u = x W_up^T, h = silu(g) u in fp32, then h quantized to
            int8 per (pair, block of 128 intermediate channels) in the same program (one program's BN = 128 columns are one block)
  down      per pair: y = h W_down^T times the pair's routing weight, written in bf16 to its (token, slot) row of a [T, k, H] buffer;
            `combine` sums a token's k slots in slot order in fp32 (no atomics)

Numerics (the batch-invariance argument of i8gemm, per 64-group): the dot product of a 64-group is exact in int32 (|x| <= 127,
|w| <= 8, 64 terms); the two groups of an activation block are scaled by their weight group scales and summed, the sum scaled by
the pair's activation scale and added to the fp32 accumulator, in ascending block order. A pair's row of the result therefore
depends on its own activations and its expert only: not on which other pairs share its tile, on the tile shape, or on how many
tokens the batch holds. No split-K, no atomics, fixed
constexpr tiles (never tuned by shape at run time).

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
GATE_UP_TILE = {"BN": BLK, "warps": 8, "stages": 2}  # measured on a 4090 (QWEN4.md §10); fixed, never tuned by shape
DOWN_TILE = {"BN": 128, "warps": 4, "stages": 3}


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


def permute_cols(x8):
    """[T, K] int8 in input order -> the kernels' activation order: per group of GROUP inputs the GROUP / 2 even inputs then the
    odd ones (byte j of a packed weight row holds inputs 2 j (low nibble) and 2 j + 1 (high nibble): the kernels dot the even
    inputs with the low nibbles and the odd ones with the high nibbles, two K = GROUP / 2 dots per group, no interleave)"""
    T, K = x8.shape
    return x8.view(T, K // GROUP, GROUP // 2, 2).transpose(-1, -2).reshape(T, K).contiguous()


@triton.jit
def _lo(qb):
    return (qb & 15).to(tl.int8) - 8


@triton.jit
def _hi(qb):
    return (qb >> 4).to(tl.int8) - 8


@triton.jit
def _gate_up(
    x8, sx, sorted_pairs, blk_expert, wq, ws, h8, sh,
    K, I, TOPK: tl.constexpr, G: tl.constexpr, BLKA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    # x8 [T, K] int8 in permute_cols order, sx [T, K / BLKA] fp32; wq [E, 2 I, K / 2] uint8 (gate rows then up rows), ws
    # [E, 2 I, K / G] fp16; h8 [NB BM, I] int8 (permute_cols order), sh [NB BM, I / BN] fp32 (BN == BLKA: a program's columns
    # are one activation block of the down kernel). Per activation block (two groups): the two groups' exact int32 dots are
    # scaled by their weight group scales, summed, scaled by the block's activation scale and added to the fp32 accumulator
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    e = tl.load(blk_expert + pid_m)
    if e < 0:
        return
    om = pid_m * BM + tl.arange(0, BM)
    pair = tl.load(sorted_pairs + om)
    valid = pair >= 0
    tok = tl.where(valid, pair // TOPK, 0).to(tl.int64)
    on = pid_n * BN + tl.arange(0, BN)
    oh = tl.arange(0, G // 2)
    nkb = K // BLKA
    pa = x8 + tok[:, None] * K + oh[None, :]
    psa = sx + tok * nkb
    wrow = e.to(tl.int64) * (2 * I) + on
    pg = wq + wrow[None, :] * (K // 2) + oh[:, None]  # [G / 2 bytes, BN]
    pu = pg + I * (K // 2)
    psg = ws + wrow * (K // G)
    psu = psg + I * (K // G)
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        sa = tl.load(psa + kb, mask=valid, other=0.0)
        tg = tl.zeros((BM, BN), dtype=tl.float32)
        tu = tl.zeros((BM, BN), dtype=tl.float32)
        for j in tl.static_range(BLKA // G):
            kg = kb * (BLKA // G) + j
            ae = tl.load(pa + kg * G, mask=valid[:, None], other=0)
            ao = tl.load(pa + kg * G + G // 2, mask=valid[:, None], other=0)
            qg = tl.load(pg + kg * (G // 2))
            qu = tl.load(pu + kg * (G // 2))
            dg = tl.dot(ao, _hi(qg), tl.dot(ae, _lo(qg)))
            du = tl.dot(ao, _hi(qu), tl.dot(ae, _lo(qu)))
            tg += dg.to(tl.float32) * tl.load(psg + kg).to(tl.float32)[None, :]
            tu += du.to(tl.float32) * tl.load(psu + kg).to(tl.float32)[None, :]
        acc_g += tg * sa[:, None]
        acc_u += tu * sa[:, None]
    h = acc_g * tl.sigmoid(acc_g) * acc_u
    sc = tl.maximum(tl.max(tl.abs(h), 1), 1e-12) / 127.0
    tl.store(sh + om * (I // BN) + pid_n, sc, mask=valid)
    col = on % G
    oc = (on // G) * G + (col % 2) * (G // 2) + col // 2  # permute_cols order
    tl.store(h8 + om[:, None].to(tl.int64) * I + oc[None, :], _round(h / sc[:, None]).to(tl.int8), mask=valid[:, None])


@triton.jit
def _down(
    h8, sh, sorted_pairs, blk_expert, wq, ws, rw, y,
    I, H, TOPK: tl.constexpr, G: tl.constexpr, BLKA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    # h8 [NB BM, I] int8 (permute_cols order), sh [NB BM, I / BLKA] fp32 (padded positions); wq [E, H, I / 2] uint8, ws
    # [E, H, I / G] fp16; rw [T TOPK] routing weights (any float dtype); y [T TOPK, H] bf16: row pair = y_pair * rw[pair]
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    e = tl.load(blk_expert + pid_m)
    if e < 0:
        return
    om = pid_m * BM + tl.arange(0, BM)
    pair = tl.load(sorted_pairs + om)
    valid = pair >= 0
    on = pid_n * BN + tl.arange(0, BN)
    oh = tl.arange(0, G // 2)
    nkb = I // BLKA
    pa = h8 + om[:, None].to(tl.int64) * I + oh[None, :]
    psa = sh + om * nkb
    wrow = e.to(tl.int64) * H + on
    pw = wq + wrow[None, :] * (I // 2) + oh[:, None]
    psw = ws + wrow * (I // G)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(0, nkb):
        sa = tl.load(psa + kb, mask=valid, other=0.0)
        t = tl.zeros((BM, BN), dtype=tl.float32)
        for j in tl.static_range(BLKA // G):
            kg = kb * (BLKA // G) + j
            ae = tl.load(pa + kg * G, mask=valid[:, None], other=0)
            ao = tl.load(pa + kg * G + G // 2, mask=valid[:, None], other=0)
            q = tl.load(pw + kg * (G // 2))
            d = tl.dot(ao, _hi(q), tl.dot(ae, _lo(q)))
            t += d.to(tl.float32) * tl.load(psw + kg).to(tl.float32)[None, :]
        acc += t * sa[:, None]
    r = tl.load(rw + tl.where(valid, pair, 0), mask=valid, other=0.0).to(tl.float32)
    out = acc * r[:, None]
    tl.store(y + tl.where(valid, pair, 0)[:, None].to(tl.int64) * H + on[None, :], out.to(tl.bfloat16), mask=valid[:, None])


def gate_up(x8, sx, sorted_pairs, blk_expert, wq, ws, inter: int, top_k: int):
    """x8 [T, K] int8 in permute_cols order, sx [T, K / BLK] fp32 (i8gemm.quantize), the plan, wq [E, 2 I, K / 2] uint8, ws
    [E, 2 I, K / G] fp16 -> (h8 [NB BM, I] int8 in permute_cols order, sh [NB BM, I / BLK] fp32) at the padded positions"""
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


def down(h8, sh, sorted_pairs, blk_expert, wq, ws, rw, top_k: int):
    """h8 / sh from gate_up, the plan, wq [E, H, I / 2] uint8, ws [E, H, I / G] fp16, rw [T, k] routing weights -> y [T, k, H]
    bf16: each pair's expert output times its routing weight (rows of pairs that do not exist are left as allocated: `combine`
    reads the T k real pairs only, which the plan all places)"""
    E, H, I2 = wq.shape
    I = 2 * I2
    assert h8.shape[1] == I and ws.shape == (E, H, I // GROUP) and I % BLK == 0
    NB = blk_expert.shape[0]
    T, k = rw.shape
    assert k == top_k and rw.is_contiguous()
    y = torch.empty(T * k, H, dtype=torch.bfloat16, device=h8.device)
    BN = DOWN_TILE["BN"]
    _down[(NB, H // BN)](
        h8, sh, sorted_pairs, blk_expert, wq, ws, rw, y, I, H,
        TOPK=top_k, G=GROUP, BLKA=BLK, BM=BM, BN=BN, num_warps=DOWN_TILE["warps"], num_stages=DOWN_TILE["stages"],
    )  # fmt: skip
    return y.view(T, k, H)


def combine(y):
    """y [T, k, H] bf16 (down) -> [T, H] bf16: the k slots summed in slot order in fp32"""
    return y.float().sum(1).to(torch.bfloat16)


def experts_forward(x, idx, rw, gate_up_q, gate_up_s, down_q, down_s, inter: int):
    """the routed experts of one layer on x [T, K] bf16 with the router's idx [T, k] / weights rw [T, k] -> [T, H] bf16"""
    from spinf_serve.quant.i8gemm import quantize

    x8, sx = quantize(x)
    sp, be = plan(idx, gate_up_q.shape[0])
    h8, sh = gate_up(permute_cols(x8), sx, sp, be, gate_up_q, gate_up_s, inter, idx.shape[1])
    y = down(h8, sh, sp, be, down_q, down_s, rw.contiguous(), idx.shape[1])
    return combine(y)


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
