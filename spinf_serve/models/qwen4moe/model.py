"""Qwen4 MoE on the GPU: the slow correct path (stage 1b of the port, docs/QWEN4.md §5). Reference numerics, batch invariance,
no speed work: every linear is a plain bf16 GEMM (fp32 accumulation) over the dequantized weights, run in chunks of a fixed
number of rows so cuBLAS always sees the same shape (its kernel choice depends on M, and with it a row's rounding:
docs/BATCH_INVARIANCE.md, QWEN.md §5); the routed experts are dequantized per hit expert for the call and their GEMMs run in
fixed 128-row chunks for the same reason; the MoE combine is a fixed-order fp32 sum over a token's experts; the Gated DeltaNet
runs on the qwen35 tree kernels (models/qwen35/gdn.py, per-segment numerics); the attention on FlexAttention over the scorer's
tree mask (dense) or, when a query sees more than the indexer's dense limit, over the tree mask ANDed with the indexer's
selection (a [N, N] bool table filled per layer).

What is on the card: the routed experts packed (int4 nibbles + fp16 group scales, ~17.1 GB for the 40 layers), the dense
projections as int8 + fp16 group scales (dequantized per call, or once at load with Qwen4Options.dense_cache), everything else
bf16, the lm head bf16. The token embedding and the PLE n-gram table stay on the host (in host memory: PLETable); the
stack's host side (qwen4.py: TreePlan, n-gram ids and rows, conv taps, indexer paths) feeds the forward through `Inputs`.

The layer, as the reference (Qwen4ExpTextDecoderLayer): [PLE added to the residual streams] -> GatedResidual -> mixer (GDN with the
sigmoid output gate / indexed attention) -> inject -> GatedResidual -> MoE (+ shared expert) -> inject; after the layers the
hyper_connection_mixer (no injection) gives the lm head its rows. Reference: modeling_qwen4_exp.py (Apache-2.0), read for the
semantics; the code here is our own."""

import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spinf_serve.models.qwen4moe import gdn_kernels, hc, hc_kernels, moe, route_kernel
from spinf_serve.models.qwen4moe import ple as plemod
from spinf_serve.models.qwen4moe.fused import Fused
from spinf_serve.models.qwen4moe.weights import Checkpoint
from spinf_serve.packer import BLOCK
from spinf_serve.quant import i8gemm, moe_w4a8, rowgemm

FLEX_TILE = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4}  # head_dim 256 on sm89 shared memory (qwen35)

PROFILE = {"on": False}  # scripts / profiling: wrap the forward's parts in torch.profiler.record_function ranges


class _NoRange:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def section(name: str):
    return torch.profiler.record_function(name) if PROFILE["on"] else _NoRange()


# ------------------------------------------------------------------------------------------------------------- the GEMMs
def fixed_rows_linear(x, w, rows: int):
    """x [R, K] bf16 @ w [N, K]^T -> [R, N] bf16, as GEMMs of exactly `rows` rows (the last chunk zero-padded): cuBLAS picks its
    kernel by the shape, so a row's result is the same whatever R is (batch invariance); R <= rows is one GEMM"""
    R = x.shape[0]
    if rows == R:
        return torch.mm(x, w.t())
    out = x.new_empty(R, w.shape[0])
    for s in range(0, R, rows):
        xc = x[s : s + rows]
        n = xc.shape[0]
        if n < rows:
            xc = F.pad(xc, (0, 0, 0, rows - n))
        out[s : s + n] = torch.mm(xc, w.t())[:n]
    return out


class Linear(nn.Module):
    """a bf16 weight [N, K] on the card, applied through fixed_rows_linear"""

    def __init__(self, w, rows: int):
        super().__init__()
        self.register_buffer("w", w.to(torch.bfloat16).contiguous())
        self.rows = rows
        self.out_features, self.in_features = self.w.shape

    def forward(self, x):
        return fixed_rows_linear(x.reshape(-1, x.shape[-1]), self.w, self.rows)


class Int8Linear(nn.Module):
    """a GPTQ int8 group-128 weight: q [N, K] int8 (the stored value minus 128, so -128 .. 127), s [N, K / G] fp16. Slow path: the
    bf16 weight s * q (fp32 product, one rounding, as weights.dequant) made per call or kept (cache), bf16 GEMM in fixed row
    chunks. Fast path (fast): the W8A8 block GEMM over the stored int8 (i8gemm.linear_blk: the activation int8 per row and
    128-block, exact int32 dots per block scaled in fixed order; batch-invariant without row chunks)"""

    def __init__(self, q, s, group: int, rows: int, cache: bool, fast: bool = False):
        super().__init__()
        self.register_buffer("q", q.contiguous())
        self.register_buffer("s", s.contiguous())
        self.group, self.rows, self.fast = group, rows, fast
        self.out_features, self.in_features = q.shape
        self.w = None
        if fast:
            assert group == i8gemm.BLK, f"the block GEMM wants group {i8gemm.BLK}, the weight has {group}"
        elif cache:
            self.register_buffer("w", self.dequant())
            del self.q, self.s
            self.q = self.s = None

    def dequant(self):
        N, K = self.out_features, self.in_features
        return (self.q.view(N, K // self.group, self.group).float() * self.s.float()[:, :, None]).view(N, K).to(torch.bfloat16)

    def forward(self, x):
        x2 = x.reshape(-1, x.shape[-1])
        if self.fast:
            return i8gemm.linear_blk(x2, self.q, self.s)
        w = self.w if self.w is not None else self.dequant()
        return fixed_rows_linear(x2, w, self.rows)

    @staticmethod
    def cat(parts: list, rows: int, fast: bool):
        """one Int8Linear over the concatenated output rows of several (the same input): fewer GEMMs, one activation quantization"""
        q = torch.cat([p.q for p in parts])
        s = torch.cat([p.s for p in parts])
        return Int8Linear(q, s, parts[0].group, rows, False, fast)


def rms_norm(x, w, eps: float):
    """RMS norm over the last dim with (1 + w), fp32 math, x's dtype out (Qwen4ExpTextRMSNorm)"""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


def rope(x, cos, sin):
    """x [T, H, D], cos / sin [T, R] in x's dtype: rotate-half on the first R dims, the products in x's dtype as the reference"""
    R = cos.shape[-1]
    xr, xp = x[..., :R], x[..., R:]
    x1, x2 = xr[..., : R // 2], xr[..., R // 2 :]
    rot = torch.cat([-x2, x1], -1)
    return torch.cat([xr * cos[:, None] + rot * sin[:, None], xp], -1)


# --------------------------------------------------------------------------------------------------------------- the inputs
@dataclass
class Inputs:
    """what one packed batch gives the forward (qwen4.Qwen4MoeStack.stage): the compact rows' positions, the recurrent plan, the
    PLE rows and conv taps of the compact rows, the attention masks, and the indexer's host plan when some query sees more than
    the dense limit"""

    plan: object  # qwen35.TreePlan (compact rows)
    pos: object  # [R] int64 positions along the path (GPU)
    ple_emb: object  # [R, D] bf16 n-gram rows (GPU) or None (no PLE layer loaded)
    ple_taps: object  # [R, K] int64 conv taps in compact rows, -1 = none (GPU)
    mask: object  # the scorer's flex BlockMask of the stream (dense tree attention)
    tree_mod: object  # the scorer's tree mask_mod (stream coordinates)
    sel: object = None  # SelectionPlan or None: every query within the dense limit
    sel_tables: object = None  # (kv_num_blocks, kv_indices) of every tree block as partial, for the selection mask (GPU)
    dense_block_mask: object = None  # IndexedAttention.dense_mask's BlockMask, built once per batch (the same for every layer)


@dataclass
class SelectionPlan:
    """the indexer's host side for a batch with queries past the dense limit: per leaf path (prefix + branch chain), its tokens as
    compact rows and as stream positions, and the first path index whose query this path must compute (earlier ones were done by
    a previous path sharing the prefix: same visible set, same selection)"""

    paths: list  # [(compact rows int64 [n], stream rows int64 [n], first query index)]
    sparse: np.ndarray  # [N] bool per stream position: the query sees more than the dense limit
    limit: int


# --------------------------------------------------------------------------------------------------------------- the blocks
class GatedDeltaNet(nn.Module):
    """Qwen4ExpTextGatedDeltaNet: in_proj (int8), the 4-tap causal conv along the path + silu, q / k l2-normalised, the gated
    delta rule over the tree plan (qwen35 kernels), RMS norm x sigmoid(z) (output_gate_type sigmoid), out_proj (int8)"""

    def __init__(self, tc, li: int):
        super().__init__()
        self.li = li
        self.hk, self.hv = tc.linear_num_key_heads, tc.linear_num_value_heads
        self.dk, self.dv = tc.linear_key_head_dim, tc.linear_value_head_dim
        self.conv_dim = 2 * self.hk * self.dk + self.hv * self.dv
        self.eps = tc.rms_norm_eps
        self.gate = tc.output_gate_type

    def forward(self, x, plan, rec_idx: bool = True, f: Fused | None = None):
        R = x.shape[0]
        kd = self.hk * self.dk
        if f is not None:  # the fast path: one int8 GEMM for q k v z, the conv / norms / gates in Triton kernels (gdn_kernels)
            with section("gdn.in_proj"):
                y = self.in_proj(x)  # [R, conv_dim + hv dv]
                ba = rowgemm.linear(x, self.in_proj_ba.w)
            capture_pre(plan, self.li, y[:, : self.conv_dim])
            with section("gdn.conv_norm"):
                q, k, v = gdn_kernels.pre(y[:, : self.conv_dim], plan.conv, self.conv_wf, self.hk, self.hv, self.dk, self.dv)
                beta, g = gdn_kernels.gates(ba, self.A_log, self.dt_bias, self.hv)
            with section("gdn.kernels"):
                o = gdn_tree(q, k, v, g, beta, plan, rec_idx, self.li)
            with section("gdn.gate"):  # the gated norm and the out_proj's input quantization in one pass
                x8, sx = gdn_kernels.post_q(o, y[:, self.conv_dim :], self.norm_w, self.eps)
            with section("gdn.out_proj"):
                return i8gemm.gemm_blk(x8, sx, self.out_proj.q, self.out_proj.s)
        with section("gdn.in_proj"):
            qkv = self.in_proj_qkv(x)  # [R, conv_dim]
            z = self.in_proj_z(x)  # [R, hv dv]
            ba = self.in_proj_ba(x)  # [R, 2 hv]: b then a (one GEMM)
        capture_pre(plan, self.li, qkv)
        with section("gdn.conv_norm"):
            ext = torch.cat([qkv, qkv.new_zeros(1, self.conv_dim)])  # index R: the zero row before a path starts
            y = None  # the conv, tap by tap in fp32 (taps 0..3 = 3 back .. itself; conv weight index j multiplies tap j)
            for j in range(plan.conv.shape[1]):
                t = ext[plan.conv[:, j]].float() * self.conv_wf[:, j][None]
                y = t if y is None else y + t
            qkv = F.silu(y).to(x.dtype)
            q = qkv[:, :kd].reshape(R, self.hk, self.dk)
            k = qkv[:, kd : 2 * kd].reshape(R, self.hk, self.dk)
            v = qkv[:, 2 * kd :].reshape(R, self.hv, self.dv)
            b, a = ba[:, : self.hv], ba[:, self.hv :]
            beta = torch.sigmoid(b.float()).to(x.dtype)
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())  # fp32 [R, hv]
            # x / sqrt(sum x^2 + 1e-6) per head row (the reference's l2norm, fla's l2norm kernel)
            q = (q.float() * torch.rsqrt(q.float().pow(2).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)
            k = (k.float() * torch.rsqrt(k.float().pow(2).sum(-1, keepdim=True) + 1e-6)).to(x.dtype)
        with section("gdn.kernels"):
            o = gdn_tree(q, k, v, g, beta, plan, rec_idx, self.li)  # [R, hv, dv]
        with section("gdn.gate"):
            of = o.float()
            of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)
            zf = z.reshape(R, self.hv, self.dv).float()
            act = torch.sigmoid(zf) if self.gate == "sigmoid" else F.silu(zf)
            of = (self.norm_w * of.to(x.dtype)).float() * act
        with section("gdn.out_proj"):
            return self.out_proj(of.to(x.dtype).reshape(R, -1))


def capture_pre(plan, li: int, pre) -> None:
    """extraction (plan.cap, qwen4.Qwen4MoeStack.capture): the recurrent layer's pre-conv rows [R, conv_dim] at the 4 conv taps of
    each requested row (its 3 path predecessors and itself) -> cap["out"]["pre"][key][li] [4, conv_dim]: the decoder's conv ring
    starts from them. A no-op without a capture"""
    cap = plan.cap
    if cap is not None and cap["pre"]:
        ext = torch.cat([pre, pre.new_zeros(1, pre.shape[1])])  # the conv's "none" index is a zero row
        for row, key in cap["pre"]:
            cap["out"]["pre"].setdefault(key, {})[li] = ext[plan.conv[row]].clone()


def gdn_tree(q, k, v, g, beta, plan, rec_idx: bool = True, li: int = -1):
    """q, k [R, Hk, Dk] (l2-normalised), v [R, Hv, Dv], g [R, Hv] fp32, beta [R, Hv] -> [R, Hv, Dv]: the segments of the plan's
    levels, each from its parent's final state (qwen35's indexed path: gdn.recurrent for short segments, gdn.chunked for long
    ones; states read and written by index). plan.cap (extraction): the requested template rows' q k v g beta and the final
    states of the requested rows' segments go to cap["out"] under the layer index li (as qwen35.gdn_indexed)"""
    from spinf_serve.models.qwen35 import gdn

    if plan.path != "indexed":
        raise RuntimeError("qwen4: the Gated DeltaNet runs the indexed tree path only (Qwen4Options.gdn_path)")
    scale = q.shape[-1] ** -0.5
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))  # the kernels index rows by stride: one layout for all
    cap = plan.cap
    want = []  # extraction: (level, slot, key) of the segments whose final state the decoder needs
    if cap is not None:
        for r0, n, key in cap["tok"]:
            cap["out"]["gdn"].setdefault(key, {})[li] = tuple(t[r0 : r0 + n].clone() for t in (q, k, v, g, beta))
        for row, key in cap["state"]:
            sg = int(plan.seg_of_row[row])
            lvl, slot = (int(plan.seg_level[sg]), int(plan.seg_slot[sg])) if sg >= 0 else (-1, -1)
            if sg < 0 or slot < 0:
                raise RuntimeError(f"qwen4: no kept state for row {row} (segment {sg}, slot {slot})")
            want.append((lvl, slot, key))
    o = torch.zeros_like(v)
    prev_states = None
    for d, (calls, nk) in enumerate(zip(plan.levels, plan.n_keep, strict=True)):
        states = q.new_empty((nk, v.shape[1], q.shape[-1], v.shape[-1]), dtype=torch.float32) if nk else None
        for c in calls:
            kw = dict(
                h0=prev_states if c.h0_idx is not None else None,
                h0_idx=c.h0_idx,
                ht=states if c.ht_idx is not None else None,
                ht_idx=c.ht_idx,
            )
            if c.kind == "recurrent" and rec_idx:  # the kernel reads / writes the stream rows itself
                gdn.recurrent(q[None], k[None], v[None], g[None], beta[None], scale, c.cu, len(c.cu_cpu) - 1, idx=c.idx, o=o[None], **kw)
                continue
            a = [t.index_select(0, c.idx)[None] for t in (q, k, v, g, beta)]
            if c.kind == "chunked":
                out = gdn.chunked(*a, scale, c.cu, c.cu_cpu, **kw)
            else:
                out = gdn.recurrent(*a, scale, c.cu, len(c.cu_cpu) - 1, **kw)
            o.index_copy_(0, c.idx, out[0])
        for lvl, slot, key in want:
            if lvl == d:
                cap["out"]["state"].setdefault(key, {})[li] = states[slot].clone()
        prev_states = states
    return o


class IndexedAttention(nn.Module):
    """Qwen4ExpTextAttention with its QSA indexer: q (with the sigmoid output gate), k, v (int8), q / k RMS norms, rope on the
    first rotary_dim dims, FlexAttention over the tree mask, ANDed with the indexer's selection for queries past the dense limit"""

    def __init__(self, tc, li: int):
        super().__init__()
        self.li = li
        self.h, self.hkv, self.d = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        self.eps = tc.rms_norm_eps
        self.scale = self.d**-0.5
        self.ih, self.id = tc.indexer_n_heads, tc.indexer_head_dim
        self.ratio, self.top = tc.indexer_compress_ratio, tc.indexer_budget // tc.indexer_compress_ratio
        self.rotary_dim, self.theta = tc.rotary_dim, tc.rope_theta

    def forward(self, x, cos, sin, inp: Inputs, model):
        R = x.shape[0]
        f = model.f
        if f is not None:  # the fast path: one int8 GEMM for q (with its gate), k, v; norms / rope / gate compiled
            with section("attn.in_proj"):
                y = self.qkv_proj(x)
            with section("attn.norm_rope"):
                q, k, v, gate = f.attn_pre(y, cos, sin, self.q_norm_w, self.k_norm_w, self.h, self.hkv, self.d, self.eps)
            self.capture(inp.plan, x, k, v, model)
            with section("attn.indexer"):
                mask = self.dense_mask(inp, model) if inp.sel is None else self.selection_mask(x, cos, sin, inp, model)
            with section("attn.flex"):
                o = tree_attention(model.flex, q, k, v, mask, self.scale, inp.plan.sidx)
            with section("attn.gate"):
                o = f.attn_post(o, gate)
            with section("attn.out_proj"):
                return self.o_proj(o)
        with section("attn.in_proj"):
            qg = self.q_proj(x).reshape(R, self.h, 2 * self.d)
            k = self.k_proj(x).reshape(R, self.hkv, self.d)
            v = self.v_proj(x).reshape(R, self.hkv, self.d)
        with section("attn.norm_rope"):
            q, gate = qg[..., : self.d], qg[..., self.d :].reshape(R, self.h * self.d)
            q = rms_norm(q, self.q_norm_w, self.eps)
            k = rms_norm(k, self.k_norm_w, self.eps)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
        q, k, v = q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
        self.capture(inp.plan, x, k, v, model)
        with section("attn.indexer"):
            mask = self.dense_mask(inp, model) if inp.sel is None else self.selection_mask(x, cos, sin, inp, model)
        with section("attn.flex"):
            o = tree_attention(model.flex, q, k, v, mask, self.scale, inp.plan.sidx)
        with section("attn.gate"):
            o = o[0].transpose(0, 1).reshape(R, -1) * torch.sigmoid(gate)
        with section("attn.out_proj"):
            return self.o_proj(o)

    def capture(self, plan, x, k, v, model) -> None:
        """extraction (plan.cap): the K / V rows [1, kv heads, n, d] of each requested range under this layer's index, and, when the
        decoder will select keys (cap["ik"]: a slot whose visible length passes the indexer's dense limit), the indexer's raw key
        of those rows ([n, D] bf16: the index_qk_proj's key columns of the block input x, the same GEMM as selection_mask)"""
        cap = plan.cap
        if cap is None:
            return
        for r0, n, key in cap["ranges"]:
            cap["out"]["kv"].setdefault(key, {})[self.li] = (k[:, :, r0 : r0 + n].clone(), v[:, :, r0 : r0 + n].clone())
        if cap["ik"]:
            rows = torch.cat([torch.arange(r0, r0 + n, device=x.device) for r0, n, _ in cap["ik"]])
            raw = fixed_rows_linear(x[rows], self.idx_w, model.rows)[:, self.ih * self.id :]
            o = 0
            for _, n, key in cap["ik"]:
                cap["out"]["ik"].setdefault(key, {})[self.li] = raw[o : o + n].clone()
                o += n

    @staticmethod
    def dense_mask(inp: Inputs, model):
        """the tree mask with the selection mask_mod (every query dense): the same flex kernel as selection_mask, so a job's
        attention is computed the same way whether or not its batch holds a path past the dense limit (bit-identical scores;
        the tree mask's own mask_mod would compile another kernel, which rounds differently)"""
        from torch.nn.attention.flex_attention import BlockMask

        from spinf_serve.packer import BLOCK

        if inp.dense_block_mask is not None:
            return inp.dense_block_mask
        m = inp.mask
        N = m.seq_lengths[0]
        _, dense = model.selection_buffers(N, m.kv_indices.device)
        dense.fill_(True)
        inp.dense_block_mask = BlockMask.from_kv_blocks(
            m.kv_num_blocks, m.kv_indices, m.full_kv_num_blocks, m.full_kv_indices,
            BLOCK_SIZE=BLOCK, mask_mod=model.selection_mod(inp.tree_mod), seq_lengths=(N, N), compute_q_blocks=False,
        )  # fmt: skip
        return inp.dense_block_mask

    def selection_mask(self, x, cos, sin, inp: Inputs, model):
        """the indexer (Qwen4ExpTextQSAIndexer) over the batch's leaf paths -> a flex BlockMask of tree & selection: per path, the
        raw keys of consecutive groups of `ratio` tokens averaged in fp32, RMS-normed, rotated at the group's first position; each
        query past the dense limit (normed, rotated at its own position) scores the groups it sees as sum over its heads of
        relu(q . k) / sqrt(D), keeps the top `top` (ties: the earlier group, a stable sort) plus the incomplete tail; the
        selection goes into model's [N, N] bool table (stream coordinates), queries within the limit keep the whole tree mask"""
        from torch.nn.attention.flex_attention import BlockMask

        from spinf_serve.packer import BLOCK

        sel: SelectionPlan = inp.sel
        N = inp.mask.seq_lengths[0]
        table, dense = model.selection_buffers(N, x.device)
        table.zero_()
        dense.copy_(torch.from_numpy(~sel.sparse).to(x.device, non_blocking=True))
        qk = fixed_rows_linear(x, self.idx_w, model.rows)
        iq = rms_norm(qk[:, : self.ih * self.id].reshape(x.shape[0], self.ih, self.id), self.idx_q_norm_w, self.eps)
        iq = rope(iq, cos, sin)  # [R, ih, D] at the query's own position
        raw = qk[:, self.ih * self.id :]  # [R, D] one indexer key head
        dev = x.device
        for pc, ps, q0 in sel.paths:
            n = len(pc)
            if q0 >= n:
                continue
            pc_t = torch.from_numpy(pc).to(dev, non_blocking=True)
            ps_t = torch.from_numpy(ps).to(dev, non_blocking=True)
            nb = n // self.ratio
            pooled = raw[pc_t[: nb * self.ratio]].reshape(nb, self.ratio, self.id).float().mean(1).to(raw.dtype)
            fb = (torch.arange(nb, device=dev) * self.ratio).float()[:, None] * model.inv_freq[None]  # the groups' first positions
            eb = torch.cat([fb, fb], -1)
            keys = rope(rms_norm(pooled, self.idx_k_norm_w, self.eps)[:, None], eb.cos().to(raw.dtype), eb.sin().to(raw.dtype))[
                :, 0
            ]  # [nb, D]
            qs = iq[pc_t[q0:]]  # [nq, ih, D] the queries at path indices q0 .. n - 1
            scores = torch.relu(torch.einsum("qhd,bd->qhb", qs.float(), keys.float())).sum(1) / math.sqrt(self.id)  # [nq, nb]
            p = torch.arange(q0, n, device=dev)  # path index = position; visible complete groups: b < (p + 1) // ratio
            vis = torch.arange(nb, device=dev)[None] < ((p + 1) // self.ratio)[:, None]
            scores = torch.where(vis, scores, -1.0)  # invisible groups below every score (scores are >= 0)
            order = torch.sort(scores, dim=1, descending=True, stable=True).indices[:, : self.top]  # [nq, top]
            # the tokens of the selected groups (invisible groups cannot be chosen: a query past the limit sees > top groups)
            grp_tok = ps_t[: nb * self.ratio].reshape(nb, self.ratio)
            tok = grp_tok[order].reshape(len(p), -1)  # [nq, top ratio] stream rows
            rows = ps_t[q0:][:, None].expand_as(tok)
            table[rows.reshape(-1), tok.reshape(-1)] = True
            for t in range(self.ratio):  # the incomplete tail: path indices ratio (p + 1) // ratio + t <= p
                ti = ((p + 1) // self.ratio) * self.ratio + t
                ok = ti <= p
                table[ps_t[q0:][ok], ps_t[ti[ok]]] = True
        num, idx, fnum, fidx = inp.sel_tables  # the tree's tables, every block of a sparse query's block made partial (qwen4.plan)
        return BlockMask.from_kv_blocks(
            num[None, None], idx[None, None], fnum[None, None], fidx[None, None],
            BLOCK_SIZE=BLOCK, mask_mod=model.selection_mod(inp.tree_mod), seq_lengths=(N, N), compute_q_blocks=False,
        )  # fmt: skip


def tree_attention(flex, q, k, v, mask, scale, sidx=None):
    """q, k, v [1, heads, rows, d]; sidx (compact rows): the stream position of each real row: the rows are scattered into the
    stream layout the mask describes (pads: zero rows), the output gathered back (qwen35.tree_attention without the captures)"""
    if sidx is None:
        return flex(q, k, v, block_mask=mask, scale=scale, enable_gqa=True, kernel_options=FLEX_TILE)
    T, R = mask.seq_lengths[0], sidx.shape[0]

    def up(t):
        return t.new_zeros(t.shape[0], t.shape[1], T, t.shape[3]).index_copy_(2, sidx, t[:, :, :R])

    o = flex(up(q), up(k), up(v), block_mask=mask, scale=scale, enable_gqa=True, kernel_options=FLEX_TILE)
    out = q.new_zeros(q.shape)
    out[:, :, :R] = o.index_select(2, sidx)
    return out


class Experts(nn.Module):
    """the routed experts of one layer, packed (weights.StackedExperts on the card): gate_up_q [E, 2 I, H / 2] uint8 nibbles (the
    even input in the low nibble; on the fast path repacked once into the kernels' block-paired order, moe_w4a8.pair_pack) +
    gate_up_s [E, 2 I, H / G] fp16, down_q [E, H, I / 2] + down_s [E, H, I / G]; on the slow path an expert's bf16 weights are
    made for the call: (nibble - 8) * scale in fp32, one rounding (weights.dequant)"""

    def __init__(self, st, device, fast: bool = False):
        super().__init__()
        pack = moe_w4a8.pair_pack if fast else (lambda q: q)
        self.register_buffer("gate_up_q", pack(st.gate_up_q.to(device)))
        self.register_buffer("gate_up_s", st.gate_up_s.to(device))
        self.register_buffer("down_q", pack(st.down_q.to(device)))
        self.register_buffer("down_s", st.down_s.to(device))
        self.fast = fast
        self.group = st.group
        self.n, self.inter, self.hidden = st.gate_up_q.shape[0], st.gate_up_q.shape[1] // 2, st.down_q.shape[1]

    @staticmethod
    def _dq(q, s, group):
        N = q.shape[0]
        w = torch.stack([(q & 15), (q >> 4)], -1).view(N, -1, group).float() - 8.0
        return (w * s.float()[:, :, None]).view(N, -1).to(torch.bfloat16)

    def gate_up(self, e: int):
        assert not self.fast, "the slow path's dequantization reads the checkpoint's nibble order"
        return self._dq(self.gate_up_q[e], self.gate_up_s[e], self.group)  # [2 I, H]

    def down(self, e: int):
        assert not self.fast
        return self._dq(self.down_q[e], self.down_s[e], self.group)  # [H, I]


class MoE(nn.Module):
    """Qwen4ExpTextSparseMoeBlock: softmax router, top-k renormalised (moe.route, ties by a stable sort), each hit expert's GLU on
    its tokens (bf16 GEMMs in fixed 128-row chunks, silu(gate) x up in bf16 as the reference), the k contributions of a token
    summed in fp32 in ascending expert order (a fixed function of the token's own routing: batch-invariant; the reference's bf16
    index_add_ in expert order rounds at every step), plus sigmoid(x w) x shared expert (int8)"""

    def __init__(self, tc):
        super().__init__()
        self.top_k, self.norm_topk = tc.num_experts_per_tok, tc.norm_topk_prob
        self.inter = tc.moe_intermediate_size
        self.router_fp32 = False
        self.router_kernel = False  # Qwen4Options.router_kernel: the top-k in one Triton kernel (route_kernel) on the fast path
        self.y_int8 = False  # Qwen4Options.moe_y_int8: the experts' outputs as int8 + block scales (moe_w4a8.down) on the fast path

    def forward_fast(self, x, rows: int, f: Fused):
        """the fast path -> (y [R, k, H] bf16: each routed expert's output times its routing weight, shared [R, H] bf16, the
        shared gate's logits [R, 1]); the combine with the hyper-connection injection is fused.moe_inject"""
        with section("moe.route"):
            if self.router_fp32:
                w, idx = moe.route(x, self.gate_w, self.top_k, self.norm_topk, linear=lambda a, w: torch.mm(a.float(), w.float().t()))
                sgl = rowgemm.linear(x, self.shared_gate_w)  # [R, 1]
            else:  # the router's and the shared gate's logits from one GEMM (a row's logit does not depend on the GEMM's width)
                logits = rowgemm.linear(x, self.gate_sg_w)  # [R, E + 1]
                router = route_kernel.route_logits if self.router_kernel else moe.route_logits
                w, idx = router(logits[:, : self.n_experts], self.top_k, self.norm_topk)
                sgl = logits[:, self.n_experts :]
        ex = self.experts
        with section("moe.quant"):
            x8, sx = i8gemm.quantize(x)  # the experts' and the shared expert's input
        with section("moe.sort"):
            sp, be = f.moe_plan(idx, ex.n)
        with section("moe.gemm"):
            h8, sh = moe_w4a8.gate_up(x8, sx, sp, be, ex.gate_up_q, ex.gate_up_s, ex.inter, self.top_k)
            y = moe_w4a8.down(h8, sh, sp, be, ex.down_q, ex.down_s, w.contiguous(), self.top_k, y_int8=self.y_int8)
        with section("moe.shared"):
            sh_out = self.shared_down(f.glu(i8gemm.gemm_blk(x8, sx, self.shared_gate_up.q, self.shared_gate_up.s)))
        return y, sh_out, sgl

    def forward(self, x, rows: int, moe_rows: int):
        R, H = x.shape
        lin = lambda a, w: fixed_rows_linear(a, w, rows)  # noqa: E731
        rlin = (lambda a, w: torch.mm(a.float(), w.float().t())) if self.router_fp32 else lin  # noqa: E731
        with section("moe.route"):
            w, idx = moe.route(x, self.gate_w, self.top_k, self.norm_topk, linear=rlin)  # w [R, k] in the logits' dtype
        with section("moe.sort"):
            flat = idx.reshape(-1)
            e_sorted, perm = torch.sort(flat, stable=True)
            tok_rows, slots = perm // self.top_k, perm % self.top_k
            counts = torch.bincount(e_sorted, minlength=self.experts.n).tolist()  # one host sync per layer
        acc = torch.zeros(R, H, dtype=torch.float32, device=x.device)
        off = 0
        I = self.inter
        for e, n in enumerate(counts):
            if n == 0:
                continue
            r = tok_rows[off : off + n]
            s = slots[off : off + n]
            off += n
            with section("moe.dequant"):
                wg, wd = self.experts.gate_up(e), self.experts.down(e)
            with section("moe.gather"):
                xe = x[r]
            with section("moe.gemm"):
                h = fixed_rows_linear(xe, wg, moe_rows)  # [n, 2 I]
            with section("moe.act"):
                act = F.silu(h[:, :I]) * h[:, I:]
            with section("moe.gemm"):
                y = fixed_rows_linear(act, wd, moe_rows)  # [n, H]
            with section("moe.combine"):
                acc.index_add_(0, r, y.float() * w[r, s].float()[:, None])  # unique rows per expert: no atomic order to worry about
        with section("moe.combine"):
            out = acc.to(x.dtype)
        with section("moe.shared"):
            sg = torch.sigmoid(lin(x, self.shared_gate_w))  # [R, 1]
            sh = self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))
            return out + sg * sh


def capture_ple(plan, vn) -> None:
    """extraction (plan.cap): the PLE conv's input rows [R, S H] (the gated value's norm) at the requested rows of each prompt
    (cap["ple"]: [(rows [depth] int64 compact rows, -1 = none, key)], the template end's path predecessors oldest first) ->
    cap["out"]["ple"][key] [depth, S H]: the decoder's PLE conv ring starts from them"""
    cap = plan.cap
    if cap is not None and cap["ple"]:
        ext = torch.cat([vn, vn.new_zeros(1, vn.shape[1])])
        R = vn.shape[0]
        for rows, key in cap["ple"]:
            idx = torch.as_tensor(rows, dtype=torch.int64, device=vn.device)
            cap["out"]["ple"][key] = ext[torch.where(idx >= 0, idx, R)].clone()


class Layer(nn.Module):
    def __init__(self, tc, li: int):
        super().__init__()
        self.li = li
        self.kind = tc.layer_types[li]
        self.hidden, self.eps = tc.hidden_size, tc.rms_norm_eps
        self.mixer = GatedDeltaNet(tc, li) if self.kind == "linear_attention" else IndexedAttention(tc, li)
        self.moe = MoE(tc)
        self.ple = None  # a dict of the PLE weights (ple.ple_forward) on the PLE layer

    def compile(self, *args, **kwargs) -> None:
        """no-op: the slow path's layers are not compiled (data-dependent expert loops and the indexer's per-path work would
        graph-break everywhere); the Scorer compiles layers when EngineConfig.compile is set, so this keeps `serve` working"""

    def gated_residual(self, x, normed, role: str, model, f: Fused):
        """hc.gated_residual on the fast path (hc_kernels) from the already normed streams (hc_kernels.norm / inject_norm): one
        fixed-tile GEMM for down and inject together with the silu / sigmoid in its epilogue, the fused up GEMM + mix -> (block
        input [T, H], injection weights [T, S] or None). With hc_int8 (QWEN4.md §12) normed is the quantized triple of the norm8
        kernels and both GEMMs run in int8 (down8 / up_mix8, the latter rebuilding the bf16 normed values from x)"""
        S = model.tc.hc_count
        if model.hc_int8:
            nw = getattr(self, f"{role}_norm_w")
            dq, ds = getattr(self, f"{role}_down_inj_q"), getattr(self, f"{role}_down_inj_s")
            uq, us = getattr(self, f"{role}_up_q"), getattr(self, f"{role}_up_s")
            return hc_kernels.gated_residual8(x, normed, dq, ds, uq, us, nw, uq.shape[1], S)
        up_w = getattr(self, f"{role}_up_w")
        u, inj = hc_kernels.down(normed, getattr(self, f"{role}_down_inj_w"), up_w.shape[1], S)  # inj None: the final mixer
        return hc_kernels.up_mix(u, up_w, normed, S), inj

    def forward_fast(self, x, normed, cos, sin, inp: Inputs, model, next_norm_w):
        """-> (the residual streams after the layer, their norm with next_norm_w: the next layer's attention GatedResidual or the
        final mixer); normed is this layer's attention norm (from the previous layer's inject_norm or Qwen4Model.forward)"""
        f = model.f
        S = model.tc.hc_count
        hk = hc_kernels
        norm, inject_norm, inject_norm_moe = (
            (hk.norm8, hk.inject_norm8, hk.inject_norm_moe8) if model.hc_int8 else (hk.norm, hk.inject_norm, hk.inject_norm_moe)
        )
        if self.ple is not None:
            with section("ple"):
                x = x + self.ple_forward(x, inp, model, f)
                normed = norm(x, self.attn_norm_w, S, self.eps)
        with section("hc.gated_residual"):
            h, inj = self.gated_residual(x, normed, "attn", model, f)
        h = self.mixer(h, inp.plan, model.rec_idx, f) if self.kind == "linear_attention" else self.mixer(h, cos, sin, inp, model)
        with section("hc.inject"):
            x, normed = inject_norm(x, h, inj, self.mlp_norm_w, S, self.eps)
        with section("hc.gated_residual"):
            h, inj = self.gated_residual(x, normed, "mlp", model, f)
        y, sh_out, sgl = self.moe.forward_fast(h, model.rows, f)
        with section("moe.combine"):  # the slot sum, the shared expert, the injection and the next norm in one pass
            if self.moe.y_int8:
                return inject_norm_moe(x, y[0], sh_out, sgl, inj, next_norm_w, S, self.eps, sy=y[1])
            return inject_norm_moe(x, y, sh_out, sgl, inj, next_norm_w, S, self.eps)

    def ple_forward(self, x, inp: Inputs, model, f: Fused):
        """ple.ple_forward with the gate and the conv compiled (the two projections as fixed-tile GEMMs)"""
        w = self.ple
        lin = rowgemm.linear
        v, vn = f.ple_gate(
            x, inp.ple_emb, lin(inp.ple_emb, w["key_proj"]), lin(inp.ple_emb, w["value_proj"]), w["norm_key"], w["norm_query"],
            w["norm_conv"], model.tc.hc_count, self.eps,
        )  # fmt: skip
        capture_ple(inp.plan, vn)
        return f.ple_conv(v, vn, w["conv1d"], inp.ple_taps)

    def forward(self, x, cos, sin, inp: Inputs, model):
        lin = lambda a, w: fixed_rows_linear(a, w, model.rows)  # noqa: E731
        if self.ple is not None:
            with section("ple"):
                w = self.ple
                v, vn = plemod.ple_gate(
                    x, inp.ple_emb, w["key_proj"], w["value_proj"], w["norm_key"], w["norm_query"], w["norm_conv"], self.hidden,
                    self.eps, lin,
                )  # fmt: skip
                capture_ple(inp.plan, vn)
                x = x + v + plemod.ple_conv(vn, w["conv1d"], inp.ple_taps)
        with section("hc.gated_residual"):
            h, inj = hc.gated_residual(
                x, self.attn_norm_w, self.attn_down_w, self.attn_up_w, self.attn_inject_w, self.hidden, self.eps, lin
            )
        h = self.mixer(h, inp.plan, model.rec_idx) if self.kind == "linear_attention" else self.mixer(h, cos, sin, inp, model)
        with section("hc.inject"):
            x = hc.inject(x, h, inj)
        with section("hc.gated_residual"):
            h, inj = hc.gated_residual(x, self.mlp_norm_w, self.mlp_down_w, self.mlp_up_w, self.mlp_inject_w, self.hidden, self.eps, lin)
        h = self.moe(h, model.rows, model.moe_rows)
        with section("hc.inject"):
            return hc.inject(x, h, inj)


class Qwen4Model(nn.Module):
    """the text model over compact rows: embed (host gather) -> streams -> layers -> final mixer -> [R, hidden]"""

    hybrid = True

    def __init__(self, tc, n_layers: int, rows: int, moe_rows: int, rec_idx: bool, device):
        super().__init__()
        self.tc = tc
        self.layers = nn.ModuleList([Layer(tc, li) for li in range(n_layers)])
        self.rows, self.moe_rows, self.rec_idx = rows, moe_rows, rec_idx
        R = tc.rotary_dim
        self.register_buffer(
            "inv_freq", 1.0 / (tc.rope_theta ** (torch.arange(0, R, 2, dtype=torch.float32, device=device) / R)), persistent=False
        )
        self.embed_host = None
        self.ngram = None  # ple.NGramHash of the PLE layer (host)
        self.ple_table = None  # weights.PLETable (host, memory-mapped)
        self.ple_layer = -1
        self.flex = None  # the compiled flex_attention (set by build_model)
        self.f = None  # fused.Fused on the fast path (None: the slow bf16 path)
        self.eps = tc.rms_norm_eps
        self._sel_table = None
        self._sel_dense = None
        self._sel_mods: dict = {}

    def selection_buffers(self, N: int, device):
        """the indexer's [N, N] bool selection table and the [N] "dense query" flags (stream coordinates). Allocated once for the
        engine's longest stream (build_model); a longer stream reallocates AND drops the cached mask_mods, which hold the buffers
        they were traced with: a closure over a freed buffer reads out of bounds inside the flex kernel (wrong scores or an
        illegal memory access, as the first version of this code did when a short batch came before a long one)"""
        if self._sel_table is None or self._sel_table.shape[0] < N:
            self._sel_table = torch.zeros(N, N, dtype=torch.bool, device=device)
            self._sel_dense = torch.zeros(N, dtype=torch.bool, device=device)
            self._sel_mods = {}
        return self._sel_table[:N, :N], self._sel_dense[:N]

    def selection_mod(self, tree_mod):
        """the flex mask_mod tree(q, k) & (dense[q] | selected[q, k]) over the current buffers, one closure per tree mask_mod (a
        new closure would recompile flex)"""
        mod = self._sel_mods.get(id(tree_mod))
        if mod is None:
            table, dense = self._sel_table, self._sel_dense

            def mod(b, h, q, k):
                return tree_mod(b, h, q, k) & (dense[q] | table[q, k])

            self._sel_mods[id(tree_mod)] = mod
        return mod

    def embed(self, ids_host: np.ndarray, rows: int, buf, to_device: bool = True):
        """token ids (host int64 [n]) -> [rows, hidden] bf16 in the pinned buffer `buf` [>= rows, hidden] (rows gathered from the
        host table, zero rows after the n tokens), copied to the card unless to_device is False (the stack copies it itself)"""
        n = len(ids_host)
        b = buf[:rows]
        torch.index_select(self.embed_host, 0, torch.from_numpy(ids_host), out=b[:n])
        if rows > n:
            b[n:].zero_()
        return b.to(self.inv_freq.device, non_blocking=True) if to_device else b

    def forward(self, x, pos, inp: Inputs):
        """x [R, hidden] embeddings of the compact rows, pos [R] int64 -> [R, hidden] after the final mixer"""
        S = self.tc.hc_count
        f = pos.float()[:, None] * self.inv_freq[None]
        e = torch.cat([f, f], -1)
        cos, sin = e.cos().to(x.dtype), e.sin().to(x.dtype)
        x = x.repeat(1, S)
        if self.f is not None:
            normed = (hc_kernels.norm8 if self.hc_int8 else hc_kernels.norm)(x, self.layers[0].attn_norm_w, S, self.eps)
            for i, layer in enumerate(self.layers):
                nxt = self.layers[i + 1].attn_norm_w if i + 1 < len(self.layers) else self.mix_norm_w
                x, normed = layer.forward_fast(x, normed, cos, sin, inp, self, nxt)
            with section("hc.gated_residual"):
                h, _ = Layer.gated_residual(self, x, normed, "mix", self, self.f)
                return h
        for layer in self.layers:
            x = layer(x, cos, sin, inp, self)
        with section("hc.gated_residual"):
            lin = lambda a, w: fixed_rows_linear(a, w, self.rows)  # noqa: E731
            h, _ = hc.gated_residual(
                x, self.mix_norm_w, self.mix_down_w, self.mix_up_w, None, self.tc.hidden_size, self.tc.rms_norm_eps, lin
            )
        return h


# ---------------------------------------------------------------------------------------------------------------- loading
def build_model(cfg, model_dir: str, device, options):
    """-> (Qwen4Model, Qwen4Config): the checkpoint loaded onto `device` (cfg.layers > 0: the first layers only, for checks)"""
    from torch.nn.attention.flex_attention import flex_attention

    from spinf_serve.models.base import compile_options
    from spinf_serve.models.qwen4moe.ple import NGramHash

    device = torch.device(device)
    mode = options.mode
    if cfg.quant in ("i8", "bf16-i8"):
        mode = "i8"
    elif cfg.quant and cfg.quant != "bf16":
        raise RuntimeError(f"qwen4: quant {cfg.quant!r} is not available (bf16, or i8 = the fast path)")
    if mode not in ("bf16", "i8"):
        raise RuntimeError(f"qwen4: mode {mode!r} is not implemented (bf16: the dequantized reference path; i8: the fast path)")
    fast = mode == "i8"
    t0 = time.perf_counter()
    ck = Checkpoint(model_dir)
    tc = ck.config
    n_layers = min(cfg.layers, tc.num_hidden_layers) if cfg.layers else tc.num_hidden_layers
    model = Qwen4Model(tc, n_layers, options.gemm_rows, options.moe_rows, options.rec_idx, device)
    rows = options.gemm_rows

    def bf16(name):
        return ck.tensor(name).to(device, torch.bfloat16).contiguous()

    def param(name):
        return nn.Parameter(bf16(name), requires_grad=False)

    def int8(module):
        w = ck.int8(module)
        return Int8Linear(w.q.to(device), w.s.to(device), w.group, rows, options.dense_cache and not fast, fast)

    def set_hc_int8(owner, role: str, down_inj_w, up_w):
        for name, (q, sc) in ((f"{role}_down_inj", hc_kernels.quantize_w8(down_inj_w)), (f"{role}_up", hc_kernels.quantize_w8(up_w))):
            owner.register_buffer(f"{name}_q", q)
            owner.register_buffer(f"{name}_s", sc)

    model.hc_int8 = fast and options.hc_int8

    for li in range(n_layers):
        layer = model.layers[li]
        p = f"layers.{li}."
        for role, pre in (("attn", p + "attn_hyper_connection."), ("mlp", p + "mlp_hyper_connection.")):
            setattr(layer, f"{role}_norm_w", param(pre + "hc_norm.weight"))
            setattr(layer, f"{role}_down_w", param(pre + "input_mix_weight_down.weight"))
            setattr(layer, f"{role}_up_w", param(pre + "input_mix_weight_up.weight"))
            setattr(layer, f"{role}_inject_w", param(pre + "block_inject_weight.weight"))
            if fast:  # down and inject as one GEMM (hc_kernels.down): [R + NI, S H]; the separate weights are the slow path's
                w = torch.cat([bf16(pre + "input_mix_weight_down.weight"), bf16(pre + "block_inject_weight.weight")])
                R = w.shape[0] - tc.hc_count
                w = hc_kernels.pad_down_inj(w, R, tc.hc_count)
                delattr(layer, f"{role}_down_w")
                delattr(layer, f"{role}_inject_w")
                if options.hc_int8:  # both HC GEMMs block-int8 (hc_kernels.down8 / up_mix8): the bf16 copies are not kept
                    set_hc_int8(layer, role, w, getattr(layer, f"{role}_up_w"))
                    delattr(layer, f"{role}_up_w")
                else:
                    setattr(layer, f"{role}_down_inj_w", nn.Parameter(w, requires_grad=False))
        m = layer.mixer
        if layer.kind == "linear_attention":
            la = p + "linear_attn."
            if fast:
                m.in_proj = Int8Linear.cat([int8(la + "in_proj_qkv"), int8(la + "in_proj_z")], rows, True)
            else:
                m.in_proj_qkv = int8(la + "in_proj_qkv")
                m.in_proj_z = int8(la + "in_proj_z")
            m.in_proj_ba = Linear(torch.cat([ck.tensor(la + "in_proj_b.weight"), ck.tensor(la + "in_proj_a.weight")]).to(device), rows)
            m.out_proj = int8(la + "out_proj")
            m.A_log = param(la + "A_log")
            m.dt_bias = param(la + "dt_bias")
            m.norm_w = param(la + "norm.weight")
            conv = ck.tensor(la + "conv1d.weight")[:, 0, :]  # [C, K]
            m.register_buffer("conv_wf", conv.to(device, torch.float32).contiguous())
        else:
            sa = p + "self_attn."
            if fast:
                m.qkv_proj = Int8Linear.cat([int8(sa + n) for n in ("q_proj", "k_proj", "v_proj")], rows, True)
                m.o_proj = int8(sa + "o_proj")
            else:
                m.q_proj, m.k_proj, m.v_proj, m.o_proj = (int8(sa + n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
            m.q_norm_w, m.k_norm_w = param(sa + "q_norm.weight"), param(sa + "k_norm.weight")
            m.idx_w = param(sa + "indexer.index_qk_proj.weight")
            m.idx_q_norm_w = param(sa + "indexer.q_layernorm.weight")
            m.idx_k_norm_w = param(sa + "indexer.k_layernorm.weight")
        mo = layer.moe
        mo.router_fp32 = options.router_fp32
        mo.router_kernel = options.router_kernel
        mo.y_int8 = options.hc_int8 and options.moe_y_int8  # the int8 tail kernel is the hc_int8 one
        mo.gate_w = param(p + "mlp.gate.weight")
        mo.shared_gate_w = param(p + "mlp.shared_expert_gate.weight")
        mo.n_experts = mo.gate_w.shape[0]
        if fast:  # the router and the shared expert's gate as one GEMM: [E + 1, H]
            mo.gate_sg_w = nn.Parameter(torch.cat([mo.gate_w, mo.shared_gate_w]).contiguous(), requires_grad=False)
        if fast:
            mo.shared_gate_up = Int8Linear.cat([int8(p + "mlp.shared_expert.gate_proj"), int8(p + "mlp.shared_expert.up_proj")], rows, True)
        else:
            mo.shared_gate = int8(p + "mlp.shared_expert.gate_proj")
            mo.shared_up = int8(p + "mlp.shared_expert.up_proj")
        mo.shared_down = int8(p + "mlp.shared_expert.down_proj")
        mo.experts = Experts(ck.stack_experts(li), device, fast)
        if li in tc.ple_layers:
            pp = p + "ple."
            layer.ple = {
                "key_proj": bf16(pp + "key_proj.weight"),
                "value_proj": bf16(pp + "value_proj.weight"),
                "norm_key": bf16(pp + "norm_key.weight"),
                "norm_query": bf16(pp + "norm_query.weight"),
                "norm_conv": bf16(pp + "norm_conv.weight"),
                "conv1d": bf16(pp + "conv1d.weight")[:, 0, :].contiguous(),
            }
            mult, sizes, offs = ck.ple_params(li)
            want = NGramHash.from_config(tc, tc.ple_layers.index(li))
            if not (
                np.array_equal(mult.numpy(), want.multipliers)
                and np.array_equal(sizes.numpy(), want.sizes)
                and np.array_equal(offs.numpy(), want.offsets)
            ):
                raise RuntimeError(f"qwen4: layer {li}: the stored PLE hashing constants differ from the config's derivation")
            model.ngram = want
            model.ple_table = ck.ple_table(li, resident=options.ple_resident)  # 19 GB of host memory in fp8 when resident
            model.ple_layer = li
        ck.close()  # release the shard maps of this layer (host memory)
    model.mix_norm_w = param("hyper_connection_mixer.hc_norm.weight")
    model.mix_down_w = param("hyper_connection_mixer.input_mix_weight_down.weight")
    model.mix_up_w = param("hyper_connection_mixer.input_mix_weight_up.weight")
    if fast and options.hc_int8:
        set_hc_int8(model, "mix", model.mix_down_w, model.mix_up_w)  # the final mixer has no injection: [R, S H]
        del model.mix_down_w, model.mix_up_w
    elif fast:
        model.mix_down_inj_w = model.mix_down_w  # the final mixer has no injection
    model._lm_weight = bf16("lm_head.weight")
    model._readout = None
    if options.embed_host:
        model.embed_host = ck.tensor("embed_tokens.weight").to(torch.bfloat16).contiguous()
    else:
        model.embed_host = bf16("embed_tokens.weight")
    ck.close()
    model.eval()
    model.flex = torch.compile(flex_attention, dynamic=True, options=compile_options(cfg))
    if fast:
        model.f = Fused(options.fuse, compile_options(cfg))
    # the indexer's selection table for the longest stream the packer makes (whole blocks up to the token budget), once
    model.selection_buffers((cfg.token_budget + BLOCK - 1) // BLOCK * BLOCK, device)
    # the fast path (its HC GEMMs in int8 since round 3, "-hc8"; hc_int8=0: the 0.1.4 / 0.1.5 numerics) / the reference path
    tag = "int4-g64-int8-g128-w4a8" + ("-hc8" if model.hc_int8 else "") + ("-y8" if fast and model.layers[0].moe.y_int8 else "")
    model._quant = tag if fast else "int4-g64-int8-g128-bf16"
    model._scale_table = None
    model._media = None
    model._options = options
    model._min_stream = 0  # fixed-row GEMMs: no floor needed for invariance
    # extraction (qwen4_decode): the captures a stream may hold next to the forward's peak (~20 GB of weights on a 24 GB card leave
    # little next to the forward's peak at budget 8192), the groups held for one decode and a decoder chunk's working set (both
    # estimated as the decoder will allocate them: mostly the recurrent row caches, which exist only while the chunk decodes,
    # after the forward's activations are freed; the held captures themselves are small). A step's cost grows slowly with the
    # chunk (the expert weights are read once per step: 47 ms at 60 slots, 60 ms at 150 on 1,500-token prefixes), so a chunk
    # holds as many groups as the card allows: 5 groups of 5 prompts at 1,500 tokens, peak 20.8 GiB at budget 8192 (21.9 at
    # 3,000 tokens). The card has ~3.3 GiB above the 18.8 GiB idle footprint once the allocator's reserve and the CUDA context
    # are counted (2026-12-28: 23.35 GiB in use at 22.28 allocated), and the held captures stay next to the chunk that decodes:
    # the hold stops at 1 GiB (it sits next to the next forward's peak, ~2 GiB over idle at budget 8192) and a chunk plus what
    # still waits stays under 3 GiB (Scorer._x_chunks)
    model._capture_budget_gib, model._decode_budget_gib, model._decoder_budget_gib = 0.5, 1.0, 3.0
    model._load_s = time.perf_counter() - t0
    model._device_bytes = sum(t.numel() * t.element_size() for t in list(model.parameters()) + list(model.buffers()) if t.is_cuda)
    model._device_bytes += model._lm_weight.numel() * 2
    torch.cuda.synchronize(device)
    return model, tc


def tokenizer_for(model_dir: str):
    """the fast tokenizer of a Qwen4 checkpoint: tokenizer-compat/tokenizer.json (the checkpoint's own tokenizer class is remote
    code over tiktoken, never executed here), with the chat special tokens; falls back to AutoTokenizer"""
    compat = os.path.join(model_dir, "tokenizer-compat", "tokenizer.json")
    if os.path.isfile(compat):
        from transformers import PreTrainedTokenizerFast

        return PreTrainedTokenizerFast(
            tokenizer_file=compat,
            eos_token="<|im_end|>",
            pad_token="<|endoftext|>",
            bos_token=None,
            unk_token=None,
            clean_up_tokenization_spaces=False,
        )  # fmt: skip
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)
