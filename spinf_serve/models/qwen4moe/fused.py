"""The elementwise work of a Qwen4 layer as plain torch functions over whole tensors, written so that torch.compile (dynamic shapes,
the engine's deterministic inductor options) fuses each into one or two kernels: the hyper-connection norm / mix / inject, the
Gated DeltaNet's conv + silu + l2 norm and its gated output norm, the attention's q / k norms + rope and output gate, the MoE
combine + shared expert + inject. The fast path (model.py, Qwen4Options.mode i8) calls them through `Fused`, compiled or eager
(Qwen4Options.fuse). Every function is row-wise (a row's output depends on that row and its own conv taps): a compiled kernel
with a fixed configuration computes a row the same way whatever the batch, which is what batch invariance needs
(docs/BATCH_INVARIANCE.md §5, QWEN4.md §10).

The arithmetic is the slow path's (hc.py, model.py's GatedDeltaNet / IndexedAttention / MoE) up to the rounding of intermediate
bf16 values: inductor keeps a fused chain in fp32 and rounds at the stores."""

import math

import torch
import torch.nn.functional as F


def hc_norm(x, norm_w, S: int):
    """x [T, S H] -> the per-stream RMS norm with (1 + w), bf16 (hc.group_rms_norm)"""
    H = x.shape[-1] // S
    xf = x.float().reshape(x.shape[0], S, H)
    g = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (g.reshape(x.shape) * (1.0 + norm_w.float())).to(x.dtype)


def hc_mix(up, normed, inj_logits, S: int):
    """up [T, S H] (the up GEMM of silu(down(normed) / S)), normed [T, S H], inj_logits [T, S] -> (block input [T, H],
    injection weights [T, S] bf16)"""
    T = up.shape[0]
    H = up.shape[-1] // S
    mix = torch.sigmoid(up.float())
    mixed = (mix.reshape(T, S, H) * normed.float().reshape(T, S, H)).mean(1)
    return mixed.to(normed.dtype), (2 * torch.sigmoid(inj_logits.float() / S)).to(normed.dtype)


def hc_mix_final(up, normed, S: int):
    """hc_mix for the final mixer (no injection) -> the lm head's input [T, H]"""
    T = up.shape[0]
    H = up.shape[-1] // S
    mix = torch.sigmoid(up.float())
    return (mix.reshape(T, S, H) * normed.float().reshape(T, S, H)).mean(1).to(normed.dtype)


def hc_mid(d, S: int):
    """the bottleneck activation between the two HC GEMMs: silu(d / S)"""
    return F.silu(d / S)


def hc_mid_inj(dl, R: int, S: int):
    """dl [T, R + S] (the down and inject logits of one GEMM) -> (silu(d / S) [T, R], 2 sigmoid(l / S) [T, S]) bf16"""
    return F.silu(dl[:, :R] / S).contiguous(), (2 * torch.sigmoid(dl[:, R:] / S)).contiguous()


def inject(x, out, weights):
    """x [T, S H] + out [T, H] per stream x weights [T, S] (hc.inject)"""
    return x + (out.unsqueeze(-2) * weights.unsqueeze(-1)).reshape(x.shape)


def gdn_pre(qkv, ba, conv_idx, conv_wf, A_log, dt_bias, hk: int, hv: int, dk: int, dv: int):
    """qkv [R, conv_dim] bf16 (the in_proj's q k v columns), ba [R, 2 hv] bf16, conv_idx [R, 4] int64 (plan.conv: the tap rows,
    R = none), conv_wf [conv_dim, 4] fp32 -> q, k [R, hk, dk] l2-normalised bf16, v [R, hv, dv] bf16, g [R, hv] fp32, beta [R, hv]
    bf16 (model.GatedDeltaNet.forward's conv / gate arithmetic, the zero row expressed as a masked gather)"""
    R = qkv.shape[0]
    kd = hk * dk
    y = None
    for j in range(conv_idx.shape[1]):
        idx = conv_idx[:, j]
        ok = (idx < R).to(torch.float32)[:, None]
        t = qkv[idx.clamp(max=R - 1)].float() * ok * conv_wf[:, j][None]
        y = t if y is None else y + t
    act = F.silu(y).to(qkv.dtype)
    q = act[:, :kd].reshape(R, hk, dk)
    k = act[:, kd : 2 * kd].reshape(R, hk, dk)
    v = act[:, 2 * kd :].reshape(R, hv, dv)
    q = (q.float() * torch.rsqrt(q.float().pow(2).sum(-1, keepdim=True) + 1e-6)).to(qkv.dtype)
    k = (k.float() * torch.rsqrt(k.float().pow(2).sum(-1, keepdim=True) + 1e-6)).to(qkv.dtype)
    b, a = ba[:, :hv], ba[:, hv:]
    beta = torch.sigmoid(b.float()).to(qkv.dtype)
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    return q, k, v, g, beta


def gdn_post(o, z, norm_w, eps: float):
    """o [R, hv, dv] (the delta rule's output), z [R, hv dv] bf16, norm_w [dv] -> [R, hv dv] bf16: RMS norm per head x sigmoid(z)"""
    R, hv, dv = o.shape
    of = o.float()
    of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)
    of = (norm_w * of.to(z.dtype)).float() * torch.sigmoid(z.reshape(R, hv, dv).float())
    return of.to(z.dtype).reshape(R, hv * dv)


def rms_norm(x, w, eps: float):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(x.dtype)


def rope(x, cos, sin):
    R = cos.shape[-1]
    xr, xp = x[..., :R], x[..., R:]
    x1, x2 = xr[..., : R // 2], xr[..., R // 2 :]
    rot = torch.cat([-x2, x1], -1)
    return torch.cat([xr * cos[:, None] + rot * sin[:, None], xp], -1)


def attn_pre(y, cos, sin, q_norm_w, k_norm_w, h: int, hkv: int, d: int, eps: float):
    """y [R, h 2 d + 2 hkv d] (the fused q-gate / k / v projection) -> q [1, h, R, d], k, v [1, hkv, R, d] (normed, rotated),
    gate [R, h d] bf16"""
    R = y.shape[0]
    nq = h * 2 * d
    qg = y[:, :nq].reshape(R, h, 2 * d)
    q, gate = qg[..., :d], qg[..., d:].reshape(R, h * d)
    k = y[:, nq : nq + hkv * d].reshape(R, hkv, d)
    v = y[:, nq + hkv * d :].reshape(R, hkv, d)
    q = rope(rms_norm(q, q_norm_w, eps), cos, sin)
    k = rope(rms_norm(k, k_norm_w, eps), cos, sin)
    return q.transpose(0, 1)[None].contiguous(), k.transpose(0, 1)[None].contiguous(), v.transpose(0, 1)[None].contiguous(), gate


def attn_post(o, gate):
    """o [1, h, R, d] -> [R, h d] x sigmoid(gate)"""
    return o[0].transpose(0, 1).reshape(gate.shape) * torch.sigmoid(gate)


def glu(gu):
    """[T, 2 I] (gate then up) -> silu(gate) x up in bf16 (the shared expert's activation, as the reference)"""
    I = gu.shape[-1] // 2
    return F.silu(gu[:, :I]) * gu[:, I:]


def moe_inject(x, y, shared, sg_logits, weights):
    """x [T, S H] residual streams, y [T, k, H] bf16 (the routed experts' outputs times their routing weights), shared [T, H]
    bf16, sg_logits [T, 1], weights [T, S] -> the streams with the MoE output injected: the k slots summed in slot order in fp32
    (the slow path's fixed-order combine), + sigmoid(sg) x shared, then hc.inject"""
    acc = y[:, 0].float()
    for j in range(1, y.shape[1]):  # explicit adds in slot order: inductor fuses them as pointwise work (a sum(1) over the
        acc = acc + y[:, j].float()  # slot dim became a slow reduction kernel, 2.5 ms per call at 5k rows)
    out = acc.to(x.dtype) + torch.sigmoid(sg_logits) * shared
    return inject(x, out, weights)


def moe_out(y, shared, sg_logits):
    """y [T, k, H] bf16 (the routed experts' outputs times their routing weights), shared [T, H] bf16, sg_logits [T, 1] -> the
    MoE block's output [T, H] bf16: the k slots summed in slot order in fp32 (the slow path's fixed-order combine) + sigmoid(sg) x
    shared"""
    acc = y[:, 0].float()
    for j in range(1, y.shape[1]):  # explicit adds in slot order: inductor fuses them as pointwise work (a sum(1) over the
        acc = acc + y[:, j].float()  # slot dim became a slow reduction kernel, 2.5 ms per call at 5k rows)
    return acc.to(shared.dtype) + torch.sigmoid(sg_logits) * shared


def ple_conv(v, vn, conv_w, taps):
    """v, vn [T, C] bf16 (the gated value and its norm), conv_w [C, K], taps [T, K] int64 (-1 = none) -> v + silu(conv(vn)): the
    dilated depthwise conv along the path as masked gathers, fp32 accumulation in tap order (ple.ple_conv without the fp32
    temporaries: 1 GB at 16k rows)"""
    wf = conv_w.float()
    y = None
    for j in range(taps.shape[1]):
        idx = taps[:, j]
        ok = (idx >= 0).to(torch.float32)[:, None]
        t = vn[idx.clamp(min=0)].float() * ok * wf[:, j][None]
        y = t if y is None else y + t
    return v + F.silu(y).to(v.dtype)


def ple_gate(x, emb, key, value, norm_key_w, norm_query_w, norm_conv_w, S: int, eps: float):
    """ple.ple_gate after its two GEMMs: emb's key [T, S H] / value [T, H] projections in, (v, norm_conv(v)) out"""
    H = x.shape[-1] // S
    key = hc_norm(key, norm_key_w, S).reshape(-1, S, H)
    query = hc_norm(x, norm_query_w, S).reshape(-1, S, H)
    gate = (key * query).sum(-1, keepdim=True) / math.sqrt(H)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    v = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    return v, hc_norm(v, norm_conv_w, S)


class Fused:
    """the functions above, compiled (torch.compile, dynamic shapes, the engine's inductor options) or eager"""

    NAMES = (
        "hc_norm",
        "hc_mix",
        "hc_mix_final",
        "hc_mid",
        "hc_mid_inj",
        "inject",
        "gdn_pre",
        "gdn_post",
        "attn_pre",
        "attn_post",
        "glu",
        "moe_inject",
        "moe_out",
        "ple_conv",
        "ple_gate",
    )

    def __init__(self, compile_: bool, options: dict | None):
        from spinf_serve.quant.moe_w4a8 import plan

        g = globals()
        for name in self.NAMES:
            fn = g[name]
            setattr(self, name, torch.compile(fn, dynamic=True, options=options) if compile_ else fn)
        # the expert grouping plan (sort, counts, padded offsets, block experts): ~15 small kernels eager, fewer compiled
        self.moe_plan = torch.compile(plan, dynamic=True, options=options) if compile_ else plan
