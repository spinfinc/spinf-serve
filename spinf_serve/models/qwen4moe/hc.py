"""Hyper-connections: the residual is hc_count streams of hidden_size ([T, S H], the embedding repeated S times at the start). Before
each block a GatedResidual reads the streams and gives the block its input; after it the block's output is injected into every
stream with a per-stream weight; the final mixer (no injection) replaces the final norm.

    normed  = hc_norm(x)                                   RMS norm per stream (group hidden_size) with (1 + w), fp32, back to x's dtype
    mix     = sigmoid(up(silu(down(normed) / S)))          [T, S H]: a weight per stream and channel (low rank R through down / up)
    input   = mean over streams of (mix x normed)          [T, H]
    inject  = 2 sigmoid(inject_w(normed) / S)              [T, S]
    x'      = x + out[:, None, :] x inject[:, :, None]     flattened back to [T, S H]

Plain torch, in the input's dtype (the reference model runs bf16 linears; the norms in fp32). Reference: Qwen4ExpTextGatedResidual
in modeling_qwen4_exp.py; the code is our own."""

import torch
import torch.nn.functional as F


def group_rms_norm(x, w, hidden: int, eps: float):
    """RMS norm over each group of `hidden` channels of x [..., S hidden], scaled by (1 + w) [S hidden]; fp32 math, x's dtype out"""
    xf = x.float()
    g = xf.reshape(*xf.shape[:-1], -1, hidden)
    g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + eps)
    return (g.reshape(xf.shape) * (1.0 + w.float())).to(x.dtype)


def gated_residual(x, norm_w, down_w, up_w, inject_w, hidden: int, eps: float, linear=F.linear):
    """x [T, S hidden]; norm_w [S hidden]; down_w [R, S hidden]; up_w [S hidden, R]; inject_w [S, S hidden] or None (the final
    mixer) -> (block input [T, hidden], injection weights [T, S] or None). linear(x, w): the GEMM to use (the GPU path passes
    its fixed-row-count GEMM, model.py)"""
    S = x.shape[-1] // hidden
    normed = group_rms_norm(x, norm_w, hidden, eps)
    mix = torch.sigmoid(linear(F.silu(linear(normed, down_w) / S), up_w))
    mixed = (mix.unflatten(-1, (S, hidden)) * normed.unflatten(-1, (S, hidden))).mean(-2)
    if inject_w is None:
        return mixed, None
    return mixed, 2 * torch.sigmoid(linear(normed, inject_w) / S)


def inject(x, out, weights):
    """x [T, S hidden] + out [T, hidden] scaled per stream by weights [T, S]"""
    S = weights.shape[-1]
    return x + (out.unsqueeze(-2) * weights.unsqueeze(-1)).reshape(*x.shape[:-1], S * out.shape[-1])
