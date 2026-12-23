"""The QSA indexer of the indexed-attention layers: which keys a query attends to. Per query, the keys it may see (its path,
in stream order) are grouped in blocks of `ratio` (4) consecutive visible tokens; each complete block's raw indexer keys are
averaged in fp32, cast back, RMS-normed (k_layernorm, (1 + w)) and rotated at the block's first position; the query's heads (q
normed, rotated at its own position) score every block as sum over heads of relu(q . k) / sqrt(D); the top `budget / ratio`
(512) blocks are selected together with the incomplete tail block. With at most budget + ratio - 1 (2051) visible tokens every
token is selected: dense attention. Rope covers the attention's rotary dims (64 of the 128) with the attention's cos / sin.

Reference: Qwen4ExpTextQSAIndexer in modeling_qwen4_exp.py; the code is our own. Ties in the top-k are broken by a stable sort
(the earlier block first); the reference's torch.topk leaves them unspecified."""

import math

import torch

from spinf_serve.models.qwen4moe.hc import group_rms_norm


def rope_tables(positions, rotary_dim: int, theta: float):
    """-> cos, sin [T, rotary_dim] fp32 for integer positions [T]: freqs = pos / theta^(2i / rotary_dim), duplicated (cat) as the
    rotate-half convention wants"""
    pos = torch.as_tensor(positions, dtype=torch.float32)
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    f = pos[:, None] * inv[None]
    f = torch.cat([f, f], -1)
    return f.cos(), f.sin()


def rope(x, cos, sin):
    """rotate-half on the first cos.shape[-1] dims of x [..., D]; cos / sin broadcast to x[..., :R]"""
    R = cos.shape[-1]
    xr, xp = x[..., :R], x[..., R:]
    x1, x2 = xr[..., : R // 2], xr[..., R // 2 :]
    rot = torch.cat([-x2, x1], -1)
    return torch.cat([(xr * cos + rot * sin).to(x.dtype), xp], -1)


def pool_blocks(keys, ratio: int):
    """keys [n, D] of the visible tokens in order -> [n // ratio, D]: the fp32 mean of each complete block, back in keys' dtype"""
    n = keys.shape[0] // ratio
    return keys[: n * ratio].reshape(n, ratio, -1).float().mean(1).to(keys.dtype)


def block_keys(pooled, k_norm_w, eps: float, cos_start, sin_start):
    """the pooled keys [B, D] normed (RMS over D with (1 + w)) and rotated at their block's first position (cos / sin [B, R])"""
    return rope(group_rms_norm(pooled, k_norm_w, pooled.shape[-1], eps), cos_start, sin_start)


def query_heads(q, q_norm_w, eps: float, cos, sin):
    """the query's heads q [Hq, D] normed and rotated at the query's position (cos / sin [R])"""
    return rope(group_rms_norm(q, q_norm_w, q.shape[-1], eps), cos, sin)


def block_scores(q, keys):
    """q [Hq, D], keys [B, D] -> [B] fp32: sum over heads of relu(q . k) / sqrt(D)"""
    s = torch.relu(q.float() @ keys.float().t())  # [Hq, B]
    return s.sum(0) / math.sqrt(q.shape[-1])


def select_blocks(scores, top: int):
    """the indices of the min(top, B) highest scores, a stable descending sort (ties: the earlier block), returned ascending"""
    k = min(top, scores.shape[0])
    return torch.sort(scores, descending=True, stable=True).indices[:k].sort().values


def select_tokens(visible, blocks, ratio: int):
    """visible [n] int64 token indices in order, blocks [b] selected complete blocks -> the selected tokens (the blocks' tokens
    and the incomplete tail), ascending"""
    n = visible.shape[0] // ratio
    full = visible[: n * ratio].reshape(n, ratio)[blocks].reshape(-1)
    return torch.cat([full, visible[n * ratio :]]).sort().values


def selection(q, raw_keys, visible, positions, k_norm_w, eps: float, ratio: int, top: int, rotary_dim: int, theta: float):
    """one query: q [Hq, D] (query_heads), raw_keys [N, D] of the stream, visible [n] int64 stream indices the query may attend to
    (its path, ascending), positions [N] int64 -> int64 selected stream indices (every visible index when n <= top ratio + ratio - 1)"""
    visible = torch.as_tensor(visible, dtype=torch.long)
    n = visible.shape[0] // ratio
    if n <= top:
        return visible.clone()
    pooled = pool_blocks(raw_keys[visible], ratio)
    starts = positions[visible[: n * ratio : ratio]]
    cos, sin = rope_tables(starts, rotary_dim, theta)
    keys = block_keys(pooled, k_norm_w, eps, cos.to(pooled.dtype), sin.to(pooled.dtype))
    return select_tokens(visible, select_blocks(block_scores(q, keys), top), ratio)
