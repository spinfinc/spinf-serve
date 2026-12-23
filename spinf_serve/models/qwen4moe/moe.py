"""The MoE block: a softmax router over 256 experts, top-8 renormalised; one shared expert gated by a sigmoid of the input.

    probs   = softmax(x W_gate^T) in fp32          weights, idx = top-k(probs); weights /= sum (norm_topk_prob); -> logits' dtype
    out     = sum_j weights[:, j] x expert_{idx[:, j]}(x) + sigmoid(x w_shared) x shared_expert(x)
Ties in the top-k are broken by a stable descending sort (the lower expert index first); the reference's torch.topk leaves ties
unspecified. The combine here is a sum over the k slots in a fixed order with fp32 accumulation: the reference's index_add_ in
expert order on bf16 rounds differently (a rounding-level difference, not a semantic one). Reference: Qwen4ExpTextTopKRouter /
Qwen4ExpTextSparseMoeBlock in modeling_qwen4_exp.py; the code here is our own."""

import torch
import torch.nn.functional as F


def route(x, gate_w, top_k: int, norm_topk_prob: bool = True, linear=F.linear):
    """x [T, H], gate_w [E, H] -> (weights [T, k] in the logits' dtype, expert indices [T, k] int64); linear: the GEMM to use"""
    return route_logits(linear(x, gate_w), top_k, norm_topk_prob)


def route_logits(logits, top_k: int, norm_topk_prob: bool = True):
    """the router from its logits [T, E] (any row stride) -> (weights [T, k] in the logits' dtype, expert indices [T, k])"""
    probs = torch.softmax(logits.float(), dim=-1)
    order = torch.sort(probs, dim=-1, descending=True, stable=True).indices[:, :top_k]
    w = probs.gather(-1, order)
    if norm_topk_prob:
        w = w / w.sum(-1, keepdim=True)
    return w.to(logits.dtype), order


def shared_expert_gate(x, w):
    """x [T, H], w [1, H] -> sigmoid(x w) [T, 1]"""
    return torch.sigmoid(F.linear(x, w))


def glu_mlp(x, gate_w, up_w, down_w):
    """silu(x gate^T) x (x up^T) down^T, with [out, in] weights"""
    return F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)


def moe_forward(x, gate_w, experts, shared, shared_gate_w, top_k: int, norm_topk_prob: bool = True):
    """the reference block in plain torch (the slow path, for checks): experts = [(gate, up, down)] x E in [out, in] layout,
    shared = (gate, up, down), shared_gate_w [1, H] -> [T, H] in x's dtype"""
    w, idx = route(x, gate_w, top_k, norm_topk_prob)
    acc = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for j in range(top_k):  # fixed slot order: every row's sum is the same whatever its neighbours
        for e in idx[:, j].unique().tolist():
            rows = (idx[:, j] == e).nonzero().squeeze(1)
            g, u, d = experts[e]
            acc[rows] += glu_mlp(x[rows], g, u, d).float() * w[rows, j, None].float()
    out = acc.to(x.dtype)
    sg, su, sd = shared
    return out + shared_expert_gate(x, shared_gate_w) * glu_mlp(x, sg, su, sd)
