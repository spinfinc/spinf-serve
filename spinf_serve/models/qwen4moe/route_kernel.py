"""The softmax top-k router of the fast path as one Triton kernel (QWEN4.md §12, Qwen4Options.router_kernel): moe.route_logits
is a softmax, a full stable sort of the 256 probabilities per row, a gather and a renormalisation (five kernels and a radix sort
per layer); this does the same per row in one program: fp32 softmax, k rounds of (max, lowest index among the ties), the k
weights renormalised, bf16 out. The expert choice and the tie rule (the lower index first) are exactly moe.route_logits's; the
weights can differ from it in their last fp32 bit (the softmax sum's order is this kernel's, not torch's), which the bf16 rounding
hides almost always. One row per program, no cross-row work: batch-invariant."""

import torch
import triton
import triton.language as tl


@triton.jit
def _route(logits, w, idx, sl, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    oe = tl.arange(0, EP)
    valid = oe < E
    lg = tl.load(logits + row * sl + oe, mask=valid, other=float("-inf")).to(tl.float32)
    m = tl.max(lg, 0)
    p = tl.exp(lg - m)
    p = tl.where(valid, p, 0.0)
    s = tl.sum(p, 0)
    probs = tl.where(valid, p / s, float("-inf"))
    total = 0.0
    for j in tl.static_range(K):
        mx = tl.max(probs, 0)
        i = tl.min(tl.where(probs == mx, oe, EP), 0)
        tl.store(idx + row * K + j, i.to(tl.int64))
        tl.store(w + row * K + j, mx)  # the unnormalised weight for now (fp32 scratch)
        total += mx
        probs = tl.where(oe == i, float("-inf"), probs)
    ok = tl.arange(0, K)
    ws = tl.load(w + row * K + ok)
    tl.store(w + row * K + ok, ws / total)


def route_logits(logits, top_k: int, norm_topk_prob: bool = True):
    """logits [T, E] bf16 (any row stride) -> (weights [T, k] bf16, expert indices [T, k] int64): moe.route_logits in one kernel"""
    assert norm_topk_prob, "the kernel renormalises the top-k weights (norm_topk_prob)"
    T, E = logits.shape
    assert logits.stride(1) == 1
    w32 = torch.empty(T, top_k, dtype=torch.float32, device=logits.device)
    idx = torch.empty(T, top_k, dtype=torch.int64, device=logits.device)
    if T:
        _route[(T,)](logits, w32, idx, logits.stride(0), E=E, EP=triton.next_power_of_2(E), K=top_k, num_warps=4)
    return w32.to(logits.dtype), idx
