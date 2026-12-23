"""models/qwen4moe/moe.py against the reference router and expert loop (Qwen4ExpTextTopKRouter / Qwen4ExpTextExperts /
Qwen4ExpTextSparseMoeBlock) with random weights; the tie rule of the top-k"""

import pytest

from spinf_serve.models.qwen4moe import moe

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402


def ref_router(x, w, top_k, norm_topk_prob=True):
    logits = F.linear(x, w)
    probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
    top, idx = torch.topk(probs, top_k, dim=-1)
    if norm_topk_prob:
        top /= top.sum(dim=-1, keepdim=True)
    return top.to(logits.dtype), idx


def ref_experts(x, idx, w, gate_up, down, E):
    final = torch.zeros_like(x)
    mask = F.one_hot(idx, num_classes=E + 1).permute(2, 1, 0)
    for e in mask.sum(dim=(-1, -2)).nonzero()[:, 0].tolist():
        if e == E:
            continue
        pos, tok = torch.where(mask[e])
        g, u = F.linear(x[tok], gate_up[e]).chunk(2, dim=-1)
        h = F.linear(F.silu(g) * u, down[e]) * w[tok, pos, None]
        final.index_add_(0, tok, h.to(final.dtype))
    return final


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_router_matches_the_reference(dtype):
    torch.manual_seed(0)
    T, H, E, k = 37, 16, 24, 8
    x = torch.randn(T, H).to(dtype)
    gw = (torch.randn(E, H) * 0.5).to(dtype)
    w, idx = moe.route(x, gw, k)
    rw, ridx = ref_router(x, gw, k)
    assert w.dtype == dtype and idx.dtype == torch.int64 and w.shape == idx.shape == (T, k)
    assert torch.equal(idx.sort(-1).values, ridx.sort(-1).values)  # the same experts (random logits: no ties)
    assert torch.allclose(w.float().sum(-1), torch.ones(T), atol=2e-2 if dtype == torch.bfloat16 else 1e-6)
    order = torch.argsort(ridx, -1)  # compare weight per expert
    assert torch.equal(torch.gather(rw, 1, order), torch.gather(w, 1, torch.argsort(idx, -1)))
    assert torch.equal(
        moe.route(x, gw, k, norm_topk_prob=False)[0],
        ref_router(x, gw, k, False)[0].gather(1, torch.argsort(ridx, -1)).gather(1, torch.argsort(torch.argsort(idx, -1), -1)),
    )


def test_ties_go_to_the_lower_expert_index():
    H, E = 4, 6
    gw = torch.zeros(E, H)
    gw[1] = gw[4] = torch.tensor([1.0, 0, 0, 0])  # experts 1 and 4 tie for the top; 0, 2, 3, 5 tie below
    x = torch.tensor([[2.0, 0, 0, 0]])
    w, idx = moe.route(x, gw, 3)
    assert idx.tolist() == [[1, 4, 0]]  # the tied pair in index order, then the lowest of the rest
    assert torch.allclose(w.sum(), torch.tensor(1.0))
    # the same in a batch of identical rows: a row's choice does not depend on its neighbours
    w2, idx2 = moe.route(x.repeat(5, 1), gw, 3)
    assert torch.equal(idx2, idx.repeat(5, 1)) and torch.equal(w2, w.repeat(5, 1))


def test_shared_gate_and_glu():
    torch.manual_seed(1)
    x = torch.randn(5, 8)
    w = torch.randn(1, 8)
    assert torch.equal(moe.shared_expert_gate(x, w), torch.sigmoid(x @ w.t()))
    g, u, d = torch.randn(6, 8), torch.randn(6, 8), torch.randn(8, 6)
    assert torch.allclose(moe.glu_mlp(x, g, u, d), (F.silu(x @ g.t()) * (x @ u.t())) @ d.t(), atol=1e-5)


def test_moe_block_matches_the_reference_in_fp32():
    torch.manual_seed(2)
    T, H, I, E, k = 29, 16, 8, 12, 4
    x = torch.randn(T, H)
    gw = torch.randn(E, H) * 0.5
    gate_up = torch.randn(E, 2 * I, H) * 0.2
    down = torch.randn(E, H, I) * 0.2
    shared = tuple(torch.randn(*s) * 0.2 for s in ((I, H), (I, H), (H, I)))
    sgw = torch.randn(1, H)
    rw, ridx = ref_router(x, gw, k)
    want = ref_experts(x, ridx, rw, gate_up, down, E) + torch.sigmoid(F.linear(x, sgw)) * F.linear(
        F.silu(F.linear(x, shared[0])) * F.linear(x, shared[1]), shared[2]
    )
    experts = [(gate_up[e, :I], gate_up[e, I:], down[e]) for e in range(E)]
    got = moe.moe_forward(x, gw, experts, shared, sgw, k)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)  # the same math, summed in a different order
