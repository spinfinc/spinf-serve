"""models/qwen4moe/indexer.py against a literal transcription of Qwen4ExpTextQSAIndexer.forward (the per-query loop over
visible tokens) on small causal examples with a small budget; the dense fallback; the block pooling and rope conventions"""

import math

import pytest

from spinf_serve.models.qwen4moe import indexer as ix

torch = pytest.importorskip("torch")

from test_qwen4_ple import RefRMSNorm  # noqa: E402


def ref_rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def ref_rope(q, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    R = cos.shape[-1]
    q_rope, q_nope = q[..., :R], q[..., R:]
    q_rope = (q_rope * cos) + (ref_rotate_half(q_rope) * sin)
    return torch.cat([q_rope, q_nope], dim=-1)


def ref_cos_sin(positions, rotary_dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
    f = positions[:, None].float() * inv[None]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos(), emb.sin()


def ref_indexer(q_raw, raw_keys, visible, cos, sin, q_norm, k_norm, ratio, block_topk, D):
    """the reference loop for batch 0: q_raw [L, Hq, D], raw_keys [L, D], visible [L, L] bool -> (selected [L, L] bool,
    per query the block scores of its complete blocks)"""
    L = q_raw.shape[0]
    q = ref_rope(q_norm(q_raw)[None], cos[None], sin[None], unsqueeze_dim=2)[0]
    selected = torch.zeros(L, L, dtype=torch.bool)
    all_scores = {}
    for qi in range(L):
        vis = torch.nonzero(visible[qi], as_tuple=False).flatten()
        nb = vis.shape[-1] // ratio
        if nb > 0:
            blocks = vis[: nb * ratio].view(nb, ratio)
            groups = raw_keys.index_select(0, blocks.flatten()).view(*blocks.shape, D)
            pooled = k_norm(groups.float().mean(dim=1).to(raw_keys.dtype))
            starts = blocks[:, 0]
            bk = ref_rope(pooled.unsqueeze(1), cos.index_select(0, starts), sin.index_select(0, starts)).squeeze(1)
            scores = torch.matmul(q[qi].float(), bk.float().transpose(-1, -2)).transpose(-1, -2)
            scores = torch.relu(scores).sum(dim=-1) / math.sqrt(D)
            all_scores[qi] = (blocks, scores)
            sel = scores.topk(min(block_topk, nb), dim=0).indices
            toks = blocks.index_select(0, sel).flatten()
        else:
            toks = torch.tensor([], dtype=torch.long)
        tail = vis[nb * ratio :]
        selected[qi, torch.cat([toks, tail]).long()] = True
    return selected, all_scores


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selection_matches_the_reference_loop(dtype):
    torch.manual_seed(0)
    L, Hq, D, R, ratio, top, theta = 41, 3, 16, 8, 4, 3, 1e4  # budget 12: dense up to 15 visible tokens
    q_raw = torch.randn(L, Hq, D).to(dtype)
    raw_keys = torch.randn(L, D).to(dtype)
    q_norm, k_norm = RefRMSNorm(D).to(dtype), RefRMSNorm(D).to(dtype)
    positions = torch.arange(L)
    cos, sin = ref_cos_sin(positions, R, theta)
    cos, sin = cos.to(dtype), sin.to(dtype)
    visible = torch.tril(torch.ones(L, L, dtype=torch.bool))
    visible[20:, 5] = False  # a token later queries cannot see (another job's token in a packed stream)
    with torch.no_grad():
        want, scores = ref_indexer(q_raw, raw_keys, visible, cos, sin, q_norm, k_norm, ratio, top, D)
        got = torch.zeros(L, L, dtype=torch.bool)
        exact = ties = 0
        for qi in range(L):
            vis = visible[qi].nonzero().flatten()
            q = ix.query_heads(q_raw[qi], q_norm.weight, 1e-6, cos[qi], sin[qi])
            sel = ix.selection(q, raw_keys, vis, positions, k_norm.weight, 1e-6, ratio, top, R, theta)
            got[qi, sel] = True
            if torch.equal(got[qi], want[qi]):
                exact += 1
                continue
            # relu'd scores tie at exactly 0 often: the reference's torch.topk and our stable sort may pick different tied blocks;
            # the selections must then carry the same scores (and the same tail)
            blocks, sc = scores[qi]
            n = vis.shape[0] // ratio
            tail = vis[n * ratio :]
            assert bool(got[qi, tail].all()) and bool(want[qi, tail].all())
            mine = sc[got[qi, blocks[:, 0]]].sort().values
            theirs = sc[want[qi, blocks[:, 0]]].sort().values
            assert torch.equal(mine, theirs) and mine.shape[0] == top, qi
            ties += 1
    assert exact >= L - 6 and ties >= 1, (exact, ties)  # most queries agree exactly; the example has tied rows
    n_vis = visible.sum(1)
    assert torch.equal(got[n_vis <= top * ratio + ratio - 1], visible[n_vis <= top * ratio + ratio - 1])  # dense below the limit
    assert bool((got.sum(1)[n_vis > top * ratio + ratio - 1] <= top * ratio + ratio - 1).all())
    assert bool((got & ~visible).sum() == 0)
    # the query's own token is selected only through the tail or its block: with a visible count that is a multiple of the
    # ratio its block competes like any other (the reference's semantics, kept)
    full_rows = (n_vis % ratio == 0) & (n_vis > top * ratio + ratio - 1)
    assert bool(full_rows.any())


def test_pooling_and_tail():
    torch.manual_seed(1)
    keys = torch.randn(11, 4).to(torch.bfloat16)
    p = ix.pool_blocks(keys, 4)
    assert p.shape == (2, 4) and p.dtype == torch.bfloat16
    assert torch.equal(p[1], keys[4:8].float().mean(0).to(torch.bfloat16))
    vis = torch.tensor([0, 2, 3, 5, 6, 8, 9, 10, 12])
    assert ix.select_tokens(vis, torch.tensor([1]), 4).tolist() == [6, 8, 9, 10, 12]  # block 1 + the tail
    assert ix.select_tokens(vis, torch.tensor([0, 1]), 4).tolist() == vis.tolist()
    assert ix.selection(torch.zeros(2, 4), keys, vis, torch.arange(13), torch.zeros(4), 1e-6, 4, 2, 2, 1e4).tolist() == vis.tolist()


def test_scores_and_ties():
    q = torch.tensor([[1.0, 0, 0, 0], [0, -1.0, 0, 0]])  # head 2 only contributes where k[1] < 0
    keys = torch.tensor([[2.0, 1, 0, 0], [2.0, -1, 0, 0], [0.5, 0, 0, 0], [2.0, 1, 0, 0]])
    s = ix.block_scores(q, keys)
    assert torch.allclose(s, torch.tensor([2.0, 3.0, 0.5, 2.0]) / 2)
    assert ix.select_blocks(s, 2).tolist() == [0, 1]  # blocks 0 and 3 tie: the earlier one
    assert ix.select_blocks(s, 10).tolist() == [0, 1, 2, 3]


def test_rope_matches_the_reference_convention():
    torch.manual_seed(2)
    x = torch.randn(5, 3, 16)
    cos, sin = ix.rope_tables(torch.arange(5) * 7, 8, 1e4)
    rc, rs = ref_cos_sin(torch.arange(5) * 7, 8, 1e4)
    assert torch.equal(cos, rc) and torch.equal(sin, rs)
    assert torch.allclose(ix.rope(x, cos[:, None], sin[:, None]), ref_rope(x, cos, sin, unsqueeze_dim=1), atol=1e-6)
    assert torch.equal(ix.rope(x, cos[:, None], sin[:, None])[..., 8:], x[..., 8:])  # the non-rotary dims pass through
