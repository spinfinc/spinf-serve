"""models/qwen4moe/model.py and qwen4.py, the parts that run without the checkpoint or a GPU: the fixed-row GEMM, the leaf paths of
the indexer, the stack's hooks, the options. The GPU path itself is tests/test_qwen4_gpu.py (opt-in)."""

import numpy as np
import pytest

from spinf_serve.models.qwen4moe.qwen4 import Qwen4MoeStack, Qwen4Options, leaf_paths
from spinf_serve.packer import Packer, Tree

torch = pytest.importorskip("torch")
from spinf_serve.models.qwen4moe.model import Layer, fixed_rows_linear  # noqa: E402


def test_fixed_rows_linear_pads_the_last_chunk_and_keeps_every_row():
    torch.manual_seed(0)
    x = torch.randn(37, 16)
    w = torch.randn(8, 16)
    want = x @ w.t()
    for rows in (4, 16, 37, 64):
        got = fixed_rows_linear(x, w, rows)
        assert got.shape == want.shape
        assert torch.allclose(got, want, atol=1e-5), rows
    # the padded rows never leak: a chunk of one real row equals the full product's row
    assert torch.allclose(fixed_rows_linear(x[:1], w, 8), want[:1], atol=1e-5)


def test_layer_compile_is_a_no_op():
    class TC:  # the fields Layer reads
        layer_types = ("linear_attention",)
        hidden_size, rms_norm_eps = 8, 1e-6
        linear_num_key_heads = linear_num_value_heads = 1
        linear_key_head_dim = linear_value_head_dim = 4
        output_gate_type = "sigmoid"
        num_experts_per_tok, norm_topk_prob, moe_intermediate_size = 2, True, 4

    layer = Layer(TC(), 0)
    layer.compile(dynamic=True)
    assert getattr(layer, "_compiled_call_impl", None) is None


def packed(prefix: int, branches: list[int], align: bool = True):
    """one job: a prefix of `prefix` tokens and branches of the given lengths, each read at its end"""
    tree = Tree(
        list(range(prefix)),
        [[100 + b] * n for b, n in enumerate(branches)],
        [(b, n - 1, 7, b, 0) for b, n in enumerate(branches)],
        [1] * len(branches),
    )
    return Packer(1024, 1024, align)._pack([("j", tree)], 128)


def test_leaf_paths_cover_every_long_path_once():
    b = packed(6, [3, 2])  # positions 0..8 on branch 0, 0..7 on branch 1
    real = b.art >= 0
    paths, sparse = leaf_paths(b.prev, real, limit=7)
    assert len(paths) == 2
    (p0, f0), (p1, f1) = paths
    assert list(p0) == list(range(9)) and f0 == 7  # the first path computes its queries from the limit on
    assert list(p1) == list(range(6)) + [9, 10] and f1 == 7  # the second shares the prefix: its own tokens, from the limit on
    assert set(np.flatnonzero(sparse)) == {7, 8, 10}  # path index >= 7: branch 0's last two tokens, branch 1's last
    # a path within the limit is not returned
    paths, sparse = leaf_paths(b.prev, real, limit=9)
    assert paths == [] and not sparse.any()
    # positions past the limit but covered by an earlier path are not recomputed
    b = packed(8, [1, 1])
    paths, sparse = leaf_paths(b.prev, b.art >= 0, limit=4)
    assert [f for _, f in paths] == [4, 8] and sparse.sum() == 6


def test_stack_hooks_and_options():
    s = Qwen4MoeStack()
    assert s.family == "qwen4moe" and s.hybrid and not s.bidirectional_images
    assert hasattr(s, "tokenizer") and hasattr(s, "plan") and hasattr(s, "stage") and hasattr(s, "forward")
    o = Qwen4Options.parse("gemm_rows=512, moe_rows=64, dense_cache=1, rec_idx=0")
    assert (o.gemm_rows, o.moe_rows, o.dense_cache, o.rec_idx) == (512, 64, True, False)
    assert Qwen4Options() == Qwen4Options.parse("")
    assert Qwen4Options().mode == "i8"  # the fast path is the default; bf16 = the slow reference path
    from spinf_serve.config import EngineConfig
    from spinf_serve.models.qwen4moe.model import build_model

    with pytest.raises(RuntimeError, match="not implemented"):
        build_model(EngineConfig(quant="bf16"), "/nonexistent", "cpu", Qwen4Options(mode="fp8"))
    with pytest.raises(RuntimeError, match="not available"):
        build_model(EngineConfig(quant="fp8"), "/nonexistent", "cpu", Qwen4Options())
