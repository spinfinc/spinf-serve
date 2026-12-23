"""The real Qwen4-35B-A3B checkpoint (int4 experts, int8 dense, fp8 PLE table), read on the CPU: layers 0, 1 and 3 and the PLE
table only. Needs SPINF_QWEN4_CHECKPOINT pointing at the checkpoint directory; skipped otherwise. Memory: one layer's stacked
experts (~400 MB) and memory-mapped rows of the table."""

import os

import numpy as np
import pytest

from spinf_serve.models.qwen4moe import ple
from spinf_serve.models.qwen4moe import weights as W
from spinf_serve.models.qwen4moe.weights import Checkpoint

CKPT = os.environ.get("SPINF_QWEN4_CHECKPOINT", "")
pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(CKPT, "config.json")), reason="no Qwen4 checkpoint (SPINF_QWEN4_CHECKPOINT)"
)
torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def ck():
    with Checkpoint(CKPT) as c:
        yield c


def plausible(w, name):
    """a dequantized weight: finite, not degenerate, in the range of a trained bf16 linear"""
    f = w.float()
    assert torch.isfinite(f).all(), name
    rms = f.pow(2).mean().sqrt().item()
    assert 1e-4 < rms < 1.0 and f.abs().max().item() < 8.0, (name, rms, f.abs().max().item())
    return rms


def test_config_and_layout(ck):
    c, q = ck.config, ck.layout
    assert (c.model_type, c.num_hidden_layers, c.hidden_size, c.hc_count, c.hc_lowrank) == ("qwen4_moe_text", 40, 2048, 4, 256)
    assert c.layer_types == (("linear_attention",) * 3 + ("indexed_attention",)) * 10
    assert (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.eos_token_id) == (256, 8, 512, 248044)
    assert (c.ple_layers, c.split_ngram_parts, c.ple_embedding_dtype, c.indexer_dense_limit, c.rotary_dim) == (
        (1,),
        128,
        "float8_e4m3fn",
        2051,
        64,
    )
    assert c.output_gate_type == "sigmoid"
    assert (q.bits, q.group, q.dense_bits, q.dense_group) == (4, 64, 8, 128)
    assert (
        q.is_dense("layers.0.linear_attn.in_proj_qkv")
        and q.is_dense("layers.3.self_attn.q_proj")
        and q.is_dense("layers.0.mlp.shared_expert.up_proj")
    )
    assert not q.is_dense("layers.0.mlp.experts.0.gate_proj") and not q.is_dense("layers.0.mlp.gate")
    assert len(ck.index) > 120_000 and "lm_head.weight" in ck.index and "model.language_model.norm.weight" not in ck.index
    assert "model.language_model.hyper_connection_mixer.hc_norm.weight" in ck.index


def test_layer_0_dense_int8(ck):
    for name, shape in (("in_proj_qkv", (8192, 2048)), ("in_proj_z", (4096, 2048)), ("out_proj", (2048, 4096))):
        w = ck.int8(f"layers.0.linear_attn.{name}")
        assert w.shape == shape and w.s.shape == (shape[0], shape[1] // 128) and w.q.dtype == torch.int8 and w.s.dtype == torch.float16
        assert w.q.min().item() >= -128 and w.q.max().item() <= 127  # symmetric about the stored zero 128; -128 does occur
        plausible(w.dequant(), name)
    for name, shape in (("gate_proj", (512, 2048)), ("up_proj", (512, 2048)), ("down_proj", (2048, 512))):
        w = ck.int8(f"layers.0.mlp.shared_expert.{name}")
        assert w.shape == shape and w.s.shape == (shape[0], shape[1] // 128)
        plausible(w.dequant(), "shared " + name)
    assert tuple(ck.tensor("layers.0.mlp.gate.weight").shape) == (256, 2048)
    assert tuple(ck.tensor("layers.0.mlp.shared_expert_gate.weight").shape) == (1, 2048)
    assert tuple(ck.tensor("layers.0.linear_attn.conv1d.weight").shape) == (8192, 1, 4)
    assert tuple(ck.tensor("layers.0.attn_hyper_connection.block_inject_weight.weight").shape) == (4, 8192)
    assert tuple(ck.tensor("layers.0.attn_hyper_connection.input_mix_weight_down.weight").shape) == (256, 8192)


def test_layer_0_experts(ck):
    for e in (0, 1, 255):
        g, u, d = ck.expert(0, e)
        assert g.shape == u.shape == (512, 2048) and d.shape == (2048, 512) and g.group == 64
        assert g.q.shape == (512, 1024) and g.s.shape == (512, 32) and d.q.shape == (2048, 256) and d.s.shape == (2048, 8)
        for w, n in ((g, "gate"), (u, "up"), (d, "down")):
            plausible(w.dequant(), f"expert {e} {n}")
    st = ck.stack_experts(0)
    assert st.gate_up_q.shape == (256, 1024, 1024) and st.gate_up_q.dtype == torch.uint8
    assert st.gate_up_s.shape == (256, 1024, 32) and st.gate_up_s.dtype == torch.float16
    assert st.down_q.shape == (256, 2048, 256) and st.down_s.shape == (256, 2048, 8)
    g, u, d = ck.expert(0, 1)
    sg, su, sd = st.expert(1)
    assert torch.equal(sg.q, g.q) and torch.equal(su.q, u.q) and torch.equal(sd.q, d.q) and torch.equal(su.s, u.s)
    assert torch.isfinite(st.gate_up_s.float()).all() and torch.isfinite(st.down_s.float()).all()
    assert st.gate_up_s.float().abs().max().item() < 1.0 and st.down_s.float().abs().max().item() < 1.0


def test_layer_3_attention_and_indexer(ck):
    for name, shape in (("q_proj", (8192, 2048)), ("k_proj", (512, 2048)), ("v_proj", (512, 2048)), ("o_proj", (2048, 4096))):
        w = ck.int8(f"layers.3.self_attn.{name}")
        assert w.shape == shape and w.s.shape == (shape[0], shape[1] // 128)
        plausible(w.dequant(), name)
    assert tuple(ck.tensor("layers.3.self_attn.indexer.index_qk_proj.weight").shape) == (640, 2048)  # 4 q heads + 1 k head x 128
    assert tuple(ck.tensor("layers.3.self_attn.indexer.k_layernorm.weight").shape) == (128,)
    assert tuple(ck.tensor("layers.3.self_attn.q_norm.weight").shape) == (256,)
    assert not any(n.startswith("layers.3.linear_attn") for n in ck.layer_names(3))


def test_layer_1_ple_constants_and_table(ck):
    c = ck.config
    h = ple.NGramHash.from_config(c, 0)
    mult, sizes, offs = ck.ple_params(1)
    assert mult.tolist() == h.multipliers.tolist(), (mult.tolist(), h.multipliers.tolist())
    assert sizes.tolist() == h.sizes.tolist() and offs.tolist() == h.offsets.tolist()
    assert ple.padded_rows(h.rows, c.make_ngram_vocab_size_divisible_by) == 160_003_584
    t = ck.ple_table(1)
    assert (t.rows, t.dim, t.rows_per_shard, t.dtype) == (160_003_584, 128, 1_250_028, "F8_E4M3")
    assert t.scale == 0.005126953125
    # rows against a direct read of the shard tensors
    from safetensors import safe_open

    S = t.rows_per_shard
    rng = np.random.default_rng(0)
    ids = np.concatenate([[0, 1, S - 1, S, S + 1, 127 * S, t.rows - 1], rng.integers(0, t.rows, 64)]).astype(np.int64)
    got = t.gather(ids, torch.float32)
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    for i, rid in enumerate(ids.tolist()):
        si, r = divmod(rid, S)
        name = f"{prefix}.shard_{si}.weight"
        with safe_open(os.path.join(CKPT, ck.index[name]), "pt", device="cpu") as f:
            row = f.get_slice(name)[r : r + 1].float()[0] * t.scale
        assert torch.equal(got[i], row), rid
    assert torch.isfinite(got).all() and got.abs().max().item() < 448 * t.scale + 1e-6
    assert torch.equal(t.gather(ids), got.to(torch.bfloat16))
    # the end-to-end gather of a token sequence: 16 rows per token, every id inside the table
    toks = rng.integers(0, c.vocab_size, 50).astype(np.int64)
    toks[10] = c.eos_token_id
    ng = h.ids(toks)
    assert ng.shape == (50, 16) and ng.max() < t.rows
    rows = t.gather(ng)
    assert rows.shape == (50, 16, 128) and rows.dtype == torch.bfloat16 and torch.isfinite(rows.float()).all()
    assert rows.float().abs().mean().item() > 0  # a looked-up row is not all zero
    conv = ck.tensor("layers.1.ple.conv1d.weight")
    assert tuple(conv.shape) == (8192, 1, 4) and tuple(ck.tensor("layers.1.ple.key_proj.weight").shape) == (8192, 2048)
    assert tuple(ck.tensor("layers.1.ple.value_proj.weight").shape) == (2048, 2048)
    assert not any(".ple." in n for n in ck.layer_names(0) + ck.layer_names(3))
    assert W.PLETable is type(t)
