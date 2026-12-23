"""models/qwen4moe: the family's detection and registration, the manifest, the options and the config parser (no weights)"""

import json

import pytest

from spinf_serve import manifests
from spinf_serve.config import EngineConfig
from spinf_serve.models import registry
from spinf_serve.models.qwen4moe.config import QuantLayout, Qwen4Config
from spinf_serve.models.qwen4moe.qwen4 import Qwen4MoeStack, Qwen4Options

# the text_config of Qwen4-35B-A3B (the fields the stack reads) and the GPTQ layout of our checkpoint
TEXT_CONFIG = {
    "model_type": "qwen4_moe_text",
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
    "vocab_size": 248320,
    "rms_norm_eps": 1e-6,
    "eos_token_id": 248044,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "hidden_act": "silu",
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "norm_topk_prob": True,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_layer_ids": [2],
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 10000000,
    "make_ngram_vocab_size_divisible_by": 512,
    "seed": 1234,
    "split_ngram_parts": 128,
    "ple_embedding_dtype": "float8_e4m3fn",
}
QUANT_CONFIG = {
    "quant_method": "gptq",
    "checkpoint_format": "gptq",
    "bits": 4,
    "group_size": 64,
    "sym": True,
    "desc_act": False,
    "dynamic": {
        r"+:.*\.(self_attn\.(q|k|v|o|qkv)_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_qkvz|out_proj)"
        r"|mlp\.shared_expert\.(gate|up|down|gate_up)_proj)$": {
            "bits": 8,
            "group_size": 128,
        }
    },
}


def config_dict() -> dict:
    return {"model_type": "qwen4_moe", "text_config": dict(TEXT_CONFIG), "quantization_config": json.loads(json.dumps(QUANT_CONFIG))}


def checkpoint(tmp_path, name: str, model_type: str) -> str:
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": model_type}))
    return str(d)


def test_the_family_is_detected_and_registered(tmp_path):
    assert registry.stacks()["qwen4moe"] is Qwen4MoeStack
    for mt in ("qwen4_moe", "qwen4_moe_text"):
        assert isinstance(registry.stack_for(checkpoint(tmp_path, mt, mt)), Qwen4MoeStack)
    assert isinstance(registry.stack_for(checkpoint(tmp_path, "m", "qwen4_moe"), "qwen4moe"), Qwen4MoeStack)
    assert not Qwen4MoeStack.detect(checkpoint(tmp_path, "q35", "qwen3_5"))
    assert not Qwen4MoeStack.detect(str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="not a qwen4moe checkpoint"):
        registry.stack_for(checkpoint(tmp_path, "g", "gemma4"), "qwen4moe")
    s = Qwen4MoeStack()
    assert (s.hybrid, s.image_scheme, s.bidirectional_images, s.family) == (True, "qwen", False, "qwen4moe")
    with pytest.raises(RuntimeError, match="not available"):  # build refuses a quant other than bf16 before reading anything
        s.build(EngineConfig(quant="fp8"), str(tmp_path / "m"), "cpu")


def test_the_manifest_is_in_the_catalog():
    m = manifests.resolve("spinf/qwen4-35b-a3b-int4")
    assert (m.family, m.status, m.capabilities, m.head) == ("qwen4moe", "available", ["score", "extract", "generate"], "lm_head")
    assert m.source.format == "gptq-int4-g64-int8-g128" and m.source.repo == m.id
    assert m.source.revision == "268824cfecdd84bfd135a688c7649137343378ed"
    assert (m.limits.token_budget, m.limits.max_tokens, m.media) == (8192, 8192, [])
    cfg = EngineConfig.from_manifest("spinf/qwen4-35b-a3b-int4")
    assert (cfg.token_budget, cfg.model_id, cfg.quant) == (8192, "spinf/qwen4-35b-a3b-int4", "")
    assert set(m.quant.allowed) <= set(__import__("spinf_serve.config", fromlist=["QUANTS"]).QUANTS)


def test_options_parse():
    o = Qwen4Options.parse("")
    assert o == Qwen4Options() and (o.mode, o.ple_resident, o.gdn_path, o.gdn_short, o.fuse) == ("i8", True, "indexed", 64, True)
    o = Qwen4Options.parse("mode=bf16, ple_resident=0, gdn_short=32, compact=false, fuse=0")
    assert (o.mode, o.ple_resident, o.gdn_short, o.compact, o.fuse) == ("bf16", False, 32, False, False)
    with pytest.raises(ValueError, match="unknown Qwen4 option"):
        Qwen4Options.parse("fused=1")
    assert Qwen4MoeStack(Qwen4Options(mode="bf16")).options.mode == "bf16"


def test_config_parses_the_checkpoint_fields(tmp_path):
    c = Qwen4Config.from_dict(config_dict())
    assert (c.hidden_size, c.num_hidden_layers, c.hc_count, c.hc_lowrank, c.hc_hidden) == (2048, 40, 4, 256, 8192)
    assert c.layer_types[:4] == ("linear_attention",) * 3 + ("indexed_attention",) and c.layer_types.count("indexed_attention") == 10
    assert (c.rotary_dim, c.rope_theta, c.eos_token_id, c.output_gate_type) == (64, 1e7, 248044, "sigmoid")
    assert (c.ple_layer_ids, c.ple_layers, c.ngram_heads, c.ple_head_dim) == ((2,), (1,), 16, 128)
    assert c.indexer_dense_limit == 2051 and c.ple_embedding_dtype == "float8_e4m3fn"
    assert (c.num_experts, c.num_experts_per_tok, c.moe_intermediate_size, c.shared_expert_intermediate_size) == (256, 8, 512, 512)
    # from a directory, and the layer_types default when the config omits them
    d = tmp_path / "ck"
    d.mkdir()
    cd = config_dict()
    del cd["text_config"]["layer_types"]
    cd["text_config"]["full_attention_interval"] = 4
    (d / "config.json").write_text(json.dumps(cd))
    assert Qwen4Config.from_dir(str(d)).layer_types == c.layer_types
    with pytest.raises(ValueError, match="layer_types"):
        Qwen4Config.from_dict({**config_dict(), "text_config": {**TEXT_CONFIG, "layer_types": ["sliding"] * 40}})


def test_quant_layout_reads_the_dynamic_rule():
    q = QuantLayout.from_dict(config_dict())
    assert (q.bits, q.group, q.dense_bits, q.dense_group) == (4, 64, 8, 128)
    for m in (
        "layers.0.linear_attn.in_proj_qkv",
        "layers.0.linear_attn.out_proj",
        "layers.3.self_attn.q_proj",
        "layers.3.self_attn.o_proj",
    ):
        assert q.is_dense(m) and q.bits_group(m) == (8, 128), m
    assert q.is_dense("layers.5.mlp.shared_expert.down_proj")
    assert not q.is_dense("layers.5.mlp.experts.17.down_proj") and q.bits_group("layers.5.mlp.experts.17.gate_proj") == (4, 64)
    with pytest.raises(RuntimeError, match="symmetric"):
        QuantLayout.from_dict({"quantization_config": {**QUANT_CONFIG, "sym": False}})
    with pytest.raises(RuntimeError, match="GPTQ"):
        QuantLayout.from_dict({"quantization_config": {"quant_method": "awq"}})
    with pytest.raises(RuntimeError, match="dynamic rule"):
        QuantLayout.from_dict({"quantization_config": {**QUANT_CONFIG, "dynamic": {}}})
