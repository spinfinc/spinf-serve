"""The text config of a Qwen4 MoE checkpoint (config.json `text_config`) and its quantization layout (`quantization_config`), read
without transformers: the installed transformers (5.16) has no Qwen4 classes, and the stack needs only these fields.

Reference: `modeling_qwen4_exp.py` / `configuration_qwen4_exp.py` of the Qwen4-Exp transformers port (Apache-2.0), read for the
semantics; the code here is our own."""

import json
import os
import re
from dataclasses import dataclass

MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")


def read_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json")) as f:
        return json.load(f)


def is_qwen4(model_dir: str) -> bool:
    """whether config.json names a Qwen4 MoE checkpoint (model_type qwen4_moe or qwen4_moe_text)"""
    try:
        return read_config(model_dir).get("model_type") in MODEL_TYPES
    except (OSError, ValueError):
        return False


@dataclass(frozen=True)
class Qwen4Config:
    """the text model's hyper-parameters; `layer_types` normalised to linear_attention / indexed_attention (the checkpoint may say
    full_attention for the indexed layers, as the reference config does)"""

    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    vocab_size: int
    rms_norm_eps: float
    eos_token_id: int
    # indexed (sparse) attention
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    partial_rotary_factor: float
    rope_theta: float
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    # Gated DeltaNet
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str  # the activation of the GDN output gate: sigmoid here (Qwen3.5: silu)
    # MoE
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    # hyper-connections
    hc_count: int
    hc_lowrank: int
    # per-layer n-gram embedding
    ple_layer_ids: tuple[int, ...]  # one-indexed, as the config: the PLE of id L sits in layer L - 1
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    seed: int
    split_ngram_parts: int
    ple_embedding_dtype: str  # "" = the model dtype (bf16 rows), float8_e4m3fn = fp8 shards with one global scale
    model_type: str = "qwen4_moe_text"

    @classmethod
    def from_dict(cls, cfg: dict) -> "Qwen4Config":
        t = cfg.get("text_config", cfg)
        rp = t.get("rope_parameters") or t.get("rope_scaling") or {}
        n = int(t["num_hidden_layers"])
        types = t.get("layer_types")
        if types is None:
            k = int(t.get("full_attention_interval", 4))
            types = ["linear_attention" if (i + 1) % k else "indexed_attention" for i in range(n)]
        types = tuple("indexed_attention" if x == "full_attention" else x for x in types)
        bad = sorted(set(types) - {"linear_attention", "indexed_attention"})
        if bad or len(types) != n:
            raise ValueError(f"qwen4: unsupported layer_types {bad or len(types)}")
        eos = t["eos_token_id"]
        eos = eos[0] if isinstance(eos, list) else eos
        ple = t.get("ple_layer_ids") or []
        return cls(
            model_type=t.get("model_type", cfg.get("model_type", "qwen4_moe_text")),
            hidden_size=int(t["hidden_size"]),
            num_hidden_layers=n,
            layer_types=types,
            vocab_size=int(t["vocab_size"]),
            rms_norm_eps=float(t.get("rms_norm_eps", 1e-6)),
            eos_token_id=int(eos),
            num_attention_heads=int(t["num_attention_heads"]),
            num_key_value_heads=int(t["num_key_value_heads"]),
            head_dim=int(t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))),
            rope_theta=float(rp.get("rope_theta", t.get("rope_theta", 10000.0))),
            indexer_n_heads=int(t["indexer_n_heads"]),
            indexer_kv_heads=int(t["indexer_kv_heads"]),
            indexer_head_dim=int(t["indexer_head_dim"]),
            indexer_budget=int(t["indexer_budget"]),
            indexer_compress_ratio=int(t["indexer_compress_ratio"]),
            linear_num_key_heads=int(t["linear_num_key_heads"]),
            linear_num_value_heads=int(t["linear_num_value_heads"]),
            linear_key_head_dim=int(t["linear_key_head_dim"]),
            linear_value_head_dim=int(t["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(t.get("linear_conv_kernel_dim", 4)),
            output_gate_type=t.get("output_gate_type") or t.get("hidden_act", "silu"),
            num_experts=int(t["num_experts"]),
            num_experts_per_tok=int(t["num_experts_per_tok"]),
            moe_intermediate_size=int(t["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(t["shared_expert_intermediate_size"]),
            norm_topk_prob=bool(t.get("norm_topk_prob", True)),
            hc_count=int(t.get("hc_count", 4)),
            hc_lowrank=int(t.get("hc_lowrank", 320)),
            ple_layer_ids=tuple(sorted(set(int(x) for x in ple))),
            ple_embed_dim=int(t.get("ple_embed_dim") or t["hidden_size"]),
            ple_conv_kernel_size=int(t.get("ple_conv_kernel_size", 4)),
            ngram_size=int(t.get("ngram_size", 3)),
            heads_per_ngram=int(t.get("heads_per_ngram", 8)),
            ngram_vocab_size_base=int(t.get("ngram_vocab_size_base", 20_000_000)),
            make_ngram_vocab_size_divisible_by=int(t.get("make_ngram_vocab_size_divisible_by", 128)),
            seed=int(t.get("seed", 1234)),
            split_ngram_parts=int(t.get("split_ngram_parts", 512)),
            ple_embedding_dtype=t.get("ple_embedding_dtype") or "",
        )

    @classmethod
    def from_dir(cls, model_dir: str) -> "Qwen4Config":
        return cls.from_dict(read_config(model_dir))

    @property
    def rotary_dim(self) -> int:
        """rope dims of the attention heads (and of the indexer heads: the same cos / sin tables)"""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def hc_hidden(self) -> int:
        """width of the residual: hc_count streams of hidden_size"""
        return self.hc_count * self.hidden_size

    @property
    def ple_layers(self) -> tuple[int, ...]:
        """zero-indexed layers that carry a PLE (ple_layer_ids are one-indexed)"""
        return tuple(x - 1 for x in self.ple_layer_ids)

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        return self.ple_embed_dim // self.ngram_heads

    @property
    def indexer_dense_limit(self) -> int:
        """with at most this many visible tokens the indexer selects every one of them (dense attention): budget / ratio complete
        blocks all fit the top-k, plus the incomplete tail of up to ratio - 1 tokens"""
        return self.indexer_budget + self.indexer_compress_ratio - 1


@dataclass(frozen=True)
class QuantLayout:
    """the GPTQ layout of the checkpoint: `bits` / `group` for the routed experts (the default rule), `dense_bits` / `dense_group`
    for the projections the `dynamic` rule overrides (GDN in_proj / out_proj, attention q k v o, the shared expert)"""

    bits: int
    group: int
    dense_bits: int
    dense_group: int
    dense_rule: str = ""  # the regex of the dynamic rule ("+:" prefix stripped)
    sym: bool = True
    desc_act: bool = False

    @classmethod
    def from_dict(cls, cfg: dict) -> "QuantLayout":
        qc = cfg.get("quantization_config") or {}
        if qc.get("quant_method") != "gptq" or qc.get("checkpoint_format", "gptq") != "gptq":
            raise RuntimeError(f"qwen4: expected a GPTQ checkpoint, got {qc.get('quant_method')!r}")
        if not qc.get("sym", False) or qc.get("desc_act", False):
            raise RuntimeError("qwen4: expected symmetric GPTQ without act-order")
        dyn = qc.get("dynamic") or {}
        dense = [(k, v) for k, v in dyn.items() if k.startswith("+:")]
        if len(dense) != 1:
            raise RuntimeError(f"qwen4: expected one positive dynamic rule for the dense projections, got {list(dyn)}")
        rule, over = dense[0]
        return cls(
            bits=int(qc["bits"]),
            group=int(qc["group_size"]),
            dense_bits=int(over.get("bits", qc["bits"])),
            dense_group=int(over.get("group_size", qc["group_size"])),
            dense_rule=rule[2:],
            sym=True,
            desc_act=False,
        )

    @classmethod
    def from_dir(cls, model_dir: str) -> "QuantLayout":
        return cls.from_dict(read_config(model_dir))

    def is_dense(self, module_path: str) -> bool:
        """whether the linear at module_path (layers.N.linear_attn.out_proj, ...) follows the dense rule"""
        return re.search(self.dense_rule, module_path) is not None if self.dense_rule else False

    def bits_group(self, module_path: str) -> tuple[int, int]:
        return (self.dense_bits, self.dense_group) if self.is_dense(module_path) else (self.bits, self.group)
