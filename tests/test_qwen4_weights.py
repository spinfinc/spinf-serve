"""models/qwen4moe/weights.py: the GPTQ int4 / int8 unpacking against a literal packing, the engine's nibble layout, the stacked
experts and the memory-mapped PLE table, on a synthetic checkpoint written with the checkpoint's layout (the real one is
tests/test_qwen4_checkpoint.py)"""

import json
import os

import numpy as np
import pytest

from spinf_serve.models.qwen4moe import weights as W
from spinf_serve.models.qwen4moe.weights import Checkpoint, PLETable

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402
from test_qwen4_stack import config_dict  # noqa: E402


def pack_gptq_ref(q, bits: int):
    """the GPTQ v1 packing written out: q [out, in] ints -> qweight int32 [in / p, out], input r p + j in bits [bits j, bits (j + 1))"""
    p = 32 // bits
    out, inp = q.shape
    words = np.zeros((inp // p, out), dtype=np.int64)
    qn = q.numpy().astype(np.int64)
    for j in range(p):
        words |= qn[:, j::p].T << (bits * j)
    words = np.where(words >= 1 << 31, words - (1 << 32), words)
    return torch.from_numpy(words.astype(np.int32))


def qzeros_word(bits: int) -> int:
    z = (1 << (bits - 1)) - 1
    w = sum(z << (bits * i) for i in range(32 // bits))
    return w - (1 << 32) if w >= 1 << 31 else w


def gptq_tensors(w_bf16, bits: int, group: int):
    """quantize a [out, in] weight the GPTQ-symmetric way (round to nearest, group absmax scales) -> (qweight, scales, qzeros, g_idx, q)"""
    out, inp = w_bf16.shape
    wf = w_bf16.float().view(out, inp // group, group)
    s = (wf.abs().amax(-1, keepdim=True) / ((1 << (bits - 1)) - 1)).clamp(min=1e-8)
    q = (torch.round(wf / s) + (1 << (bits - 1))).clamp(0, (1 << bits) - 1).to(torch.int32).view(out, inp)
    scales = s.squeeze(-1).t().contiguous().to(torch.float16)  # [in/G, out]
    qzeros = torch.full((inp // group, out // (32 // bits)), qzeros_word(bits), dtype=torch.int32)
    g_idx = torch.arange(inp, dtype=torch.int32) // group
    return pack_gptq_ref(q, bits), scales, qzeros, g_idx, q


@pytest.mark.parametrize("bits", [4, 8])
def test_unpack_is_the_inverse_of_the_gptq_packing(bits):
    torch.manual_seed(bits)
    q = torch.randint(0, 1 << bits, (24, 64), dtype=torch.int32)
    qw = pack_gptq_ref(q, bits)
    assert qw.shape == (64 // (32 // bits), 24) and qw.dtype == torch.int32
    assert torch.equal(W.unpack_gptq(qw, bits), q)
    # the reference unpack as the GPTQ kernels write it: shift and mask per packed slot
    sh = torch.arange(0, 32, bits, dtype=torch.int32)
    ref = ((qw[:, None, :] >> sh[None, :, None]) & ((1 << bits) - 1)).reshape(-1, 24).t()
    assert torch.equal(ref, q)


def test_zero_point_and_group_index_checks():
    W.check_qzeros(torch.full((3, 5), 0x77777777, dtype=torch.int32), 4)
    W.check_qzeros(torch.full((3, 5), 0x7F7F7F7F, dtype=torch.int32), 8)
    with pytest.raises(RuntimeError, match="qzeros"):
        W.check_qzeros(torch.full((3, 5), 0x77777777, dtype=torch.int32), 8)
    with pytest.raises(RuntimeError, match="qzeros"):
        W.check_qzeros(torch.full((3, 5), 0x88888888 - (1 << 32), dtype=torch.int32), 4)  # asymmetric zeros
    W.check_g_idx(torch.arange(256, dtype=torch.int32) // 64, 64)
    with pytest.raises(RuntimeError, match="act-order"):
        W.check_g_idx(torch.randperm(256).to(torch.int32) // 64, 64)


@pytest.mark.parametrize("bits,group", [(4, 64), (8, 128)])
def test_dequant_matches_the_symmetric_formula(bits, group):
    torch.manual_seed(1)
    w = (torch.randn(32, 2 * group) * 0.05).to(torch.bfloat16)
    qw, scales, qzeros, g_idx, q = gptq_tensors(w, bits, group)
    d = W.dequant(W.unpack_gptq(qw, bits), scales, bits, group)
    ref = ((q.float() - (1 << (bits - 1))).view(32, -1, group) * scales.t().float()[:, :, None]).view(32, -1).to(torch.bfloat16)
    assert d.dtype == torch.bfloat16 and torch.equal(d, ref)
    assert (d.float() - w.float()).abs().max() <= scales.float().max() * 0.5 + 1e-3  # a quantizer's half step


def test_nibble_layout_is_the_engines():
    torch.manual_seed(2)
    q = torch.randint(0, 16, (8, 32), dtype=torch.int32)
    u = W.pack_nibbles(q)
    assert u.dtype == torch.uint8 and u.shape == (8, 16)
    assert torch.equal(u[:, 0].to(torch.int32), q[:, 0] | (q[:, 1] << 4))  # the even input in the low nibble, as qwen35 Int4Linear
    assert torch.equal(W.unpack_nibbles(u), q)
    s = torch.rand(8, 1).to(torch.float16)
    i4 = W.Int4Weight(u, s, 32)
    assert i4.shape == (8, 32) and torch.equal(i4.dequant(), W.dequant(q, s.t().contiguous(), 4, 32))


def write_checkpoint(d, E=3, H=32, I=16, parts=4, rows=10, dim=8, kernel=4):
    """a one-layer checkpoint in the real layout: E routed experts int4 g8, dense int8 g16 linears, the PLE constants and fp8 shards"""
    torch.manual_seed(3)
    cd = config_dict()
    t = cd["text_config"]
    t.update(
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        hidden_size=H,
        num_experts=E,
        moe_intermediate_size=I,
        shared_expert_intermediate_size=I,
        split_ngram_parts=parts,
        ple_layer_ids=[1],
    )
    cd["quantization_config"]["group_size"] = 8
    cd["quantization_config"]["dynamic"] = {next(iter(cd["quantization_config"]["dynamic"])): {"bits": 8, "group_size": 16}}
    os.makedirs(d)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cd, f)
    P = "model.language_model.layers.0."
    main, ngram, truth = {}, {}, {}
    for e in range(E):
        for proj, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            w = (torch.randn(*shape) * 0.1).to(torch.bfloat16)
            qw, sc, qz, gi, q = gptq_tensors(w, 4, 8)
            m = f"{P}mlp.experts.{e}.{proj}"
            main.update({f"{m}.qweight": qw, f"{m}.scales": sc, f"{m}.qzeros": qz, f"{m}.g_idx": gi})
            truth[m] = (q, sc)
    for proj, shape in (("linear_attn.in_proj_qkv", (3 * H, H)), ("mlp.shared_expert.down_proj", (H, I))):
        w = (torch.randn(*shape) * 0.1).to(torch.bfloat16)
        qw, sc, qz, gi, q = gptq_tensors(w, 8, 16)
        m = P + proj
        main.update({f"{m}.qweight": qw, f"{m}.scales": sc, f"{m}.qzeros": qz, f"{m}.g_idx": gi})
        truth[m] = (q, sc)
    ple = f"{P}ple.ple_embedding."
    main[ple + "layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
    main[ple + "ngram_heads_vocab_sizes"] = torch.full((16,), 11, dtype=torch.int64)
    main[ple + "ngram_heads_offsets"] = torch.arange(16, dtype=torch.int64) * 11
    scale = 0.005126953125
    main[ple + "ngram_embedding.weight_scale"] = torch.tensor(scale, dtype=torch.float32)
    table = (torch.randn(rows, dim) * 64).to(torch.float8_e4m3fn)
    S = -(-rows // parts)
    for i in range(parts):
        ngram[f"{ple}ngram_embedding.shard_{i}.weight"] = table[i * S : (i + 1) * S].contiguous()
    save_file(main, os.path.join(d, "model-00001-of-00002.safetensors"))
    save_file(ngram, os.path.join(d, "model-ngram-fp8-00001-of-00001.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in main} | {k: "model-ngram-fp8-00001-of-00001.safetensors" for k in ngram}
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": wm}, f)
    return truth, table, scale


def test_checkpoint_reads_experts_dense_and_ple(tmp_path):
    d = str(tmp_path / "ck")
    truth, table, scale = write_checkpoint(d)
    with Checkpoint(d) as ck:
        assert (ck.layout.bits, ck.layout.group, ck.layout.dense_bits, ck.layout.dense_group) == (4, 8, 8, 16)
        assert len(ck.layer_names(0)) == 3 * 3 * 4 + 2 * 4 + 4 + 4  # experts, dense, PLE constants + scale, shards
        g, u, dn = ck.expert(0, 1)
        assert g.shape == (16, 32) and dn.shape == (32, 16) and g.q.dtype == torch.uint8 and g.s.dtype == torch.float16
        q, sc = truth["model.language_model.layers.0.mlp.experts.1.gate_proj"]
        assert torch.equal(W.unpack_nibbles(g.q), q) and torch.equal(g.s, sc.t()) and torch.equal(g.dequant(), W.dequant(q, sc, 4, 8))
        st = ck.stack_experts(0)
        assert st.gate_up_q.shape == (3, 32, 16) and st.gate_up_s.shape == (3, 32, 4) and st.gate_up_q.dtype == torch.uint8
        assert st.down_q.shape == (3, 32, 8) and st.down_s.shape == (3, 32, 2) and st.down_s.dtype == torch.float16
        sg, su, sd = st.expert(1)
        assert torch.equal(sg.q, g.q) and torch.equal(su.q, u.q) and torch.equal(sd.q, dn.q) and torch.equal(sd.s, dn.s)
        i8 = ck.int8("layers.0.linear_attn.in_proj_qkv")
        q, sc = truth["model.language_model.layers.0.linear_attn.in_proj_qkv"]
        assert i8.shape == (96, 32) and i8.q.dtype == torch.int8 and torch.equal(i8.q.to(torch.int32) + 128, q)
        assert torch.equal(i8.dequant(), W.dequant(q, sc, 8, 16))
        with pytest.raises(RuntimeError, match="not int4"):
            ck.int4("layers.0.linear_attn.in_proj_qkv")
        with pytest.raises(RuntimeError, match="not int8"):
            ck.int8("layers.0.mlp.experts.0.up_proj")
        mult, sizes, offs = ck.ple_params(0)
        assert mult.tolist() == [3, 5, 7] and sizes.shape == (16,) and offs[-1] == 165
        pt = ck.ple_table(0)
        assert (pt.rows, pt.dim, pt.rows_per_shard, pt.dtype, pt.scale) == (10, 8, 3, "F8_E4M3", scale)
        assert [s[2] for s in pt.shards] == [3, 3, 3, 1]
        ids = np.array([0, 9, 3, 2, 5, 9, 0], dtype=np.int64)
        got = pt.gather(ids, torch.float32)
        assert torch.equal(got, table[torch.from_numpy(ids)].float() * scale)
        assert torch.equal(pt.gather(torch.from_numpy(ids)), (table[torch.from_numpy(ids)].float() * scale).to(torch.bfloat16))
        assert pt.gather(ids.reshape(7, 1), torch.float32).shape == (7, 1, 8)
        assert pt.gather(np.zeros(0, dtype=np.int64)).shape == (0, 8)
        with pytest.raises(IndexError):
            pt.gather(np.array([10]))
        assert len(pt._maps) == 1  # one memory map per shard file, opened on first use
        # the resident copy: the same rows from host memory, no memory map left open
        rt = ck.ple_table(0, resident=True)
        assert rt.resident and not rt._maps and [a.shape for a in rt._resident.values()] == [(3, 8), (3, 8), (3, 8), (1, 8)]
        assert np.array_equal(rt.raw_rows(ids), pt.raw_rows(ids)) and torch.equal(rt.gather(ids, torch.float32), got)
        assert not pt.resident
        pt.load_resident()
        assert pt.resident and not pt._maps and torch.equal(pt.gather(ids, torch.float32), got)


def test_ple_table_rejects_a_missing_shard_or_scale(tmp_path):
    d = str(tmp_path / "ck")
    write_checkpoint(d)
    idx = W.weight_index(d)
    prefix = "layers.0.ple.ple_embedding.ngram_embedding"
    with pytest.raises(RuntimeError, match="shard"):
        PLETable(d, idx, prefix, 5)
    noscale = {k: v for k, v in idx.items() if not k.endswith("weight_scale")}
    with pytest.raises(RuntimeError, match="global"):
        PLETable(d, noscale, prefix, 4)
