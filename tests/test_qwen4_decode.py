"""models/qwen4moe/qwen4_decode.py without a GPU: the attention stream's layout and its memory accounting, the mask_mod over the
layout's tables, and qwen4.path_back. The decoding itself against the scoring pass is tests/test_qwen4_decode_gpu.py"""

from types import SimpleNamespace

import numpy as np
import pytest

from spinf_serve import decode
from spinf_serve import extract as ex
from spinf_serve.models.qwen4moe import qwen4_decode as qd
from spinf_serve.models.qwen4moe.qwen4 import path_back
from spinf_serve.packer import BLOCK

torch = pytest.importorskip("torch")


def fake_model(n_layers=8, limit=2051):
    """the shapes qwen4_decode reads: 3 recurrent layers then an attention layer, the PLE at layer 1"""
    la = SimpleNamespace(hk=16, hv=32, dk=128, dv=128, conv_dim=8192)
    at = SimpleNamespace(hkv=2, d=256, h=16, id=128, ratio=4)
    layers = [
        SimpleNamespace(mixer=at, kind="indexed_attention") if i % 4 == 3 else SimpleNamespace(mixer=la, kind="linear_attention")
        for i in range(n_layers)
    ]
    tc = SimpleNamespace(hc_count=4, hidden_size=2048, ple_conv_kernel_size=4, ngram_size=3, indexer_dense_limit=limit)
    return SimpleNamespace(layers=layers, tc=tc, ple_layer=1)


def prompt(T, max_tokens=8):
    return (ex.ExtractPrompt(key="k", ids=[1] * T, kind="text", stop="\n", max_tokens=max_tokens), {}, T, None)


def group(P, Ts):
    return decode.Group(prefix_kv={}, P=P, prompts=[prompt(T) for T in Ts])


def test_gdn_and_attention_layers_follow_the_mixers():
    m = fake_model()
    assert qd._gdn_layers(m) == [0, 1, 2, 4, 5, 6]
    assert qd._attn_layers(m) == [3, 7]


def test_stream_layout_prefix_blocks_then_block_aligned_regions():
    m = fake_model()
    groups = [group(300, [10, 4]), group(130, [7])]
    S = 9
    N, n, rlen, off, roff = qd._stream(m, groups, S)
    assert n == 2 * 2 * ex.BEAM  # G x J x BEAM slots, the second group padded to two prompts
    # tails: 300 - 256 = 44 and 130 - 128 = 2 -> 44 + 10 + 9 = 63 rows per region -> one block
    assert rlen == BLOCK
    assert list(off) == [0, 2 * BLOCK]  # the groups' full prefix blocks: 2 then 1
    assert roff[0] == 3 * BLOCK and all(np.diff(roff) == rlen)
    assert 3 * BLOCK + n * rlen == N
    # a longer template or more tokens -> two blocks per region
    _, _, rlen2, _, _ = qd._stream(m, [group(300, [100])], 9)
    assert rlen2 == 2 * BLOCK


def test_stream_bytes_count_the_indexer_only_past_the_limit():
    m = fake_model(limit=2051)
    short = [group(300, [10])]
    N, n, *_ = qd._stream(m, short, 9)
    base = qd._stream_bytes(m, N, n)
    assert qd._stream_bytes(m, N, n, short, 9) == base  # 300 + 10 + 9 < 2051: no selection buffers
    assert not qd._sparse_possible(m, short, 9)
    long = [group(2040, [10])]
    assert qd._sparse_possible(m, long, 9)  # 2040 + 10 + 9 = 2059 > 2051
    N, n, *_ = qd._stream(m, long, 9)
    assert qd._stream_bytes(m, N, n, long, 9) > qd._stream_bytes(m, N, n)
    # K and V per attention layer over the stream, in bf16
    assert base >= 2 * 2 * 2 * 256 * 2 * N


def test_chunk_extra_bytes_grow_with_the_groups_and_cover_each_group():
    m = fake_model()
    g1, g2 = group(300, [10, 4]), group(130, [7])
    one = qd.chunk_extra_bytes(m, [g1])
    both = qd.chunk_extra_bytes(m, [g1, g2])
    assert both > one
    # a group alone costs at least its own estimate (the chunk pads every group to the largest shapes)
    assert one >= qd.group_extra_bytes(m, g1, 9)
    assert qd.chunk_extra_bytes(m, [g2]) >= qd.group_extra_bytes(m, g2, 9)


def test_mask_mod_reads_the_layout_tables():
    """a query of slot s sees its group's prefix positions and its own region up to its token, filtered by the selection when the
    slot is not dense"""
    m = SimpleNamespace()
    buf, mod = qd.mask_buffers(m, N=4 * BLOCK, n=3, device="cpu")
    assert buf["N"] == 8192 and buf["n"] == 64  # grown in steps; a second call for less reuses the allocation
    assert qd.mask_buffers(m, N=BLOCK, n=1, device="cpu")[0] is buf
    kgrp, kslot, qgrp, kq, dense, table, qslot = (buf[k] for k in ("kgrp", "kslot", "qgrp", "kq", "dense", "table", "qslot"))
    # layout: positions [0, 128) group 0's prefix, [128, 256) slot 0's region, [256, 384) slot 1's region (slot 1 in group 1,
    # which has no full prefix block)
    kgrp[:BLOCK] = 0
    kslot[BLOCK : 2 * BLOCK] = 0
    kslot[2 * BLOCK : 3 * BLOCK] = 1
    qgrp[0], qgrp[1] = 0, 1
    kq[0], kq[1] = BLOCK + 5, 2 * BLOCK + 2
    qslot[0], qslot[1] = 0, 1
    q = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    k = torch.tensor([7, BLOCK + 5, BLOCK + 6, 2 * BLOCK, 7, 2 * BLOCK + 2, 2 * BLOCK + 3])
    got = mod(0, 0, q, k).tolist()
    assert got == [True, True, False, False, False, True, False]
    # a selection row filters the same keys
    dense[0] = False
    table[0, 7] = True
    assert mod(0, 0, q[:3], k[:3]).tolist() == [True, False, False]


def test_path_back_walks_prev_and_pads_the_short_path():
    prev = np.array([-1, 0, 1, -1, 3, 2], np.int64)  # two paths: 0 -> 1 -> 2 -> 5 and 3 -> 4
    assert path_back(prev, 5, 3).tolist() == [1, 2, 5]
    assert path_back(prev, 5, 6).tolist() == [-1, -1, 0, 1, 2, 5]
    assert path_back(prev, 4, 3).tolist() == [-1, 3, 4]
