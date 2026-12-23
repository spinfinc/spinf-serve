"""models/qwen4moe/ple.py: the n-gram hashing against a literal transcription of the reference (Qwen4ExpTextNGramEmbedding:
`_shift_right_ignore_eos`, the XOR of multiplied shifted ids, mod the head primes), the derived constants, the path form of the
context and the conv taps, and the PLE layer math against a transcription of Qwen4ExpTextPLELayer with random weights"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from spinf_serve.models.qwen4moe import ple

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

EOS = 248044
CFG = SimpleNamespace(
    vocab_size=248320, ngram_size=3, heads_per_ngram=8, ngram_heads=16, ngram_vocab_size_base=10_000_000, seed=1234, eos_token_id=EOS
)


def ref_shift(token_ids, shift, eos):
    if shift == 0:
        return token_ids
    B, L = token_ids.shape
    positions = torch.arange(L, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat([eos_positions.new_full((B, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
    segment_start = previous_eos + 1
    position_in_segment = positions.unsqueeze(0) - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(B, -1)
    shifted = token_ids.gather(dim=1, index=gather_positions)
    valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos))


def ref_ids(input_ids, multipliers, sizes, offsets, eos, ngram_size=3, heads_per_ngram=8):
    """the reference forward without a cache: the context starts as ngram_size - 1 EOS tokens"""
    B, L = input_ids.shape
    history = torch.cat([input_ids.new_full((B, ngram_size - 1), eos), input_ids], dim=-1)
    shifted = [ref_shift(history, s, eos) for s in range(ngram_size)]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start, end = (ngram - 2) * heads_per_ngram, (ngram - 1) * heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[position] * multipliers[position])
        ids = torch.remainder(mixed.unsqueeze(-1), sizes[start:end].view(1, 1, -1))
        blocks.append(ids + offsets[start:end].view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -L:]


def test_derived_constants():
    m = ple.layer_multipliers(248320, 3, 0, 1234)
    assert len(m) == 3 and all(x % 2 == 1 for x in m) and all(0 < x < (1 << 63) // 248320 for x in m)
    assert m != ple.layer_multipliers(248320, 3, 1, 1234) and m != ple.layer_multipliers(248320, 3, 0, 1235)
    assert ple.splitmix64(0) == 0xE220A8397B1DCDAF  # the splitmix64 reference value of state 0
    sizes = ple.head_vocab_sizes(10_000_000, 16, 0)
    assert len(sizes) == 16 and sizes[0] == 10_000_019 and sizes == sorted(sizes) and all(ple.is_prime(p) for p in sizes)
    assert ple.head_vocab_sizes(10_000_000, 16, 1)[0] == ple.primes_after(9_999_999, 17)[16]  # the next PLE layer continues
    h = ple.NGramHash.from_config(CFG)
    assert h.heads == 16 and h.offsets[0] == 0 and (h.offsets[1:] == np.cumsum(h.sizes)[:-1]).all()
    assert 160_000_000 < h.rows < 160_003_584 and ple.padded_rows(h.rows, 512) == 160_003_584  # the shards' 128 x 1,250,028 rows


def test_ngram_ids_match_the_reference_on_sequences_with_eos():
    h = ple.NGramHash.from_config(CFG)
    rng = np.random.default_rng(0)
    for trial in range(20):
        L = int(rng.integers(1, 40))
        toks = rng.integers(0, 248320, L).astype(np.int64)
        if trial % 2:
            toks[rng.random(L) < 0.15] = EOS
        if trial == 3:
            toks[:2] = EOS  # EOS at the start and in a row
        if trial == 4:
            toks[-1] = EOS
        if trial == 5:
            toks[:] = 248319  # the largest id: the multiply wraps around int64
        got = h.ids(toks)
        ref = ref_ids(
            torch.from_numpy(toks)[None],
            torch.from_numpy(h.multipliers),
            torch.from_numpy(h.sizes),
            torch.from_numpy(h.offsets),
            EOS,
        )[0]
        assert got.shape == (L, 16) and torch.equal(torch.from_numpy(got), ref), trial
        assert (got >= 0).all() and (got < h.rows).all()


def test_ngram_context_resets_at_eos():
    h = ple.NGramHash.from_config(CFG)
    toks = np.array([10, 11, EOS, 12, 13, 14], dtype=np.int64)
    ctx = h.context(toks)
    assert ctx[0].tolist() == toks.tolist()
    assert ctx[1].tolist() == [EOS, 10, 11, EOS, 12, 13]  # the bigram of the token after EOS is (EOS, 12)
    assert ctx[2].tolist() == [EOS, EOS, 10, EOS, EOS, 12]  # the trigram does not reach behind the EOS: 13 sees (EOS, 12, 13)


def test_path_context_equals_the_sequence_along_each_branch():
    """a packed tree: prefix 0 1 2, branch A = 3 4 (after 2), branch B = 5 6 (after 2): each branch hashes as prefix + branch"""
    h = ple.NGramHash.from_config(CFG)
    rng = np.random.default_rng(1)
    toks = rng.integers(0, 248320, 7).astype(np.int64)
    toks[1] = EOS  # a reset inside the shared prefix
    prev = np.array([-1, 0, 1, 2, 3, 2, 5], dtype=np.int64)
    ids = h.ids(toks, prev)
    for branch in ([3, 4], [5, 6]):
        seq = np.concatenate([toks[:3], toks[branch]])
        flat = h.ids(seq)
        assert (ids[:3] == flat[:3]).all() and (ids[branch] == flat[3:]).all()
    taps = ple.conv_taps(prev, kernel=4, dilation=3)
    assert taps[6].tolist() == [-1, -1, 1, 6]  # tap 3 = itself, tap 2 = 3 steps back along the path 6 -> 5 -> 2 -> 1; 6 steps: none
    assert taps[4].tolist() == [-1, -1, 1, 4] and taps[0].tolist() == [-1, -1, -1, 0]
    flat_taps = ple.conv_taps(np.arange(-1, 11), 4, 3)
    assert flat_taps[10].tolist() == [1, 4, 7, 10] and flat_taps[8].tolist() == [-1, 2, 5, 8]  # taps -9, -6, -3, 0


class RefRMSNorm(torch.nn.Module):
    def __init__(self, dim, group_size=None, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(dim) * 0.1)
        self.group_size, self.eps = group_size, eps

    def forward(self, x):
        xf = x.float()
        g = xf.reshape(*xf.shape[:-1], -1, self.group_size) if self.group_size else xf
        g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + self.eps)
        out = g.flatten(-2) if self.group_size else g
        return (out * (1.0 + self.weight.float())).type_as(x)


class RefPLELayer(torch.nn.Module):
    """Qwen4ExpTextPLELayer without the cache, the embeddings given"""

    def __init__(self, H, S, D, K, dil, eps=1e-6):
        super().__init__()
        self.H, self.S = H, S
        self.key_proj = torch.nn.Linear(D, S * H, bias=False)
        self.value_proj = torch.nn.Linear(D, H, bias=False)
        self.norm_key, self.norm_query, self.norm_conv = (RefRMSNorm(S * H, H, eps) for _ in range(3))
        self.conv1d = torch.nn.Conv1d(S * H, S * H, K, groups=S * H, dilation=dil, bias=False)
        self.pad = (K - 1) * dil

    def forward(self, hidden_states, embeddings):
        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.S, self.H))
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.S, self.H))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        x = F.pad(gated_value_normed.transpose(1, 2), (self.pad, 0))
        conv = F.silu(self.conv1d(x)).transpose(1, 2)
        return gated_value + conv


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ple_layer_matches_the_reference(dtype):
    torch.manual_seed(0)
    H, S, D, K, dil, T = 16, 4, 24, 4, 3, 13
    ref = RefPLELayer(H, S, D, K, dil).to(dtype)
    x = torch.randn(1, T, S * H).to(dtype)
    emb = torch.randn(1, T, D).to(dtype)
    with torch.no_grad():
        want = ref(x, emb)[0]
        w = {
            "key_proj": ref.key_proj.weight,
            "value_proj": ref.value_proj.weight,
            "norm_key": ref.norm_key.weight,
            "norm_query": ref.norm_query.weight,
            "norm_conv": ref.norm_conv.weight,
            "conv1d": ref.conv1d.weight[:, 0, :],
        }
        got = ple.ple_forward(x[0], emb[0], w, ple.conv_taps(np.arange(-1, T - 1), K, dil), H, 1e-6)
    assert got.dtype == dtype and got.shape == (T, S * H)
    tol = 1e-5 if dtype == torch.float32 else 3e-2  # bf16: the conv accumulates in fp32 here, in bf16 in the reference
    assert (got.float() - want.float()).abs().max() <= tol * want.float().abs().max().clamp(min=1)
