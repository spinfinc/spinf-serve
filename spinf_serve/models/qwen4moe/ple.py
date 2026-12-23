"""The per-layer n-gram embedding (PLE): each token looks up 16 rows of a hashed n-gram table (bigram and trigram, 8 heads each,
128 wide) and the concatenation [T, 2048] gates a value into every residual stream, followed by a dilated depthwise conv.

Hashing (Qwen4ExpTextNGramEmbedding): the token and its ngram_size - 1 predecessors along its path, each multiplied by a per-position
int64 multiplier (wrapping), XOR-ed, taken mod a prime per head, plus the head's row offset. A predecessor behind an EOS (the
context resets: `_shift_right_ignore_eos`) and a missing one (the path is shorter) read as EOS. The multipliers derive from the
config seed through splitmix64; the head primes are the consecutive primes after ngram_vocab_size_base - 1; the table is padded
to a multiple of make_ngram_vocab_size_divisible_by rows. The checkpoint also stores these constants (layer_multipliers,
ngram_heads_vocab_sizes, ngram_heads_offsets): the loader checks them against the derivation.

The layer (Qwen4ExpTextPLELayer), per token, with the residual x [T, S H] and the n-gram rows e [T, D]:
    key   = norm_key(key_proj(e))     [T, S, H]      value = value_proj(e)  [T, H]
    query = norm_query(x)             [T, S, H]
    gate  = sum_h key x query / sqrt(H)          [T, S]     signed square root: sign(g) sqrt(max(|g|, 1e-6))
    v     = sigmoid(gate) x value                [T, S, H]
    out   = v + silu(conv(norm_conv(v)))         depthwise conv, kernel K, dilation ngram_size, causal along the path
    x    += out
Reference: modeling_qwen4_exp.py (Apache-2.0); the code here is our own."""

import math
from dataclasses import dataclass

import numpy as np

from spinf_serve.models.qwen4moe.hc import group_rms_norm

MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
LAYER_PRIME = 10007


def splitmix64(v: int) -> int:
    v = (v + SPLITMIX_GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * SPLITMIX_M1) & MASK64
    v = ((v ^ (v >> 27)) * SPLITMIX_M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def layer_multipliers(vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    """the odd int64 multiplier of each n-gram position: 2 (splitmix64(seed') mod half) + 1 with half = (2^63 - 1) // vocab // 2"""
    half = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    base = seed + LAYER_PRIME * ple_layer_index
    return [2 * (splitmix64((base + SPLITMIX_GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(ngram_size)]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def primes_after(start: int, count: int) -> list[int]:
    """the `count` primes greater than start, ascending"""
    out, p = [], start
    while len(out) < count:
        p += 1
        if is_prime(p):
            out.append(p)
    return out


def head_vocab_sizes(base: int, heads: int, ple_layer_index: int) -> list[int]:
    """head h of PLE layer index p uses the (p heads + h + 1)-th prime after base - 1"""
    return primes_after(base - 1, (ple_layer_index + 1) * heads)[ple_layer_index * heads :]


def padded_rows(total: int, divisor: int) -> int:
    return math.ceil(total / divisor) * divisor


@dataclass(frozen=True)
class NGramHash:
    """the n-gram ids of a token stream; built from the config (from_config) or from the checkpoint's stored constants"""

    multipliers: np.ndarray  # [ngram_size] int64
    sizes: np.ndarray  # [heads] int64 (primes)
    offsets: np.ndarray  # [heads] int64 row offsets
    eos: int
    ngram_size: int = 3
    heads_per_ngram: int = 8

    @classmethod
    def from_config(cls, cfg, ple_layer_index: int = 0) -> "NGramHash":
        heads = cfg.ngram_heads
        sizes = head_vocab_sizes(cfg.ngram_vocab_size_base, heads, ple_layer_index)
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        return cls(
            np.array(layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.seed), dtype=np.int64),
            np.array(sizes, dtype=np.int64),
            offsets,
            cfg.eos_token_id,
            cfg.ngram_size,
            cfg.heads_per_ngram,
        )

    @property
    def heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def rows(self) -> int:
        """rows of the table before padding"""
        return int(self.offsets[-1] + self.sizes[-1])

    def context(self, tokens: np.ndarray, prev: np.ndarray | None = None) -> np.ndarray:
        """-> [ngram_size, T] int64: row s is each token's s-th predecessor along its path (prev[t] = the stream index of the
        predecessor, -1 at a path start; None = the plain sequence), EOS where the path ends sooner or an EOS lies between"""
        tokens = np.asarray(tokens, dtype=np.int64)
        T = tokens.shape[0]
        prev = np.arange(-1, T - 1, dtype=np.int64) if prev is None else np.asarray(prev, dtype=np.int64)
        ctx = np.empty((self.ngram_size, T), dtype=np.int64)
        ctx[0] = tokens
        cur = prev.copy()  # the s-th predecessor of each token (-1: none)
        blocked = np.zeros(T, dtype=bool)  # an EOS among the predecessors 1 .. s-1: the context has reset
        for s in range(1, self.ngram_size):
            have = cur >= 0
            val = np.full(T, self.eos, dtype=np.int64)
            val[have] = tokens[cur[have]]
            ctx[s] = np.where(blocked, self.eos, val)
            blocked |= ctx[s] == self.eos  # an EOS at distance s hides everything behind it
            nxt = np.full(T, -1, dtype=np.int64)
            nxt[have] = prev[cur[have]]
            cur = nxt
        return ctx

    def ids(self, tokens: np.ndarray, prev: np.ndarray | None = None) -> np.ndarray:
        """-> [T, heads] int64 table rows: heads 0 .. 7 the bigram (token, predecessor), 8 .. 15 the trigram, ..."""
        ctx = self.context(tokens, prev)
        T = ctx.shape[1]
        out = np.empty((T, self.heads), dtype=np.int64)
        with np.errstate(over="ignore"):  # int64 wraparound, as torch
            mixed = ctx[0] * self.multipliers[0]
            for n in range(2, self.ngram_size + 1):
                mixed = mixed ^ (ctx[n - 1] * self.multipliers[n - 1])
                h0 = (n - 2) * self.heads_per_ngram
                h1 = h0 + self.heads_per_ngram
                out[:, h0:h1] = np.remainder(mixed[:, None], self.sizes[None, h0:h1]) + self.offsets[None, h0:h1]
        return out


def conv_taps(prev: np.ndarray, kernel: int, dilation: int) -> np.ndarray:
    """-> [T, kernel] int64 stream indices read by each conv tap: tap kernel - 1 is the token itself, tap kernel - 1 - j its
    (j dilation)-th path predecessor (prev as NGramHash.context), -1 where the path is shorter (a zero input)"""
    prev = np.asarray(prev, dtype=np.int64)
    T = prev.shape[0]
    taps = np.full((T, kernel), -1, dtype=np.int64)
    cur = np.arange(T, dtype=np.int64)
    taps[:, kernel - 1] = cur
    for j in range(1, kernel):
        for _ in range(dilation):
            have = cur >= 0
            nxt = np.full(T, -1, dtype=np.int64)
            nxt[have] = prev[cur[have]]
            cur = nxt
        taps[:, kernel - 1 - j] = cur
    return taps


def ple_gate(x, emb, key_w, value_w, norm_key_w, norm_query_w, norm_conv_w, hidden: int, eps: float, linear=None):
    """x [T, S hidden] residual streams, emb [T, D] n-gram rows -> (v [T, S hidden], norm_conv(v)): the gated value and its norm,
    the conv's input. linear(x, w): the GEMM to use (F.linear by default)"""
    import torch
    import torch.nn.functional as F

    linear = linear or F.linear
    S = x.shape[-1] // hidden
    key = group_rms_norm(linear(emb, key_w), norm_key_w, hidden, eps).unflatten(-1, (S, hidden))
    value = linear(emb, value_w)
    query = group_rms_norm(x, norm_query_w, hidden, eps).unflatten(-1, (S, hidden))
    gate = (key * query).sum(-1, keepdim=True) / math.sqrt(hidden)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    v = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
    return v, group_rms_norm(v, norm_conv_w, hidden, eps)


def ple_conv(x, conv_w, taps):
    """depthwise causal conv along the path: x [T, C], conv_w [C, K] (nn.Conv1d weight [C, 1, K] squeezed), taps [T, K]
    (conv_taps) -> silu(sum_j conv_w[:, j] x[taps[:, j]]) in x's dtype, fp32 accumulation"""
    import torch
    import torch.nn.functional as F

    taps_t = torch.as_tensor(taps, dtype=torch.long, device=x.device)
    ext = torch.cat([x, x.new_zeros(1, x.shape[-1])])  # index T: the zero row before the path starts
    taps_t = torch.where(taps_t >= 0, taps_t, x.shape[0])
    wf = conv_w.float()
    y = None  # tap by tap (a [T, K, C] fp32 temporary would be 1 GB at 8k rows), the taps summed in order
    for j in range(taps_t.shape[1]):
        t = ext[taps_t[:, j]].float() * wf[:, j][None]
        y = t if y is None else y + t
    return F.silu(y).to(x.dtype)


def ple_forward(x, emb, w: dict, taps, hidden: int, eps: float, linear=None):
    """the PLE layer's addition to the residual: w holds key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d ([C, K])"""
    v, vn = ple_gate(x, emb, w["key_proj"], w["value_proj"], w["norm_key"], w["norm_query"], w["norm_conv"], hidden, eps, linear)
    return v + ple_conv(vn, w["conv1d"], taps)
