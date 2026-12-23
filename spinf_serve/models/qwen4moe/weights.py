"""Reading a Qwen4 MoE checkpoint: the tensor index, the GPTQ layouts (int4 group 64 for the routed experts, int8 group 128 for the
dense projections), the experts of a layer stacked into one packed tensor, and the PLE n-gram table read row by row from its fp8
shards through memory maps (the table is 160 M rows x 128: never loaded whole).

GPTQ v1 (gptqmodel, `checkpoint_format: gptq`, symmetric, no act-order): per linear
  qweight  int32 [in / (32 / bits), out]   the quantized weights packed along the input dim, low bits first
  qzeros   int32 [in / G, out / (32 / bits)]  the zero points, each stored as 2^(bits-1) - 1 (v1 stores zero - 1): 0x77777777 for
           4 bits, 0x7F7F7F7F for 8 bits; symmetric, so w = s * (q - 2^(bits-1))
  scales   fp16 [in / G, out]
  g_idx    int32 [in]                      the group of each input: in // G (checked; act-order is refused)
The engine keeps int4 weights as [out, in / 2] uint8 (low nibble = the even input, as models/qwen35 Int4Linear and quant/w4gemm)
and the scales as [out, in / G] fp16; int8 weights as [out, in] int8 with [out, in / 128] fp16 group scales.

PLE table (ple_embedding_dtype float8_e4m3fn): `ngram_embedding.shard_i.weight` fp8 [rows_i, dim], i < split_ngram_parts, shard i
holding the rows [i * S, (i + 1) * S) of the padded table with S = ceil(padded_rows / parts), plus one `weight_scale` fp32
(the global scale: row = fp8 value x scale). Reference for the layout: vLLM's qwen4_exp PLE loader; the reader here is our own."""

import json
import math
import os
import struct
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from spinf_serve.models.qwen4moe.config import QuantLayout, Qwen4Config

PREFIX = "model.language_model."
EXPERT_PROJS = ("gate_proj", "up_proj", "down_proj")


def safetensors_header(path: str) -> tuple[dict, int]:
    """-> (the header: tensor name -> {dtype, shape, data_offsets}, the file offset where the data section starts)"""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def weight_index(model_dir: str) -> dict[str, str]:
    """tensor name -> shard file name, from model.safetensors.index.json"""
    with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


def unpack_gptq(qweight, bits: int):
    """qweight int32 [in / p, out] (p = 32 / bits values per int, low bits first) -> [out, in] int32 in 0 .. 2^bits - 1"""
    import torch

    sh = torch.arange(0, 32, bits, dtype=torch.int32)  # the p = 32 / bits slots of a word
    q = (qweight[:, None, :] >> sh[None, :, None]) & ((1 << bits) - 1)  # [in/p, p, out]
    return q.reshape(-1, qweight.shape[1]).t().contiguous()


def check_qzeros(qzeros, bits: int, name: str = "") -> None:
    """GPTQ v1 symmetric: every packed zero point is 2^(bits-1) - 1 (the true zero 2^(bits-1) minus one)"""
    import torch

    z = (1 << (bits - 1)) - 1
    word = 0
    for i in range(32 // bits):
        word |= z << (bits * i)
    if word >= 1 << 31:
        word -= 1 << 32
    if not bool((qzeros == torch.tensor(word, dtype=qzeros.dtype)).all()):
        raise RuntimeError(f"qwen4: {name}: qzeros are not the symmetric pattern {word & 0xFFFFFFFF:#010x}")


def check_g_idx(g_idx, group: int, name: str = "") -> None:
    import torch

    want = torch.arange(g_idx.shape[0], dtype=g_idx.dtype) // group
    if not torch.equal(g_idx, want):
        raise RuntimeError(f"qwen4: {name}: g_idx is not in // {group} (act-order is not supported)")


def dequant(q, scales, bits: int, group: int):
    """q [out, in] ints, scales [in / G, out] fp16 (as stored) -> [out, in] bf16: s * (q - 2^(bits-1)) in fp32, rounded once"""
    import torch

    out, inp = q.shape
    s = scales.t().float()[:, :, None]  # [out, in/G, 1]
    w = (q.view(out, inp // group, group).float() - float(1 << (bits - 1))) * s
    return w.view(out, inp).to(torch.bfloat16)


def pack_nibbles(q):
    """[out, in] ints 0..15 -> [out, in / 2] uint8, the even input in the low nibble"""
    import torch

    return (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8).contiguous()


def unpack_nibbles(u8):
    """the inverse of pack_nibbles -> [out, in] int32"""
    import torch

    return torch.stack([(u8 & 15), (u8 >> 4)], -1).view(u8.shape[0], -1).to(torch.int32)


@dataclass
class Int4Weight:
    """a GPTQ int4 linear in the engine's layout"""

    q: object  # [out, in / 2] uint8
    s: object  # [out, in / G] fp16
    group: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.q.shape[0], self.q.shape[1] * 2

    def dequant(self):
        return dequant(unpack_nibbles(self.q), self.s.t().contiguous(), 4, self.group)


@dataclass
class Int8Weight:
    """a GPTQ int8 linear: w = s[g] * q, q in -128 .. 127"""

    q: object  # [out, in] int8
    s: object  # [out, in / G] fp16
    group: int

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.q.shape)

    def dequant(self):
        import torch

        return dequant(self.q.to(torch.int32) + 128, self.s.t().contiguous(), 8, self.group)


@dataclass
class StackedExperts:
    """the routed experts of one layer: gate and up rows stacked [E, 2 I, H / 2] (gate first), down [E, H, I / 2]; scales per
    64-group of the input"""

    gate_up_q: object  # [E, 2I, H/2] uint8
    gate_up_s: object  # [E, 2I, H/G] fp16
    down_q: object  # [E, H, I/2] uint8
    down_s: object  # [E, H, I/G] fp16
    group: int

    def expert(self, e: int) -> tuple[Int4Weight, Int4Weight, Int4Weight]:
        """-> (gate, up, down) of expert e"""
        I = self.gate_up_q.shape[1] // 2
        return (
            Int4Weight(self.gate_up_q[e, :I], self.gate_up_s[e, :I], self.group),
            Int4Weight(self.gate_up_q[e, I:], self.gate_up_s[e, I:], self.group),
            Int4Weight(self.down_q[e], self.down_s[e], self.group),
        )


class PLETable:
    """row reads from the n-gram table's shards through memory maps. `gather(ids)` returns the rows of the given global ids
    (fp8 value x the global scale, or the bf16 rows as stored)"""

    def __init__(self, model_dir: str, index: dict[str, str], prefix: str, parts: int, resident: bool = False):
        """prefix: the ngram_embedding module path (layers.1.ple.ple_embedding.ngram_embedding, with or without PREFIX);
        resident: copy every shard into host memory now (one sequential read per file) instead of gathering rows from the
        memory maps as they are needed, so a corpus the process has not seen does not page the table in from disk row by row"""
        import torch

        if not prefix.startswith(PREFIX):
            prefix = PREFIX + prefix
        self.model_dir = model_dir
        self.parts = parts
        headers: dict[str, tuple[dict, int]] = {}
        self.shards: list[tuple[str, int, int, int]] = []  # per shard: (file, byte offset of its data, rows, bytes per row)
        dtypes = set()
        for i in range(parts):
            name = f"{prefix}.shard_{i}.weight"
            if name not in index:
                raise RuntimeError(f"qwen4: PLE shard {name} missing from the index")
            file = index[name]
            if file not in headers:
                headers[file] = safetensors_header(os.path.join(model_dir, file))
            h, start = headers[file]
            t = h[name]
            rows, dim = t["shape"]
            dtypes.add(t["dtype"])
            b0, b1 = t["data_offsets"]
            self.shards.append((file, start + b0, rows, (b1 - b0) // rows if rows else 0))
        if len(dtypes) != 1:
            raise RuntimeError(f"qwen4: PLE shards of mixed dtypes {dtypes}")
        (self.dtype,) = dtypes
        if self.dtype not in ("F8_E4M3", "BF16"):
            raise RuntimeError(f"qwen4: PLE shard dtype {self.dtype} not supported (F8_E4M3 or BF16)")
        self.dim = dim
        self.rows = sum(s[2] for s in self.shards)
        # shard i holds rows [i S, (i + 1) S): every shard but the last has S rows
        self.rows_per_shard = self.shards[0][2]
        want = math.ceil(self.rows / parts)
        if self.rows_per_shard != want or any(s[2] != want for s in self.shards[:-1]):
            raise RuntimeError(f"qwen4: PLE shards are not an even split of {self.rows} rows into {parts}")
        self.scale = 1.0
        if self.dtype == "F8_E4M3":
            scale_name = f"{prefix}.weight_scale"
            if scale_name not in index:
                raise RuntimeError(f"qwen4: fp8 PLE table without its global {scale_name}")
            from safetensors import safe_open

            with safe_open(os.path.join(model_dir, index[scale_name]), "pt", device="cpu") as f:
                self.scale = float(f.get_tensor(scale_name).float())
        self._maps: dict[str, np.memmap] = {}
        self._resident: dict[int, np.ndarray] = {}  # shard index -> its rows [rows, bytes per row], when loaded
        self._torch = torch
        if resident:
            self.load_resident()

    @property
    def resident(self) -> bool:
        return len(self._resident) == len(self.shards)

    def load_resident(self) -> None:
        """read every shard into host memory (sequential reads; the memory maps are released)"""
        for si, (file, off, rows, rb) in enumerate(self.shards):
            if si in self._resident:
                continue
            a = np.fromfile(os.path.join(self.model_dir, file), dtype=np.uint8, count=rows * rb, offset=off)
            if a.size != rows * rb:
                raise RuntimeError(f"qwen4: PLE shard {si}: {a.size} of {rows * rb} bytes read from {file}")
            self._resident[si] = a.reshape(rows, rb)
        self._maps.clear()

    def _map(self, file: str) -> np.memmap:
        m = self._maps.get(file)
        if m is None:
            m = self._maps[file] = np.memmap(os.path.join(self.model_dir, file), dtype=np.uint8, mode="r")
        return m

    def raw_rows(self, ids: np.ndarray) -> np.ndarray:
        """-> [n, bytes per row] uint8: the stored bytes of the rows `ids` (int64, any order; the table row of a global id)"""
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim != 1:
            raise ValueError("ids: a 1-D array of row ids")
        if ids.size and (ids.min() < 0 or ids.max() >= self.rows):
            raise IndexError(f"PLE row id out of range [0, {self.rows})")
        rb = self.shards[0][3]
        out = np.empty((ids.size, rb), dtype=np.uint8)
        shard = ids // self.rows_per_shard
        local = ids - shard * self.rows_per_shard
        for si in np.unique(shard):
            file, off, rows, _ = self.shards[si]
            sel = np.nonzero(shard == si)[0]
            view = self._resident.get(si)
            if view is None:
                view = self._map(file)[off : off + rows * rb].reshape(rows, rb)
            out[sel] = view[local[sel]]
        return out

    def gather(self, ids, dtype=None):
        """-> [n, dim] rows of the global ids (numpy int64 or a CPU int64 tensor) in `dtype` (default bf16; fp32 for a check)"""
        torch = self._torch
        dtype = dtype or torch.bfloat16
        ids_np = ids.numpy() if hasattr(ids, "numpy") else np.asarray(ids, dtype=np.int64)
        raw = torch.from_numpy(self.raw_rows(ids_np.reshape(-1)))
        # fp8: the value and the scale are exact in bf16 (3 and a few mantissa bits), so fp32 math then one rounding equals the
        # reference's bf16(fp8) x bf16(scale)
        rows = raw.view(torch.float8_e4m3fn).float() * self.scale if self.dtype == "F8_E4M3" else raw.view(torch.bfloat16).float()
        return rows.to(dtype).view(*ids_np.shape, self.dim)


class Checkpoint:
    """a Qwen4 MoE checkpoint directory: config, quantization layout, tensors by name (CPU, through safetensors' memory maps)"""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.config = Qwen4Config.from_dir(model_dir)
        self.layout = QuantLayout.from_dir(model_dir)
        self.index = weight_index(model_dir)
        self._open: dict[str, object] = {}

    def close(self) -> None:
        self._open.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @cached_property
    def names(self) -> list[str]:
        return sorted(self.index)

    def layer_names(self, li: int) -> list[str]:
        """the tensor names of layer li, without the model.language_model. prefix"""
        head = f"{PREFIX}layers.{li}."
        return sorted(k[len(PREFIX) :] for k in self.index if k.startswith(head))

    def full(self, name: str) -> str:
        return name if name.startswith(PREFIX) or name == "lm_head.weight" else PREFIX + name

    def tensor(self, name: str):
        """the tensor `name` (with or without the model.language_model. prefix) as a CPU tensor"""
        from safetensors import safe_open

        name = self.full(name)
        file = self.index[name]
        f = self._open.get(file)
        if f is None:
            f = self._open[file] = safe_open(os.path.join(self.model_dir, file), "pt", device="cpu")
        return f.get_tensor(name)

    def gptq(self, module: str):
        """the GPTQ tensors of a linear (layers.0.linear_attn.out_proj, ...) -> (qweight, scales, qzeros, g_idx, bits, group),
        the zero points and g_idx checked"""
        bits, group = self.layout.bits_group(module)
        qw, sc, qz, gi = (self.tensor(f"{module}.{p}") for p in ("qweight", "scales", "qzeros", "g_idx"))
        check_qzeros(qz, bits, module)
        check_g_idx(gi, group, module)
        p = 32 // bits
        inp, out = qw.shape[0] * p, qw.shape[1]
        if tuple(sc.shape) != (inp // group, out) or tuple(qz.shape) != (inp // group, out // p) or gi.shape[0] != inp:
            raise RuntimeError(f"qwen4: {module}: inconsistent GPTQ shapes {tuple(qw.shape)} {tuple(sc.shape)} {tuple(qz.shape)}")
        return qw, sc, qz, gi, bits, group

    def int4(self, module: str) -> Int4Weight:
        qw, sc, _, _, bits, group = self.gptq(module)
        if bits != 4:
            raise RuntimeError(f"qwen4: {module} is {bits}-bit, not int4")
        return Int4Weight(pack_nibbles(unpack_gptq(qw, 4)), sc.t().contiguous(), group)

    def int8(self, module: str) -> Int8Weight:
        import torch

        qw, sc, _, _, bits, group = self.gptq(module)
        if bits != 8:
            raise RuntimeError(f"qwen4: {module} is {bits}-bit, not int8")
        q = (unpack_gptq(qw, 8) - 128).to(torch.int8).contiguous()
        return Int8Weight(q, sc.t().contiguous(), group)

    def expert(self, li: int, e: int) -> tuple[Int4Weight, Int4Weight, Int4Weight]:
        """-> (gate, up, down) of routed expert e of layer li"""
        return tuple(self.int4(f"layers.{li}.mlp.experts.{e}.{p}") for p in EXPERT_PROJS)

    def stack_experts(self, li: int) -> StackedExperts:
        """every routed expert of layer li: gate_up [E, 2 I, H / 2] uint8 + [E, 2 I, H / G] fp16, down [E, H, I / 2] + [E, H, I / G]"""
        import torch

        c = self.config
        E, H, I, G = c.num_experts, c.hidden_size, c.moe_intermediate_size, self.layout.group
        gu_q = torch.empty(E, 2 * I, H // 2, dtype=torch.uint8)
        gu_s = torch.empty(E, 2 * I, H // G, dtype=torch.float16)
        d_q = torch.empty(E, H, I // 2, dtype=torch.uint8)
        d_s = torch.empty(E, H, I // G, dtype=torch.float16)
        for e in range(E):
            g, u, d = self.expert(li, e)
            if g.shape != (I, H) or u.shape != (I, H) or d.shape != (H, I) or g.group != G:
                raise RuntimeError(f"qwen4: layer {li} expert {e}: shapes {g.shape} {u.shape} {d.shape}, group {g.group}")
            gu_q[e, :I], gu_q[e, I:], d_q[e] = g.q, u.q, d.q
            gu_s[e, :I], gu_s[e, I:], d_s[e] = g.s, u.s, d.s
        return StackedExperts(gu_q, gu_s, d_q, d_s, G)

    def ple_module(self, li: int) -> str:
        return f"layers.{li}.ple.ple_embedding"

    def ple_params(self, li: int):
        """the hashing constants stored with the PLE of layer li -> (layer_multipliers [ngram_size], head vocab sizes [heads],
        head offsets [heads]) as int64 tensors"""
        m = self.ple_module(li)
        return tuple(self.tensor(f"{m}.{n}") for n in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"))

    def ple_table(self, li: int, resident: bool = False) -> PLETable:
        return PLETable(self.model_dir, self.index, f"{self.ple_module(li)}.ngram_embedding", self.config.split_ngram_parts, resident)
