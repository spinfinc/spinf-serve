"""Qwen4 MoE stack: the Stack of the qwen4moe family (registry), its run-time options and the host side of a packed batch. The GPU
model is models/qwen4moe/model.py (the slow correct path: dequantized bf16 GEMMs in fixed row chunks, reference numerics); the
CPU pieces are config.py, weights.py, hc.py, ple.py, moe.py, indexer.py; docs/QWEN4.md.

Architecture (Qwen4-35B-A3B, text): 40 layers, 3 Gated DeltaNet layers then one indexed-attention layer (16 query heads with a
sigmoid output gate, 2 KV heads, head_dim 256, rope on 64 dims, the QSA indexer selecting the keys); every layer a MoE of 256
routed experts (top-8, intermediate 512) plus one shared expert; the residual 4 hyper-connection streams of 2048; a PLE n-gram
embedding ahead of layer 1 (config ple_layer_ids [2], one-indexed); untied lm head over 248,320 tokens.

Per batch, on the host (plan, the producer thread): the recurrent TreePlan over compact rows (qwen35.tree_plan), the n-gram ids of
the real tokens along their paths and their table rows (NGramHash, PLETable), the PLE conv taps, and, when a query sees more
than the indexer's dense limit (2051 tokens), the leaf paths the indexer scores on the card. Extraction (decoding) is not
supported yet."""

from contextlib import contextmanager
from dataclasses import dataclass, fields

import numpy as np

from spinf_serve.models.base import Stack
from spinf_serve.models.qwen4moe.config import is_qwen4


@dataclass(frozen=True)
class Qwen4Options:
    """the stack's run-time choices (EngineConfig.stack_options "key=value,..."): the defaults are the reference-numerics path"""

    # the linears' scheme when EngineConfig.quant is empty or "bf16": i8 = the fast path (the W4A8 grouped expert kernel, the
    # block-scaled int8 GEMMs of the dense projections, the elementwise work compiled: QWEN4.md §10); bf16 = the slow reference
    # path (experts dequantized per call, bf16 GEMMs in fixed row chunks)
    mode: str = "i8"
    fuse: bool = True  # fast path: torch.compile the elementwise functions (fused.Fused); False runs them eagerly (debugging)
    embed_host: bool = True  # the token embedding table off the card, rows gathered per forward
    # the n-gram table stays on the host (19 GB in fp8: never on the card). True: copied into host memory at load with one
    # sequential read per shard (QWEN4.md §10.4: gathered from memory maps instead, a pass over text the process has not seen
    # ran at a quarter speed on page faults). False: memory-mapped, for a host short of RAM
    ple_resident: bool = True
    gdn_path: str = "indexed"  # as QwenOptions.gdn_path (the indexed path is the only one the model runs)
    gdn_short: int = 64
    rec_idx: bool = True
    call_tokens: int = 8192
    compact: bool = True
    # the fixed row count of every dense GEMM and of the expert GEMMs (model.fixed_rows_linear): one cuBLAS kernel per shape
    # whatever the stream holds (batch invariance); a short stream pays the padding
    gemm_rows: int = 1024
    moe_rows: int = 128
    # dequantize the int8 dense projections once at load (+1.4 GB on the card) instead of per call
    dense_cache: bool = False
    # fast path: the hyper-connections' two GEMMs (down + inject, up) on the int8 tensor cores with their inputs and weights
    # block-quantized (hc_kernels.down8 / up_mix8, QWEN4.md §12) instead of bf16 (hc_kernels.down / up_mix, the 0.1.4-0.1.5
    # numerics). False reproduces the 0.1.5 reference bit for bit
    hc_int8: bool = True
    # fast path: the softmax top-k router in one Triton kernel (route_kernel) instead of torch's softmax + stable sort + gather:
    # the same experts in the same order, the weights equal up to the last fp32 bit before their bf16 rounding (QWEN4.md §12).
    # False, with hc_int8=False, is the 0.1.5 arithmetic
    router_kernel: bool = True
    # fast path, with hc_int8: the routed experts' outputs (the [T, 8, H] intermediate, the largest of the forward) written as
    # int8 per (pair, 32 columns) with fp16 scales and summed from that form by the MoE tail kernel. +2 % throughput for a
    # quantization of every expert output; the 11-set gate came out 0.3 lower than without it (QWEN4.md §12.5): off by default
    moe_y_int8: bool = False
    # research: the router logits from an fp32 product (the reference: a bf16 GEMM). The top-8 choice flips on near-ties when
    # the logits' rounding changes, and the flips compound over 40 layers (QWEN4.md §6): this knob measures that sensitivity
    router_fp32: bool = False
    # extraction / generation (qwen4_decode): the decoding step captured once per chunk in a CUDA graph and replayed (~1,500
    # launches per step otherwise, the Python of a step about as long as its kernels). A step some slot spends in a query block
    # of its own (its visible length at a block multiple) runs eagerly
    decode_graphs: bool = True

    @classmethod
    def parse(cls, text: str) -> "Qwen4Options":
        kw: dict = {}
        types = {f.name: f.type for f in fields(cls)}
        for item in filter(None, (x.strip() for x in text.split(","))):
            k, _, v = item.partition("=")
            k = k.strip()
            if k not in types:
                raise ValueError(f"stack_options: unknown Qwen4 option {k!r} (one of {', '.join(types)})")
            t = types[k]
            if t in (bool, "bool"):
                kw[k] = v.strip().lower() in ("1", "true", "yes")
            elif t in (int, "int"):
                kw[k] = int(v)
            else:
                kw[k] = v.strip()
        return cls(**kw)


def leaf_paths(prev: np.ndarray, real: np.ndarray, limit: int):
    """the paths of a packed stream that end at a leaf (a real token no real token continues), longest-shared-prefix first, as
    (stream positions in path order, the first path index not covered by an earlier path); only paths longer than `limit` (the
    indexer's dense limit) are returned, and the per-position flag of the queries past the limit -> (paths, sparse [N] bool)"""
    N = len(prev)
    has_child = np.zeros(N, bool)
    pr = prev[real]
    has_child[pr[pr >= 0]] = True
    leaves = np.flatnonzero(real & ~has_child)
    done = np.zeros(N, bool)
    sparse = np.zeros(N, bool)
    out = []
    for leaf in leaves:
        path = []
        t = leaf
        while t >= 0:
            path.append(t)
            t = prev[t]
        path.reverse()
        n = len(path)
        if n <= limit:
            continue
        ps = np.array(path, dtype=np.int64)
        sparse[ps[limit:]] = True
        first = int(np.argmin(done[ps])) if not done[ps].all() else n  # paths share prefixes: the covered tokens are a prefix
        first = max(first, limit)
        done[ps] = True
        out.append((ps, first))
    return out, sparse


class Qwen4MoeStack(Stack):
    """the Qwen4 MoE family (hybrid: Gated DeltaNet + indexed attention, hyper-connection streams, PLE)"""

    family = "qwen4moe"
    image_scheme = "qwen"
    hybrid = True
    bidirectional_images = False
    extraction = False  # set by build: the fast path (mode i8) has a decoder (qwen4_decode), the bf16 reference path has none

    def __init__(self, options: Qwen4Options | None = None):
        self._options = options
        self.options = options or Qwen4Options()
        self._copy_stream = None  # stage: the host -> device copies of a batch's inputs

    @staticmethod
    def detect(model_dir: str) -> bool:
        return is_qwen4(model_dir)

    def tokenizer(self, model_dir: str):
        from spinf_serve.models.qwen4moe.model import tokenizer_for

        return tokenizer_for(model_dir)

    def build(self, cfg, model_dir: str, device):
        from spinf_serve.models.qwen4moe.model import build_model

        self.options = self._options or Qwen4Options.parse(cfg.stack_options)
        model, tc = build_model(cfg, model_dir, device, self.options)
        self.extraction = model.f is not None  # the decoder runs the fast path's kernels (qwen4_decode)
        return model, tc

    def capture_bytes(self, model) -> tuple[int, int, int]:
        """K/V bytes per token over the attention layers; the recurrent rows per template token and the state per group of the
        Gated DeltaNet layers"""
        tc = model.tc
        att = sum(1 for la in model.layers if la.kind != "linear_attention")
        rec = len(model.layers) - att
        tok = att * 2 * tc.num_key_value_heads * tc.head_dim * 2
        row = rec * (
            (2 * tc.linear_num_key_heads * tc.linear_key_head_dim + tc.linear_num_value_heads * tc.linear_value_head_dim) * 2
            + tc.linear_num_value_heads * 6
        )
        state = rec * tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim * 4
        return tok, row, state

    def compact_rows(self, sc, b) -> int | None:
        """the rows the model runs on: the stream's real tokens in whole blocks and at least the scorer's min_stream (aligned jobs)"""
        from spinf_serve.packer import BLOCK

        if not self.options.compact:
            return None
        R = int((b.art >= 0).sum())
        floor = sc.min_stream if sc.cfg.align_jobs else 0
        return min(b.length, max((R + BLOCK - 1) // BLOCK * BLOCK, floor))

    @staticmethod
    def x_keep(b) -> list[int] | None:
        """stream positions whose recurrent state the extraction decoder needs (the prefix ends of jobs with extraction slots)"""
        rows = [o.start + o.prefix_len - 1 for o in b.owners if o.xbranches]
        return rows or None

    def plan(self, sc, b) -> None:
        """the host side of a batch, ahead of the GPU: the recurrent plan, the PLE rows and taps, the indexer's paths"""
        from spinf_serve.models.qwen4moe.ple import conv_taps
        from spinf_serve.models.qwen35.qwen import tree_plan
        from spinf_serve.packer import BLOCK, block_tables

        o = self.options
        model = sc.model
        tc = model.tc
        real = b.art >= 0
        rows = self.compact_rows(sc, b)
        b.plan = tree_plan(
            b.prev, real, sc.device, path=o.gdn_path, short=o.gdn_short, rows=rows, keep=self.x_keep(b), call_tokens=o.call_tokens
        )
        N = b.length
        real_idx = np.flatnonzero(real)
        R = len(real_idx)
        if rows is None:
            raise RuntimeError("qwen4: the stack runs compact rows (Qwen4Options.compact)")
        c_of_s = np.full(N + 1, -1, np.int64)
        c_of_s[real_idx] = np.arange(R)
        prev_c = np.where(b.prev[real_idx] >= 0, c_of_s[np.maximum(b.prev[real_idx], 0)], -1)
        tokens = b.ids[real_idx]
        b.q4_ple = None
        if model.ple_table is not None:
            ids = model.ngram.ids(tokens, prev_c)  # [R, heads]
            emb = model.ple_table.gather(ids.reshape(-1)).view(R, -1)  # [R, D] bf16 (host)
            taps = conv_taps(prev_c, tc.ple_conv_kernel_size, tc.ngram_size)  # [R, K] compact rows
            b.q4_ple = (emb, taps)
        b.q4_sel = None
        limit = tc.indexer_dense_limit
        if int(b.pos[real].max(initial=0)) + 1 > limit:
            from spinf_serve.models.qwen4moe.model import SelectionPlan

            paths, sparse = leaf_paths(b.prev, real, limit)
            # the scorer's own tree tables (scorer._forward builds the tree BlockMask from the same call)
            pn, pi, fn, fi = block_tables(b.art, b.end, b.pos, None, None, sc.cfg.align_jobs)[0]
            nb = len(pn)
            num, idx, fnum, fidx = pn.copy(), pi.copy(), fn.copy(), fi.copy()
            sp = np.zeros(nb * BLOCK, bool)
            sp[: len(sparse)] = sparse
            for i in np.flatnonzero(sp.reshape(nb, BLOCK).any(1)):
                # a q block with a query past the limit: every kv block partial (the selection mask_mod decides per element). The
                # other q blocks keep the tree's full / partial split, so flex accumulates in the same order as under the tree
                # mask alone: a dense job's scores stay bit-identical whatever it is packed with (a block made partial changes
                # the kernel's accumulation order; the rounding then grows through the layers, see docs/QWEN4.md)
                merged = np.union1d(pi[i, : pn[i]], fi[i, : fn[i]])
                num[i] = len(merged)
                idx[i] = 0
                idx[i, : len(merged)] = merged
                fnum[i] = 0
            b.q4_sel = SelectionPlan([(c_of_s[ps], ps, first) for ps, first in paths], sparse, limit), (num, idx, fnum, fidx)

    def stage(self, sc, b, st: dict) -> dict:
        torch = sc.torch
        dev = sc.device
        plan = getattr(b, "plan", None)
        if plan is None:
            self.plan(sc, b)
            plan = b.plan
        real = b.art >= 0
        R = int(real.sum())
        rows = plan.rows
        model = sc.model
        H = model.tc.hidden_size
        n = sc.max_tokens
        if "q4_emb" not in st:  # the stack's own pinned staging, double-buffered with the scorer's (st alternates per forward)
            st["q4_emb"] = torch.empty((n, H), dtype=torch.bfloat16).pin_memory()
            st["q4_ple"] = torch.empty((n, model.tc.ple_embed_dim), dtype=torch.bfloat16).pin_memory()
            st["q4_taps"] = torch.empty((n, model.tc.ple_conv_kernel_size), dtype=torch.int64).pin_memory()
            st["q4_pos"] = torch.empty((n,), dtype=torch.int64).pin_memory()
            st["q4_ev"] = None
        if st["q4_ev"] is not None:
            st["q4_ev"].synchronize()  # the copies issued from these buffers two forwards ago are done
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(dev)
        main = torch.cuda.current_stream(dev)
        pc = np.zeros(rows, np.int64)
        pc[:R] = b.pos[real]
        st["q4_pos"][:rows].copy_(torch.from_numpy(pc))
        x_host = model.embed(b.ids[real], rows, st["q4_emb"], to_device=False)
        ple_emb = ple_taps = None
        if b.q4_ple is not None:
            emb, taps = b.q4_ple
            st["q4_ple"][:rows, : emb.shape[1]][:R].copy_(emb)
            if rows > R:
                st["q4_ple"][R:rows].zero_()
            tp = np.full((rows, taps.shape[1]), -1, np.int64)
            tp[:R] = taps
            st["q4_taps"][:rows].copy_(torch.from_numpy(tp))
        # the host -> device copies go on their own stream (the forward waits on q4_ev at its start): on the compute stream they
        # would run between two forwards with the compute idle (~4 ms per forward of embedding and n-gram rows); the device
        # buffers are allocated on the compute stream, which frees them after the forward, when the copies are long done
        pos = torch.empty(rows, dtype=torch.int64, device=dev)
        x = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
        if b.q4_ple is not None:
            ple_emb = torch.empty((rows, st["q4_ple"].shape[1]), dtype=torch.bfloat16, device=dev)
            ple_taps = torch.empty((rows, st["q4_taps"].shape[1]), dtype=torch.int64, device=dev)
        cs = self._copy_stream
        cs.wait_stream(main)
        with torch.cuda.stream(cs):
            pos.copy_(st["q4_pos"][:rows], non_blocking=True)
            x.copy_(x_host, non_blocking=True)
            if b.q4_ple is not None:
                ple_emb.copy_(st["q4_ple"][:rows], non_blocking=True)
                ple_taps.copy_(st["q4_taps"][:rows], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(cs)
        st["q4_ev"] = ev
        sel = sel_tables = None
        if b.q4_sel is not None:
            sel, tables = b.q4_sel
            sel_tables = tuple(torch.from_numpy(t).to(dev, non_blocking=True) for t in tables)  # partial num / idx, full num / idx
        return {"plan": plan, "pos": pos, "x": x, "ple_emb": ple_emb, "ple_taps": ple_taps, "sel": sel, "sel_tables": sel_tables, "ev": ev}

    def forward(self, sc, b, inputs: dict, masks: dict):
        from spinf_serve.models.qwen4moe.model import Inputs

        torch = sc.torch
        plan = inputs["plan"]
        inp = Inputs(
            plan=plan,
            pos=inputs["pos"],
            ple_emb=inputs["ple_emb"],
            ple_taps=inputs["ple_taps"],
            mask=masks["full_attention"],
            tree_mod=sc._mods["full_attention"],
            sel=inputs["sel"],
            sel_tables=inputs["sel_tables"],
        )
        with torch.no_grad():
            if b.media:
                raise RuntimeError("qwen4: images are not supported yet")
            torch.cuda.current_stream(sc.device).wait_event(inputs["ev"])  # the staged inputs (stage: the copy stream)
            H = sc.model(inputs["x"], inputs["pos"], inp)  # [rows, hidden]
            R = plan.sidx.shape[0]
            return H.new_zeros(b.length, H.shape[-1]).index_copy_(0, plan.sidx, H[:R])[None]

    @contextmanager
    def capture(self, sc, b, xo: list):
        """the capture request of a batch's extraction ranges, on its TreePlan (TreePlan.cap, compact rows), filled by the model's
        capture hooks (model.py: IndexedAttention.capture, gdn_tree, capture_pre, capture_ple): the K/V rows of the prefixes and
        templates, the templates' recurrent rows, the pre-conv rows at each slot's conv taps, the prefixes' final states, the PLE
        conv inputs along the last path tokens of each slot and, when a slot's visible length will pass the indexer's dense limit,
        the indexer's raw keys of every range. pos0: per prompt key the position of the first generated token; tail: the last
        ngram_size - 1 token ids of each slot's path (the n-gram hash of a generated token)"""
        plan = b.plan
        real = b.art >= 0
        c_of = np.cumsum(real) - 1  # compact rows (the stack always runs compact rows)
        tc = sc.model.tc
        depth = (tc.ple_conv_kernel_size - 1) * tc.ngram_size
        n_tail = tc.ngram_size - 1
        limit = tc.indexer_dense_limit
        ranges, tok, pre, state, ple, pos0, tail = [], [], [], [], [], {}, {}
        need_ik = False
        for o in xo:
            pk = ("p", id(o))
            ranges.append((int(c_of[o.start]), o.prefix_len, pk))
            state.append((int(c_of[o.start + o.prefix_len - 1]), pk))
            for bs, bl, pr in o.xbranches:
                tk = ("t", pr.key)
                r0 = int(c_of[bs]) if bl else 0
                ranges.append((r0, bl, tk))
                tok.append((r0, bl, tk))
                end = bs + bl - 1  # the last token before the slot (the prefix end when the template is empty)
                pre.append((int(c_of[end]), tk))
                path = path_back(b.prev, end, depth)
                ple.append((np.where(path >= 0, c_of[np.maximum(path, 0)], -1), tk))
                tail[pr.key] = [int(b.ids[p]) if p >= 0 else tc.eos_token_id for p in path[-n_tail:]]
                pos0[pr.key] = int(b.pos[end]) + 1
                if o.prefix_len + bl + pr.max_tokens + 1 > limit:
                    need_ik = True
        out: dict = {"kv": {}, "gdn": {}, "pre": {}, "state": {}, "ple": {}, "ik": {}, "tail": tail}
        plan.cap = {"ranges": ranges, "tok": tok, "pre": pre, "state": state, "ple": ple, "ik": list(ranges) if need_ik else [], "out": out}
        try:
            yield {"kv": out["kv"], "extra": out, "pos0": pos0}
        finally:
            plan.cap = None

    def group_extra(self, sc, g, o, cap: dict, S: int) -> None:
        """the owner's captures into its decode.Group: the prefix's recurrent states wait on the host (30 x 2 MiB fp32 per group;
        the decoder copies them back), the per-template captures stay on the card"""
        from spinf_serve.models.qwen4moe import qwen4_decode

        extra, pos0 = cap["extra"], cap["pos0"]
        states = extra["state"].pop(("p", id(o)))
        g.extra = {
            "state": {li: sc._to_host(t) for li, t in states.items()},
            "tmpl": [
                {
                    "tok": extra["gdn"].pop(("t", pr.key), {}),
                    "pre": extra["pre"].pop(("t", pr.key)),
                    "ple": extra["ple"].pop(("t", pr.key), None),
                    "ik": extra["ik"].pop(("t", pr.key), None),
                    "tail": extra["tail"][pr.key],
                }
                for _, _, pr in o.xbranches
            ],
            "ik_prefix": extra["ik"].pop(("p", id(o)), None),
            "pos0": [pos0[pr.key] for _, _, pr in o.xbranches],
        }
        g.extra_bytes = qwen4_decode.group_extra_bytes(sc.model, g, S)

    def chunk_extra_bytes(self, model, groups: list) -> int:
        from spinf_serve.models.qwen4moe import qwen4_decode

        return qwen4_decode.chunk_extra_bytes(model, groups)

    def sub_extra_bytes(self, model, sub) -> int:
        from spinf_serve.models.qwen4moe import qwen4_decode

        return qwen4_decode.group_extra_bytes(model, sub, max(p.max_tokens for p, *_ in sub.prompts) + 1)

    def decoder(self, sc, chunk: list):
        from spinf_serve.models.qwen4moe import qwen4_decode

        return qwen4_decode.Decoder(sc, chunk)


def path_back(prev: np.ndarray, end: int, depth: int) -> np.ndarray:
    """the last `depth` stream positions of the path ending at `end` (inclusive), oldest first, -1 where the path is shorter"""
    out = np.full(depth, -1, np.int64)
    t = end
    for i in range(depth):
        if t < 0:
            break
        out[depth - 1 - i] = t
        t = int(prev[t])
    return out
