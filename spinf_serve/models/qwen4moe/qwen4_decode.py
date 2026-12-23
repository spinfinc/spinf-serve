"""Decoding steps on the Qwen4 MoE stack (qwen4.py, model.py) for extraction and generation slots: decode.Decoder's search over the
hybrid model's state, as qwen_decode does for the dense Qwen.

What a slot has after the scoring pass (qwen4.Qwen4MoeStack.capture, filled by the model's capture hooks): the K/V of its group's
prefix and of its own template in the indexed-attention layers; for the Gated DeltaNet layers the prefix's final state S_P (2 MiB
per layer, one per group), the template's q k v g beta rows and the pre-conv rows at the template end's conv taps; for the PLE
layer the conv's input rows along the last (K - 1) x dilation path tokens and the last ngram_size - 1 token ids (the n-gram hash of
a generated token needs its predecessors).

A step runs the layers on one token per slot through the fast path's kernels at M = slots rows (the int8 block GEMMs, the W4A8
expert kernels, the hyper-connection kernels: row-wise, any row count). A recurrent layer re-runs the recurrence from S_P over the
slot's rows (its template's, then the tokens it generated: gdn.recurrent indexing the row caches, as qwen_decode), the 4-tap conv
reading a per-slot ring of the 3 previous pre-conv rows. The PLE layer gathers the new token's n-gram rows on the host (the table
lives there) and runs its dilated conv over a per-slot ring of the previous conv inputs. The residual is the hc_count streams
[slots, S H]; the final mixer gives the lm head its rows.

An attention layer runs the scoring pass's flex kernel over a K/V stream laid out like the packer's: the MoE routers read the
attention's output through bf16 logits a 1/32 step apart, so an attention computed any other way (bf16 matmuls, a different
accumulation order) flips experts and the generated distribution drifts from the scoring pass's by tenths of a nat. The stream
holds each group's prefix up to its last full 128-token block once, then per slot a region: the prefix's last partial block, the
template and the generated tokens, at the same offsets within their blocks as in the scoring pass (the packer aligns jobs to
blocks, so a job's rows sit at the same offsets whatever it is packed with). The step's queries: a group's slots share a 128-row
query block whose mask lists the group's prefix blocks and the slots' region blocks up to their tokens, every block "partial"
(the scoring pass's last block of a job holds pads, and packer.block_tables makes every key block of such a query block partial;
the kernel visits partial blocks in stream order, a block that belongs to another slot is masked out whole and leaves the running
softmax unchanged). A slot whose visible length is a multiple of the block gets a query block of its own for that step: the
pass's block is then pad-free, its earlier blocks "full", and the kernel visits the partial block first, then the full ones. The
kernel then visits the same key blocks in the same order with the same tile arithmetic as the scoring pass did for that token:
the attention output is bit-identical, and so is everything after it (tests/test_qwen4_decode_gpu.py: the teacher-forced scoring
pass reproduces a generation's log-probs exactly; a 64-row query block or bf16 matmuls do not). The mask_mod reads per-chunk
metadata from buffers kept on the model (kept across chunks: a new closure would recompile flex).

A slot whose visible length passes the indexer's dense limit selects its keys as the scoring pass does (IndexedAttention.
selection_mask): the path's raw indexer keys (the prefix's and template's captured, a generated token's computed from its block
input) pooled by `ratio` consecutive tokens, normed, rotated at the group's first position; the token's indexer queries score the
groups, the top `top` plus the incomplete tail go into the mask's selection table for that slot and layer. The prefix's complete
groups are pooled once per chunk. The scores of several slots run in one batched einsum where the pass runs one per path (a
different GEMM shape may round a score's last bit differently: a near-tie at the 512th group could then pick another group).

The step runs on static buffers and is captured in a CUDA graph once per chunk (Qwen4Options.decode_graphs): the inputs of a
step (the streams' embeddings, the PLE rows, the token positions, the step counter, the mask's tables) are written before the
replay, the rings advance after it. The block mask's tables live in fixed tensors rewritten when a slot's token enters another
region block; a step in which some slot needs a query block of its own (its visible length at a block multiple) has another
query length and runs eagerly. The indexer's selection runs for every slot when any slot of the chunk can pass the limit (a dense
slot's selection row is written and never read: the mask takes dense[s] first).
"""

import numpy as np

from spinf_serve import decode
from spinf_serve import extract as ex

# the slots a shared query block holds: one block per group (Q <= 128 slots). Fewer slots per block was measured slower (8 per
# block: +16 % on the kernel at 60 slots, 1,500-token prefixes): the time goes to the visited key blocks' mask evaluation, and
# every block revisits the group's prefix blocks
QSLOTS = 128


def _gdn_layers(model) -> list[int]:
    return [i for i, la in enumerate(model.layers) if la.kind == "linear_attention"]


def _sizes(model):
    """(recurrent layers, the first one's mixer, the PLE ring depth or 0, the streams' width S H)"""
    gdn = _gdn_layers(model)
    tc = model.tc
    depth = (tc.ple_conv_kernel_size - 1) * tc.ngram_size if 0 <= model.ple_layer < len(model.layers) else 0
    return gdn, model.layers[gdn[0]].mixer, depth, tc.hc_count * tc.hidden_size


def _attn_layers(model) -> list[int]:
    return [i for i, la in enumerate(model.layers) if la.kind != "linear_attention"]


def _stream(model, groups: list[decode.Group], S: int):
    """the attention stream of a chunk -> (N, n slots, region length, prefix block offsets per group [G], region offsets per slot
    [n]): each group's full prefix blocks first, then one region per slot (BLOCK-aligned, the same length for every slot)"""
    from spinf_serve.packer import BLOCK

    G = len(groups)
    J = max(len(g.prompts) for g in groups)
    n = G * J * ex.BEAM
    nf = [g.P // BLOCK for g in groups]
    tail_max = max(g.P - f * BLOCK for g, f in zip(groups, nf, strict=True))
    T_max = max((T for g in groups for _, _, T, _ in g.prompts), default=0)
    rlen = -(-(tail_max + T_max + S) // BLOCK) * BLOCK
    off = np.concatenate([[0], np.cumsum([f * BLOCK for f in nf])])
    base = int(off[-1])
    roff = base + np.arange(n) * rlen
    return base + n * rlen, n, rlen, off[:-1].astype(np.int64), roff.astype(np.int64)


def _stream_bytes(model, N: int, n: int, groups=None, S: int = 0) -> int:
    """the attention stream's memory: K and V per attention layer over N positions, the query blocks, the selection table; with
    groups: the indexer's raw keys and pooled prefix keys when a slot can pass the dense limit"""
    att = _attn_layers(model)
    at = model.layers[att[0]].mixer
    total = len(att) * 2 * at.hkv * at.d * 2 * N + at.h * at.d * 2 * 128 * 2 * n + n * N
    if groups is not None and _sparse_possible(model, groups, S):
        Pmax = max(g.P for g in groups)
        own = max((T for g in groups for _, _, T, _ in g.prompts), default=0) + S
        total += len(att) * (len(groups) * Pmax * at.id * 2 + n * own * at.id * 2 + len(groups) * (Pmax // at.ratio) * at.id * 2)
    return total


def _sparse_possible(model, groups, S: int) -> bool:
    limit = model.tc.indexer_dense_limit
    return any(limit < g.P + T + S for g in groups for _, _, T, _ in g.prompts)


def group_extra_bytes(model, g: decode.Group, S: int) -> int:
    """a group's decoder memory beyond its K/V: the prefix states, the recurrent row caches (template rows + S generated rows per
    slot), the conv rings and the PLE rings"""
    gdn, la, depth, SH = _sizes(model)
    n_g = len(gdn)
    states = n_g * la.hv * la.dk * la.dv * 4
    per_row = n_g * ((2 * la.hk * la.dk + la.hv * la.dv) * 2 + la.hv * 6)
    J = len(g.prompts)
    slots = J * ex.BEAM
    rows = sum(T + ex.BEAM * (p.max_tokens + 1) for p, _, T, _ in g.prompts)
    ring = slots * n_g * 4 * la.conv_dim * 2
    ple = slots * (depth + 1) * SH * 2
    N, n, _, _, _ = _stream(model, [g], S)
    return states + rows * per_row + ring + ple + _stream_bytes(model, N, n, [g], S)


def chunk_extra_bytes(model, groups: list[decode.Group]) -> int:
    """a chunk's decoder memory beyond its K/V, as Decoder.__init__ allocates it for groups decoded together (decode.chunk_bytes
    takes the result): the states per group, the row caches over the rows R (each slot its prompt's max_tokens + 1 generated
    rows), the rings per slot"""
    gdn, la, depth, SH = _sizes(model)
    n_g = len(gdn)
    G = len(groups)
    J = max(len(g.prompts) for g in groups)
    S = max(p.max_tokens for g in groups for p, *_ in g.prompts) + 1
    n_slots = G * J * ex.BEAM
    R = (
        sum(T + ex.BEAM * (p.max_tokens + 1) for g in groups for p, _, T, _ in g.prompts)
        + n_slots
        - ex.BEAM * sum(len(g.prompts) for g in groups)
    )
    states = n_g * G * la.hv * la.dk * la.dv * 4
    per_row = n_g * ((2 * la.hk * la.dk + la.hv * la.dv) * 2 + la.hv * 6) + la.hv * la.dv * 2  # cq ck cv cg cb, o_buf
    ring = n_g * n_slots * 4 * la.conv_dim * 2  # ring (3 rows) + pre_new
    ple = n_slots * (depth + 1) * SH * 2
    N, n, _, _, _ = _stream(model, groups, S)
    return states + R * per_row + ring + ple + _stream_bytes(model, N, n, groups, S)


def mask_buffers(model, N: int, n: int, device):
    """the mask_mod's metadata buffers on the model, grown to hold N stream positions and n slots, and the mask_mod closure over
    them (one closure per allocation: flex compiles per closure) -> (buffers dict, mod)"""
    import torch

    buf = getattr(model, "_xmask", None)
    if buf is None or buf["N"] < N or buf["n"] < n:
        N_a = max(N, buf["N"] if buf else 0)
        n_a = max(n, buf["n"] if buf else 0)
        N_a = -(-N_a // 8192) * 8192
        n_a = -(-n_a // 64) * 64
        kgrp = torch.full((N_a,), -1, dtype=torch.int32, device=device)  # a prefix position's group, else -1
        kslot = torch.full((N_a,), -1, dtype=torch.int32, device=device)  # a region position's slot, else -1
        qgrp = torch.full((n_a,), -1, dtype=torch.int32, device=device)  # a slot's group
        kq = torch.zeros(n_a, dtype=torch.int32, device=device)  # a slot's current token: its stream position
        dense = torch.ones(n_a, dtype=torch.bool, device=device)  # the slot's query attends every visible key
        table = torch.zeros((n_a, N_a), dtype=torch.bool, device=device)  # else the indexer's selection per slot
        qslot = torch.zeros(128 * 2 * n_a, dtype=torch.int32, device=device)  # a query row's slot (unused rows: slot 0)

        def mod(b, h, q, k):
            s = qslot[q]
            return (((kgrp[k] == qgrp[s]) & (kgrp[k] >= 0)) | ((kslot[k] == s) & (k <= kq[s]))) & (dense[s] | table[s, k])

        buf = model._xmask = {
            "N": N_a, "n": n_a, "kgrp": kgrp, "kslot": kslot, "qgrp": qgrp, "kq": kq, "dense": dense, "table": table,
            "qslot": qslot, "mod": mod,
        }  # fmt: skip
    return buf, buf["mod"]


class Decoder(decode.Decoder):
    """decode.Decoder (the search, the K/V buffers of the attention layers) plus the recurrent layers' state, the conv rings and
    the PLE ring; the step on the fast path's kernels"""

    def __init__(self, scorer, groups: list[decode.Group]):
        import torch

        # the captured K/V go into this decoder's stream, not decode.Decoder's padded buffers: taken off the groups first
        kv = [(dict(g.prefix_kv), [dict(p[1]) for p in g.prompts]) for g in groups]
        for g in groups:
            g.prefix_kv = {}
            for p in g.prompts:
                p[1].clear()
        super().__init__(scorer, groups)
        m, dev = scorer.model, scorer.device
        if m.f is None:
            raise RuntimeError("qwen4: decoding runs the fast path's kernels (Qwen4Options.mode i8)")
        self.m = m
        tc = m.tc
        G, Q, S = len(groups), self.Q, self.S
        n = G * Q
        self.n = n
        self.gdn = _gdn_layers(m)
        self.gdn_pos = {li: x for x, li in enumerate(self.gdn)}
        la0 = m.layers[self.gdn[0]].mixer
        hk, hv, dk, dv, cd = la0.hk, la0.hv, la0.dk, la0.dv, la0.conv_dim
        self.scale = dk**-0.5
        n_g = len(self.gdn)
        # the prefix states [layers, G, hv, dk, dv] fp32, read by slot -> group (the captures freed as they are copied)
        self.h0 = torch.empty((n_g, G, hv, dk, dv), dtype=torch.float32, device=dev)
        for x, li in enumerate(self.gdn):
            for gi, g in enumerate(groups):
                self.h0[x, gi].copy_(g.extra["state"].pop(li))
        self.h0_idx = torch.arange(n, device=dev) // Q
        # row caches per recurrent layer: the templates' rows (per prompt), then per slot its prompt's max_tokens + 1 generated
        # rows (one row for a slot past a group's prompts): a chunk's number slots next to a generated one do not pay its length
        t0: dict[tuple[int, int], int] = {}
        r = 0
        slot_S = np.ones(n, np.int64)
        for gi, g in enumerate(groups):
            for j, (p, _, T, _) in enumerate(g.prompts):
                t0[(gi, j)] = r
                r += T
                slot_S[gi * Q + j * ex.BEAM : gi * Q + (j + 1) * ex.BEAM] = p.max_tokens + 1
        self.gen0 = r
        gen_off = np.concatenate([[0], np.cumsum(slot_S)[:-1]])
        R = r + int(slot_S.sum())
        dt = torch.bfloat16
        self.cq = torch.zeros((n_g, R, hk * dk), dtype=dt, device=dev)
        self.ck = torch.zeros((n_g, R, hk * dk), dtype=dt, device=dev)
        self.cv = torch.zeros((n_g, R, hv * dv), dtype=dt, device=dev)
        self.cg = torch.zeros((n_g, R, hv), dtype=torch.float32, device=dev)
        self.cb = torch.zeros((n_g, R, hv), dtype=dt, device=dev)
        for gi, g in enumerate(groups):
            for j, tm in enumerate(g.extra["tmpl"]):
                T = g.prompts[j][2]
                if not T:
                    continue
                a = t0[(gi, j)]
                for x, li in enumerate(self.gdn):
                    q, k, v, gg, bb = tm["tok"][li]
                    self.cq[x, a : a + T] = q.reshape(T, -1).to(dt)
                    self.ck[x, a : a + T] = k.reshape(T, -1).to(dt)
                    self.cv[x, a : a + T] = v.reshape(T, -1).to(dt)
                    self.cg[x, a : a + T] = gg.float()
                    self.cb[x, a : a + T] = bb.to(dt)
        # per slot: its template rows [t0, t0 + T) and its prompt (slots past a group's prompts have none)
        slot_T = np.zeros(n, np.int64)
        slot_t0 = np.zeros(n, np.int64)
        prompt_of_slot = np.zeros(n, np.int64)
        p = 0
        for gi, g in enumerate(groups):
            for j, (_, _, T, _) in enumerate(g.prompts):
                sl = slice(gi * Q + j * ex.BEAM, gi * Q + (j + 1) * ex.BEAM)
                slot_T[sl], slot_t0[sl], prompt_of_slot[sl] = T, t0[(gi, j)], p
                p += 1
        self.slot_T = torch.from_numpy(slot_T).to(dev)
        self.slot_t0 = torch.from_numpy(slot_t0).to(dev)
        self.slot_S = torch.from_numpy(slot_S).to(dev)
        self.gen_rows = self.gen0 + torch.from_numpy(gen_off).to(dev)  # each slot's first generated row
        self.flat = torch.arange(int(slot_T.sum()) + int(slot_S.sum()), device=dev)  # the recurrence's rows at most
        # the generated rows' slot and offset in it (the reorder gathers a child's rows from its parent's, the same length within
        # a prompt)
        self.gen_slot = torch.repeat_interleave(torch.arange(n, device=dev), self.slot_S)
        self.gen_within = torch.arange(int(slot_S.sum()), device=dev) - torch.from_numpy(gen_off).to(dev)[self.gen_slot]
        self.R = R
        pos = torch.from_numpy(prompt_of_slot).to(dev)
        tmpls = [tm for g in groups for tm in g.extra["tmpl"]]
        # conv rings [layers, slots, 3, conv_dim]: the 3 pre-conv rows before the token (taps 3 back .. 1 back); the token's own
        # lands in pre_new during the step and the ring advances after it. Initially the template end's path predecessors (the
        # captured taps 2 back, 1 back and the end itself)
        self.ring = torch.zeros((n_g, n, 3, cd), dtype=dt, device=dev)
        self.pre_new = torch.zeros((n_g, n, cd), dtype=dt, device=dev)
        for x, li in enumerate(self.gdn):
            pre = torch.stack([tm["pre"][li] for tm in tmpls])  # [prompts, 4, conv_dim]
            self.ring[x] = pre[:, 1:4].to(dt)[pos]
        # the PLE layer: a ring of the previous conv inputs per slot (oldest first) and the last n-gram ids of each slot's path
        self.ple_li = m.ple_layer if 0 <= m.ple_layer < len(m.layers) else -1
        if self.ple_li >= 0:
            SH = tc.hc_count * tc.hidden_size
            rows = torch.stack([tm["ple"] for tm in tmpls])  # [prompts, depth, S H]
            self.ple_depth = rows.shape[1]
            self.ple_ring = rows.to(dt)[pos].contiguous()  # [slots, depth, S H]
            self.ple_new = torch.zeros((n, SH), dtype=dt, device=dev)
            self.hist = np.array([tm["tail"] for tm in tmpls], dtype=np.int64)[prompt_of_slot]  # [slots, ngram_size - 1]
            D = tc.ple_embed_dim
            self.ple_emb = torch.zeros((n, D), dtype=dt, device=dev)
            self.ple_host = torch.empty((n, D), dtype=dt).pin_memory()
            # the conv taps of a step's rows in the [ring rows | new rows] layout _ple builds: tap K - 1 is the new row itself,
            # tap K - 1 - j its ring row at distance j x dilation (the ring holds the depth previous conv inputs, oldest first)
            K, dil = tc.ple_conv_kernel_size, tc.ngram_size
            ar = torch.arange(n, device=dev)
            cols = [ar * self.ple_depth + (self.ple_depth - j * dil) for j in range(K - 1, 0, -1)] + [n * self.ple_depth + ar]
            self.ple_taps = torch.stack(cols, 1).contiguous()
        self.o_buf = torch.empty((R, hv, dv), dtype=dt, device=dev)
        self.x_in = torch.zeros((n, tc.hc_count * tc.hidden_size), dtype=torch.bfloat16, device=dev)
        # the conv taps of a step's rows in the [ring rows | new rows] layout _gdn builds: ring rows have no taps (index 4 n =
        # none), new row i reads its ring rows 3 i .. 3 i + 2 (3 back .. 1 back) and itself
        ar = torch.arange(n, device=dev)
        taps_new = torch.stack([3 * ar, 3 * ar + 1, 3 * ar + 2, 3 * n + ar], 1)
        self.conv_idx = torch.cat([torch.full((3 * n, 4), 4 * n, dtype=torch.int64, device=dev), taps_new]).contiguous()
        self._init_attention(groups, kv)
        del kv
        for g in groups:  # copied: free the captures
            g.extra = None
        self.graph = self.h_out = None

    def _rows(self):
        """the recurrence's rows this step, on the GPU from the step counter: per slot its template rows, then its generated rows
        0 .. step -> (idx [max rows] (entries past the end clamped into range, unread), cu [slots + 1])"""
        import torch
        import torch.nn.functional as F

        n = self.n
        L = self.slot_T + self._gen_step() + 1
        cu = F.pad(torch.cumsum(L, 0), (1, 0))
        slot = (torch.searchsorted(cu, self.flat, right=True) - 1).clamp(max=n - 1)
        within = self.flat - cu[slot]
        T = self.slot_T[slot]
        row = torch.where(within < T, self.slot_t0[slot] + within, self.gen_rows[slot] + within - T)
        return row.clamp(0, self.R - 1), cu

    def _gen_step(self):
        """each slot's generated row this step: the step, held at its last row once its prompt is past max_tokens (finished: its
        rows are computed, never read)"""
        import torch

        return torch.minimum(self.step_t, self.slot_S - 1)

    def _reorder(self, pidx) -> None:
        super()._reorder(pidx)
        n = self.n
        for li in self.att:  # the slots' regions (prefix tail, template, generated so far) follow their beams
            for t in (self.ks[li], self.vs[li]):
                view = t[:, :, self.N - n * self.rlen :].reshape(t.shape[0], t.shape[1], n, self.rlen, t.shape[3])
                view.copy_(view[:, :, pidx])
            if self.sparse:
                self.ik_own[li].copy_(self.ik_own[li][pidx])
        src = self.gen_rows[pidx[self.gen_slot]] + self.gen_within - self.gen0  # a child's rows from its parent's
        for t in (self.cq, self.ck, self.cv, self.cg, self.cb):
            gen = t[:, self.gen0 :]
            for x in range(gen.shape[0]):  # layer by layer: the gather's temporary is one layer's rows
                gen[x].copy_(gen[x][src])
        self.ring.copy_(self.ring[:, pidx])
        if self.ple_li >= 0:
            self.ple_ring.copy_(self.ple_ring[pidx])
            self.hist = self.hist[pidx.cpu().numpy()]

    def _forward(self, tokens):
        """one decoding step -> hidden states [G, Q, hidden] after the final mixer: the embeddings into the static input (the
        streams), the new token's n-gram rows from the host table, the step, then the rings advance"""
        import torch

        m = self.m
        S_hc = m.tc.hc_count
        self.tok_buf.copy_(tokens)
        flat = tokens.reshape(-1)
        ids = flat.cpu().numpy()
        with torch.no_grad():
            table = m.embed_host  # the token embeddings: on the host (Qwen4Options.embed_host) or on the card
            emb = table[flat] if table.is_cuda else table[torch.from_numpy(ids)].to(self.sc.device, non_blocking=True)
            self.x_in.copy_(emb.repeat(1, S_hc))
            if self.ple_li >= 0:
                ng = m.ngram
                k = ng.ngram_size
                stream = np.concatenate([self.hist, ids[:, None]], 1).reshape(-1)  # per slot: its predecessors, then the token
                prev = np.arange(-1, stream.shape[0] - 1, dtype=np.int64)
                prev[::k] = -1
                rows = ng.ids(stream, prev)[k - 1 :: k]  # [slots, heads]
                self.ple_host.copy_(m.ple_table.gather(rows.reshape(-1)).view(self.n, -1))
                self.ple_emb.copy_(self.ple_host, non_blocking=True)
            common = self._prepare_mask()
            if not m._options.decode_graphs or not common:
                out = self._step_once()
            elif self.graph is not None:
                self.graph.replay()
                out = self.h_out
            else:
                # the stream, the kernels' first loads and the graph's private pool take device memory outside the allocator: the
                # scoring pass's cached blocks go back to the device first
                torch.cuda.synchronize(self.sc.device)
                torch.cuda.empty_cache()
                side = torch.cuda.Stream(self.sc.device)
                side.wait_stream(torch.cuda.current_stream(self.sc.device))
                with torch.cuda.stream(side):
                    self._step_once()  # warm-up (compilations, autotuning: not inside the capture); idempotent
                torch.cuda.current_stream(self.sc.device).wait_stream(side)
                torch.cuda.synchronize(self.sc.device)
                torch.cuda.empty_cache()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.h_out = self._step_once()
                self.graph = g
                g.replay()
                out = self.h_out
            self.ring[:, :, :2] = self.ring[:, :, 1:].clone()
            self.ring[:, :, 2] = self.pre_new
            if self.ple_li >= 0:
                self.ple_ring[:, :-1] = self.ple_ring[:, 1:].clone()
                self.ple_ring[:, -1] = self.ple_new
                self.hist = np.concatenate([self.hist[:, 1:], ids[:, None]], 1)
        return out

    def _step_once(self):
        """the step on the static buffers (x_in, ple_emb, qpos, step_t) -> [G, Q, hidden]"""
        import torch

        from spinf_serve.models.qwen4moe import hc_kernels as hk
        from spinf_serve.models.qwen4moe.model import Layer

        m = self.m
        tc = m.tc
        S, eps = tc.hc_count, m.eps
        G, Q = len(self.groups), self.Q
        x = self.x_in
        pos = self.qpos.reshape(-1).float()
        f = pos[:, None] * m.inv_freq[None]
        e = torch.cat([f, f], -1)
        cos, sin = e.cos().to(x.dtype), e.sin().to(x.dtype)
        idx, cu = self._rows()
        rows_new = self.gen_rows + self._gen_step()
        self._step_positions()
        norm, inject_norm, inject_norm_moe = (
            (hk.norm8, hk.inject_norm8, hk.inject_norm_moe8) if m.hc_int8 else (hk.norm, hk.inject_norm, hk.inject_norm_moe)
        )
        layers = m.layers
        normed = norm(x, layers[0].attn_norm_w, S, eps)
        decode._CURRENT[0] = self
        try:
            for i, layer in enumerate(layers):
                nxt = layers[i + 1].attn_norm_w if i + 1 < len(layers) else m.mix_norm_w
                if layer.ple is not None:
                    x = x + self._ple(layer, x)
                    normed = norm(x, layer.attn_norm_w, S, eps)
                h, inj = layer.gated_residual(x, normed, "attn", m, m.f)
                if layer.kind == "linear_attention":
                    h = self._gdn(layer.mixer, self.gdn_pos[i], h, idx, cu, rows_new)
                else:
                    h = self._attn(layer.mixer, i, h, cos, sin)
                x, normed = inject_norm(x, h.contiguous(), inj, layer.mlp_norm_w, S, eps)
                h, inj = layer.gated_residual(x, normed, "mlp", m, m.f)
                y, sh_out, sgl = layer.moe.forward_fast(h, m.rows, m.f)
                if layer.moe.y_int8:
                    x, normed = inject_norm_moe(x, y[0], sh_out, sgl, inj, nxt, S, eps, sy=y[1])
                else:
                    x, normed = inject_norm_moe(x, y, sh_out, sgl, inj, nxt, S, eps)
            h, _ = Layer.gated_residual(m, x, normed, "mix", m, m.f)
        finally:
            decode._CURRENT[0] = None
        return h.reshape(G, Q, -1)

    def _ple(self, layer, x):
        """the PLE layer on the new tokens: the gate over the host-gathered n-gram rows (ple_emb), the dilated conv over the ring
        (taps at distances dilation, 2 dilation, .. behind the token) and the token's own input -> the addition to the streams;
        the scoring pass's compiled functions over [ring rows | new rows]"""
        import torch

        from spinf_serve.quant import rowgemm

        m = self.m
        f = m.f
        tc = m.tc
        w = layer.ple
        emb = self.ple_emb
        n = self.n
        v, vn = f.ple_gate(
            x, emb, rowgemm.linear(emb, w["key_proj"]), rowgemm.linear(emb, w["value_proj"]), w["norm_key"], w["norm_query"],
            w["norm_conv"], tc.hc_count, layer.eps,
        )  # fmt: skip
        self.ple_new.copy_(vn)
        ext = torch.cat([self.ple_ring.reshape(n * self.ple_depth, -1), vn])
        return f.ple_conv(v, ext, w["conv1d"], self.ple_taps)

    def _gdn(self, la, x, h, idx, cu, rows_new):
        """one recurrent layer on h [n, hidden] -> [n, hidden]: the in_proj, the conv over the ring and the token's own row, the
        recurrence from the prefix state over the slot's rows, the gated norm, the out_proj. The conv / norms / gates and the
        output's norm and quantization run the scoring pass's kernels (gdn_kernels) on the new rows: the same numbers as the
        scoring pass computes for the same token"""
        import torch

        from spinf_serve.models.qwen4moe import gdn_kernels
        from spinf_serve.models.qwen35 import gdn
        from spinf_serve.quant import i8gemm, rowgemm

        n = self.n
        y = la.in_proj(h)  # [n, conv_dim + hv dv]: q k v (pre-conv) then z
        ba = rowgemm.linear(h, la.in_proj_ba.w)  # [n, 2 hv]: b then a
        cd, hv, dv, hk, dk = la.conv_dim, la.hv, la.dv, la.hk, la.dk
        pre = y[:, :cd]
        self.pre_new[x].copy_(pre)
        # the conv kernel over [ring rows (3 per slot) | the new rows]: the new rows' taps are their ring rows and themselves
        ext = torch.cat([self.ring[x].reshape(3 * n, cd), pre.to(self.ring.dtype)])
        q, k, v = gdn_kernels.pre(ext, self.conv_idx, la.conv_wf, hk, hv, dk, dv)
        q, k, v = q[3 * n :], k[3 * n :], v[3 * n :]
        beta, g = gdn_kernels.gates(ba, la.A_log, la.dt_bias, hv)
        z = y[:, cd:]
        cq, ck, cv, cg, cb = self.cq[x], self.ck[x], self.cv[x], self.cg[x], self.cb[x]
        cq.index_copy_(0, rows_new, q.reshape(n, -1).to(cq.dtype))
        ck.index_copy_(0, rows_new, k.reshape(n, -1).to(ck.dtype))
        cv.index_copy_(0, rows_new, v.reshape(n, -1).to(cv.dtype))
        cg.index_copy_(0, rows_new, g.float())
        cb.index_copy_(0, rows_new, beta.to(cb.dtype))
        R = self.R
        gdn.recurrent(
            cq.view(1, R, hk, dk),
            ck.view(1, R, hk, dk),
            cv.view(1, R, hv, dv),
            cg.view(1, R, hv),
            cb.view(1, R, hv),
            self.scale,
            cu,
            n,
            h0=self.h0[x],
            h0_idx=self.h0_idx,
            idx=idx,
            o=self.o_buf[None],
        )
        o = self.o_buf[rows_new]  # [n, hv, dv]: the new tokens' outputs
        x8, sx = gdn_kernels.post_q(o.contiguous(), z, la.norm_w, la.eps)
        return i8gemm.gemm_blk(x8, sx, la.out_proj.q, la.out_proj.s)

    def _init_attention(self, groups, kv) -> None:
        """the K/V stream of the attention layers (module docstring): per group its full prefix blocks, per slot a region with the
        prefix tail, the template and room for S generated tokens; the mask metadata; the query blocks"""
        import torch

        from spinf_serve.packer import BLOCK

        m, dev = self.m, self.sc.device
        G, Q, S, n = len(groups), self.Q, self.S, self.n
        self.att = _attn_layers(m)
        at = m.layers[self.att[0]].mixer
        N, _, rlen, off, roff = _stream(m, groups, S)
        self.N, self.rlen = N, rlen
        P = np.array([g.P for g in groups], np.int64)
        nf = P // BLOCK
        tail = P - nf * BLOCK
        slot_g = np.arange(n) // Q
        slot_T = self.slot_T.cpu().numpy()
        slot_tail = tail[slot_g]
        # the region position of a slot's first generated token, its stream position, and the number of visible tokens before it
        self.slot_off = torch.from_numpy(slot_tail + slot_T).to(dev)
        self.kq_base = torch.from_numpy(roff + slot_tail + slot_T).to(dev)
        self._slot_vis0 = P[slot_g] + slot_T  # host: visible tokens after the template (the block rule of _mask)
        self._roff, self._slot_off_h = roff, slot_tail + slot_T
        self._slot_pblocks = [(int(off[g] // BLOCK), int(nf[g])) for g in slot_g]  # a slot's prefix blocks: (first, count)
        self._slot_g = slot_g
        # the copies into the stream: (destination, source) rows of one concatenation of the captured K (and V) rows per layer
        dst, src = [], []
        pre_off, tm_off = {}, {}
        o = 0
        for gi, g in enumerate(groups):
            pre_off[gi] = o
            o += g.P
        for gi, g in enumerate(groups):
            for j, (_, _, T, _) in enumerate(g.prompts):
                tm_off[(gi, j)] = o
                o += T
        for gi, g in enumerate(groups):
            k = int(nf[gi]) * BLOCK
            dst.append(off[gi] + np.arange(k))
            src.append(pre_off[gi] + np.arange(k))
            for j, (_, _, T, _) in enumerate(g.prompts):
                for b in range(ex.BEAM):
                    s = gi * Q + j * ex.BEAM + b
                    dst.append(roff[s] + np.arange(int(tail[gi])))
                    src.append(pre_off[gi] + k + np.arange(int(tail[gi])))
                    if T:
                        dst.append(roff[s] + int(tail[gi]) + np.arange(T))
                        src.append(tm_off[(gi, j)] + np.arange(T))
        dst_t = torch.from_numpy(np.concatenate(dst)).to(dev)
        src_t = torch.from_numpy(np.concatenate(src)).to(dev)
        self.ks, self.vs = {}, {}
        dt = torch.bfloat16
        for li in self.att:
            for which, store in ((0, self.ks), (1, self.vs)):
                parts = [kv[gi][0][li][which] for gi in range(G)]
                parts += [kv[gi][1][j][li][which] for gi, g in enumerate(groups) for j, (_, _, T, _) in enumerate(g.prompts) if T]
                cat = torch.cat(parts, 2)  # [1, hkv, rows, d]
                buf = torch.zeros((1, at.hkv, N, at.d), dtype=dt, device=dev)
                buf.index_copy_(2, dst_t, cat.index_select(2, src_t).to(dt))
                store[li] = buf
                del cat, parts
            for gi in range(G):
                kv[gi][0][li] = None
                for d in kv[gi][1]:
                    d.pop(li, None)
        # the step's queries: a block per group's slots (Q of them, several blocks past 128) plus one per slot alone this step
        self.nbq = G * -(-Q // QSLOTS) + n
        self.qs = torch.zeros((1, at.h, 128 * self.nbq, at.d), dtype=dt, device=dev)
        # the mask metadata (buffers on the model, one mask_mod closure per allocation)
        buf, self.mod = mask_buffers(m, N, n, dev)
        buf["kgrp"][:N].fill_(-1)
        buf["kslot"][:N].fill_(-1)
        for gi in range(G):
            buf["kgrp"][int(off[gi]) : int(off[gi]) + int(nf[gi]) * BLOCK] = gi
        for s in range(n):
            buf["kslot"][int(roff[s]) : int(roff[s]) + rlen] = s
        buf["qgrp"][:n] = torch.from_numpy(slot_g.astype(np.int32)).to(dev)
        buf["dense"][:n] = True
        self.kq = buf["kq"][:n]
        self.kq.copy_(self.kq_base.to(torch.int32))
        self._qslot = buf["qslot"]
        self._masks: dict = {}
        self._mask_key = None
        self.qrow = None  # the slots' query rows this step (set by _mask)
        self.dense = buf["dense"][:n]
        self.table = buf["table"][:n, :N]
        self.dense.fill_(True)
        # the block mask of the common step (no slot in a query block of its own): tables in fixed tensors (a CUDA graph reads
        # them), one BlockMask over them; the slots' query rows in a fixed tensor too
        self.nbq0 = G * -(-Q // QSLOTS)
        nbk = N // BLOCK
        self._mt = [
            torch.zeros((1, 1, self.nbq0), dtype=torch.int32, device=dev),
            torch.zeros((1, 1, self.nbq0, nbk), dtype=torch.int32, device=dev),
            torch.zeros((1, 1, self.nbq0), dtype=torch.int32, device=dev),
            torch.zeros((1, 1, self.nbq0, nbk), dtype=torch.int32, device=dev),
        ]
        self._qrow0 = torch.zeros(n, dtype=torch.int64, device=dev)
        self._bm0 = None
        self._vis0 = torch.from_numpy(self._slot_vis0).to(dev)
        self.limit = m.tc.indexer_dense_limit
        self.sparse = _sparse_possible(m, groups, S)
        if self.sparse:
            self._init_indexer(groups, at, P, nf, tail, slot_g, slot_T, off, roff)

    def _init_indexer(self, groups, at, P, nf, tail, slot_g, slot_T, off, roff) -> None:
        """the indexer's state for slots that can pass the dense limit: per attention layer the prefixes' raw keys [G, Pmax, D]
        and their complete groups pooled, normed and rotated [G, Pmax // ratio, D]; per slot the raw keys of its template and
        generated tokens [n, Tmax + S, D] (the template's captured, the rest written by the steps); the path index -> stream
        position mapping of each slot"""
        import torch

        from spinf_serve.models.qwen4moe.model import rms_norm, rope
        from spinf_serve.packer import BLOCK

        m, dev = self.m, self.sc.device
        G, Q, S, n = len(groups), self.Q, self.S, self.n
        D, ratio = at.id, at.ratio
        dt = torch.bfloat16
        Pmax = int(P.max())
        self.own_len = int(slot_T.max()) + S
        self.ik_pre, self.ik_own, self.kpre = {}, {}, {}
        npre = P // ratio
        self.npre_max = int(npre.max())
        for li in self.att:
            layer = m.layers[li].mixer
            pre = torch.zeros((G, Pmax, D), dtype=dt, device=dev)
            kp = torch.zeros((G, self.npre_max, D), dtype=dt, device=dev)
            for gi, g in enumerate(groups):
                raw = g.extra["ik_prefix"][li]  # [P, D]
                pre[gi, : g.P] = raw
                nb = int(npre[gi])
                pooled = raw[: nb * ratio].reshape(nb, ratio, D).float().mean(1).to(raw.dtype)
                fb = (torch.arange(nb, device=dev) * ratio).float()[:, None] * m.inv_freq[None]
                eb = torch.cat([fb, fb], -1)
                kp[gi, :nb] = rope(rms_norm(pooled, layer.idx_k_norm_w, layer.eps)[:, None], eb.cos().to(dt), eb.sin().to(dt))[:, 0]
            own = torch.zeros((n, self.own_len, D), dtype=dt, device=dev)
            for gi, g in enumerate(groups):
                for j, (_, _, T, _) in enumerate(g.prompts):
                    if T:
                        own[gi * Q + j * ex.BEAM : gi * Q + (j + 1) * ex.BEAM, :T] = g.extra["tmpl"][j]["ik"][li]
            self.ik_pre[li], self.ik_own[li], self.kpre[li] = pre, own, kp
        self.slot_g_t = torch.from_numpy(slot_g).to(dev)
        self.slot_P = torch.from_numpy(P[slot_g]).to(dev)
        self.slot_npre = torch.from_numpy(npre[slot_g]).to(dev)
        self.slot_F = torch.from_numpy(nf[slot_g] * BLOCK).to(dev)  # a slot's prefix positions below F are in the full blocks
        self.slot_offg = torch.from_numpy(off[slot_g]).to(dev)
        self.roff_t = torch.from_numpy(roff).to(dev)
        self.own_rows = self.slot_T  # the own buffer's row of the token at step t is T + t
        # the tail of a slot's path (from its first incomplete prefix group on): at most ratio - 1 prefix tokens + own_len
        self.ntail = -(-(ratio - 1 + self.own_len) // ratio) * ratio
        self.ar_tail = torch.arange(self.ntail, device=dev)
        self.ar_n = torch.arange(n, device=dev)
        self._true = torch.ones((), dtype=torch.bool, device=dev)

    def _select(self, at, li, h, cos, sin) -> None:
        """the indexer of layer li for every slot (static shapes: a CUDA graph replays the step): the new tokens' raw keys into
        the own buffers, then per slot the groups' scores, the top groups and the incomplete tail into the selection table
        (stream positions). A slot under the limit gets a row too, which the mask never reads (dense[s]); a slot with fewer than
        `top` complete groups selects padding groups, whose positions are clamped to its own region"""
        import math

        import torch

        from spinf_serve.models.qwen4moe.model import fixed_rows_linear, rms_norm, rope

        m = self.m
        n, D, ratio, top = self.n, at.id, at.ratio, at.top
        dev = h.device
        qk = fixed_rows_linear(h, at.idx_w, m.rows)
        raw = qk[:, at.ih * D :]  # [n, D]
        own = self.ik_own[li]
        own[self.ar_n, self.own_rows + self.step_t] = raw
        iq = rms_norm(qk[:, : at.ih * D].reshape(n, at.ih, D), at.idx_q_norm_w, at.eps)
        iq = rope(iq, cos, sin)  # [n, ih, D]
        vis = self._vis0 + self.step_t + 1  # tokens on the path (the new one included)
        P, npre = self.slot_P, self.slot_npre
        # the tail of the path from the first incomplete prefix group: raw keys gathered from the prefix / own buffers
        pi = npre[:, None] * ratio + self.ar_tail[None]  # [n, ntail] path indices
        in_pre = pi < P[:, None]
        valid = pi < vis[:, None]
        pre_rows = torch.where(in_pre & valid, pi, torch.zeros_like(pi))
        own_rows = torch.where(~in_pre & valid, (pi - P[:, None]).clamp(min=0), torch.zeros_like(pi))
        tail = torch.where(in_pre[..., None], self.ik_pre[li][self.slot_g_t[:, None], pre_rows], own[self.ar_n[:, None], own_rows])
        tail = tail * valid[..., None]
        nbt = self.ntail // ratio
        pooled = tail.reshape(n, nbt, ratio, D).float().mean(2).to(tail.dtype)  # [n, nbt, D]
        gb = npre[:, None] + torch.arange(nbt, device=dev)[None]  # the tail groups' ids
        fb = (gb * ratio).float()[..., None] * m.inv_freq[None, None]
        eb = torch.cat([fb, fb], -1).reshape(n * nbt, -1)
        kt = rope(rms_norm(pooled.reshape(n * nbt, D), at.idx_k_norm_w, at.eps)[:, None], eb.cos().to(tail.dtype), eb.sin().to(tail.dtype))
        kt = kt.reshape(n, nbt, D)
        kp = self.kpre[li][self.slot_g_t]  # [n, npre_max, D]
        s_pre = torch.relu(torch.einsum("shd,sbd->shb", iq.float(), kp.float())).sum(1) / math.sqrt(D)
        s_tail = torch.relu(torch.einsum("shd,sbd->shb", iq.float(), kt.float())).sum(1) / math.sqrt(D)
        nb = vis // ratio  # complete groups, all visible to the new token
        ar_pre = torch.arange(kp.shape[1], device=dev)[None]
        s_pre = torch.where(ar_pre < npre[:, None], s_pre, -1.0)
        s_tail = torch.where(gb < nb[:, None], s_tail, -1.0)
        scores = torch.cat([s_pre, s_tail], 1)  # group ids ascending along the row: ties keep the earlier group
        gids = torch.cat([ar_pre.expand(n, -1), gb], 1)
        order = torch.sort(scores, dim=1, descending=True, stable=True).indices[:, :top]
        sel = gids.gather(1, order)  # [n, top]
        tok = (sel[..., None] * ratio + torch.arange(ratio, device=dev)).reshape(n, -1)  # path indices
        tail_tok = nb[:, None] * ratio + torch.arange(ratio, device=dev)[None]  # the incomplete tail
        allp = torch.cat([tok, tail_tok], 1)
        # path index -> stream position: the prefix's full blocks, else the slot's region. A tail index past the token repeats the
        # first selected token's position (a slot past the limit has more complete groups than `top`: no padding group); a dense
        # slot's row may hold anything in range, the mask never reads it
        F = self.slot_F[:, None]
        pos = torch.where(allp < F, self.slot_offg[:, None] + allp, self.roff_t[:, None] + allp - F)
        pos = torch.where(allp < vis[:, None], pos, pos[:, :1]).clamp_(0, self.N - 1)
        self.table.zero_()
        self.table.index_put_((self.ar_n[:, None].expand_as(pos), pos), self._true)  # a device scalar: no host copy in a graph

    def _step_positions(self) -> None:
        """the step's token positions in the stream (kq) and the dense flags (the token's path index under the limit) from the
        step counter"""
        self.kq.copy_((self.kq_base + self.step_t).to(self.kq.dtype))
        if self.sparse:
            self.dense.copy_(self._vis0 + self.step_t < self.limit)

    def _prepare_mask(self) -> bool:
        """before a step: the block mask and the slots' query rows for it (module docstring): a group's slots in shared query
        blocks listing its prefix blocks and their region blocks up to their tokens, all partial; a slot at a block multiple in a
        block of its own, the last region block partial and the rest full. The common pattern goes into the fixed tensors (the
        graph's) when it changes; a pattern with a slot alone gets its own BlockMask (cached) -> whether the step can replay
        the graph"""
        import torch
        from torch.nn.attention.flex_attention import BlockMask

        from spinf_serve.packer import BLOCK

        step = self.step
        vis = self._slot_vis0 + step + 1
        last = (self._roff + self._slot_off_h + step) // BLOCK
        alone = (vis % BLOCK == 0) & (vis - 1 < self.limit)  # past the limit the pass makes every block partial (qwen4.plan)
        key = (tuple(last.tolist()), tuple(alone.tolist()))
        if key == self._mask_key:
            return not alone.any()
        hit = self._masks.get(key)
        dev = self.sc.device
        if hit is None:
            n, G, Q = self.n, len(self.groups), self.Q
            nbk = self.N // BLOCK
            blocks: list[tuple[list[int], list[int], list[int]]] = []  # per query block: (slots, partial kv blocks, full kv blocks)
            for gi in range(G):
                shared = [s for s in range(gi * Q, (gi + 1) * Q) if not alone[s]]
                p0, pc = self._slot_pblocks[gi * Q]
                for a in range(0, max(len(shared), 1), QSLOTS):  # a group whose slots are all alone keeps (unread) blocks
                    ss = shared[a : a + QSLOTS]
                    kv = set(range(p0, p0 + pc))
                    for s in ss:
                        kv.update(range(int(self._roff[s] // BLOCK), int(last[s]) + 1))
                    blocks.append((ss, sorted(kv), []))
            for s in np.flatnonzero(alone):
                s = int(s)
                p0, pc = self._slot_pblocks[s]
                own = list(range(int(self._roff[s] // BLOCK), int(last[s]) + 1))
                blocks.append(([s], own[-1:], list(range(p0, p0 + pc)) + own[:-1]))
            nbq = len(blocks)
            pn = np.zeros(nbq, np.int32)
            pi = np.zeros((nbq, nbk), np.int32)
            fn = np.zeros(nbq, np.int32)
            fi = np.zeros((nbq, nbk), np.int32)
            qslot = np.zeros(128 * nbq, np.int32)
            qrow = np.zeros(n, np.int64)
            for b, (ss, Pt, F) in enumerate(blocks):
                pn[b], fn[b] = len(Pt), len(F)
                pi[b, : len(Pt)] = Pt
                fi[b, : len(F)] = F
                for r, s in enumerate(ss):
                    qslot[b * 128 + r] = s
                    qrow[s] = b * 128 + r
            hit = self._masks[key] = (pn, pi, fn, fi, qslot, qrow)
        pn, pi, fn, fi, qslot, qrow = hit
        self._qslot[: qslot.shape[0]].copy_(torch.from_numpy(qslot).to(dev))
        self._mask_key = key
        if not alone.any():
            assert pn.shape[0] == self.nbq0
            for t, a in zip(self._mt, (pn, pi, fn, fi), strict=True):
                t[0, 0].copy_(torch.from_numpy(a).to(dev))
            self._qrow0.copy_(torch.from_numpy(qrow).to(dev))
            if self._bm0 is None:
                self._bm0 = BlockMask.from_kv_blocks(
                    *self._mt, BLOCK_SIZE=BLOCK, mask_mod=self.mod, seq_lengths=(128 * self.nbq0, self.N), compute_q_blocks=False
                )
            self._bm, self.qrow = self._bm0, self._qrow0
            return True
        nbq = pn.shape[0]
        t = [torch.from_numpy(a).to(dev)[None, None] for a in (pn, pi, fn, fi)]
        self._bm = BlockMask.from_kv_blocks(
            t[0], t[1], t[2], t[3], BLOCK_SIZE=BLOCK, mask_mod=self.mod, seq_lengths=(128 * nbq, self.N), compute_q_blocks=False
        )
        self.qrow = torch.from_numpy(qrow).to(dev)
        return False

    def _attn(self, at, li, h, cos, sin):
        """one indexed-attention layer on h [n, hidden] -> [n, hidden]: the new token's K/V into the stream, its query into the
        slot's block, the scoring pass's flex kernel over the step's block mask, the output gate, the o_proj"""
        from spinf_serve.models.qwen4moe.model import FLEX_TILE

        f = self.m.f
        y = at.qkv_proj(h)
        # q [1, h, n, d], k / v [1, hkv, n, d] (normed, rotated), gate [n, h d]
        q, k, v, gate = f.attn_pre(y, cos, sin, at.q_norm_w, at.k_norm_w, at.h, at.hkv, at.d, at.eps)
        ks, vs = self.ks[li], self.vs[li]
        ks.index_copy_(2, self.kq.long(), k.to(ks.dtype))
        vs.index_copy_(2, self.kq.long(), v.to(vs.dtype))
        if self.sparse:
            self._select(at, li, h, cos, sin)
        bm = self._bm
        nq = bm.seq_lengths[0]
        qs = self.qs[:, :, :nq]
        qs.index_copy_(2, self.qrow, q.to(qs.dtype))
        out = self.m.flex(qs, ks, vs, block_mask=bm, scale=at.scale, enable_gqa=True, kernel_options=FLEX_TILE)
        return at.o_proj(f.attn_post(out.index_select(2, self.qrow), gate))
