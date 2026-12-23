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
reading a per-slot ring of the 3 previous pre-conv rows. An attention layer attends over (prefix | own template | own generated)
through decode._x_attention, the new K/V written into the decoder's buffers. The PLE layer gathers the new token's n-gram rows on
the host (the table lives there) and runs its dilated conv over a per-slot ring of the previous conv inputs. The residual is the
hc_count streams [slots, S H]; the final mixer gives the lm head its rows.

Not yet: the indexer's selection in decoding (a slot whose visible length would pass the dense limit is refused: Decoder.__init__),
CUDA graphs around the step.
"""

import numpy as np

from spinf_serve import decode
from spinf_serve import extract as ex


def _gdn_layers(model) -> list[int]:
    return [i for i, la in enumerate(model.layers) if la.kind == "linear_attention"]


def _sizes(model):
    """(recurrent layers, the first one's mixer, the PLE ring depth or 0, the streams' width S H)"""
    gdn = _gdn_layers(model)
    tc = model.tc
    depth = (tc.ple_conv_kernel_size - 1) * tc.ngram_size if 0 <= model.ple_layer < len(model.layers) else 0
    return gdn, model.layers[gdn[0]].mixer, depth, tc.hc_count * tc.hidden_size


def group_extra_bytes(model, g: decode.Group, S: int) -> int:
    """a group's decoder memory beyond its K/V: the prefix states, the recurrent row caches (template rows + S generated rows per
    slot), the conv rings and the PLE rings"""
    gdn, la, depth, SH = _sizes(model)
    n_g = len(gdn)
    states = n_g * la.hv * la.dk * la.dv * 4
    per_row = n_g * ((2 * la.hk * la.dk + la.hv * la.dv) * 2 + la.hv * 6)
    J = len(g.prompts)
    slots = J * ex.BEAM
    rows = sum(T for _, _, T, _ in g.prompts) + slots * S
    ring = slots * n_g * 4 * la.conv_dim * 2
    ple = slots * (depth + 1) * SH * 2
    return states + rows * per_row + ring + ple


def chunk_extra_bytes(model, groups: list[decode.Group]) -> int:
    """a chunk's decoder memory beyond its K/V, as Decoder.__init__ allocates it for groups decoded together (decode.chunk_bytes
    takes the result): the states per group, the row caches over the padded rows R, the rings per slot"""
    gdn, la, depth, SH = _sizes(model)
    n_g = len(gdn)
    G = len(groups)
    J = max(len(g.prompts) for g in groups)
    S = max(p.max_tokens for g in groups for p, *_ in g.prompts) + 1
    n_slots = G * J * ex.BEAM
    R = sum(T for g in groups for _, _, T, _ in g.prompts) + n_slots * S
    states = n_g * G * la.hv * la.dk * la.dv * 4
    per_row = n_g * ((2 * la.hk * la.dk + la.hv * la.dv) * 2 + la.hv * 6) + la.hv * la.dv * 2  # cq ck cv cg cb, o_buf
    ring = n_g * n_slots * 4 * la.conv_dim * 2  # ring (3 rows) + pre_new
    ple = n_slots * (depth + 1) * SH * 2
    return states + R * per_row + ring + ple


class Decoder(decode.Decoder):
    """decode.Decoder (the search, the K/V buffers of the attention layers) plus the recurrent layers' state, the conv rings and
    the PLE ring; the step on the fast path's kernels"""

    def __init__(self, scorer, groups: list[decode.Group]):
        import torch

        super().__init__(scorer, groups)
        m, dev = scorer.model, scorer.device
        if m.f is None:
            raise RuntimeError("qwen4: decoding runs the fast path's kernels (Qwen4Options.mode i8)")
        self.m = m
        tc = m.tc
        G, Q, S = len(groups), self.Q, self.S
        n = G * Q
        self.n = n
        limit = tc.indexer_dense_limit
        for g in groups:
            for _, _, T, _ in g.prompts:
                if limit < g.P + T + S:
                    raise NotImplementedError(
                        f"qwen4: a slot would see {g.P + T + S} tokens, past the indexer's dense limit ({limit}): the indexer's "
                        f"selection is not decoded yet"
                    )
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
        # row caches per recurrent layer: the templates' rows (per prompt), then S generated rows per slot
        t0: dict[tuple[int, int], int] = {}
        r = 0
        for gi, g in enumerate(groups):
            for j, (_, _, T, _) in enumerate(g.prompts):
                t0[(gi, j)] = r
                r += T
        self.gen0 = r
        R = r + n * S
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
        self.gen_rows = self.gen0 + torch.arange(n, device=dev) * S
        self.flat = torch.arange(int(slot_T.sum()) + n * S, device=dev)  # the recurrence's rows at most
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
        for g in groups:  # copied: free the captures
            g.extra = None

    def _rows(self):
        """the recurrence's rows this step, on the GPU from the step counter: per slot its template rows, then its generated rows
        0 .. step -> (idx [max rows] (entries past the end clamped into range, unread), cu [slots + 1])"""
        import torch
        import torch.nn.functional as F

        n, S = self.n, self.S
        L = self.slot_T + self.step_t + 1
        cu = F.pad(torch.cumsum(L, 0), (1, 0))
        slot = (torch.searchsorted(cu, self.flat, right=True) - 1).clamp(max=n - 1)
        within = self.flat - cu[slot]
        T = self.slot_T[slot]
        row = torch.where(within < T, self.slot_t0[slot] + within, self.gen0 + slot * S + within - T)
        return row.clamp(0, self.R - 1), cu

    def _reorder(self, pidx) -> None:
        super()._reorder(pidx)
        n, S = self.n, self.S
        for t in (self.cq, self.ck, self.cv, self.cg, self.cb):
            gen = t[:, self.gen0 :].reshape(t.shape[0], n, S, -1)
            for x in range(gen.shape[0]):  # layer by layer: the gather's temporary is one layer's rows
                gen[x].copy_(gen[x][pidx])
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
            out = self._step_once()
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
        rows_new = self.gen_rows + self.step_t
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

    def _attn(self, at, li, h, cos, sin):
        """one indexed-attention layer on h [n, hidden] -> [n, hidden]: the new token's K/V into the decoder's buffers, attention
        over (prefix | own template | own generated) (decode._x_attention), the output gate, the o_proj"""
        G, Q = len(self.groups), self.Q
        n = self.n
        f = self.m.f
        y = at.qkv_proj(h)
        # q [1, h, n, d], k / v [1, hkv, n, d] (normed, rotated), gate [n, h d]
        q, k, v, gate = f.attn_pre(y, cos, sin, at.q_norm_w, at.k_norm_w, at.h, at.hkv, at.d, at.eps)
        kk = k[0].reshape(at.hkv, G, Q, at.d).permute(1, 0, 2, 3).unsqueeze(3)
        vv = v[0].reshape(at.hkv, G, Q, at.d).permute(1, 0, 2, 3).unsqueeze(3)
        self.gk[li].index_copy_(3, self.step_t, kk.to(self.gk[li].dtype))
        self.gv[li].index_copy_(3, self.step_t, vv.to(self.gv[li].dtype))
        query = q[0].reshape(at.h, G, Q, at.d).permute(1, 0, 2, 3)  # [G, H, Q, d]
        o, _ = decode._x_attention(None, query, ("x", li), None, None, scaling=at.scale)  # [G, Q, H, d]
        return at.o_proj(f.attn_post(o.reshape(n, at.h, at.d).transpose(0, 1)[None], gate))
