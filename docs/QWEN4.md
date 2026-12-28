# The Qwen4 MoE stack: Qwen4-35B-A3B on one 24 GB card

This document records the port of Qwen4-35B-A3B, a mixture-of-experts model, to spinf-serve, section by section as it was
built (the summary is [qwen4-35b-a3b.md](qwen4-35b-a3b.md)). **Status: the whole model runs on
one 24 GB card through two batch-invariant paths: the slow reference path (§4: plain bf16 GEMMs in fixed row chunks, experts
dequantized per hit, 2,400 tokens/s) and the fast path (§10: a grouped W4A8 Triton kernel for the experts, block-scaled int8
GEMMs for the dense projections, the elementwise work compiled). The log-probs agree with vLLM's only to the precision the model
itself allows (mean |Δ log-prob| 0.83, 85 % of argmax decisions on the slow path), which is far from the 0.1 / 99 % gate of the
plan: §6 shows why no bf16 implementation can do better and what the gate has to become (task-level, §10.5). The fast path
computes 21.8k packed tokens/s through the server on the decider100 job list after the third kernel round (§12; 18.8k after
the second, §11; 1.5x vLLM's pure-compute rate, 1.8-2.0x vLLM in wall time on the same list, short of the 23k computed
tokens/s aimed at), bit-identical across batch compositions, and equal to the slow path on the eleven task-level sets within
the model's own noise (§10.5, §12.5). Extraction and generation decode through the scoring pass's own kernels, bit-identical
to it (§14, 0.1.8).** Images and video are not written. The manifest `spinf/qwen4-35b-a3b-int4` pins the published
checkpoint's revision; the stack ships since 0.1.4. The code is `models/qwen4moe/` (`config.py`,
`weights.py`, `hc.py`, `ple.py`, `moe.py`, `indexer.py` on the host; `model.py` the GPU model; `qwen4.py` the Stack); the tests
`tests/test_qwen4_*.py` (`test_qwen4_gpu.py` opt-in, on the checkpoint); the measurement script `scripts/qwen4_score.py`.

References: the Qwen4-Exp transformers port (`modeling_qwen4_exp.py`, `configuration_qwen4_exp.py`) and vLLM's `qwen4_exp`
model (its PLE table loader), both Apache-2.0, read for the semantics; the code here is our own implementation of the same math.
The numbers in this document were measured in December 2026 on an RTX 4090 (torch 2.14, triton 3.8) with our int4 / int8 / fp8
checkpoint; the vLLM reference log-probs come from vLLM serving the same checkpoint, with the same chat frame, one option at a
time.

## 1. The architecture

40 layers in a 3 + 1 pattern: three **Gated DeltaNet** layers (`linear_attention`: 16 key heads x 128, 32 value heads x 128,
a 4-tap causal conv, the same state shape as Qwen3.5's, so `models/qwen35/gdn.py` applies) then one **indexed attention** layer
(`indexed_attention`, written `full_attention` in some configs: 16 query heads with a **sigmoid** output gate, 2 KV heads,
head_dim 256, rope on the first 64 dims, theta 1e7). Hidden 2048, vocabulary 248,320, untied lm head, bf16 everywhere that is
not quantized. A vision tower and an MTP head sit in the checkpoint and are ignored.

Differences from the Qwen3.5 stack that the port has to carry:

- **Every layer's MLP is a MoE**: a softmax router over 256 experts, top-8 renormalised (`norm_topk_prob`), experts of
  intermediate size 512 (gate / up / down), plus one shared expert (intermediate 512) gated by `sigmoid(x w)`. `moe.py`.
- **Hyper-connections**: the residual is 4 streams of 2048 (`[T, 8192]`, the embedding repeated 4 times at the start). Before each
  block a `GatedResidual` norms every stream (RMS per stream, `(1 + w)`), computes a per-stream-and-channel mix weight through a
  rank-256 bottleneck (`sigmoid(up(silu(down(normed) / 4)))`) and gives the block the mean over streams of `mix x normed`; after the
  block the output is injected into each stream with weight `2 sigmoid(inject(normed) / 4)`. The final `hyper_connection_mixer`
  (no injection) replaces the final norm. There is no `model.norm.weight` in the checkpoint. `hc.py`.
- **The GDN output gate is a sigmoid** (`output_gate_type: sigmoid`), where Qwen3.5 uses silu: `norm(o) x sigmoid(z)`. The
  qwen35 `GatedDeltaNet.forward` (and its fused `split_gdn_in` epilogue) cannot be reused as is.
- **PLE, a per-layer n-gram embedding**, ahead of layer 1 (`ple_layer_ids: [2]`, one-indexed). Each token hashes its bigram and
  trigram along its path into 8 heads each (16 table rows of 128 = a 2048-wide embedding), with int64 wraparound multiplies,
  XOR, mod a prime per head; the context resets at EOS (248044) and a path shorter than the n-gram reads EOS. The rows gate a
  value into every residual stream (signed-square-root gate), then a depthwise conv of kernel 4 and dilation 3 along the path
  (taps at distances 9, 6, 3, 0) is added. `ple.py`.
- **The indexer** of the attention layers selects which keys a query attends to: the keys a query may see are grouped in
  blocks of 4 consecutive visible tokens, each block's raw indexer keys averaged in fp32, RMS-normed and rotated at the block's
  first position; the query's 4 indexer heads (normed, rotated at the query's position) score every block as
  `sum over heads of relu(q . k) / sqrt(128)`; the top 512 blocks plus the incomplete tail are selected. With at most
  2051 visible tokens everything is selected: dense attention. `indexer.py`.

## 2. The checkpoint and its quantization

`spinf/qwen4-35b-a3b-int4` (not yet uploaded): our GPTQ copy of `Qwen/Qwen4-35B-A3B`, gptqmodel 7.15, `checkpoint_format gptq`
(v1), symmetric, no act-order, 125,017 tensors, 44.9 GB.

| tensors | format | layout as stored | as the engine keeps it |
|---|---|---|---|
| routed experts (40 x 256 x gate / up / down) | int4, group 64 | `qweight` int32 `[in/8, out]`, `scales` fp16 `[in/64, out]`, `qzeros` all `0x77777777`, `g_idx = in // 64` | per layer `[256, 1024, 1024]` uint8 nibbles (gate rows then up) + `[256, 1024, 32]` fp16; down `[256, 2048, 256]` + `[256, 2048, 8]` |
| GDN `in_proj_qkv` / `in_proj_z` / `out_proj`, attention `q/k/v/o_proj`, shared expert gate / up / down | int8, group 128 (the `dynamic` rule) | `qweight` int32 `[in/4, out]`, `scales` fp16 `[in/128, out]`, `qzeros` all `0x7F7F7F7F` | `[out, in]` int8 (stored value minus 128) + `[out, in/128]` fp16 |
| PLE table | fp8 e4m3, one fp32 global scale (0.005126953125) | 128 shards `ngram_embedding.shard_i.weight` of 1,250,028 x 128 in 11 files (`model-ngram-fp8-*`) | memory-mapped; rows gathered per token, `fp8 x scale` in fp32 then bf16 (exact: both factors fit bf16) |
| everything else (embeddings, lm head, norms, router, hyper-connections, PLE projections, indexer, GDN a/b/conv) | bf16 | | |

Facts read from the tensors (`tests/test_qwen4_checkpoint.py`, layers 0, 1, 3): the int8 quantizer uses the full range, about
0.2 % of the stored int8 values are -128 (so the dequantization is `s (q - 128)` over `[-128, 127]`, not `[-127, 127]`); the
int4 nibbles are centred on 8 with the top level 15 twice as frequent as level 1 (the `[-8, 7]` grid clips at +7); dequantized
weights have an rms of 0.017-0.028 and a largest value of 3.4 (`in_proj_qkv`), 1.6 (`out_proj`), below 1.0 for the experts.
The PLE constants stored in the checkpoint (`layer_multipliers` = 23703573157769, 20109073645365, 8052911324071; the 16 head
primes 10,000,019 ... 10,000,339) equal our derivation from the config (seed 1234, splitmix64, the primes after 9,999,999); the
table has 160,003,086 live rows padded to 160,003,584 (a multiple of 512), i.e. 128 shards of 1,250,028.

On-card budget, measured (§4): the 40 layers and the lm head take **18.93 GiB** (experts as packed nibbles + fp16 scales, the int8
dense projections as int8 + scales, dequantized per call, everything else bf16); the peak with `token_budget 8192` is 20.97 GiB.
The PLE table (20 GB in fp8) stays on the host, memory-mapped; the embedding table (1 GB bf16) too.

## 3. What is implemented (CPU, tested)

- `config.py`: `Qwen4Config` from `config.json` (`text_config`; `full_attention` normalised to `indexed_attention`) and
  `QuantLayout` from `quantization_config` (the dense rule parsed from the `dynamic` entry). `is_qwen4` detects
  `model_type qwen4_moe / qwen4_moe_text`; the family `qwen4moe` is registered; manifest format `gptq-int4-g64-int8-g128`.
- `weights.py`: `unpack_gptq` (checked against a literal packing for 4 and 8 bits), the `qzeros` and `g_idx` checks, `dequant`
  (fp32 product, one bf16 rounding, as the Qwen3.5 stack), the engine's nibble layout, `Checkpoint.expert / stack_experts / int8`,
  `PLETable` (mmap per shard file, `gather(ids)` for any id order, bounds-checked). On the real checkpoint: stacking the 256
  experts of a layer takes 1.7 s on the CPU; 4,096 random table rows gather in 11 ms cold / 2 ms warm, the 32,000 rows of 2,000
  tokens in 38 ms; rows have rms 0.246 and no zero rows among the samples; the gathered rows equal a direct `safetensors` read
  of the shard tensors times the scale.
- `ple.py`: `NGramHash.ids` (numpy, path predecessors or a plain sequence) equals a literal transcription of the reference
  (`_shift_right_ignore_eos` + XOR + remainder) on random sequences with EOS tokens, including the largest ids where the
  multiply wraps; along a packed tree each branch hashes as prefix + branch; `conv_taps` for the dilated conv along the path;
  `ple_forward` equals a transcription of `Qwen4ExpTextPLELayer` (fp32 exact; bf16 within 3 % of the max: the conv here
  accumulates in fp32, the reference in bf16).
- `hc.py`: `gated_residual` / `inject` bit-identical to a transcription of `Qwen4ExpTextGatedResidual` in fp32 and bf16.
- `moe.py`: `route` matches the reference softmax -> top-k -> renormalise -> dtype on random logits; ties resolved by a stable
  sort (lower expert first; the reference's `torch.topk` leaves ties unspecified); `moe_forward` matches the reference loop to
  1e-4 in fp32 (fixed slot-order sum vs the reference's `index_add_` in expert order).
- `indexer.py`: `selection` reproduces the reference loop's selected set on a 41-token causal example (budget 12, a hidden
  token) for every query without a score tie, and the same selected scores where blocks tie; the dense fallback below the
  limit; block pooling, tail and rope conventions.

## 4. The GPU path (`model.py`, `qwen4.py`): what runs, and how fast

This section describes the slow reference path (`Qwen4Options.mode bf16`); the fast path, the default, replaces its kernels and
is described in §10. Loading, the Scorer's driving, the GDN / attention / indexer semantics and the invariance argument are shared.

`Qwen4MoeStack.build` loads the checkpoint onto the card layer by layer (`build_model`; 68 s cold, 37 s when the files are in the
page cache; 2 layers in 3.5 s for the tests) and the Scorer drives it like the Qwen3.5 stack: the same packer, the same tree mask,
the same lm head on the fixed-rows path, the same `tree_plan` for the recurrent layers. What is specific:

- **Every GEMM runs in fixed row chunks** (`fixed_rows_linear`, `Qwen4Options.gemm_rows` 1024; the experts' GEMMs `moe_rows` 128):
  cuBLAS picks its kernel by the shape, so a row's result does not depend on how many rows the batch has or where the row sits.
  The int8 dense projections are dequantized to bf16 per call (`s (q - 128)` in fp32, one rounding; `dense_cache` keeps them,
  +1.4 GB); the experts' nibbles per hit expert (`Experts._dq`).
- **GDN** (`GatedDeltaNet`): q / k / v and z projections (int8), b and a (bf16, one GEMM), the 4-tap conv as tap-by-tap gathers
  along the path (`plan.conv`) in fp32, `beta = sigmoid(b)` in bf16, the decay in fp32, l2-normalised q / k, the qwen35 kernels
  (`gdn.chunked` for long segments, `gdn.recurrent` for the branches, states handed down the tree by index), the norm, and the
  **sigmoid** output gate. Against a naive fp32 recurrence the recurrent kernel is exact to 1e-5 (relative), the chunked one to
  4e-3.
- **Indexed attention** (`IndexedAttention`): q with its sigmoid gate from one projection, q / k norms, rope on 64 dims, flex
  attention over the tree mask with the compact rows scattered into the stream layout (`tree_attention`). A query that sees more
  than 2051 tokens attends to the indexer's selection: `qwen4.leaf_paths` finds the leaf paths past the limit on the host,
  `IndexedAttention.selection_mask` scores the 4-token groups on the card per path (fp32 pooled keys, RMS norm, rope at the
  group's first position, relu'd head sum / sqrt(128), top 512 by a stable sort, plus the incomplete tail) into an `[N, N]` bool
  table, and flex runs with the mask_mod `tree & (dense[q] | table[q, k])`. On a 2,607-token path the table equals the host
  reference (`indexer.selection`, §3) for every checked query. **The mask_mod is the same for every batch** (dense batches set
  every `dense` flag; `dense_mask`): a different mask_mod compiles another flex kernel, and the two round differently (§7).
- **MoE** (`MoE`): the router in bf16 (`moe.route`, stable ties), the rows sorted by expert, each hit expert's gate-up and down
  GEMMs on its rows (`silu(gate) x up` in bf16 as the reference), the 8 contributions of a row summed in fp32 by `index_add_` in
  ascending expert order (one expert at a time: no atomics on the same row), plus `sigmoid(x w) x` the int8 shared expert.
  `Qwen4Options.router_fp32` computes the router logits in fp32 instead (a research knob, §6).
- **PLE** at layer 1: the n-gram ids and the table rows are produced on the host in the Scorer's producer thread (`plan`:
  `NGramHash.ids` along the compact-row predecessors, `PLETable.gather`, the dilated conv taps), staged through pinned buffers
  (`stage`), and the gate and conv run on the card (`ple.ple_forward`, the conv tap by tap in fp32).
- **Hyper-connections** (`hc.gated_residual` / `inject`) with the fixed-row GEMMs; the final mixer replaces the final norm; the
  embedding is repeated over the 4 streams on the card.
- The tokenizer is the checkpoint's `tokenizer-compat/tokenizer.json` through `PreTrainedTokenizerFast` (`Stack.tokenizer`; no
  remote code), EOS `<|im_end|>` (248046) for the engine, no BOS. It carries the same vocabulary and added tokens as the root
  `tokenizer.json` (the merges are stored in another format): every one of the 220 parity prompts tokenizes identically with both.
- `Stack.extraction = False`: the service refuses extraction slots and skips the extraction warmup (`Scorer.extraction`); a
  request with questions only is served. `capture` raises `NotImplementedError`; `Layer.compile` is a no-op (the expert loop and
  the per-path indexer would graph-break everywhere).

Measured on the parity fixture (220 views, 87,058 packed tokens, `token_budget 8192`): GPU busy 36-43 s, i.e. **2,040-2,390
tokens/s**; wall 36-42 s warm, 100 s on the first run (page cache and the flex compile); peak memory 20.97 GiB. For comparison the
dense Qwen3.5 stack reads 15,200 tokens/s on the same card and vLLM reads this model at 24-27k: the slow path is a correctness
reference, not the serving path (§8).

## 5. Batch invariance: measured, and the two bugs on the way

`scripts/qwen4_score.py invariance` scores views alone, packed, and packed in reverse order, and compares the reads bitwise.
24 views spread over the fixture (56 to 2,229 prompt tokens, four of them past the indexer's dense limit): **156 / 156 reads
bit-identical**. `tests/test_qwen4_gpu.py` repeats this on the first four layers (the first attention layer included) with a
2,400-word prompt in the batch, in seconds.

The first version was not invariant for any job packed with a long one, and the diagnosis is worth keeping:

1. `selection_mod` closes over the selection buffers it was traced with, and the buffers were grown on demand: a short batch
   followed by a longer one left the cached mask_mod reading a freed buffer inside the flex kernel (wrong scores, once an illegal
   memory access). The buffers are now allocated once for the engine's longest stream (`build_model`), and a reallocation drops
   the cached mask_mods.
2. The sparse batch's `BlockMask` listed every block of the tree as partial, where the Scorer's tree mask keeps a full / partial
   split: flex accumulates full blocks and partial blocks in two loops, so the same job's attention summed in another order when
   its batch held a long path. Rounding-level at layer 3 (17 of 161 rows differing by one bf16 ulp), 2-4 nats at the output
   (§6). `plan` now keeps the tree's split for every query block without a query past the limit, and `dense_mask` gives dense
   batches the same mask_mod and tables as sparse ones.

## 6. Parity against vLLM, and what it can mean for this model

`scripts/qwen4_score.py parity FIXTURE` scores a fixture of views (`set`, `prompt`, `options`, `lp` = the reference log-prob per
option) and reports, per set and overall, the Pearson correlation, the mean and largest |Δ log-prob| and the argmax agreement.
The fixture: 220 views from four public sets (winogrande 70, circa 60, fpb 50, contractnli 40, several prompt variants each,
57 to 2,772 prompt tokens) in the chat frame (`Reasoning effort is set to off.` system turn, the body as the user turn, an
empty `<think></think>` block before the cue), the options scored as single next tokens; the reference is vLLM serving the
same checkpoint with a floor prompt per option.

| set | views | options | corr | mean &#124;Δ&#124; | max &#124;Δ&#124; | argmax agreement |
|---|---|---|---|---|---|---|
| winogrande | 70 | 140 | 0.974 | 0.72 | 3.9 | 61 / 70 |
| circa | 60 | 300 | 0.979 | 0.85 | 4.0 | 51 / 60 |
| fpb | 50 | 150 | 0.932 | 0.81 | 3.7 | 39 / 50 |
| contractnli | 40 | 120 | 0.943 | 0.92 | 4.3 | 37 / 40 |
| **all** | 220 | 710 | **0.972** | **0.83** | 4.3 | **188 / 220 (85 %)** |

The plan's gate (mean |Δ| well under 0.1, argmax above 99 %) is not met, and the layer-by-layer diagnosis says it cannot be met
by any bf16 implementation of this checkpoint, ours or another:

- **Our own path disagrees with itself as much as with vLLM.** The same code with other GEMM chunk sizes (`gemm_rows 512,
  moe_rows 64`: the same math, other cuBLAS kernels) gives mean |Δ| 0.88 against the default and 196 / 220 argmax agreement
  (corr 0.965); the fp32 router changes 26 views' argmax and moves the mean |Δ| against vLLM to 0.90; the attention kernel change
  of §5 moved it from 0.88 to 0.83. Rounding-level changes anywhere move the log-probs by about a nat.
- **A plain transcription of the reference, run on the same weights, shows the same spread.** A sequential pure-torch forward
  (`F.linear`, `conv1d`, a token-by-token delta-rule recurrence, eager attention, the reference MoE loop) run in bf16 differs
  from the same transcription run in fp32 by mean |Δ| 0.85 over 12 short views (24 options); against vLLM the bf16 transcription
  reads 0.99, the fp32 one 1.30, the packed path 1.10. The hidden states of the bf16 and fp32 runs differ by 1.7 % (relative
  Frobenius norm) after layer 0, 9-10 % after layer 19, 17-29 % after layer 39.
- **The cause is the router.** Top-8 of 256 experts with a softmax over bf16 logits: on 2,352 tokens of 40 prompts at layer 0
  the gap between the 8th and the 9th logit has median 0.016 (10th percentile 0.003) on logits of magnitude ~4.7, so **52 % of
  the tokens have a gap below one bf16 ulp of the logit, and 28 % of them change their expert set between bf16 and fp32
  logits**. Each flip replaces an eighth of a token's MLP output; 40 layers compound it (the packed path and the bf16
  transcription of the same weights differ by 1.5 % after layer 0 and 18 % after layer 39 on a 56-token prompt). The reference
  does exactly this (`F.linear` in bf16, `torch.topk`), so its own numbers are one draw from the same distribution.
- The components themselves agree with the transcription to rounding: hyper-connection GEMMs 1e-3, GDN block 3e-3, attention
  block 4e-3, flex vs eager attention 1.4e-3, the MoE block 1.3 % (the routing flips), the conv taps and the recurrent kernel
  exactly. The tokenization is identical to the root tokenizer's on every prompt. The checkpoint's PLE constants equal the
  derivation from the config; the model answers sensibly (" Paris" -0.6 against " London" -12.4 for the capital of France).

What this means for the plan: a log-prob parity gate against another engine measures the kernel lottery, not the port. The
gate for this model has to be task-level (the accuracy of the decision sets, where the lab's own measurement of vLLM on this
checkpoint is the reference: 77.0 in the chat frame on the 11-set benchmark) or a reference run in fp32 of the same weights with
the tolerance set by the noise floor above (about 1 nat, 90 % argmax). Neither was run here. What *is* established is the
floor itself and that the path is batch-invariant, which is the property the engine's results rest on.

## 7. Findings to carry into the fast path

1. **Indexer ties are common, not a corner case.** Scores are relu'd sums, so every block with no positive head dot scores
   exactly 0; with more than 512 blocks the choice among tied zero-score blocks is whatever `torch.topk` (CPU or CUDA) or vLLM's
   kernel does. Exact agreement with a reference on the selected set is therefore undefined beyond the dense limit; we take the
   stable rule (earlier block first) and compare the selected *scores*, not the indices. Most spinf prompts (under 2051 tokens
   per path) are dense and unaffected.
2. **The query's own token is not always selected**: with a visible count that is a multiple of 4 its block competes like any
   other (reference semantics, kept).
3. **The GDN gate is a sigmoid** (see §1); the fused epilogues of the Qwen3.5 stack assume silu.
4. **Int8 dense values reach -128**; a kernel that assumes `[-127, 127]` (as a symmetric per-channel re-quantizer would) must
   not be reused blindly.
5. **The PLE table's row dtype and scale are exact in bf16**, so `fp8 x scale` can be done in any precision with one rounding.
6. **The MoE combine order**: the reference accumulates in bf16 with `index_add_` in expert order; a fixed slot-order fp32 sum is
   row-wise and batch-invariant, so it is the one to implement; expect rounding-level differences from transformers, which here
   are not small at the output (§6).
7. **One flex kernel per layer type, whatever the batch holds**: a mask_mod that changes with the batch changes the accumulation
   order (§5). The same holds for any fused kernel whose tiling depends on the batch: the fast path must keep its kernels'
   per-row arithmetic fixed, as the GEMM chunks do here.
8. **The router decides at the bf16 precision floor** (§6): a fast path that computes the router logits in another precision
   or another kernel than the reference is as right as the reference; it only has to be deterministic and batch-invariant.

## 8. Not implemented

Images and video, CUDA graphs around the scoring pass (the fast path's per-layer launch overhead; the decoding step has them,
§14), the `dense_cache` knob on the fast path (slow path only: +1.4 GB; the fast path never dequantizes), the quality gate of the
plan in its task-level form beyond the four sets of §10.5, and the empty-floor reading for the engine in the lab harness (§10.5:
a lab-side change). Also pending: a page-cache warm of the n-gram shards at engine start (§10.4). Extraction decoding was here until 0.1.8 (§14).

## 9. Where the slow path spends its time (the profile before the fast path)

`torch.profiler` over two packed batches (views 180-184 of the parity fixture: 10,840 tokens of ContractNLI prompts, 2.3-3.3k
tokens each, `token_budget 8192`), GPU kernel time attributed to `record_function` ranges in `model.py` (`PROFILE`); GPU busy
6.52 s without the profiler (1,660 tokens/s on these long prompts; 2,400 on the whole fixture), 8.97 s with it (the slow path
is launch-bound: 500k kernel launches and 118k device copies for two batches, 2.3 GB/s of CPU work).

| part | ms | share | what it is |
|---|---|---|---|
| experts: dequant | 2,339 | 33 % | `Experts._dq` per hit expert: 8 elementwise kernels per expert x 2 projections x 256 experts x 40 layers |
| experts: GEMMs | 1,918 | 27 % | bf16 cuBLAS in 128-row chunks (33,840 calls), M = the expert's rows, 3-25 per chunk on average |
| experts: combine | 852 | 12 % | `index_add_` per expert + the routing-weight multiply |
| experts: silu x up | 192 | 3 % | |
| experts: gather / sort / route | 71 | 1 % | |
| hyper-connections | 590 | 8 % | group norm, down / up / inject GEMMs, mix, inject (two per layer) |
| GDN: conv + norms | 417 | 6 % | 4 tap gathers in fp32, silu, l2 norms, beta / decay |
| GDN: in_proj / out_proj | 184 | 3 % | dequant to bf16 + bf16 GEMMs in 1024-row chunks |
| GDN: kernels | 74 | 1 % | the qwen35 recurrent / chunked kernels |
| GDN: gate | 96 | 1 % | norm x sigmoid(z) |
| attention (all) | 153 | 2 % | projections 48, flex 50, indexer / masks 22, norms + rope 26 |
| shared expert | 55 | 1 % | |
| PLE | 29 | 0.4 % | |
| lm head | 21 | 0.3 % | |
| **total kernel time** | **6,991** | | 645 us per token; the GPU idles another 2 s between launches |

The routed experts are 77 % of the kernel time and nearly all the launch overhead; the hyper-connections and the GDN's
elementwise work (14 %) are the next items, memory-bound passes over the `[T, 8192]` residual and the `[T, 8192]` conv input.
The GEMMs that are not experts (dense projections, HC, shared, router, lm head) are under 6 %.

## 10. The fast path (`Qwen4Options.mode i8`, the default)

The fast path keeps the slow path's semantics (the same routing, the same chat frame, the same tree plan, the same lm head) and
replaces its kernels. Its principle is the one of §5 and §7: **every kernel's arithmetic for a row is a fixed function of that
row** (fixed constexpr tiles, integer dots per quantization group, fp32 scaling in a fixed K order, no split-K, no atomics, no
shape-dependent algorithm choice), so a prompt's log-probs are bit-identical alone, packed with others, or in another order. The
slow path stays as the reference (`mode=bf16`).

### 10.1 What runs

- **Experts: a grouped W4A8 Triton kernel** (`quant/moe_w4a8.py`). The (token, slot) pairs are sorted by expert and padded per
  expert to 64-row blocks (`plan`: a stable sort, a bincount, padded offsets and each block's expert, all on the device, no host
  sync; vLLM's `moe_align_block_size` idea, compiled as one graph). The activations are int8 per token per 128-input block
  (`i8gemm.quantize`, the block-scaled format of the dense projections), their columns permuted once per layer so that a 64-group's
  even inputs and odd inputs are contiguous (`permute_cols`): the kernel dots the low nibbles and the high nibbles of the packed
  uint8 weights separately (two int8 x int8 dots of K = 32 per group, exact int32), scales the two groups of a 128-block by their
  fp16 weight scales, sums them, multiplies by the activation scale and adds to the fp32 accumulator - the same scaling order for
  every row and every batch. `gate_up` computes gate and up together and writes `silu(g) x u` as int8 per (pair, 128-block)
  (`h8`, scales `sh`), in the permuted column order the `down` kernel wants; `down` multiplies by the routing weight and writes
  bf16 `y [T, 8, H]`; the eight slots are summed in slot order in fp32 and the shared expert added (`fused.moe_out`). Padding rows
  are masked (never read, never written); no expert's work depends on another's. Tiles: `gate_up` BM 64 x BN 128, 8 warps, 2
  stages (181 TOPS at 8,192 tokens); `down` BM 64 x BN 128, 4 warps, 3 stages (177 TOPS). *(§12 replaced the column permutation
  by a packing of the weights, `pair_pack`, and the K = 32 dots by K = 64 ones: the same arithmetic bit for bit, 40 % faster.)*
- **Dense projections: block-scaled int8 GEMM** (`i8gemm.gemm_blk`, `Int8Linear(fast=True)`): the checkpoint's int8 g128 weights
  are used as they are (`[N, K]` int8 + `[N, K/128]` fp16 scales; `s (q - 128)` is never materialised), the activation int8 per
  token per 128-block, one exact int32 dot per block, scaled by `s_a x s_w` in fp32 in ascending K order. The GDN's q / k / v and
  z projections are one GEMM (`Int8Linear.cat`), as are attention's q / k / v and the shared expert's gate / up. Tile
  (BM 128, BN 64, 3 stages, 4 warps): 313-351 TOPS on the GDN's in_proj against cuBLAS bf16's ~170 TFLOPS.
- **Hyper-connections: three Triton kernels** (`models/qwen4moe/hc_kernels.py`, `quant/rowgemm.py`). `norm`: one row per
  program, the four streams' RMS in fp32. `rowgemm.linear`: a bf16 GEMM with fp32 accumulation and one fixed tile (64 x 64 x 64)
  for the down and inject projections together (`[R + S, S H]`, one GEMM of N = 260), also the router, the GDN's b / a rows and
  the PLE projections - the fixed-row cuBLAS chunks of the slow path are no longer needed for these. `up_mix`: the up GEMM, its
  sigmoid and the mean over streams of `sigmoid(up) x normed` in one kernel per (64 rows, 64 hidden columns): the `[T, 8192]` up
  output is never written. `inject_norm`: the block's output times its injection weights added to the four streams (bf16, as
  `hc.inject`) and the next GatedResidual's norm of the result in one pass over the row, so each layer reads and writes the
  `[T, 8192]` residual once per block instead of three times. On random data at 8,192 rows: 1.04 ms per GatedResidual against
  4.74 ms eager (the up / mix rounding differs from the bf16 reference at the 1e-2 level, max |d| 0.008 on values ~0.2).
- **Elementwise work compiled** (`models/qwen4moe/fused.py`, `Fused`): the GDN's conv taps (masked gathers along the path in
  fp32), silu, l2 norms, beta / decay, the output norm x sigmoid gate; attention's norms, rope and gate; the GLU; the MoE output;
  the PLE gate and conv - each `torch.compile(fn, dynamic=True, options=compile_options(cfg))`, i.e. inductor's deterministic
  reductions. The GDN, attention and flex kernels are the slow path's.
- **The rest is the slow path's**: routing (bf16 logits via `rowgemm`, fp32 softmax / top-k, §7 item 8), the GDN kernels, flex
  attention (its BlockMask now built once per batch, `Inputs.dense_block_mask`, instead of per layer), the indexer, the lm head.

### 10.2 Speed, step by step (the 220-view parity fixture, 87,058 tokens, `token_budget 8192`, GPU busy)

| step | tok/s | what changed |
|---|---|---|
| slow path (§4, §9) | 2,400 | |
| W4A8 experts + block int8 dense + compiled elementwise | 10,050 | the 77 % of §9 gone; HC and elementwise now dominate |
| fixed-order combine as pointwise adds, tuned block tile, one BlockMask per batch | 14,140 | a compiled `sum(1)` over the slots had become a 2.5 ms reduction per layer |
| HC kernels (norm, rowgemm down+inject, up_mix), small linears on rowgemm | 16,450 | HC 205 -> 109 ms per 10.8k-token slice |
| inject_norm, compiled PLE conv and plan, no duplicate HC weights | 17,330 | |

Wall 5.05 s for the fixture (17,240 tok/s wall; the Scorer's host work overlaps). The first batch of a process pays ~6.6 s of
inductor compiles (the engine's warmup). Peak memory 20.97 GiB at `token_budget 8192`; at 16,384 the fixture runs at 16,830 tok/s
(21.94 GiB): the batches are already big enough at 8k, and the per-token work is not launch-bound any more.

**The profile after** (the §9 slice, 10,840 tokens, kernel time 1.28 s against 6.99 s, 118 us per token): experts' GEMMs 132 ms
(`gate_up` 85, `down` 44), block int8 GEMMs 91 (GDN in_proj 51, out_proj 20, attention 19), HC 104 (rowgemm + up_mix 79,
inject_norm 48 shared with the MoE combine), GDN kernels 74, flex 50, GDN conv + norms 40, MoE combine 45, GDN in_proj 51,
indexer 22, lm head 21, plan 21, router 15, shared 14, PLE 7. Nothing is above 10 % any more; the remaining time is spread over
memory-bound passes on `[T, 8192]` tensors (HC, inject, conv input) and the expert kernels, which run at half the TOPS of the
dense int8 GEMM (the per-group fp32 scaling epilogue; a second tuning round - weight tiles N-major with `tl.trans`, other stage
counts, 16 warps - found nothing better than the 181 TOPS tile).

### 10.3 Invariance and parity

`scripts/qwen4_score.py invariance` on the fast path: **156 / 156 reads bit-identical** alone vs packed vs reversed, after each
step. The opt-in kernel tests (`tests/test_moe_w4a8.py`, `tests/test_i8gemm_blk.py`, `SPINF_QWEN4_GPU=1`) check the kernels
against a torch reference with the same scaling order (max |d| 1e-3 on real layer-5 weights) and that rows are identical alone,
in a 2,000-row batch, and permuted. Parity against vLLM on the fixture: corr 0.966, mean |Δ log-prob| 0.90, argmax agreement
184 / 220 (slow path 0.972 / 0.83 / 188 / 220). Fast against slow on the same reads: mean |Δ| 0.91 (median 0.63), argmax
agreement 196 / 220 - the two paths of this engine differ from each other as much as either differs from vLLM, which is the §6
noise floor of this model (the router's near-ties), not a bias of the int8 activations (the task-level gate, §10.5, is the check
that matters).

### 10.4 Throughput through the engine server (decider100: 2,211 jobs, 4,786 prompts, 3.2M tokens)

The engine as deployed (`serve ... --token-budget 8192`, the fast path, one RTX 4090) under a client that sends the decider100
job list in the lab's chunks (<= 600k characters / 1,000 jobs per call, 25 calls): 2,211 jobs, 4,786 prompts, 3,199,106 prompt
tokens, which the aligned packing turns into **1,409,375 packed tokens** (2.27 prompt tokens per computed token: the prompts of a
job share their prefix).

| | GPU busy | packed tok/s (computed) | wall | prompt tok/s (wall) |
|---|---:|---:|---:|---:|
| engine, fast path, warm (second pass) | 82.3 s | **17,124** | 84.4 s | **37,900** |
| engine, fast path, first 700 jobs on a fresh server, both passes | 25.6 s | 17,725 | 26.7 s | - |
| vLLM gptq_marlin, same prompts, prefix caching on, 8 / 16 concurrent (research README) | - | - | 135 / 120 s | 23,698 / 26,737 |
| vLLM, prefix caching off, 8 / 16 concurrent (every token computed) | - | 13,752 / 14,816 | 233 / 216 s | 13,752 / 14,816 |

Read in wall time on the same job list, the engine is 1.4-1.8x vLLM (84 s against 120-135 s; vLLM's "prompt tok/s" counts the
cached prefixes as read). Read in computed tokens, the engine's 17.1k is 1.2x vLLM's pure-compute rate (13.8-14.8k, prefix
caching off). **The target of this stage, 23k computed tokens/s, is not reached: 17.1-17.7k is where the fast path stands.** The
remaining time is spread (§10.2): the expert kernels at half the TOPS of the dense GEMM and the memory-bound passes on the
`[T, 8192]` residual are the next items, with CUDA graphs for the per-layer launch overhead.

**Cold start.** The first pass over the whole list on a fresh server took 381 s of wall for 91.5 s of GPU time, the second 84 s
for 82 s. Not compiles: a fresh server over the first 700 jobs ran its first pass at wall = GPU time (26.7 / 25.6 s), and dynamo
logged nine recompiles in all (flex_attention's pytree guard). The evidence points at the PLE table: 19.2 GB of fp8 n-gram
embeddings memory-mapped on the host and gathered per token, so a corpus the process has not seen touches pages not yet in the
page cache, and a 3.2M-token pass over new text pays disk latency (the checkpoint sat on a rotating disk); after that pass the
whole table was resident (`fincore`: 19.2 of 19.2 GB) and the second pass ran at GPU speed. Since then the table is copied into
host memory at load, one sequential read per shard (`Qwen4Options.ple_resident`, the default; `ple_resident=0` keeps the memory
maps for a host short of RAM): 19 GB of host memory, and the first pass over new text runs at the engine's speed.

### 10.5 The quality gate (task level)

The lab harness (`decider_bench.py run`, the `qwen4-prefill` chat frame, the engine's exact reads, the empty floor read on the
engine) on all eleven decision sets, against the slow path on the same engine and the two vLLM reads of §6 (vLLM on this
checkpoint; vLLM on the checkpoint with the PLE table in bf16). Headline = the reading chosen on dev for each set (raw,
floor-calibrated `p / floor_p`, or batch-calibrated).

| set (headline reading) | fast path | slow path | vLLM, this checkpoint | vLLM, PLE bf16 |
|---|---:|---:|---:|---:|
| judgebench (raw) | 77.43 | 77.14 | 77.71 | 75.71 |
| circa (raw) | 78.40 | 78.20 | 77.60 | 78.50 |
| winogrande (bc) | 83.58 | 82.48 | 83.35 | 83.19 |
| fpb (cal) | 72.77 | 71.42 | 73.40 | 72.56 |
| bbh (raw) | 66.89 | 66.53 | 67.23 | 66.48 |
| jevbench (bc) | 82.88 | 81.98 | 80.18 | 81.08 |
| tabfact (cal) | 84.68 | 84.68 | 84.58 | 84.18 |
| contractnli (raw) | 80.92 | 81.25 | 81.30 | 80.92 |
| belebele (bc) | 96.40 | 96.67 | 96.67 | 96.27 |
| truthfulqa (raw) | 82.39 | 82.54 | 81.79 | 84.03 |
| ragtruth (cal) | 77.96 | 79.00 | 76.07 | 75.85 |
| **mean** | **80.39** | **80.17** | **79.99** | **79.89** |

Fast against slow: six sets up, five down, +0.2 at the mean; against vLLM every set of both paths sits inside the two vLLM
runs' own spread or above it. The movement is the noise of this model, measured three ways on the first four sets' items:

- **decision flips** (raw reading): slow vs fast 10.2 / 6.5 / 6.1 / 7.0 % of the items (winogrande / circa / fpb / ragtruth);
  the two vLLM runs against each other, which differ only in the PLE table's precision, 9.9 / 8.9 / 11.4 / 9.9 %; each path
  against vLLM 6-11 %. The fast path is no further from the slow path than vLLM is from itself.
- **label probabilities**: mean |Δp| per class slow vs fast 0.044 / 0.027 / 0.038 / 0.046; vLLM vs vLLM 0.043 / 0.034 / 0.062 /
  0.070.
- **direction**: up on some sets, down on others, on both paths.

A note on the harness: the first reading of these runs showed the engine 3 points under vLLM on fpb and ragtruth. That was the
lab's engine backend not reading the empty floor, so the floor-calibrated headline of those sets was the raw reading in disguise
(70.17 and 72.85 for the slow path). The backend now reads the floor on the engine too (one read per distinct template and
option set, cached apart from the views), and the table above uses it on every column.

The gate as the plan states it (equal to the slow path within noise) holds: the fast path is deployable in its place.

## 11. The second kernel round (bit-identical to the 0.1.4 fast path)

The §10.4 target (23k computed tokens/s) was open; this round took the remaining compiled elementwise work and the host-side
syncs into Triton kernels under one rule: every log-prob stays **bit-identical** to the shipped parity reference
(`fixtures/wikinews_20261024.spinf-qwen4-35b-a3b-int4.json.gz`), so no quality gate is needed and the shipped numerics are the
numerics. Measured on the same RTX 4090, `token_budget 8192`, the fast path.

### 11.1 What changed

- **GDN front and back in two kernels** (`gdn_kernels.py`). `pre`: the four conv taps, silu, the L2 norm of q and k and the
  split into contiguous q / k / v in one pass over `[T, 8192]` (the compiled `gdn_pre` was a pointwise kernel plus a reduction
  kernel plus three copies); `gates`: beta and the fp32 decay; `post_q`: the gated RMS norm of the recurrence output with the
  int8 per-token quantization of the out_proj input fused (one bf16 write and one read of `[T, 4096]` gone).
- **The MoE tail in one kernel** (`hc_kernels.inject_norm_moe`): the combine of the eight expert slots plus the shared expert
  (`fused.moe_out`), the inject into the four residual streams and the next norm; the `[T, 2048]` block output is never
  written.
- **The HC down and inject projections in one Triton GEMM** (`hc_kernels.down`): `[T, 8192] x [8192, 256 + 4]` with the
  silu / sigmoid epilogue of `fused.hc_mid_inj` fused, the four inject rows padded to 16 (the smallest `tl.dot` width) at
  load; x is read once for both.
- **The router and the shared gate in one GEMM** (`gate_sg_w`, `[E + 1, H]`): the shared gate's logit is a strided column
  of the router's output; `moe.route_logits` routes from the logits.
- **The shared expert reuses the experts' int8 activations** (`x8, sx`) instead of quantizing its input again.
- **No device-to-host sync in the expert plan**: the per-expert histogram is a `scatter_add_` into a fixed `[E]` tensor
  instead of `bincount` (whose output size the host had to learn).
- **The inputs on a copy stream**: the embedding ids, PLE rows, taps and positions of the next batch are staged into pinned
  memory and copied on a second stream; the forward waits on the event.
- `gemm_blk` at 2 pipeline stages (3 before: the same speed, less shared memory).

The kernels replicate the compiled path's arithmetic rather than a textbook's: inductor's fused pointwise chains round to bf16
only where the graph does (`silu` as `x / (exp(-x) + 1)`, `sigmoid` as `tl.sigmoid`, `rsqrt` from libdevice, fma contraction
on), and `tests/test_qwen4_kernels.py` (`SPINF_QWEN4_GPU=1`) checks each kernel bitwise against the `torch.compile`'d
function it replaces, at T = 1, 5, 64 and 1,000 rows. Three things had to be learned the hard way:

1. **A `tl.sum` is a different sum in a different tile.** The reduction tree of a Triton reduction follows the tile's layout
   (tile shape x `num_warps`), and inductor's deterministic mode fixes its reduction kernels to one configuration (the
   second-largest block). `gdn_kernels.pre` emulates the compiled reduction tree with explicit pairwise sums (layout
   independent); `post_q` matches it with one tile (`BM 16`, 8 warps, see `POST_TILE`; BM 16 with 4 warps does not). The GPU
   tests pin the pair.
2. **The compiled combine sums the expert slots last to first.** `fused.moe_out` adds the eight slots in slot order in its
   source; the LLVM backend turns the chain into an ordered vector reduction and gathers the elements in reverse. The two
   orders differ in the last fp32 bit about every thousandth element and in the bf16 output about once per 10^7 - two reads of
   the 1,344-cell fixture moved by 0.25 nats until `inject_norm_moe` summed in the same order
   (`test_inject_norm_moe_sums_the_slots_in_the_compiled_order` reproduces it with spread magnitudes over 16M elements).
3. **Compile caches can hold stale variants.** A reference computed through a warm inductor autotune cache used a different
   pointwise configuration than a fresh compile of the same source, and the Triton cache once served a kernel that made the
   whole parity check fail (`lp_max_abs 5.0`) while fresh caches passed. Parity and references must run with fresh
   `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR`; the §10 reference was recorded that way and this round's checks were too.

### 11.2 Speed, step by step (the first 700 decider100 jobs, 453,066 packed tokens, second pass in the process)

| step | GPU busy tok/s | wall tok/s | what changed |
|---|---:|---:|---|
| 0.1.4 fast path (§10) | 17,805 | 17,067 | |
| plan without the sync, copy stream, MoE tail kernel, HC down GEMM, 2 stages | 17,453 | 16,899 | within noise: each item small, the GPU was the limit |
| + GDN pre / gates / post_q kernels | 19,431 | 18,756 | the compiled conv, norms and quant: 243 ms -> 75 per profiled slice |
| + router and shared gate in one GEMM, shared expert on x8 | 19,505 | 18,818 | noise-level |
| + slots summed in the compiled order (the fix of 11.1.2) | 19,494 | 18,759 | free; this is the state measured below |

The parity fixture (29,585 tokens) runs at 18,840 tok/s GPU busy (17,330 in §10.2). Peak memory 21.05 GiB (20.97 before: the
padded down weights).

**The profile after** (the 150-job slice, 44,442 tokens, 7 forwards, 2,194 ms of kernel time against 2,438 before: 49.4 us
per token, 54.8 before). Experts 512 ms (`gate_up` 336, `down` 176; unchanged), block int8 GEMMs 369 (GDN in_proj 209,
out_proj 67, attention 93), HC 332 (`down` 177, `up_mix` 154; 324 before: the fused down GEMM runs at rowgemm's speed and
the epilogue it absorbed was small), MoE tail 164 (was `moe_out` 88 + `inject_norm` 98), attention-side `inject_norm` 101,
GDN recurrence 117 + chunk kernels 46, GDN `pre` 43 and `post_q` 31 (the compiled conv and norm front was 161, the post norm
and quant 62 + 20), flex 105, router 60, expert sort 27 (was 74: the histogram sync), shared expert 42 (was 57), lm head 41,
input copies 30, PLE 28. 3,837 device ops per forward (4,318 before).

Where it stands: the `[T, 8192]` passes run at the card's bandwidth (`inject_norm_moe` 0.59 ms for 550 MB of traffic at
6,350 rows = 930 GB/s; `inject_norm` 920 GB/s; `up_mix` 770 GB/s), the HC down GEMM is tensor-core bound in bf16 (~90 TFLOPS
on `[6,350 x 8192] x [8192 x 272]`), the dense int8 GEMMs and the expert kernels are where §10 left them. The bit-identical
pool that is left is small: a fused top-k router (~35 ms, 1.6 %), the expert sort as a counting sort (~20 ms), the quantization
of the block input fused into `up_mix` (~30 ms), and the down GEMM fused into `inject_norm` so the normed `[T, 8192]` tensor
is neither written nor re-read (~100 ms, 5 %, if the GEMM keeps its efficiency at the smaller row tile it would need) - all of
it together is 21-22k, not 23k. Beyond that the numerics change: int8 HC GEMMs (`down`, `up_mix`; ~80 ms, 4 %; an option
under the §10.5 gate) and above all the expert kernels, 23 % of the time at half the TOPS of the dense GEMM, where the §10
tuning round found nothing. **23k computed tokens/s is out of reach without changing the arithmetic; this round delivers
+9 % with the arithmetic unchanged.**

### 11.3 Through the engine server (the §10.4 client: 2,211 jobs, 1,409,375 packed tokens)

| | GPU busy | packed tok/s (computed) | wall | prompt tok/s (wall) |
|---|---:|---:|---:|---:|
| 0.1.4 fast path, warm (§10.4) | 82.3 s | 17,124 | 84.4 s | 37,900 |
| this round, first pass on a fresh server | 77.2 s | 18,260 | 79.8 s | 40,100 |
| this round, second pass | 75.1 s | **18,760** | 77.5 s | **41,280** |

Against vLLM on the same job list (§10.4: 120-135 s with prefix caching, 13.8-14.8k computed tok/s without) the engine now
runs 1.55-1.74x the wall and 1.27-1.36x the computed rate.

### 11.4 Numerics

Parity against the shipped reference with fresh compile caches: `lp_exact_share 1.0`, `lp_max_abs 0.0` on all 1,344 reads
(`python -m spinf_serve --parity ... --passes 2`). `scripts/qwen4_score.py invariance` (39 two-option views spread over the
fixture, alone vs packed vs reversed): **156 / 156 reads bit-identical**. The reference file is unchanged and the §10.5 gate
does not need to be re-run: the fast path computes the same numbers as 0.1.4, faster.

## 12. The third round: faster kernels, and the arithmetic changed under the gate

§11 ended at 18,760 computed tokens/s through the server with the §10 arithmetic kept bit for bit, and concluded that 23k
needed the arithmetic to change. This round did both halves: first the kernels that computed the same numbers faster (the
expert GEMMs and the dense block GEMMs, bit-identical to 0.1.5), then three numerics changes, each an option of
`Qwen4Options` whose `False` setting reproduces 0.1.5, enabled by default only after the §10.5 gate. Measured on the same RTX
4090, `token_budget 8192`.

### 12.1 What changed, bit-identically

- **The expert kernels' instruction mix** (`quant/moe_w4a8.py`). The §10 kernels were not memory- or tensor-core-bound but
  issue-bound: `cuobjdump` showed 1,054 instructions per 64 IMMA (tensor-core) instructions in `gate_up`, 255 registers with
  spills. Three causes, three fixes: (1) the nibble dequantization did ~380 byte-shuffle instructions per 128-block (PRMT /
  LOP3 / IADD3 on each nibble separately); it is now one `lop3` + `and` + `mad` over four packed int8 at a time in inline PTX
  (`_lo4`, `_hi4`: `(q & 0x0F0F0F0F) ^ 0x08080808`, then `+ 30 x (bit 3)` sign-extends each nibble, 8 instructions per 16
  values); (2) Triton 3.8 compiles an int8 `tl.dot` with K = 128 into ~290 fragment-repacking instructions per 64 IMMA, a K = 64
  dot into none, so every dot is K = 64, accumulated in int32 (exact: the same integers); (3) the column permutation of the
  activations (`permute_cols`, one gather per layer) is gone: the weights are packed once at load so that byte `t` of a
  128-block holds inputs `t` and `t + 64` (`pair_pack`), the low nibbles are one 64-group and the high nibbles the next - two
  K = 64 dots per block on activations in their natural order. `gate_up` 1.30 -> 0.91 ms at 6,400 tokens (165 -> 237 TOPS),
  `down` 0.63 -> 0.56 (170 -> 193), both bit-identical (`tests/test_moe_w4a8.py` checks the shipped arithmetic against an
  fp64 emulation to the last bit of the sigmoid). Register caps (`maxnreg`), BM 128, 16 warps, a two-half tile and a
  per-token activation scale were all tried: slower, or (the last) a numerics change for +15 % that the gate was not worth.
- **The dense block GEMM in K = 64 steps** (`i8gemm._gemm_blk`, every int8 projection: GDN in / out, attention qkv / o, shared
  expert, lm head): the same finding as (2) above - the 128-block's two 64-steps accumulate in one int32 partial, then scale
  as before; tile `BM 64 x BN 128`, 2 stages, 4 warps (`BLK_CONFIG`). 310-394 TOPS over the model's shapes (272-349 before),
  bit-identical on all of them (`tests/test_i8gemm_blk.py`).

### 12.2 What changed under the gate (each a `Qwen4Options` field; `False` = 0.1.5 numerics)

- **`hc_int8` - the hyper-connection GEMMs in int8** (`hc_kernels.py`, the `8` kernels). The norm kernels (`norm8`,
  `inject_norm8`, `inject_norm_moe8`) write the normed streams as int8 per (row, 128-block) with fp32 scales plus the per-stream
  `rsqrt` (`rs`) instead of bf16 `[T, 8192]`; `down8` runs the `[T, 8192] x [8192, 256 + 16]` down / inject projection as an
  int8 GEMM against block-quantized weights (`quantize_w8`, int8 per 128 inputs, fp32 scales) with the silu epilogue, and
  quantizes its `[T, 256]` output per block for `up_mix8`, which runs the up projection in int8 and rebuilds the bf16 normed
  streams from the residual and `rs` bit for bit (so `sigmoid(up) x normed` sees exactly the §11 normed values). Half the HC
  traffic, tensor cores in int8: `down` 0.32 -> 0.13 ms, `up_mix` 0.29 -> 0.23, the three norm kernels -15 % at 6,400 rows.
  The numerics: the normed input is int8-quantized (rel. rms error 0.9 %), the block input `u` too (0.3 %); the residual
  stream itself is never quantized.
- **`router_kernel` - the top-k router in one kernel** (`route_kernel.py`): fp32 softmax, eight rounds of (max, lowest index
  among ties), renormalisation, bf16 out; the same experts in the same order as `moe.route_logits` (its stable descending sort),
  the weights equal up to the last fp32 bit before the bf16 rounding (the softmax sum's order). Replaces a softmax, a radix
  sort of 256 x T keys, two gathers and a renorm: ~60 ms per profiled slice -> 15.
- **`moe_y_int8` - the expert outputs as int8** (`moe_w4a8.down(..., y_int8=True)`, **off by default**): the `[T, 8, 2048]`
  intermediate, the forward's largest, written as int8 per (pair, 32 columns) with fp16 scales (absmax / 127) and dequantized
  by the MoE tail kernel as it sums the slots; half its traffic. `down` itself runs at the same speed (it is issue-bound, not
  write-bound), the tail kernel reads half as much (0.58 -> 0.47 ms at 6,800 rows): +2.3 % in the process bench. Every expert
  output carries a quantization error of up to half a step of its 32-block (rel. rms 0.6 % on random data), and the gate run
  with it came out 0.3 lower in the mean than without (12.5): kept as an option, not the default.

### 12.3 Speed, step by step (the first 700 decider100 jobs, 453,066 packed tokens, second pass in the process)

| step | GPU busy tok/s | wall tok/s | numerics |
|---|---:|---:|---|
| 0.1.5 fast path (§11) | 19,494 | 18,759 | the reference |
| + expert kernels (pair_pack, K = 64 dots, packed dequant) and dense GEMM in K = 64 steps | 20,880 | 20,029 | bit-identical |
| + `hc_int8` | 22,351 | 21,326 | changed |
| + `router_kernel` | **22,793** | **21,801** | last-bit weights; this is the default, measured below |
| + `moe_y_int8` (option, off) | 23,317 | 22,184 | changed |

The parity fixture's 29,585 tokens are not a throughput measure here (see 12.5). Peak memory 20.74 GiB (21.05 in §11: the
bf16 HC weights became int8).

**The profile after** (the default; the 150-job slice, 44,442 tokens, 7 forwards, 1,866 ms of GPU busy against 2,194 in §11:
42.0 us per token, 49.4 before). Experts 408 ms (`gate_up` 232, `down` 176; 512 before), block int8 GEMMs 326 (369 before),
HC GEMMs 217 (`up_mix8` 125, `down8` 92; 332 before), the MoE tail 147 (164 before; 119 with `moe_y_int8`), the
attention-side `inject_norm8` 84 (101), GDN recurrence 117 + chunk kernels 61 (unchanged), GDN `pre` 44 / `post_q` 31, flex
105 (68 in the attention template, the rest the scatter into the stream layout and back), the lm head GEMM 41 and its softmax
31, input copies 30, PLE 27, the router 15 (its softmax, sort and gathers were 60), the plan's radix sort 10. 3,397 device
ops per forward (3,837 before).

Where it stands: the two expert kernels are 22 % of the time at 190-240 TOPS where the dense block GEMM reaches 310-394 and
`torch._int_mm` 463; their SASS is still 60 % non-tensor-core instructions (the group scaling in fp32, the address arithmetic
of the gathered rows). The dense GEMMs are 18 %; the `[T, 8192]` passes (the three norm kernels and `up_mix8`, 23 %) run at
the card's bandwidth on int8 now. The GDN recurrence (`_recurrent`, 6 %) is the token-by-token scan over the short segments
with one program per (segment, head, 32 values) and does not fill the card on a batch of long segments; the next step there
would be the chunked kernel for middle lengths (a numerics change: the two kernels round differently). Beyond these, what is
left is small: the expert sort as a counting sort (~10 ms), the `_quant` of the expert input fused into `up_mix8` (~15 ms).

### 12.4 Through the engine server (the §10.4 client: 2,211 jobs, 1,409,375 packed tokens)

| | GPU busy | packed tok/s (computed) | wall | prompt tok/s (wall) |
|---|---:|---:|---:|---:|
| 0.1.5 fast path, second pass (§11.3) | 75.1 s | 18,760 | 77.5 s | 41,280 |
| this round, first pass on a fresh server | 65.4 s | 21,544 | 67.8 s | 47,200 |
| this round, second pass | 64.7 s | **21,795** | 66.5 s | **48,100** |

+16 % over 0.1.5 through the server (the process bench says +17 %: the server's share of host work is unchanged). Against vLLM
on the same job list (§10.4: 120-135 s with prefix caching, 13.8-14.8k computed tok/s without) the engine runs 1.8-2.0x the
wall and 1.5x the computed rate. **The 23k target is not reached: 21.8k is where this round ends**, 5 % short; the
`moe_y_int8` option would add ~2 % of it at a quality cost (12.5).

### 12.5 The gate

The §10.5 gate (the eleven lab sets on the engine through the server, `DECIDER_ENGINE_CHAT=qwen4-prefill`), each
numerics variant one run; the sets are deterministic (batch-invariant), so a run is the number:

| set | 0.1.5 fast path | `hc_int8` + `router_kernel` (the default) | + `moe_y_int8` (option) |
|---|---:|---:|---:|
| judgebench | 77.43 | 77.43 (+0.00) | 78.29 (+0.86) |
| circa | 78.40 | 78.30 (-0.10) | 78.30 (-0.10) |
| winogrande | 83.58 | 84.61 (+1.03) | 84.85 (+1.27) |
| fpb | 72.77 | 73.22 (+0.45) | 72.62 (-0.15) |
| bbh | 66.89 | 66.80 (-0.09) | 66.96 (+0.07) |
| jevbench | 82.88 | 79.28 (-3.60) | 78.38 (-4.50) |
| tabfact | 84.68 | 85.67 (+0.99) | 84.18 (-0.50) |
| contractnli | 80.92 | 80.97 (+0.05) | 80.92 (+0.00) |
| belebele | 96.40 | 96.67 (+0.27) | 96.67 (+0.27) |
| truthfulqa | 82.39 | 84.33 (+1.94) | 83.28 (+0.89) |
| ragtruth | 77.96 | 78.70 (+0.74) | 78.11 (+0.15) |
| **mean** | **80.39** | **80.54** (+0.15) | **80.23** (-0.16) |

The default passes on the mean (+0.15; vLLM 79.99, the slow path 80.17). One set moves by more than a point: jevbench, 111
items, where the drop is 3 of its 6 `score` items (6 / 6 -> 3 / 6; the slow path had 5 / 6) and one of the 105 `choice+noul`
items (81.90 -> 80.95) - near-ties on a set whose one-item step is 0.9 points, the same size as the gains on winogrande,
tabfact and truthfulqa. With `moe_y_int8` the mean is 0.3 lower and jevbench loses two more `choice` items, so that option is
off by default. Read with §6 in mind: every numerics variant of this model, vLLM included, scatters the near-tie decisions
this way; the mean over the eleven sets is what the gate can judge.

**Parity.** The default against the 0.1.5 reference (`fixtures/wikinews_20261024.spinf-qwen4-35b-a3b-int4.json.gz`, fresh
caches, two passes): `lp_exact_share 0.0`, mean |Δ log-prob| 0.504, max 6.25, raw-score correlation 0.968, sign agreement
94.1 % on the 1,344 reads - the same distance the slow path and vLLM sit from each other (§6: mean 0.83 - 0.90), smaller.
The new reference `fixtures/wikinews_20261024.spinf-qwen4-35b-a3b-int4.r3.json.gz` was recorded from a fresh cache and
reproduced from a second fresh cache at `lp_exact_share 1.0`, `lp_max_abs 0.0` (two passes each). The 0.1.5 numerics
(`SPINF_STACK_OPTIONS=hc_int8=0,router_kernel=0`) against the 0.1.5 reference, fresh caches: `lp_exact_share 1.0`,
`lp_max_abs 0.0` - the 12.1 kernel rewrites are bit-identical on the whole model, not only in the unit tests.
`scripts/qwen4_score.py invariance` on the default (39 two-option views, alone vs packed vs reversed): **156 / 156 reads
bit-identical** - the new kernels keep the one-row-per-program / fixed-tile rule (the router kernel works one row at a time,
the int8 HC GEMMs and the expert kernels use fixed constexpr tiles, no split-K, no atomics).

### 12.6 What remains

The target is 5 % away and the bit-identical pool is spent (12.3). The expert kernels are the lever: 22 % of the time at half
the dense GEMM's TOPS, issue-bound on the fp32 group scaling and the gathered-row addressing; folding the activation scale into
a per-token scale was +15 % on the kernel (a numerics change the gate was not asked about) and a Hopper-style wgmma / TMA
path is not available on this card. The GDN recurrence (6 %) would take the chunked kernel on middle-length segments (a
numerics change). `moe_y_int8` is in the tree for +2 % if a later gate run reads its jevbench differently. Extraction decoding
came in 0.1.8 (§14); images and CUDA graphs around the pass are where §8 left them.

## 13. The chat frame is the engine's (0.1.7)

Qwen4 is an instruction-tuned model and reads right only inside its chat template: the gates of §6, §10 and §12 and the model
card's numbers were all measured with the lab's `qwen4-prefill` frame around every prompt, applied by the client. Until 0.1.6 a
`/v1/score` client had to do the same (the index study did: the content as `<|im_start|>system\nReasoning effort is set to
off.<|im_end|>\n<|im_start|>user\n` + text, the template as `<|im_end|>\n<|im_start|>assistant\n<think></think>` + cue), which
no hosted-API client can be expected to do. From 0.1.7 the engine applies the frame itself (`frames.py`, named by the manifest:
`frame = "qwen4"`):

- the content is the user turn: `head + content.rstrip()`, read once per input as before (media, if a model with a frame had any,
  stay inside the turn);
- each template's cue line, the text after its last newline up to the slot, opens the assistant's reply: `body.rstrip() + tail +
  cue`, the options read where they were. A template without a newline is all cue. The index's `"\n\nAs a result, X is likely
  to{?}"` becomes `<|im_end|>\n<|im_start|>assistant\n<think></think>As a result, X is likely to{?}`, exactly the study's
  client-side frame, and reads bit-identically to it;
- the empty-floor prompt is the same frame around the template alone (`head + body + tail + cue`), as the lab's floor read;
- the frame's tokens (about 20 per input) count as content tokens in `usage`;
- raw prompts (the trusted score path, the parity fixtures and `spinf-serve parity`) are not framed: a trusted caller frames its
  own prompts, and the parity references of `fixtures/README.md` stay valid.

`SPINF_FRAME=none` (or `--frame none`) turns it off for a client that frames its own prompts (the lab's harness, say): a
client-framed prompt sent to a framing engine would be framed twice. The model also answers to the hosted name `qwen4-35b-a3b-s`
(manifest alias) from 0.1.7.

**Corrected in 0.1.8: the frame's special tokens.** The compiler tokenizes every public text with the tokenizer's special tokens
split (`split_special_tokens=True`: a caller's "<|image|>" or "<|im_end|>" can never pose as a media marker or a turn boundary),
and in 0.1.7 the frame was concatenated into that text, so the model read `<|im_start|>` as six text tokens (`<`, `|`, `im`,
`_start`, `|`, `>`), `<think>` as three, and a framed content cost 32 frame tokens instead of 18. A client-side frame sent
through the public path had always read the same way, which is why the 0.1.7 check (engine frame == client frame) passed: both
were spelled out. From 0.1.8 the frame marks its own special tokens (`frames.MARK` / `END` around each, stripped from user text
first) and `compiler._tok` emits the tokenizer's ids for them, the text around them tokenized apart as the tokenizer itself does
at a special token. The visible effects: a framed content costs ~14 fewer tokens, a generated reply ends at the model's
`<|im_end|>` instead of spelling it out, and the public path's log-probs move (the raw path and the parity references do not).
The task-level gate has not been re-run on the corrected frame. How far the public path's log-probs moved, and what the
engine does about it, is §15.

## 14. Extraction and generation (0.1.8)

The `{*}` `{n}` `{$}` slots and `generate` run on Qwen4 from 0.1.8 (`qwen4_decode.py`; the manifest's `capabilities` lists
`extract` and `generate`). The engine's extraction design (docs/EXTRACTION.md) is unchanged: the templates are branches of the
scoring trees, the pass captures what the decoder needs at each template's end, and the slots of a call are decoded together in
chunks, BEAM live sequences per searched slot. What the Qwen4 decoder had to solve is the model: three kinds of layer state
(the GDN recurrence, the PLE's n-gram context, the indexer's key selection), a router in every layer that reads bf16 logits, and
the engine's promise that a generated token's log-probs are the ones the scoring pass would give the same text.

### 14.1 What the pass captures

`Stack.capture()` wraps the forward of a stream with extraction branches: per recurrent layer the state after each prefix (the
branch's segment ends at the kept position: a kept position closes its recurrent segment in `tree_plan`, so the state is the
prefix's, not the template's), the templates' q / k / v / gate / beta rows and their last four pre-conv rows; the PLE layer's
last nine conv inputs and the two n-gram ids before each template end; per attention layer K and V (the whole stream, sliced per
prefix and template by the decoder) and the raw indexer keys. The row caches are the decoder's: a template's rows are copied
once, each slot's generated rows are its own, sized by its prompt's `max_tokens`.

### 14.2 The step

A step runs every slot of the chunk through the 40 layers as one batch of rows, with the pass's kernels row for row: the
`gdn_kernels` conv / gates / post-norm, the int8 projections (`i8gemm`, `rowgemm.linear` for the small ones), `moe.forward_fast`,
the hyper-connection norm kernels. A recurrent layer re-runs the recurrence from the prefix state over the slot's rows (template
+ generated so far: the chunked kernel over one segment per slot, the same numbers as the pass's segments); the PLE layer takes
the slot's n-gram ids from its own path. The attention is the part that cannot be "the same kernel on a row": the pass's
`flex_attention` over a packed stream rounds its online softmax in the order it visits key blocks, and a plain fp32 matmul
attention differs from it by ~5e-3 relative. That is enough to flip an expert: the routers read bf16 logits a 1/32 step apart,
a 0.03-logit gap chose expert 92 over 115 in one layer, and the generated distribution drifted up to 0.4 nat from the pass's
over 40 layers (teacher-forcing test, full model). So the decoder lays the chunk's K / V out as the packer would: each group's
full prefix blocks first, then one 128-aligned region per slot holding the prefix tail, the template and the generated keys at
the offsets the pass gave them; the queries of a group's slots share one 128-row query block whose mask lists the group's prefix
blocks and the slots' region blocks, all as partial blocks (the pass's last block of a job is all-partial too: it holds the pads),
visited in the same order. The kernel then produces the pass's bits: a slot whose visible length reaches a block multiple needs
a block of its own for that step (the pass would have given it full blocks, which the kernel visits after the partial ones);
those steps run eagerly. Past the indexer's dense limit (2,051 tokens) the selection is recomputed per step from the pooled
groups (the prefix's pooled keys once, the tail's per step) and written into the mask's table, the same groups as the pass's
`qwen4.plan` (checked at 2,048 and 2,100 tokens: the step that crosses the limit and the steps after it).

The step is captured in a CUDA graph once per chunk and replayed (`Qwen4Options.decode_graphs`, on): about 1,500 launches a
step, and the Python of a step took as long as its kernels (81 ms at 60 slots on 3,000-token prefixes; 64 ms replayed). The
mask's tables live in fixed tensors rewritten when a slot's token enters another region block; the selection runs for every slot
once any slot of the chunk can pass the limit (a dense slot's row is never read).

### 14.3 What it proves

`tests/test_qwen4_decode_gpu.py` (opt-in, on the checkpoint, 4 layers): greedy generation reproduces the scoring pass's
log-probs of the same text within 1e-4 at prefixes of 30, 251 (the own-block step), 2,048 and 2,100 tokens, and three jobs
decoded together with different `max_tokens` generate what each generates alone. On the full model the teacher-forced steps
agree to 1e-5 at 30 and 3,000 tokens (the attention's fp32 accumulation order inside a block is the only difference left, and it
does not reach the routers). The scoring pass itself is untouched: `spinf-serve parity` against the 0.1.6 reference
(`fixtures/wikinews_20261024.spinf-qwen4-35b-a3b-int4.r3.json.gz`) reproduces bit for bit on this branch (lp_exact_share 1.0 on both passes, 1,344 cells, fresh compile caches).

### 14.4 Speed (RTX 4090, `token_budget 8192`, graphs on)

A news-extraction load, 5 slots per input (two numbers, two short texts, one generated sentence of 24 tokens):

| prefixes | inputs | wall | decode steps | peak memory |
|---|---|---|---|---|
| 1,500 tokens | 24 | 10.9 s | 125 (5 chunks of 5 groups, 25 steps each) | 20.8 GiB |
| 3,000 tokens | 16 | 11.1 s | 100 | 21.9 GiB |

A step costs 47 ms at 60 slots and 60 ms at 150 on 1,500-token prefixes (80 ms at 150 slots on 3,000): the experts' weights
are read once per step whatever the row count (~13 GB of int4 experts touched at 60 rows x 8 experts per layer: about 20 ms of
the step), the attention kernel takes ~14 ms (its time is the visited blocks' mask evaluation, not the arithmetic: fewer slots
per query block measured slower), the indexer's selection ~5 ms past the limit, the rest the dense projections, the recurrence
and the lm head. The decode budgets (`model.py`: groups held 3 GiB, a chunk 3.5 GiB, both estimated as the decoder allocates
them, ~15 % over) let a chunk hold 5 groups of 5 prompts at 1,500 tokens. The same 24 inputs took 16.6 s with the per-chunk
row caches padded to the longest prompt and 2 groups per chunk. What remains: the BEAM slots a `generate` slot does not use
are computed anyway (as on the other stacks), the mask evaluation could read fewer tables, and the lm head runs in bf16 over the
live rows only (1.3 ms).

## 15. Two readings: inside the chat frame and as sent (0.1.9)

The 0.1.8 correction (§13) turned out to move the public path's reads much more than a token count suggests, because the
special tokens are the switch between two models. With `<|im_start|>` and `<|im_end|>` present as tokens the model is the
assistant the chat fine-tuning made: it answers. With them absent (or spelled out as text, as every public request until 0.1.7
had them) it is the base model it was trained from: it continues the document. The fine-tuning does not remove the second
behaviour; the special tokens select the first, and nothing else does (the words `im_start`, `assistant` and `think` written as
plain text in front of a long article leave the model in the continuation reading).

The two readings give different log-probabilities to the same option words, and the difference is not noise:

| cue after an article (raw path, the live engine) | as sent: ` rise` / ` fall` | inside the frame: ` rise` / ` fall` |
|---|---|---|
| OPEC+ raises output: "global oil supply is likely to" | -2.37 / -8.08 | -8.51 / -16.77 |
| OPEC+ raises output: "the oil price is likely to" | -8.69 / -3.30 | -12.54 / -7.24 |
| tankers seized in Hormuz: "the oil price is likely to" | -1.98 / -7.19 | -1.28 / -8.85 |
| China refinery runs fall: "global oil supply is likely to" | -2.44 / -3.84 | -6.12 / -10.51 |

As sent, the two words are natural next tokens (4-14 % of the next-token mass between them) and the log-odds is a reading of
the article. Inside the frame the assistant wants to write a sentence ("increase in the near term", "face continued downward
pressure": what a `generate` slot on the same cue returns), the two words take 0.1-0.4 % of the mass, and the log-odds is the
difference of two unlikely tokens: the same sign most of the time, a wider spread. On a news index read with such cues, the
0.1.8 reads agreed with the pre-0.1.8 reads of the same articles at an article-level correlation of 0.63 (median; article sd
1.8 vs 1.4), i.e. as two different readers agree. Classification-style templates ("Question: ... Answer:" with the options
listed) are what the chat reading was gated on (§10.5: the lab's raw path, inside the frame), and what the model card's numbers
describe; continuation-style cues were never gated in either reading.

From 0.1.9 the request chooses the reading, and the default follows the kind of work (`protocol.Scoring.frame`,
[scoring-api.md](scoring-api.md#fields)):

- `auto` (the default): the generated slots are read inside the frame (an answer wants the assistant; outside the frame a
  generated continuation rambles on as the document would), the scored questions and the searched slots as sent;
- `chat`: every query inside the frame (the 0.1.8 behaviour, the gated reading);
- `none`: no query inside it;
- `queries[].frame` (`chat` / `none`) overrides per query.

The compiler builds one prefix per reading an input needs (`compile_request`: the readings of an input are the partitions of its
queries by frame; the job keys `("in", i)` and `("in", i, "qwen4")`, the floor jobs `("floor",)` and `("floor", "qwen4")`), so an
input with both a scored question and a generated slot is read twice and its content tokens count for each reading. Each query
result carries `frame: "chat" | "none"`. A model without a frame (Gemma, Qwen3.8) reads everything as sent and rejects `chat`
(`400 invalid_field`). The raw path (trusted callers' `prompts`), the parity references and the lab harness are untouched: a
trusted caller frames its own prompts, or not. The system fingerprint changes with the release as always; the reading of a
scored query under `auto` on Qwen4 changes from 0.1.8 (inside the frame) to 0.1.9 (as sent), which is the point: callers who
want 0.1.8's reads send `scoring.frame: "chat"`.

The caller's text can never carry the frame's sentinels (`protocol.MARK` / `END`, which `compiler._tok` turns into special-token
ids): from 0.1.9 they are stripped at validation from message text, templates, options and combination values, on every model
(until 0.1.8 only a framed path stripped them, and a model without a frame would have refused such a text with a 500).

