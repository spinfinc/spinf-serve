# Probe: features and limits of a running server

`spinf-serve probe` is a black-box check of a server from the client's side, with the public scoring API only: the same
requests a client sends. It answers two questions about a deployment (this engine on a card, or a hosted model):

- **Does every feature work?** One small request per feature of the served model, each checked for its status and the
  shape and sanity of its answer.
- **How much does it take?** Each axis of a request grows until the server refuses or fails: the largest that works, what
  the first refusal said, and the throughput on the way. Then the same call with 1, 2, 4, … in flight: throughput against
  concurrency.

```sh
spinf-serve probe http://localhost:8000                        # features and limits of a local server
spinf-serve probe http://localhost:8000 --token T --features   # the feature matrix only
spinf-serve probe http://localhost:8000 --limits --concurrency 16 --out report.json
spinf-serve probe https://api.spinf.com --token ssk-... --model spinf-12b --features
```

Options: `--only name,name` runs the named cases or axes; `--max-inputs` bounds the sweeps (default 256 inputs per call);
`--quick` shortens them; `--timeout` is per call (600 s); `--out` writes the report as JSON with every case, step and the
server's `usage` and timing. The exit status is 0 when every feature case passed.

Run it after installing a server, after a release, and when sizing a card: the limits run takes a few minutes on a 4090
and sends requests up to the server's configured limits (`GET /v1/models`), so run it against a server that has no other
traffic (the sweeps reach the card's memory on purpose; a request that does not fit is refused with `413
request_too_large`, not charged, and the engine keeps serving).

## The feature matrix

| case | what it sends | what it checks |
|---|---|---|
| `score` | one content, one question, two answers | 200; `p` sums to 1; `logprob` ≤ 0; `residual` in [0, 1]; `floor_p` present |
| `floor_off` | `empty_floor: false`, `case_insensitive: false` | floors absent |
| `placeholders` | `{thing}` with two `combinations` | the combinations echoed in order |
| `values_all` | three placeholders, `combinations: "all"` | 2 × 2 × 2 = 8 combinations |
| `groups` | one ungrouped question, two in a group | query order kept |
| `many_inputs` | three inputs sharing a question by `query_ids`, one with its own `queries` | results in request order, the own query answered |
| `same_content` | the same text under two ids | identical scores |
| `batch_invariance` | an input alone, then packed with three others | the largest difference in its log-probs (0 on an invariant build) |
| `extract_text` | a `{*}` slot (`max_tokens` 8, `top_k` 5) | `kind: text`, answers with `text` and `p`, `mass` |
| `extract_number` | a `{n}` slot on a text that says "eleven percent" | `kind: number`, `value` 11, `p_negative` |
| `extract_currency` | a `{$}` slot on "$240" | `kind: currency`, `value` 240, `currency` |
| `generate` | a generated slot, twice | one `{text, finish}` answer, the same text both times (greedy) |
| `generate_sampled` | `n: 2` with a seed, twice | two sequences, the same with the same seed |
| `sibling_invariance` | a scored question alone, then beside a second question and beside an extraction slot | the largest change in its log-probs, reported (0 on a tree-exact engine; a stack whose kernels differ by branch layout moves, see below) |
| `frame` | `scoring.frame` chat / auto / none on the scored question alone, a generated slot under auto | a model with a chat frame: `frame` echoed, auto = as sent, chat ≠ none, the generated slot framed; a model without: `chat` → 400 `invalid_field`, no `frame` field |
| `chat_completions` | the same question through `/v1/chat/completions` | 200, input id `"0"` |
| `image` | an 8 × 8 PNG as a data URL (servers that read images) | 200, one image counted |
| `packs` | `GET /v1/packs` | 200 |
| `content_limit` | content at 90 % and 130 % of the configured content limit | 200, then 400 `content_too_long` |
| `errors` | one request per documented error | `invalid_template`, `option_boundary`, `unknown_query_id`, `duplicate_id`, `duplicate_option`, `model_not_served`, `too_many_extractions` |

Cases the served model cannot take (no `extract` or `generate` capability, no image input) are skipped, not failed.

`batch_invariance` and `sibling_invariance` are measurements, not pass / fail checks. The first packs an input next to other
inputs: the engines here keep a job's scores bit-identical whatever it is packed with ([Batch invariance](BATCH_INVARIANCE.md)).
The second changes the question set of one input: an attention-only model with static scales (the 12B) is exact there too;
a hybrid stack reads a lone branch and a forked branch through different kernels (chunked and recurrent Gated DeltaNet) and
its scores move with the layout, a little on Qwen3.8 (about 0.1 in log-prob) and more on Qwen4 (0.1 to 1.7 measured on
2026-12-28), whose expert routing flips with the rounding. Scores of such a model compare across calls only when the calls
carry the same question set for a content.

## The limit sweeps

Each axis starts small, doubles while the server answers 200, stops at the server's configured limit for that axis, and
bisects between the last 200 and the first refusal. The report gives the largest value that worked, the first refusal's
status and code, and the time and tokens per second of the largest call.

Run the sweeps against an engine nobody else is using. The server runs one call at a time, and the largest steps hold the
GPU for minutes (2,560 sixteen-token slots took 225 s on a 24 GB card): every other client's calls wait in the queue past
their deadline and fail. The feature cases are small (a few seconds each) and can run against a shared server.

| axis | the request | grows |
|---|---|---|
| `content_tokens` | one input, one question | the content, up to the configured content limit |
| `inputs_per_call` | ~400-token inputs sharing one question | the number of inputs (the processed-token limit, the body limit, the engine's memory) |
| `extraction_slots` | one-token `{*}` slots, `top_k` 20, ten per ~300-token input | the number of slots: the shape that found the 2026-12-28 out-of-memory on a 24 GB card |
| `extraction_slots_long` | the same with 16-token slots (the default) | the number of slots |
| `generated_tokens` | generated slots of 100 tokens, ten per input | the generated tokens |
| `options` | one question | the answers, up to the configured maximum |
| `combinations` | one question with a placeholder | the values, up to 1,000 |
| concurrency | a 4-input call | 1, 2, 4, … calls in flight up to `--concurrency` (default 8): wall, mean and p95 latency, tokens per second, refusals |

A result at the configured cap means the configuration binds, not the card: raise the limit (`--max-content-tokens`,
`--max-processed-tokens`, …; [Configuration](configuration.md#features-and-limits)) and run again to find the card's own
edge. A refusal with `413 request_too_large` before the cap is the card's: the engine ran out of memory on that call and
refused it. The engine runs one call on the GPU at a time and holds the rest in its queue (`--queue`), so throughput
against concurrency flattens once the card is never idle; beyond the queue the server answers `429 concurrency_limit`.
Against the hosted API the account's concurrency limit shows the same way.
