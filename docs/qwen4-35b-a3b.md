# Qwen4-35B-A3B on one 24 GB card

spinf-serve serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), a 35B-parameter mixture-of-experts model
(3B active per token), on a single 24 GB GPU: options scoring, extraction slots and generation from one read of the content,
with the batch invariance the other stacks have. The checkpoint is ours,
[`spinf/qwen4-35b-a3b-int4`](https://huggingface.co/spinf/qwen4-35b-a3b-int4): the 256 routed experts per layer in GPTQ
int4, every dense projection in int8, the 160M-row n-gram embedding table in fp8. The transformer takes about 21 GiB of GPU
memory at a token budget of 8,192; the n-gram table (20.5 GB) lives in host RAM. The port is described layer by layer in
[QWEN4.md](QWEN4.md); this page is the summary.

## Speed

Measured on one RTX 4090 over a decision job list of 2,211 jobs (4,786 prompts, 1.41M tokens once packed): the hosted
API's own workload, sent over HTTP to spinf-serve and to vLLM serving the same checkpoint ([QWEN4.md §10.4,
§12.4](QWEN4.md)).

| one RTX 4090, warm | spinf-serve 0.1.6 and later | vLLM, prefix caching |
|---|---|---|
| the whole job list | **66.5 s** | 120 to 135 s |
| tokens computed per second | **21,800** | 13,800 to 14,800 |
| prompt tokens per second, as the client counts them | **48,100** | |

The engine runs the experts as stored (exact int32 dot products on the int4 weights, a grouped Triton kernel), the dense
projections and the hyper-connections in block-scaled int8, and compiles the elementwise work; a news article asked its
questions is read once and the questions are laid out as branches of that read. A fresh server loads the model in 68 s
(37 s when the files are in the page cache).

Extraction and generation decode through the scoring pass's own kernels, bit-identical to it: 24 inputs of 1,500 tokens
with five slots each (two numbers, two short texts, a generated sentence) take 10.9 s ([QWEN4.md §14](QWEN4.md)).

## Quality

On eleven public decision benchmarks (20k test items, label-free prompts, exact log-probabilities) the engine reads a mean of
**80.54**, against 80.28 for the bf16/FP8 original served by vLLM on an H100 and 77.04 for a public all-int4 GPTQ copy
([QWEN4.md §12.5](QWEN4.md), the model card). Keeping the dense path in 8 bits is what buys the three points over the
public int4 copies: only the routed experts are int4, everything the whole batch flows through stays int8 or bf16.

A read's log-probabilities do not depend on what else is in the batch: 156 of 156 reads bit-identical alone, packed with
other inputs, and packed in reverse order ([QWEN4.md §12.3](QWEN4.md)). The model's own numerics are more sensitive than
a dense model's (a routing decision at the edge flips with the other questions on the same content); what the engine
guarantees is that the same request gets the same answer, in every process ([probe.md](probe.md#the-feature-matrix)).

For pure scoring and classification a dense model still reads more steadily: a mixture of experts routes every token, and a
routing decision at the edge moves a probability more than a dense model's rounding does, so on our index-style reads
Qwen3.8-27B and Gemma 4 12B give tighter day-to-day numbers. What Qwen4 offers is the ratio: quality within a point of the
FP8 original at well above a dense 27B's throughput on the same card (the dense Qwen3.8 stack reads 15,200 tokens/s where
Qwen4 computes 21,800, [QWEN4.md §4](QWEN4.md)).

## Two readings

Qwen4 is an instruction-tuned model. Inside its chat template it answers as an assistant; outside it, with the special
tokens absent, it continues the text as a base model, and the two readings give different probabilities to the same answer
words. The engine applies the chat frame itself, so callers send plain content and templates, and the request chooses the
reading (`scoring.frame`: `auto`, the default, frames the generated slots and reads scored questions as sent; `chat`
frames every query; `none` frames none; [QWEN4.md §15](QWEN4.md), [scoring-api.md](scoring-api.md#fields)).

## Run it

```sh
pip install "spinf-serve[server]"
spinf-serve serve spinf/qwen4-35b-a3b-int4 --token-budget 8192 --no-media
```

Linux, one NVIDIA GPU with 24 GB (Ada or later), about 24 GB of free host RAM for the n-gram table, 45 GB of disk for the
checkpoint. Text only: images and video are not implemented on this stack (`--no-media`). `spinf-serve probe URL --features`
checks every feature on the running server and `--limits` measures what the card takes ([probe.md](probe.md)). The same
model is served by the hosted API as `qwen4-35b-a3b-s`.

## Versions

0.1.4 the fast path; 0.1.6 the current numerics (21.8k tokens/s); 0.1.7 the chat frame applied by the engine; 0.1.8
extraction and generation; 0.1.9 the two readings; 0.1.10 extraction decoding of hundreds of slots within the 24 GB card.
The release notes are on [GitHub](https://github.com/spinfinc/spinf-serve/releases).
