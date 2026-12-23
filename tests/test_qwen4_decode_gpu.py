"""Decoding on the Qwen4 MoE stack (qwen4_decode), opt-in as test_qwen4_gpu: SPINF_QWEN4_CHECKPOINT and SPINF_QWEN4_GPU=1, the
first four layers (3 Gated DeltaNet, the PLE in layer 1, the first indexed-attention layer). Teacher forcing: a greedy generation
of a few tokens, step by step, must match what the scoring pass predicts after the same tokens (the scoring pass reads the prompt
plus the generated prefix through the packed path and the decoder's first step uses its log-probs): same argmax token at every
step, log-probs within the rounding of the two paths. Then the extraction search returns answers, and packing several jobs does
not change a job's generation."""

import os

import pytest

CKPT = os.environ.get("SPINF_QWEN4_CHECKPOINT", "")
pytestmark = pytest.mark.skipif(
    not (os.environ.get("SPINF_QWEN4_GPU") == "1" and os.path.isfile(os.path.join(CKPT, "config.json"))),
    reason="opt-in: SPINF_QWEN4_GPU=1 and SPINF_QWEN4_CHECKPOINT",
)
torch = pytest.importorskip("torch")

HEAD = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
TOL = 1e-4  # the decoder's step is bit-identical to the scoring pass on the same tokens (qwen4_decode docstring)


@pytest.fixture(scope="module")
def scorer():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from spinf_serve.config import EngineConfig
    from spinf_serve.scorer import Scorer

    cfg = EngineConfig(model_dir=CKPT, token_budget=4096, max_tokens=4096, compile=False, media=False, layers=4, warmup="none")
    return Scorer(cfg, "cuda:0")


def ids_of(scorer, text: str) -> list[int]:
    return scorer.tok(text, add_special_tokens=True)["input_ids"]


def gen_prompt(key, ids, max_tokens: int):
    from spinf_serve.extract import ExtractPrompt, Generate

    return ExtractPrompt(key=key, ids=ids, kind="text", stop="\n", max_tokens=max_tokens, gen=Generate(temperature=0.0, n=1))


def traced(scorer, jobs):
    """scorer.extract with the decode trace on and the end event ignored (a four-layer model's distribution makes the end the
    greedy choice at once; the decoder's numerics are what is under test, the stop logic has its CPU tests) -> (found, trace)"""
    from spinf_serve import decode
    from spinf_serve import extract as ex

    real = ex.gen_next
    decode.TRACE = []
    ex.gen_next = lambda gen, rng, end_lp, top_lp, top_ids: int(top_ids[0])
    try:
        found = scorer.extract(jobs)
        return found, decode.TRACE
    finally:
        decode.TRACE = None
        ex.gen_next = real


def prefix_of(scorer, n: int) -> list[int]:
    """a chat-framed prefix of exactly n tokens (filler trimmed to fit)"""
    head = ids_of(scorer, HEAD)
    tail = scorer.tok(TAIL, add_special_tokens=False)["input_ids"]
    filler = scorer.tok(" ".join(["The committee reviewed the proposal and noted several points."] * 400), add_special_tokens=False)[
        "input_ids"
    ]
    need = n - len(head) - len(tail)
    assert 0 < need <= len(filler)
    return head + filler[:need] + tail


@pytest.mark.parametrize(
    "P",
    [
        30,  # a short prompt: every step dense, the query block shared
        251,  # with the 2-token template, 256 tokens visible at step 2: the pass's pad-free block, the slot's own query block
        2048,  # the token's path index reaches the indexer's dense limit (2051) at step 1: selection from then on
        2100,  # past the limit from the first step
    ],
)
def test_greedy_generation_matches_teacher_forced_scoring(scorer, P):
    """the decoder's step on token t equals the scoring pass's prediction after template + generated[:t]: the same kernels on
    the same rows, the attention through the pass's flex kernel over the same key blocks (qwen4_decode docstring)"""
    from spinf_serve.extract import ExtractJob

    prefix = prefix_of(scorer, P)
    template = scorer.tok("The sea", add_special_tokens=False)["input_ids"]
    assert len(template) == 2
    n_steps = 5
    found, trace = traced(scorer, [ExtractJob(prefix=prefix, media=[], prompts=[gen_prompt("g", template, n_steps)])])
    assert found["g"].gen and found["g"].gen[0][1] == "length"
    # the decoder's per-step choice: step s decoded from the distribution after template + generated[:s]
    chain = []  # (token, log-prob) per step for the one slot
    for _, row_of, tops, lps in trace:
        slot = min(row_of)  # the slot's beam 0 (one prompt, one sequence)
        r = row_of[slot]
        chain.append((tops[r], lps[r]))
    assert len(chain) >= n_steps, chain
    # teacher forcing: the scoring pass after template + the first s generated tokens predicts the same next token
    gen = [t for t, _ in chain]
    for s in range(1, n_steps):
        job = ExtractJob(prefix=prefix, media=[], prompts=[gen_prompt("tf", template + gen[:s], 1)])
        _, tr = traced(scorer, [job])
        step0 = tr[0]
        r = step0[1][min(step0[1])]
        tok, lp = step0[2][r], step0[3][r]
        assert tok == gen[s], (s, tok, gen[s], scorer.tok.decode([tok]), scorer.tok.decode([gen[s]]))
        assert abs(lp - chain[s][1]) < TOL, (s, lp, chain[s][1])


def test_packing_does_not_change_a_generation(scorer):
    """three jobs decoded together (one group each, one chunk) generate what each generates alone: the step's kernels are
    row-wise, the attention through the pass's kernel over the shared stream. The prompts' max_tokens differ (each slot's
    generated rows are its own prompt's). The search slots run too (a four-layer model finds no answers above the floor, the
    search itself must just run)"""
    from spinf_serve.extract import ExtractJob, ExtractPrompt

    prefix_a = ids_of(scorer, HEAD + "The capital of France is Paris. The capital of Italy is Rome." + TAIL)
    prefix_b = ids_of(scorer, HEAD + "Profit rose 20 % to 1,250 million on strong demand." + TAIL)
    ta = scorer.tok('The capital of France is "', add_special_tokens=False)["input_ids"]
    tb = scorer.tok("Profit rose to", add_special_tokens=False)["input_ids"]
    ja = ExtractJob(prefix=prefix_a, media=[], prompts=[gen_prompt("ga", ta, 4)])
    jb = ExtractJob(
        prefix=prefix_b, media=[], prompts=[gen_prompt("gb", tb, 6), ExtractPrompt(key="n", ids=tb, kind="number", stop="", max_tokens=3)]
    )
    jc = ExtractJob(prefix=prefix_a, media=[], prompts=[ExtractPrompt(key="t", ids=ta, kind="text", stop='"', max_tokens=5)])
    alone = {}
    traces = {}
    for j in (ja, jb, jc):
        f, tr = traced(scorer, [j])
        alone.update(f)
        traces.update({k: tr for k in f})
    packed, tr_all = traced(scorer, [ja, jb, jc])
    assert isinstance(packed["n"].answers, dict) and isinstance(packed["t"].answers, dict)
    for k in ("ga", "gb"):
        assert packed[k].gen[0] == alone[k].gen[0], (k, packed[k].gen, alone[k].gen)
