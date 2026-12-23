"""The Qwen4 MoE GPU path on the real checkpoint, opt-in: SPINF_QWEN4_CHECKPOINT (the directory) and SPINF_QWEN4_GPU=1, a CUDA
device with ~5 GB free. The first four layers only (a few seconds to load; layer 3 is the first attention layer): a packed forward
runs, the read rows are finite, and the log-probs of a job are bit-identical alone, packed with others and packed in reverse order
(docs/BATCH_INVARIANCE.md), also when the batch holds a prompt past the indexer's dense limit (the sparse selection path). The
full model's parity and invariance numbers are recorded in docs/QWEN4.md (scripts/qwen4_score.py)."""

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


@pytest.fixture(scope="module", params=["i8", "bf16"])
def scorer(request):
    """the fast path (mode i8: the W4A8 expert kernel, the block int8 GEMMs, the compiled elementwise work) and the slow
    reference path (mode bf16), both on the first four layers"""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from spinf_serve.config import EngineConfig
    from spinf_serve.scorer import Scorer

    cfg = EngineConfig(
        model_dir=CKPT, token_budget=4096, max_tokens=4096, compile=False, media=False, layers=4, warmup="none",
        stack_options=f"mode={request.param}",
    )  # fmt: skip
    return Scorer(cfg, "cuda:0")


def jobs():
    from spinf_serve.scorer import Job

    texts = [
        (
            "Here is a sentence from a story.\n\nThe trophy does not fit in the suitcase because it is too large.",
            "This sentence makes",
            [" sense", " no sense"],
        ),
        ("What is the capital of France?", " The capital of France is", [" Paris", " London", " Berlin"]),
        ("Financial news: Profit rose 20 % on strong demand.", "Sentiment:", [" positive", " neutral", " negative"]),
        ("The following is a text. " * 40 + "\n\nQuestion: Is the sky blue?\nA. Yes\nB. No", "Answer:", [" A", " B"]),
    ]
    return [Job(f"j{i}", [HEAD + body + TAIL + cue], [opts]) for i, (body, cue, opts) in enumerate(texts)]


def test_tokenizer_is_the_compat_fast_tokenizer(scorer):
    tok = scorer.tok
    ids = tok(HEAD + "x" + TAIL, add_special_tokens=True)["input_ids"]
    assert ids[0] == 248045 and 248046 in ids and ids[-2:] == [248068, 248069]  # <|im_start|> ... <think> </think>
    assert tok.eos_token_id == 248046 and tok("", add_special_tokens=True)["input_ids"] == []


def test_two_layer_forward_scores_and_is_batch_invariant(scorer):
    js = jobs()
    alone = {j.id: scorer.score([j])[j.id].logprobs for j in js}
    packed = {k: r.logprobs for k, r in scorer.score(js).items()}
    reverse = {k: r.logprobs for k, r in scorer.score(js[::-1]).items()}
    for k, lp in alone.items():
        assert all(x == x and x < 0 for x in lp[0]), (k, lp)
        assert lp == packed[k] == reverse[k], (k, lp, packed[k], reverse[k])


def test_packing_with_a_long_prompt_keeps_short_jobs_bit_identical(scorer):
    """a prompt past the indexer's dense limit (2051 tokens) brings the selection path into the batch's attention layers; the
    other jobs' scores, and the long job's own, must not change (the dense query blocks keep the tree mask's block structure)"""
    from spinf_serve.scorer import Job

    words = ["alpha", "beta", "gamma", "delta", "market", "contract", "party", "shall", "the", "of", "and", "notice", "data", "term"]
    rng = __import__("random").Random(0)
    body = " ".join(rng.choice(words) for _ in range(2400)) + "\n\nQuestion: Is the sky blue?\nA. Yes\nB. No"
    long = Job("long", [HEAD + body + TAIL + "Answer:"], [[" A", " B"]])
    assert len(scorer.tok(long.prompts[0])["input_ids"]) > 2051
    js = jobs()[:2]
    alone = {j.id: scorer.score([j])[j.id].logprobs for j in js + [long]}
    packed = {k: r.logprobs for k, r in scorer.score(js + [long]).items()}
    reverse = {k: r.logprobs for k, r in scorer.score([long] + js[::-1]).items()}
    for k, lp in alone.items():
        assert all(x == x and x < 0 for x in lp[0]), (k, lp)
        assert lp == packed[k] == reverse[k], (k, lp, packed[k], reverse[k])
