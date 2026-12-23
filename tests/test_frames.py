"""The chat frame (frames.py): how the content and the templates are wrapped, and what the compiler reads."""

import pytest
from test_protocol_compiler import WordTok

from spinf_serve import compiler, frames
from spinf_serve.config import EngineConfig
from spinf_serve.manifests import catalog, resolve
from spinf_serve.protocol import ScoreRequest, content_segments

# a word-token-friendly frame with the Qwen4 frame's shape (the real one's special tokens are single tokens for its tokenizer)
F = frames.Frame("t", "SYS\nUSER\n", "\nEND\nASSISTANT\n")


def test_wrap_template_cue_line_opens_the_assistant_turn():
    # one cue line (the index's templates): the newlines before it go, the cue follows the tail
    assert F.wrap_template("\n\nAs a result, {thing} is likely to{?}") == "\nEND\nASSISTANT\nAs a result, {thing} is likely to{?}"
    # a body before the cue stays in the user turn; its trailing whitespace goes
    assert F.wrap_template("\n\nQuestion: is it good? \nAnswer:{?}") == "\n\nQuestion: is it good?\nEND\nASSISTANT\nAnswer:{?}"
    # no newline: all cue
    assert F.wrap_template(" Sentiment:{?}") == "\nEND\nASSISTANT\n Sentiment:{?}"
    # extraction slots and the text after them are kept; escaped braces are not slots
    assert F.wrap_template('\nName: "{*}"') == '\nEND\nASSISTANT\nName: "{*}"'
    assert F.wrap_template("\n{{?}} means {?}") == "\nEND\nASSISTANT\n{{?}} means {?}"


def test_wrap_content_head_and_trailing_whitespace():
    assert F.wrap_content(["Apple sold more phones.\n\n"]) == ["SYS\nUSER\nApple sold more phones."]
    assert F.wrap_content([]) == ["SYS\nUSER\n"]
    assert F.wrap_content(["  \n"]) == ["SYS\nUSER\n"]
    media = object()
    assert F.wrap_content(["a ", media]) == ["SYS\nUSER\na ", media]  # media last: nothing stripped, head before the text
    assert F.wrap_content([media, "a "]) == ["SYS\nUSER\n", media, "a"]  # hoisted media first: the head still opens the turn


def test_qwen4_frame_is_the_gates_frame():
    q = frames.FRAMES["qwen4"]
    assert q.head == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
    assert q.tail == "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    # the reply follows the closing think tag directly: no newline between the tail and the cue
    assert q.wrap_template("\n\nAs a result, oil is likely to{?}").endswith("<think></think>As a result, oil is likely to{?}")
    assert frames.get("") is None and frames.get("none") is None and frames.get("qwen4") is q
    with pytest.raises(ValueError):
        frames.get("llama")


def test_manifest_and_config_carry_the_frame():
    m = resolve("qwen4-35b-a3b-s")
    assert m.id == "spinf/qwen4-35b-a3b-int4" and m.frame == "qwen4" and m.engine_defaults()["frame"] == "qwen4"
    assert all(mm.frame == "" for k, mm in catalog().items() if k != m.id)  # the others read prompts as sent
    assert EngineConfig.from_manifest("spinf/qwen4-35b-a3b-int4").frame == "qwen4"
    assert EngineConfig.from_manifest("spinf/qwen4-35b-a3b-int4", frame="none").frame == "none"  # a client that frames itself
    with pytest.raises(ValueError):
        EngineConfig(frame="llama")


def test_compiler_frames_content_templates_and_floors():
    tok = WordTok()
    r = ScoreRequest.model_validate(
        {
            "model": "m",
            "inputs": [{"id": "a", "messages": [{"role": "user", "content": "Apple sold more phones.\n"}]}],
            "scoring": {
                "queries": [
                    {"id": "q", "template": "\n\nSales will go{?}", "options": [" up", " down"]},
                    {"id": "r", "template": "\nQuestion: good?\nAnswer:{?}", "options": [" yes", " no"], "empty_floor": True},
                ]
            },
        }
    )
    c = compiler.compile_request(r, tok, 16384, frame=F)
    (spec_q, _, _), (spec_r, _, _) = c.layout[0]
    assert spec_q.filled == ["\nEND\nASSISTANT\nSales will go"] and spec_r.filled == ["\nQuestion: good?\nEND\nASSISTANT\nAnswer:"]
    # the input's job reads head + content (stripped) once, then the two framed templates as branches
    [(_, _, tree)] = [it for it in c.items if it[0] == ("in", 0)]
    words = {v: k for k, v in tok.vocab.items()}
    prefix_text = "".join(words[t] for t in tree.prefix[1:])  # after <bos>
    assert prefix_text == "SYS\nUSER\nApple sold more phones."
    assert c.usage["content_tokens"] == len(tok.ids("SYS\nUSER\nApple sold more phones."))
    # the floor job: head + the framed template alone
    [(_, _, floor)] = [it for it in c.items if it[0] == ("floor",)]
    assert "".join(words[t] for t in floor.prefix[1:]) == "SYS\nUSER\n"
    # without a frame nothing changes
    c0 = compiler.compile_request(r, WordTok(), 16384)
    assert c0.layout[0][0][0].filled == ["\n\nSales will go"]


def test_content_segments_unchanged_by_import():
    # the frame is applied in the compiler, not in the protocol: content_segments stays the plain text
    q = {"id": "q", "template": "\nq{?}", "options": [" a", " b"]}
    r = ScoreRequest.model_validate(
        {"model": "m", "inputs": [{"id": "a", "messages": [{"role": "user", "content": "x "}]}], "scoring": {"queries": [q]}}
    )
    assert content_segments(r.inputs[0], "inputs.0") == ["x "]
