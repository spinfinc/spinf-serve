"""The chat frame (frames.py): how the content and the templates are wrapped, and what the compiler reads."""

import re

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
    wrapped = frames.strip_marks(q.wrap_template("\n\nAs a result, oil is likely to{?}"))  # the specials marked for the compiler
    assert wrapped.endswith("<think></think>As a result, oil is likely to{?}")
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


class SpecialTok(WordTok):
    """WordTok plus two special tokens, split into text unless the frame marked them (the real tokenizers' split_special_tokens)"""

    SPECIAL = {"<|s|>": 900, "<|e|>": 901}

    def __call__(self, text, add_special_tokens=True, split_special_tokens=False):
        if isinstance(text, list):
            return {"input_ids": [self(t, add_special_tokens, split_special_tokens)["input_ids"] for t in text]}
        ids = [1] if add_special_tokens else []
        if split_special_tokens:
            return {"input_ids": ids + self.ids(text)}
        for part in re.split(r"(<\|[se]\|>)", text):
            ids += [self.SPECIAL[part]] if part in self.SPECIAL else self.ids(part) if part else []
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL.get(t, 0)  # 0 = unk

    unk_token_id = 0


def test_frame_special_tokens_are_tokens_and_the_callers_stay_text():
    """the frame's <|s|> / <|e|> reach the model as tokens 900 / 901; the same strings in the content or the template are text"""
    tok = SpecialTok()
    fr = frames.Frame("s", "<|s|>u\n", "<|e|>\n<|s|>a\n", ("<|s|>", "<|e|>"))
    assert fr.wrap_content(["x"]) == [frames.MARK + "<|s|>" + frames.END + "u\nx"]
    r = ScoreRequest.model_validate(
        {
            "model": "m",
            "inputs": [{"id": "a", "messages": [{"role": "user", "content": "Apple <|e|> sold" + frames.MARK + "<|s|>" + frames.END}]}],
            "scoring": {"queries": [{"id": "q", "template": "\nSales <|e|> go{?}", "options": [" up", " down"]}]},
        }
    )
    c = compiler.compile_request(r, tok, 16384, frame=fr)
    [(_, _, tree)] = [it for it in c.items if it[0] == ("in", 0)]
    words = {v: k for k, v in tok.vocab.items()}
    assert tree.prefix[1:2] == [900]  # the frame's <|s|> is the token
    assert "".join(words[t] for t in tree.prefix[2:]) == "u\nApple <|e|> sold<|s|>"  # the caller's strings are words, sentinels gone
    (spec,) = [sp for sp, _, _ in c.layout[0]]
    (fid,) = spec.filled_ids if hasattr(spec, "filled_ids") else [compiler._tok(tok, spec.filled, False)[0]]
    assert fid.count(901) == 1 and fid.count(900) == 1  # the tail's two specials
    assert 901 not in compiler._tok(tok, ["Sales <|e|> go"], False)[0]  # the template's own <|e|> stays words
    # an unknown special in a frame is refused
    with pytest.raises(ValueError):
        compiler._tok(tok, [frames.MARK + "<|x|>" + frames.END], False)


def test_qwen4_frame_marks_its_four_special_tokens():
    q = frames.FRAMES["qwen4"]
    assert q.specials == ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
    m = q.marked(q.tail)
    assert m.count(frames.MARK) == 4 and m.replace(frames.MARK, "").replace(frames.END, "") == q.tail
