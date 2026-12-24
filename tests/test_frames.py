"""The chat frame (frames.py): how the content and the templates are wrapped, and what the compiler reads."""

import re

import pytest
from test_protocol_compiler import WordTok, fake_score_grouped

from spinf_serve import compiler, frames
from spinf_serve.config import EngineConfig
from spinf_serve.manifests import catalog, resolve
from spinf_serve.protocol import Rejected, ScoreRequest, content_segments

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
                "frame": "chat",  # every query inside the frame (the default, auto, frames the generated slots only: below)
                "queries": [
                    {"id": "q", "template": "\n\nSales will go{?}", "options": [" up", " down"]},
                    {"id": "r", "template": "\nQuestion: good?\nAnswer:{?}", "options": [" yes", " no"], "empty_floor": True},
                ],
            },
        }
    )
    c = compiler.compile_request(r, tok, 16384, frame=F)
    (spec_q, _, _), (spec_r, _, _) = c.layout[0]
    assert spec_q.filled == ["\nEND\nASSISTANT\nSales will go"] and spec_r.filled == ["\nQuestion: good?\nEND\nASSISTANT\nAnswer:"]
    # the input's job reads head + content (stripped) once, then the two framed templates as branches
    [(_, _, tree)] = [it for it in c.items if it[0] == ("in", 0, "t")]
    words = {v: k for k, v in tok.vocab.items()}
    prefix_text = "".join(words[t] for t in tree.prefix[1:])  # after <bos>
    assert prefix_text == "SYS\nUSER\nApple sold more phones."
    assert c.usage["content_tokens"] == len(tok.ids("SYS\nUSER\nApple sold more phones."))
    # the floor job: head + the framed template alone
    [(_, _, floor)] = [it for it in c.items if it[0] == ("floor", "t")]
    assert "".join(words[t] for t in floor.prefix[1:]) == "SYS\nUSER\n"
    # a model without a frame cannot read inside one
    with pytest.raises(Rejected) as e:
        compiler.compile_request(r, WordTok(), 16384)
    assert e.value.code == "invalid_field" and e.value.param == "scoring.frame"
    r0 = r.model_copy(update={"scoring": r.scoring.model_copy(update={"frame": "auto"})})
    c0 = compiler.compile_request(r0, WordTok(), 16384)
    assert c0.layout[0][0][0].filled == ["\n\nSales will go"] and c0.frame == ""
    assert "frame" not in compiler.assemble(c0, r0, fake_score_grouped(c0.items))["results"][0]["queries"][0]


def _words(tok, ids):
    words = {v: k for k, v in tok.vocab.items()}
    return "".join(words[t] for t in ids)


def test_auto_frames_the_generated_slots_only():
    """the default reading: scored and searched queries as sent (the base-model continuation), generated slots inside the frame;
    an input with both is read once per prefix, its content counted for each; the floors follow their query's reading"""
    tok = WordTok()
    r = ScoreRequest.model_validate(
        {
            "model": "m",
            "inputs": [{"id": "a", "messages": [{"role": "user", "content": "Apple sold more phones.\n"}]}],
            "scoring": {
                "queries": [
                    {"id": "q", "template": "\n\nSales will go{?}", "options": [" up", " down"]},
                    {"id": "x", "template": '\n\nThe company is "{*}"', "max_tokens": 4},
                    {"id": "g", "template": "\n\nSummary: {*}", "generate": True, "max_tokens": 8},
                ]
            },
        }
    )
    c = compiler.compile_request(r, tok, 16384, frame=F)
    assert c.frame == "t"
    sq, sx, sg = (sp for sp, _, _ in c.layout[0])  # the request's order is kept
    assert (sq.q.id, sx.q.id, sg.q.id) == ("q", "x", "g")
    assert (sq.frame, sx.frame, sg.frame) == ("", "", "t")
    assert sq.filled == ["\n\nSales will go"] and sx.filled == ['\n\nThe company is "'] and sg.filled == ["\nEND\nASSISTANT\nSummary: "]
    plain = [it for it in c.items if it[0] == ("in", 0)]
    framed = [it for it in c.items if it[0] == ("in", 0, "t")]
    assert len(plain) == 1 and len(framed) == 1
    assert _words(tok, plain[0][2].prefix[1:]) == "Apple sold more phones.\n"  # as sent (no stripping outside the frame)
    assert _words(tok, framed[0][2].prefix[1:]) == "SYS\nUSER\nApple sold more phones."
    assert c.usage["content_tokens"] == len(tok.ids("Apple sold more phones.\n")) + len(tok.ids("SYS\nUSER\nApple sold more phones."))
    # the scored query's floor is the plain one; no framed floor (the generated slot has none)
    assert [it[0] for it in c.items if it[0][0] == "floor"] == [("floor",)]
    assert ("\n\nSales will go", (" up", " down"), True, "") in c.floor_index
    # the slots branch from their own reading's tree
    assert [p.key for _, p in plain[0][2].xbranches] == [("x", 0, 1, 0)]
    assert [p.key for _, p in framed[0][2].xbranches] == [("g", 0, 2, 0)] or [p.key for _, p in framed[0][2].xbranches] == [("x", 0, 2, 0)]
    out = compiler.assemble(c, r, fake_score_grouped(c.items), {})["results"][0]["queries"]
    assert [(q["id"], q["frame"]) for q in out] == [("q", "none"), ("x", "none"), ("g", "chat")]


def test_frame_overrides_per_request_and_per_query():
    tok = WordTok()
    base = {
        "model": "m",
        "inputs": [{"id": "a", "messages": [{"role": "user", "content": "Apple sold more phones."}]}],
        "scoring": {
            "queries": [
                {"id": "q", "template": "\n\nSales will go{?}", "options": [" up", " down"]},
                {"id": "g", "template": "\n\nSummary: {*}", "generate": True, "max_tokens": 8},
            ]
        },
    }
    # none: nothing framed, the generated slot included; the query's own frame wins over the request's
    r = ScoreRequest.model_validate({**base, "scoring": {**base["scoring"], "frame": "none"}})
    c = compiler.compile_request(r, tok, 16384, frame=F)
    assert [sp.frame for sp, _, _ in c.layout[0]] == ["", ""] and all(it[0] == ("in", 0) for it in c.items if it[0][0] == "in")
    qs = [dict(base["scoring"]["queries"][0], frame="chat"), base["scoring"]["queries"][1]]
    r = ScoreRequest.model_validate({**base, "scoring": {"queries": qs, "frame": "none"}})
    c = compiler.compile_request(r, tok, 16384, frame=F)
    assert [sp.frame for sp, _, _ in c.layout[0]] == ["t", ""]
    assert [it[0] for it in c.items if it[0][0] == "floor"] == [("floor", "t")]
    # chat for every query: one framed prefix, one tree
    r = ScoreRequest.model_validate({**base, "scoring": {**base["scoring"], "frame": "chat"}})
    c = compiler.compile_request(r, tok, 16384, frame=F)
    assert [sp.frame for sp, _, _ in c.layout[0]] == ["t", "t"] and len([it for it in c.items if it[0][0] == "in"]) == 1
    # a query asking for the frame on a model without one
    r = ScoreRequest.model_validate({**base, "scoring": {"queries": qs}})
    with pytest.raises(Rejected) as e:
        compiler.compile_request(r, tok, 16384)
    assert e.value.param == "scoring.queries.0.frame"
    # a shared query read in two frames by two inputs has a spec per reading
    two = {**base, "inputs": base["inputs"] + [{"id": "b", "messages": [{"role": "user", "content": "Mac margins fell."}], "queries": []}]}
    two["inputs"][1]["queries"] = [dict(base["scoring"]["queries"][0], id="own", frame="chat")]
    r = ScoreRequest.model_validate(two)
    c = compiler.compile_request(r, tok, 16384, frame=F)
    assert [[sp.frame for sp, _, _ in e] for e in c.layout] == [["", "t"], ["", "t", "t"]]


def test_caller_sentinels_are_stripped_on_every_path():
    """the frame's private-use sentinels in a caller's text are removed at validation: outside a frame too, where the compiler
    would otherwise read them as a frame token"""
    tok = SpecialTok()
    m = frames.MARK + "<|s|>" + frames.END
    r = ScoreRequest.model_validate(
        {
            "model": "m",
            "inputs": [{"id": "a", "messages": [{"role": "user", "content": [{"type": "text", "text": "Apple " + m + " sold"}]}]}],
            "scoring": {
                "queries": [
                    {"id": "q", "template": "\nSales " + m + " go{?}", "options": [" up" + m, " down"]},
                    {"id": "p", "template": "\n{k} go{?}", "options": [" up"], "combinations": [{"k": "Sales" + m}]},
                    {"id": "v", "template": "\n{k} go{?}", "options": [" up"], "combinations": "all", "values": {"k": ["Sales" + m]}},
                ]
            },
        }
    )
    assert r.inputs[0].messages[0].content[0].text == "Apple <|s|> sold"
    q, p, v = r.scoring.queries
    assert q.template == "\nSales <|s|> go{?}" and q.options == [" up<|s|>", " down"]
    assert p.combinations == [{"k": "Sales<|s|>"}] and v.values == {"k": ["Sales<|s|>"]}
    c = compiler.compile_request(r, tok, 16384)
    [(_, _, tree)] = [it for it in c.items if it[0] == ("in", 0)]
    assert 900 not in tree.prefix and 900 not in c.layout[0][0][0].filled_ids[0]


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
            "scoring": {"frame": "chat", "queries": [{"id": "q", "template": "\nSales <|e|> go{?}", "options": [" up", " down"]}]},
        }
    )
    c = compiler.compile_request(r, tok, 16384, frame=fr)
    [(_, _, tree)] = [it for it in c.items if it[0] == ("in", 0, "s")]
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
