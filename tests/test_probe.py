"""spinf-serve probe against a fake server: the feature matrix passes on a server that follows the scoring API and fails when
the server's answers go wrong; the limit sweeps find where a server refuses; the request builders."""

import itertools
import json
import math
import zlib

import pytest

from spinf_serve import probe
from spinf_serve.probe import Client, Features, Limits, Reply, sweep

LIMITS = {
    "max_content_tokens": 4096,
    "max_extractions_per_input": 10,
    "max_options": 1000,
    "max_prompts_per_input": 10_000,
    "max_processed_tokens": 2_000_000,
}
INFO = {"id": "fake/model", "capabilities": ["score", "extract", "generate"], "media": ["image"], "limits": LIMITS}


class FakeServer:
    """a server following docs/scoring-api.md: validation errors by code, scores from a hash of the filled template (so the
    chat and none readings differ, and the same input scores alike anywhere), extraction answers, and two card limits:
    more than 200 one-token slots or 64 inputs do not fit (413 request_too_large)"""

    def __init__(self, info=INFO, slot_limit=200, input_limit=64, break_floor=False, framed=True):
        self.info, self.slot_limit, self.input_limit, self.break_floor, self.framed = info, slot_limit, input_limit, break_floor, framed
        self.calls = []

    def __call__(self, path, body=None):
        self.calls.append((path, body))
        if path == "/v1/models":
            return Reply(200, {"object": "list", "data": [dict(self.info)]}, 1.0)
        if path == "/v1/packs":
            return Reply(200, {"object": "list", "data": [{"id": "demo/pack"}]}, 1.0)
        try:
            return Reply(200, self.score(body, chat=path.endswith("completions")), 5.0)
        except ValueError as e:
            status, code = e.args
            return Reply(status, {"error": {"type": "invalid_request", "code": code, "message": code, "param": None}}, 1.0)

    @staticmethod
    def tokens(text) -> int:
        words = text if isinstance(text, str) else " ".join(p.get("text", "") for p in text)
        return math.ceil(len(words.split()) * 1.3)

    def score(self, body, chat=False) -> dict:
        if body.get("model") not in (None, self.info["id"]):
            raise ValueError(400, "model_not_served")
        if chat:
            if "scoring" not in body:
                raise ValueError(400, "scoring_required")
            inputs = [{"id": "0", "messages": body["messages"]}]
        else:
            inputs = body["inputs"]
        if len({i["id"] for i in inputs}) != len(inputs):
            raise ValueError(400, "duplicate_id")
        frame = body["scoring"].get("frame", "auto")
        if frame == "chat" and not self.framed:
            raise ValueError(400, "invalid_field")
        shared = {q["id"]: q for q in body["scoring"].get("queries", [])}
        floor = body["scoring"].get("empty_floor", True)
        results, processed, images = [], 0, 0
        slots = 0
        for inp in inputs:
            content = inp["messages"][0]["content"]
            if isinstance(content, list):
                images += sum(1 for p in content if p.get("type") == "image_url")
            ct = self.tokens(content)
            if ct > LIMITS["max_content_tokens"]:
                raise ValueError(400, "content_too_long")
            processed += ct
            qs = (
                [shared[i] if i in shared else self.missing() for i in inp.get("query_ids", [])]
                if "query_ids" in inp
                else list(shared.values())
            )
            qs += inp.get("queries", [])
            qres = []
            n_slots = 0
            for q in qs:
                t = q["template"]
                slot = next((m for m in ("{*}", "{n}", "{$}") if m in t), "{?}")
                if "{?}" in t and not t.endswith("{?}"):
                    raise ValueError(400, "invalid_template")
                if t.endswith(" {?}"):
                    raise ValueError(400, "option_boundary")
                reading = (
                    {"frame": "chat" if (frame == "chat" or (frame == "auto" and q.get("generate"))) else "none"} if self.framed else {}
                )
                combos = q.get("combinations") or [{}]
                if combos == "all":
                    keys = list(q["values"])
                    combos = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(q["values"][k] for k in keys))]
                if slot == "{?}":
                    opts = q["options"]
                    if len(set(opts)) != len(opts):
                        raise ValueError(400, "duplicate_option")
                    out = []
                    for combo in combos:
                        filled = t.format(**{**combo, "?": "?"}) if combo else t
                        seed = zlib.crc32((filled + reading.get("frame", "")).encode())
                        raw = [((seed >> (3 * k)) % 97 + 1) for k in range(len(opts))]
                        tot = sum(raw)
                        ps = [r / tot for r in raw]
                        res = 0.2
                        options = [
                            {
                                "text": o,
                                "p": p,
                                "logprob": math.log(p * (1 - res)),
                                "floor_p": None if not floor or self.break_floor else 1 / len(opts),
                            }
                            for o, p in zip(opts, ps, strict=True)
                        ]
                        out.append({"values": combo, "options": options, "residual": res, "floor_residual": None if not floor else 0.3})
                        processed += 4 + len(opts)
                    qres.append({"id": q["id"], **reading, "combinations": out})
                else:
                    n_slots += 1
                    kind = {"{*}": "text", "{n}": "number", "{$}": "currency"}[slot]
                    if q.get("generate"):
                        n = q["generate"].get("n", 1) if isinstance(q["generate"], dict) else 1
                        answers = [{"text": f"the text says something {k}", "finish": "stop"} for k in range(n)]
                        combo = {"values": {}, "answers": answers}
                        processed += 6 * n
                    elif kind == "text":
                        combo = {"values": {}, "answers": [{"text": "weather instruments maker", "p": 0.6}], "mass": 0.8}
                    else:
                        a = (
                            {"text": "11", "p": 0.7, "value": 11.0}
                            if kind == "number"
                            else {"text": "$240", "p": 0.7, "value": 240.0, "currency": "$"}
                        )
                        combo = {"values": {}, "answers": [a], "mass": 0.9, "p_negative": 0.01}
                    processed += q.get("max_tokens", 16)
                    qres.append(
                        {
                            "id": q["id"],
                            "kind": kind,
                            **({"generate": True} if q.get("generate") else {}),
                            **reading,
                            "combinations": [combo],
                        }
                    )
            if n_slots > LIMITS["max_extractions_per_input"]:
                raise ValueError(400, "too_many_extractions")
            slots += n_slots
            results.append({"input_id": inp["id"], "queries": qres})
        if processed > LIMITS["max_processed_tokens"] or slots > self.slot_limit or len(inputs) > self.input_limit:
            raise ValueError(413, "request_too_large")
        return {
            "results": results,
            "usage": {
                "inputs": len(inputs),
                "content": {"tokens": sum(self.tokens(i["messages"][0]["content"]) for i in inputs), "images": images},
                "processed_tokens": processed,
            },
        }

    @staticmethod
    def missing():
        raise ValueError(400, "unknown_query_id")


@pytest.fixture
def served(monkeypatch):
    def make(**kw):
        fake = FakeServer(**kw)
        monkeypatch.setattr(Client, "call", lambda self, path, body=None: fake(path, body))
        return fake

    return make


def test_every_feature_case_passes_on_a_conforming_server(served):
    served()
    cases = Features(Client("http://fake", None, None), INFO).run()
    assert [c.name for c in cases if not c.ok] == []
    assert not any(c.skipped for c in cases)
    frame = next(c for c in cases if c.name == "frame")
    assert "two readings differ" in frame.note


def test_the_checks_catch_a_server_that_goes_wrong(served):
    served(break_floor=True)  # floors missing with the floor on
    cases = {c.name: c for c in Features(Client("http://fake", None, None), INFO).run(["score", "floor_off"])}
    assert not cases["score"].ok and "floor_p missing" in cases["score"].note
    assert cases["floor_off"].ok


def test_a_model_without_a_frame_or_extraction_skips_and_adapts(served):
    served(framed=False)
    info = {**INFO, "capabilities": ["score"], "media": []}
    cases = {c.name: c for c in Features(Client("http://fake", None, None), info).run()}
    assert cases["frame"].ok and "no chat frame" in cases["frame"].note
    assert cases["extract_text"].skipped and cases["generate"].skipped and cases["image"].skipped
    assert cases["errors"].ok and "6 error codes" in cases["errors"].note


def test_the_sweeps_find_where_the_server_refuses(served):
    fake = served(slot_limit=200, input_limit=64)
    lim = Limits(Client("http://fake", None, None), INFO, max_inputs=256, quick=True)
    axes = {a.name: a for a in lim.run(["inputs_per_call", "extraction_slots", "options"])}
    a = axes["inputs_per_call"]
    assert a.largest_ok == 64 and a.first_refusal.status == 413 and a.first_refusal.code == "request_too_large"
    s = axes["extraction_slots"]
    assert s.largest_ok == 200 and s.first_refusal.x > 200 and s.cap == 2560
    o = axes["options"]
    assert o.largest_ok == 1000 and o.first_refusal is None and o.cap == 1000  # the configured cap binds
    assert all(path == "/v1/score" for path, _ in fake.calls)


def test_sweep_doubles_then_bisects():
    sent = []

    def send(x):
        sent.append(x)
        return Reply(
            200 if x <= 300 else 413, {"error": {"code": "request_too_large"}} if x > 300 else {"usage": {"processed_tokens": x}}, 1.0
        )

    a = sweep("t", "u", send, 10, None)
    assert sent[:6] == [10, 20, 40, 80, 160, 320] and a.largest_ok in range(286, 301) and a.first_refusal.x in range(301, 321)
    assert all(x < y for x, y in zip(sent[6:], sent[7:], strict=False)) is False or len(sent) > 6  # bisection ran
    b = sweep("t", "u", send, 10, 100)
    assert b.largest_ok == 100 and b.first_refusal is None  # the cap reached with 200s


def test_pick_model_reads_both_listing_shapes():
    ours = {"object": "list", "data": [dict(INFO)]}
    assert probe.pick_model(ours, None)["capabilities"] == ["score", "extract", "generate"]
    hosted = {"models": [{"id": "a-12b", "aliases": ["x/a"], "max_content_tokens": 4096, "max_query_tokens": 256, "price": 0.1}]}
    info = probe.pick_model(hosted, "x/a")
    assert info["id"] == "a-12b" and info["limits"] == {"max_content_tokens": 4096, "max_query_tokens": 256}
    assert info.get("capabilities") is None  # unknown: the cases try and treat a "not offered" refusal as a skip


def test_builders():
    assert len(probe.text_of_words(300).split()) == 300
    assert probe.text_of_words(50, seed=1) != probe.text_of_words(50, seed=0)
    png = probe.tiny_png()
    assert png.startswith("data:image/png;base64,iVBORw0KGgo")
    body = json.dumps(probe.one_input("a", "t", ["q"]))
    assert json.loads(body) == {"id": "a", "messages": [{"role": "user", "content": "t"}], "query_ids": ["q"]}
