"""spinf-serve probe: a black-box check of a running server, this engine or the hosted API. Two parts, both from the client's
side with the public scoring API only:

- **features**: one small request per feature of the served model (scored questions, floors, placeholders, groups, many
  inputs, extraction and generation slots, the chat frame, media, prompt packs, the error codes, determinism and batch
  invariance), each checked for its status and the shape and sanity of its answer;
- **limits**: what the deployment takes before it refuses or fails: content length, inputs per call, extraction slots, generated
  tokens, options and combinations, and concurrent calls (throughput against the number in flight). Each axis grows (doubling,
  then bisecting) until the server answers anything but 200, within the server's own configured limits (`GET /v1/models`),
  so a result at the configured cap means the configuration binds, not the card.

    spinf-serve probe http://localhost:8000 [--token T] [--model M] [--features] [--limits] [--concurrency 8] [--out report.json]

Against the hosted API the token is an API key and the model a catalog name; the concurrency sweep stops at the account's
limit (429). The report prints as text; --out writes it as JSON (every case with its status, timing and the server's usage).
Every request is the same shape a client sends, so a failure here is a failure a client would see.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

# neutral text, enough variety for the tokenizer to see ordinary prose; repeated to length when a case needs more
PARAGRAPHS = [
    "The harbour town wakes before the ferries. Bakers light their ovens at four, and the first loaves are on the shelves "
    "when the fishing boats come back with the tide. By seven the market square is full: crates of apples, late tomatoes, "
    "jars of honey from the hills behind the town, and the same three dogs that have attended every market for years.",
    "The council met on Tuesday to decide the budget for the coming year. Roads took the largest share again, followed by "
    "the schools and the library, whose roof has leaked since the storms of last winter. The vote passed by a narrow margin "
    "after a long debate about the new bus route, which some residents say runs too early and others say not early enough.",
    "A small company that makes weather instruments reported its results for the quarter. Sales rose by eleven percent, "
    "mostly from schools and farms, while costs grew with the price of brass. The founder said the next model would read "
    "rainfall and wind together, and that the firm would hire two more people in the spring if orders held.",
    "The river was high after a week of rain, and the footpath along the east bank was closed between the old mill and the "
    "bridge. Walkers were sent across the meadow instead, where the ground was soft but passable. The water board expected "
    "the level to fall within three days if the weather stayed dry, as the forecast promised.",
]


# ---------------------------------------------------------------- client


@dataclass
class Reply:
    status: int
    body: Any
    ms: float

    @property
    def code(self) -> str | None:
        if isinstance(self.body, dict) and isinstance(self.body.get("error"), dict):
            return self.body["error"].get("code")
        return None

    @property
    def usage(self) -> dict:
        return (self.body or {}).get("usage", {}) if isinstance(self.body, dict) else {}

    @property
    def processed(self) -> int:
        return int(self.usage.get("processed_tokens") or 0)


class Client:
    def __init__(self, base: str, token: str | None, model: str | None, timeout: float = 600.0):
        self.base, self.token, self.model, self.timeout = base.rstrip("/"), token, model, timeout

    def call(self, path: str, body: dict | None = None) -> Reply:
        req = urllib.request.Request(self.base + path, method="POST" if body is not None else "GET")
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        data = json.dumps(body).encode() if body is not None else None
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, data, timeout=self.timeout) as r:
                return Reply(r.status, json.loads(r.read()), (time.perf_counter() - t0) * 1000)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = {"error": {"code": "not_json", "message": raw[:200].decode(errors="replace")}}
            return Reply(e.code, parsed, (time.perf_counter() - t0) * 1000)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return Reply(0, {"error": {"code": "unreachable", "message": str(e)[:200]}}, (time.perf_counter() - t0) * 1000)

    def score(self, body: dict) -> Reply:
        if self.model and "model" not in body:
            body = {"model": self.model, **body}
        return self.call("/v1/score", body)


# ---------------------------------------------------------------- request builders


def text_of_words(n: int, seed: int = 0) -> str:
    """about n words of prose, cycling the paragraphs from a seed-dependent start (two seeds give two different texts)"""
    out: list[str] = []
    for p in itertools.islice(itertools.cycle(PARAGRAPHS[seed % len(PARAGRAPHS) :] + PARAGRAPHS[: seed % len(PARAGRAPHS)]), 0, None):
        out.append(p)
        if sum(len(x.split()) for x in out) >= n:
            break
    words = " ".join(out).split()
    return " ".join(words[:n])


def one_input(id_: str, text: str, query_ids: list[str] | None = None, queries: list[dict] | None = None) -> dict:
    inp: dict = {"id": id_, "messages": [{"role": "user", "content": text}]}
    if query_ids is not None:
        inp["query_ids"] = query_ids
    if queries is not None:
        inp["queries"] = queries
    return inp


def scored(
    id_: str = "q", template: str = "\n\nIs this text about a town or a company?\nAnswer:{?}", options=(" town", " company"), **kw
) -> dict:
    return {"id": id_, "template": template, "options": list(options), **kw}


def slot(id_: str, template: str, **kw) -> dict:
    return {"id": id_, "template": template, **kw}


def tiny_png(w: int = 8, h: int = 8, shade: int = 128) -> str:
    """a data URL of a w x h grey PNG (stdlib only)"""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes([shade] * (3 * w)) for _ in range(h))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    import base64

    return "data:image/png;base64," + base64.b64encode(png).decode()


# ---------------------------------------------------------------- features


@dataclass
class Case:
    name: str
    ok: bool
    status: int
    ms: float
    note: str = ""
    skipped: bool = False


def _q(reply: Reply, i: int = 0, j: int = 0) -> dict:
    return reply.body["results"][i]["queries"][j]


def _opts(reply: Reply, i: int = 0, j: int = 0, c: int = 0) -> list[dict]:
    return _q(reply, i, j)["combinations"][c]["options"]


def _answers(reply: Reply, i: int = 0, j: int = 0, c: int = 0) -> list[dict]:
    return _q(reply, i, j)["combinations"][c]["answers"]


class Features:
    """the feature matrix: each method builds one request, sends it and returns a Case; `run` orders them, skipping what the
    served model or server does not offer (GET /v1/models: capabilities, media, limits)"""

    def __init__(self, client: Client, info: dict):
        self.c = client
        self.info = info
        self.caps = set(info["capabilities"]) if info.get("capabilities") is not None else None  # None: unknown, try
        self.media = set(info["media"]) if info.get("media") is not None else None
        self.limits = info.get("limits") or {}
        self.text = text_of_words(120)
        self.frame: str | None = None  # "yes" / "no" once probed

    def run(self, names: list[str] | None = None) -> list[Case]:
        order = [
            "score", "floor_off", "placeholders", "values_all", "groups", "many_inputs", "same_content", "batch_invariance",
            "extract_text", "extract_number", "extract_currency", "generate", "generate_sampled", "sibling_invariance",
            "frame", "chat_completions", "image", "packs", "content_limit", "errors",
        ]  # fmt: skip
        out = []
        for n in order:
            if names and n not in names:
                continue
            t0 = time.perf_counter()
            try:
                case = getattr(self, "case_" + n)()
            except Exception as e:  # a shape the checks did not expect: the case fails, the run goes on
                case = Case(n, False, -1, (time.perf_counter() - t0) * 1000, f"check raised {type(e).__name__}: {e}"[:200])
            out.append(case)
            print(
                f"  {'ok  ' if case.ok else ('skip' if case.skipped else 'FAIL')} {n:<18} {case.status:>3} {case.ms:7.0f} ms  {case.note}",
                flush=True,
            )
        return out

    # -- helpers

    NOT_OFFERED = {
        "extraction_disabled",
        "generation_disabled",
        "media_disabled",
        "media_not_supported",
        "media_not_allowed",
        "model_not_enabled",
    }

    def _expect(self, name: str, r: Reply, checks: Callable[[Reply], list[str]] | None = None, status: int = 200) -> Case:
        if r.status in (400, 403) and r.code in self.NOT_OFFERED:
            return self._skip(name, f"not offered here: {r.code}")
        problems = [] if r.status == status else [f"status {r.status} ({r.code}), wanted {status}"]
        if not problems and checks is not None:
            problems = checks(r)
        note = "; ".join(problems) if problems else ""
        return Case(name, not problems, r.status, r.ms, note)

    def _skip(self, name: str, why: str) -> Case:
        return Case(name, True, 0, 0.0, why, skipped=True)

    @staticmethod
    def _sane_scored(r: Reply, floor: bool = True) -> list[str]:
        p = []
        for res in r.body["results"]:
            for q in res["queries"]:
                for combo in q["combinations"]:
                    opts = combo["options"]
                    total = sum(o["p"] for o in opts)
                    if abs(total - 1) > 1e-3:
                        p.append(f"p sums to {total:.4f}")
                    if not all(o["logprob"] <= 1e-6 for o in opts):
                        p.append("a logprob above 0")
                    if not (-1e-6 <= combo["residual"] <= 1 + 1e-6):
                        p.append(f"residual {combo['residual']}")
                    has_floor = all(o.get("floor_p") is not None for o in opts)
                    if floor and not has_floor:
                        p.append("floor_p missing")
                    if not floor and any(o.get("floor_p") is not None for o in opts):
                        p.append("floor_p present with the floor off")
        return p

    # -- cases

    def case_score(self) -> Case:
        r = self.c.score({"inputs": [one_input("a", self.text)], "scoring": {"queries": [scored()]}})
        return self._expect("score", r, lambda r: self._sane_scored(r) + ([] if len(_opts(r)) == 2 else ["2 options wanted"]))

    def case_floor_off(self) -> Case:
        body = {"inputs": [one_input("a", self.text)], "scoring": {"queries": [scored()], "empty_floor": False, "case_insensitive": False}}
        r = self.c.score(body)
        return self._expect("floor_off", r, lambda r: self._sane_scored(r, floor=False))

    def case_placeholders(self) -> Case:
        q = scored(
            "d",
            "\n\nWill {thing} prices rise or fall next month?\nAnswer:{?}",
            (" rise", " fall"),
            combinations=[{"thing": "apple"}, {"thing": "brass"}],
        )
        r = self.c.score({"inputs": [one_input("a", self.text)], "scoring": {"queries": [q]}})

        def chk(r: Reply) -> list[str]:
            combos = _q(r)["combinations"]
            p = self._sane_scored(r)
            if [c["values"] for c in combos] != [{"thing": "apple"}, {"thing": "brass"}]:
                p.append("combinations not echoed in order")
            return p

        return self._expect("placeholders", r, chk)

    def case_values_all(self) -> Case:
        q = scored(
            "d",
            "\n\nDid {thing} {what} this {when}?\nAnswer:{?}",
            (" yes", " no"),
            combinations="all",
            values={"thing": ["sales", "costs"], "what": ["rise", "fall"], "when": ["year", "quarter"]},
        )
        r = self.c.score({"inputs": [one_input("a", self.text)], "scoring": {"queries": [q]}})
        return self._expect(
            "values_all",
            r,
            lambda r: (
                self._sane_scored(r) + ([] if len(_q(r)["combinations"]) == 8 else [f"{len(_q(r)['combinations'])} combinations, wanted 8"])
            ),
        )

    def case_groups(self) -> Case:
        qs = [
            scored("a1"),
            scored("g1", "\n\nIs the tone positive or negative?\nAnswer:{?}", (" positive", " negative"), group="tone"),
            scored("g2", "\n\nIs the text long or short?\nAnswer:{?}", (" long", " short"), group="tone"),
        ]
        r = self.c.score({"inputs": [one_input("a", self.text)], "scoring": {"queries": qs}})
        return self._expect(
            "groups",
            r,
            lambda r: (
                self._sane_scored(r) + ([] if [q["id"] for q in r.body["results"][0]["queries"]] == ["a1", "g1", "g2"] else ["query order"])
            ),
        )

    def case_many_inputs(self) -> Case:
        shared = [scored("s")]
        inputs = [one_input(f"i{k}", text_of_words(80 + 20 * k, seed=k), query_ids=["s"]) for k in range(3)]
        inputs.append(
            one_input(
                "own", text_of_words(90, seed=3), queries=[scored("o", "\n\nIs the water high or low?\nAnswer:{?}", (" high", " low"))]
            )
        )
        r = self.c.score({"inputs": inputs, "scoring": {"queries": shared}})

        def chk(r: Reply) -> list[str]:
            p = self._sane_scored(r)
            ids = [res["input_id"] for res in r.body["results"]]
            if ids != ["i0", "i1", "i2", "own"]:
                p.append(f"input order {ids}")
            if "o" not in [q["id"] for q in r.body["results"][3]["queries"]]:
                p.append("the input's own query missing")
            if r.usage.get("inputs") not in (None, 4):
                p.append("usage.inputs")
            return p

        return self._expect("many_inputs", r, chk)

    def case_same_content(self) -> Case:
        """the same text under two ids (a client splitting its slots over several inputs): identical scores"""
        inputs = [one_input("x1", self.text, ["s"]), one_input("x2", self.text, ["s"])]
        r = self.c.score({"inputs": inputs, "scoring": {"queries": [scored("s")]}})
        return self._expect("same_content", r, lambda r: [] if _opts(r, 0) == _opts(r, 1) else ["the two copies differ"])

    def case_batch_invariance(self) -> Case:
        """an input alone against the same input packed with others: the difference in its logprobs (0 on an invariant build)"""
        q = [scored("s")]
        alone = self.c.score({"inputs": [one_input("a", self.text, ["s"])], "scoring": {"queries": q}})
        others = [one_input(f"o{k}", text_of_words(150 + 37 * k, seed=k + 1), ["s"]) for k in range(3)]
        packed = self.c.score({"inputs": [*others, one_input("a", self.text, ["s"])], "scoring": {"queries": q}})
        if alone.status != 200 or packed.status != 200:
            return Case(
                "batch_invariance",
                False,
                packed.status,
                alone.ms + packed.ms,
                f"{alone.status}/{packed.status} ({alone.code or packed.code})",
            )
        d = max(abs(a["logprob"] - b["logprob"]) for a, b in zip(_opts(alone), _opts(packed, 3), strict=True))
        return Case(
            "batch_invariance", True, 200, alone.ms + packed.ms, f"max |logprob delta| {d:.6f}" + (" (bit-identical)" if d == 0 else "")
        )

    def _need(self, name: str, cap: str) -> Case | None:
        if self.caps is not None and cap not in self.caps:
            return self._skip(name, f"the model has no {cap!r} capability")
        return None

    def _has(self, cap: str) -> bool:
        return self.caps is None or cap in self.caps

    def case_extract_text(self) -> Case:
        if (s := self._need("extract_text", "extract")) is not None:
            return s
        q = slot("who", '\n\nThe kind of business reporting its results is a "{*}"', max_tokens=8, top_k=5)
        r = self.c.score({"inputs": [one_input("a", PARAGRAPHS[2])], "scoring": {"queries": [q]}})

        def chk(r: Reply) -> list[str]:
            qq, ans = _q(r), _answers(r)
            p = []
            if qq.get("kind") != "text":
                p.append(f"kind {qq.get('kind')}")
            if not ans or not all(isinstance(a.get("text"), str) and 0 <= a["p"] <= 1 for a in ans):
                p.append("answers missing or malformed")
            if not (0 <= qq["combinations"][0].get("mass", -1) <= 1 + 1e-6):
                p.append("mass")
            return p

        return self._expect("extract_text", r, chk)

    def case_extract_number(self) -> Case:
        if (s := self._need("extract_number", "extract")) is not None:
            return s
        q = slot("pct", "\n\nQ: By what percentage did sales rise?\nA:{n}", max_tokens=8, top_k=3)
        r = self.c.score({"inputs": [one_input("a", PARAGRAPHS[2])], "scoring": {"queries": [q]}})

        def chk(r: Reply) -> list[str]:
            qq, combo = _q(r), _q(r)["combinations"][0]
            p = [] if qq.get("kind") == "number" else [f"kind {qq.get('kind')}"]
            if combo["answers"] and "value" not in combo["answers"][0]:
                p.append("no value on the top answer")
            if combo["answers"] and "p_negative" not in combo:
                p.append("p_negative missing")
            if combo["answers"] and abs(combo["answers"][0]["value"] - 11) > 1e-6:
                p.append(f"top value {combo['answers'][0]['value']}, the text says eleven")
            return p

        return self._expect("extract_number", r, chk)

    def case_extract_currency(self) -> Case:
        if (s := self._need("extract_currency", "extract")) is not None:
            return s
        text = PARAGRAPHS[2] + " The new instrument will sell for $240 each."
        q = slot("price", "\n\nQ: What is the price of the new instrument?\nA:{$}", max_tokens=8, top_k=3)
        r = self.c.score({"inputs": [one_input("a", text)], "scoring": {"queries": [q]}})

        def chk(r: Reply) -> list[str]:
            qq, ans = _q(r), _answers(r)
            p = [] if qq.get("kind") == "currency" else [f"kind {qq.get('kind')}"]
            if ans and "currency" not in ans[0]:
                p.append("no currency field")
            if ans and abs(ans[0].get("value", 0) - 240) > 1e-6:
                p.append(f"top value {ans[0].get('value')}, the text says $240")
            return p

        return self._expect("extract_currency", r, chk)

    def case_generate(self) -> Case:
        if (s := self._need("generate", "generate")) is not None:
            return s
        q = slot("sum", '\n\nIn one sentence, the text says that "{*}"', generate=True, max_tokens=30)
        body = {"inputs": [one_input("a", PARAGRAPHS[1])], "scoring": {"queries": [q]}}
        r1, r2 = self.c.score(body), self.c.score(body)

        def chk(r: Reply) -> list[str]:
            qq, ans = _q(r), _answers(r)
            p = [] if qq.get("generate") is True else ["generate flag missing"]
            if len(ans) != 1 or not isinstance(ans[0].get("text"), str) or ans[0].get("finish") not in ("stop", "length"):
                p.append("one {text, finish} answer wanted")
            elif not ans[0]["text"].strip():
                p.append("empty text")
            if r2.status == 200 and _answers(r2)[0]["text"] != ans[0]["text"]:
                p.append("greedy generation differs between two calls")
            return p

        case = self._expect("generate", r1, chk)
        case.ms += r2.ms
        if case.ok:
            case.note = f'"{_answers(r1)[0]["text"][:60]}" ({_answers(r1)[0]["finish"]})'
        return case

    def case_generate_sampled(self) -> Case:
        if (s := self._need("generate_sampled", "generate")) is not None:
            return s
        gen = {"temperature": 0.8, "top_p": 0.95, "seed": 11, "n": 2}
        q = slot("alt", '\n\nIn one sentence, the text says that "{*}"', generate=gen, max_tokens=24)
        body = {"inputs": [one_input("a", PARAGRAPHS[3])], "scoring": {"queries": [q]}}
        r1, r2 = self.c.score(body), self.c.score(body)

        def chk(r: Reply) -> list[str]:
            ans = _answers(r)
            p = [] if len(ans) == 2 else [f"{len(ans)} sequences, wanted 2"]
            if r2.status == 200 and [a["text"] for a in _answers(r2)] != [a["text"] for a in ans]:
                p.append("the same seed gave different sequences")
            return p

        case = self._expect("generate_sampled", r1, chk)
        case.ms += r2.ms
        return case

    def case_sibling_invariance(self) -> Case:
        """a scored question alone, then with a second question and with an extraction slot beside it on the same content: the
        largest change in its log-probs. A tree-exact engine gives 0; a stack whose kernels differ by branch layout (a recurrent
        path for a forked branch, a chunked one for a lone branch) moves, and more on a model whose expert routing flips with
        the rounding. Reported, not failed: it tells how comparable scores are across calls with different question sets"""
        inputs = [one_input("a", PARAGRAPHS[0])]
        S = scored("s")
        alone = self.c.score({"inputs": inputs, "scoring": {"queries": [S]}})
        other = scored("t", "\n\nIs the tone positive or negative?\nAnswer:{?}", (" positive", " negative"))
        with_q = self.c.score({"inputs": inputs, "scoring": {"queries": [S, other]}})
        rs = [("another question", with_q)]
        if self._has("extract"):
            x = slot("x", '\n\nThe kind of place described is a "{*}"', max_tokens=8, top_k=5)
            rs.append(("an extraction slot", self.c.score({"inputs": inputs, "scoring": {"queries": [S, x]}})))
        ms = alone.ms + sum(r.ms for _, r in rs)
        bad = [f"{n}: {r.status} {r.code}" for n, r in [("alone", alone), *rs] if r.status != 200]
        if bad:
            return Case("sibling_invariance", False, 0, ms, "; ".join(bad))
        deltas = {n: max(abs(a["logprob"] - b["logprob"]) for a, b in zip(_opts(alone), _opts(r), strict=True)) for n, r in rs}
        worst = max(deltas.values())
        detail = ", ".join(f"{v:.3f} beside {n}" for n, v in deltas.items())
        return Case(
            "sibling_invariance", True, 200, ms, "bit-identical beside other queries" if worst == 0 else f"max |logprob delta| {detail}"
        )

    def case_frame(self) -> Case:
        """scoring.frame on a model with a chat frame: the chat and none readings of a scored question differ and carry `frame`;
        auto reads a scored question as sent (= none) and a generated slot inside the frame. A model without a frame rejects
        `chat` (400 invalid_field) and reports no `frame`. The scored question is sent alone in each request, so the readings
        are compared on the same tree (sibling_invariance measures the rest)"""
        inputs = [one_input("a", PARAGRAPHS[0])]
        qs = [scored("s")]
        chat = self.c.score({"inputs": inputs, "scoring": {"queries": qs, "frame": "chat"}})
        if chat.status == 400 and chat.code == "invalid_field":
            self.frame = "no"
            auto = self.c.score({"inputs": inputs, "scoring": {"queries": qs, "frame": "auto"}})
            ok = auto.status == 200 and "frame" not in _q(auto)
            note = "no chat frame: chat rejected, auto reads as sent" if ok else f"auto: {auto.status} {auto.code}, frame field present"
            return Case("frame", ok, auto.status, chat.ms + auto.ms, note)
        self.frame = "yes"
        auto = self.c.score({"inputs": inputs, "scoring": {"queries": qs}})
        none = self.c.score({"inputs": inputs, "scoring": {"queries": qs, "frame": "none"}})
        rs = [("chat", chat), ("auto", auto), ("none", none)]
        gen = None
        if self._has("generate"):
            g = slot("g", '\n\nIn one sentence, the text says that "{*}"', generate=True, max_tokens=12)
            gen = self.c.score({"inputs": inputs, "scoring": {"queries": [g]}})
            rs.append(("auto generated", gen))
        p = [f"{name}: {r.status} {r.code}" for name, r in rs if r.status != 200]
        if not p:
            if _q(chat).get("frame") != "chat" or _q(none).get("frame") != "none":
                p.append("frame field not echoed")
            if _q(auto).get("frame") != "none":
                p.append("auto did not read the scored question as sent")
            if _opts(auto) != _opts(none):
                p.append("auto and none differ on the scored question alone")
            if _opts(chat) == _opts(none):
                p.append("chat and none gave the same scores (the frame changed nothing?)")
            if gen is not None and _q(gen).get("frame") != "chat":
                p.append("auto did not frame the generated slot")
        ok_note = "chat frame: the two readings differ; auto = as sent for scored questions" + (", framed generation" if gen else "")
        return Case("frame", not p, chat.status, sum(r.ms for _, r in rs), "; ".join(p) or ok_note)

    def case_chat_completions(self) -> Case:
        body = {"messages": [{"role": "user", "content": self.text}], "scoring": {"queries": [scored()]}}
        if self.c.model:
            body["model"] = self.c.model
        r = self.c.call("/v1/chat/completions", body)
        return self._expect(
            "chat_completions", r, lambda r: self._sane_scored(r) + ([] if r.body["results"][0]["input_id"] == "0" else ["input id"])
        )

    def case_image(self) -> Case:
        if self.media is not None and "image" not in self.media:
            return self._skip("image", "the server reads no images")
        content = [{"type": "text", "text": "A photo."}, {"type": "image_url", "image_url": {"url": tiny_png()}}]
        q = scored("c", "\n\nIs the image mostly dark or bright?\nAnswer:{?}", (" dark", " bright"))
        r = self.c.score({"inputs": [{"id": "a", "messages": [{"role": "user", "content": content}]}], "scoring": {"queries": [q]}})
        return self._expect(
            "image",
            r,
            lambda r: self._sane_scored(r) + ([] if (r.usage.get("content") or {}).get("images", 1) == 1 else ["usage.content.images"]),
        )

    def case_packs(self) -> Case:
        r = self.c.call("/v1/packs")
        if r.status != 200:
            return Case("packs", False, r.status, r.ms, f"GET /v1/packs: {r.status} {r.code}")
        packs = r.body.get("data") if isinstance(r.body, dict) else r.body
        n = len(packs) if isinstance(packs, list) else 0
        return Case("packs", True, 200, r.ms, f"{n} packs listed")

    def case_content_limit(self) -> Case:
        """content just under the server's limit scores; over it is content_too_long (the limit is in tokens: ~1.3 per word, and
        the case trims from the measured count)"""
        cap = int(self.limits.get("max_content_tokens") or 4096)
        probe = self.c.score({"inputs": [one_input("a", text_of_words(200))], "scoring": {"queries": [scored()]}})
        if probe.status != 200:
            return Case("content_limit", False, probe.status, probe.ms, f"{probe.code}")
        per_word = ((probe.usage.get("content") or {}).get("tokens") or 260) / 200
        under = self.c.score({"inputs": [one_input("a", text_of_words(int(cap * 0.9 / per_word)))], "scoring": {"queries": [scored()]}})
        over = self.c.score({"inputs": [one_input("a", text_of_words(int(cap * 1.3 / per_word)))], "scoring": {"queries": [scored()]}})
        p = []
        if under.status != 200:
            p.append(f"90% of the limit: {under.status} {under.code}")
        if not (over.status == 400 and over.code == "content_too_long"):
            p.append(f"130% of the limit: {over.status} {over.code}, wanted 400 content_too_long")
        tok = (under.usage.get("content") or {}).get("tokens")
        return Case(
            "content_limit",
            not p,
            under.status,
            probe.ms + under.ms + over.ms,
            "; ".join(p) or f"{tok} tokens scored in {under.ms:.0f} ms; over the limit refused",
        )

    def case_errors(self) -> Case:
        """the request errors a client relies on, each with its code"""
        inp = [one_input("a", self.text)]
        cases = {
            "invalid_template": {"inputs": inp, "scoring": {"queries": [scored("q", "\n\nAnswer:{?} please", (" a", " b"))]}},
            "option_boundary": {"inputs": inp, "scoring": {"queries": [scored("q", "\n\nAnswer: {?}", (" a", " b"))]}},
            "unknown_query_id": {"inputs": [one_input("a", self.text, ["nope"])], "scoring": {"queries": [scored("q")]}},
            "duplicate_id": {"inputs": inp + inp, "scoring": {"queries": [scored("q")]}},
            "duplicate_option": {"inputs": inp, "scoring": {"queries": [scored("q", options=(" a", " a"))]}},
            "model_not_served": {"model": "no-such-model", "inputs": inp, "scoring": {"queries": [scored("q")]}},
        }
        if self._has("extract"):
            n = int(self.limits.get("max_extractions_per_input") or 10) + 1
            cases["too_many_extractions"] = {
                "inputs": inp,
                "scoring": {"queries": [slot(f"x{k}", f'\n\nThe {k}th thing is "{{*}}"') for k in range(n)]},
            }
        p, ms = [], 0.0
        same = {"model_not_served": {"model_not_served", "model_not_found", "model_not_enabled"}}  # the hosted API's names
        notes = []
        for code, body in cases.items():
            r = self.c.score(body)
            ms += r.ms
            if code == "option_boundary" and r.status == 200:  # a tokenizer that reads the two spaces as one token has no boundary
                notes.append("option_boundary not triggered on this tokenizer")
                continue
            if not (r.status in (400, 403, 404, 413) and r.code in same.get(code, {code})):
                p.append(f"{code}: got {r.status} {r.code}")
        return Case("errors", not p, 400, ms, "; ".join(p) or "; ".join([f"{len(cases)} error codes as documented", *notes]))


# ---------------------------------------------------------------- limits


@dataclass
class Step:
    x: int
    status: int
    code: str | None
    ms: float
    processed: int = 0
    note: str = ""


@dataclass
class Axis:
    name: str
    unit: str
    largest_ok: int | None
    first_refusal: Step | None
    steps: list[Step] = field(default_factory=list)
    cap: int | None = None  # the configured limit the sweep stays under
    note: str = ""


def sweep(name: str, unit: str, send: Callable[[int], Reply], start: int, cap: int | None, bisect: int = 5, note: str = "") -> Axis:
    """grow x from start by doubling while the server answers 200 (stopping at cap), then bisect between the last 200 and the
    first refusal: the largest x that works and what the first failure said"""
    steps: list[Step] = []

    def at(x: int) -> Step:
        r = send(x)
        s = Step(x, r.status, r.code, r.ms, r.processed)
        steps.append(s)
        tok = f"{r.processed} tok" if r.processed else ""
        print(f"    {name} {x:>8} {unit}: {r.status} {r.code or ''} {r.ms:8.0f} ms {tok}", flush=True)
        return s

    lo, hi = None, None
    x = start
    while True:
        if cap is not None and x > cap:
            x = cap
        s = at(x)
        if s.status == 200:
            lo = x
            if cap is not None and x >= cap:
                break
            x *= 2
        else:
            hi = s
            break
    if lo is not None and hi is not None:
        a, b = lo, hi.x
        for _ in range(bisect):
            if b - a <= max(1, a // 20):
                break
            m = (a + b) // 2
            s = at(m)
            if s.status == 200:
                a, lo = m, m
            else:
                b, hi = m, s
    return Axis(name, unit, lo, hi, steps, cap, note)


class Limits:
    def __init__(self, client: Client, info: dict, max_inputs: int = 256, max_concurrency: int = 8, quick: bool = False):
        self.c, self.info = client, info
        self.caps = set(info["capabilities"]) if info.get("capabilities") is not None else {"score", "extract", "generate"}
        self.lim = info.get("limits") or {}
        self.max_inputs, self.max_concurrency, self.quick = max_inputs, max_concurrency, quick
        self.per_word = 1.3

    def calibrate(self) -> None:
        r = self.c.score({"inputs": [one_input("a", text_of_words(300))], "scoring": {"queries": [scored()]}})
        tok = (r.usage.get("content") or {}).get("tokens") if r.status == 200 else None
        if tok:
            self.per_word = tok / 300

    def words(self, tokens: int) -> int:
        return max(1, int(tokens / self.per_word))

    def run(self, names: list[str] | None = None) -> list[Axis]:
        self.calibrate()
        axes = []
        for n in (
            "content_tokens",
            "inputs_per_call",
            "extraction_slots",
            "extraction_slots_long",
            "generated_tokens",
            "options",
            "combinations",
        ):
            if names and n not in names:
                continue
            print(f"  {n}", flush=True)
            axes.append(getattr(self, "axis_" + n)())
        return axes

    def axis_content_tokens(self) -> Axis:
        cap = int(self.lim.get("max_content_tokens") or 4096)

        def send(t: int) -> Reply:
            return self.c.score({"inputs": [one_input("a", text_of_words(self.words(int(t * 0.97))))], "scoring": {"queries": [scored()]}})

        return sweep("content_tokens", "tokens", send, 512, cap, note="one input, one question; the configured content limit caps it")

    def axis_inputs_per_call(self) -> Axis:
        """news-length inputs (about 400 tokens) sharing one question: how many fit one call (the processed-token limit, the body
        limit, the engine's memory) and the throughput as the call grows"""
        text = [text_of_words(self.words(400), seed=k) for k in range(4)]

        def send(n: int) -> Reply:
            inputs = [one_input(f"i{k}", text[k % 4] + f" Note {k}.", ["s"]) for k in range(n)]
            return self.c.score({"inputs": inputs, "scoring": {"queries": [scored("s")]}})

        cap = min(self.max_inputs, max(1, int(self.lim.get("max_processed_tokens") or 2_000_000) // 450))
        return sweep("inputs_per_call", "inputs", send, 1, cap, note="~400-token inputs, one shared question")

    def _slots_axis(self, name: str, max_tokens: int, note: str) -> Axis:
        if "extract" not in self.caps:
            return Axis(name, "slots", None, None, note="the model has no extract capability")
        per_input = int(self.lim.get("max_extractions_per_input") or 10)
        qs = [
            slot(f"x{k}", f"\n\nAs a result, the {w} is likely to{{*}}", top_k=20, max_tokens=max_tokens)
            for k, w in enumerate(("price", "demand", "supply", "output", "cost", "margin", "volume", "rate", "stock", "trade"))
        ][:per_input]
        text = [text_of_words(self.words(300), seed=k) for k in range(4)]

        def send(slots: int) -> Reply:
            inputs = []
            k = 0
            while slots > 0:
                take = min(per_input, slots)
                inputs.append(one_input(f"i{k}", text[k % 4] + f" Note {k}.", [q["id"] for q in qs[:take]]))
                slots -= take
                k += 1
            return self.c.score({"inputs": inputs, "scoring": {"queries": qs, "empty_floor": False}})

        return sweep(name, "slots", send, per_input, self.max_inputs * per_input, note=note)

    def axis_extraction_slots(self) -> Axis:
        return self._slots_axis("extraction_slots", 1, "one-token {*} slots, top_k 20, 10 per ~300-token input (the 2026-12-28 shape)")

    def axis_extraction_slots_long(self) -> Axis:
        if self.quick:
            return Axis("extraction_slots_long", "slots", None, None, note="skipped (--quick)")
        return self._slots_axis("extraction_slots_long", 16, "16-token {*} slots (the default), 10 per ~300-token input")

    def axis_generated_tokens(self) -> Axis:
        if "generate" not in self.caps:
            return Axis("generated_tokens", "tokens", None, None, note="the model has no generate capability")
        per_input = int(self.lim.get("max_extractions_per_input") or 10)
        text = [text_of_words(self.words(300), seed=k) for k in range(4)]

        def send(tokens: int) -> Reply:
            # tokens = slots x 100 generated each (the cap per slot), 10 slots per input
            slots = max(1, tokens // 100)
            qs = [
                slot(f"g{k}", f'\n\nIn one sentence, the text says about the {w} that "{{*}}"', generate=True, max_tokens=100)
                for k, w in enumerate(("town", "council", "company", "river", "market", "budget", "weather", "roads", "library", "walkers"))
            ][:per_input]
            inputs, k = [], 0
            while slots > 0:
                take = min(per_input, slots)
                inputs.append(one_input(f"i{k}", text[k % 4] + f" Note {k}.", [q["id"] for q in qs[:take]]))
                slots -= take
                k += 1
            return self.c.score({"inputs": inputs, "scoring": {"queries": qs, "empty_floor": False}})

        return sweep(
            "generated_tokens",
            "tokens",
            send,
            100,
            (8 if self.quick else 64) * per_input * 100,
            note="generated slots of 100 tokens, 10 per input",
        )

    def axis_options(self) -> Axis:
        cap = int(self.lim.get("max_options") or 1000)
        words = [f" {w}{k}" for k in range(cap // 8 + 1) for w in ("alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "zeta")]

        def send(n: int) -> Reply:
            return self.c.score(
                {
                    "inputs": [one_input("a", text_of_words(200))],
                    "scoring": {"queries": [scored("o", "\n\nThe code word is{?}", words[:n])]},
                }
            )

        return sweep("options", "options", send, 8, cap, note="answers on one question (the configured max_options caps it)")

    def axis_combinations(self) -> Axis:
        cap = min(1000, int(self.lim.get("max_prompts_per_input") or 10_000))
        values = [f"item {k}" for k in range(cap)]

        def send(n: int) -> Reply:
            q = scored("c", "\n\nIs {thing} mentioned?\nAnswer:{?}", (" yes", " no"), combinations=[{"thing": v} for v in values[:n]])
            return self.c.score({"inputs": [one_input("a", text_of_words(200))], "scoring": {"queries": [q]}})

        return sweep("combinations", "combinations", send, 8, cap, note="placeholder values on one question (1,000 per query at most)")


@dataclass
class ConcurrencyPoint:
    in_flight: int
    ok: int
    refused: int
    wall_ms: float
    mean_ms: float
    p95_ms: float
    tokens_per_s: float
    statuses: dict[str, int]


def concurrency(client: Client, info: dict, levels: list[int], per_word: float = 1.3, inputs: int = 4) -> list[ConcurrencyPoint]:
    """the same mid-size call sent k at a time: wall, latency and processed tokens per second against k. Throughput that stops
    growing marks the deployment's useful concurrency; refusals (429) mark the queue or account limit"""
    texts = [text_of_words(int(400 / per_word), seed=k) for k in range(4)]
    body = {
        "inputs": [one_input(f"i{k}", texts[k % 4] + f" Note {k}.", ["s"]) for k in range(inputs)],
        "scoring": {"queries": [scored("s")]},
    }
    out = []
    for k in levels:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
            replies = list(ex.map(lambda _: client.score(dict(body)), range(k)))
        wall = (time.perf_counter() - t0) * 1000
        ok = [r for r in replies if r.status == 200]
        lat = sorted(r.ms for r in replies)
        statuses: dict[str, int] = {}
        for r in replies:
            key = str(r.status) + (f" {r.code}" if r.code else "")
            statuses[key] = statuses.get(key, 0) + 1
        tok = sum(r.processed for r in ok)
        pt = ConcurrencyPoint(
            k,
            len(ok),
            len(replies) - len(ok),
            wall,
            sum(lat) / len(lat),
            lat[min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)],
            tok / (wall / 1000) if wall else 0.0,
            statuses,
        )
        out.append(pt)
        print(
            f"    {k:>3} in flight: {pt.ok} ok, {pt.refused} refused, wall {wall:7.0f} ms, mean {pt.mean_ms:7.0f} ms, "
            f"{pt.tokens_per_s:8.0f} tok/s  {statuses}",
            flush=True,
        )
        if pt.refused == len(replies):
            break
    return out


# ---------------------------------------------------------------- report


def report_text(info: dict, cases: list[Case], axes: list[Axis], conc: list[ConcurrencyPoint]) -> str:
    caps, media = ", ".join(info.get("capabilities") or []), ", ".join(info.get("media") or []) or "none"
    lines = [f"server: {info.get('_server')}  model: {info.get('id')}  capabilities: {caps}  media: {media}"]
    if cases:
        failed = [c for c in cases if not c.ok]
        skipped = [c for c in cases if c.skipped]
        lines.append(f"features: {len(cases) - len(failed) - len(skipped)} ok, {len(failed)} failed, {len(skipped)} skipped")
        for c in failed:
            lines.append(f"  FAIL {c.name}: {c.note}")
    if axes:
        lines.append("limits (largest that answered 200; the configured cap in brackets):")
        for a in axes:
            if a.largest_ok is None and a.first_refusal is None:
                lines.append(f"  {a.name:<22} -            {a.note}")
                continue
            refusal = (
                f"then {a.first_refusal.status} {a.first_refusal.code or ''} at {a.first_refusal.x}"
                if a.first_refusal
                else "configured cap reached"
            )
            best = next((s for s in a.steps if s.x == a.largest_ok), None)
            timing = f"{best.ms:.0f} ms, {best.processed / (best.ms / 1000):.0f} tok/s" if best and best.processed and best.ms else ""
            lines.append(f"  {a.name:<22} {a.largest_ok!s:>8} {a.unit:<12} [{a.cap}]  {refusal}  {timing}")
    if conc:
        lines.append("concurrency (the same 4-input call, k at a time):")
        for p in conc:
            lines.append(
                f"  {p.in_flight:>3} in flight: {p.ok} ok, {p.refused} refused, wall {p.wall_ms:.0f} ms, mean {p.mean_ms:.0f} ms, "
                f"p95 {p.p95_ms:.0f} ms, {p.tokens_per_s:.0f} tok/s"
            )
        best = max(conc, key=lambda p: p.tokens_per_s)
        lines.append(f"  best throughput at {best.in_flight} in flight: {best.tokens_per_s:.0f} tok/s")
    return "\n".join(lines)


def pick_model(listing: Any, model: str | None) -> dict:
    """the served model's entry from GET /v1/models: this server's {"data": [entry]} (capabilities, media, limits), the hosted
    API's {"models": [...]} (flat limit fields, no capabilities: the probe then tries each feature and takes a "not offered"
    refusal as a skip), or a bare list"""
    entries = (listing.get("data") or listing.get("models") or []) if isinstance(listing, dict) else listing
    info = next((m for m in entries if not model or m.get("id") == model or model in (m.get("aliases") or [])), None)
    info = dict(info or (entries[0] if entries else {}))
    if "limits" not in info:
        info["limits"] = {k: v for k, v in info.items() if k.startswith("max_") and isinstance(v, int)}
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spinf-serve probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("url", help="the server (http://host:port, or https://api.spinf.com)")
    ap.add_argument(
        "--token", help="bearer token (the server's, or an API key); or --token-file, or SPINF_API_KEY / SPINF_TOKEN in the environment"
    )
    ap.add_argument("--token-file", help="a file whose first line is the token (keeps it out of the command line)")
    ap.add_argument("--model", help="the model name to send (the hosted catalog name; a local server defaults to its model)")
    ap.add_argument("--features", action="store_true", help="the feature matrix only")
    ap.add_argument("--limits", action="store_true", help="the limit sweeps only")
    ap.add_argument("--only", help="comma-separated case or axis names")
    ap.add_argument("--concurrency", type=int, default=8, help="highest number of calls in flight to try (0 = skip); doubles from 1")
    ap.add_argument("--max-inputs", type=int, default=256, help="inputs per call the sweeps go up to")
    ap.add_argument("--quick", action="store_true", help="shorter sweeps")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per call")
    ap.add_argument("--out", help="write the report as JSON here")
    a = ap.parse_args(argv)
    token = a.token
    if a.token_file:
        with open(a.token_file) as f:
            token = f.readline().strip()
    token = token or os.environ.get("SPINF_API_KEY") or os.environ.get("SPINF_TOKEN")
    client = Client(a.url, token, a.model, a.timeout)
    models = client.call("/v1/models")
    if models.status != 200:
        print(f"GET /v1/models: {models.status} {models.code}: {json.dumps(models.body)[:300]}", file=sys.stderr)
        return 2
    info = pick_model(models.body, a.model)
    info["_server"] = a.url
    if a.model is None and info.get("id"):
        client.model = info["id"]
    only = a.only.split(",") if a.only else None
    both = not a.features and not a.limits
    cases: list[Case] = []
    axes: list[Axis] = []
    conc: list[ConcurrencyPoint] = []
    print(f"{info.get('id')}: capabilities {info.get('capabilities')}, media {info.get('media')}, limits {info.get('limits')}", flush=True)
    if a.features or both:
        print("features", flush=True)
        cases = Features(client, info).run(only)
    if a.limits or both:
        print("limits", flush=True)
        lim = Limits(client, info, a.max_inputs, a.concurrency, a.quick)
        axes = lim.run(only)
        if a.concurrency > 0 and (not only or "concurrency" in only):
            print("  concurrency", flush=True)
            levels = [1 << k for k in range(0, a.concurrency.bit_length()) if (1 << k) <= a.concurrency]
            conc = concurrency(client, info, levels, lim.per_word)
    text = report_text(info, cases, axes, conc)
    print("\n" + text)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(
                {
                    "info": info,
                    "features": [asdict(c) for c in cases],
                    "limits": [asdict(x) for x in axes],
                    "concurrency": [asdict(p) for p in conc],
                    "report": text,
                },
                f,
                indent=1,
            )
        print(f"written {a.out}")
    return 0 if all(c.ok for c in cases) else 1


if __name__ == "__main__":
    sys.exit(main())
