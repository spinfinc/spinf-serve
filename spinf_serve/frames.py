"""Chat frames: the engine can wrap a public request's prompts in a model's chat template.

Qwen4 has one (docs/QWEN4.md §13, §15). Its frame puts a system line that turns reasoning off, the content as the user turn, an
empty think block, and reads the options as the first tokens of the assistant's reply, after the template's cue line (the
"prefill" frame of the gates: the text after the template's last newline, up to the slot, opens the assistant turn; the lines
before it close the user turn with the content). The empty-floor prompt is the same frame around the template alone. Raw prompts
(the trusted score path, the parity fixtures) are not framed: a trusted caller frames its own prompts.

Inside the frame the model answers as an assistant; outside it (the special tokens absent) it continues the text as the base model
it was trained from. The two readings differ (§15): a cue such as "the price is likely to" is continued with " rise" or " fall"
outside the frame, while inside it the assistant writes a sentence and the two words are unlikely first tokens. The request
chooses (protocol.Scoring.frame): `auto` (the default) frames the generated slots, whose answers want the assistant, and reads the
scored and searched queries as sent; `chat` and `none` force one reading for every query; queries[].frame overrides per query.
The gates of the model card were measured inside the frame (the lab's raw path).

A manifest names the model's frame (`frame = "qwen4"`); SPINF_FRAME / --frame override it (`none`: the model has no frame for
the server, every query is read as sent and a request's `chat` is rejected).

The frame's special tokens (`<|im_start|>`, `<think>`, ...) must reach the model as its special tokens, while the same strings in
a caller's content or template stay text (the compiler tokenizes user text with the special tokens split, so that no text can
pose as a turn boundary or a media marker). The frame marks its own: each special token it inserts is wrapped in the private-use
sentinels MARK ... END, which compiler._tok turns into the token's id; the sentinels are stripped from user text first. Until
0.1.7 the frame's tokens were split like the caller's text (the model read "<|im_end|>" as six text tokens)."""

from dataclasses import dataclass

from spinf_serve.protocol import END, EXTRACT_SLOTS, MARK, SLOT, _find_slot, strip_marks  # noqa: F401 (MARK, END: the sentinels)


@dataclass(frozen=True)
class Frame:
    name: str
    head: str  # opens the conversation and the user turn (before the content)
    tail: str  # closes the user turn and opens the assistant's reply (between the content and the template's cue)
    specials: tuple[str, ...] = ()  # the tokenizer's special tokens the head and tail contain

    def marked(self, text: str) -> str:
        """the frame's text with its special tokens marked for the compiler"""
        for t in self.specials:
            text = text.replace(t, MARK + t + END)
        return text

    def wrap_content(self, segments: list) -> list:
        """head + the content; the content's trailing whitespace goes (the turn closes right after its text)"""
        segs = [strip_marks(x) if isinstance(x, str) else x for x in segments]
        for k in range(len(segs) - 1, -1, -1):
            if isinstance(segs[k], str):
                segs[k] = segs[k].rstrip()
                if not segs[k]:
                    del segs[k]
            break
        head = self.marked(self.head)
        if segs and isinstance(segs[0], str):
            segs[0] = head + segs[0]
        else:
            segs.insert(0, head)
        return segs

    def wrap_template(self, template: str) -> str:
        """the template's cue line (after its last newline, up to the slot) opens the assistant turn: body + tail + cue + slot.
        A template without a newline is all cue."""
        template = strip_marks(template)
        at = min((p for p in (_find_slot(template, m) for m in (SLOT, *EXTRACT_SLOTS)) if p is not None), default=len(template))
        pre, post = template[:at], template[at:]
        body, _, cue = pre.rpartition("\n")
        return body.rstrip() + self.marked(self.tail) + cue + post


FRAMES: dict[str, Frame] = {
    # Qwen4 (the checkpoint's chat_template.jinja): the system line sets the reasoning effort; thinking off = "<think></think>",
    # and the reply follows the closing tag directly (no newline)
    "qwen4": Frame(
        "qwen4",
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n<think></think>",
        ("<|im_start|>", "<|im_end|>", "<think>", "</think>"),
    ),
}
NONE = ("", "none")


def get(name: str) -> Frame | None:
    """the frame of a config value: None for empty / none"""
    if name in NONE:
        return None
    try:
        return FRAMES[name]
    except KeyError:
        raise ValueError(f"frame {name!r}: one of {', '.join(FRAMES)} or none") from None
