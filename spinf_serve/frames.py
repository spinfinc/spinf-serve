"""Chat frames: the engine wraps public requests in a model's chat template when the model reads right only inside it.

Qwen4 is such a model (docs/QWEN4.md §13): outside its chat template the options' log-probabilities are not those the gates
measured. Its frame puts a system line that turns reasoning off, the content as the user turn, an empty think block, and reads the
options as the first tokens of the assistant's reply, after the template's cue line (the "prefill" frame of the gates: the text
after the template's last newline, up to the slot, opens the assistant turn; the lines before it close the user turn with the
content). The empty-floor prompt is the same frame around the template alone. Raw prompts (the trusted score path, the parity
fixtures) are not framed: a trusted caller frames its own prompts.

A manifest names its frame (`frame = "qwen4"`); SPINF_FRAME / --frame override it (`none` for a client that frames itself)."""

from dataclasses import dataclass

from spinf_serve.protocol import EXTRACT_SLOTS, SLOT, _find_slot


@dataclass(frozen=True)
class Frame:
    name: str
    head: str  # opens the conversation and the user turn (before the content)
    tail: str  # closes the user turn and opens the assistant's reply (between the content and the template's cue)

    def wrap_content(self, segments: list) -> list:
        """head + the content; the content's trailing whitespace goes (the turn closes right after its text)"""
        segs = list(segments)
        for k in range(len(segs) - 1, -1, -1):
            if isinstance(segs[k], str):
                segs[k] = segs[k].rstrip()
                if not segs[k]:
                    del segs[k]
            break
        if segs and isinstance(segs[0], str):
            segs[0] = self.head + segs[0]
        else:
            segs.insert(0, self.head)
        return segs

    def wrap_template(self, template: str) -> str:
        """the template's cue line (after its last newline, up to the slot) opens the assistant turn: body + tail + cue + slot.
        A template without a newline is all cue."""
        at = min((p for p in (_find_slot(template, m) for m in (SLOT, *EXTRACT_SLOTS)) if p is not None), default=len(template))
        pre, post = template[:at], template[at:]
        body, _, cue = pre.rpartition("\n")
        return body.rstrip() + self.tail + cue + post


FRAMES: dict[str, Frame] = {
    # Qwen4 (the checkpoint's chat_template.jinja): the system line sets the reasoning effort; thinking off = "<think></think>",
    # and the reply follows the closing tag directly (no newline)
    "qwen4": Frame(
        "qwen4",
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n<think></think>",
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
