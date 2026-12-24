"""SYNTHETIC production-shaped Messages workload (not a capture).

Shape taken from the numbers recorded in issue #1274 and the cloud.usa2 profile:
~93 tools, a large two-block ``system``, a ``<system-reminder>`` preamble in the
first user message, assistant turns made of thinking + text + ``tool_use``,
user turns made of ``tool_result`` blocks, ~2.7 KB per message on average, and a
``cache_control`` breakpoint that moves to the newest messages on every turn.
Request *k* of a conversation carries its first ``k`` messages, so history is
re-sent whole, as Claude Code does.

Everything is derived from a seed: two runs build byte-identical bodies.
"""

from __future__ import annotations

import base64
import copy
import json
import random
import string
from typing import Any

_WORDS = [
    "".join(
        random.Random(i).choices(
            string.ascii_lowercase, k=random.Random(i).randint(2, 10)
        )
    )
    for i in range(600)
]


def _text(rng: random.Random, n_chars: int) -> str:
    out: list[str] = []
    size = 0
    while size < n_chars:
        word = rng.choice(_WORDS)
        if rng.random() < 0.04:
            word = word.capitalize() + '."\n'
        out.append(word)
        size += len(word) + 1
    return " ".join(out)


def make_tools(
    n: int, seed: int = 7, *, rename: dict[str, str] | None = None
) -> list[dict]:
    rng = random.Random(seed)
    tools = []
    for i in range(n):
        props = {}
        for j in range(rng.randint(2, 7)):
            kind = rng.choice(["string", "integer", "boolean", "array", "object"])
            prop: dict[str, Any] = {"type": kind, "description": _text(rng, 90)}
            if kind == "array":
                prop["items"] = {"type": "string"}
            if kind == "object":
                prop["properties"] = {"k": {"type": "string"}}
                prop["additionalProperties"] = False
            props[f"arg{j}"] = prop
        name = f"tool_{i}"
        if rename and name in rename:
            name = rename[name]
        tools.append(
            {
                "name": name,
                "description": _text(rng, rng.randint(150, 900)),
                "input_schema": {
                    "type": "object",
                    "properties": props,
                    "required": ["arg0"],
                    "additionalProperties": False,
                    "$schema": "http://json-schema.org/draft-07/schema#",
                },
            }
        )
    return tools


class Conversation:
    """One conversation: ``messages`` fixed by the seed, ``request(k)`` = prefix k."""

    def __init__(
        self,
        seed: int,
        n_messages: int = 400,
        n_tools: int = 93,
        mean_chars: int = 2700,
        model: str = "claude-sonnet-5-5",
        mix: str | None = None,
    ) -> None:
        rng = random.Random(seed)
        # ``mix`` = None is the original profile (same draws, same bytes).
        # "mixed" adds large tool results, base64 images, many tiny turns and
        # parallel tool calls; every extra draw comes from ``mrng`` so the
        # main stream is untouched.
        mrng = random.Random(seed * 7919 + 13) if mix == "mixed" else None
        self.mix = mix
        self.seed = seed
        self.model = model
        self.session_id = f"{seed:08x}-0000-4000-8000-{seed:012x}"
        self.tools = make_tools(n_tools, seed=7)
        self.system = [
            {"type": "text", "text": _text(rng, 600)},
            {"type": "text", "text": _text(rng, 14000)},
        ]
        self.messages: list[dict] = []
        tool_names = [t["name"] for t in self.tools]
        n_id = 0
        pending: list[str] = []
        for idx in range(n_messages):
            if idx == 0:
                body = (
                    "<system-reminder>\n"
                    + _text(rng, 5000)
                    + "\n</system-reminder>\n"
                    + _text(rng, 300)
                )
                self.messages.append(
                    {"role": "user", "content": [{"type": "text", "text": body}]}
                )
            elif idx % 2 == 1:  # assistant
                blocks: list[dict] = []
                if rng.random() < 0.5:
                    blocks.append(
                        {
                            "type": "thinking",
                            "thinking": _text(rng, rng.randint(300, 2500)),
                            "signature": _text(rng, 120).replace(" ", ""),
                        }
                    )
                blocks.append(
                    {"type": "text", "text": _text(rng, rng.randint(80, 900))}
                )
                pending = []
                n_calls = rng.choice([1, 1, 1, 2, 3])
                if mrng is not None and mrng.random() < 0.15:
                    n_calls = mrng.randint(4, 8)  # parallel tool calls
                for _ in range(n_calls):
                    n_id += 1
                    tid = f"toolu_{seed:04x}{n_id:06d}"
                    pending.append(tid)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tid,
                            "name": rng.choice(tool_names),
                            "input": {
                                "arg0": _text(rng, rng.randint(20, 400)),
                                "arg1": rng.randint(0, 9999),
                            },
                        }
                    )
                self.messages.append({"role": "assistant", "content": blocks})
            else:  # user: tool results, sometimes a fresh user text
                blocks = []
                for tid in pending:
                    size = int(rng.lognormvariate(0, 0.9) * mean_chars * 0.42)
                    if mrng is not None:
                        roll = mrng.random()
                        if roll < 0.012:  # a large tool result (50-500 KB)
                            size = mrng.randint(50_000, 500_000)
                        elif roll < 0.45:  # many small turns
                            size = mrng.randint(20, 150)
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tid,
                            "content": [
                                {"type": "text", "text": _text(rng, max(50, size))}
                            ],
                        }
                    )
                if rng.random() < 0.2:
                    blocks.append(
                        {"type": "text", "text": _text(rng, rng.randint(40, 600))}
                    )
                if mrng is not None and mrng.random() < 0.02:  # a pasted image
                    raw = bytes(mrng.getrandbits(8) for _ in range(64))
                    blob = base64.b64encode(raw * mrng.randint(300, 2400)).decode()
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": blob,
                            },
                        }
                    )
                self.messages.append({"role": "user", "content": blocks})

    def mean_message_bytes(self) -> float:
        return sum(len(json.dumps(m)) for m in self.messages) / len(self.messages)

    def request(self, k: int, *, tools: list[dict] | None = None) -> dict:
        """The body of the request that carries the first ``k`` messages (k odd)."""
        msgs = copy.deepcopy(self.messages[:k])
        # cache_control moves: system tail, plus the last two user messages.
        marked = 0
        for m in reversed(msgs):
            if m["role"] == "user" and marked < 2:
                m["content"][-1]["cache_control"] = {"type": "ephemeral"}
                marked += 1
        system = copy.deepcopy(self.system)
        system[-1]["cache_control"] = {"type": "ephemeral"}
        return {
            "model": self.model,
            "max_tokens": 32000,
            "stream": True,
            "system": system,
            "tools": copy.deepcopy(tools if tools is not None else self.tools),
            "messages": msgs,
            "metadata": {"user_id": f"user_x_account__session_{self.session_id}"},
        }

    def headers(self) -> dict[str, str]:
        return {"x-claude-code-session-id": self.session_id}


def schedule(
    n_sessions: int,
    turns: int,
    *,
    interleave: bool,
    start_k: int = 41,
    step: int = 2,
    max_messages: int = 400,
    seed: int = 1,
) -> list[tuple[int, int]]:
    """List of ``(session_index, k)`` requests.

    Each session grows from ``start_k`` messages by ``step`` per request.  With
    ``interleave`` the sessions take turns; otherwise each runs to its end first.
    """
    per = [
        [
            (s, min(start_k + step * t, max_messages - (1 - max_messages % 2)))
            for t in range(turns)
        ]
        for s in range(n_sessions)
    ]
    if not interleave:
        return [x for lst in per for x in lst]
    out = []
    rng = random.Random(seed)
    cursors = [0] * n_sessions
    while any(c < turns for c in cursors):
        live = [s for s in range(n_sessions) if cursors[s] < turns]
        s = rng.choice(live)
        out.append(per[s][cursors[s]])
        cursors[s] += 1
    return out


class Stream:
    """A stateful request stream over one :class:`Conversation`.

    Each ``next()`` grows the history by ``step`` messages of the conversation
    pool and returns the body.  Two real-traffic events are modelled
    (rates measured on the capture quoted in #1274: 2.3% each):

    * **compaction**: the head of the history is replaced by one summary
      message and the recent tail is kept, so everything before it is new;
    * **tool-set change**: a tool is added (``extra_N``), changing the tool
      list and the tool-name map but not any message.

    A body is built from copies, so mutating it cannot leak into the pool.
    """

    def __init__(
        self,
        conv: Conversation,
        *,
        start_k: int = 41,
        step: int = 2,
        compaction: float = 0.0,
        toolchange: float = 0.0,
        seed: int = 1,
    ) -> None:
        self.conv = conv
        self.step = step
        self.compaction = compaction
        self.toolchange = toolchange
        self.rng = random.Random(seed * 104729 + conv.seed)
        self.idx = list(range(start_k - 1)) if start_k > 1 else []
        self.pool_next = start_k - 1
        self.tools = copy.deepcopy(conv.tools)
        self.n_extra = 0
        self.n_summary = 0
        self.events: list[str] = []

    def _summary(self) -> dict:
        self.n_summary += 1
        rng = random.Random(self.conv.seed * 31 + self.n_summary)
        return {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "<summary>\n" + _text(rng, 6000) + "\n</summary>",
                }
            ],
        }

    def next(self) -> tuple[dict, str]:
        """Return ``(body, event)``; event is "", "compaction" or "toolchange"."""
        conv = self.conv
        event = ""
        self.idx.extend(range(self.pool_next, self.pool_next + self.step))
        self.pool_next += self.step
        if self.pool_next >= len(conv.messages):
            raise StopIteration
        msgs = [copy.deepcopy(conv.messages[i]) if i >= 0 else None for i in self.idx]
        roll = self.rng.random()
        if roll < self.compaction and len(self.idx) > 80:
            keep = self.rng.randrange(20, 60) | 1  # odd count keeps pairing
            tail = self.idx[-keep:]
            if tail and tail[0] % 2 == 0:  # must start on an assistant turn
                tail = tail[1:]
            self.idx = [-self.n_summary - 1] + tail
            msgs = [self._summary()] + [copy.deepcopy(conv.messages[i]) for i in tail]
            event = "compaction"
        elif roll < self.compaction + self.toolchange:
            self.n_extra += 1
            rng = random.Random(self.n_extra * 977)
            extra = make_tools(1, seed=100 + self.n_extra)[0]
            extra["name"] = f"extra_{self.n_extra}"
            self.tools.append(extra)
            _ = rng
            event = "toolchange"
        # an earlier compaction left a summary placeholder (negative index)
        for n, i in enumerate(self.idx):
            if i < 0 and msgs[n] is None:
                msgs[n] = self._summary_for(-i - 1)
        marked = 0
        for m in reversed(msgs):
            if m["role"] == "user" and marked < 2:
                m["content"][-1]["cache_control"] = {"type": "ephemeral"}
                marked += 1
        system = copy.deepcopy(conv.system)
        system[-1]["cache_control"] = {"type": "ephemeral"}
        body = {
            "model": conv.model,
            "max_tokens": 32000,
            "stream": True,
            "system": system,
            "tools": copy.deepcopy(self.tools),
            "messages": msgs,
            "metadata": {"user_id": f"user_x_account__session_{conv.session_id}"},
        }
        return body, event

    def _summary_for(self, n: int) -> dict:
        rng = random.Random(self.conv.seed * 31 + n)
        return {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "<summary>\n" + _text(rng, 6000) + "\n</summary>",
                }
            ],
        }
