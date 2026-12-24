"""SYNTHETIC Chat Completions stream chunks (shared by the fake upstream and the stream bench)."""

_WORDS = (
    "the of and to in is that for it with as on be at by this have from or one "
    "had not but what all were when we there can an your which their said if do "
    "will each about how up out them then she many some so these would other into"
).split()


def realistic_chunk(i, n):
    """Deterministic chunk ``i`` of ``n``: the shape an OpenAI-style stream has."""
    base = {
        "id": "chatcmpl-9f2c0b7e41d8",
        "object": "chat.completion.chunk",
        "created": 1766563200,
        "model": "gpt-5-mini-2026-08-07",
        "system_fingerprint": "fp_6c0d1490cb",
    }
    if i == 0:
        delta = {"role": "assistant", "content": ""}
        fin = None
    elif i == n - 1:
        return {
            **base,
            "choices": [],
            "usage": {
                "prompt_tokens": 116000,
                "completion_tokens": n,
                "total_tokens": 116000 + n,
                "prompt_tokens_details": {"cached_tokens": 98304},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }
    elif i == n - 2:
        delta, fin = {}, "stop"
    elif 40 <= i < 70:  # one tool call: id/name first, arguments in fragments
        j = i - 40
        fn = {"arguments": '{"path": "src/' + _WORDS[i % 40] + '.py", ' if j else ""}
        tc = {"index": 0, "function": fn}
        if j == 0:
            tc.update(id="call_Xp3Qm9aTz1", type="function")
            fn.update(name="read_file", arguments="")
        delta, fin = {"tool_calls": [tc]}, None
    else:
        k = 1 + (i * 7) % 6
        delta = {"content": " " + " ".join(_WORDS[(i + t * 5) % 40] for t in range(k))}
        fin = None
    return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
