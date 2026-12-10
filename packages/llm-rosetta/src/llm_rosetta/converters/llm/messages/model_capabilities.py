"""Model capabilities the Messages writer needs to know.

The Messages API accepts a mid-conversation ``{"role": "system", ...}``
message on current models and rejects it on older ones with
``400 role 'system' is not supported on this model``.  The model id is the
only input available at this layer, so this module keeps the current set in
one place.  A new model is added here when its support is confirmed; an
unknown id is treated as unsupported, which keeps the old hoist behaviour.
"""

from __future__ import annotations

#: Model families that accept a mid-conversation ``role: "system"`` message.
#:
#: Anthropic's mid-conversation system-message support (no beta header).
#: Source checked 2026-12-09; Sonnet 5 is deliberately absent.  Prefixes
#: match a dated snapshot and a ``[1m]`` suffix, and the boundary check below
#: keeps ``claude-sonnet-5-5`` from matching ``claude-sonnet-5``.
_MID_CONVERSATION_SYSTEM_PREFIXES: tuple[str, ...] = (
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
)


def supports_mid_conversation_system(model: str | None) -> bool:
    """Whether *model* accepts an inline mid-conversation system message.

    Args:
        model: The upstream model id, possibly an alias with ``.`` instead
            of ``-`` or a suffix such as ``[1m]``.

    Returns:
        ``True`` for a model in the supported set; ``False`` for an older or
        unknown model, which keeps the configured hoist fallback.
    """
    if not model:
        return False
    name = str(model).strip().lower().replace(".", "-")
    return any(
        name == prefix or name.startswith(prefix + "-") or name.startswith(prefix + "[")
        for prefix in _MID_CONVERSATION_SYSTEM_PREFIXES
    )


__all__ = ["supports_mid_conversation_system"]
