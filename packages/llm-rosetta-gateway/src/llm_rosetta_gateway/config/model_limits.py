"""The token limits a model declares, and what the model listings advertise.

A model entry may state two limits:

* ``context_window`` (alias ``contextWindow``): the input a request may carry;
* ``max_output_tokens`` (aliases ``maxOutputTokens``, ``max_tokens``,
  ``maxTokens``): the most a reply may hold.  The canonical key is not
  ``max_tokens`` because a request parameter of that name means something
  else; the two aliases stay for configs that already use them.

A value is a positive integer; a string of digits is accepted.  ``0``, a
negative number, a non-number and a ``bool`` are refused when the config loads,
with the key's path in the message.  An absent value is no declaration, and a
listing then leaves the field out: an undeclared limit is not a limit.

Where a model's value comes from, first match wins: the model entry's own key,
then the top-level ``model_defaults`` block.  ``model_defaults`` is inherited by
every model that has no value of its own, and never overrides one a model
states.

A model served by several providers advertises its one value: every lane
inherits it.  A value per provider, and the smallest of them for a weighted
route, waits for a source of per-provider values.
"""

from __future__ import annotations

from typing import Any

#: Spellings of each limit, canonical first.
CONTEXT_WINDOW_KEYS = ("context_window", "contextWindow")
MAX_OUTPUT_TOKENS_KEYS = (
    "max_output_tokens",
    "maxOutputTokens",
    "max_tokens",
    "maxTokens",
)


def parse_limit(value: Any, label: str) -> int:
    """Read one limit as a positive integer.

    Args:
        value: The configured value.
        label: The key's path, for the error message.

    Returns:
        The limit.

    Raises:
        ValueError: When the value is not a positive integer or a string of
            digits.
    """
    # ``bool`` is an ``int``, and ``true`` as a token count is a mistake.
    if isinstance(value, bool):
        number = None
    elif isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.strip().isdecimal():
        number = int(value.strip())
    else:
        number = None
    if number is None or number < 1:
        raise ValueError(f"config: {label} must be a positive integer, got {value!r}")
    return number


def read_limit(entry: Any, keys: tuple[str, ...], label: str) -> int | None:
    """The limit an entry states under any spelling in *keys*, or ``None``.

    A ``null`` value counts as absent.  Two spellings with different values
    are a mistake the load refuses rather than a precedence rule.
    """
    if not isinstance(entry, dict):
        return None
    found = {
        key: parse_limit(entry[key], f"{label}.{key}")
        for key in keys
        if entry.get(key) is not None
    }
    if len(set(found.values())) > 1:
        names = " and ".join(f"'{key}'" for key in found)
        raise ValueError(
            f"config: {label} sets {names} to different values; keep '{keys[0]}'"
        )
    return next(iter(found.values()), None)


def resolve_model_limits(
    raw_models: dict[str, Any],
    raw_defaults: Any,
    routes: dict[str, Any],
) -> tuple[dict[str, int], dict[str, int]]:
    """The limits each routed model advertises.

    Args:
        raw_models: The ``models`` section of the config.
        raw_defaults: The top-level ``model_defaults`` block, or ``None``.
        routes: The parsed routes by model name; only a routed model is
            resolved.

    Returns:
        ``(context_windows, max_output_tokens)``: a model appears in a map only
        when it, or ``model_defaults``, declares the value.

    Raises:
        ValueError: On an invalid value, or a ``model_defaults`` that is not a
            mapping.
    """
    if raw_defaults is not None and not isinstance(raw_defaults, dict):
        raise ValueError("config: model_defaults must be a mapping")
    default_window = read_limit(raw_defaults, CONTEXT_WINDOW_KEYS, "model_defaults")
    default_output = read_limit(raw_defaults, MAX_OUTPUT_TOKENS_KEYS, "model_defaults")
    windows: dict[str, int] = {}
    outputs: dict[str, int] = {}
    for name in routes:
        entry = raw_models.get(name)
        label = f"models.{name}"
        for keys, default, target in (
            (CONTEXT_WINDOW_KEYS, default_window, windows),
            (MAX_OUTPUT_TOKENS_KEYS, default_output, outputs),
        ):
            value = read_limit(entry, keys, label)
            if value is None:
                value = default
            if value is not None:
                target[name] = value
    return windows, outputs
