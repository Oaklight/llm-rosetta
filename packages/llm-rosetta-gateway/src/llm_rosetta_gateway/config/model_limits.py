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

A model served by several providers takes the smallest value over its lanes,
and no value when any lane has none: a listing must not promise a limit one
lane cannot honour.  Each lane's value comes from, in order: the config (the
model entry or ``model_defaults``), the vendor's own models listing, then the
shim's ``model_limits`` table.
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


#: The two limits this module resolves, in the order of its result tuple.
LIMIT_FIELDS: tuple[str, str] = ("context_window", "max_output_tokens")


def lane_upstream(lane: Any, fallback: str) -> str:
    """The upstream model id one lane sends, falling back to the model name."""
    return getattr(lane, "upstream_model", None) or fallback


def _lane_value(
    lane: Any,
    field: str,
    upstream_model: str,
    upstream: dict[str, dict[str, dict[str, int]]],
    shim_limits: dict[str, Any],
    explicit: int | None,
) -> int | None:
    """One lane's value for *field*: config, then upstream, then the shim."""
    if explicit is not None:
        return explicit
    from_upstream = upstream.get(lane.name, {}).get(upstream_model, {}).get(field)
    if from_upstream is not None:
        return from_upstream
    table = shim_limits.get(lane.name) or {}
    declared = table.get(upstream_model)
    return None if declared is None else getattr(declared, field, None)


def resolve_advertised(
    routes: dict[str, Any],
    explicit: dict[str, dict[str, int]],
    upstream_names: dict[str, str],
    upstream: dict[str, dict[str, dict[str, int]]],
    shim_limits: dict[str, Any],
) -> dict[str, dict[str, int]]:
    """The limits each model advertises, over all three sources.

    Args:
        routes: Parsed routes by model name; each has ``providers``, its lanes.
        explicit: Already resolved config values (``model_context_windows`` or
            ``model_max_output_tokens``): the highest tier.
        upstream_names: Model name → upstream model id, when they differ.
        upstream: Provider name → upstream model id → ``{field: value}``, read
            from each vendor's own models listing.  A provider with no reading
            is absent.
        shim_limits: Provider name → the shim's ``model_limits`` table (a
            mapping of upstream model id to a :class:`ModelLimits`), or
            ``None`` when the shim declares none.

    Returns:
        ``{field: {model: value}}`` for the two fields in
        :data:`LIMIT_FIELDS`.  A model is absent from a field when it has no
        value, or when one of its lanes has none.
    """
    resolved: dict[str, dict[str, int]] = {field: {} for field in LIMIT_FIELDS}
    for name, route in routes.items():
        upstream_model = upstream_names.get(name) or name
        for field in LIMIT_FIELDS:
            explicit_value = explicit[field].get(name)
            values = [
                _lane_value(
                    lane,
                    field,
                    lane_upstream(lane, upstream_model),
                    upstream,
                    shim_limits,
                    explicit_value,
                )
                for lane in route.providers
            ]
            if not values or any(value is None for value in values):
                continue
            resolved[field][name] = min(value for value in values if value is not None)
    return resolved
