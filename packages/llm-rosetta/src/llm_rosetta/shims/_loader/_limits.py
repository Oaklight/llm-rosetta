"""Per-model token limits a shim declares for its vendor's models."""

from __future__ import annotations

from typing import Any

from llm_rosetta.contracts.shim import ModelLimits

#: The only keys a model's limit entry may carry, canonical first.
_LIMIT_KEYS: tuple[str, ...] = ("context_window", "max_output_tokens")


def _positive_int(value: Any, label: str) -> int:
    """Read one limit; a value that is not a positive integer is refused."""
    number: int | None = None
    if isinstance(value, bool):
        number = None
    elif isinstance(value, int):
        number = value
    elif isinstance(value, str) and value.strip().isdecimal():
        number = int(value.strip())
    if number is None or number < 1:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return number


def parse_model_limits(raw: Any, label: str) -> dict[str, ModelLimits] | None:
    """Read a ``model_limits:`` block.

    Args:
        raw: The block as parsed from YAML.
        label: Where the block sits, for error messages.

    Returns:
        Limits by upstream model id, or ``None`` when the block is absent or
        empty.

    Raises:
        ValueError: The block is not a mapping of model id to a mapping of
            ``context_window`` / ``max_output_tokens``, or a value is not a
            positive integer.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: model_limits must be a mapping")
    limits: dict[str, ModelLimits] = {}
    for model_id, entry in raw.items():
        model_label = f"{label}: model_limits.{model_id}"
        if not isinstance(entry, dict):
            raise ValueError(f"{model_label} must be a mapping")
        unknown = set(entry) - set(_LIMIT_KEYS)
        if unknown:
            raise ValueError(
                f"{model_label} may declare {', '.join(_LIMIT_KEYS)}; "
                f"found {', '.join(sorted(unknown))}"
            )
        parsed = {
            key: _positive_int(entry[key], f"{model_label}.{key}")
            for key in _LIMIT_KEYS
            if entry.get(key) is not None
        }
        limits[str(model_id)] = ModelLimits(**parsed)
    return limits or None


def merge_model_limits(
    inherited: dict[str, ModelLimits] | None,
    own: dict[str, ModelLimits] | None,
) -> dict[str, ModelLimits] | None:
    """A leaf's limits over the vendor's, field by field.

    A leaf that names a model the vendor already declares overrides only the
    fields it states, so a lane correcting one figure keeps the other.
    """
    if not inherited:
        return own
    if not own:
        return inherited
    merged = dict(inherited)
    for model_id, limits in own.items():
        base = merged.get(model_id)
        if base is None:
            merged[model_id] = limits
            continue
        merged[model_id] = ModelLimits(
            context_window=(
                limits.context_window
                if limits.context_window is not None
                else base.context_window
            ),
            max_output_tokens=(
                limits.max_output_tokens
                if limits.max_output_tokens is not None
                else base.max_output_tokens
            ),
        )
    return merged
