"""Model-aware sampling-field policy shared by MiniMax's text lanes.

Compare Models (https://platform.minimax.io/docs/guides/text-models-matrix):

- ``MiniMax-M4`` / ``-Highspeed`` / ``MiniMax-M3.1-Flash``: ``temperature``,
  ``top_p`` and ``service_tier`` are not supported (fixed ``1`` / ``0.95``).
- ``MiniMax-M3``: ``temperature`` / ``top_p`` fixed; ``service_tier`` accepts
  ``standard`` / ``priority``.
- ``DeepSeek-Flash`` (third-party): ``temperature`` is free in ``[0, 2]`` only
  with thinking off and fixed ``1`` with it on; ``top_p`` is free in
  ``[0.95, 1]`` only with thinking on and fixed ``1`` with it off;
  ``service_tier`` is not supported.

The legacy ``MiniMax-M2.x`` models are not in the matrix and pass through
untouched, as does a body with no ``model``.
"""

from __future__ import annotations

from typing import Any

from llm_rosetta.contracts.transform import (
    NamedTransform,
    Transform,
    strip_fields_for_model,
)

# Patterns run against the lower-cased, alphanumeric-only model id.
_FIXED_SAMPLING = r"^minimaxm(4|4highspeed|31flash)$"
_M3 = r"^minimaxm3$"
_DEEPSEEK_FLASH = "deepseekflash"


def _normalised(body: dict[str, Any]) -> str:
    model = body.get("model")
    if not isinstance(model, str):
        return ""
    return "".join(ch for ch in model.lower() if ch.isalnum())


def _thinking_off(body: dict[str, Any]) -> bool:
    """Whether the request, as written for the wire, turns thinking off."""
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        return True
    effort = (
        body.get("reasoning_effort")
        or (body.get("reasoning") or {}).get("effort")
        or (body.get("output_config") or {}).get("effort")
    )
    return effort == "none"


def _deepseek_flash_sampling(body: dict[str, Any]) -> dict[str, Any]:
    if _normalised(body) != _DEEPSEEK_FLASH:
        return body
    body.pop("service_tier", None)
    body.pop("top_p" if _thinking_off(body) else "temperature", None)
    return body


sampling_transforms: tuple[Transform, ...] = (
    strip_fields_for_model(_FIXED_SAMPLING, "temperature", "top_p", "service_tier"),
    strip_fields_for_model(_M3, "temperature", "top_p"),
    NamedTransform(_deepseek_flash_sampling, "deepseek_flash_sampling()"),
)
