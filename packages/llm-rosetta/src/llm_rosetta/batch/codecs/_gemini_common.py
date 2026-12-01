"""What ``gemini_inline`` and ``gemini_file`` share.

A Gemini batch item's own body is a bare ``GenerateContentRequest`` — no
``model`` field, because the model is named once for the whole job
(``:batchGenerateContent`` on ``models/{model}``), not per item.  The chat
converter always writes one (every sync call needs it on the wire), so it is
popped going out and a caller-supplied one is injected coming back; a caller
that names no model for the read leg gets the same ``""`` default the sync
converter falls back to on a body with none.

The wire shape is camelCase (``generationConfig``, not ``generation_config``)
— the REST profile the format catalog's own writer documents using for a
caller that puts the body on the wire directly, which a batch file literally
is.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: The writer profile a batch line is wire-ready in.
OUTPUT_FORMAT = "rest"


def request_body(converter: Any, ir_request: Mapping[str, Any]) -> dict[str, Any]:
    """The bare ``GenerateContentRequest`` a batch line carries — no ``model``."""
    body, _warnings = converter.request_to_provider(
        dict(ir_request), output_format=OUTPUT_FORMAT
    )
    body.pop("model", None)
    return body


def read_request_body(converter: Any, body: Mapping[str, Any], *, model: str) -> Any:
    """Read a bare ``GenerateContentRequest`` with *model* injected."""
    return converter.request_from_provider({**dict(body), "model": model})
