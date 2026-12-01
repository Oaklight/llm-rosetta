"""Read the token limits a vendor's own models listing publishes.

Every vendor spells the same two figures differently, and none of them is
required to publish either:

===========================================  =================  =================
Vendor / lane                                context window     output cap
===========================================  =================  =================
Anthropic ``/v1/models``                     ``max_input_tokens`` ``max_tokens``
Google ``/v1beta/models``                    ``inputTokenLimit`` ``outputTokenLimit``
OpenRouter                                   ``context_length`` ``top_provider.max_completion_tokens``
DeepSeek, a compatible gateway               ``context_window`` ``max_output_tokens``
xAI, Cohere                                  ``context_length`` —
OpenCode                                     ``limit.context``  ``limit.output``
OpenAI, SiliconFlow, GLM, MiniMax,           —                  —
Bedrock mantle
===========================================  =================  =================

:func:`normalize_limits` reads every spelling, so a vendor that adds one needs
no edit here; a vendor that publishes nothing yields nothing, and the shim's
own ``model_limits`` table answers instead (#1890).
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlsplit

from ..._vendor import httpclient
from ..provider_info import ProviderInfo

logger = logging.getLogger(__name__)

#: Entry keys that name a model, in the order tried.
_ID_KEYS = ("id", "name")

#: Keys that spell the context window, in the order tried.
_CONTEXT_KEYS = (
    "context_window",
    "context_length",
    "inputTokenLimit",
    "max_input_tokens",
)

#: Keys that spell the output cap, in the order tried.  Anthropic's
#: ``max_tokens`` on a model entry is the cap, not the request parameter.
_OUTPUT_KEYS = ("max_output_tokens", "outputTokenLimit", "max_tokens")

#: Nested spellings, as ``(context path, output path)``; ``None`` means the
#: block carries no figure of that kind.
_NESTED: tuple[tuple[tuple[str, str] | None, tuple[str, str] | None], ...] = (
    (("limit", "context"), ("limit", "output")),
    (None, ("top_provider", "max_completion_tokens")),
)


def _positive(value: Any) -> int | None:
    """*value* as a positive integer, or ``None`` when it is not one.

    Upstream data is untrusted, so a bad figure is skipped rather than raised:
    the model simply declares nothing.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        number: int | None = value
    elif isinstance(value, str) and value.strip().isdecimal():
        number = int(value.strip())
    else:
        return None
    return number if number is not None and number > 0 else None


def _first(entry: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        number = _positive(entry.get(key))
        if number is not None:
            return number
    return None


def _nested(entry: dict[str, Any], path: tuple[str, str]) -> int | None:
    parent = entry.get(path[0])
    if not isinstance(parent, dict):
        return None
    return _positive(parent.get(path[1]))


def _read_context(entry: dict[str, Any]) -> int | None:
    found = _first(entry, _CONTEXT_KEYS)
    if found is not None:
        return found
    for path, _ in _NESTED:
        if path is not None:
            nested = _nested(entry, path)
            if nested is not None:
                return nested
    return None


def _read_output(entry: dict[str, Any]) -> int | None:
    found = _first(entry, _OUTPUT_KEYS)
    if found is not None:
        return found
    for _, path in _NESTED:
        if path is not None:
            nested = _nested(entry, path)
            if nested is not None:
                return nested
    return None


def _model_id(entry: dict[str, Any]) -> str:
    for key in _ID_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value:
            # Google spells it ``models/<id>``; the rest of the gateway keys
            # a model by its bare id.
            return value.removeprefix("models/")
    return ""


def _entries(payload: Any) -> list[dict[str, Any]]:
    """The model entries of a listing, whichever list key it uses."""
    if isinstance(payload, dict):
        for key in ("data", "models"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return []
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def normalize_limits(payload: Any) -> dict[str, dict[str, int]]:
    """Read a models listing into ``{model id: {limit: value}}``.

    Args:
        payload: The decoded JSON body, in any of the shapes in the module
            docstring.

    Returns:
        The limits each entry declares.  An entry with neither figure is left
        out, and a figure an entry does not state is absent from its mapping.
    """
    limits: dict[str, dict[str, int]] = {}
    for entry in _entries(payload):
        model_id = _model_id(entry)
        if not model_id:
            continue
        window = _read_context(entry)
        output = _read_output(entry)
        if window is None and output is None:
            continue
        found: dict[str, int] = {}
        if window is not None:
            found["context_window"] = window
        if output is not None:
            found["max_output_tokens"] = output
        limits[model_id] = found
    return limits


def models_url(provider: ProviderInfo, path: str) -> str:
    """The listing URL for *provider*, from its base URL and *path*.

    A ``models_path`` that is itself absolute is used as written, which is how
    a vendor whose listing lives on another host is configured.
    """
    if path.startswith(("http://", "https://")):
        return path
    if not path.startswith("/"):
        path = "/" + path
    return provider.base_url.rstrip("/") + path


async def fetch_model_limits(
    provider: ProviderInfo,
    path: str,
    *,
    timeout: float = 10.0,
) -> dict[str, dict[str, int]] | None:
    """Ask *provider* for its models listing and read the limits it carries.

    Args:
        provider: The runtime provider whose base URL and credential are used.
        path: The listing path, or an absolute URL.
        timeout: Seconds before the request is abandoned.

    Returns:
        The limits by model id, or ``None`` when the listing could not be
        read: a transport error, a non-2xx answer, a body that is not JSON, or
        a body that carries no limit at all.  ``None`` is what the caller must
        not cache.
    """
    url = models_url(provider, path)
    headers = {**(provider.extra_headers or {}), **provider.auth_headers()}
    try:
        async with httpclient.AsyncClient(
            timeout=timeout, proxy=provider.proxy_url
        ) as client:
            response = await client.get(url, headers=headers)
            if not isinstance(response, httpclient.Response):
                # A streaming answer to a GET is not a catalogue; never read
                # it, since nothing else would close it.
                return None
            if response.status_code >= 400:
                logger.debug(
                    "models listing for %s answered %s",
                    provider.name,
                    response.status_code,
                )
                return None
            payload = response.json()
    except Exception as exc:  # noqa: BLE001 - any failure is "no data"
        logger.debug("models listing for %s failed: %s", provider.name, exc)
        return None
    return normalize_limits(payload) or None


def origin_of(url: str) -> str:
    """The origin of *url*, for a cache key that ignores a trailing path."""
    parts = urlsplit(url)
    if not parts.scheme or not parts.hostname:
        return url
    port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    return f"{parts.scheme}://{parts.hostname.lower()}:{port}"
