"""Read the input modalities a vendor's own models listing publishes.

Most vendors publish no capability data in their model listing, but some
publish input modalities in a vendor-specific spelling:

===========================================  ==============================
Vendor / lane                                Input modality field
===========================================  ==============================
DeepSeek                                     ``input_modalities``
Volcengine ``/api/v3/models``                ``modalities.input_modalities``
Anthropic ``/v1/models``                     ``capabilities.image_input.supported``
a Rosetta gateway                            ``capabilities`` (a string list)
===========================================  ==============================

:func:`normalize_capabilities` reads every spelling into the gateway's
capability vocabulary.  Only the input modality is measured: an image input
yields ``vision``, a text input yields ``text``; a vendor's tool or
reasoning support is not part of a model listing in any of these dialects and
is left to the shim and the wire format's baseline.  A vendor that publishes
nothing yields no entry, so the caller falls back to the existing defaults.
"""

from __future__ import annotations

import logging
from typing import Any

from ..._vendor import httpclient
from ..provider_info import ProviderInfo
from .model_limits import listing_entries, listing_model_id, models_url

logger = logging.getLogger(__name__)

#: Input-modality spellings that map onto a capability name.
_MODALITY_CAPABILITIES: dict[str, str] = {
    "text": "text",
    "image": "vision",
    "images": "vision",
}

#: The capability names the gateway defines (see ``config.parse``).
_KNOWN_CAPABILITIES = frozenset({"text", "vision", "tools", "reasoning"})


def _read_modality_list(value: Any) -> frozenset[str] | None:
    """Capabilities named by a modality list, or ``None`` when not one.

    A non-empty list of strings is a measurement even when no item names a
    known modality (for example an audio-only catalogue): the empty result
    still says the vendor was read and did not report an image input.
    """
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    found: set[str] = set()
    for item in value:
        capability = _MODALITY_CAPABILITIES.get(item.strip().lower())
        if capability is not None:
            found.add(capability)
    return frozenset(found)


def _read_anthropic_capabilities(block: Any) -> frozenset[str] | None:
    """Capabilities named by Anthropic's ``capabilities`` object, if any."""
    if not isinstance(block, dict):
        return None
    image = block.get("image_input")
    if not isinstance(image, dict):
        return None
    supported = image.get("supported")
    if not isinstance(supported, bool):
        return None
    return frozenset({"text", "vision"}) if supported else frozenset({"text"})


def _read_capability_list(value: Any) -> frozenset[str] | None:
    """Capabilities named by a gateway-shaped ``capabilities`` string list.

    A Rosetta gateway (or another gateway that speaks the same dialect) puts
    the gateway vocabulary directly in this field.  Only a list that names at
    least one known capability is a measurement: a typed model's
    ``["embeddings"]`` list is not a chat capability answer.
    """
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(item, str) for item in value):
        return None
    found = {item.strip().lower() for item in value} & _KNOWN_CAPABILITIES
    return frozenset(found) if found else None


def _read_entry(entry: dict[str, Any]) -> frozenset[str] | None:
    """The capabilities one listing entry measures, or ``None``."""
    measured = _read_modality_list(entry.get("input_modalities"))
    if measured is not None:
        return measured
    modalities = entry.get("modalities")
    if isinstance(modalities, dict):
        measured = _read_modality_list(modalities.get("input_modalities"))
        if measured is not None:
            return measured
    capabilities = entry.get("capabilities")
    measured = _read_anthropic_capabilities(capabilities)
    if measured is not None:
        return measured
    return _read_capability_list(capabilities)


def normalize_capabilities(payload: Any) -> dict[str, frozenset[str]]:
    """Read a models listing into ``{model id: measured capabilities}``.

    Args:
        payload: The decoded JSON body, in any of the envelopes
            :func:`~.model_limits.listing_entries` accepts.

    Returns:
        The capabilities each entry measures, keyed by bare upstream model
        id.  An entry that states no modality is left out, and a model id
        that appears twice takes the last measurement.
    """
    found: dict[str, frozenset[str]] = {}
    for entry in listing_entries(payload):
        model_id = listing_model_id(entry)
        if not model_id:
            continue
        measured = _read_entry(entry)
        if measured is not None:
            found[model_id] = measured
    return found


async def fetch_model_capabilities(
    provider: ProviderInfo,
    path: str,
    *,
    timeout: float = 10.0,
) -> dict[str, frozenset[str]] | None:
    """Ask *provider* for its models listing and read the modalities it carries.

    Args:
        provider: The runtime provider whose base URL and credential are used.
        path: The listing path, or an absolute URL.
        timeout: Seconds before the request is abandoned.

    Returns:
        The capabilities by upstream model id, or ``None`` when the listing
        could not be read (transport error, non-2xx, non-JSON body).  An
        empty mapping is a successful read that measured nothing.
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
    return normalize_capabilities(payload)
