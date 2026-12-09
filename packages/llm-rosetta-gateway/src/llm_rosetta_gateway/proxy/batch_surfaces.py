"""The batch client surfaces, in one table (#2020).

A batch *surface* is one vendor-shaped API a client can call (``openai``,
``anthropic``, ``google``).  Each is served by a tuple of chat formats whose
provider pool answers for it, and one representative format picks the
client-facing error envelope.  The formats of one surface share a
``wire_family``, so any one of them selects the same envelope.

The relay, the cross-dialect routes and the emulation layer all read these
facts here instead of holding their own copies.
"""

from __future__ import annotations

from typing import Literal

from llm_rosetta.api import ProviderType

#: The three same-dialect surfaces the batch routes serve.
Surface = Literal["openai", "anthropic", "google"]

#: ``surface -> (formats whose provider pool answers, error-envelope format)``.
SURFACE_TABLE: dict[Surface, tuple[tuple[str, ...], ProviderType]] = {
    "openai": (("chat_completions", "open_responses"), "chat_completions"),
    "anthropic": (("messages",), "messages"),
    "google": (("google_generate",), "google_generate"),
}

#: The chat formats whose provider pool answers for each surface.  ``openai``
#: spans two: they share the Files/Batches API and differ only in which chat
#: endpoint a batch line names.
SURFACE_FORMATS: dict[Surface, tuple[str, ...]] = {
    surface: formats for surface, (formats, _representative) in SURFACE_TABLE.items()
}

#: One representative format per surface, for the client-facing error envelope.
ERROR_FORMAT: dict[Surface, ProviderType] = {
    surface: representative
    for surface, (_formats, representative) in SURFACE_TABLE.items()
}

#: The two chat formats of the OpenAI JSONL file surface.  Derived from the
#: table, so adding a format to that surface needs no new membership check.
FILE_SURFACE_FORMATS: frozenset[str] = frozenset(SURFACE_FORMATS["openai"])


def is_file_surface_format(client_format: str) -> bool:
    """Whether *client_format* uses the OpenAI JSONL file batch surface."""
    return client_format in FILE_SURFACE_FORMATS


__all__ = [
    "ERROR_FORMAT",
    "FILE_SURFACE_FORMATS",
    "SURFACE_FORMATS",
    "SURFACE_TABLE",
    "Surface",
    "is_file_surface_format",
]
