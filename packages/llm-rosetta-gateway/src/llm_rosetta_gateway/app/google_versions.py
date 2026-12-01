"""The Gemini lane answers under both ``/v1`` and ``/v1beta`` (#1936).

Google serves a stable ``v1`` and a ``v1beta`` channel with the same shapes for
the core API: the API-versions page says the latest SDKs default to ``v1``
("Starting with the November 2026 major releases … unless you set a version"),
and only the beta channel adds Live API, explicit caching, Agents and Webhooks.
Both versions answer ``GET /models``, ``:generateContent`` and
``:batchGenerateContent`` identically (measured against
``generativelanguage.googleapis.com`` on 2026-12-02).  ``v1beta`` is not
deprecated, and older SDKs and the Gemini CLI still default to it.

So an inbound Gemini request is accepted under either prefix and runs the same
handler with the same path parameters.  The *upstream* call is untouched: it
is built from the shim's own template (``v1beta`` today), which carries every
``v1`` feature and the beta-only ones besides — one place builds an upstream
URL, and a client's version prefix must not change what is sent.

Two paths are shared rather than aliased, because another vendor-shaped
surface owns the same ``/v1`` URL:

* ``GET /v1/models`` serves the Google listing to a Google client and the
  OpenAI/Anthropic listing to everyone else;
* ``GET /v1/batches`` and ``GET /v1/batches/{id}`` serve the Gemini job to a
  Google client and the OpenAI batch to everyone else.

A Google GenAI client is recognised by ``x-goog-api-key``, the credential
header its SDK always sends and a form the gateway's auth already accepts.
The dispatch lives where each route is registered (``routes_models`` and
``routes_batch``); this module owns the path-level rule and the facts above.
"""

from __future__ import annotations

#: The client-side version prefixes the Gemini lane accepts, newest first.
GOOGLE_API_VERSIONS: tuple[str, ...] = ("v1", "v1beta")

_PREFIX = "/v1beta/"


def google_route_paths(path: str) -> tuple[str, ...]:
    """The client paths one Gemini route is registered under.

    A path under ``/v1beta/`` gets an identical ``/v1/`` twin (same handler,
    same ``<path:…>`` parameters); every other path is returned unchanged, so
    this is safe to apply to a whole route table.

    Args:
        path: A route path as declared by the catalog or a registration site.

    Returns:
        The declared path first, then its alias.
    """
    if path.startswith(_PREFIX):
        return (path, "/v1/" + path[len(_PREFIX) :])
    return (path,)


#: The Gemini path with no alias: ``/v1/models`` is the OpenAI/Anthropic
#: listing, so the Google-shaped listing stays at ``/v1beta/models``.
LISTING_PATH = "/v1beta/models"

__all__ = ["GOOGLE_API_VERSIONS", "LISTING_PATH", "google_route_paths"]
