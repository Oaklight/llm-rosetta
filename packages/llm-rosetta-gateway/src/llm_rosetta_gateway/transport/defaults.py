"""Default transport timings, shared by the transports and the server config.

This module is a leaf: it imports nothing, so a transport factory, the config
loader and the factory signature in :mod:`llm_rosetta_gateway.transport.registry`
all read one value instead of repeating the literal.
"""

from __future__ import annotations

__all__ = ["DEFAULT_UPSTREAM_TIMEOUT"]

#: How long one upstream request may take when the operator does not set
#: ``server.upstream_timeout``: the whole HTTP lifecycle (connect + headers +
#: per-chunk streaming reads) or one ACP turn.  The config loader, the HTTP
#: client, the ACP transport and the transport factory signature all default
#: to it.
DEFAULT_UPSTREAM_TIMEOUT: float = 300.0
