"""Transport layer abstractions, re-exported from the extension contract.

The types and the protocol live in :mod:`llm_rosetta.contracts.transport`, so
a transport package can implement them without importing the gateway.  This
module stays as the gateway's internal import point.

:class:`ReadableBody` is the one gateway-local name here: it is what the
batch relay hands :meth:`HttpTransport.send_raw` when the body is a stream
(#1931), not part of the extension contract.
"""

from __future__ import annotations

from typing import Protocol

from llm_rosetta.contracts.transport import (
    LaneAbandonedError,
    LaneCapacityReporter,
    LaneModelCatalogue,
    LaneProbe,
    LaneReadingSink,
    LaneRequestContext,
    LaneSaturatedError,
    LaneTokenCounter,
    TransportProvider,
    UpstreamConnectionError,
    UpstreamResponse,
    UpstreamStream,
    UpstreamTimeoutError,
    UpstreamTransport,
    current_lane_request_context,
    use_lane_request_context,
)

__all__ = [
    "LaneAbandonedError",
    "LaneCapacityReporter",
    "LaneModelCatalogue",
    "LaneProbe",
    "LaneReadingSink",
    "LaneRequestContext",
    "LaneSaturatedError",
    "LaneTokenCounter",
    "ReadableBody",
    "TransportProvider",
    "UpstreamConnectionError",
    "UpstreamResponse",
    "UpstreamStream",
    "UpstreamTimeoutError",
    "UpstreamTransport",
    "current_lane_request_context",
    "use_lane_request_context",
]


class ReadableBody(Protocol):
    """A seekable byte source sent as an upstream request body (#1931).

    Deliberately narrow: the HTTP client only needs these four methods to
    send a stream and to rewind it when a retried request has to resend it.
    A ``SpooledTemporaryFile`` and the gateway's ``BodyFile`` view both
    satisfy it; neither claims to be a full ``BinaryIO``.
    """

    def read(self, size: int = -1, /) -> bytes:
        """Read up to *size* bytes, or the rest of the stream for ``-1``."""
        ...

    def seek(self, offset: int, whence: int = 0, /) -> int:
        """Move the position and return the new absolute offset."""
        ...

    def tell(self) -> int:
        """The current position."""
        ...

    def seekable(self) -> bool:
        """Whether the source can be rewound for a replayed request."""
        ...
