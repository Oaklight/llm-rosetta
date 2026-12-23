"""The gateway's HTTP app: the vendored server plus dispatch-time disconnect.

The vendored ``httpserver`` detects a disconnect while a streaming body is
being written, but a handler that waits before it builds a response — a
process lane's queue — has no such signal.  This subclass adds it without
patching the vendored file:

* ``_serve_one`` builds the request, so the disconnect predicate is bound
  there, where the writer and reader are both known.
* ``writer.is_closing()`` is always consulted.  ``reader.at_eof()`` is added
  only when the app's ``dispatch_disconnect_on_eof`` flag is true: read-side
  EOF is also what a legal half-close looks like, and a host whose clients do
  that must be able to turn it off.

The predicate travels in a :class:`ContextVar`, so two requests on one app
never see each other's connection.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import App

_disconnect_var: ContextVar[Any] = ContextVar(
    "llm_rosetta_gateway_dispatch_disconnect", default=None
)


class GatewayApp(App):
    """The vendored server with a dispatch-time disconnect predicate."""

    def __init__(
        self,
        *args: Any,
        dispatch_disconnect_on_eof: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.dispatch_disconnect_on_eof = dispatch_disconnect_on_eof

    async def _serve_one(
        self,
        method: str,
        path: str,
        qs: str,
        headers: dict[str, str],
        body: bytes,
        client_addr: tuple,
        writer: Any,
        keep_alive: bool,
        reader: Any = None,
        *,
        body_source: Any = None,
    ) -> bool:
        """Bind the predicate for this connection, then dispatch."""
        is_closing = getattr(writer, "is_closing", None)
        at_eof = (
            getattr(reader, "at_eof", None)
            if reader is not None and self.dispatch_disconnect_on_eof
            else None
        )

        def disconnected() -> bool:
            if is_closing is not None and is_closing():
                return True
            return at_eof is not None and at_eof()

        token = _disconnect_var.set(disconnected)
        try:
            return await super()._serve_one(
                method,
                path,
                qs,
                headers,
                body,
                client_addr,
                writer,
                keep_alive,
                reader,
                body_source=body_source,
            )
        finally:
            _disconnect_var.reset(token)

    async def _dispatch(self, request: Any) -> Any:
        """Set the predicate on the request, then run the route."""
        disconnected = _disconnect_var.get()
        if disconnected is not None:
            request.state.is_disconnected = disconnected
        return await super()._dispatch(request)


__all__ = ["GatewayApp"]
