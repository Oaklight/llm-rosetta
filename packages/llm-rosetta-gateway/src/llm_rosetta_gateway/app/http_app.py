"""The gateway's HTTP app: the vendored server plus a disconnect predicate.

``httpserver`` 0.10 can cancel a handler when the client goes away and makes
read-side EOF opt-in per route with ``disconnect_on_eof``.  The gateway keeps
dispatch inline (see below) and adds these pieces:

* The gateway's ``server.disconnect_on_eof`` setting is app-wide, so this
  subclass makes it the default for every route registered through
  ``route``/``get``/``post``/``put``/``delete``/``patch``.
* The local-lane queue polls a predicate (``request.state.is_disconnected``)
  while it waits for a process slot, before a response exists.  The
  predicate is bound in ``_dispatch_with_disconnect``, where the writer and
  reader are both known, and travels in a :class:`ContextVar`, so two
  requests on one app never see each other's connection.
* Dispatch stays in the connection task.  The vendored server runs it in a
  child task so it can cancel the handler on a disconnect, but the gateway's
  request context (``request_context_var``) and lifecycle context are
  context variables set by hooks and read again by the response hooks and the
  stream's final write.  A child task would hide them.  A local lane already
  abandons a queued request through the predicate, and a stream detects a
  gone client in its write loop, so inline dispatch keeps the old behavior.

``reader.at_eof()`` is added to the predicate only when the app's
``dispatch_disconnect_on_eof`` flag is true: read-side EOF is also what a
legal half-close looks like, and a host whose clients do that must be able
to turn it off.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import App

_disconnect_var: ContextVar[Any] = ContextVar(
    "llm_rosetta_gateway_dispatch_disconnect", default=None
)


class GatewayApp(App):
    """The vendored server with an app-wide EOF default and a predicate."""

    def __init__(
        self,
        *args: Any,
        dispatch_disconnect_on_eof: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.dispatch_disconnect_on_eof = dispatch_disconnect_on_eof

    def _eof_default(self, disconnect_on_eof: bool | None) -> bool:
        """Return *disconnect_on_eof*, or the app-wide setting when omitted."""
        if disconnect_on_eof is None:
            return self.dispatch_disconnect_on_eof
        return disconnect_on_eof

    def route(
        self,
        url_pattern: str,
        methods: list[str] | None = None,
        *,
        stream_body: bool = False,
        disconnect_on_eof: bool | None = None,
        disconnect_check_interval: float = 0.1,
        disconnect_cleanup_timeout: float = 1.0,
    ) -> Any:
        """Register a route, defaulting ``disconnect_on_eof`` to the app's."""
        return super().route(
            url_pattern,
            methods=methods,
            stream_body=stream_body,
            disconnect_on_eof=self._eof_default(disconnect_on_eof),
            disconnect_check_interval=disconnect_check_interval,
            disconnect_cleanup_timeout=disconnect_cleanup_timeout,
        )

    def get(
        self,
        path: str,
        *,
        stream_body: bool = False,
        disconnect_on_eof: bool | None = None,
        disconnect_check_interval: float = 0.1,
        disconnect_cleanup_timeout: float = 1.0,
    ) -> Any:
        """Shorthand for :meth:`route` with ``GET``."""
        return self.route(
            path,
            methods=["GET"],
            stream_body=stream_body,
            disconnect_on_eof=disconnect_on_eof,
            disconnect_check_interval=disconnect_check_interval,
            disconnect_cleanup_timeout=disconnect_cleanup_timeout,
        )

    def post(
        self,
        path: str,
        *,
        stream_body: bool = False,
        disconnect_on_eof: bool | None = None,
        disconnect_check_interval: float = 0.1,
        disconnect_cleanup_timeout: float = 1.0,
    ) -> Any:
        """Shorthand for :meth:`route` with ``POST``."""
        return self.route(
            path,
            methods=["POST"],
            stream_body=stream_body,
            disconnect_on_eof=disconnect_on_eof,
            disconnect_check_interval=disconnect_check_interval,
            disconnect_cleanup_timeout=disconnect_cleanup_timeout,
        )

    def put(
        self,
        path: str,
        *,
        stream_body: bool = False,
        disconnect_on_eof: bool | None = None,
        disconnect_check_interval: float = 0.1,
        disconnect_cleanup_timeout: float = 1.0,
    ) -> Any:
        """Shorthand for :meth:`route` with ``PUT``."""
        return self.route(
            path,
            methods=["PUT"],
            stream_body=stream_body,
            disconnect_on_eof=disconnect_on_eof,
            disconnect_check_interval=disconnect_check_interval,
            disconnect_cleanup_timeout=disconnect_cleanup_timeout,
        )

    def delete(
        self,
        path: str,
        *,
        stream_body: bool = False,
        disconnect_on_eof: bool | None = None,
        disconnect_check_interval: float = 0.1,
        disconnect_cleanup_timeout: float = 1.0,
    ) -> Any:
        """Shorthand for :meth:`route` with ``DELETE``."""
        return self.route(
            path,
            methods=["DELETE"],
            stream_body=stream_body,
            disconnect_on_eof=disconnect_on_eof,
            disconnect_check_interval=disconnect_check_interval,
            disconnect_cleanup_timeout=disconnect_cleanup_timeout,
        )

    def patch(
        self,
        path: str,
        *,
        stream_body: bool = False,
        disconnect_on_eof: bool | None = None,
        disconnect_check_interval: float = 0.1,
        disconnect_cleanup_timeout: float = 1.0,
    ) -> Any:
        """Shorthand for :meth:`route` with ``PATCH``."""
        return self.route(
            path,
            methods=["PATCH"],
            stream_body=stream_body,
            disconnect_on_eof=disconnect_on_eof,
            disconnect_check_interval=disconnect_check_interval,
            disconnect_cleanup_timeout=disconnect_cleanup_timeout,
        )

    async def _dispatch_with_disconnect(
        self,
        request: Any,
        context: Any,
        reader: Any,
        writer: Any,
    ) -> Any:
        """Bind this connection's predicate, then dispatch."""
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
            # Inline, not in a child task: see the module docstring.  The
            # server's disconnect policy in *context* still reaches the
            # stream write through ``_serve_one``.
            return await self._dispatch(request, context)
        finally:
            _disconnect_var.reset(token)

    async def _dispatch(self, request: Any, context: Any = None) -> Any:
        """Set the predicate on the request, then run the route."""
        disconnected = _disconnect_var.get()
        if disconnected is not None:
            request.state.is_disconnected = disconnected
        return await super()._dispatch(request, context)


__all__ = ["GatewayApp"]
