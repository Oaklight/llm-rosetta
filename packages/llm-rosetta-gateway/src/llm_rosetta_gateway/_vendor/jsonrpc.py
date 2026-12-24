# /// zerodep
# version = "0.5.1"
# deps = []
# tier = "medium"
# category = "protocol"
# note = "Install/update via `zerodep add jsonrpc`"
# ///

"""JSON-RPC 2.0 -- Zero-dependency Python implementation.

Part of zerodep: https://github.com/Oaklight/zerodep
Copyright (c) 2026 Peng Ding. MIT License.

A pure-stdlib implementation of the JSON-RPC 2.0 specification
(https://www.jsonrpc.org/specification). Provides core data types, strict
message parsing, an exception hierarchy, an auto-incrementing ID generator,
synchronous and asynchronous dispatchers, and an async transport for
newline-delimited JSON streams.

Requires:
    Python >= 3.10, no external packages.

Sections:
    1. Constants          - protocol version and standard error codes
    2. Core Types         - JSONRPCError, JSONRPCRequest, JSONRPCResponse
    3. Exceptions         - protocol errors and strict parsing failures
    4. Strict Parsing     - request envelopes and optional batches
    5. ID Generation      - thread-safe auto-incrementing counter
    6. Dispatchers        - sync and async method routing with streaming
    7. Async Transport    - newline-delimited JSON-RPC over asyncio streams
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import logging
import math
import threading
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Iterator, Union, cast

__all__ = [
    # constants
    "JSONRPC_VERSION",
    "PARSE_ERROR",
    "INVALID_REQUEST",
    "METHOD_NOT_FOUND",
    "INVALID_PARAMS",
    "INTERNAL_ERROR",
    # core types
    "JSONRPCError",
    "JSONRPCRequest",
    "JSONRPCResponse",
    # exceptions
    "JSONRPCException",
    "JSONRPCParseError",
    "JSONRPCInvalidRequest",
    "JSONRPCInvalidParams",
    # strict parsing
    "parse_message",
    "parse_request",
    # context
    "get_current_context",
    # id generation
    "next_id",
    # dispatchers
    "JSONRPCDispatcher",
    "AsyncJSONRPCDispatcher",
    # transport
    "JSONRPCTransport",
]

__version__ = "0.5.1"

logger = logging.getLogger("jsonrpc")

# ===================================================================
# 1. CONSTANTS
# ===================================================================

JSONRPC_VERSION = "2.0"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

JSONRPCId = Union[str, int, float, None]
MethodHandler = Callable[..., Any]
Message = Union[str, bytes, bytearray, dict[str, Any], list[Any]]

_UNSET = object()
_current_context: ContextVar[Any] = ContextVar("jsonrpc_current_context", default=None)


# ===================================================================
# 2. CORE TYPES
# ===================================================================


@dataclass
class JSONRPCError:
    """A JSON-RPC 2.0 error object.

    Attributes:
        code: Numeric error code.
        message: Human-readable error message.
        data: Optional additional error data.
    """

    code: int = INTERNAL_ERROR
    message: str = "Internal error"
    data: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        d: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            d["data"] = self.data
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> JSONRPCError:
        """Deserialize from a dictionary."""
        return cls(
            code=raw["code"],
            message=raw["message"],
            data=raw.get("data"),
        )


@dataclass
class JSONRPCRequest:
    """A JSON-RPC 2.0 request object.

    ``id_present`` records whether the wire object contained an ``id`` member.
    It is ``None`` for requests constructed through the legacy API, in which
    case a non-``None`` id implies presence. This preserves the old constructor
    while allowing strict parsing to distinguish an absent id (a notification)
    from an explicit null id (a request that receives an id-null response).

    Attributes:
        method: The RPC method name.
        params: Method parameters, either an object or an array.
        id: Request identifier.
        jsonrpc: Protocol version (always ``"2.0"``).
        id_present: Whether the wire request contained an ``id`` member.
    """

    method: str = ""
    params: Any = None
    id: JSONRPCId = None
    jsonrpc: str = JSONRPC_VERSION
    id_present: bool | None = None

    @property
    def has_id(self) -> bool:
        """Whether this request has an id member, including an explicit null."""
        if self.id_present is not None:
            return self.id_present
        return self.id is not None

    @property
    def is_notification(self) -> bool:
        """Whether this request is a notification (no ``id`` member)."""
        return not self.has_id

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary, preserving an explicit null id."""
        d: dict[str, Any] = {"jsonrpc": self.jsonrpc, "method": self.method}
        if self.has_id:
            d["id"] = self.id
        if self.params is not None:
            d["params"] = self.params
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> JSONRPCRequest:
        """Deserialize leniently from a dictionary.

        Strict wire validation is provided by :func:`parse_request` and
        :func:`parse_message`; this method retains the original defaults for
        compatibility with existing users.
        """
        return cls(
            method=d.get("method", ""),
            params=d.get("params"),
            id=d.get("id"),
            jsonrpc=d.get("jsonrpc", JSONRPC_VERSION),
            id_present="id" in d,
        )


@dataclass
class JSONRPCResponse:
    """A JSON-RPC 2.0 response object.

    Exactly one of ``result`` or ``error`` should be set.

    Attributes:
        id: Matching request identifier.
        result: Successful result payload.
        error: Error details on failure.
        jsonrpc: Protocol version (always ``"2.0"``).
    """

    id: JSONRPCId = None
    result: Any = None
    error: JSONRPCError | None = None
    jsonrpc: str = JSONRPC_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
        d: dict[str, Any] = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error is not None:
            d["error"] = self.error.to_dict()
        else:
            d["result"] = self.result
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> JSONRPCResponse:
        """Deserialize from a dictionary."""
        error_raw = d.get("error")
        return cls(
            id=d.get("id"),
            result=d.get("result"),
            error=JSONRPCError.from_dict(error_raw) if error_raw else None,
            jsonrpc=d.get("jsonrpc", JSONRPC_VERSION),
        )

    @classmethod
    def success(cls, request_id: Any, result: Any) -> JSONRPCResponse:
        """Create a successful response."""
        return cls(id=request_id, result=result)

    @classmethod
    def from_error(cls, request_id: Any, error: Any) -> JSONRPCResponse:
        """Create an error response.

        Args:
            request_id: The id of the original request.
            error: A ``JSONRPCError`` dataclass, a ``JSONRPCException``
                (via its ``.error`` attribute), or any object with
                ``.code``, ``.rpc_message``, and ``.data`` attributes.

        Unexpected exception text is never used as a wire error message.
        """
        if isinstance(error, JSONRPCError):
            return cls(id=request_id, error=error)
        if isinstance(error, JSONRPCException):
            return cls(id=request_id, error=error.error)
        # Duck-typed protocol error (e.g. A2AError with code/rpc_message/data).
        message = getattr(error, "rpc_message", str(error))
        if isinstance(error, Exception) and not hasattr(error, "rpc_message"):
            message = "Internal error"
        return cls(
            id=request_id,
            error=JSONRPCError(
                code=getattr(error, "code", INTERNAL_ERROR),
                message=message,
                data=getattr(error, "data", None),
            ),
        )


AsyncDispatchResult = Union[JSONRPCResponse, AsyncIterator["JSONRPCResponse"], None]
MessageDispatchResult = Union[
    JSONRPCResponse,
    list[JSONRPCResponse],
    AsyncIterator[JSONRPCResponse],
    None,
]


# ===================================================================
# 3. EXCEPTIONS
# ===================================================================


class JSONRPCException(Exception):
    """Exception wrapper around a ``JSONRPCError`` data object.

    Attributes:
        error: The underlying ``JSONRPCError`` instance.
        request_id: The detected request id, when one is available.
    """

    def __init__(self, error: JSONRPCError, *, request_id: JSONRPCId = None) -> None:
        super().__init__(error.message)
        self.error = error
        self.request_id = request_id


class JSONRPCParseError(JSONRPCException):
    """Malformed JSON or invalid UTF-8 (JSON-RPC error ``-32700``)."""

    def __init__(self, message: str = "Parse error") -> None:
        super().__init__(JSONRPCError(code=PARSE_ERROR, message=message))


class JSONRPCInvalidRequest(JSONRPCException):
    """A valid JSON value with an invalid JSON-RPC envelope (``-32600``)."""

    def __init__(
        self, message: str = "Invalid Request", *, request_id: JSONRPCId = None
    ) -> None:
        super().__init__(
            JSONRPCError(code=INVALID_REQUEST, message=message),
            request_id=request_id,
        )


class JSONRPCInvalidParams(JSONRPCException):
    """Handler parameters could not be bound or were rejected (``-32602``)."""

    def __init__(self, message: str = "Invalid params") -> None:
        super().__init__(JSONRPCError(code=INVALID_PARAMS, message=message))


# ===================================================================
# 4. STRICT PARSING
# ===================================================================


def _reject_json_constant(value: str) -> None:
    """Reject NaN and infinities, which are not valid JSON values."""
    raise ValueError(value)


def _decode_message(message: Message) -> Any:
    """Decode JSON text, or return an already-decoded Python value."""
    if isinstance(message, (bytes, bytearray)):
        try:
            text = bytes(message).decode("utf-8")
        except UnicodeDecodeError:
            raise JSONRPCParseError() from None
    elif isinstance(message, str):
        text = message
    else:
        return message
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (ValueError, TypeError, RecursionError):
        raise JSONRPCParseError() from None


def _valid_id(value: Any) -> bool:
    """Return whether *value* is a JSON-RPC String, Number, or Null id."""
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return not isinstance(value, float) or math.isfinite(value)


def _detected_id(raw: Any) -> JSONRPCId:
    """Return a valid id from an invalid envelope, if one can be detected."""
    if isinstance(raw, dict) and "id" in raw and _valid_id(raw["id"]):
        return raw["id"]
    return None


def _parse_request(raw: Any) -> JSONRPCRequest:
    """Validate one decoded request envelope."""
    if not isinstance(raw, dict):
        raise JSONRPCInvalidRequest()
    request_id = _detected_id(raw)
    if raw.get("jsonrpc") != JSONRPC_VERSION:
        raise JSONRPCInvalidRequest(request_id=request_id)
    method = raw.get("method")
    if not isinstance(method, str):
        raise JSONRPCInvalidRequest(request_id=request_id)
    if "id" in raw and not _valid_id(raw["id"]):
        raise JSONRPCInvalidRequest()
    params = raw.get("params", _UNSET)
    if params is not _UNSET and not isinstance(params, (dict, list)):
        raise JSONRPCInvalidRequest(request_id=request_id)
    return JSONRPCRequest(
        method=method,
        params=None if params is _UNSET else params,
        id=raw.get("id"),
        id_present="id" in raw,
    )


def parse_request(message: Message) -> JSONRPCRequest:
    """Parse and strictly validate one JSON-RPC request.

    Args:
        message: JSON text, UTF-8 bytes, or an already-decoded object.

    Returns:
        The validated request. An absent id is marked as a notification;
        an explicit null id is marked as present.

    Raises:
        JSONRPCParseError: The JSON text is malformed.
        JSONRPCInvalidRequest: The decoded value is not a valid request.
    """
    payload = _decode_message(message)
    if isinstance(payload, list):
        raise JSONRPCInvalidRequest()
    return _parse_request(payload)


def parse_message(
    message: Message, *, allow_batches: bool = False
) -> JSONRPCRequest | list[JSONRPCRequest]:
    """Parse a JSON-RPC request or an explicitly enabled batch.

    Args:
        message: JSON text, UTF-8 bytes, or an already-decoded value.
        allow_batches: Permit a non-empty JSON array of requests. Batches are
            rejected by default.

    Returns:
        One request, or a list of requests when batches are enabled.

    Raises:
        JSONRPCParseError: The complete JSON text cannot be parsed.
        JSONRPCInvalidRequest: The envelope, batch, or a batch member is invalid.
    """
    payload = _decode_message(message)
    if not isinstance(payload, list):
        return _parse_request(payload)
    if not allow_batches or not payload:
        raise JSONRPCInvalidRequest()
    return [_parse_request(item) for item in payload]


def get_current_context() -> Any:
    """Return the context for the currently executing dispatch, if any.

    The value is stored in a :class:`contextvars.ContextVar`, so concurrent
    asyncio tasks do not overwrite one another's context.
    """
    return _current_context.get()


def _response_from_exception(exc: JSONRPCException) -> JSONRPCResponse:
    """Convert a parsing exception to its wire response."""
    return JSONRPCResponse.from_error(exc.request_id, exc)


# ===================================================================
# 5. ID GENERATION
# ===================================================================

_counter = itertools.count(1)


def next_id() -> int:
    """Return the next auto-incrementing request id (thread-safe)."""
    return next(_counter)


# ===================================================================
# 6. DISPATCHERS
# ===================================================================


class JSONRPCDispatcher:
    """Route JSON-RPC method calls to registered handler functions.

    This original synchronous API remains available. New code that needs
    strict wire parsing, async handlers, or task-local context should use
    :class:`AsyncJSONRPCDispatcher`.

    Example::

        dispatcher = JSONRPCDispatcher()

        @dispatcher.register("SendMessage")
        def handle_send(params):
            ...
            return result_dict
    """

    def __init__(self) -> None:
        self._handlers: dict[str, MethodHandler] = {}

    def register(self, method: str) -> Callable[[MethodHandler], MethodHandler]:
        """Decorate a handler for *method* and return it unmodified."""

        def decorator(fn: MethodHandler) -> MethodHandler:
            self._handlers[method] = fn
            return fn

        return decorator

    def dispatch(
        self, request: JSONRPCRequest
    ) -> Union[JSONRPCResponse, Iterator[JSONRPCResponse]]:
        """Dispatch a parsed request using the original synchronous API.

        The legacy dispatcher returns a response object even when *request*
        has no id, preserving its existing calling convention. Strict wire
        users should use :class:`AsyncJSONRPCDispatcher`, which suppresses all
        notification responses as required by JSON-RPC 2.0.

        Unexpected exceptions map to ``-32603`` with a generic message;
        exception text is logged locally but never sent to the peer.
        """
        handler = self._handlers.get(request.method)
        if handler is None:
            return JSONRPCResponse(
                id=request.id,
                error=JSONRPCError(
                    code=METHOD_NOT_FOUND,
                    message=f"Method not found: {request.method}",
                ),
            )
        try:
            params = {} if request.params is None else request.params
            result = handler(params)
            if hasattr(result, "__next__"):
                return self._stream_wrap(request.id, result)
            return JSONRPCResponse.success(request.id, result)
        except JSONRPCException as exc:
            return JSONRPCResponse.from_error(request.id, exc)
        except Exception:
            logger.exception("Unhandled error in handler %s", request.method)
            return JSONRPCResponse(
                id=request.id,
                error=JSONRPCError(code=INTERNAL_ERROR, message="Internal error"),
            )

    @staticmethod
    def _stream_wrap(request_id: Any, gen: Iterator[Any]) -> Iterator[JSONRPCResponse]:
        """Wrap a generator so each yielded value becomes a response."""
        try:
            for item in gen:
                yield JSONRPCResponse.success(request_id, item)
        except JSONRPCException as exc:
            yield JSONRPCResponse.from_error(request_id, exc)
        except Exception:
            logger.exception("Unhandled error in streaming handler")
            yield JSONRPCResponse(
                id=request_id,
                error=JSONRPCError(code=INTERNAL_ERROR, message="Internal error"),
            )


def _bind_handler(
    handler: MethodHandler,
    request: JSONRPCRequest,
    context: Any,
    force_context: bool,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Bind the conventional params argument and an optional context argument.

    A sole parameter named ``context`` still receives params without
    ``pass_context``, matching the synchronous dispatcher. With
    ``pass_context=True``, a sole ``context``/``ctx`` parameter receives the
    context instead. The existing ``(params, context)`` and keyword-only forms
    are preserved, and ``**kwargs`` receives ``context`` when the positional
    form cannot bind.
    """
    params = {} if request.params is None else request.params
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        args = (params, context) if force_context else (params,)
        return args, {}

    parameters = list(signature.parameters.values())
    if force_context and len(parameters) == 1:
        parameter = parameters[0]
        if parameter.name in ("context", "ctx") and parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
                args, kwargs = (), {parameter.name: context}
            else:
                args, kwargs = (context,), {}
            try:
                signature.bind(*args, **kwargs)
            except TypeError:
                raise JSONRPCInvalidParams() from None
            return args, kwargs

    try:
        bound = signature.bind(params)
    except TypeError:
        bound = None
    context_name = next(
        (name for name in ("context", "ctx") if name in signature.parameters),
        None,
    )
    if not force_context and (
        context_name is None or (bound is not None and context_name in bound.arguments)
    ):
        try:
            signature.bind(params)
        except TypeError:
            raise JSONRPCInvalidParams() from None
        return (params,), {}

    args = (params,)
    kwargs: dict[str, Any] = {}
    parameter = signature.parameters.get(context_name) if context_name else None
    if context_name is not None and parameter is not None:
        if parameter.kind in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.VAR_KEYWORD,
        ):
            kwargs[context_name] = context
        else:
            args = (params, context)
    else:
        args = (params, context)
    try:
        signature.bind(*args, **kwargs)
    except TypeError:
        if (
            force_context
            and context_name is None
            and any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in parameters
            )
        ):
            kwargs = {"context": context}
            try:
                signature.bind(params, **kwargs)
            except TypeError:
                raise JSONRPCInvalidParams() from None
            return (params,), kwargs
        raise JSONRPCInvalidParams() from None
    return args, kwargs


def _next_sync_item(iterator: Iterator[Any], lock: threading.Lock) -> tuple[bool, Any]:
    """Read one item while excluding concurrent iterator cleanup."""
    with lock:
        try:
            return True, next(iterator)
        except StopIteration:
            return False, None


def _is_stream(value: Any) -> bool:
    """Return whether a handler result is a sync or async iterator."""
    return hasattr(value, "__aiter__") or hasattr(value, "__next__")


_SYNC_STREAM_CLEANUP_TIMEOUT = 0.1


class _SyncStreamCoordinator:
    """Serialize one synchronous iterator's reads and eventual cleanup."""

    def __init__(self, iterator: Iterator[Any]) -> None:
        self._iterator = iterator
        self._lock = threading.Lock()
        self._active: asyncio.Task[tuple[bool, Any]] | None = None
        self._cleanup: asyncio.Task[None] | None = None

    async def next(self, context: Any) -> tuple[bool, Any]:
        """Read off-loop without cancelling the underlying worker on timeout."""
        token = _current_context.set(context)
        try:
            run_in_context = copy_context().run
            thread_call = cast(
                "Callable[[], tuple[bool, Any]]",
                lambda: run_in_context(_next_sync_item, self._iterator, self._lock),
            )
            task = asyncio.create_task(asyncio.to_thread(thread_call))
            task.add_done_callback(self._consume_task_exception)
            self._active = task
            try:
                return await asyncio.shield(task)
            finally:
                if task.done():
                    self._active = None
                    if not task.cancelled():
                        task.exception()
        finally:
            _current_context.reset(token)

    async def close(self, context: Any) -> None:
        """Close after an active read, detaching cleanup after a bounded wait."""
        if self._cleanup is None:
            active = self._active
            if active is not None and active.done():
                self._active = None
                if not active.cancelled():
                    active.exception()
            self._cleanup = asyncio.create_task(self._close_after(active, context))
            self._cleanup.add_done_callback(self._cleanup_done)
        try:
            await asyncio.wait_for(
                asyncio.shield(self._cleanup), _SYNC_STREAM_CLEANUP_TIMEOUT
            )
        except asyncio.TimeoutError:
            # Shielded cleanup retains the iterator and finishes after I/O.
            pass

    async def _close_after(
        self, active: asyncio.Task[tuple[bool, Any]] | None, context: Any
    ) -> None:
        """Consume a late read result before closing its iterator."""
        try:
            if active is not None:
                try:
                    await asyncio.shield(active)
                except asyncio.CancelledError:
                    if not active.cancelled() and not active.done():
                        raise
                except Exception:
                    # The cancelled reader cannot receive this exception anymore.
                    pass
            await self._close(context)
        finally:
            if self._active is active:
                self._active = None

    async def _close(self, context: Any) -> None:
        """Run synchronous close off-loop with the handler context."""
        token = _current_context.set(context)
        try:
            close = getattr(self._iterator, "close", None)
            if close is not None:
                run_in_context = copy_context().run
                await asyncio.to_thread(run_in_context, self._close_locked, close)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error closing JSON-RPC stream")
        finally:
            _current_context.reset(token)

    def _close_locked(self, close: Callable[[], Any]) -> None:
        """Exclude close from any worker whose task was independently cancelled."""
        with self._lock:
            close()

    @staticmethod
    def _consume_task_exception(task: asyncio.Future[Any]) -> None:
        """Retrieve a late worker exception after its reader was cancelled."""
        if not task.cancelled():
            task.exception()

    def _cleanup_done(self, task: asyncio.Task[None]) -> None:
        """Release the detached task reference and retrieve any late exception."""
        if self._cleanup is task:
            self._cleanup = None
        self._consume_task_exception(task)


class AsyncJSONRPCDispatcher:
    """Dispatch sync or async handlers with strict messages and local context.

    Handlers receive ``params`` as one argument, matching the synchronous
    dispatcher. A handler may declare a second ``context``/``ctx`` argument, or use
    ``register(..., pass_context=True)``. :func:`get_current_context` returns
    the same value from inside the handler.

    Args:
        allow_batches: Accept batches in :meth:`dispatch_message`.
        context_factory: Optional callable called with each request to create
            an isolated context value when no explicit context is supplied.

    Streaming handlers return an async iterator (or a synchronous generator).
    ``await dispatch(request)`` then returns an async iterator of responses.
    Closing that iterator closes the handler iterator, including on cancellation.
    """

    def __init__(
        self,
        *,
        allow_batches: bool = False,
        context_factory: Callable[[JSONRPCRequest], Any] | None = None,
    ) -> None:
        self._handlers: dict[str, MethodHandler] = {}
        self.allow_batches = allow_batches
        self._context_factory = context_factory
        self._pass_context: dict[str, bool] = {}

    def register(
        self, method: str, *, pass_context: bool = False
    ) -> Callable[[MethodHandler], MethodHandler]:
        """Register a handler, optionally injecting the request context.

        Forced context supports the existing ``(params, context)`` form, a sole
        ``context``/``ctx`` parameter, keyword-only context, and ``**kwargs``
        when the positional form cannot bind.
        """

        def decorator(fn: MethodHandler) -> MethodHandler:
            self._handlers[method] = fn
            self._pass_context[method] = pass_context
            return fn

        return decorator

    @property
    def current_context(self) -> Any:
        """Return the context active in the current handler, if any."""
        return get_current_context()

    def _resolve_context(self, request: JSONRPCRequest, context: Any) -> Any:
        if context is not _UNSET:
            return context
        if self._context_factory is not None:
            return self._context_factory(request)
        return None

    async def _execute_handler(
        self, handler: MethodHandler, request: JSONRPCRequest, context: Any
    ) -> Any:
        """Execute a handler with context set only for its own execution."""
        token = _current_context.set(context)
        try:
            args, kwargs = _bind_handler(
                handler,
                request,
                context,
                self._pass_context.get(request.method, False),
            )
            if inspect.iscoroutinefunction(handler):
                return await handler(*args, **kwargs)
            if inspect.isasyncgenfunction(handler):
                return handler(*args, **kwargs)
            result = await asyncio.to_thread(
                copy_context().run, handler, *args, **kwargs
            )
            if inspect.isawaitable(result):
                return await result
            return result
        finally:
            _current_context.reset(token)

    def _exception_response(
        self, request: JSONRPCRequest, exc: Exception
    ) -> JSONRPCResponse:
        """Map an exception to a safe response for *request*."""
        if isinstance(exc, JSONRPCException):
            return JSONRPCResponse.from_error(request.id, exc)
        logger.exception("Unhandled error in handler %s", request.method)
        return JSONRPCResponse(
            id=request.id,
            error=JSONRPCError(code=INTERNAL_ERROR, message="Internal error"),
        )

    async def dispatch(
        self, request: JSONRPCRequest, *, context: Any = _UNSET
    ) -> AsyncDispatchResult:
        """Dispatch one validated request.

        Returns:
            A response, an async response iterator for a streaming handler, or
            ``None`` for every notification, including failed notifications.

        Raises:
            asyncio.CancelledError: Cancellation is propagated after cleanup.
        """
        try:
            handler = self._handlers.get(request.method)
            if handler is None:
                if request.is_notification:
                    return None
                return JSONRPCResponse(
                    id=request.id,
                    error=JSONRPCError(
                        code=METHOD_NOT_FOUND, message="Method not found"
                    ),
                )
            context_value = self._resolve_context(request, context)
            result = await self._execute_handler(handler, request, context_value)
            if _is_stream(result):
                stream = self._stream_responses(request, result, context_value)
                if request.is_notification:
                    await self._consume_stream(stream)
                    return None
                return stream
            if request.is_notification:
                return None
            return JSONRPCResponse.success(request.id, result)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            response = self._exception_response(request, exc)
            return None if request.is_notification else response

    @staticmethod
    async def _next_stream_item(iterator: Any, context: Any) -> tuple[bool, Any]:
        """Read one async item with handler context set and always reset it."""
        token = _current_context.set(context)
        try:
            return True, await iterator.__anext__()
        except StopAsyncIteration:
            return False, None
        finally:
            _current_context.reset(token)

    @staticmethod
    async def _close_stream(stream: Any, context: Any) -> None:
        """Close an async handler iterator and restore the caller's context."""
        token = _current_context.set(context)
        try:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error closing JSON-RPC stream")
        finally:
            _current_context.reset(token)

    async def _stream_responses(
        self, request: JSONRPCRequest, stream: Any, context: Any
    ) -> AsyncIterator[JSONRPCResponse]:
        """Convert handler items to responses and guarantee iterator cleanup."""
        iterator = stream.__aiter__() if hasattr(stream, "__aiter__") else stream
        sync_stream = (
            None if hasattr(iterator, "__anext__") else _SyncStreamCoordinator(iterator)
        )
        try:
            while True:
                try:
                    if sync_stream is None:
                        has_item, item = await self._next_stream_item(iterator, context)
                    else:
                        has_item, item = await sync_stream.next(context)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    yield self._exception_response(request, exc)
                    break
                if not has_item:
                    break
                yield JSONRPCResponse.success(request.id, item)
        finally:
            if sync_stream is None:
                await self._close_stream(iterator, context)
            else:
                await sync_stream.close(context)

    @staticmethod
    async def _consume_stream(stream: AsyncIterator[JSONRPCResponse]) -> None:
        """Run a notification stream to completion without emitting responses."""
        try:
            async for _ in stream:
                pass
        finally:
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()

    async def dispatch_stream(
        self, request: JSONRPCRequest, *, context: Any = _UNSET
    ) -> AsyncIterator[JSONRPCResponse]:
        """Yield responses for either a regular or streaming request."""
        result = await self.dispatch(request, context=context)
        if result is None:
            return
        if isinstance(result, JSONRPCResponse):
            yield result
            return
        try:
            async for response in result:
                yield response
        finally:
            aclose = getattr(result, "aclose", None)
            if aclose is not None:
                await aclose()

    def stream(
        self, request: JSONRPCRequest, *, context: Any = _UNSET
    ) -> AsyncIterator[JSONRPCResponse]:
        """Return an async response iterator without awaiting dispatch first."""
        return self.dispatch_stream(request, context=context)

    async def _dispatch_batch(
        self, payload: list[Any], context: Any
    ) -> list[JSONRPCResponse] | None:
        """Dispatch batch members independently and omit notifications."""
        responses: list[JSONRPCResponse] = []
        for raw in payload:
            try:
                request = _parse_request(raw)
            except JSONRPCException as exc:
                responses.append(_response_from_exception(exc))
                continue
            result = await self.dispatch(request, context=context)
            if result is None:
                continue
            if isinstance(result, JSONRPCResponse):
                responses.append(result)
            else:
                async for response in result:
                    responses.append(response)
        return responses or None

    async def dispatch_message(
        self, message: Message, *, context: Any = _UNSET
    ) -> MessageDispatchResult:
        """Parse and dispatch a wire message, returning safe error responses.

        Malformed JSON produces one ``-32700`` response. Invalid envelopes
        produce ``-32600``. In an enabled batch, invalid members receive their
        own error responses and valid notifications are omitted. Streaming
        members of a batch are collected into the batch response list.
        """
        try:
            payload = _decode_message(message)
        except JSONRPCException as exc:
            return _response_from_exception(exc)
        if isinstance(payload, list):
            if not self.allow_batches or not payload:
                return _response_from_exception(JSONRPCInvalidRequest())
            return await self._dispatch_batch(payload, context)
        try:
            request = _parse_request(payload)
        except JSONRPCException as exc:
            return _response_from_exception(exc)
        return await self.dispatch(request, context=context)


# ===================================================================
# 7. ASYNC TRANSPORT
# ===================================================================


class JSONRPCTransport:
    """Async JSON-RPC 2.0 transport over newline-delimited JSON streams.

    Each message is a single JSON object terminated by ``\n``.
    Messages must not contain embedded newlines.

    Attributes:
        reader: Async stream to read incoming messages from.
        writer: Async stream to write outgoing messages to.
    """

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self.reader = reader
        self.writer = writer
        self._closed = False

    async def read_message(self) -> dict[str, Any] | None:
        """Read the next JSON-RPC message.

        Returns:
            Parsed JSON object, or ``None`` on EOF.
        """
        while True:
            line = await self.reader.readline()
            if not line:
                return None
            text = line.decode("utf-8").strip()
            if not text:
                continue
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                logger.warning("Ignoring malformed JSON line: %s", text[:120])

    async def write_message(self, msg: dict[str, Any]) -> None:
        """Write a JSON-RPC message followed by a newline.

        Args:
            msg: JSON-serializable dictionary to send.

        Raises:
            ValueError: If *msg* carries a non-finite float. ``NaN`` and
                ``Infinity`` are not valid JSON, so the peer could not parse
                the message; nothing is written in that case.
        """
        raw = json.dumps(
            msg, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        self.writer.write((raw + "\n").encode("utf-8"))
        await self.writer.drain()

    async def send_request(
        self,
        method: str,
        params: Any = None,
        req_id: Union[int, str, None] = None,
    ) -> dict[str, Any]:
        """Build and send a JSON-RPC request.

        Args:
            method: The RPC method name.
            params: Parameters for the method.
            req_id: Optional explicit request id.

        Returns:
            The message dictionary that was sent.
        """
        msg: dict[str, Any] = {
            "jsonrpc": JSONRPC_VERSION,
            "id": req_id if req_id is not None else next_id(),
            "method": method,
        }
        if params is not None:
            msg["params"] = params
        await self.write_message(msg)
        return msg

    async def send_notification(self, method: str, params: Any = None) -> None:
        """Build and send a JSON-RPC notification (no ``id``).

        Args:
            method: The RPC method name.
            params: Parameters for the notification.
        """
        msg: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "method": method}
        if params is not None:
            msg["params"] = params
        await self.write_message(msg)

    async def send_result(self, req_id: Union[int, str], result: Any) -> None:
        """Send a JSON-RPC success response.

        Args:
            req_id: The id of the original request.
            result: The result payload.
        """
        await self.write_message(
            {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result}
        )

    async def send_error(
        self, req_id: Union[int, str, None], error: JSONRPCError
    ) -> None:
        """Send a JSON-RPC error response.

        Args:
            req_id: The id of the original request (may be ``None``).
            error: The error object.
        """
        await self.write_message(
            {"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": error.to_dict()}
        )

    async def close(self) -> None:
        """Close the writer stream."""
        if not self._closed:
            self._closed = True
            self.writer.close()

    @property
    def is_closed(self) -> bool:
        """Whether the writer has been closed."""
        return self._closed
