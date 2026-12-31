# /// zerodep
# version = "0.5.1"
# deps = ["jsonrpc", "httpclient", "sse"]
# tier = "subsystem"
# category = "protocol"
# note = "Install/update via `zerodep add mcp`"
# ///

"""MCP (Model Context Protocol) client -- Zero-dependency Python implementation.

Part of zerodep: https://github.com/Oaklight/zerodep
Copyright (c) 2026 Peng Ding. MIT License.

A pure-stdlib MCP client for the Streamable HTTP and stdio transports, built
on the sibling ``jsonrpc``, ``httpclient`` and ``sse`` modules.  It covers the
client side: protocol types, the Streamable HTTP transport with a first-class
legacy HTTP+SSE option, the stdio transport, lifecycle negotiation, tools,
resources, prompts and completion.

Release 0.2 adds multi round-trip requests (MRTR), ``x-mcp-header`` tool
parameter headers, ``subscriptions/listen`` streams, per-result server info,
per-request log levels and explicit cache hints.  Release 0.3 adds resources,
resource templates, prompts and completion.  Release 0.4 adds the stdio
transport (newline-delimited JSON over a child process) and a first-class
legacy HTTP+SSE client with bounded ``Last-Event-ID`` reconnection.

The client speaks the modern stateless protocol (``2026-07-28``) by default:
each request carries protocol version, client info and capabilities in
``_meta``, and ``server/discover`` replaces the ``initialize`` handshake.
Servers that predate the modern protocol are handled through the
``initialize`` handshake and, when required, the deprecated HTTP+SSE
transport.  stdio is a session-oriented transport: like the official SDK, the
client sends ``initialize`` directly and never probes ``server/discover``.

Protocol reference:
    https://modelcontextprotocol.io/specification/2026-07-28

Requires:
    Python >= 3.10, no external packages.

Sections:
    1. Constants          - protocol versions and limits
    2. Redaction          - URL and header redaction helpers
    3. Types              - tolerant dataclass models for MCP messages
    4. Errors             - transport, HTTP, protocol and JSON-RPC errors
    5. SSE Reader         - bounded event reader over an HTTP stream
    6. Transports         - stdio, Streamable HTTP and legacy HTTP+SSE
    7. MCP Client         - lifecycle, tools, resources, prompts and completion
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import importlib.util
import inspect
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import unquote, urljoin, urlparse, urlunparse

__version__ = "0.5.1"

logger = logging.getLogger("mcp")


def _preload_sibling(name: str) -> None:
    """Make sibling module *name* importable without touching ``sys.path``.

    Does nothing when *name* is already imported or importable.  Otherwise
    it loads the package-relative, flat or nested copy next to this file and
    registers it in ``sys.modules``.  A missing sibling is left to the caller's
    import statement, which also lets bundles rewrite that statement.
    """
    if name in sys.modules:
        return
    if __package__:
        try:
            module = importlib.import_module(f"{__package__}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"{__package__}.{name}":
                raise
        else:
            sys.modules[name] = module
            return
    try:
        found = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        found = None
    if found is not None and found.origin is not None:
        return
    base = os.path.dirname(os.path.abspath(__file__))
    for path in (
        os.path.join(base, f"{name}.py"),
        os.path.normpath(os.path.join(base, "..", name, f"{name}.py")),
    ):
        if not os.path.isfile(path):
            continue
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return


for _dependency in ("jsonrpc", "httpclient", "sse"):
    _preload_sibling(_dependency)

from httpclient import (  # noqa: E402
    AsyncClient,
    HttpClientError,
    HttpConnectionError,
    HttpTimeoutError,
    ResponseTooLargeError,
    StreamingResponse,
    TooManyRedirects,
)
from jsonrpc import (  # noqa: E402
    JSONRPCError,
    JSONRPCRequest,
    next_id,
)
from sse import SSEEvent, _SSEParser  # noqa: E402

__all__ = [
    # constants
    "LATEST_PROTOCOL_VERSION",
    "MODERN_PROTOCOL_VERSIONS",
    "HANDSHAKE_PROTOCOL_VERSIONS",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "LEGACY_PROTOCOL_VERSION",
    "PROTOCOL_VERSION_META_KEY",
    "CLIENT_INFO_META_KEY",
    "CLIENT_CAPABILITIES_META_KEY",
    "SERVER_INFO_META_KEY",
    "UNSUPPORTED_PROTOCOL_VERSION",
    "MISSING_REQUIRED_CLIENT_CAPABILITY",
    "HEADER_MISMATCH",
    "DEFAULT_TIMEOUT",
    "DEFAULT_IO_TIMEOUT",
    "DEFAULT_MAX_RESPONSE_SIZE",
    "DEFAULT_MAX_PAGINATION_ROUNDS",
    "DEFAULT_MAX_INPUT_ROUNDS",
    "LOG_LEVELS",
    "LOG_LEVEL_META_KEY",
    "SUBSCRIPTION_ID_META_KEY",
    # redaction
    "redact_url",
    "redact_headers",
    # types
    "Implementation",
    "ClientCapabilities",
    "ServerCapabilities",
    "Tool",
    "MCPTool",
    "ContentBlock",
    "CallToolResult",
    "InputRequiredResult",
    "InitializeResult",
    "DiscoverResult",
    "ListToolsResult",
    "Resource",
    "ResourceTemplate",
    "ResourceContents",
    "ListResourcesResult",
    "ListResourceTemplatesResult",
    "ReadResourceResult",
    "Prompt",
    "PromptArgument",
    "PromptMessage",
    "ListPromptsResult",
    "GetPromptResult",
    "Completion",
    "CompletionArgument",
    "CompletionContext",
    "CompleteResult",
    "SubscriptionAcknowledgment",
    "CacheHint",
    # errors
    "MCPError",
    "MCPTransportError",
    "MCPStreamError",
    "MCPTimeoutError",
    "MCPHTTPError",
    "MCPSessionExpired",
    "MCPProtocolError",
    "MCPUnsupportedVersionError",
    "MCPCapabilityError",
    "MCPInputRequiredError",
    "MCPSubscriptionError",
    "MCPJSONRPCError",
    "MCPResponseTooLargeError",
    # transport/client
    "StdioTransport",
    "StreamableHTTPTransport",
    "Subscription",
    "MCPClient",
]


# ===================================================================
# 1. CONSTANTS
# ===================================================================

LATEST_PROTOCOL_VERSION = "2026-07-28"

#: Modern revisions carry protocol version, client identity and client
#: capabilities in each request's ``_meta`` field.  They have no session and
#: no ``initialize`` handshake.
MODERN_PROTOCOL_VERSIONS = ("2026-07-28",)

#: Earlier revisions establish a session with ``initialize`` and
#: ``notifications/initialized``.
HANDSHAKE_PROTOCOL_VERSIONS = (
    "2025-11-25",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)

#: Protocol revisions this client can speak.  The list is ordered newest
#: first.
SUPPORTED_PROTOCOL_VERSIONS = (
    *MODERN_PROTOCOL_VERSIONS,
    *HANDSHAKE_PROTOCOL_VERSIONS,
)

LEGACY_PROTOCOL_VERSION = "2024-11-05"

PROTOCOL_VERSION_META_KEY = "io.modelcontextprotocol/protocolVersion"
CLIENT_INFO_META_KEY = "io.modelcontextprotocol/clientInfo"
CLIENT_CAPABILITIES_META_KEY = "io.modelcontextprotocol/clientCapabilities"
SERVER_INFO_META_KEY = "io.modelcontextprotocol/serverInfo"

UNSUPPORTED_PROTOCOL_VERSION = -32022
MISSING_REQUIRED_CLIENT_CAPABILITY = -32021
HEADER_MISMATCH = -32020
_MODERN_ERROR_CODES = frozenset(
    {
        UNSUPPORTED_PROTOCOL_VERSION,
        MISSING_REQUIRED_CLIENT_CAPABILITY,
        HEADER_MISMATCH,
    }
)

DEFAULT_TIMEOUT = 30.0
DEFAULT_IO_TIMEOUT = 30.0
DEFAULT_MAX_RESPONSE_SIZE = 16 * 1024 * 1024
DEFAULT_MAX_PAGINATION_ROUNDS = 1000

#: Maximum MRTR retries after the first request (``N`` retries, ``N + 1``
#: requests).  Matches the official SDK default.
DEFAULT_MAX_INPUT_ROUNDS = 10

#: Backoff for an ``input_required`` result that carries only ``requestState``.
_STATE_ONLY_BACKOFF_INITIAL_SECONDS = 0.05
_STATE_ONLY_BACKOFF_CAP_SECONDS = 0.25

#: Values accepted by the deprecated logging request metadata field.
LOG_LEVELS = (
    "debug",
    "info",
    "notice",
    "warning",
    "error",
    "critical",
    "alert",
    "emergency",
)
LOG_LEVEL_META_KEY = "io.modelcontextprotocol/logLevel"
SUBSCRIPTION_ID_META_KEY = "io.modelcontextprotocol/subscriptionId"

# _reply_for_server_request answers every server-initiated request with
# -32601 except ping, so advertising any of these leaves the server
# waiting on a method MCPClient will never actually serve.
# experimental/extensions/extra are excluded: unlike these four, they
# are open-ended namespaces this client cannot know in advance require
# a server callback.
_UNSERVED_CAPABILITIES = frozenset({"roots", "sampling", "elicitation", "tasks"})

_JSON_CONTENT_TYPE = "application/json"
_SSE_CONTENT_TYPE = "text/event-stream"

#: Substrings that mark a header as credential-bearing.  Matching is
#: case-insensitive on the header name.
_SENSITIVE_HEADER_MARKERS = (
    "authorization",
    "proxy-authorization",
    "cookie",
    "token",
    "secret",
    "password",
    "api-key",
    "apikey",
)

_DEFAULT_PORTS = {"http": 80, "https": 443}

#: Environment variables a spawned stdio server inherits by default.  Values
#: that look like shell functions are skipped, as in the official SDK.
_STDIO_INHERITED_ENV_VARS = (
    (
        "APPDATA",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "USERNAME",
        "USERPROFILE",
    )
    if sys.platform == "win32"
    else ("HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER")
)

#: Seconds a stdio server gets to exit after its stdin is closed.
DEFAULT_STDIO_TERMINATION_TIMEOUT = 2.0

#: Seconds between ``terminate()`` and ``kill()`` for a stdio server.
DEFAULT_STDIO_KILL_TIMEOUT = 2.0

#: Extensions Windows appends to a bare command name.  ``CreateProcess`` does
#: not apply ``PATHEXT``, so ``npx`` and ``uvx`` fail unless the ``.cmd``
#: sibling is resolved first.
_WINDOWS_SCRIPT_EXTENSIONS = (".cmd", ".bat", ".exe", ".ps1")


def _windows_executable(command: str) -> str:
    """Resolve *command* to a full path using the Windows script extensions.

    ``CreateProcess`` searches ``PATH`` but ignores ``PATHEXT``, so launching
    ``npx`` raises ``FileNotFoundError`` even though a shell finds
    ``npx.cmd``.  The bare name wins, then the common script extensions, and
    an unresolvable name is returned unchanged so the caller still reports it.

    Args:
        command: Command name or path passed to the stdio transport.

    Returns:
        The resolved path when one exists, else *command*.
    """
    try:
        for candidate in (
            command,
            *(command + extension for extension in _WINDOWS_SCRIPT_EXTENSIONS),
        ):
            found = shutil.which(candidate)
            if found:
                return found
    except OSError:
        pass
    return command


#: ``JOBOBJECT_EXTENDED_LIMIT_INFORMATION`` and its ``LimitFlags`` bit.
_WINDOWS_JOB_EXTENDED_LIMITS = 9
_WINDOWS_JOB_KILL_ON_CLOSE = 0x00002000
_WINDOWS_PROCESS_SET_QUOTA = 0x0100
_WINDOWS_PROCESS_TERMINATE = 0x0001


class _WindowsJob:
    """Kill-on-close Job Object that owns a stdio child's process tree.

    Windows has no process-group kill.  ``taskkill /T`` walks live parents, so
    a grandchild survives once its parent exits.  A Job Object fixes that:
    children inherit membership and ``KILL_ON_JOB_CLOSE`` reaps every member
    when the handle closes.  Built with ``ctypes`` so the module stays
    stdlib-only; the official SDK makes the same calls through ``pywin32``.

    The handle must be closed by the owner.  Creating the object is cheap and
    never touches the child; assignment is best effort and a failure falls
    back to ``taskkill``.
    """

    __slots__ = ("_ctypes", "_handle", "_kernel32", "_last_error")

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class _BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
                ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class _ExtendedLimits(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimits),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
        last_error = getattr(ctypes, "get_last_error", lambda: 0)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
        kernel32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        )
        kernel32.AssignProcessToJobObject.argtypes = (
            wintypes.HANDLE,
            wintypes.HANDLE,
        )
        kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.OpenProcess.argtypes = (
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        )
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(last_error(), "CreateJobObjectW failed")
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _WINDOWS_JOB_KILL_ON_CLOSE
        configured = kernel32.SetInformationJobObject(
            handle,
            _WINDOWS_JOB_EXTENDED_LIMITS,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        )
        if not configured:
            error = last_error()
            kernel32.CloseHandle(handle)
            raise OSError(error, "SetInformationJobObject failed")
        self._ctypes = ctypes
        self._handle: Any = handle
        self._kernel32 = kernel32
        self._last_error = last_error

    def assign(self, pid: int) -> None:
        """Add *pid* to the job so its future descendants inherit membership."""
        kernel32 = self._kernel32
        process = kernel32.OpenProcess(
            _WINDOWS_PROCESS_SET_QUOTA | _WINDOWS_PROCESS_TERMINATE, False, pid
        )
        if not process:
            raise OSError(self._last_error(), "OpenProcess failed")
        try:
            assigned = kernel32.AssignProcessToJobObject(self._handle, process)
            if not assigned:
                raise OSError(self._last_error(), "AssignProcessToJobObject failed")
        finally:
            kernel32.CloseHandle(process)

    def terminate(self) -> None:
        """Kill every process in the job, then close the handle."""
        if self._handle is None:
            return
        kernel32 = self._kernel32
        try:
            kernel32.TerminateJobObject(self._handle, 1)
        finally:
            kernel32.CloseHandle(self._handle)
            self._handle = None


def _start_windows_job(pid: int) -> _WindowsJob | None:
    """Assign *pid* to a kill-on-close job, or return ``None`` if unavailable."""
    if sys.platform != "win32":
        return None
    job: _WindowsJob | None = None
    try:
        job = _WindowsJob()
        job.assign(pid)
    except OSError:
        if job is not None:
            job.terminate()
        return None
    return job


# ===================================================================
# 2. REDACTION
# ===================================================================


def redact_url(url: str) -> str:
    """Return *url* without userinfo.

    A URL such as ``https://user:secret@example.com/mcp`` becomes
    ``https://example.com/mcp``.  The function never raises for a malformed
    URL; it falls back to a conservative string split.

    Args:
        url: URL to redact.

    Returns:
        The URL with any username and password removed.
    """
    try:
        parsed = urlparse(url)
        if parsed.username is None and parsed.password is None:
            return url
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
        return urlunparse(parsed._replace(netloc=host))
    except (ValueError, AttributeError):
        if "@" in url:
            scheme, _, rest = url.partition("://")
            if rest:
                return f"{scheme}://{rest.rsplit('@', 1)[-1]}"
        return url


def _is_sensitive_header(name: str) -> bool:
    """Return whether a header name looks credential-bearing."""
    lowered = name.lower()
    return any(marker in lowered for marker in _SENSITIVE_HEADER_MARKERS)


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of *headers* with sensitive values replaced.

    Header names are kept so that diagnostics remain useful.  Values of
    ``Authorization``, ``Cookie``, ``X-Api-Key`` and similar headers become
    ``"<redacted>"``.

    Args:
        headers: Headers to redact.

    Returns:
        A new dictionary with sensitive values masked.
    """
    return {
        name: "<redacted>" if _is_sensitive_header(name) else value
        for name, value in headers.items()
    }


def _scrub_text(text: str, secrets: list[str]) -> str:
    """Replace every occurrence of *secrets* in *text* with ``<redacted>``."""
    result = text
    for secret in secrets:
        if secret and secret in result:
            result = result.replace(secret, "<redacted>")
    return result


_HEADER_SAFE = re.compile(r"^[\x20-\x7E]*$")
_B64_SENTINEL = re.compile(r"^=\?base64\?(?P<payload>.*)\?=$")


def _encode_header_value(value: str) -> str:
    """Encode a header value with the MCP Base64 sentinel when needed.

    Printable ASCII without edge whitespace passes through unchanged.
    Control characters, non-ASCII text, edge whitespace, or a value that
    already looks like the sentinel are wrapped as ``=?base64?...?=`` so the
    receiver can recover the exact UTF-8 bytes.

    Args:
        value: Header value to encode.

    Returns:
        The value verbatim, or a Base64 sentinel wrapper.
    """
    if (
        _HEADER_SAFE.fullmatch(value)
        and value == value.strip()
        and not _B64_SENTINEL.fullmatch(value)
    ):
        return value
    payload = base64.b64encode(value.encode("utf-8")).decode("ascii")
    return f"=?base64?{payload}?="


_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_PRIMITIVE_HEADER_TYPES = frozenset({"string", "integer", "boolean"})

_SUBSCHEMA_SINGLE = frozenset(
    {
        "additionalProperties",
        "contains",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SUBSCHEMA_LIST = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SUBSCHEMA_MAP = frozenset(
    {"$defs", "definitions", "dependentSchemas", "patternProperties"}
)


def _walk_schema_positions(
    root: Any,
) -> list[tuple[tuple[str, ...] | None, Mapping[str, Any]]]:
    """Return every schema position reachable from *root*.

    The path is the chain of ``properties`` keys from the root, or ``None``
    once another JSON Schema applicator has been crossed.  An explicit stack
    keeps the walk total on pathologically deep schemas.  Instance-data
    keywords such as ``examples`` are not entered, so data that happens to
    contain an ``x-mcp-header`` key is not treated as an annotation.
    """
    found: list[tuple[tuple[str, ...] | None, Mapping[str, Any]]] = []
    stack: list[tuple[tuple[str, ...] | None, Any]] = [((), root)]
    while stack:
        path, node = stack.pop()
        if not isinstance(node, Mapping):
            continue
        found.append((path, node))
        for keyword, value in node.items():
            if keyword == "properties" and isinstance(value, Mapping):
                for name, child in value.items():
                    if not isinstance(name, str):
                        continue
                    child_path = (*path, name) if path is not None else None
                    stack.append((child_path, child))
            elif keyword in _SUBSCHEMA_SINGLE:
                stack.append((None, value))
            elif keyword in _SUBSCHEMA_LIST and isinstance(value, list):
                stack.extend((None, child) for child in value)
            elif keyword in _SUBSCHEMA_MAP and isinstance(value, Mapping):
                stack.extend((None, child) for child in value.values())
    return found


def _header_annotations(
    schema: Any,
) -> tuple[list[tuple[tuple[str, ...], str, str]], str | None]:
    """Validate ``x-mcp-header`` annotations in a tool input schema.

    Returns:
        A list of ``(property_path, header_name, primitive_type)`` tuples and
        ``None``, or an empty list and an error message when the tool
        definition must be rejected.
    """
    annotations: list[tuple[tuple[str, ...], str, str]] = []
    seen: set[str] = set()
    for path, node in _walk_schema_positions(schema):
        if "x-mcp-header" not in node:
            continue
        if not path:
            return [], "x-mcp-header must annotate a statically reachable property"
        name = node.get("x-mcp-header")
        if not isinstance(name, str) or not _HEADER_NAME.fullmatch(name):
            return [], f"invalid x-mcp-header name {name!r}"
        lowered = name.lower()
        if lowered in seen:
            return [], f"duplicate x-mcp-header name {name!r}"
        seen.add(lowered)
        primitive = node.get("type")
        if not isinstance(primitive, str) or primitive not in _PRIMITIVE_HEADER_TYPES:
            return [], (
                f"x-mcp-header on {'.'.join(path)} requires type "
                "string, integer or boolean"
            )
        annotations.append((path, name, primitive))
    return annotations, None


def _render_header_scalar(value: Any) -> str | None:
    """Render *value* the way the official SDK mirrors it, or ``None``.

    Booleans render as ``true``/``false``.  Strings, integers and floats render
    with ``str``; the server compares integer headers numerically, so ``2.0``
    and ``2`` agree.  Non-scalars have no header rendering and are omitted.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, (str, int, float)):
        return None
    try:
        return str(value)
    except ValueError:
        return None


def _encode_param_value(value: Any) -> str | None:
    """Convert a tool argument to an ``Mcp-Param-*`` header value.

    Returns:
        The encoded header value, or ``None`` when the value has no header
        rendering and the header must be omitted.
    """
    text = _render_header_scalar(value)
    if text is None:
        return None
    return _encode_header_value(text)


def _strip_userinfo(url: str) -> str:
    """Return *url* with userinfo removed for the HTTP request URL."""
    return redact_url(url)


def _same_origin(left: str, right: str) -> bool:
    """Return whether two URLs share scheme, host and effective port."""
    try:
        a = urlparse(left)
        b = urlparse(right)
        if a.scheme != b.scheme or a.hostname != b.hostname:
            return False
        port_a = a.port or _DEFAULT_PORTS.get(a.scheme)
        port_b = b.port or _DEFAULT_PORTS.get(b.scheme)
    except ValueError:
        return False
    return port_a == port_b


# ===================================================================
# 3. TYPES
# ===================================================================


def _extra_fields(raw: Mapping[str, Any], known: set[str]) -> dict[str, Any]:
    """Return fields of *raw* that are not in *known*, preserving values."""
    return {key: value for key, value in raw.items() if key not in known}


def _optional_dict(raw: Mapping[str, Any], key: str) -> dict[str, Any] | None:
    """Read an optional object-valued field."""
    value = raw.get(key)
    return value if isinstance(value, dict) else None


def _optional_str(raw: Mapping[str, Any], key: str) -> str | None:
    """Read an optional string-valued field."""
    value = raw.get(key)
    return value if isinstance(value, str) else None


def _required_str(raw: Mapping[str, Any], key: str, context: str) -> str:
    """Read a required string-valued field or raise ``MCPProtocolError``."""
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise MCPProtocolError(f"{context} is missing the required {key!r} field")
    return value


def _validate_base64_blob(blob: str, uri: str) -> str:
    """Validate base64 text and return it unchanged.

    Unpadded base64 is accepted; characters outside the base64 alphabet are
    rejected so a malformed payload fails at parse time instead of at the
    caller's decode step.
    """
    compact = "".join(blob.split())
    try:
        base64.b64decode(compact + "=" * (-len(compact) % 4), validate=True)
    except ValueError:
        raise MCPProtocolError(
            f"resource content 'blob' for {uri!r} is not valid base64"
        ) from None
    return blob


@dataclass
class Implementation:
    """Description of a client or server implementation.

    Attributes:
        name: Implementation name.
        version: Implementation version.
        title: Optional human-readable title.
        description: Optional description.
        icons: Optional list of icon objects.
        website_url: Optional project URL (wire key ``websiteUrl``).
        extra: Unknown fields kept for round-tripping.
    """

    name: str = ""
    version: str = ""
    title: str | None = None
    description: str | None = None
    icons: list[Any] | None = None
    website_url: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["name"] = self.name
        data["version"] = self.version
        if self.title is not None:
            data["title"] = self.title
        if self.description is not None:
            data["description"] = self.description
        if self.icons is not None:
            data["icons"] = self.icons
        if self.website_url is not None:
            data["websiteUrl"] = self.website_url
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Implementation:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        known = {"name", "version", "title", "description", "icons", "websiteUrl"}
        icons = raw.get("icons")
        return cls(
            name=_optional_str(raw, "name") or "",
            version=_optional_str(raw, "version") or "",
            title=_optional_str(raw, "title"),
            description=_optional_str(raw, "description"),
            icons=icons if isinstance(icons, list) else None,
            website_url=_optional_str(raw, "websiteUrl"),
            extra=_extra_fields(raw, known),
        )


@dataclass
class ClientCapabilities:
    """Capabilities advertised by an MCP client.

    Attributes:
        roots: Roots capability object.
        sampling: Sampling capability object.
        elicitation: Elicitation capability object.
        tasks: Tasks capability object.
        experimental: Experimental capability object.
        extra: Unknown fields kept for round-tripping.
    """

    roots: dict[str, Any] | None = None
    sampling: dict[str, Any] | None = None
    elicitation: dict[str, Any] | None = None
    tasks: dict[str, Any] | None = None
    experimental: dict[str, Any] | None = None
    extensions: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        for name, value in (
            ("roots", self.roots),
            ("sampling", self.sampling),
            ("elicitation", self.elicitation),
            ("tasks", self.tasks),
            ("experimental", self.experimental),
            ("extensions", self.extensions),
        ):
            if value is not None:
                data[name] = value
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ClientCapabilities:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        known = {
            "roots",
            "sampling",
            "elicitation",
            "tasks",
            "experimental",
            "extensions",
        }
        return cls(
            roots=_optional_dict(raw, "roots"),
            sampling=_optional_dict(raw, "sampling"),
            elicitation=_optional_dict(raw, "elicitation"),
            tasks=_optional_dict(raw, "tasks"),
            experimental=_optional_dict(raw, "experimental"),
            extensions=_optional_dict(raw, "extensions"),
            extra=_extra_fields(raw, known),
        )


@dataclass
class ServerCapabilities:
    """Capabilities advertised by an MCP server.

    Attributes:
        tools: Tools capability object, or ``None`` when not offered.
        prompts: Prompts capability object.
        resources: Resources capability object.
        logging: Logging capability object.
        completions: Completions capability object.
        tasks: Tasks capability object.
        experimental: Experimental capability object.
        extensions: Extension settings keyed by extension identifier.
        extra: Unknown fields kept for round-tripping.
    """

    tools: dict[str, Any] | None = None
    prompts: dict[str, Any] | None = None
    resources: dict[str, Any] | None = None
    logging: dict[str, Any] | None = None
    completions: dict[str, Any] | None = None
    tasks: dict[str, Any] | None = None
    experimental: dict[str, Any] | None = None
    extensions: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def supports_tools(self) -> bool:
        """Whether the server declared the ``tools`` capability."""
        return self.tools is not None

    @property
    def supports_resources(self) -> bool:
        """Whether the server declared the ``resources`` capability."""
        return self.resources is not None

    @property
    def supports_prompts(self) -> bool:
        """Whether the server declared the ``prompts`` capability."""
        return self.prompts is not None

    @property
    def supports_completions(self) -> bool:
        """Whether the server declared the ``completions`` capability."""
        return self.completions is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        for name, value in (
            ("tools", self.tools),
            ("prompts", self.prompts),
            ("resources", self.resources),
            ("logging", self.logging),
            ("completions", self.completions),
            ("tasks", self.tasks),
            ("experimental", self.experimental),
            ("extensions", self.extensions),
        ):
            if value is not None:
                data[name] = value
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ServerCapabilities:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        known = {
            "tools",
            "prompts",
            "resources",
            "logging",
            "completions",
            "tasks",
            "experimental",
            "extensions",
        }
        return cls(
            tools=_optional_dict(raw, "tools"),
            prompts=_optional_dict(raw, "prompts"),
            resources=_optional_dict(raw, "resources"),
            logging=_optional_dict(raw, "logging"),
            completions=_optional_dict(raw, "completions"),
            tasks=_optional_dict(raw, "tasks"),
            experimental=_optional_dict(raw, "experimental"),
            extensions=_optional_dict(raw, "extensions"),
            extra=_extra_fields(raw, known),
        )


@dataclass
class Tool:
    """A tool definition returned by ``tools/list``.

    Attributes:
        name: Tool name.
        title: Optional display title.
        description: Optional human-readable description.
        input_schema: JSON Schema for the tool arguments.
        output_schema: Optional JSON Schema for structured output.
        annotations: Optional tool annotation object.
        extra: Unknown fields kept for round-tripping (for example
            ``icons`` or ``execution``).
    """

    name: str = ""
    title: str | None = None
    description: str | None = None
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] | None = None
    annotations: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["name"] = self.name
        if self.title is not None:
            data["title"] = self.title
        if self.description is not None:
            data["description"] = self.description
        data["inputSchema"] = self.input_schema
        if self.output_schema is not None:
            data["outputSchema"] = self.output_schema
        if self.annotations is not None:
            data["annotations"] = self.annotations
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Tool:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("tool entry must be a JSON object")
        name = _required_str(raw, "name", "tool")
        known = {
            "name",
            "title",
            "description",
            "inputSchema",
            "outputSchema",
            "annotations",
        }
        input_schema = raw.get("inputSchema")
        return cls(
            name=name,
            title=_optional_str(raw, "title"),
            description=_optional_str(raw, "description"),
            input_schema=input_schema if isinstance(input_schema, dict) else {},
            output_schema=_optional_dict(raw, "outputSchema"),
            annotations=_optional_dict(raw, "annotations"),
            extra=_extra_fields(raw, known),
        )

    @property
    def header_error(self) -> str | None:
        """Return why the tool's ``x-mcp-header`` annotations are invalid."""
        _, error = _header_annotations(self.input_schema)
        return f"tool {self.name!r}: {error}" if error is not None else None

    def header_annotations(self) -> list[tuple[tuple[str, ...], str, str]]:
        """Return validated ``x-mcp-header`` annotations.

        Returns:
            ``(property_path, header_name, primitive_type)`` tuples.

        Raises:
            MCPProtocolError: The tool definition violates the specification.
        """
        annotations, error = _header_annotations(self.input_schema)
        if error is not None:
            raise MCPProtocolError(f"tool {self.name!r}: {error}")
        return annotations

    def param_headers(self, arguments: Mapping[str, Any]) -> dict[str, str]:
        """Build ``Mcp-Param-*`` headers for a tool call.

        Args:
            arguments: Tool arguments supplied by the caller.

        Returns:
            Header names and encoded values.  Missing arguments and
            explicitly ``null`` arguments are omitted, matching the spec's
            "absent together" rule.  Scalars render the way the official SDK
            renders them; values with no header rendering, such as arrays and
            objects, are omitted too.

        Raises:
            MCPProtocolError: The tool definition violates the specification.
        """
        headers: dict[str, str] = {}
        for path, name, _primitive in self.header_annotations():
            current: Any = arguments
            for part in path:
                if not isinstance(current, Mapping) or part not in current:
                    current = None
                    break
                current = current[part]
            if current is None:
                continue
            encoded = _encode_param_value(current)
            if encoded is None:
                continue
            headers[f"Mcp-Param-{name}"] = encoded
        return headers


#: Backwards-compatible alias for callers that prefer the module-prefixed name.
MCPTool = Tool


@dataclass
class ContentBlock:
    """A content block inside a tool result.

    The model keeps the known fields of the standard block types and stores
    any block-specific or future fields in ``extra``.  It never drops data it
    does not understand.

    Attributes:
        type: Block type (``"text"``, ``"image"``, ``"audio"``,
            ``"resource"``, ``"resource_link"``, ...).
        text: Text payload for text blocks.
        data: Base64 payload for image and audio blocks.
        mime_type: MIME type for image, audio and resource blocks.
        resource: Embedded resource object.
        uri: URI for resource links.
        name: Display name for resource links.
        description: Description for resource links.
        extra: Unknown fields kept for round-tripping.
    """

    type: str = ""
    text: str | None = None
    data: str | None = None
    mime_type: str | None = None
    resource: dict[str, Any] | None = None
    uri: str | None = None
    name: str | None = None
    description: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["type"] = self.type
        if self.text is not None:
            data["text"] = self.text
        if self.data is not None:
            data["data"] = self.data
        if self.mime_type is not None:
            data["mimeType"] = self.mime_type
        if self.resource is not None:
            data["resource"] = self.resource
        if self.uri is not None:
            data["uri"] = self.uri
        if self.name is not None:
            data["name"] = self.name
        if self.description is not None:
            data["description"] = self.description
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ContentBlock:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("content block must be a JSON object")
        known = {
            "type",
            "text",
            "data",
            "mimeType",
            "resource",
            "uri",
            "name",
            "description",
        }
        return cls(
            type=_optional_str(raw, "type") or "text",
            text=_optional_str(raw, "text"),
            data=_optional_str(raw, "data"),
            mime_type=_optional_str(raw, "mimeType"),
            resource=_optional_dict(raw, "resource"),
            uri=_optional_str(raw, "uri"),
            name=_optional_str(raw, "name"),
            description=_optional_str(raw, "description"),
            extra=_extra_fields(raw, known),
        )


@dataclass
class CallToolResult:
    """The result of a ``tools/call`` request.

    A tool-level failure is reported with ``is_error`` set.  The client
    returns the result unchanged and leaves the decision to the caller.

    Attributes:
        content: Content blocks produced by the tool.
        structured_content: Optional structured output value.
        is_error: Whether the tool reported an error.
        extra: Unknown fields kept for round-tripping.
    """

    content: list[ContentBlock] = field(default_factory=list)
    structured_content: Any = None
    is_error: bool = False
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Join the text blocks with newlines."""
        return "\n".join(block.text for block in self.content if block.text is not None)

    @property
    def effective_result_type(self) -> str:
        """Return the result type, defaulting older servers to ``complete``."""
        return self.result_type or "complete"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["content"] = [block.to_dict() for block in self.content]
        if self.structured_content is not None:
            data["structuredContent"] = self.structured_content
        data["isError"] = self.is_error
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CallToolResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("tool result must be a JSON object")
        content_raw = raw.get("content", [])
        if not isinstance(content_raw, list):
            raise MCPProtocolError("tool result 'content' must be a list")
        content = [ContentBlock.from_dict(item) for item in content_raw]
        known = {"content", "structuredContent", "isError", "resultType"}
        return cls(
            content=content,
            structured_content=raw.get("structuredContent"),
            is_error=bool(raw.get("isError", False)),
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(raw, known),
        )


@dataclass
class InitializeResult:
    """The server's response to ``initialize``.

    Attributes:
        protocol_version: Negotiated protocol version.
        capabilities: Server capabilities.
        server_info: Server implementation details.
        instructions: Optional usage instructions for the client.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    protocol_version: str = ""
    capabilities: ServerCapabilities = field(default_factory=ServerCapabilities)
    server_info: Implementation | None = None
    instructions: str | None = None
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["protocolVersion"] = self.protocol_version
        data["capabilities"] = self.capabilities.to_dict()
        if self.server_info is not None:
            data["serverInfo"] = self.server_info.to_dict()
        if self.instructions is not None:
            data["instructions"] = self.instructions
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> InitializeResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("initialize result must be a JSON object")
        known = {
            "protocolVersion",
            "capabilities",
            "serverInfo",
            "instructions",
            "resultType",
        }
        capabilities_raw = raw.get("capabilities")
        server_info_raw = raw.get("serverInfo")
        return cls(
            protocol_version=_required_str(raw, "protocolVersion", "initialize result"),
            capabilities=ServerCapabilities.from_dict(
                capabilities_raw if isinstance(capabilities_raw, dict) else {}
            ),
            server_info=(
                Implementation.from_dict(server_info_raw)
                if isinstance(server_info_raw, dict)
                else None
            ),
            instructions=_optional_str(raw, "instructions"),
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(raw, known),
        )


@dataclass
class ListToolsResult:
    """A single page returned by ``tools/list``.

    Attributes:
        tools: Tools in this page.
        next_cursor: Cursor for the next page, or ``None`` at the end.
        extra: Unknown fields kept for round-tripping.
    """

    tools: list[Tool] = field(default_factory=list)
    next_cursor: str | None = None
    ttl_ms: int | None = None
    cache_scope: str | None = None
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _received_at: float = field(
        default_factory=time.monotonic, repr=False, compare=False
    )

    @property
    def cache_hint(self) -> CacheHint:
        """Return this page's cache freshness and scope hints."""
        return CacheHint(self.ttl_ms, self.cache_scope, self._received_at)

    @property
    def effective_result_type(self) -> str:
        """Return the result type, defaulting older servers to ``complete``."""
        return self.result_type or "complete"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["tools"] = [tool.to_dict() for tool in self.tools]
        if self.next_cursor is not None:
            data["nextCursor"] = self.next_cursor
        if self.ttl_ms is not None:
            data["ttlMs"] = self.ttl_ms
        if self.cache_scope is not None:
            data["cacheScope"] = self.cache_scope
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ListToolsResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("tools/list result must be a JSON object")
        tools_raw = raw.get("tools", [])
        if not isinstance(tools_raw, list):
            raise MCPProtocolError("tools/list result 'tools' must be a list")
        tools = [Tool.from_dict(item) for item in tools_raw]
        ttl_raw = raw.get("ttlMs")
        ttl_ms = (
            max(ttl_raw, 0)
            if isinstance(ttl_raw, int) and not isinstance(ttl_raw, bool)
            else None
        )
        return cls(
            tools=tools,
            next_cursor=_optional_str(raw, "nextCursor"),
            ttl_ms=ttl_ms,
            cache_scope=_optional_str(raw, "cacheScope"),
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(
                raw,
                {
                    "tools",
                    "nextCursor",
                    "ttlMs",
                    "cacheScope",
                    "resultType",
                },
            ),
        )


@dataclass
class Resource:
    """A resource the server can read.

    Attributes:
        uri: Unique resource URI.
        name: Programmatic resource name.
        title: Optional human-readable display name.
        description: Optional description.
        mime_type: MIME type, when known.
        size: Raw content size in bytes, when known.
        icons: Optional icon descriptors.
        annotations: Optional resource annotations.
        meta: Resource ``_meta`` object.
        extra: Unknown fields kept for round-tripping.
    """

    uri: str = ""
    name: str = ""
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    size: int | None = None
    icons: list[dict[str, Any]] | None = None
    annotations: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["uri"] = self.uri
        data["name"] = self.name
        if self.title is not None:
            data["title"] = self.title
        if self.description is not None:
            data["description"] = self.description
        if self.mime_type is not None:
            data["mimeType"] = self.mime_type
        if self.size is not None:
            data["size"] = self.size
        if self.icons is not None:
            data["icons"] = self.icons
        if self.annotations is not None:
            data["annotations"] = self.annotations
        if self.meta:
            data["_meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Resource:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("resource entry must be a JSON object")
        size = raw.get("size")
        if size is not None and (
            isinstance(size, bool) or not isinstance(size, int) or size < 0
        ):
            raise MCPProtocolError("resource 'size' must be a non-negative integer")
        icons = raw.get("icons")
        if icons is not None and not isinstance(icons, list):
            raise MCPProtocolError("resource 'icons' must be a list")
        known = {
            "uri",
            "name",
            "title",
            "description",
            "mimeType",
            "size",
            "icons",
            "annotations",
            "_meta",
        }
        return cls(
            uri=_required_str(raw, "uri", "resource"),
            name=_required_str(raw, "name", "resource"),
            title=_optional_str(raw, "title"),
            description=_optional_str(raw, "description"),
            mime_type=_optional_str(raw, "mimeType"),
            size=size,
            icons=icons,
            annotations=_optional_dict(raw, "annotations"),
            meta=_optional_dict(raw, "_meta") or {},
            extra=_extra_fields(raw, known),
        )


@dataclass
class ResourceTemplate:
    """A template for constructing resource URIs.

    Attributes:
        uri_template: RFC 6570 URI template.
        name: Programmatic template name.
        title: Optional human-readable display name.
        description: Optional description.
        mime_type: MIME type shared by matching resources, when known.
        icons: Optional icon descriptors.
        annotations: Optional resource annotations.
        meta: Template ``_meta`` object.
        extra: Unknown fields kept for round-tripping.
    """

    uri_template: str = ""
    name: str = ""
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    icons: list[dict[str, Any]] | None = None
    annotations: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["uriTemplate"] = self.uri_template
        data["name"] = self.name
        if self.title is not None:
            data["title"] = self.title
        if self.description is not None:
            data["description"] = self.description
        if self.mime_type is not None:
            data["mimeType"] = self.mime_type
        if self.icons is not None:
            data["icons"] = self.icons
        if self.annotations is not None:
            data["annotations"] = self.annotations
        if self.meta:
            data["_meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceTemplate:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("resource template entry must be a JSON object")
        icons = raw.get("icons")
        if icons is not None and not isinstance(icons, list):
            raise MCPProtocolError("resource template 'icons' must be a list")
        known = {
            "uriTemplate",
            "name",
            "title",
            "description",
            "mimeType",
            "icons",
            "annotations",
            "_meta",
        }
        return cls(
            uri_template=_required_str(raw, "uriTemplate", "resource template"),
            name=_required_str(raw, "name", "resource template"),
            title=_optional_str(raw, "title"),
            description=_optional_str(raw, "description"),
            mime_type=_optional_str(raw, "mimeType"),
            icons=icons,
            annotations=_optional_dict(raw, "annotations"),
            meta=_optional_dict(raw, "_meta") or {},
            extra=_extra_fields(raw, known),
        )


@dataclass
class ResourceContents:
    """One text or binary resource content item.

    Attributes:
        uri: Resource URI.
        mime_type: MIME type, when known.
        text: Text content for a text resource.
        blob: Base64-encoded content for a binary resource.
        meta: Content ``_meta`` object.
        extra: Unknown fields kept for round-tripping.
    """

    uri: str = ""
    mime_type: str | None = None
    text: str | None = None
    blob: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_text(self) -> bool:
        """Whether this item carries text content."""
        return self.text is not None

    @property
    def is_blob(self) -> bool:
        """Whether this item carries base64-encoded binary content."""
        return self.blob is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["uri"] = self.uri
        if self.mime_type is not None:
            data["mimeType"] = self.mime_type
        if self.text is not None:
            data["text"] = self.text
        if self.blob is not None:
            data["blob"] = self.blob
        if self.meta:
            data["_meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResourceContents:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("resource content must be a JSON object")
        has_text = "text" in raw
        has_blob = "blob" in raw
        if has_text and has_blob:
            raise MCPProtocolError(
                "resource content cannot carry both 'text' and 'blob'"
            )
        if not has_text and not has_blob:
            raise MCPProtocolError("resource content needs either 'text' or 'blob'")
        text = raw.get("text")
        blob = raw.get("blob")
        if has_text and not isinstance(text, str):
            raise MCPProtocolError("resource content 'text' must be a string")
        uri = _required_str(raw, "uri", "resource content")
        if has_blob:
            if not isinstance(blob, str):
                raise MCPProtocolError("resource content 'blob' must be a string")
            blob = _validate_base64_blob(blob, uri)
        known = {"uri", "mimeType", "text", "blob", "_meta"}
        return cls(
            uri=uri,
            mime_type=_optional_str(raw, "mimeType"),
            text=text if has_text else None,
            blob=blob if has_blob else None,
            meta=_optional_dict(raw, "_meta") or {},
            extra=_extra_fields(raw, known),
        )


def _cache_fields(raw: Mapping[str, Any]) -> tuple[int | None, str | None]:
    """Extract ``ttlMs`` and ``cacheScope`` from a result object."""
    ttl_raw = raw.get("ttlMs")
    ttl_ms = (
        max(ttl_raw, 0)
        if isinstance(ttl_raw, int) and not isinstance(ttl_raw, bool)
        else None
    )
    return ttl_ms, _optional_str(raw, "cacheScope")


@dataclass
class ListResourcesResult:
    """A single page returned by ``resources/list``.

    Attributes:
        resources: Resources in this page.
        next_cursor: Cursor for the next page, or ``None`` at the end.
        ttl_ms: Cache freshness hint in milliseconds.
        cache_scope: ``"public"`` or ``"private"`` cache scope.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    resources: list[Resource] = field(default_factory=list)
    next_cursor: str | None = None
    ttl_ms: int | None = None
    cache_scope: str | None = None
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _received_at: float = field(
        default_factory=time.monotonic, repr=False, compare=False
    )

    @property
    def cache_hint(self) -> CacheHint:
        """Return this page's cache freshness and scope hints."""
        return CacheHint(self.ttl_ms, self.cache_scope, self._received_at)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["resources"] = [resource.to_dict() for resource in self.resources]
        if self.next_cursor is not None:
            data["nextCursor"] = self.next_cursor
        if self.ttl_ms is not None:
            data["ttlMs"] = self.ttl_ms
        if self.cache_scope is not None:
            data["cacheScope"] = self.cache_scope
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ListResourcesResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("resources/list result must be a JSON object")
        resources_raw = raw.get("resources", [])
        if not isinstance(resources_raw, list):
            raise MCPProtocolError("resources/list 'resources' must be a list")
        ttl_ms, cache_scope = _cache_fields(raw)
        return cls(
            resources=[Resource.from_dict(item) for item in resources_raw],
            next_cursor=_optional_str(raw, "nextCursor"),
            ttl_ms=ttl_ms,
            cache_scope=cache_scope,
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(
                raw,
                {"resources", "nextCursor", "ttlMs", "cacheScope", "resultType"},
            ),
        )


@dataclass
class ListResourceTemplatesResult:
    """A single page returned by ``resources/templates/list``.

    Attributes:
        resource_templates: Templates in this page.
        next_cursor: Cursor for the next page, or ``None`` at the end.
        ttl_ms: Cache freshness hint in milliseconds.
        cache_scope: ``"public"`` or ``"private"`` cache scope.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    resource_templates: list[ResourceTemplate] = field(default_factory=list)
    next_cursor: str | None = None
    ttl_ms: int | None = None
    cache_scope: str | None = None
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _received_at: float = field(
        default_factory=time.monotonic, repr=False, compare=False
    )

    @property
    def cache_hint(self) -> CacheHint:
        """Return this page's cache freshness and scope hints."""
        return CacheHint(self.ttl_ms, self.cache_scope, self._received_at)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["resourceTemplates"] = [
            template.to_dict() for template in self.resource_templates
        ]
        if self.next_cursor is not None:
            data["nextCursor"] = self.next_cursor
        if self.ttl_ms is not None:
            data["ttlMs"] = self.ttl_ms
        if self.cache_scope is not None:
            data["cacheScope"] = self.cache_scope
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ListResourceTemplatesResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError(
                "resources/templates/list result must be a JSON object"
            )
        templates_raw = raw.get("resourceTemplates", [])
        if not isinstance(templates_raw, list):
            raise MCPProtocolError(
                "resources/templates/list 'resourceTemplates' must be a list"
            )
        ttl_ms, cache_scope = _cache_fields(raw)
        return cls(
            resource_templates=[
                ResourceTemplate.from_dict(item) for item in templates_raw
            ],
            next_cursor=_optional_str(raw, "nextCursor"),
            ttl_ms=ttl_ms,
            cache_scope=cache_scope,
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(
                raw,
                {
                    "resourceTemplates",
                    "nextCursor",
                    "ttlMs",
                    "cacheScope",
                    "resultType",
                },
            ),
        )


@dataclass
class ReadResourceResult:
    """The result of ``resources/read``.

    Attributes:
        contents: Text or binary content items.
        ttl_ms: Cache freshness hint in milliseconds.
        cache_scope: ``"public"`` or ``"private"`` cache scope.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    contents: list[ResourceContents] = field(default_factory=list)
    ttl_ms: int | None = None
    cache_scope: str | None = None
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _received_at: float = field(
        default_factory=time.monotonic, repr=False, compare=False
    )

    @property
    def cache_hint(self) -> CacheHint:
        """Return the result's cache freshness and scope hints."""
        return CacheHint(self.ttl_ms, self.cache_scope, self._received_at)

    @property
    def text(self) -> str:
        """Concatenate text contents; raise when any item is binary."""
        parts: list[str] = []
        for item in self.contents:
            if not item.is_text:
                raise ValueError("resource contents include binary data")
            parts.append(item.text or "")
        return "".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["contents"] = [item.to_dict() for item in self.contents]
        if self.ttl_ms is not None:
            data["ttlMs"] = self.ttl_ms
        if self.cache_scope is not None:
            data["cacheScope"] = self.cache_scope
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ReadResourceResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("resources/read result must be a JSON object")
        contents_raw = raw.get("contents")
        if not isinstance(contents_raw, list):
            raise MCPProtocolError("resources/read 'contents' must be a list")
        ttl_ms, cache_scope = _cache_fields(raw)
        return cls(
            contents=[ResourceContents.from_dict(item) for item in contents_raw],
            ttl_ms=ttl_ms,
            cache_scope=cache_scope,
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(raw, {"contents", "ttlMs", "cacheScope", "resultType"}),
        )


@dataclass
class PromptArgument:
    """An argument accepted by a prompt.

    Attributes:
        name: Argument name.
        title: Optional human-readable display name.
        description: Optional description.
        required: Whether the argument must be supplied.
        extra: Unknown fields kept for round-tripping.
    """

    name: str = ""
    title: str | None = None
    description: str | None = None
    required: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["name"] = self.name
        if self.title is not None:
            data["title"] = self.title
        if self.description is not None:
            data["description"] = self.description
        if self.required is not None:
            data["required"] = self.required
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PromptArgument:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("prompt argument must be a JSON object")
        required = raw.get("required")
        if required is not None and not isinstance(required, bool):
            raise MCPProtocolError("prompt argument 'required' must be a boolean")
        known = {"name", "title", "description", "required"}
        return cls(
            name=_required_str(raw, "name", "prompt argument"),
            title=_optional_str(raw, "title"),
            description=_optional_str(raw, "description"),
            required=required,
            extra=_extra_fields(raw, known),
        )


@dataclass
class Prompt:
    """A prompt exposed by the server.

    Attributes:
        name: Programmatic prompt name.
        title: Optional human-readable display name.
        description: Optional description.
        arguments: Optional prompt arguments.
        icons: Optional icon descriptors.
        meta: Prompt ``_meta`` object.
        extra: Unknown fields kept for round-tripping.
    """

    name: str = ""
    title: str | None = None
    description: str | None = None
    arguments: list[PromptArgument] | None = None
    icons: list[dict[str, Any]] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["name"] = self.name
        if self.title is not None:
            data["title"] = self.title
        if self.description is not None:
            data["description"] = self.description
        if self.arguments is not None:
            data["arguments"] = [argument.to_dict() for argument in self.arguments]
        if self.icons is not None:
            data["icons"] = self.icons
        if self.meta:
            data["_meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Prompt:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("prompt entry must be a JSON object")
        arguments_raw = raw.get("arguments")
        if arguments_raw is not None and not isinstance(arguments_raw, list):
            raise MCPProtocolError("prompt 'arguments' must be a list")
        icons = raw.get("icons")
        if icons is not None and not isinstance(icons, list):
            raise MCPProtocolError("prompt 'icons' must be a list")
        known = {
            "name",
            "title",
            "description",
            "arguments",
            "icons",
            "_meta",
        }
        return cls(
            name=_required_str(raw, "name", "prompt"),
            title=_optional_str(raw, "title"),
            description=_optional_str(raw, "description"),
            arguments=(
                [PromptArgument.from_dict(item) for item in arguments_raw]
                if arguments_raw is not None
                else None
            ),
            icons=icons,
            meta=_optional_dict(raw, "_meta") or {},
            extra=_extra_fields(raw, known),
        )


@dataclass
class PromptMessage:
    """One message in a ``prompts/get`` result.

    Attributes:
        role: ``"user"`` or ``"assistant"``.
        content: The message content block.
        extra: Unknown fields kept for round-tripping.
    """

    role: str = ""
    content: ContentBlock = field(default_factory=ContentBlock)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["role"] = self.role
        data["content"] = self.content.to_dict()
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PromptMessage:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("prompt message must be a JSON object")
        content = raw.get("content")
        if not isinstance(content, Mapping):
            raise MCPProtocolError("prompt message 'content' must be an object")
        known = {"role", "content"}
        return cls(
            role=_required_str(raw, "role", "prompt message"),
            content=ContentBlock.from_dict(content),
            extra=_extra_fields(raw, known),
        )


@dataclass
class ListPromptsResult:
    """A single page returned by ``prompts/list``.

    Attributes:
        prompts: Prompts in this page.
        next_cursor: Cursor for the next page, or ``None`` at the end.
        ttl_ms: Cache freshness hint in milliseconds.
        cache_scope: ``"public"`` or ``"private"`` cache scope.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    prompts: list[Prompt] = field(default_factory=list)
    next_cursor: str | None = None
    ttl_ms: int | None = None
    cache_scope: str | None = None
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _received_at: float = field(
        default_factory=time.monotonic, repr=False, compare=False
    )

    @property
    def cache_hint(self) -> CacheHint:
        """Return this page's cache freshness and scope hints."""
        return CacheHint(self.ttl_ms, self.cache_scope, self._received_at)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["prompts"] = [prompt.to_dict() for prompt in self.prompts]
        if self.next_cursor is not None:
            data["nextCursor"] = self.next_cursor
        if self.ttl_ms is not None:
            data["ttlMs"] = self.ttl_ms
        if self.cache_scope is not None:
            data["cacheScope"] = self.cache_scope
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ListPromptsResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("prompts/list result must be a JSON object")
        prompts_raw = raw.get("prompts", [])
        if not isinstance(prompts_raw, list):
            raise MCPProtocolError("prompts/list 'prompts' must be a list")
        ttl_ms, cache_scope = _cache_fields(raw)
        return cls(
            prompts=[Prompt.from_dict(item) for item in prompts_raw],
            next_cursor=_optional_str(raw, "nextCursor"),
            ttl_ms=ttl_ms,
            cache_scope=cache_scope,
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(
                raw, {"prompts", "nextCursor", "ttlMs", "cacheScope", "resultType"}
            ),
        )


@dataclass
class GetPromptResult:
    """The result of ``prompts/get``.

    Attributes:
        description: Optional prompt description.
        messages: Prompt messages in presentation order.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    description: str | None = None
    messages: list[PromptMessage] = field(default_factory=list)
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        if self.description is not None:
            data["description"] = self.description
        data["messages"] = [message.to_dict() for message in self.messages]
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> GetPromptResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("prompts/get result must be a JSON object")
        messages_raw = raw.get("messages")
        if not isinstance(messages_raw, list):
            raise MCPProtocolError("prompts/get 'messages' must be a list")
        return cls(
            description=_optional_str(raw, "description"),
            messages=[PromptMessage.from_dict(item) for item in messages_raw],
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(raw, {"description", "messages", "resultType"}),
        )


@dataclass
class CompletionArgument:
    """The argument being completed.

    Attributes:
        name: Argument name.
        value: Current value typed by the user.
        extra: Unknown fields kept for round-tripping.
    """

    name: str = ""
    value: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["name"] = self.name
        data["value"] = self.value
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CompletionArgument:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("completion argument must be a JSON object")
        return cls(
            name=_required_str(raw, "name", "completion argument"),
            value=_required_str(raw, "value", "completion argument"),
            extra=_extra_fields(raw, {"name", "value"}),
        )


@dataclass
class CompletionContext:
    """Previously resolved arguments for a completion request.

    Attributes:
        arguments: Argument names mapped to resolved values.
        extra: Unknown fields kept for round-tripping.
    """

    arguments: dict[str, str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        if self.arguments is not None:
            data["arguments"] = self.arguments
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CompletionContext:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("completion context must be a JSON object")
        arguments = raw.get("arguments")
        if arguments is not None and not isinstance(arguments, dict):
            raise MCPProtocolError("completion context 'arguments' must be an object")
        if arguments is not None and not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in arguments.items()
        ):
            raise MCPProtocolError(
                "completion context arguments must map strings to strings"
            )
        return cls(
            arguments=dict(arguments) if arguments is not None else None,
            extra=_extra_fields(raw, {"arguments"}),
        )


@dataclass
class Completion:
    """Completion suggestions.

    Attributes:
        values: Suggested values, at most 100.
        total: Optional total number of matches.
        has_more: Whether more matches exist beyond this response.
        extra: Unknown fields kept for round-tripping.
    """

    values: list[str] = field(default_factory=list)
    total: int | None = None
    has_more: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["values"] = list(self.values)
        if self.total is not None:
            data["total"] = self.total
        if self.has_more is not None:
            data["hasMore"] = self.has_more
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Completion:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("completion must be a JSON object")
        values_raw = raw.get("values")
        if not isinstance(values_raw, list):
            raise MCPProtocolError("completion 'values' must be a list of strings")
        values: list[str] = []
        for item in values_raw:
            if not isinstance(item, str):
                raise MCPProtocolError("completion 'values' must be a list of strings")
            values.append(item)
        if len(values) > 100:
            raise MCPProtocolError("completion 'values' exceeds 100 items")
        total = raw.get("total")
        if total is not None and (
            isinstance(total, bool) or not isinstance(total, int) or total < 0
        ):
            raise MCPProtocolError("completion 'total' must be a non-negative integer")
        has_more = raw.get("hasMore")
        if has_more is not None and not isinstance(has_more, bool):
            raise MCPProtocolError("completion 'hasMore' must be a boolean")
        return cls(
            values=list(values),
            total=total,
            has_more=has_more,
            extra=_extra_fields(raw, {"values", "total", "hasMore"}),
        )


@dataclass
class CompleteResult:
    """The result of ``completion/complete``.

    Attributes:
        completion: Completion suggestions.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    completion: Completion = field(default_factory=Completion)
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["completion"] = self.completion.to_dict()
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CompleteResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("completion/complete result must be a JSON object")
        completion = raw.get("completion")
        if not isinstance(completion, Mapping):
            raise MCPProtocolError("completion/complete 'completion' must be an object")
        return cls(
            completion=Completion.from_dict(completion),
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(raw, {"completion", "resultType"}),
        )


@dataclass
class DiscoverResult:
    """The server's answer to the modern ``server/discover`` RPC.

    Attributes:
        supported_versions: Protocol revisions the server supports.
        capabilities: Server capabilities.
        server_info: Server identity from ``_meta``, if supplied.
        instructions: Optional usage instructions for the client.
        ttl_ms: Cache freshness hint in milliseconds.
        cache_scope: ``"public"`` or ``"private"`` cache scope.
        result_type: Protocol result type; defaults to ``"complete"``.
        extra: Unknown fields kept for round-tripping.
    """

    supported_versions: list[str] = field(default_factory=list)
    capabilities: ServerCapabilities = field(default_factory=ServerCapabilities)
    server_info: Implementation | None = None
    instructions: str | None = None
    ttl_ms: int | None = None
    cache_scope: str | None = None
    result_type: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _received_at: float = field(
        default_factory=time.monotonic, repr=False, compare=False
    )

    @property
    def cache_hint(self) -> CacheHint:
        """Return the discovery result's cache freshness and scope hints."""
        return CacheHint(self.ttl_ms, self.cache_scope, self._received_at)

    @property
    def effective_result_type(self) -> str:
        """Return the result type, defaulting older servers to ``complete``."""
        return self.result_type or "complete"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["supportedVersions"] = list(self.supported_versions)
        data["capabilities"] = self.capabilities.to_dict()
        if self.server_info is not None:
            meta = dict(data.get("_meta") or {})
            meta[SERVER_INFO_META_KEY] = self.server_info.to_dict()
            data["_meta"] = meta
        if self.instructions is not None:
            data["instructions"] = self.instructions
        if self.ttl_ms is not None:
            data["ttlMs"] = self.ttl_ms
        if self.cache_scope is not None:
            data["cacheScope"] = self.cache_scope
        if self.result_type is not None:
            data["resultType"] = self.result_type
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DiscoverResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("discover result must be a JSON object")
        versions_raw = raw.get("supportedVersions")
        if not isinstance(versions_raw, list) or not all(
            isinstance(item, str) for item in versions_raw
        ):
            raise MCPProtocolError(
                "discover result 'supportedVersions' must be a list of strings"
            )
        capabilities_raw = raw.get("capabilities")
        meta_raw = raw.get("_meta")
        server_info_raw = (
            meta_raw.get(SERVER_INFO_META_KEY) if isinstance(meta_raw, dict) else None
        )
        server_info = None
        if isinstance(server_info_raw, dict):
            parsed_info = Implementation.from_dict(server_info_raw)
            if parsed_info.name and parsed_info.version:
                server_info = parsed_info
        ttl_raw = raw.get("ttlMs")
        ttl_ms = (
            max(ttl_raw, 0)
            if isinstance(ttl_raw, int) and not isinstance(ttl_raw, bool)
            else None
        )
        known = {
            "supportedVersions",
            "capabilities",
            "instructions",
            "ttlMs",
            "cacheScope",
            "resultType",
        }
        return cls(
            supported_versions=[item for item in versions_raw if isinstance(item, str)],
            capabilities=ServerCapabilities.from_dict(
                capabilities_raw if isinstance(capabilities_raw, dict) else {}
            ),
            server_info=server_info,
            instructions=_optional_str(raw, "instructions"),
            ttl_ms=ttl_ms,
            cache_scope=_optional_str(raw, "cacheScope"),
            result_type=_optional_str(raw, "resultType"),
            extra=_extra_fields(raw, known),
        )


@dataclass(frozen=True)
class CacheHint:
    """Cache freshness and sharing hints attached to a result.

    Attributes:
        ttl_ms: Server-supplied TTL in milliseconds.  ``None`` and negative
            values are treated as immediately stale.
        scope: ``"public"`` or ``"private"``, when supplied.  Other strings
            are kept verbatim; :attr:`has_known_scope` reports them as
            unknown.
        received_at: Local monotonic timestamp of the response.
    """

    ttl_ms: int | None = None
    scope: str | None = None
    received_at: float = field(default_factory=time.monotonic, compare=False)

    @property
    def effective_ttl_ms(self) -> int:
        """Return the TTL with absent and negative values clamped to zero."""
        value = self.ttl_ms if self.ttl_ms is not None else 0
        return max(value, 0)

    @property
    def has_known_scope(self) -> bool:
        """Whether a ``public`` or ``private`` scope was advertised."""
        return self.scope in ("public", "private")

    @property
    def is_public(self) -> bool:
        """Whether the result may be shared across authorization contexts."""
        return self.scope == "public"

    @property
    def is_private(self) -> bool:
        """Whether the result is bound to one authorization context."""
        return self.scope == "private"

    def is_fresh(self, *, now: float | None = None) -> bool:
        """Return whether the TTL is still valid at *now*."""
        current = time.monotonic() if now is None else now
        return current < self.received_at + self.effective_ttl_ms / 1000.0


@dataclass
class InputRequiredResult:
    """An MRTR interim result asking the client for more input.

    Attributes:
        input_requests: Server-assigned request ids mapped to request objects.
        request_state: Opaque server state that the client must echo exactly.
        meta: Result ``_meta`` object.
        result_type: Always ``"input_required"``.
        extra: Unknown fields kept for round-tripping.
    """

    input_requests: dict[str, Any] = field(default_factory=dict)
    request_state: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    result_type: str = "input_required"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def has_input_requests(self) -> bool:
        """Whether the server requested specific client actions."""
        return bool(self.input_requests)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["resultType"] = self.result_type
        if self.input_requests:
            data["inputRequests"] = self.input_requests
        if self.request_state is not None:
            data["requestState"] = self.request_state
        if self.meta:
            data["_meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> InputRequiredResult:
        """Deserialize from the MCP wire shape, keeping unknown fields."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("input_required result must be a JSON object")
        if raw.get("resultType") != "input_required":
            raise MCPProtocolError("result is not an input_required result")
        requests_raw = raw.get("inputRequests")
        if requests_raw is not None and not isinstance(requests_raw, dict):
            raise MCPProtocolError("inputRequests must be a JSON object")
        requests: dict[str, Any] = {}
        for key, value in (requests_raw or {}).items():
            if not isinstance(key, str) or not isinstance(value, Mapping):
                raise MCPProtocolError(
                    "inputRequests entries must map strings to request objects"
                )
            method = value.get("method")
            if not isinstance(method, str) or not method:
                raise MCPProtocolError(
                    "inputRequests entries must carry a non-empty method"
                )
            requests[key] = dict(value)
        state = raw.get("requestState")
        if state is not None and not isinstance(state, str):
            raise MCPProtocolError("requestState must be a string")
        if not requests and state is None:
            raise MCPProtocolError(
                "input_required result needs inputRequests or requestState"
            )
        meta = _optional_dict(raw, "_meta") or {}
        known = {"resultType", "inputRequests", "requestState", "_meta"}
        return cls(
            input_requests=requests,
            request_state=state,
            meta=meta,
            result_type="input_required",
            extra=_extra_fields(raw, known),
        )


@dataclass
class SubscriptionAcknowledgment:
    """The server's answer to a ``subscriptions/listen`` request.

    Attributes:
        notifications: The subset of notification types the server accepted.
        subscription_id: JSON-RPC id of the originating listen request.
        meta: Notification ``_meta`` object.
        extra: Unknown fields kept for round-tripping.
    """

    notifications: dict[str, Any] = field(default_factory=dict)
    subscription_id: Any = None
    meta: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the MCP wire shape."""
        data = dict(self.extra)
        data["notifications"] = self.notifications
        if self.meta:
            data["_meta"] = self.meta
        return data

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, Any], *, subscription_id: Any = None
    ) -> SubscriptionAcknowledgment:
        """Deserialize from the notification params object."""
        if not isinstance(raw, Mapping):
            raise MCPProtocolError("subscription acknowledgment must be an object")
        notifications = raw.get("notifications")
        if not isinstance(notifications, dict):
            raise MCPProtocolError(
                "subscription acknowledgment 'notifications' must be an object"
            )
        meta = _optional_dict(raw, "_meta") or {}
        known = {"notifications", "_meta"}
        return cls(
            notifications=dict(notifications),
            subscription_id=subscription_id,
            meta=meta,
            extra=_extra_fields(raw, known),
        )


# ===================================================================
# 4. ERRORS
# ===================================================================


class MCPError(Exception):
    """Base class for all MCP client errors."""


class MCPTransportError(MCPError):
    """The transport failed before a protocol response arrived."""


class MCPStreamError(MCPTransportError):
    """An SSE response stream closed before the requested reply arrived."""


class MCPTimeoutError(MCPTransportError):
    """A request exceeded its total timeout."""


class MCPRequestCancelled(MCPError):
    """The server cancelled an in-flight request before answering it.

    Attributes:
        reason: The server-supplied cancellation reason, or ``None``.
    """

    def __init__(self, reason: str | None) -> None:
        self.reason = reason
        super().__init__(
            f"server cancelled the request: {reason}"
            if reason
            else "server cancelled the request"
        )


class MCPResponseTooLargeError(MCPError):
    """A response body or SSE stream exceeded the configured size cap."""


class MCPProtocolError(MCPError):
    """The peer sent data that is not a valid MCP message."""


class MCPUnsupportedVersionError(MCPProtocolError):
    """The peer reported a protocol version this client cannot speak.

    Attributes:
        version: Version requested by the client, as reported by the server.
        supported: Versions the server reported it supports.
    """

    def __init__(self, version: str, supported: tuple[str, ...]) -> None:
        self.version = version
        self.supported = supported
        super().__init__(
            f"server selected unsupported MCP protocol version {version!r}; "
            f"supported: {', '.join(supported)}"
        )


class MCPCapabilityError(MCPProtocolError):
    """A request needs a capability the server did not advertise."""


class MCPInputRequiredError(MCPProtocolError):
    """The server requested more input and no handler supplied it.

    Attributes:
        result: The parsed ``input_required`` result.
    """

    def __init__(
        self, result: InputRequiredResult, *, message: str | None = None
    ) -> None:
        self.result = result
        keys = ", ".join(sorted(result.input_requests)) or "requestState"
        super().__init__(
            message or f"server requires additional input for {keys} before completing"
        )


class MCPSubscriptionError(MCPProtocolError):
    """The subscription stream was malformed or ended unexpectedly."""


class MCPHTTPError(MCPError):
    """The server answered with an HTTP error status.

    Attributes:
        status_code: HTTP status code.
        reason: HTTP reason phrase.
        url: Redacted request URL.
        body: Redacted and truncated response body.
    """

    def __init__(
        self,
        status_code: int,
        url: str,
        *,
        reason: str = "",
        body: str = "",
    ) -> None:
        self.status_code = status_code
        self.reason = reason
        self.url = redact_url(url)
        self.body = body[:2048]
        message = f"MCP HTTP {status_code}"
        if reason:
            message += f" {reason}"
        message += f" for {self.url}"
        super().__init__(message)


class MCPSessionExpired(MCPHTTPError):
    """The server answered 404 to a request that carried a session id."""


class MCPJSONRPCError(MCPError):
    """The server returned a JSON-RPC error object.

    Attributes:
        error: The decoded ``JSONRPCError``.
        code: Convenience alias for ``error.code``.
        data: Convenience alias for ``error.data``.
    """

    def __init__(self, error: JSONRPCError, *, message: str | None = None) -> None:
        self.error = error
        self.code = error.code
        self.data = error.data
        text = error.message if message is None else message
        super().__init__(f"JSON-RPC error {error.code}: {text}")


def _jsonrpc_error(
    payload: Mapping[str, Any], *, secrets: list[str] | None = None
) -> MCPJSONRPCError:
    """Build an ``MCPJSONRPCError`` from a response payload."""
    raw_error = payload.get("error")
    if not isinstance(raw_error, dict):
        raise MCPProtocolError("JSON-RPC error field must be an object")
    try:
        error = JSONRPCError.from_dict(raw_error)
    except (KeyError, TypeError):
        raise MCPProtocolError("malformed JSON-RPC error object") from None
    if error.code == UNSUPPORTED_PROTOCOL_VERSION:
        data = error.data if isinstance(error.data, dict) else {}
        supported_raw = data.get("supported")
        requested_raw = data.get("requested")
        supported = (
            tuple(str(item) for item in supported_raw)
            if isinstance(supported_raw, list)
            else ()
        )
        requested = requested_raw if isinstance(requested_raw, str) else ""
        raise MCPUnsupportedVersionError(requested, supported)
    return MCPJSONRPCError(
        error,
        message=_scrub_text(error.message, secrets or []),
    )


def _modern_jsonrpc_error(body: str, secrets: list[str]) -> MCPError | None:
    """Return a recognized modern JSON-RPC error from an HTTP error body."""
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    raw_error = payload.get("error")
    if not isinstance(raw_error, dict):
        return None
    if raw_error.get("code") not in _MODERN_ERROR_CODES:
        return None
    return _jsonrpc_error(payload, secrets=secrets)


# ===================================================================
# 5. SSE READER
# ===================================================================


class _SSEStream:
    """Bounded SSE event reader over a streaming HTTP response.

    The reader uses the sibling ``sse`` line parser so field handling matches
    the rest of the library.  It tracks the last event id and retry interval
    exposed by the parser, including the priming event whose data is empty.
    """

    def __init__(self, response: StreamingResponse, max_bytes: int) -> None:
        self._response = response
        self._lines: AsyncIterator[str] = response.aiter_lines()
        self._parser = _SSEParser()
        self._max_bytes = max_bytes
        self._consumed = 0

    @property
    def last_event_id(self) -> str:
        """Last event id seen on the stream."""
        return self._parser.last_event_id

    @property
    def retry_ms(self) -> int | None:
        """Retry interval requested by the server, in milliseconds."""
        return self._parser.retry_interval

    def __aiter__(self) -> _SSEStream:
        return self

    async def __anext__(self) -> SSEEvent:
        while True:
            line = await self._lines.__anext__()
            self._consumed += len(line.encode("utf-8")) + 1
            if self._consumed > self._max_bytes:
                raise MCPResponseTooLargeError(
                    f"SSE stream exceeded the {self._max_bytes}-byte limit"
                )
            event = self._parser.feed_line(line)
            if event is not None:
                return event


def _decode_json_object(text: str) -> dict[str, Any]:
    """Decode one JSON object from a transport message."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        raise MCPProtocolError("transport message is not valid JSON") from None
    if not isinstance(value, dict):
        raise MCPProtocolError("JSON-RPC message must be a JSON object")
    return value


def _is_response(message: Mapping[str, Any]) -> bool:
    """Whether a decoded message is a JSON-RPC response."""
    return "method" not in message and ("result" in message or "error" in message)


def _own_cancellation(
    message: Mapping[str, Any], request_id: Any
) -> Mapping[str, Any] | None:
    """Return the params of a cancellation addressed to *request_id*.

    A server tears a ``subscriptions/listen`` stream down by sending
    ``notifications/cancelled`` with the listen request id.  The notification
    carries no subscription id in ``_meta``, so it is matched on ``requestId``
    alone.
    """
    if message.get("method") != "notifications/cancelled":
        return None
    params = message.get("params")
    if isinstance(params, Mapping) and str(params.get("requestId")) == str(request_id):
        return params
    return None


def _cancelled_pending_id(
    message: Mapping[str, Any], pending: Mapping[Any, Any]
) -> Any | None:
    """Return the key of *pending* a ``notifications/cancelled`` addresses.

    JSON-RPC ids may legally be an int or a string, and a server's echo of
    one does not always match the client's own type for the same logical
    id, so this compares by value (``str(a) == str(b)``) against every
    pending key rather than a direct ``in`` lookup.
    """
    if message.get("method") != "notifications/cancelled":
        return None
    params = message.get("params")
    if not isinstance(params, Mapping):
        return None
    cancelled_id = params.get("requestId")
    for pending_id in pending:
        if str(pending_id) == str(cancelled_id):
            return pending_id
    return None


def _message_subscription_id(message: Mapping[str, Any]) -> Any | None:
    """Return the subscription id a notification's ``params._meta`` carries.

    ``None`` means no ``_meta``, no ``params``, or no subscription-id key --
    callers that see ``None`` treat it as "not addressed to any
    subscription" rather than a malformed message.
    """
    params = message.get("params")
    if not isinstance(params, Mapping):
        return None
    meta = params.get("_meta")
    if not isinstance(meta, Mapping):
        return None
    return meta.get(SUBSCRIPTION_ID_META_KEY)


def _reply_for_server_request(
    message: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a reply for a server-initiated request, or ``None``.

    The client has no public API for answering arbitrary server requests, so
    ``ping`` gets the empty result the SDK sends and every other request gets
    ``-32601``.  Answering matters: a server that pings for liveness would
    otherwise wait until its own timeout and treat the client as gone.
    """
    if message.get("method") is None or message.get("id") is None:
        return None
    if message.get("method") == "ping":
        return {"jsonrpc": "2.0", "id": message["id"], "result": {}}
    return {
        "jsonrpc": "2.0",
        "id": message["id"],
        "error": {"code": -32601, "message": "method not found"},
    }


def _spawn_task(coro: Any, bucket: set[asyncio.Task[Any]]) -> None:
    """Run *coro* in the background and track it for shutdown."""
    task = asyncio.get_running_loop().create_task(coro)
    bucket.add(task)

    def _done(finished: asyncio.Task[Any]) -> None:
        bucket.discard(finished)
        if finished.cancelled():
            return
        try:
            finished.exception()
        except Exception:
            pass

    task.add_done_callback(_done)


def _validate_json_response(message: Mapping[str, Any], request_id: Any) -> None:
    """Reject a JSON reply that is not the response for *request_id*.

    Args:
        message: Decoded JSON body.
        request_id: Id of the request that produced the body.

    Raises:
        MCPProtocolError: The body is not a response or carries another id.
    """
    if "method" in message:
        raise MCPProtocolError(
            "expected a JSON-RPC response, got a request or notification"
        )
    if message.get("id") != request_id:
        raise MCPProtocolError("JSON-RPC response id does not match the request")


class Subscription:
    """An open ``subscriptions/listen`` SSE stream.

    The object is an async iterator over JSON-RPC notifications.  The
    acknowledgment is consumed by :meth:`MCPClient.subscribe` and exposed as
    :attr:`acknowledged`.  A final response ends the iteration cleanly.

    Attributes:
        requested: Notification filter sent to the server.
        acknowledged: Parsed acknowledgment, once received.
        cancelled: Whether the server ended the stream with a
            ``notifications/cancelled`` notification instead of a final
            response.
        cancel_reason: The ``reason`` from that notification, when present.
        closed: Whether the stream has completed or was closed.
    """

    def __init__(
        self,
        client: MCPClient,
        response: StreamingResponse,
        request_id: Any,
        *,
        requested: Mapping[str, Any],
        max_bytes: int,
    ) -> None:
        self._client = client
        self._response = response
        self._request_id = request_id
        self._stream = _SSEStream(response, max_bytes)
        self.requested = dict(requested)
        self.acknowledged: SubscriptionAcknowledgment | None = None
        self.cancelled = False
        self.cancel_reason: str | None = None
        self.closed = False

    def __aiter__(self) -> Subscription:
        return self

    async def __anext__(self) -> dict[str, Any]:
        while True:
            kind, message = await self._next_message()
            if kind == "acknowledged":
                continue
            try:
                self._client._handle_incoming(message)
            except Exception:
                logger.debug("MCP notification callback raised", exc_info=True)
            return message

    async def _next_message(self) -> tuple[str, dict[str, Any]]:
        """Read the next acknowledgment, notification or final response.

        Every terminal path closes the HTTP response before it raises, so the
        stream is released even when the caller stops iterating on an error.
        """
        try:
            while True:
                try:
                    event = await self._stream.__anext__()
                except StopAsyncIteration:
                    raise MCPSubscriptionError(
                        "subscription stream closed without a final response"
                    ) from None
                if not event.data.strip():
                    continue
                message = _decode_json_object(event.data)
                if _is_response(message):
                    if message.get("id") != self._request_id:
                        raise MCPSubscriptionError(
                            "subscription stream response id does not match"
                        )
                    if "error" in message:
                        raise _jsonrpc_error(
                            message,
                            secrets=self._client._transport._secrets(),
                        )
                    raise StopAsyncIteration
                method = message.get("method")
                if not isinstance(method, str):
                    raise MCPSubscriptionError(
                        "subscription stream message has no method"
                    )
                params = message.get("params")
                cancellation = _own_cancellation(message, self._request_id)
                if cancellation is not None:
                    self.cancelled = True
                    reason = cancellation.get("reason")
                    self.cancel_reason = reason if isinstance(reason, str) else None
                    raise StopAsyncIteration
                subscription_id = _message_subscription_id(message)
                if subscription_id is None:
                    continue
                if subscription_id != self._request_id:
                    raise MCPSubscriptionError(
                        "subscription notification has the wrong subscription id"
                    )
                if method == "notifications/subscriptions/acknowledged":
                    self.acknowledged = SubscriptionAcknowledgment.from_dict(
                        params if isinstance(params, Mapping) else {},
                        subscription_id=subscription_id,
                    )
                    return "acknowledged", message
                return "notification", message
        except Exception:
            try:
                await self.close()
            except Exception:
                logger.debug(
                    "failed to close an MCP subscription response", exc_info=True
                )
            raise

    async def _await_acknowledgment(self) -> None:
        """Consume messages until the server acknowledges the subscription."""
        while self.acknowledged is None:
            try:
                kind, _ = await self._next_message()
            except StopAsyncIteration:
                raise MCPSubscriptionError(
                    "subscription stream ended before the acknowledgment"
                ) from None
            if kind != "acknowledged":
                raise MCPSubscriptionError(
                    "server sent a notification before acknowledging the subscription"
                )

    async def close(self) -> None:
        """Close the subscription stream and release the HTTP response."""
        self.closed = True
        self._client._forget_subscription(self)
        await self._response.aclose()

    async def __aenter__(self) -> Subscription:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


# ===================================================================
# 6. TRANSPORTS
# ===================================================================


class _LegacyFallbackNeeded(Exception):
    """Internal signal: the initialize POST looks like an old server."""


class _LegacySession:
    """Legacy HTTP+SSE transport (protocol revision 2024-11-05).

    The client opens one long-lived ``GET`` stream.  The first event names
    the POST endpoint; JSON-RPC responses arrive on the stream, while client
    messages are sent with ``POST`` to that endpoint.  If the stream breaks,
    the client reconnects with ``Last-Event-ID`` up to
    ``reconnect_attempts`` times, honoring a ``retry:`` interval when the
    server sent one.
    """

    def __init__(
        self,
        client: AsyncClient,
        url: str,
        headers: dict[str, str],
        io_timeout: float,
        max_response_size: int,
        message_handler: Callable[[dict[str, Any]], None] | None,
        *,
        reconnect_attempts: int = 3,
        reconnect_delay: float = 1.0,
    ) -> None:
        self._client = client
        self._url = url
        self._headers = dict(headers)
        self._io_timeout = io_timeout
        self._max_response_size = max_response_size
        self._message_handler = message_handler
        self._reconnect_attempts = max(reconnect_attempts, 0)
        self._reconnect_delay = max(reconnect_delay, 0.0)
        self._endpoint: str | None = None
        self._response: StreamingResponse | None = None
        self._stream: _SSEStream | None = None
        self._task: asyncio.Task[None] | None = None
        self._pending: dict[Any, asyncio.Future[dict[str, Any]]] = {}
        self._background: set[asyncio.Task[Any]] = set()
        self._closed = False

    async def start(self) -> None:
        """Open the SSE stream, read the ``endpoint`` event and start reading.

        Raises:
            MCPTransportError: The server refuses or breaks the stream.
            MCPProtocolError: The first event is not a usable ``endpoint``.
            MCPHTTPError: The server answers with an error status.
        """
        await self._open_stream(require_endpoint=True)
        self._task = asyncio.create_task(self._reader_loop())

    async def _open_stream(
        self,
        *,
        require_endpoint: bool,
        last_event_id: str | None = None,
    ) -> None:
        """Open one SSE ``GET`` stream.

        On a fresh connection the first event must be ``endpoint``.  On a
        reconnect the ``Last-Event-ID`` header is sent and the server may
        replay ``endpoint`` or resume with ordinary events.
        """
        headers = dict(self._headers)
        headers["Accept"] = _SSE_CONTENT_TYPE
        if last_event_id:
            headers["Last-Event-ID"] = last_event_id
        response = await _open_stream(
            self._client,
            "GET",
            self._url,
            headers=headers,
            timeout=self._io_timeout,
        )
        try:
            if response.status_code == 405:
                raise MCPTransportError(
                    "server does not support the legacy HTTP+SSE transport"
                )
            if response.status_code >= 400:
                body = await _read_body_limited(response, 8192)
                raise MCPHTTPError(
                    response.status_code,
                    self._url,
                    reason="legacy SSE GET failed",
                    body=body,
                )
            content_type = _content_type(response)
            if content_type != _SSE_CONTENT_TYPE:
                raise MCPProtocolError(
                    "legacy SSE endpoint did not return text/event-stream"
                )
            stream = _SSEStream(response, self._max_response_size)
            if require_endpoint:
                try:
                    first = await stream.__anext__()
                except StopAsyncIteration:
                    raise MCPProtocolError(
                        "legacy SSE stream closed before the endpoint event"
                    ) from None
                except (asyncio.TimeoutError, HttpTimeoutError):
                    raise MCPTimeoutError("legacy SSE stream timed out") from None
                except (HttpConnectionError, OSError, HttpClientError) as exc:
                    raise MCPTransportError(
                        f"legacy SSE stream failed: {type(exc).__name__}"
                    ) from None
                if first.event != "endpoint" or not first.data:
                    raise MCPProtocolError(
                        "legacy SSE stream did not start with an endpoint event"
                    )
                self._set_endpoint(first.data)
        except Exception:
            await response.aclose()
            raise
        self._response = response
        self._stream = stream

    def _set_endpoint(self, target: str) -> None:
        """Resolve and validate the POST endpoint announced by the server."""
        endpoint = urljoin(self._url, target)
        if not _same_origin(self._url, endpoint):
            raise MCPProtocolError(
                "legacy SSE endpoint points to a different origin; "
                "refusing to send credentials there"
            )
        self._endpoint = _strip_userinfo(endpoint)

    async def _close_stream(self) -> None:
        """Release the current HTTP response, if any."""
        response = self._response
        self._response = None
        self._stream = None
        if response is not None:
            try:
                await response.aclose()
            except Exception:
                logger.debug("closing a legacy SSE response failed", exc_info=True)

    async def _reader_loop(self) -> None:
        """Dispatch messages from the SSE stream, reconnecting when allowed."""
        attempts = 0
        while not self._closed:
            stream = self._stream
            if stream is None:
                break
            interrupted = False
            try:
                async for event in stream:
                    if self._closed:
                        break
                    if event.event == "endpoint":
                        if event.data:
                            self._set_endpoint(event.data)
                        continue
                    if event.event not in ("", "message"):
                        continue
                    if not event.data.strip():
                        continue
                    try:
                        message = _decode_json_object(event.data)
                    except MCPProtocolError:
                        logger.debug(
                            "skipping a malformed legacy SSE event", exc_info=True
                        )
                        continue
                    self._dispatch(message)
                interrupted = not self._closed
            except asyncio.CancelledError:
                raise
            except Exception:
                interrupted = not self._closed
                if interrupted:
                    logger.debug("legacy SSE reader stopped", exc_info=True)
            if not interrupted or self._closed:
                break
            delay = self._reconnect_delay
            retry_ms = stream.retry_ms
            if retry_ms is not None:
                delay = max(retry_ms, 0) / 1000.0
            while attempts < self._reconnect_attempts:
                attempts += 1
                await asyncio.sleep(delay)
                try:
                    await self._close_stream()
                    await self._open_stream(
                        require_endpoint=False,
                        last_event_id=stream.last_event_id or None,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.debug("legacy SSE reconnect failed", exc_info=True)
                    continue
                break
            else:
                break
            attempts = 0
        self._closed = True
        self._fail_pending(
            MCPTransportError("legacy SSE stream closed before a response")
        )

    def _fail_pending(self, error: Exception) -> None:
        """Fail every in-flight request with *error*."""
        pending, self._pending = self._pending, {}
        for future in pending.values():
            if not future.done():
                future.set_exception(error)

    def _dispatch(self, message: dict[str, Any]) -> None:
        """Deliver a response to its waiter, or pass other messages on."""
        if _is_response(message):
            request_id = message.get("id")
            future = self._pending.pop(request_id, None)
            if future is not None and not future.done():
                future.set_result(message)
            else:
                logger.debug("ignoring a legacy response for an unknown request id")
            return
        cancelled_id = _cancelled_pending_id(message, self._pending)
        if cancelled_id is not None:
            future = self._pending.pop(cancelled_id, None)
            if future is not None and not future.done():
                reason = message.get("params", {}).get("reason")
                future.set_exception(
                    MCPRequestCancelled(reason if isinstance(reason, str) else None)
                )
            return
        reply = _reply_for_server_request(message)
        if reply is not None:
            _spawn_task(self.send(reply, expect_response=False), self._background)
            return
        self._notify_handler(message)

    def _notify_handler(self, message: dict[str, Any]) -> None:
        handler = self._message_handler
        if handler is None:
            return
        try:
            handler(message)
        except Exception:
            logger.debug("MCP message handler raised", exc_info=True)

    async def send(
        self,
        message: dict[str, Any],
        *,
        expect_response: bool,
    ) -> dict[str, Any] | None:
        """POST one message to the legacy endpoint."""
        if self._closed or self._endpoint is None:
            raise MCPTransportError("legacy HTTP+SSE session is closed")
        request_id = message.get("id")
        future: asyncio.Future[dict[str, Any]] | None = None
        if expect_response:
            future = asyncio.get_running_loop().create_future()
            self._pending[request_id] = future
        headers = dict(self._headers)
        headers["Accept"] = _JSON_CONTENT_TYPE
        headers["Content-Type"] = _JSON_CONTENT_TYPE
        body = json.dumps(
            message, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        try:
            response = await _open_stream(
                self._client,
                "POST",
                self._endpoint,
                headers=headers,
                data=body,
                timeout=self._io_timeout,
            )
            try:
                if response.status_code >= 400:
                    error_body = await _read_body_limited(response, 8192)
                    raise MCPHTTPError(
                        response.status_code,
                        self._endpoint,
                        reason="legacy POST failed",
                        body=error_body,
                    )
            finally:
                await response.aclose()
            if future is None:
                return None
            try:
                return await asyncio.wait_for(future, self._io_timeout)
            except asyncio.TimeoutError:
                raise MCPTimeoutError(
                    f"legacy SSE response timed out after {self._io_timeout}s"
                ) from None
        finally:
            if future is not None:
                self._pending.pop(request_id, None)

    async def close(self) -> None:
        """Close the SSE stream and stop the reader task.

        Pending requests fail before the reader is cancelled, so a caller
        blocked on a response is released even when the transport closes.
        """
        self._closed = True
        self._fail_pending(MCPTransportError("legacy HTTP+SSE session is closed"))
        background, self._background = self._background, set()
        for task in background:
            task.cancel()
        if background:
            await asyncio.gather(*background, return_exceptions=True)
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if self._response is not None:
            await self._response.aclose()
            self._response = None


class StdioTransport:
    """MCP stdio transport: newline-delimited JSON-RPC over a subprocess.

    The client starts the server as a child process and writes one JSON-RPC
    object per line to its stdin.  The server answers the same way on its
    stdout.  This is the framing the MCP standard defines for stdio: UTF-8
    text, no ``Content-Length`` header, no embedded raw newlines.  The
    server's stderr carries logs only and is never parsed as protocol.

    Shutdown follows the standard sequence: close stdin, give the server
    ``termination_timeout`` seconds to exit, then ``terminate()``, then
    ``kill()``.  Every wait is bounded, so a server that ignores EOF cannot
    hang the client.

    Platform behaviour differs in three places.  On Windows the executable is
    resolved through the ``PATHEXT`` script extensions, so ``npx`` starts
    ``npx.cmd``; the child gets ``CREATE_NO_WINDOW``; and a kill-on-close Job
    Object owns the process tree, so a grandchild does not survive its
    parent, with ``taskkill /T`` as the fallback.  Both ``terminate()`` and
    ``kill()`` are hard kills there.  Windows also needs the default
    ``ProactorEventLoop``, because ``create_subprocess_exec`` is unavailable
    on ``SelectorEventLoop``.  On POSIX the child starts in its own session
    and is signalled with ``SIGTERM``/``SIGKILL`` groups.

    Args:
        command: Executable to run, for example ``"npx"`` or ``"python"``.
        args: Command-line arguments for the executable.
        env: Extra environment variables, merged over the inherited set
            (POSIX: ``HOME``, ``LOGNAME``, ``PATH``, ``SHELL``, ``TERM``,
            ``USER``; the same list the official SDK inherits).
        cwd: Working directory for the child process.
        encoding: Text encoding used for both directions.
        encoding_error_handler: Codec error handler; ``"strict"`` rejects
            malformed bytes, ``"replace"`` and ``"ignore"`` do not.
        timeout: Default per-request timeout, in seconds.
        max_message_size: Longest accepted stdout line and the
            ``StreamReader`` buffer limit.  A longer line is a protocol
            error, not an unbounded allocation.
        stderr: File descriptor for the child's stderr.  ``None`` inherits
            the parent's stderr, which is the useful default for a CLI.
        termination_timeout: Grace period after stdin closes before
            ``terminate()``.
        kill_timeout: Grace period after ``terminate()`` before ``kill()``.
        message_handler: Optional callback for notifications and server
            requests received outside a response.

    Example::

        transport = StdioTransport("python", ["server.py"])
        client = MCPClient(None, _transport=transport)
        async with client:
            tools = await client.list_tools()

    Most callers should use :meth:`MCPClient.from_stdio` instead.
    """

    def __init__(
        self,
        command: str,
        args: Any = None,
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        encoding: str = "utf-8",
        encoding_error_handler: str = "strict",
        timeout: float = DEFAULT_IO_TIMEOUT,
        max_message_size: int = DEFAULT_MAX_RESPONSE_SIZE,
        stderr: int | None = None,
        termination_timeout: float = DEFAULT_STDIO_TERMINATION_TIMEOUT,
        kill_timeout: float = DEFAULT_STDIO_KILL_TIMEOUT,
        message_handler: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if not isinstance(command, str) or not command:
            raise ValueError("stdio command must be a non-empty string")
        arg_list = list(args) if args is not None else []
        if not all(isinstance(arg, str) for arg in arg_list):
            raise ValueError("stdio arguments must be strings")
        if env is not None and not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in env.items()
        ):
            raise ValueError("stdio env must map strings to strings")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_message_size <= 0:
            raise ValueError("max_message_size must be positive")
        if termination_timeout < 0 or kill_timeout < 0:
            raise ValueError("process timeouts must not be negative")
        self._command = command
        self._args = arg_list
        self._env = dict(env or {})
        self._cwd = cwd
        self._encoding = encoding
        self._encoding_error_handler = encoding_error_handler
        self._timeout = timeout
        self._max_message_size = max_message_size
        self._stderr = stderr
        self._termination_timeout = termination_timeout
        self._kill_timeout = kill_timeout
        self._message_handler = message_handler
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._pending: dict[Any, asyncio.Future[dict[str, Any]]] = {}
        self._background: set[asyncio.Task[Any]] = set()
        self._write_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._pgid: int | None = None
        self._job: _WindowsJob | None = None
        self._protocol_version: str | None = None
        self._closed = False

    @property
    def url(self) -> str:
        """Display name for the child process, with no environment values."""
        return f"stdio:{self._command}"

    @property
    def redacted_url(self) -> str:
        """Fully redacted transport description."""
        return self.url

    @property
    def session_id(self) -> str | None:
        """Session id; stdio has none."""
        return None

    @property
    def is_legacy(self) -> bool:
        """Whether the negotiated revision predates the modern protocol."""
        return not self.is_modern

    @property
    def is_modern(self) -> bool:
        """Whether ``initialize`` negotiated a modern revision."""
        return self._protocol_version in MODERN_PROTOCOL_VERSIONS

    @property
    def supports_discover(self) -> bool:
        """Whether ``server/discover`` can replace ``initialize``.

        stdio always uses the handshake: the official SDK sends no
        ``server/discover`` over stdio, and a local server that treats an
        unknown method as fatal would exit before answering ``initialize``.
        """
        return False

    @property
    def protocol_version(self) -> str | None:
        """Negotiated protocol version, if any."""
        return self._protocol_version

    @property
    def process_id(self) -> int | None:
        """PID of the running child, or ``None`` before start or after exit."""
        process = self._process
        if process is None or process.returncode is not None:
            return None
        return process.pid

    @property
    def is_running(self) -> bool:
        """Whether the child process is alive."""
        return self.process_id is not None

    def set_protocol_version(self, version: str) -> None:
        """Record the version negotiated during initialization."""
        self._protocol_version = version

    def reset_session(self) -> None:
        """Forget the negotiated version so a fresh handshake starts over."""
        self._protocol_version = None

    def set_message_handler(
        self, handler: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Install the callback that receives notifications and requests."""
        self._message_handler = handler

    def _secrets(self) -> list[str]:
        """Collect values to scrub from diagnostics.

        Stdio has no HTTP credentials.  Environment values whose names look
        sensitive are still scrubbed from error text.
        """
        secrets = []
        for name, value in self._env.items():
            if value and any(
                marker in name.lower() for marker in _SENSITIVE_HEADER_MARKERS
            ):
                secrets.append(value)
        return secrets

    def _environment(self) -> dict[str, str]:
        """Build the child environment: inherited set plus caller overrides."""
        inherited: dict[str, str] = {}
        for key in _STDIO_INHERITED_ENV_VARS:
            value = os.environ.get(key)
            if value is None or value.startswith("()"):
                continue
            inherited[key] = value
        inherited.update(self._env)
        return inherited

    def _spawn_options(self) -> tuple[str, dict[str, Any]]:
        """Return the executable to spawn and platform-specific options.

        Returns:
            A ``(command, options)`` pair for ``create_subprocess_exec``.
        """
        command = self._command
        options: dict[str, Any] = {}
        if sys.platform == "win32":
            command = _windows_executable(command)
            options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            options["start_new_session"] = True
        return command, options

    async def start(self) -> None:
        """Spawn the server process and start reading its stdout.

        Raises:
            MCPTransportError: The process could not be started.
        """
        if self._process is not None:
            return
        async with self._start_lock:
            if self._process is not None:
                return
            if self._closed:
                raise MCPTransportError("stdio transport is closed")
            command = self._command
            try:
                command, spawn_kwargs = self._spawn_options()
                self._process = await asyncio.create_subprocess_exec(
                    command,
                    *self._args,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=self._stderr,
                    cwd=self._cwd,
                    env=self._environment(),
                    limit=self._max_message_size + 1,
                    **spawn_kwargs,
                )
            except FileNotFoundError:
                raise MCPTransportError(
                    f"stdio server executable not found: {command!r}"
                ) from None
            except NotImplementedError:
                raise MCPTransportError(
                    "the running event loop does not support subprocesses; "
                    "on Windows use the default ProactorEventLoop"
                ) from None
            except (OSError, ValueError) as exc:
                raise MCPTransportError(
                    f"could not start the stdio server: {type(exc).__name__}: {exc}"
                ) from None
            if sys.platform != "win32":
                try:
                    self._pgid = os.getpgid(self._process.pid)
                except OSError:
                    self._pgid = None
            else:
                self._job = _start_windows_job(self._process.pid)
            self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        """Read newline-delimited messages until EOF or a framing error."""
        process = self._process
        if process is None or process.stdout is None:
            return
        stdout = process.stdout
        try:
            while True:
                try:
                    raw = await stdout.readline()
                except ValueError:
                    self._closed = True
                    self._fail_pending(
                        MCPProtocolError(
                            "stdio server sent a line longer than "
                            f"{self._max_message_size} bytes"
                        )
                    )
                    return
                if not raw:
                    self._closed = True
                    self._fail_pending(
                        MCPTransportError("stdio server closed its stdout")
                    )
                    return
                line = raw.strip()
                if not line:
                    continue
                try:
                    text = line.decode(self._encoding, self._encoding_error_handler)
                except UnicodeDecodeError:
                    self._fail_pending(
                        MCPProtocolError(f"stdio message is not valid {self._encoding}")
                    )
                    continue
                try:
                    message = json.loads(text)
                except ValueError:
                    self._fail_pending(
                        MCPProtocolError("stdio server sent invalid JSON")
                    )
                    continue
                if not isinstance(message, dict):
                    self._fail_pending(
                        MCPProtocolError(
                            "stdio message must be a JSON object, not "
                            f"{type(message).__name__}"
                        )
                    )
                    continue
                self._dispatch(message)
        except asyncio.CancelledError:
            raise
        except (ConnectionError, OSError):
            self._fail_pending(MCPTransportError("stdio server connection failed"))
        finally:
            self._fail_pending(MCPTransportError("stdio server stdout is closed"))

    def _dispatch(self, message: dict[str, Any]) -> None:
        """Deliver a response to its waiter, or pass other messages on."""
        if _is_response(message):
            request_id = message.get("id")
            future = self._pending.pop(request_id, None)
            if future is not None and not future.done():
                future.set_result(message)
            else:
                logger.debug("ignoring a stdio response for an unknown request id")
            return
        cancelled_id = _cancelled_pending_id(message, self._pending)
        if cancelled_id is not None:
            future = self._pending.pop(cancelled_id, None)
            if future is not None and not future.done():
                reason = message.get("params", {}).get("reason")
                future.set_exception(
                    MCPRequestCancelled(reason if isinstance(reason, str) else None)
                )
            return
        reply = _reply_for_server_request(message)
        if reply is not None:
            _spawn_task(self._write(reply), self._background)
            return
        handler = self._message_handler
        if handler is None:
            return
        try:
            handler(message)
        except Exception:
            logger.debug("MCP message handler raised", exc_info=True)

    def _fail_pending(self, error: Exception) -> None:
        """Fail every in-flight request with *error*."""
        pending, self._pending = self._pending, {}
        for future in pending.values():
            if not future.done():
                future.set_exception(error)

    async def _write(self, message: Mapping[str, Any]) -> None:
        """Write one JSON-RPC message as a single line.

        A timeout while draining means the line is queued but not yet
        flushed: the child can still receive it after the caller sees
        ``MCPTimeoutError``, so do not blindly retry a non-idempotent
        notification.
        """
        process = self._process
        if process is None or process.stdin is None:
            raise MCPTransportError("stdio transport is not started")
        if self._closed:
            raise MCPTransportError("stdio transport is closed")
        try:
            text = json.dumps(
                message,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"stdio message is not JSON serializable: {exc}") from None
        payload = (text + "\n").encode(self._encoding, self._encoding_error_handler)
        async with self._write_lock:
            try:
                process.stdin.write(payload)
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionError, OSError):
                raise MCPTransportError("stdio server closed its stdin") from None

    async def request(
        self,
        message: dict[str, Any],
        *,
        timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Send a JSON-RPC request and wait for its response.

        Args:
            message: Request object with an ``id``.
            timeout: Per-request timeout; defaults to the transport timeout.
            extra_headers: Ignored; stdio has no headers.  Accepted so the
                transport is interchangeable with the HTTP one.

        Returns:
            The raw response object.

        Raises:
            ValueError: The message has no ``id``.
            MCPTimeoutError: No response arrived in time.
            MCPTransportError: The process is gone or its stdin is closed.
        """
        await self.start()
        request_id = message.get("id")
        if request_id is None:
            raise ValueError("stdio request needs an 'id'; use notify() instead")
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[request_id] = future
        wait = timeout if timeout is not None else self._timeout
        try:
            return await asyncio.wait_for(
                self._write_and_wait(message, future),
                wait,
            )
        except asyncio.TimeoutError:
            raise MCPTimeoutError(
                f"MCP request {request_id!r} timed out after {wait}s"
            ) from None
        finally:
            self._pending.pop(request_id, None)

    async def _write_and_wait(
        self,
        message: dict[str, Any],
        future: asyncio.Future[dict[str, Any]],
    ) -> dict[str, Any]:
        """Write one request and wait for its response.

        Kept separate so a single ``asyncio.wait_for`` bounds both the write
        (a full pipe makes ``drain()`` block) and the response wait.
        """
        await self._write(message)
        return await future

    async def notify(
        self, message: dict[str, Any], *, timeout: float | None = None
    ) -> None:
        """Send a notification or a client response; no reply is expected."""
        await self.start()
        wait = timeout if timeout is not None else self._timeout
        try:
            await asyncio.wait_for(self._write(message), wait)
        except asyncio.TimeoutError:
            raise MCPTimeoutError(
                f"MCP notification timed out after {wait}s while writing"
            ) from None

    async def initialize(
        self, params: Mapping[str, Any]
    ) -> tuple[InitializeResult, Mapping[str, str]]:
        """Send ``initialize`` and decode the result.

        Args:
            params: ``initialize`` params object.

        Returns:
            The decoded result and an empty header map.
        """
        message = JSONRPCRequest(
            method="initialize", params=dict(params), id=next_id()
        ).to_dict()
        payload = await self.request(message)
        result = _result_payload(payload, secrets=self._secrets())
        return InitializeResult.from_dict(result), {}

    async def open_subscription(self, message: dict[str, Any]) -> Any:
        """Reject ``subscriptions/listen``: it needs the HTTP transport.

        Raises:
            MCPProtocolError: Always.
        """
        raise MCPProtocolError(
            "subscriptions/listen requires the Streamable HTTP transport"
        )

    async def close(self) -> None:
        """Close stdin, stop the server if needed, and fail pending requests.

        Idempotent and cancellation-safe: cleanup runs under a lock, so a
        cancelled ``close()`` releases it and a later call can finish.  Every
        wait is bounded, including ``stdin.wait_closed()``, which otherwise
        blocks forever when the child stopped reading its pipe.
        """
        async with self._close_lock:
            self._closed = True
            self._fail_pending(MCPTransportError("stdio transport is closed"))
            process = self._process
            if process is None:
                return
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except (OSError, ValueError):
                    pass
            await self._wait_for_exit(process, self._termination_timeout)
            if process.returncode is None:
                await self._signal_process(process, force=False)
                await self._wait_for_exit(process, self._kill_timeout)
            elif sys.platform != "win32" and self._pgid is not None:
                self._signal_group(force=False)
            if process.returncode is None:
                await self._signal_process(process, force=True)
                await self._wait_for_exit(process, self._kill_timeout)
            if process.stdin is not None:
                await self._wait_for_closed(process.stdin, self._kill_timeout)
            if self._job is not None:
                job, self._job = self._job, None
                job.terminate()
            self._process = None
            background, self._background = self._background, set()
            for task in background:
                task.cancel()
            if background:
                await asyncio.gather(*background, return_exceptions=True)
            reader = self._reader_task
            self._reader_task = None
            if reader is not None:
                reader.cancel()
                try:
                    await reader
                except (asyncio.CancelledError, Exception):
                    pass
            self._fail_pending(MCPTransportError("stdio transport is closed"))

    async def _signal_process(
        self, process: asyncio.subprocess.Process, *, force: bool
    ) -> None:
        """Signal the child, or its whole process tree.

        POSIX starts the child in its own session, so a launcher such as
        ``npx`` does not leave a grandchild holding the pipes after the
        wrapper is signalled.  Windows has no process-group kill, so a Job
        Object owns the tree and ``taskkill /T`` is the fallback when the job
        could not be created.  Both ``terminate()`` and ``kill()`` are hard
        kills there, so *force* only changes the POSIX signal.
        """
        if sys.platform == "win32":
            job, self._job = self._job, None
            if job is not None:
                job.terminate()
                return
            await self._kill_windows_tree(process.pid)
            if process.returncode is None:
                try:
                    process.kill()
                except (ProcessLookupError, OSError):
                    pass
            return
        if self._signal_group(force=force):
            return
        action = process.kill if force else process.terminate
        try:
            action()
        except (ProcessLookupError, OSError):
            pass

    def _signal_group(self, *, force: bool) -> bool:
        """Signal the saved process group; return whether it existed."""
        if self._pgid is None:
            return False
        sig = signal.SIGKILL if force else signal.SIGTERM
        try:
            os.killpg(self._pgid, sig)
            return True
        except (ProcessLookupError, PermissionError, OSError):
            return False

    @staticmethod
    async def _kill_windows_tree(pid: int) -> None:
        """Terminate a Windows process and its descendants with ``taskkill``."""
        command = ["taskkill", "/F", "/T", "/PID", str(pid)]
        try:
            await asyncio.to_thread(
                subprocess.run,
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    @staticmethod
    async def _wait_for_exit(
        process: asyncio.subprocess.Process, timeout: float
    ) -> None:
        """Wait up to *timeout* seconds for the process to exit."""
        try:
            await asyncio.wait_for(process.wait(), timeout)
        except asyncio.TimeoutError:
            pass

    @staticmethod
    async def _wait_for_closed(writer: Any, timeout: float) -> None:
        """Wait up to *timeout* seconds for a stream writer to close."""
        try:
            await asyncio.wait_for(writer.wait_closed(), timeout)
        except (asyncio.TimeoutError, AttributeError, OSError, ValueError):
            pass

    def __repr__(self) -> str:
        """Return the command line with no environment values."""
        args = " ".join([self._command, *self._args])
        return f"<StdioTransport command={args!r} running={self.is_running}>"


class StreamableHTTPTransport:
    """MCP Streamable HTTP transport with a legacy HTTP+SSE fallback.

    The transport sends every client message as one ``POST`` to the MCP
    endpoint.  A request may be answered by a single JSON object or by an
    SSE stream; notifications and responses are accepted with ``202``.

    Args:
        url: Absolute MCP endpoint URL.  Userinfo is stripped and, when no
            ``Authorization`` header is supplied, converted to basic auth.
        headers: Caller-supplied headers, for example ``Authorization``.
        timeout: Timeout for each HTTP read/write operation.
        max_response_size: Cap on a JSON body or an SSE stream.
        follow_redirects: Whether ``httpclient`` follows redirects.
        max_redirects: Redirect limit used when following is enabled.
        verify: Whether to verify TLS certificates.
        resolve_to: Optional IP address or addresses to pin the connection to.
        proxy: Optional proxy URL.  Cannot be combined with ``resolve_to``.
        uds: Optional Unix domain socket path to connect through instead of
            TCP.  The URL still provides ``Host`` and the endpoint path.
            Cannot be combined with ``proxy``.
        auth: Optional ``httpclient`` auth object or ``(user, password)``.
        message_handler: Optional callback for notifications and server
            requests received while waiting for a response.
        allow_legacy: Whether ``initialize`` may fall back to HTTP+SSE.
        force_legacy: Whether to use HTTP+SSE from the first request, with
            no Streamable HTTP attempt.  ``allow_legacy`` has no effect when
            this is set.
        sse_reconnect_attempts: How many times a broken HTTP+SSE stream is
            reopened with ``Last-Event-ID``.  ``0`` disables reconnection.
        sse_reconnect_delay: Default seconds between reconnection attempts
            when the server sent no ``retry:`` interval.
    """

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_IO_TIMEOUT,
        max_response_size: int = DEFAULT_MAX_RESPONSE_SIZE,
        follow_redirects: bool = True,
        max_redirects: int = 10,
        verify: bool = True,
        resolve_to: Any = None,
        proxy: str | None = None,
        uds: str | None = None,
        auth: Any = None,
        message_handler: Callable[[dict[str, Any]], None] | None = None,
        allow_legacy: bool = True,
        force_legacy: bool = False,
        sse_reconnect_attempts: int = 3,
        sse_reconnect_delay: float = 1.0,
    ) -> None:
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError("MCP endpoint URL must be absolute")
        self._url_with_userinfo = url
        self._url = _strip_userinfo(url)
        self._headers = dict(headers or {})
        self._timeout = timeout
        self._max_response_size = max_response_size
        self._message_handler = message_handler
        self._allow_legacy = allow_legacy
        self._force_legacy = force_legacy
        self._sse_reconnect_attempts = max(sse_reconnect_attempts, 0)
        self._sse_reconnect_delay = max(sse_reconnect_delay, 0.0)
        self._session_id: str | None = None
        self._protocol_version: str | None = None
        self._legacy: _LegacySession | None = None
        self._closed = False
        self._background: set[asyncio.Task[Any]] = set()
        if auth is None and parsed.username is not None:
            if not any(_is_sensitive_header(name) for name in self._headers):
                auth = (unquote(parsed.username), unquote(parsed.password or ""))
        self._auth = auth
        self._client = AsyncClient(
            timeout=timeout,
            max_redirects=max_redirects,
            follow_redirects=follow_redirects,
            verify=verify,
            auth=auth,
            proxy=proxy,
            resolve_to=resolve_to,
            uds=uds,
            max_response_size=max_response_size,
        )

    @property
    def url(self) -> str:
        """Request URL with userinfo removed."""
        return self._url

    @property
    def redacted_url(self) -> str:
        """Fully redacted URL for display."""
        return redact_url(self._url_with_userinfo)

    @property
    def session_id(self) -> str | None:
        """Current MCP session id, if any."""
        return self._session_id

    @property
    def protocol_version(self) -> str | None:
        """Negotiated protocol version, if any."""
        return self._protocol_version

    @property
    def is_legacy(self) -> bool:
        """Whether the legacy HTTP+SSE transport is in use."""
        return self._legacy is not None

    @property
    def is_modern(self) -> bool:
        """Whether the negotiated revision is stateless (no session)."""
        return self._protocol_version in MODERN_PROTOCOL_VERSIONS

    @property
    def supports_discover(self) -> bool:
        """Whether ``server/discover`` is the way to negotiate here."""
        return True

    def set_protocol_version(self, version: str) -> None:
        """Record the version negotiated during initialization."""
        self._protocol_version = version

    def reset_session(self) -> None:
        """Forget the current session so a fresh ``initialize`` starts one."""
        self._session_id = None
        self._protocol_version = None

    def _secrets(self) -> list[str]:
        """Collect credential values to scrub from diagnostics."""
        secrets: list[str] = []
        for name, value in self._headers.items():
            if _is_sensitive_header(name) and value:
                secrets.append(str(value))
        if isinstance(self._auth, tuple) and len(self._auth) == 2:
            secrets.append(str(self._auth[1]))
        if self._session_id:
            secrets.append(self._session_id)
        try:
            password = urlparse(self._url_with_userinfo).password
        except ValueError:
            password = None
        if password:
            secrets.append(unquote(password))
        return [secret for secret in secrets if secret]

    def _request_headers(
        self,
        *,
        accept: str,
        content_type: str | None = None,
        extra: Mapping[str, str] | None = None,
        method: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, str]:
        """Build per-request headers, including session and version."""
        headers = dict(self._headers)
        if extra:
            headers.update(extra)
        headers["Accept"] = accept
        if content_type is not None:
            headers["Content-Type"] = content_type
        if self._session_id and not self.is_modern:
            headers["MCP-Session-Id"] = self._session_id
        if self._protocol_version:
            headers["MCP-Protocol-Version"] = self._protocol_version
        if self.is_modern and method:
            headers["Mcp-Method"] = method
            name_key = {
                "tools/call": "name",
                "prompts/get": "name",
                "resources/read": "uri",
            }.get(method)
            if name_key is not None and params is not None:
                name = params.get(name_key)
                if isinstance(name, str):
                    headers["Mcp-Name"] = _encode_header_value(name)
        return headers

    def _capture_session(self, response: StreamingResponse) -> None:
        """Capture a session id from response headers."""
        if self.is_modern:
            return
        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id

    def _http_error(
        self,
        status: int,
        url: str,
        *,
        reason: str = "",
        body: str = "",
    ) -> MCPHTTPError:
        """Build an HTTP error with credentials scrubbed from the body."""
        secrets = self._secrets()
        return MCPHTTPError(
            status,
            url,
            reason=_scrub_text(reason, secrets),
            body=_scrub_text(body, secrets),
        )

    async def initialize(
        self, params: Mapping[str, Any]
    ) -> tuple[InitializeResult, Mapping[str, str]]:
        """Send ``initialize`` and return the decoded result and headers.

        If the server rejects the POST with 400, 404 or 405 and legacy
        fallback is enabled, the transport switches to HTTP+SSE and retries
        there, as the specification's backwards-compatibility rule requires.

        Args:
            params: ``initialize`` params object.

        Returns:
            The decoded result and the response headers.

        Raises:
            MCPHTTPError: The server answered with an error status.
            MCPProtocolError: The result is not a valid initialize result.
        """
        message = JSONRPCRequest(
            method="initialize", params=dict(params), id=next_id()
        ).to_dict()
        if self._force_legacy and not self.is_legacy:
            await self._start_legacy()
        if self.is_legacy:
            payload = await self._send_legacy(message, expect_response=True)
            if payload is None:
                raise MCPTransportError("legacy initialize returned no response")
            result = _result_payload(payload, secrets=self._secrets())
            return InitializeResult.from_dict(result), {}
        try:
            payload, headers = await self._post(
                message,
                expect_response=True,
                allow_fallback=self._allow_legacy and not self.is_legacy,
            )
        except _LegacyFallbackNeeded:
            await self._start_legacy()
            payload = await self._send_legacy(message, expect_response=True)
            if payload is None:
                raise MCPTransportError("legacy initialize returned no response")
            headers = {}
        result = _result_payload(payload, secrets=self._secrets())
        return InitializeResult.from_dict(result), headers

    async def _start_legacy(self) -> None:
        """Switch to the legacy HTTP+SSE transport."""
        if self._legacy is not None:
            return
        legacy = _LegacySession(
            self._client,
            self._url,
            self._headers,
            self._timeout,
            self._max_response_size,
            self._message_handler,
            reconnect_attempts=self._sse_reconnect_attempts,
            reconnect_delay=self._sse_reconnect_delay,
        )
        await legacy.start()
        self._legacy = legacy

    async def _send_legacy(
        self, message: dict[str, Any], *, expect_response: bool
    ) -> dict[str, Any] | None:
        """Send a message through the active legacy session."""
        if self._legacy is None:
            raise MCPTransportError("legacy transport is not active")
        payload = await self._legacy.send(message, expect_response=expect_response)
        if expect_response and payload is None:
            raise MCPTransportError("legacy transport returned no response")
        return payload

    async def request(
        self,
        message: dict[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Send a JSON-RPC request and return its response payload."""
        if self._closed:
            raise MCPTransportError("MCP transport is closed")
        if self.is_legacy:
            payload = await self._send_legacy(message, expect_response=True)
            if payload is None:
                raise MCPTransportError("legacy transport returned no response")
            return payload
        payload, _ = await self._post(
            message,
            expect_response=True,
            extra_headers=extra_headers,
        )
        return payload

    async def notify(self, message: dict[str, Any]) -> None:
        """Send a JSON-RPC notification or response."""
        if self.is_legacy:
            await self._send_legacy(message, expect_response=False)
            return
        if self.is_modern:
            raise MCPProtocolError(
                "modern MCP has no client-to-server notifications over HTTP"
            )
        await self._post(message, expect_response=False)

    async def _post(
        self,
        message: dict[str, Any],
        *,
        expect_response: bool,
        allow_fallback: bool = False,
        extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[dict[str, Any], Mapping[str, str]]:
        """POST one message and decode the reply.

        Args:
            message: JSON-RPC message to send.
            expect_response: Whether the message is a request.
            allow_fallback: Whether a 400/404/405 answer may trigger legacy
                fallback.
            extra_headers: Additional request headers, such as
                ``Mcp-Param-*`` values.

        Returns:
            The response payload (empty for notifications) and headers.
        """
        body = json.dumps(
            message, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        headers = self._request_headers(
            accept=f"{_JSON_CONTENT_TYPE}, {_SSE_CONTENT_TYPE}",
            content_type=_JSON_CONTENT_TYPE,
            method=message.get("method"),
            params=message.get("params"),
            extra=extra_headers,
        )
        try:
            response = await self._client.request(
                "POST",
                self._url,
                headers=headers,
                data=body,
                stream=True,
                timeout=self._timeout,
            )
        except (asyncio.TimeoutError, HttpTimeoutError):
            raise MCPTimeoutError("timed out sending an MCP request") from None
        except TooManyRedirects:
            raise MCPTransportError("MCP endpoint redirected too many times") from None
        except (HttpConnectionError, OSError) as exc:
            raise MCPTransportError(
                f"could not reach the MCP endpoint: {type(exc).__name__}"
            ) from None
        except ResponseTooLargeError:
            raise MCPResponseTooLargeError(
                "MCP response exceeded the size limit"
            ) from None
        except HttpClientError as exc:
            raise MCPTransportError(
                f"MCP transport failed: {type(exc).__name__}"
            ) from None

        response = _require_streaming(response)
        self._capture_session(response)
        try:
            if response.status_code == 404 and self._session_id and not self.is_modern:
                raise MCPSessionExpired(
                    404,
                    self._url,
                    reason="MCP session expired",
                )
            if response.status_code >= 400:
                error_body = await _read_body_limited(response, 8192)
                modern_error = _modern_jsonrpc_error(error_body, self._secrets())
                if modern_error is not None:
                    raise modern_error
                if (
                    allow_fallback
                    and not self.is_modern
                    and response.status_code in (400, 404, 405)
                ):
                    raise _LegacyFallbackNeeded
                raise self._http_error(
                    response.status_code,
                    self._url,
                    reason=response.headers.get("reason", "") or "",
                    body=error_body,
                )
            if not expect_response:
                await response.aclose()
                return {}, response.headers
            content_type = _content_type(response)
            if content_type == _SSE_CONTENT_TYPE:
                payload = await self._read_sse_response(
                    response,
                    request_id=message.get("id"),
                    resumable=not self.is_modern,
                )
                return payload, response.headers
            if content_type == _JSON_CONTENT_TYPE or content_type.endswith("+json"):
                text = await _read_body_limited(response, self._max_response_size)
                payload = _decode_json_object(text)
                _validate_json_response(payload, message.get("id"))
                return payload, response.headers
            if response.status_code == 202:
                raise MCPProtocolError("server returned 202 for a JSON-RPC request")
            text = await _read_body_limited(response, self._max_response_size)
            if not text.strip():
                raise MCPProtocolError("server returned an empty response")
            payload = _decode_json_object(text)
            _validate_json_response(payload, message.get("id"))
            return payload, response.headers
        finally:
            await response.aclose()

    async def open_subscription(
        self,
        message: dict[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> StreamingResponse:
        """POST a ``subscriptions/listen`` request and return its SSE stream.

        Args:
            message: JSON-RPC request for ``subscriptions/listen``.
            extra_headers: Additional request headers.

        Returns:
            An open streaming response with ``text/event-stream`` content.

        Raises:
            MCPCapabilityError: The negotiated revision is not modern.
            MCPHTTPError: The server rejected the request.
            MCPProtocolError: The server did not return an SSE stream.
        """
        if not self.is_modern:
            raise MCPCapabilityError(
                "subscriptions/listen requires the modern stateless protocol"
            )
        body = json.dumps(
            message, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        headers = self._request_headers(
            accept=_SSE_CONTENT_TYPE,
            content_type=_JSON_CONTENT_TYPE,
            method=message.get("method"),
            params=message.get("params"),
            extra=extra_headers,
        )
        try:
            response = await self._client.request(
                "POST",
                self._url,
                headers=headers,
                data=body,
                stream=True,
                timeout=self._timeout,
            )
        except (asyncio.TimeoutError, HttpTimeoutError):
            raise MCPTimeoutError("timed out opening an MCP subscription") from None
        except TooManyRedirects:
            raise MCPTransportError(
                "MCP subscription endpoint redirected too many times"
            ) from None
        except (HttpConnectionError, OSError) as exc:
            raise MCPTransportError(
                f"could not reach the MCP endpoint: {type(exc).__name__}"
            ) from None
        except ResponseTooLargeError:
            raise MCPResponseTooLargeError(
                "MCP subscription response exceeded the size limit"
            ) from None
        except HttpClientError as exc:
            raise MCPTransportError(
                f"MCP subscription failed: {type(exc).__name__}"
            ) from None
        response = _require_streaming(response)
        try:
            if response.status_code >= 400:
                error_body = await _read_body_limited(response, 8192)
                modern_error = _modern_jsonrpc_error(error_body, self._secrets())
                if modern_error is not None:
                    raise modern_error
                raise self._http_error(
                    response.status_code,
                    self._url,
                    reason=response.headers.get("reason", "") or "",
                    body=error_body,
                )
            if _content_type(response) != _SSE_CONTENT_TYPE:
                raise MCPProtocolError(
                    "subscriptions/listen did not return text/event-stream"
                )
        except BaseException:
            await response.aclose()
            raise
        return response

    async def _read_sse_response(
        self,
        response: StreamingResponse,
        *,
        request_id: Any,
        resumable: bool = True,
    ) -> dict[str, Any]:
        """Read SSE events until the response for *request_id* arrives.

        Server messages received before the response are passed to the
        configured message handler.  If the stream closes without a response
        and the server supplied event ids, one resumption ``GET`` is made
        with ``Last-Event-ID``.  Modern revisions are not resumable; a broken
        stream raises so the caller can re-issue the request with a new id.

        Args:
            response: Open SSE response.
            request_id: Id of the request being awaited.
            resumable: Whether ``Last-Event-ID`` resumption is allowed.

        Returns:
            The matching JSON-RPC response.
        """
        stream = _SSEStream(response, self._max_response_size)
        async for event in stream:
            if not event.data.strip():
                continue
            message = _decode_json_object(event.data)
            if _is_response(message):
                if message.get("id") != request_id:
                    logger.debug("ignoring an SSE response for another request id")
                    continue
                return message
            self._dispatch_incoming(message)
        last_event_id = stream.last_event_id
        if resumable and request_id is not None and last_event_id:
            return await self._resume_sse(
                request_id,
                last_event_id,
                retry_ms=stream.retry_ms,
            )
        raise MCPStreamError("SSE stream closed before the response arrived")

    async def _resume_sse(
        self,
        request_id: Any,
        last_event_id: str,
        *,
        retry_ms: int | None,
    ) -> dict[str, Any]:
        """Resume a broken request SSE stream with ``Last-Event-ID``."""
        if retry_ms:
            await asyncio.sleep(retry_ms / 1000.0)
        headers = self._request_headers(
            accept=_SSE_CONTENT_TYPE,
            extra={"Last-Event-ID": last_event_id},
        )
        try:
            response = await self._client.request(
                "GET",
                self._url,
                headers=headers,
                stream=True,
                timeout=self._timeout,
            )
        except (asyncio.TimeoutError, HttpTimeoutError):
            raise MCPTimeoutError("timed out resuming the MCP stream") from None
        except (HttpConnectionError, OSError) as exc:
            raise MCPTransportError(
                f"could not resume the MCP stream: {type(exc).__name__}"
            ) from None
        except HttpClientError as exc:
            raise MCPTransportError(
                f"MCP stream resume failed: {type(exc).__name__}"
            ) from None
        response = _require_streaming(response)
        try:
            if response.status_code == 405:
                raise MCPTransportError(
                    "server closed the SSE stream and does not support resumption"
                )
            if response.status_code >= 400:
                error_body = await _read_body_limited(response, 8192)
                raise self._http_error(
                    response.status_code,
                    self._url,
                    reason="MCP stream resume failed",
                    body=error_body,
                )
            if _content_type(response) != _SSE_CONTENT_TYPE:
                raise MCPProtocolError(
                    "resumed MCP stream did not return text/event-stream"
                )
            stream = _SSEStream(response, self._max_response_size)
            async for event in stream:
                if not event.data.strip():
                    continue
                message = _decode_json_object(event.data)
                if _is_response(message):
                    if message.get("id") != request_id:
                        logger.debug(
                            "ignoring a resumed SSE response for another request id"
                        )
                        continue
                    return message
                self._dispatch_incoming(message)
        finally:
            await response.aclose()
        raise MCPStreamError("resumed SSE stream closed before the response arrived")

    def _dispatch_incoming(self, message: dict[str, Any]) -> None:
        """Answer a server request, or pass a notification to the handler.

        Server-initiated requests (``ping`` and anything else with an ``id``)
        are answered with a ``POST`` of the reply, as on the other transports.
        """
        reply = _reply_for_server_request(message)
        if reply is not None:
            _spawn_task(self._post_reply(reply), self._background)
            return
        handler = self._message_handler
        if handler is None:
            return
        try:
            handler(message)
        except Exception:
            logger.debug("MCP message handler raised", exc_info=True)

    async def _post_reply(self, reply: dict[str, Any]) -> None:
        """POST a reply to a server-initiated request.  Failures are logged."""
        try:
            await self._post(reply, expect_response=False)
        except Exception:
            logger.debug("could not send a reply to a server request", exc_info=True)

    async def close(self) -> None:
        """Close the session and the underlying HTTP resources."""
        if self._closed:
            return
        self._closed = True
        background, self._background = self._background, set()
        for task in background:
            task.cancel()
        if background:
            await asyncio.gather(*background, return_exceptions=True)
        try:
            if self._legacy is not None:
                await self._legacy.close()
                self._legacy = None
            elif self._session_id and not self.is_modern:
                await self._delete_session()
        finally:
            await self._client.aclose()

    async def _delete_session(self) -> None:
        """Send ``DELETE`` for the current session.  Ignore 404 and 405."""
        headers = self._request_headers(accept=_JSON_CONTENT_TYPE)
        try:
            response = await self._client.request(
                "DELETE",
                self._url,
                headers=headers,
                stream=True,
                timeout=self._timeout,
            )
            response = _require_streaming(response)
            await response.aclose()
        except Exception:
            logger.debug("MCP session DELETE failed", exc_info=True)

    def __repr__(self) -> str:
        """Return a representation with no credentials or session id."""
        return (
            f"<StreamableHTTPTransport url={self.redacted_url!r} "
            f"legacy={self.is_legacy} closed={self._closed}>"
        )


async def _read_body_limited(response: StreamingResponse, limit: int) -> str:
    """Read a streaming response body, enforcing *limit* bytes."""
    content_length = response.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > limit:
                raise MCPResponseTooLargeError(
                    f"response body exceeded the {limit}-byte limit"
                )
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > limit:
            raise MCPResponseTooLargeError(
                f"response body exceeded the {limit}-byte limit"
            )
        chunks.append(chunk)
    return b"".join(chunks).decode("utf-8", errors="replace")


def _content_type(response: StreamingResponse) -> str:
    """Return the lower-case media type of a response."""
    raw = response.headers.get("content-type") or ""
    return raw.split(";", 1)[0].strip().lower()


def _require_streaming(response: Any) -> StreamingResponse:
    """Assert that an HTTP response is a streaming response."""
    if not isinstance(response, StreamingResponse):
        raise MCPTransportError("expected a streaming HTTP response")
    return response


async def _open_stream(
    client: AsyncClient,
    method: str,
    url: str,
    **kwargs: Any,
) -> StreamingResponse:
    """Open a streaming HTTP response, mapping transport errors."""
    try:
        response = await client.request(method, url, stream=True, **kwargs)
    except (asyncio.TimeoutError, HttpTimeoutError):
        raise MCPTimeoutError(f"MCP {method} request timed out") from None
    except TooManyRedirects:
        raise MCPTransportError("MCP endpoint redirected too many times") from None
    except (HttpConnectionError, OSError) as exc:
        raise MCPTransportError(f"MCP {method} failed: {type(exc).__name__}") from None
    except ResponseTooLargeError:
        raise MCPResponseTooLargeError("MCP response exceeded the size limit") from None
    except HttpClientError as exc:
        raise MCPTransportError(f"MCP {method} failed: {type(exc).__name__}") from None
    return _require_streaming(response)


def _result_payload(
    payload: Mapping[str, Any], *, secrets: list[str] | None = None
) -> dict[str, Any]:
    """Return the ``result`` object or raise the matching error."""
    if not isinstance(payload, Mapping):
        raise MCPProtocolError("JSON-RPC response must be an object")
    if "error" in payload:
        raise _jsonrpc_error(payload, secrets=secrets)
    result = payload.get("result")
    if not isinstance(result, dict):
        raise MCPProtocolError("JSON-RPC response is missing an object result")
    return result


# ===================================================================
# 7. MCP CLIENT
# ===================================================================


class MCPClient:
    """Asynchronous MCP client for HTTP and stdio transports.

    The client speaks the modern stateless protocol (``2026-07-28`` and
    later) by default: each request carries protocol version, client info and
    capabilities in ``_meta``, and ``server/discover`` supplies server
    identity and capabilities.  When the server is older, the client falls
    back to the ``initialize`` handshake and, when needed, the legacy
    HTTP+SSE transport.

    The client never refetches tools on its own; a
    ``notifications/tools/list_changed`` message sets :attr:`tools_changed`
    and optionally calls a callback.

    Args:
        url: Absolute MCP endpoint URL.  ``None`` is only valid together
            with a pre-built transport, as used by :meth:`from_stdio`.
        headers: Caller-supplied headers, for example ``Authorization``.
        timeout: Total timeout for each MCP operation, in seconds.
        io_timeout: Timeout for each underlying HTTP read/write.  Defaults
            to ``timeout``.
        max_response_size: Cap on a JSON body or an SSE stream.
        max_pagination_rounds: Maximum ``tools/list`` pages to follow.
        follow_redirects: Whether ``httpclient`` follows redirects.
        max_redirects: Redirect limit used when following is enabled.
        verify: Whether to verify TLS certificates.
        resolve_to: Optional IP address or addresses to pin the connection to.
        proxy: Optional proxy URL.  Cannot be combined with ``resolve_to``.
        uds: Optional Unix domain socket path to connect through instead of
            TCP; the URL still provides ``Host`` and the endpoint path.
            Cannot be combined with ``proxy``.
        auth: Optional ``httpclient`` auth object or ``(user, password)``.
        client_info: Client implementation info sent to the server.
        capabilities: Client capabilities sent to the server.
        protocol_version: Version offered first.  A modern version selects
            the stateless protocol; a handshake version selects ``initialize``.
        allow_legacy: Whether to fall back to the initialize handshake and
            the legacy HTTP+SSE transport.
        transport: ``"auto"`` (default) probes Streamable HTTP and may fall
            back to the initialize handshake or HTTP+SSE.  ``"sse"`` uses the
            legacy HTTP+SSE transport from the first request and defaults
            the offered version to ``2024-11-05``.
        sse_reconnect_attempts: How many times a broken HTTP+SSE stream is
            reopened with ``Last-Event-ID``.  ``0`` disables reconnection.
        sse_reconnect_delay: Default seconds between reconnection attempts
            when the server sent no ``retry:`` interval.
        default_log_level: Optional deprecated request ``logLevel`` value sent
            in every modern request's ``_meta``.
        on_tools_changed: Optional callback invoked on ``tools/list_changed``.
            The callback may be synchronous or return an awaitable.
        on_resources_changed: Optional callback invoked on
            ``resources/list_changed``.
        on_prompts_changed: Optional callback invoked on
            ``prompts/list_changed``.

    Example::

        async with MCPClient("https://example.com/mcp") as client:
            tools = await client.list_tools()
            result = await client.call_tool(tools[0].name, {"city": "Paris"})
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        io_timeout: float | None = None,
        max_response_size: int = DEFAULT_MAX_RESPONSE_SIZE,
        max_pagination_rounds: int = DEFAULT_MAX_PAGINATION_ROUNDS,
        follow_redirects: bool = True,
        max_redirects: int = 10,
        verify: bool = True,
        resolve_to: Any = None,
        proxy: str | None = None,
        uds: str | None = None,
        auth: Any = None,
        client_info: Implementation | None = None,
        capabilities: ClientCapabilities | None = None,
        protocol_version: str = LATEST_PROTOCOL_VERSION,
        allow_legacy: bool = True,
        transport: str = "auto",
        sse_reconnect_attempts: int = 3,
        sse_reconnect_delay: float = 1.0,
        default_log_level: str | None = None,
        on_tools_changed: Callable[[], Any] | None = None,
        on_resources_changed: Callable[[], Any] | None = None,
        on_prompts_changed: Callable[[], Any] | None = None,
        _transport: Any = None,
    ) -> None:
        if transport not in ("auto", "sse"):
            raise ValueError("transport must be 'auto' or 'sse'")
        if transport == "sse" and protocol_version == LATEST_PROTOCOL_VERSION:
            protocol_version = LEGACY_PROTOCOL_VERSION
        if transport == "sse" and protocol_version in MODERN_PROTOCOL_VERSIONS:
            raise ValueError(
                "the legacy HTTP+SSE transport does not support the modern "
                f"protocol version {protocol_version!r}"
            )
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_pagination_rounds <= 0:
            raise ValueError("max_pagination_rounds must be positive")
        if default_log_level is not None and default_log_level not in LOG_LEVELS:
            raise ValueError(
                f"unsupported log level {default_log_level!r}; "
                f"supported: {', '.join(LOG_LEVELS)}"
            )
        if protocol_version not in SUPPORTED_PROTOCOL_VERSIONS:
            raise ValueError(
                f"unsupported protocol version {protocol_version!r}; "
                f"supported: {', '.join(SUPPORTED_PROTOCOL_VERSIONS)}"
            )
        self._timeout = timeout
        self._io_timeout = io_timeout if io_timeout is not None else timeout
        self._max_pagination_rounds = max_pagination_rounds
        self._max_response_size = max_response_size
        self._client_info = client_info or Implementation(
            name="zerodep-mcp", version=__version__
        )
        self._capabilities = capabilities or ClientCapabilities()
        # Checked against to_dict()'s wire payload, not the named
        # attributes directly: extra={"sampling": {...}} has
        # capabilities.sampling is None (passes an attribute check) but
        # to_dict() still merges it onto the wire, since extra is laid
        # down first and a None-valued named field never overwrites it.
        unsupported = sorted(
            _UNSERVED_CAPABILITIES & self._capabilities.to_dict().keys()
        )
        if unsupported:
            raise ValueError(
                "MCPClient cannot answer server-initiated requests for "
                f"{', '.join(unsupported)}; remove them from ClientCapabilities"
            )
        self._offered_version = protocol_version
        self._allow_legacy = allow_legacy
        self._modern = False
        self._default_log_level = default_log_level
        self._on_tools_changed = on_tools_changed
        self._on_resources_changed = on_resources_changed
        self._on_prompts_changed = on_prompts_changed
        self._initialize_result: InitializeResult | None = None
        self._discover_result: DiscoverResult | None = None
        self._server_info: Implementation | None = None
        self._tool_cache: dict[str, Tool] = {}
        self._subscriptions: set[Subscription] = set()
        self._init_lock = asyncio.Lock()
        self._closed = False
        self.tools_changed = False
        self.resources_changed = False
        self.prompts_changed = False
        if _transport is not None:
            self._transport = _transport
        else:
            if not isinstance(url, str) or not url:
                raise ValueError("MCPClient needs an endpoint URL")
            self._transport = StreamableHTTPTransport(
                url,
                headers=headers,
                timeout=self._io_timeout,
                max_response_size=max_response_size,
                follow_redirects=follow_redirects,
                max_redirects=max_redirects,
                verify=verify,
                resolve_to=resolve_to,
                proxy=proxy,
                uds=uds,
                auth=auth,
                message_handler=self._handle_incoming,
                allow_legacy=allow_legacy,
                force_legacy=transport == "sse",
                sse_reconnect_attempts=sse_reconnect_attempts,
                sse_reconnect_delay=sse_reconnect_delay,
            )
        supports_discover = getattr(self._transport, "supports_discover", True)
        if not supports_discover and protocol_version in MODERN_PROTOCOL_VERSIONS:
            raise ValueError(
                "the stdio transport uses the initialize handshake and cannot "
                f"use the modern protocol version {protocol_version!r}"
            )
        self._modern = (
            supports_discover and protocol_version in MODERN_PROTOCOL_VERSIONS
        )

    @classmethod
    def from_stdio(
        cls,
        command: str,
        args: Any = None,
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        encoding: str = "utf-8",
        stderr: int | None = None,
        **client_kwargs: Any,
    ) -> MCPClient:
        """Create a client that talks to a server over stdio.

        The server is spawned with :class:`StdioTransport`: one JSON-RPC
        object per line on stdin and stdout, logs on stderr.  Negotiation is
        the ``initialize`` handshake the official SDK uses; no
        ``server/discover`` probe is sent, so a server that treats unknown
        methods as fatal still connects.  The default offered version is the
        newest handshake revision.

        Args:
            command: Executable to run.
            args: Command-line arguments.
            env: Extra environment variables, merged over the inherited set.
            cwd: Working directory for the child process.
            encoding: Text encoding for both directions.
            stderr: File descriptor for the child's stderr; ``None`` inherits.
            **client_kwargs: Any other :class:`MCPClient` argument, such as
                ``timeout`` or ``on_tools_changed``.

        Returns:
            An uninitialized client.  Use it as an async context manager or
            call :meth:`initialize` first.

        Example::

            async with MCPClient.from_stdio("python", ["server.py"]) as client:
                tools = await client.list_tools()
        """
        client_kwargs.setdefault("protocol_version", HANDSHAKE_PROTOCOL_VERSIONS[0])
        io_timeout = client_kwargs.get("io_timeout")
        timeout = (
            io_timeout
            if io_timeout is not None
            else client_kwargs.get("timeout", DEFAULT_TIMEOUT)
        )
        transport = StdioTransport(
            command,
            args,
            env=env,
            cwd=cwd,
            encoding=encoding,
            stderr=stderr,
            timeout=timeout,
            max_message_size=client_kwargs.get(
                "max_response_size", DEFAULT_MAX_RESPONSE_SIZE
            ),
        )
        client = cls(None, _transport=transport, **client_kwargs)
        transport.set_message_handler(client._handle_incoming)
        return client

    @classmethod
    def from_sse(cls, url: str, **client_kwargs: Any) -> MCPClient:
        """Create a client that uses the legacy HTTP+SSE transport.

        No Streamable HTTP request is attempted: the client opens the SSE
        ``GET`` stream first and posts messages to the endpoint that stream
        announces.  The default offered protocol version is ``2024-11-05``.

        Args:
            url: SSE endpoint URL.
            **client_kwargs: Any other :class:`MCPClient` argument.

        Returns:
            An uninitialized client.
        """
        client_kwargs.setdefault("transport", "sse")
        return cls(url, **client_kwargs)

    @property
    def url(self) -> str:
        """Redacted MCP endpoint URL."""
        return self._transport.redacted_url

    @property
    def initialize_result(self) -> InitializeResult | None:
        """Result of initialization, if it has completed."""
        return self._initialize_result

    @property
    def discover_result(self) -> DiscoverResult | None:
        """Result of ``server/discover``, when the modern protocol is in use."""
        return self._discover_result

    @property
    def server_info(self) -> Implementation | None:
        """Last server identity seen in a result's ``_meta``."""
        return self._server_info

    @property
    def server_capabilities(self) -> ServerCapabilities | None:
        """Capabilities advertised during initialization, if initialized."""
        if self._initialize_result is None:
            return None
        return self._initialize_result.capabilities

    @property
    def is_modern(self) -> bool:
        """Whether the client is using the stateless modern protocol."""
        return self._modern

    @property
    def protocol_version(self) -> str | None:
        """Negotiated protocol version, if any."""
        return self._transport.protocol_version

    @property
    def session_id(self) -> str | None:
        """Current MCP session id, if any."""
        return self._transport.session_id

    @property
    def is_initialized(self) -> bool:
        """Whether the initialize handshake has completed."""
        return self._initialize_result is not None

    async def initialize(self) -> InitializeResult:
        """Negotiate the protocol and cache the result.

        Modern revisions use ``server/discover``; older servers use the
        ``initialize`` handshake.  Calling this more than once returns the
        cached result.
        """
        if self._initialize_result is not None:
            return self._initialize_result
        async with self._init_lock:
            if self._initialize_result is None:
                if self._modern:
                    await self._do_modern_initialize()
                else:
                    await self._do_initialize()
        assert self._initialize_result is not None
        return self._initialize_result

    def _modern_params(
        self,
        params: Mapping[str, Any] | None,
        *,
        log_level: str | None = None,
    ) -> dict[str, Any]:
        """Stamp modern per-request metadata into *params*.

        The protocol keys are assigned rather than defaulted so the body
        always agrees with the HTTP headers, even when a caller supplied a
        conflicting ``_meta`` value.
        """
        data = dict(params or {})
        meta = dict(data.get("_meta") or {})
        version = self._transport.protocol_version or self._offered_version
        meta[PROTOCOL_VERSION_META_KEY] = version
        meta[CLIENT_INFO_META_KEY] = self._client_info.to_dict()
        meta[CLIENT_CAPABILITIES_META_KEY] = self._capabilities.to_dict()
        requested_log_level = (
            log_level if log_level is not None else self._default_log_level
        )
        if requested_log_level is not None:
            if requested_log_level not in LOG_LEVELS:
                raise ValueError(
                    f"unsupported log level {requested_log_level!r}; "
                    f"supported: {', '.join(LOG_LEVELS)}"
                )
            meta[LOG_LEVEL_META_KEY] = requested_log_level
        data["_meta"] = meta
        return data

    @staticmethod
    def _select_mutual_version(supported: Any) -> str | None:
        """Choose the newest locally supported version from *supported*."""
        if not isinstance(supported, (list, tuple, set, frozenset)):
            return None
        offered = {str(item) for item in supported}
        for version in SUPPORTED_PROTOCOL_VERSIONS:
            if version in offered:
                return version
        return None

    async def _send_discover(self, version: str) -> DiscoverResult:
        """Send one ``server/discover`` at *version*."""
        self._offered_version = version
        self._transport.set_protocol_version(version)
        message = JSONRPCRequest(
            method="server/discover",
            params=self._modern_params(None),
            id=next_id(),
        ).to_dict()
        try:
            payload = await asyncio.wait_for(
                self._transport.request(message), self._timeout
            )
        except asyncio.TimeoutError:
            raise MCPTimeoutError(
                f"MCP request 'server/discover' timed out after {self._timeout}s"
            ) from None
        if "error" in payload:
            raise _jsonrpc_error(payload, secrets=self._transport._secrets())
        result = payload.get("result")
        if not isinstance(result, dict):
            raise MCPProtocolError(
                "response to 'server/discover' is missing an object result"
            )
        discover = DiscoverResult.from_dict(result)
        if discover.server_info is not None:
            self._server_info = discover.server_info
        return discover

    async def _do_modern_initialize(self) -> None:
        """Discover a modern server and adopt its capabilities."""
        version = self._offered_version
        try:
            discover = await self._send_discover(version)
        except MCPUnsupportedVersionError as exc:
            mutual = self._select_mutual_version(exc.supported)
            if mutual is None:
                raise
            if mutual in HANDSHAKE_PROTOCOL_VERSIONS:
                await self._switch_to_legacy(mutual)
                return
            discover = await self._send_discover(mutual)
        except (MCPHTTPError, MCPJSONRPCError) as exc:
            if not self._is_legacy_evidence(exc):
                raise
            await self._switch_to_legacy(HANDSHAKE_PROTOCOL_VERSIONS[0])
            return
        except MCPProtocolError:
            if not self._allow_legacy:
                raise
            await self._switch_to_legacy(HANDSHAKE_PROTOCOL_VERSIONS[0])
            return
        mutual = self._select_mutual_version(discover.supported_versions)
        if mutual is None and any(
            version not in HANDSHAKE_PROTOCOL_VERSIONS
            for version in discover.supported_versions
        ):
            raise MCPProtocolError(
                "server advertises only unsupported modern protocol versions: "
                f"{discover.supported_versions!r}"
            )
        if mutual is None or mutual in HANDSHAKE_PROTOCOL_VERSIONS:
            if not self._allow_legacy:
                raise MCPProtocolError(
                    "server advertises no mutually supported modern protocol "
                    f"version: {discover.supported_versions!r}"
                )
            await self._switch_to_legacy(mutual or HANDSHAKE_PROTOCOL_VERSIONS[0])
            return
        self._adopt_discover(discover, mutual)

    def _is_legacy_evidence(self, exc: MCPError) -> bool:
        """Return whether a failed modern probe identifies a legacy server."""
        if not self._allow_legacy:
            return False
        if isinstance(exc, MCPJSONRPCError):
            return exc.code not in _MODERN_ERROR_CODES
        if isinstance(exc, MCPHTTPError):
            return exc.status_code in (400, 404, 405)
        return False

    def _adopt_discover(self, discover: DiscoverResult, version: str) -> None:
        """Install a modern discovery result."""
        if version not in MODERN_PROTOCOL_VERSIONS:
            raise MCPProtocolError(
                f"cannot adopt a non-modern protocol version {version!r}"
            )
        self._modern = True
        self._offered_version = version
        self._transport.set_protocol_version(version)
        self._discover_result = discover
        extra = dict(discover.extra)
        extra["supportedVersions"] = list(discover.supported_versions)
        if discover.ttl_ms is not None:
            extra["ttlMs"] = discover.ttl_ms
        if discover.cache_scope is not None:
            extra["cacheScope"] = discover.cache_scope
        self._initialize_result = InitializeResult(
            protocol_version=version,
            capabilities=discover.capabilities,
            server_info=discover.server_info,
            instructions=discover.instructions,
            result_type=discover.result_type,
            extra=extra,
        )

    async def _switch_to_legacy(self, version: str) -> None:
        """Drop the modern path and run the initialize handshake."""
        if version not in HANDSHAKE_PROTOCOL_VERSIONS:
            version = HANDSHAKE_PROTOCOL_VERSIONS[0]
        self._modern = False
        self._offered_version = version
        self._discover_result = None
        self._initialize_result = None
        self._transport.reset_session()
        await self._do_initialize()

    async def _do_initialize(self) -> None:
        """Send ``initialize`` and ``notifications/initialized``."""
        self._modern = False
        params = {
            "protocolVersion": self._offered_version,
            "capabilities": self._capabilities.to_dict(),
            "clientInfo": self._client_info.to_dict(),
        }
        result, _ = await self._transport.initialize(params)
        if result.protocol_version not in HANDSHAKE_PROTOCOL_VERSIONS:
            raise MCPUnsupportedVersionError(
                result.protocol_version, HANDSHAKE_PROTOCOL_VERSIONS
            )
        self._transport.set_protocol_version(result.protocol_version)
        initialized = JSONRPCRequest(method="notifications/initialized").to_dict()
        await self._transport.notify(initialized)
        self._initialize_result = result

    async def discover(self) -> DiscoverResult:
        """Run ``server/discover`` and return the modern discovery result."""
        await self.initialize()
        if self._discover_result is None:
            raise MCPProtocolError(
                "server did not provide a discovery result; "
                "it uses the initialize handshake"
            )
        return self._discover_result

    async def _reinitialize(self) -> None:
        """Start a new session after the server expired the current one."""
        if self._modern:
            return
        self._transport.reset_session()
        self._initialize_result = None
        async with self._init_lock:
            if self._initialize_result is None:
                await self._do_initialize()

    async def _ensure_initialized(self) -> None:
        """Initialize on demand."""
        if self._initialize_result is None:
            await self.initialize()

    async def _request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        log_level: str | None = None,
    ) -> dict[str, Any]:
        """Send one request, retrying legacy session expiry once.

        Modern transports also re-issue a request once with a new id when a
        request-scoped SSE stream closes before its reply arrives.
        """
        if self._closed:
            raise MCPTransportError("MCP client is closed")
        await self._ensure_initialized()
        total_timeout = timeout if timeout is not None else self._timeout
        request_params = (
            self._modern_params(params, log_level=log_level)
            if self._modern
            else (dict(params) if params is not None else None)
        )
        message = JSONRPCRequest(
            method=method,
            params=request_params,
            id=next_id(),
        ).to_dict()
        try:
            payload = await asyncio.wait_for(
                self._transport.request(message, extra_headers=extra_headers),
                total_timeout,
            )
        except MCPSessionExpired:
            await self._reinitialize()
            try:
                payload = await asyncio.wait_for(
                    self._transport.request(message, extra_headers=extra_headers),
                    total_timeout,
                )
            except MCPSessionExpired:
                raise MCPTransportError(
                    "MCP session expired again after re-initialization"
                ) from None
            except asyncio.TimeoutError:
                await self._cancel(message.get("id"), "timeout")
                raise MCPTimeoutError(
                    f"MCP request {method!r} timed out after {total_timeout}s"
                ) from None
        except MCPStreamError:
            if not self._modern:
                raise
            retry = JSONRPCRequest(
                method=method,
                params=request_params,
                id=next_id(),
            ).to_dict()
            try:
                payload = await asyncio.wait_for(
                    self._transport.request(retry, extra_headers=extra_headers),
                    total_timeout,
                )
            except asyncio.TimeoutError:
                raise MCPTimeoutError(
                    f"MCP request {method!r} timed out after {total_timeout}s"
                ) from None
        except asyncio.TimeoutError:
            if not self._modern:
                await self._cancel(message.get("id"), "timeout")
            raise MCPTimeoutError(
                f"MCP request {method!r} timed out after {total_timeout}s"
            ) from None
        if "error" in payload:
            raise _jsonrpc_error(payload, secrets=self._transport._secrets())
        result = payload.get("result")
        if not isinstance(result, dict):
            raise MCPProtocolError(
                f"response to {method!r} is missing an object result"
            )
        result_type = result.get("resultType")
        if result_type is not None and result_type not in (
            "complete",
            "input_required",
        ):
            raise MCPProtocolError(f"unrecognized resultType {result_type!r}")
        self._record_server_info(result)
        return result

    async def _request_with_input(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        input_handler: Callable[[InputRequiredResult], Any] | None = None,
        max_input_rounds: int = DEFAULT_MAX_INPUT_ROUNDS,
        timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        log_level: str | None = None,
    ) -> dict[str, Any]:
        """Send a request and retry MRTR ``input_required`` results.

        Args:
            method: MCP method name.
            params: Request parameters.
            input_handler: Callable that receives the parsed interim result
                and returns an ``inputResponses`` mapping or ``None``.  It may
                be synchronous or return an awaitable.  It is not called for
                an ``input_required`` result that carries only ``requestState``.
            max_input_rounds: Maximum number of retries after the first
                request.  ``N`` retries allow ``N + 1`` requests; ``0`` raises
                on the first interim result instead of retrying.
            timeout: Per-request timeout.
            extra_headers: Additional request headers.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The final ``complete`` result.

        Raises:
            MCPInputRequiredError: No handler was supplied for input requests,
                the handler declined, or the retry limit was reached.
        """
        if max_input_rounds < 0:
            raise ValueError("max_input_rounds must be non-negative")
        current = dict(params or {})
        retries = 0
        state_only_delay = _STATE_ONLY_BACKOFF_INITIAL_SECONDS
        while True:
            result = await self._request(
                method,
                current,
                timeout=timeout,
                extra_headers=extra_headers,
                log_level=log_level,
            )
            if result.get("resultType") != "input_required":
                return result
            required = InputRequiredResult.from_dict(result)
            if retries >= max_input_rounds:
                raise MCPInputRequiredError(
                    required,
                    message=(
                        f"MCP request {method!r} still needs input after "
                        f"{max_input_rounds} retries"
                    ),
                )
            retry_responses: dict[str, Any] | None
            if required.has_input_requests:
                if input_handler is None:
                    raise MCPInputRequiredError(required)
                responses = input_handler(required)
                if inspect.isawaitable(responses):
                    responses = await responses
                if responses is None:
                    raise MCPInputRequiredError(required)
                if not isinstance(responses, Mapping):
                    raise MCPProtocolError(
                        "input handler must return a mapping of inputResponses"
                    )
                state_only_delay = _STATE_ONLY_BACKOFF_INITIAL_SECONDS
                retry_responses = dict(responses)
            else:
                await asyncio.sleep(state_only_delay)
                state_only_delay = min(
                    state_only_delay * 2, _STATE_ONLY_BACKOFF_CAP_SECONDS
                )
                retry_responses = None
            retries += 1
            current = dict(current)
            if retry_responses is None:
                current.pop("inputResponses", None)
            else:
                current["inputResponses"] = retry_responses
            if required.request_state is not None:
                current["requestState"] = required.request_state
            else:
                current.pop("requestState", None)

    def _record_server_info(self, result: Mapping[str, Any]) -> None:
        """Record ``_meta.serverInfo`` from an ordinary result."""
        meta = result.get("_meta")
        if not isinstance(meta, Mapping):
            return
        raw = meta.get(SERVER_INFO_META_KEY)
        if not isinstance(raw, Mapping):
            return
        info = Implementation.from_dict(raw)
        if info.name and info.version:
            self._server_info = info

    def _invoke_callback(self, callback: Callable[[], Any] | None) -> None:
        """Invoke a notification callback, scheduling awaitables."""
        if callback is None:
            return
        result = callback()
        if inspect.isawaitable(result):
            asyncio.ensure_future(result)

    def _forget_subscription(self, subscription: Subscription) -> None:
        """Remove a finished subscription from the active set."""
        self._subscriptions.discard(subscription)

    async def _cancel(self, request_id: Any, reason: str) -> None:
        """Send ``notifications/cancelled`` best-effort on legacy transports."""
        if self._modern or self._transport.is_modern:
            return
        notification = JSONRPCRequest(
            method="notifications/cancelled",
            params={"requestId": request_id, "reason": reason},
        ).to_dict()
        try:
            await asyncio.wait_for(
                self._transport.notify(notification),
                min(self._io_timeout, 5.0),
            )
        except Exception:
            logger.debug("could not send MCP cancellation notification")

    def _handle_incoming(self, message: dict[str, Any]) -> None:
        """Handle notifications received while waiting for a response."""
        method = message.get("method")
        if method == "notifications/tools/list_changed":
            self.tools_changed = True
            self._tool_cache.clear()
            self._invoke_callback(self._on_tools_changed)
        elif method == "notifications/resources/list_changed":
            self.resources_changed = True
            self._invoke_callback(self._on_resources_changed)
        elif method == "notifications/prompts/list_changed":
            self.prompts_changed = True
            self._invoke_callback(self._on_prompts_changed)

    def _require_tools(self) -> None:
        """Raise when the server did not advertise the tools capability."""
        if self._initialize_result is None:
            raise MCPCapabilityError("MCP client is not initialized")
        if not self._initialize_result.capabilities.supports_tools:
            raise MCPCapabilityError("server did not advertise the tools capability")

    def _require_resources(self) -> None:
        """Raise when the server did not advertise the resources capability."""
        if self._initialize_result is None:
            raise MCPCapabilityError("MCP client is not initialized")
        if not self._initialize_result.capabilities.supports_resources:
            raise MCPCapabilityError(
                "server did not advertise the resources capability"
            )

    def _require_prompts(self) -> None:
        """Raise when the server did not advertise the prompts capability."""
        if self._initialize_result is None:
            raise MCPCapabilityError("MCP client is not initialized")
        if not self._initialize_result.capabilities.supports_prompts:
            raise MCPCapabilityError("server did not advertise the prompts capability")

    def _require_completions(self) -> None:
        """Raise when the server did not advertise the completions capability."""
        if self._initialize_result is None:
            raise MCPCapabilityError("MCP client is not initialized")
        if not self._initialize_result.capabilities.supports_completions:
            raise MCPCapabilityError(
                "server did not advertise the completions capability"
            )

    async def _paginate(
        self,
        method: str,
        item_field: str,
        parser: Callable[[Mapping[str, Any]], Any],
        *,
        cursor: str | None = None,
        max_pages: int | None = None,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> list[Any]:
        """Fetch every page of a paginated list method."""
        limit = max_pages if max_pages is not None else self._max_pagination_rounds
        if limit <= 0:
            raise ValueError("max_pages must be positive")
        items: list[Any] = []
        seen_cursors: set[str] = set()
        next_cursor = cursor
        for _ in range(limit):
            params: dict[str, Any] = {}
            if next_cursor is not None:
                params["cursor"] = next_cursor
            result = await self._request(
                method, params, timeout=timeout, log_level=log_level
            )
            if result.get("resultType") == "input_required":
                raise MCPProtocolError(f"{method} does not support input_required")
            page = parser(result)
            items.extend(getattr(page, item_field))
            if page.next_cursor is None or page.next_cursor == "":
                return items
            if page.next_cursor in seen_cursors:
                raise MCPProtocolError(f"{method} returned a repeated cursor")
            seen_cursors.add(page.next_cursor)
            next_cursor = page.next_cursor
        raise MCPProtocolError(
            f"{method} exceeded the pagination limit of {limit} pages"
        )

    async def list_tools_page(
        self,
        cursor: str | None = None,
        *,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> ListToolsResult:
        """Request one page of ``tools/list``.

        Tools whose ``x-mcp-header`` annotations violate the specification
        are excluded and logged, so one malformed definition does not hide the
        rest of the page.

        Args:
            cursor: Cursor from a previous page, or ``None``.
            timeout: Optional per-request timeout override.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The decoded page with invalid tools removed.
        """
        await self._ensure_initialized()
        self._require_tools()
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        result = await self._request(
            "tools/list", params, timeout=timeout, log_level=log_level
        )
        if result.get("resultType") == "input_required":
            raise MCPProtocolError("tools/list does not support input_required")
        page = ListToolsResult.from_dict(result)
        valid: list[Tool] = []
        for tool in page.tools:
            try:
                reason = tool.header_error
            except Exception:
                logger.warning(
                    "excluding MCP tool %r: header annotations could not be analysed",
                    tool.name,
                    exc_info=True,
                )
                continue
            if reason is not None:
                logger.warning("excluding MCP tool: %s", reason)
                continue
            valid.append(tool)
            self._tool_cache[tool.name] = tool
        page.tools = valid
        return page

    async def list_tools(
        self,
        *,
        cursor: str | None = None,
        timeout: float | None = None,
        max_pages: int | None = None,
        log_level: str | None = None,
    ) -> list[Tool]:
        """List every tool, following ``nextCursor`` until the list ends.

        Args:
            cursor: Optional cursor to start from.
            timeout: Optional per-request timeout override.
            max_pages: Optional page limit.  Defaults to the client's
                ``max_pagination_rounds``.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            All tools in server order.

        Raises:
            MCPProtocolError: The server repeated a cursor or exceeded the
                page limit.
        """
        limit = max_pages if max_pages is not None else self._max_pagination_rounds
        if limit <= 0:
            raise ValueError("max_pages must be positive")
        if cursor is None:
            self._tool_cache.clear()
        tools: list[Tool] = []
        seen_cursors: set[str] = set()
        next_cursor = cursor
        for _ in range(limit):
            page = await self.list_tools_page(
                next_cursor, timeout=timeout, log_level=log_level
            )
            tools.extend(page.tools)
            if page.next_cursor is None or page.next_cursor == "":
                return tools
            if page.next_cursor in seen_cursors:
                raise MCPProtocolError("tools/list returned a repeated cursor")
            seen_cursors.add(page.next_cursor)
            next_cursor = page.next_cursor
        raise MCPProtocolError(
            f"tools/list exceeded the pagination limit of {limit} pages"
        )

    async def list_resources_page(
        self,
        cursor: str | None = None,
        *,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> ListResourcesResult:
        """Request one page of ``resources/list``.

        Args:
            cursor: Cursor from a previous page, or ``None``.
            timeout: Optional per-request timeout override.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The decoded page.

        Raises:
            MCPCapabilityError: The server did not advertise resources.
        """
        await self._ensure_initialized()
        self._require_resources()
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        result = await self._request(
            "resources/list", params, timeout=timeout, log_level=log_level
        )
        if result.get("resultType") == "input_required":
            raise MCPProtocolError("resources/list does not support input_required")
        return ListResourcesResult.from_dict(result)

    async def list_resources(
        self,
        *,
        cursor: str | None = None,
        max_pages: int | None = None,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> list[Resource]:
        """List every resource, following ``nextCursor`` until the list ends."""
        await self._ensure_initialized()
        self._require_resources()
        return await self._paginate(
            "resources/list",
            "resources",
            ListResourcesResult.from_dict,
            cursor=cursor,
            max_pages=max_pages,
            timeout=timeout,
            log_level=log_level,
        )

    async def list_resource_templates_page(
        self,
        cursor: str | None = None,
        *,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> ListResourceTemplatesResult:
        """Request one page of ``resources/templates/list``.

        Args:
            cursor: Cursor from a previous page, or ``None``.
            timeout: Optional per-request timeout override.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The decoded page.

        Raises:
            MCPCapabilityError: The server did not advertise resources.
        """
        await self._ensure_initialized()
        self._require_resources()
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        result = await self._request(
            "resources/templates/list",
            params,
            timeout=timeout,
            log_level=log_level,
        )
        if result.get("resultType") == "input_required":
            raise MCPProtocolError(
                "resources/templates/list does not support input_required"
            )
        return ListResourceTemplatesResult.from_dict(result)

    async def list_resource_templates(
        self,
        *,
        cursor: str | None = None,
        max_pages: int | None = None,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> list[ResourceTemplate]:
        """List every resource template, following ``nextCursor``."""
        await self._ensure_initialized()
        self._require_resources()
        return await self._paginate(
            "resources/templates/list",
            "resource_templates",
            ListResourceTemplatesResult.from_dict,
            cursor=cursor,
            max_pages=max_pages,
            timeout=timeout,
            log_level=log_level,
        )

    async def read_resource(
        self,
        uri: str,
        *,
        input_handler: Callable[[InputRequiredResult], Any] | None = None,
        max_input_rounds: int = DEFAULT_MAX_INPUT_ROUNDS,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> ReadResourceResult:
        """Read a resource by URI.

        A server may answer with ``resultType: "input_required"``.  Supply
        *input_handler* to complete the MRTR round trips.

        Args:
            uri: Resource URI.
            input_handler: Optional MRTR handler.
            max_input_rounds: Maximum number of retries after the first
                request.  ``N`` retries allow ``N + 1`` requests; ``0`` raises
                on the first interim result.
            timeout: Optional per-request timeout override.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The decoded text or binary contents.

        Raises:
            MCPCapabilityError: The server did not advertise resources.
            MCPInputRequiredError: The server requested input and the handler
                declined or no handler was supplied.
        """
        if not isinstance(uri, str) or not uri:
            raise ValueError("resource URI must be a non-empty string")
        await self._ensure_initialized()
        self._require_resources()
        result = await self._request_with_input(
            "resources/read",
            {"uri": uri},
            input_handler=input_handler,
            max_input_rounds=max_input_rounds,
            timeout=timeout,
            log_level=log_level,
        )
        return ReadResourceResult.from_dict(result)

    async def list_prompts_page(
        self,
        cursor: str | None = None,
        *,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> ListPromptsResult:
        """Request one page of ``prompts/list``.

        Args:
            cursor: Cursor from a previous page, or ``None``.
            timeout: Optional per-request timeout override.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The decoded page.

        Raises:
            MCPCapabilityError: The server did not advertise prompts.
        """
        await self._ensure_initialized()
        self._require_prompts()
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        result = await self._request(
            "prompts/list", params, timeout=timeout, log_level=log_level
        )
        if result.get("resultType") == "input_required":
            raise MCPProtocolError("prompts/list does not support input_required")
        return ListPromptsResult.from_dict(result)

    async def list_prompts(
        self,
        *,
        cursor: str | None = None,
        max_pages: int | None = None,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> list[Prompt]:
        """List every prompt, following ``nextCursor`` until the list ends."""
        await self._ensure_initialized()
        self._require_prompts()
        return await self._paginate(
            "prompts/list",
            "prompts",
            ListPromptsResult.from_dict,
            cursor=cursor,
            max_pages=max_pages,
            timeout=timeout,
            log_level=log_level,
        )

    async def get_prompt(
        self,
        name: str,
        arguments: Mapping[str, str] | None = None,
        *,
        input_handler: Callable[[InputRequiredResult], Any] | None = None,
        max_input_rounds: int = DEFAULT_MAX_INPUT_ROUNDS,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> GetPromptResult:
        """Resolve a prompt by name.

        A server may answer with ``resultType: "input_required"``.  Supply
        *input_handler* to complete the MRTR round trips.

        Args:
            name: Prompt name.
            arguments: Prompt argument values.
            input_handler: Optional MRTR handler.
            max_input_rounds: Maximum number of retries after the first
                request.  ``N`` retries allow ``N + 1`` requests; ``0`` raises
                on the first interim result.
            timeout: Optional per-request timeout override.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The prompt messages.

        Raises:
            MCPCapabilityError: The server did not advertise prompts.
            MCPInputRequiredError: The server requested input and the handler
                declined or no handler was supplied.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("prompt name must be a non-empty string")
        args = dict(arguments or {})
        if not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in args.items()
        ):
            raise ValueError("prompt arguments must map strings to strings")
        await self._ensure_initialized()
        self._require_prompts()
        params: dict[str, Any] = {"name": name}
        if args:
            params["arguments"] = args
        result = await self._request_with_input(
            "prompts/get",
            params,
            input_handler=input_handler,
            max_input_rounds=max_input_rounds,
            timeout=timeout,
            log_level=log_level,
        )
        return GetPromptResult.from_dict(result)

    async def complete(
        self,
        ref: Mapping[str, Any],
        argument: CompletionArgument | Mapping[str, Any],
        *,
        context: CompletionContext | Mapping[str, Any] | None = None,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> CompleteResult:
        """Request completion suggestions for a prompt or resource template.

        Args:
            ref: ``{"type": "ref/prompt", "name": ...}`` or
                ``{"type": "ref/resource", "uri": ...}``.
            argument: Argument being completed.
            context: Optional resolved arguments.
            timeout: Optional per-request timeout override.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            Completion suggestions.

        Raises:
            MCPCapabilityError: The server did not advertise completions.
            ValueError: The reference, argument or context is malformed.
        """
        ref_data = dict(ref) if isinstance(ref, Mapping) else {}
        ref_type = ref_data.get("type")
        if ref_type == "ref/prompt":
            name = ref_data.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("ref/prompt needs a non-empty 'name'")
            ref_params: dict[str, Any] = {"type": ref_type, "name": name}
        elif ref_type == "ref/resource":
            uri = ref_data.get("uri")
            if not isinstance(uri, str) or not uri:
                raise ValueError("ref/resource needs a non-empty 'uri'")
            ref_params = {"type": ref_type, "uri": uri}
        else:
            raise ValueError("ref type must be 'ref/prompt' or 'ref/resource'")
        if isinstance(argument, CompletionArgument):
            argument_data = argument.to_dict()
        elif isinstance(argument, Mapping):
            argument_data = {
                "name": argument.get("name"),
                "value": argument.get("value"),
            }
        else:
            raise ValueError("argument must be a completion argument mapping")
        if not isinstance(argument_data.get("name"), str) or not argument_data["name"]:
            raise ValueError("completion argument needs a non-empty 'name'")
        if not isinstance(argument_data.get("value"), str):
            raise ValueError("completion argument needs a string 'value'")
        context_data: dict[str, Any] | None = None
        if isinstance(context, CompletionContext):
            context_data = context.to_dict()
        elif isinstance(context, Mapping):
            if "arguments" in context:
                context_args = context["arguments"] or {}
                if not isinstance(context_args, Mapping) or not all(
                    isinstance(key, str) and isinstance(value, str)
                    for key, value in context_args.items()
                ):
                    raise ValueError(
                        "completion context arguments must map strings to strings"
                    )
                context_data = {"arguments": dict(context_args)}
            else:
                context_data = dict(context)
        elif context is not None:
            raise ValueError("context must be a mapping")
        await self._ensure_initialized()
        self._require_completions()
        params: dict[str, Any] = {
            "ref": ref_params,
            "argument": argument_data,
        }
        if context_data is not None:
            params["context"] = context_data
        result = await self._request(
            "completion/complete", params, timeout=timeout, log_level=log_level
        )
        if result.get("resultType") == "input_required":
            raise MCPProtocolError(
                "completion/complete does not support input_required"
            )
        return CompleteResult.from_dict(result)

    async def complete_prompt(
        self,
        name: str,
        argument: str,
        value: str,
        *,
        context: Mapping[str, str] | None = None,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> CompleteResult:
        """Request completion suggestions for a prompt argument."""
        if not isinstance(name, str) or not name:
            raise ValueError("prompt name must be a non-empty string")
        return await self.complete(
            {"type": "ref/prompt", "name": name},
            {"name": argument, "value": value},
            context={"arguments": dict(context)} if context is not None else None,
            timeout=timeout,
            log_level=log_level,
        )

    async def complete_resource_template(
        self,
        uri_template: str,
        argument: str,
        value: str,
        *,
        context: Mapping[str, str] | None = None,
        timeout: float | None = None,
        log_level: str | None = None,
    ) -> CompleteResult:
        """Request completion suggestions for a resource-template argument."""
        if not isinstance(uri_template, str) or not uri_template:
            raise ValueError("resource template URI must be a non-empty string")
        return await self.complete(
            {"type": "ref/resource", "uri": uri_template},
            {"name": argument, "value": value},
            context={"arguments": dict(context)} if context is not None else None,
            timeout=timeout,
            log_level=log_level,
        )

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        tool: Tool | None = None,
        input_handler: Callable[[InputRequiredResult], Any] | None = None,
        max_input_rounds: int = DEFAULT_MAX_INPUT_ROUNDS,
        log_level: str | None = None,
    ) -> CallToolResult:
        """Call a tool and return its final result.

        A tool-level failure is not raised.  Inspect
        :attr:`CallToolResult.is_error` and decide what to do.

        The client mirrors annotated arguments into ``Mcp-Param-*`` headers on
        the modern ``2026-07-28`` transport.  Tool schemas are learned from
        :meth:`list_tools`; pass *tool* to supply a schema directly.  If the
        server rejects the headers with ``-32020``, the client refreshes
        ``tools/list`` and retries once.  Handshake-era calls never carry these
        headers.

        Args:
            name: Tool name.
            arguments: Tool arguments.
            timeout: Optional total timeout override.
            tool: Optional tool definition to use for header annotations.
            input_handler: Optional MRTR handler.  It receives an
                :class:`InputRequiredResult` and returns an ``inputResponses``
                mapping or ``None``.
            max_input_rounds: Maximum number of MRTR retries after the first
                request.  ``N`` retries allow ``N + 1`` requests; ``0`` raises
                on the first interim result instead of retrying.
            log_level: Optional per-request ``logLevel`` metadata value.

        Returns:
            The decoded final tool result.

        Raises:
            MCPInputRequiredError: The server requested input and no handler
                supplied it, or the retry limit was reached.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("tool name must be a non-empty string")
        await self._ensure_initialized()
        self._require_tools()
        args = dict(arguments or {})
        tool_def = tool if tool is not None else self._tool_cache.get(name)
        modern = self._modern and self._transport.is_modern
        headers = (
            tool_def.param_headers(args) if modern and tool_def is not None else {}
        )
        params = {"name": name, "arguments": args}
        try:
            result = await self._request_with_input(
                "tools/call",
                params,
                input_handler=input_handler,
                max_input_rounds=max_input_rounds,
                timeout=timeout,
                extra_headers=headers,
                log_level=log_level,
            )
        except MCPJSONRPCError as exc:
            if exc.code != HEADER_MISMATCH:
                raise
            await self.list_tools(timeout=timeout, log_level=log_level)
            refreshed = self._tool_cache.get(name)
            if refreshed is None:
                raise
            headers = refreshed.param_headers(args) if modern else {}
            result = await self._request_with_input(
                "tools/call",
                params,
                input_handler=input_handler,
                max_input_rounds=max_input_rounds,
                timeout=timeout,
                extra_headers=headers,
                log_level=log_level,
            )
        return CallToolResult.from_dict(result)

    async def subscribe(
        self,
        notifications: Mapping[str, Any],
        *,
        timeout: float | None = None,
    ) -> Subscription:
        """Open a ``subscriptions/listen`` stream.

        Args:
            notifications: Notification filter.  Supported keys are
                ``toolsListChanged``, ``promptsListChanged``,
                ``resourcesListChanged`` and ``resourceSubscriptions``.
            timeout: Timeout for opening the stream and receiving the
                acknowledgment.

        Returns:
            An acknowledged subscription.  Iterate it for notifications or
            use it as an async context manager.

        Raises:
            MCPCapabilityError: The server uses a handshake-era protocol, or it
                did not advertise a capability named by the filter.
            MCPSubscriptionError: The stream is malformed.
            MCPTimeoutError: Opening or acknowledgment timed out.
        """
        if not isinstance(notifications, Mapping):
            raise ValueError("notifications must be a mapping")
        for key in (
            "toolsListChanged",
            "promptsListChanged",
            "resourcesListChanged",
        ):
            if key in notifications and not isinstance(notifications[key], bool):
                raise ValueError(f"{key} must be a boolean")
        if "resourceSubscriptions" in notifications:
            uris = notifications["resourceSubscriptions"]
            if not isinstance(uris, list) or not all(
                isinstance(uri, str) for uri in uris
            ):
                raise ValueError("resourceSubscriptions must be a list of strings")
        await self._ensure_initialized()
        if not self._modern or not self._transport.is_modern:
            raise MCPCapabilityError(
                "subscriptions/listen requires the modern stateless protocol"
            )
        capabilities = (
            self._initialize_result.capabilities
            if self._initialize_result is not None
            else ServerCapabilities()
        )
        for key, attribute in (
            ("toolsListChanged", "tools"),
            ("promptsListChanged", "prompts"),
            ("resourcesListChanged", "resources"),
        ):
            if notifications.get(key) and getattr(capabilities, attribute) is None:
                raise MCPCapabilityError(
                    f"server did not advertise the {attribute} capability "
                    f"required by {key}"
                )
        if notifications.get("resourceSubscriptions") and not (
            capabilities.resources or {}
        ).get("subscribe"):
            raise MCPCapabilityError(
                "server did not advertise the resources.subscribe capability "
                "required by resourceSubscriptions"
            )
        total_timeout = timeout if timeout is not None else self._timeout
        requested = dict(notifications)
        message = JSONRPCRequest(
            method="subscriptions/listen",
            params=self._modern_params({"notifications": requested}),
            id=next_id(),
        ).to_dict()
        try:
            response = await asyncio.wait_for(
                self._transport.open_subscription(message),
                total_timeout,
            )
        except asyncio.TimeoutError:
            raise MCPTimeoutError(
                f"opening an MCP subscription timed out after {total_timeout}s"
            ) from None
        subscription = Subscription(
            self,
            response,
            message["id"],
            requested=requested,
            max_bytes=self._max_response_size,
        )
        self._subscriptions.add(subscription)
        try:
            await asyncio.wait_for(
                subscription._await_acknowledgment(),
                total_timeout,
            )
        except asyncio.TimeoutError:
            await subscription.close()
            raise MCPTimeoutError(
                f"MCP subscription acknowledgment timed out after {total_timeout}s"
            ) from None
        except BaseException:
            await subscription.close()
            raise
        return subscription

    async def close(self) -> None:
        """Close subscriptions, the MCP session and HTTP resources."""
        if self._closed:
            return
        self._closed = True
        for subscription in list(self._subscriptions):
            await subscription.close()
        await self._transport.close()

    async def __aenter__(self) -> MCPClient:
        try:
            await self.initialize()
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    def __repr__(self) -> str:
        """Return a representation with no credentials or session id."""
        return (
            f"<MCPClient url={self.url!r} "
            f"initialized={self.is_initialized} "
            f"version={self.protocol_version!r}>"
        )
