"""
LLM-Rosetta - IR MCP Server Declaration

IR的MCP服务器声明类型
IR declaration of a remote MCP server, and the secret type it carries.

Four wire shapes declare an MCP server, each in its own way:

- OpenAI: one tool object ``{type: "mcp", server_label, server_url |
  connector_id | tunnel_id, authorization, headers, allowed_tools,
  require_approval, defer_loading}``.
- Anthropic: an ``mcp_servers`` entry ``{url, name, authorization_token}``
  plus a ``{type: "mcp_toolset", mcp_server_name, default_config, configs}``
  tool that selects its tools.
- Google Interactions: ``{type: "mcp_server", name, url, headers,
  allowed_tools, defer_loading, credential}``.
- Google generateContent: ``Tool.mcpServers[{name, streamableHttpTransport
  {url, headers, timeout}}]``.

:class:`McpServerDecl` is the one normalized form of all four.  A reader folds
a wire shape into it; a writer reads it back.  Anthropic's two objects are one
declaration here.

A declaration carries credentials, so every one of them is a
:class:`Secret`: it prints as ``<redacted>`` in ``repr``, ``str``, f-strings,
logs and warning messages, and it refuses to be serialized as JSON.  Only a
writer that puts the value on the wire calls :meth:`Secret.reveal`.
"""

from __future__ import annotations

import hmac
import sys
from typing import Any, Literal, TypedDict

if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired

#: What a secret prints as, wherever it is shown.
REDACTED = "<redacted>"


class Secret:
    """A credential value that does not show itself.

    ``repr``, ``str``, ``format`` and f-strings give :data:`REDACTED`.
    ``json.dumps`` and ``pickle`` raise ``TypeError`` rather than write the
    value out.  The only way to the value is :meth:`reveal`, so a leak is a
    call someone wrote, and a search for ``.reveal(`` finds every place that
    can put a credential on the wire.

    Two secrets are equal when their values are, compared in constant time.
    A secret is never equal to a plain string.
    """

    __slots__ = ("_value",)
    _value: str

    def __init__(self, value: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"Secret wraps a str, got {type(value).__name__}")
        object.__setattr__(self, "_value", value)

    def reveal(self) -> str:
        """Return the wrapped value.  Call it only to write it on the wire."""
        return self._value

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("a Secret is immutable")

    def __repr__(self) -> str:
        return f"Secret({REDACTED})"

    def __str__(self) -> str:
        return REDACTED

    def __format__(self, format_spec: str) -> str:
        return format(REDACTED, format_spec)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Secret):
            return NotImplemented
        return hmac.compare_digest(
            self._value.encode("utf-8"), other._value.encode("utf-8")
        )

    def __hash__(self) -> int:
        return hash(("Secret", self._value))

    def __bool__(self) -> bool:
        return bool(self._value)

    def __reduce__(self) -> Any:
        raise TypeError("a Secret cannot be pickled")

    def __copy__(self) -> Secret:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Secret:
        return self


def redact_secrets(value: Any) -> Any:
    """Return a copy of ``value`` with every :class:`Secret` replaced.

    The one helper for putting a structure that may hold secrets in front of a
    person or a file: a warning message, a log line, a dump.  It walks dicts,
    lists and tuples.  A value it does not recognize is returned as it is, so
    pass it structures built from the IR, not arbitrary objects.
    """
    if isinstance(value, Secret):
        return REDACTED
    if isinstance(value, dict):
        return {k: redact_secrets(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(v) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(v) for v in value)
    return value


class McpOrigin(TypedDict):
    """Where the server is reached, as the request declared it.

    OpenAI takes ``server_url``, ``connector_id`` or ``tunnel_id``; the other
    formats take a URL only.  The kind is kept so a writer for a format that
    has no form for a connector or a tunnel can say so, instead of guessing a
    URL.
    """

    kind: Literal["url", "connector_id", "tunnel_id"]
    value: str


class McpAuth(TypedDict, total=False):
    """How the server is authenticated.  Every value is a :class:`Secret`."""

    token: Secret
    """A bearer token (OpenAI ``authorization``, Anthropic
    ``authorization_token``)."""
    headers: dict[str, Secret]
    """Request headers; the names are plain, the values are secrets."""
    credential_id: Secret
    """A stored credential the provider resolves (Google Interactions
    ``credential``)."""


class McpApproval(TypedDict, total=False):
    """Whether a call to the server's tools needs the user's approval.

    OpenAI's ``require_approval`` is ``"always"``, ``"never"`` or a per-tool
    split; this is that, in one shape.
    """

    default: Literal["always", "never"]
    always: list[str]
    """Tool names that need approval whatever ``default`` says."""
    never: list[str]
    """Tool names that do not."""


class McpServerDecl(TypedDict):
    """One remote MCP server a request declares.

    Fields a format cannot say are absent, never filled with a default.
    """

    name: str
    """The server's label: OpenAI ``server_label``, Anthropic and Google
    ``name``.  It is also the ``tool_group`` of the tools it lists."""
    origin: McpOrigin
    auth: NotRequired[McpAuth]
    allowed_tools: NotRequired[list[str]]
    """Only these tools are offered.  Absent means every tool."""
    denied_tools: NotRequired[list[str]]
    """These tools are withheld (Anthropic ``configs`` with ``enabled:
    false``)."""
    read_only: NotRequired[bool]
    """Only tools the server marks read-only are offered (OpenAI
    ``allowed_tools.read_only``)."""
    approval: NotRequired[McpApproval]
    defer_loading: NotRequired[bool]
    transport: NotRequired[dict[str, Any]]
    """Transport options the format carries beside the URL, such as Google's
    ``timeout``."""
