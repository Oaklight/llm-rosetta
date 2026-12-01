"""
LLM-Rosetta - IR Tool Types

IR工具相关类型定义
IR tool-related type definitions
"""

import sys
from typing import Any, Literal, TypedDict

from .secret import Secret

if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired

# ============================================================================
# 工具定义类型 Tool definition types
# ============================================================================


class ToolDefinition(TypedDict):
    """工具定义
    Tool definition

    统一了各provider的工具定义格式：
    - OpenAI Chat: {"type": "function", "function": {...}}
    - OpenAI Responses: {"type": "function", "name": "...", ...}
    - Anthropic: {"name": "...", "description": "...", "input_schema": {...}}
    - Google: {"function_declarations": [{"name": "...", ...}]}

    Source converter contract:
    Provider tool types that fall outside the ``type`` Literal below
    MUST be coerced to a recognized IR type at the provider→IR boundary
    so that runtime IR validation (``validate_ir_request``) accepts the
    result.  Provider-specific information may be retained in ``metadata``
    or in the ``_passthrough`` extension for round-tripping.

    ``"custom"`` is a first-class IR type supported natively by both
    OpenAI Chat Completions and Responses APIs.  Custom tools accept
    free-form text input (not JSON); ``parameters`` carries a synthesized
    ``{"input": string}`` schema for providers that require JSON Schema.
    Custom tool format info (text/grammar) is stored in ``metadata``.

    ``"intrinsic"`` represents provider-hosted built-in tools (web search,
    code execution, file search, etc.).  The specific kind is recorded in the
    first-class ``intrinsic_kind`` field (e.g. ``"web_search"``,
    ``"code_execution"``), not under ``metadata``; ``intrinsic_kind_of`` still
    reads the legacy ``metadata["intrinsic_kind"]`` spelling as a fallback.
    Intrinsic tools pass through in same-format conversions and are stripped
    in cross-format conversions.

    ``tool_group`` names the group a tool belongs to, when the source
    addressed it that way.  A client may declare tools inside a named
    container and call them by ``(name, group)``; the group is part of the
    tool's identity, so two tools that are otherwise identical are still two
    tools when their groups differ.  Absent means the tool was declared on
    its own, which is every tool from a format without containers.

    The word ``namespace`` is reserved for the wire field the Responses API
    family uses for this concept (``{"type": "namespace", ...}`` and
    ``function_call.namespace``).  It appears only where a provider body is
    read or written, never in the IR — see
    ``converters/open_responses/tool_ops.py``.  The vendor-neutral Open
    Responses spec has no grouping concept at all, so there is no neutral
    spelling to borrow and the IR states the concept in its own terms.
    """

    type: Literal[
        "function",
        "mcp",
        "custom",
        "intrinsic",
    ]
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    required_parameters: NotRequired[list[str]]
    tool_group: NotRequired[str]
    """Group this tool belongs to, as named by the source.  Present means the
    tool was declared inside a container; an empty value means that container
    had no name of its own, which reads as "cannot be qualified" rather than
    as top-level — see ``build_tool_name_map`` and ``dedupe_tool_definitions``.
    Handing that case a generated id instead is tracked on #953."""
    tool_group_description: NotRequired[str]
    """Legacy.  The group's description lives in ``IRRequest.tool_groups``
    (``ToolGroupDecl.description``), held once.  A reader no longer writes this
    field; it is still read, for an IR built before the move."""
    intrinsic_kind: NotRequired[str]
    """本定义的 intrinsic 工具种类 The intrinsic kind this definition declares.

    仅在 ``type == "intrinsic"`` 的定义上有意义（如 ``"web_search"``、
    ``"code_execution"``）。与调用/结果侧的 ``intrinsic_kind`` 是同一身份：
    定义侧声明、调用与结果侧回应。读取方在字段缺失时才会回退到旧的
    ``metadata["intrinsic_kind"]``；写入方只写这个一等字段。
    Meaningful only when ``type == "intrinsic"``.  It is the definition-side
    half of the same identity the call and result sides carry: the definition
    declares it, a call and its result name it back.  A reader falls back to
    the legacy ``metadata["intrinsic_kind"]`` only when this field is absent,
    and a writer records only this field.
    """
    strict: NotRequired[bool]
    """Whether the provider must validate this tool's arguments against
    ``parameters`` (OpenAI Chat ``function.strict``, OpenAI Responses
    ``strict``, Anthropic ``strict``).  Absent means the source said nothing,
    which is not the same as ``False``: a target that defaults the flag emits
    its own default, and one with no strict mode at all (Google) drops it.

    Three of the five formats carry the concept, so it is stated here rather
    than in ``metadata``.  ``metadata["strict"]`` is still read as a legacy
    spelling."""
    metadata: NotRequired[dict[str, Any]]
    cache_hint: NotRequired[dict[str, Any]]


class ToolSpec(TypedDict):
    """工具规格：模型被告知的"调用形状"
    What a tool tells the model about how to call it.

    Always a JSON dict, whatever the source.  ``dialect`` says how to read
    ``body``:

    - ``"json_schema"``: ``body`` is a JSON Schema for the call arguments
      (a function's ``parameters``; a plain-text custom tool's synthesized
      ``{"input": string}`` wrapper).
    - ``"grammar"``: ``body`` is ``{"syntax": ..., "definition": ...}``, the
      grammar the call's free-form text must follow (a custom tool whose
      ``format`` is a grammar).
    - ``"provider_config"``: ``body`` is the provider's own declaration
      (an intrinsic or MCP tool); only the provider that wrote it can read it.

    A spec is a *view* of a :class:`ToolDefinition`, built by
    ``llm_rosetta.ir.tools.tool_spec_of``; a definition does not store one, so
    there is one home for each fact.  A tool's identity stays on the definition
    (``name``, ``tool_group``), the source is its ``type``, and ``tool_choice``
    stays request-level.
    """

    dialect: Literal["json_schema", "grammar", "provider_config"]
    body: dict[str, Any]


# ============================================================================
# 工具分组声明 Tool group declarations
# ============================================================================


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

    The server's name (OpenAI ``server_label``, Anthropic and Google ``name``)
    is the key of its entry in ``IRRequest.tool_groups``; the tools it lists
    carry the same string as ``tool_group``.  Fields a format cannot say are
    absent, never filled with a default.
    """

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
    """Absent means the source format has no approval concept.  A format whose
    default is to ask (OpenAI) reads an absent ``require_approval`` as an
    explicit ``{"default": "always"}``, so a writer never has to know the
    source."""
    defer_loading: NotRequired[bool]
    transport: NotRequired[dict[str, Any]]
    """Transport options the format carries beside the URL, such as Google's
    ``timeout``."""


class ToolGroupDecl(TypedDict, total=False):
    """Group-level state of one tool group, held once.

    ``IRRequest.tool_groups`` maps a group name to one of these; the members
    are the tools whose ``tool_group`` is that name.  A group the wire gives no
    description or policy needs no entry.
    """

    description: str
    """The group's description, held once: a Responses namespace's
    ``description``, or an MCP server's ``server_description``."""
    source: McpServerDecl
    """Present when the group is a remote MCP server; absent for a plain
    namespace."""
    mode: Literal["native", "expanded", "skipped"]
    """For an MCP group, set by ``plan_mcp_groups``: ``native`` means the writer
    writes the declaration; ``expanded`` means the server's tools are function
    members of the group and no declaration is written; ``skipped`` means the
    gateway could not serve it and said so.  Absent means nobody decided (the
    declaration is reported as not written)."""
    resolved: bool
    """For an MCP group: whether its tool list was resolved.  Set by the
    resolution stage.  ``True`` with no members is a server that lists no tool
    (or whose filter leaves none); absent or ``False`` is a list nobody has
    resolved, which a writer must not read as empty."""


# ============================================================================
# 工具选择配置 Tool choice configuration
# ============================================================================


class ToolRef(TypedDict):
    """工具身份引用
    Reference to one declared tool, by identity.

    A tool's identity is ``(name, tool_group)`` — see ``ToolDefinition``.  A
    format that has no grouping concept carries the name alone, so the group
    is absent there and the name is the whole identity.
    """

    name: str
    tool_group: NotRequired[str]
    """Group the tool was declared in.  Absent means the name stands alone."""


class ToolChoice(TypedDict):
    """工具选择配置
    Tool choice configuration

    统一了各provider的工具选择策略：
    - none: 不使用工具
    - auto: 自动决定是否使用工具
    - any: 必须使用某个工具（Anthropic的"any"）
    - tool: 使用指定的工具（需要tool_name）

    ``allowed_tools`` narrows "any" to a named subset.  The wire spellings do
    not agree — OpenAI Chat and Responses put an object under
    ``tool_choice["allowed_tools"]`` (Chat entries nest the name one level
    deeper than Responses, and ChatGPT-family upstreams reject the variant
    outright), Google generateContent keeps a flat list in
    ``functionCallingConfig.allowedFunctionNames``, and Google Interactions
    wraps a flat list like Responses does.  The concept is the same, so the
    IR states it once, as identities rather than as the outermost wire
    spelling.  A target with no allow-list of its own (Chat Completions,
    Anthropic Messages) can only widen the choice back to the bare mode, and
    warns when it does.
    """

    mode: Literal["none", "auto", "any", "tool"]
    tool_name: NotRequired[str]  # 当mode为"tool"时必需
    tool_type: NotRequired[str]  # "function" (default) or "custom"
    tool_group: NotRequired[str]
    """The group the choice is about: an MCP server's ``server_label``, named
    in ``IRRequest.tool_groups``.  With ``mode: "tool"`` it completes the
    identity ``(tool_name, tool_group)`` of the one tool forced; with
    ``mode: "any"`` and no ``tool_name`` it forces a call to some tool of the
    group.  A target that runs the group itself writes it back; a target that
    got the group's tools as functions has the pipeline spell it as the
    member's own name, or as an allow-list of the members, before any writer
    sees it, so only a native group's choice reaches a writer with this field."""
    allowed_tools: NotRequired[list[ToolRef]]
    """Tools the choice is restricted to, by identity.  Present means the
    provider may only pick from this list; the list itself is not empty (an
    empty one restricts to nothing, so a source that had no entries has no
    field here)."""


# ============================================================================
# 工具调用配置 Tool call configuration
# ============================================================================


class ToolCallConfig(TypedDict, total=False):
    """工具调用配置（少见参数）
    Tool call configuration (less common parameters)

    这些参数不是所有provider都支持，放在这里但主要通过provider_extensions使用：
    - disable_parallel: 禁用并行工具调用
    - max_calls: 最大工具调用数
    """

    disable_parallel: bool  # Anthropic: disable_parallel_tool_use
    max_calls: int  # OpenAI Responses: max_tool_calls


# ============================================================================
# 导出的主要类型 Main Exported Types
# ============================================================================

__all__ = [
    # 工具定义类型 Tool definition types
    "ToolDefinition",
    # 工具规格 Tool spec
    "ToolSpec",
    "ToolGroupDecl",
    "McpServerDecl",
    "McpOrigin",
    "McpAuth",
    "McpApproval",
    # 工具身份引用 Tool identity reference
    "ToolRef",
    # 工具选择配置 Tool choice configuration
    "ToolChoice",
    # 工具调用配置 Tool call configuration
    "ToolCallConfig",
]
