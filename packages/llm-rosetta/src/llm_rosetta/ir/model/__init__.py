"""
LLM-Rosetta - IR (Intermediate Representation) Types

统一的IR类型导出入口
Unified IR types export entry point

这个模块重新组织了IR类型定义：
- parts.py: 内容部分类型（ContentPart及其子类型）
- messages.py: 消息类型（独立角色的TypedDict）
- tools.py: 工具相关类型（工具定义、选择、配置）
- generation.py: 生成控制配置类型（温度、top_p等生成参数）
- request.py: 请求参数类型（基于SDK body structures）
- response.py: 响应类型（扩展项和响应统计）
- helpers.py: 辅助函数（内容提取、消息创建等）

This module reorganizes IR type definitions:
- parts.py: Content part types (ContentPart and its subtypes)
- messages.py: Message types (independent role TypedDicts)
- tools.py: Tool-related types (tool definition, choice, configuration)
- generation.py: Generation control configuration types (temperature, top_p, etc.)
- request.py: Request parameter types (based on SDK body structures)
- response.py: Response types (extension items and response statistics)
- helpers.py: Helper functions (content extraction, message creation, etc.)

Python 3.10 上标准库 typing.TypedDict 不识别 Required/NotRequired 包装，
__required_keys__ 与 __optional_keys__ 与 PEP 655 不符；运行时校验器读取注解上的
包装，validate() 与 json_schema() 不受影响（见
tests/test_types/ir/test_typeddict_key_sets.py）。Python 3.11+ 无此偏差。

On Python 3.10 the stdlib typing.TypedDict ignores the Required/NotRequired
wrappers, so __required_keys__ and __optional_keys__ disagree with PEP 655.
The runtime validator reads the annotation-level wrapper, so validate() and
json_schema() are unaffected. Python 3.11+ has no such deviation.
"""

# ============================================================================
# 从各模块导入类型 Import types from modules
# ============================================================================

# 生成配置类型 Generation configuration types
# ============================================================================
# 向后兼容类型定义 Backward compatibility type definitions
# ============================================================================
# Batch 类型 Batch types
from .batch import (
    BatchItem,
    BatchItemCounts,
    BatchItemError,
    BatchJob,
    BatchJobState,
    BatchMode,
    BatchResultItem,
)

from .configs import (
    CacheConfig,
    GenerationConfig,
    ReasoningConfig,
    ReasoningEffortLevel,
    ResponseFormatConfig,
    StreamConfig,
)

# 非实验性扩展项类型 Non-experimental extension types
from .extensions_experimental import (
    ExtensionItem,
    is_extension_item,  # noqa: F401
)

# 辅助函数 Helper functions (advanced — import from .helpers directly)
from .helpers import (  # noqa: F401
    create_tool_result_message,
    extract_all_text,
    extract_text_content,
    extract_tool_calls,
)

# 验证工具 Validation utilities (internal — import from .validation directly)
from .validation import (  # noqa: F401
    ValidationError,
    validate_ir_request,
    validate_ir_response,
    validate_messages,
    validate_tools,
)

# 消息类型 Message types
from .messages import (
    AssistantMessage,
    BaseMessage,
    LegacyMessage,
    Message,
    MessageMetadata,
    StreamingMetadata,
    SystemMessage,
    ToolMessage,
    UserMessage,
    create_assistant_message,  # noqa: F401
    create_system_message,  # noqa: F401
    create_tool_message,  # noqa: F401
    create_user_message,  # noqa: F401
    is_assistant_message,  # noqa: F401
    is_message,  # noqa: F401
    is_system_message,  # noqa: F401
    is_tool_message,  # noqa: F401
    is_user_message,  # noqa: F401
)

# 内容部分类型 Content part types
from .passthrough import ProviderPassthroughEvent, ProviderPassthroughItem
from .parts import (
    AssistantContentPart,
    AudioData,
    ApprovalRequestPart,
    ApprovalResponsePart,
    AudioPart,
    McpListedTool,
    McpListingPart,
    CitationPart,
    ContentPart,
    FileData,
    FilePart,
    ImageData,
    ImagePart,
    ReasoningPart,
    RefusalPart,
    SystemContentPart,
    TextPart,
    ToolCallPart,
    ToolContentPart,
    ToolResultPart,
    UserContentPart,
)

# Embedding 类型 Embedding types
from .embedding import (
    EmbeddingEncodingFormat,
    EmbeddingItem,
    EmbeddingTaskType,
    EmbeddingUsageInfo,
    IREmbeddingRequest,
    IREmbeddingResponse,
)

# Rerank 类型 Rerank types
from .rerank import (
    IRRerankRequest,
    IRRerankResponse,
    RerankDocument,
    RerankResultItem,
    RerankUsageInfo,
)

# Decision 类型 Decision types
from .decision import (
    AssertionAnswer,
    AssertionQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionEntry,
    DecisionInputPart,
    DecisionQuestion,
    DecisionQuestionType,
    DecisionState,
    DecisionUsageInfo,
    Description,
    IRDecisionRequest,
    IRDecisionResponse,
    JSONValue,
    RefusalAnswer,
    ScoreAnswer,
    ScoreQuestion,
)

# 请求类型 Request types
from .request import IRInputItem, IRRequest

# 响应类型 Response types
from .response import (
    ChoiceInfo,
    FinishReason,
    IRResponse,
    UsageInfo,
)

# 流式事件类型 Stream event types
from .stream import (
    ContentBlockEndEvent,
    ContentBlockStartEvent,
    FinishEvent,
    IRStreamEvent,
    ReasoningDeltaEvent,
    RefusalDeltaEvent,
    StreamEndEvent,
    StreamStartEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolResultEvent,
    ApprovalRequestEvent,
    UsageEvent,
)

# 工具类型 Tool types
from .tools import (
    McpApproval,
    McpAuth,
    McpOrigin,
    McpServerDecl,
    ToolCallConfig,
    ToolChoice,
    ToolDefinition,
    ToolGroupDecl,
    ToolRef,
    ToolSpec,
)

# 密钥 Secret
from .secret import REDACTED, Secret, redact_secrets

# 能力 Resolved capabilities
from .capabilities import ResolvedCapabilities

# 版本 IR data model version
from .version import IR_VERSION

# 类型守卫 Type guards (advanced/internal — import from .type_guards directly)
from .type_guards import (  # noqa: F401
    TYPE_CLASS_MAP,
    get_part_type,
    is_approval_request_part,
    is_approval_response_part,
    is_audio_part,
    is_mcp_listing_part,
    is_citation_part,
    is_content_block_end_event,
    is_content_block_start_event,
    is_file_part,
    is_finish_event,
    is_image_part,
    is_part_type,
    is_reasoning_delta_event,
    is_reasoning_part,
    is_refusal_delta_event,
    is_refusal_part,
    is_stream_end_event,
    is_stream_start_event,
    is_text_delta_event,
    is_text_part,
    is_tool_call_delta_event,
    is_tool_call_part,
    is_tool_call_start_event,
    is_tool_result_part,
    is_usage_event,
    is_provider_passthrough_event,
    is_provider_passthrough_item,
    isinstance_part,
)

# 为了向后兼容，定义旧的类型别名
# For backward compatibility, define old type aliases
from collections.abc import Sequence

IRInput = Sequence[IRInputItem]
IRInputSimple = Sequence[Message]

# Experimental extension types — imported on demand, not in default namespace
from . import extensions_experimental as experimental  # noqa: E402


# ============================================================================
# 导出所有类型 Export all types
# ============================================================================

__all__ = [
    # ========== 版本 Version ==========
    "IR_VERSION",
    # ========== 内容部分类型 Content part types ==========
    "ContentPart",
    "TextPart",
    "ImagePart",
    "ImageData",
    "FilePart",
    "FileData",
    "ToolCallPart",
    "ToolResultPart",
    "ReasoningPart",
    "RefusalPart",
    "CitationPart",
    "AudioPart",
    "McpListedTool",
    "McpListingPart",
    "ApprovalRequestPart",
    "ApprovalResponsePart",
    "AudioData",
    # 角色特定内容类型 Role-specific content types
    "SystemContentPart",
    "UserContentPart",
    "AssistantContentPart",
    "ToolContentPart",
    # ========== 消息类型 Message types ==========
    "Message",
    "BaseMessage",
    "SystemMessage",
    "UserMessage",
    "AssistantMessage",
    "ToolMessage",
    "LegacyMessage",
    "MessageMetadata",
    "StreamingMetadata",
    # ========== 工具类型 Tool types ==========
    "ToolDefinition",
    "ToolSpec",
    "ToolRef",
    "ToolChoice",
    "ToolCallConfig",
    # ========== MCP 服务器声明 MCP server declaration ==========
    "ToolGroupDecl",
    "McpServerDecl",
    "McpOrigin",
    "McpAuth",
    "McpApproval",
    "Secret",
    "REDACTED",
    "redact_secrets",
    # ========== 能力 Resolved capabilities ==========
    "ResolvedCapabilities",
    # ========== 生成配置类型 Generation configuration types ==========
    "GenerationConfig",
    "ResponseFormatConfig",
    "StreamConfig",
    "ReasoningConfig",
    "ReasoningEffortLevel",
    "CacheConfig",
    # ========== Batch 类型 Batch types ==========
    "BatchItem",
    "BatchItemCounts",
    "BatchItemError",
    "BatchJob",
    "BatchJobState",
    "BatchMode",
    "BatchResultItem",
    # ========== 请求类型 Request types ==========
    "IRInputItem",
    "IRRequest",
    # ========== 响应类型 Response types ==========
    "IRResponse",
    "ExtensionItem",
    "ProviderPassthroughItem",
    "ProviderPassthroughEvent",
    "UsageInfo",
    "FinishReason",
    "ChoiceInfo",
    # ========== 流式事件类型 Stream event types ==========
    "IRStreamEvent",
    "is_provider_passthrough_event",
    "is_provider_passthrough_item",
    "StreamStartEvent",
    "StreamEndEvent",
    "ContentBlockStartEvent",
    "ContentBlockEndEvent",
    "TextDeltaEvent",
    "ReasoningDeltaEvent",
    "RefusalDeltaEvent",
    "ToolCallStartEvent",
    "ToolCallDeltaEvent",
    "ToolResultEvent",
    "ApprovalRequestEvent",
    "FinishEvent",
    "UsageEvent",
    # ========== Embedding 类型 Embedding types ==========
    "EmbeddingTaskType",
    "EmbeddingEncodingFormat",
    "EmbeddingUsageInfo",
    "EmbeddingItem",
    "IREmbeddingRequest",
    "IREmbeddingResponse",
    # ========== Rerank 类型 Rerank types ==========
    "RerankDocument",
    "RerankUsageInfo",
    "RerankResultItem",
    "IRRerankRequest",
    "IRRerankResponse",
    # ========== Eval 类型 Eval types ==========
    "JSONValue",
    "Description",
    "DecisionInputPart",
    "DecisionEntry",
    "DecisionQuestionType",
    "AssertionQuestion",
    "ChoiceQuestion",
    "ScoreQuestion",
    "DecisionQuestion",
    "AssertionAnswer",
    "ChoiceAnswer",
    "ScoreAnswer",
    "RefusalAnswer",
    "DecisionAnswer",
    "DecisionUsageInfo",
    "DecisionState",
    "IRDecisionRequest",
    "IRDecisionResponse",
    # ========== 向后兼容类型 Backward compatibility types ==========
    "IRInput",
    "IRInputSimple",
    # ========== 实验性类型命名空间 Experimental types namespace ==========
    "experimental",
]
