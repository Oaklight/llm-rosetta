"""Read replies from a Messages lane that declares two possible wire formats."""

from typing import Any

from llm_rosetta.ir.context import ConversionContext, StreamContext
from llm_rosetta.ir.primitives.body import Transform, apply_transforms


class MessagesReplyReader:
    """Select the existing reader from the envelope, leaving the request leg alone.

    Target transforms belong to the declared Messages dialect.  They run only
    after a native Messages reply is identified; a Chat Completions reply must
    reach its own reader before those transforms can remove its envelope fields.
    """

    def __init__(
        self,
        messages: Any,
        chat: Any,
        *,
        response_body_transforms: tuple[Transform, ...] = (),
        pre_ir_transforms: tuple[Transform, ...] = (),
    ) -> None:
        self.messages = messages
        self.chat = chat
        self._response_body_transforms = response_body_transforms
        self._pre_ir_transforms = pre_ir_transforms

    def _transform_messages(self, body: dict) -> dict:
        """Apply Messages transforms only after a native Messages reply is known."""
        if self._response_body_transforms:
            body = apply_transforms(self._response_body_transforms, body)
        if self._pre_ir_transforms:
            body = apply_transforms(self._pre_ir_transforms, body)
        return body

    def response_from_provider(
        self, response: dict, *, context: ConversionContext
    ) -> dict:
        """Refuse incomplete bodies before a permissive reader fills in defaults."""
        if "choices" in response:
            choices = response["choices"]
            if (
                not isinstance(choices, list)
                or not choices
                or not all(
                    isinstance(c, dict)
                    and isinstance(c.get("message"), dict)
                    and c.get("finish_reason")
                    for c in choices
                )
            ):
                raise ValueError("Incomplete Chat Completions response")
            return self.chat.response_from_provider(response, context=context)
        if (
            response.get("type") != "message"
            or not isinstance(response.get("content"), list)
            or not response.get("stop_reason")
        ):
            raise ValueError("Incomplete Messages response")
        return self.messages.response_from_provider(
            self._transform_messages(response), context=context
        )

    def stream_response_from_provider(
        self, chunk: dict | None, *, context: StreamContext
    ) -> list:
        """Keep the reader fixed from the first data event to the protocol finish."""
        if chunk is None:
            if not context.metadata.get("mixed_messages_finished"):
                raise ValueError("Upstream stream ended before its terminal event")
            reader = (
                self.chat if context.metadata["mixed_messages_chat"] else self.messages
            )
            return reader.stream_response_from_provider(None, context=context)
        if chunk.get("type") == "ping":
            return []
        chat = isinstance(chunk.get("choices"), list)
        if "mixed_messages_chat" not in context.metadata:
            if not chat and chunk.get("type") != "message_start":
                raise ValueError("Expected a Messages or Chat Completions stream")
            context.metadata["mixed_messages_chat"] = chat
        elif chat != context.metadata["mixed_messages_chat"]:
            raise ValueError("Upstream stream changed response format")
        if chat:
            choices = chunk["choices"]
            if not choices and not context.metadata.get("mixed_messages_finished"):
                # Some deployments start with an empty preflight event.
                if not context.is_started:
                    return []
                raise ValueError("Chat stream ended without a finish reason")
            if any(c.get("finish_reason") for c in choices):
                context.metadata["mixed_messages_finished"] = True
            return self.chat.stream_response_from_provider(chunk, context=context)
        if chunk.get("type") == "message_stop":
            context.metadata["mixed_messages_finished"] = True
        return self.messages.stream_response_from_provider(
            self._transform_messages(chunk), context=context
        )
