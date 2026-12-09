"""
LLM-Rosetta - Anthropic Content Operations

Anthropic Messages API content conversion operations.
Handles bidirectional conversion of text, image, file, reasoning,
and other content parts.

Self-contained: does not depend on utils/FieldMapper.
"""

from typing import Any

from llm_rosetta.ir.model import (
    AudioPart,
    CitationPart,
    FilePart,
    ImagePart,
    ReasoningPart,
    RefusalPart,
    TextPart,
)
from ...base import BaseContentOps
from llm_rosetta.conversion_warnings import DOWNGRADED, report_loss
from llm_rosetta.formats.wire_types import (
    ANTHROPIC_DOCUMENT_BLOCK,
    ANTHROPIC_IMAGE_BLOCK,
    ANTHROPIC_REDACTED_THINKING_BLOCK,
    ANTHROPIC_THINKING_BLOCK,
)
from ...base.helpers.citations import (
    CITATION_TYPE_SEARCH_RESULT_LOCATION,
    CITATION_TYPE_WEB_SEARCH_RESULT_LOCATION,
    citation_cited_text,
    citation_provider_fields,
    citation_title,
    citation_type_of,
    citation_url,
    extra_fields,
    make_citation,
)
from ...base.helpers.opaque import (
    CARRIER_KEY,
    carrier_metadata,
    get_opaque_origin,
    is_own_origin,
    set_opaque_origin,
)


class MessagesContentOps(BaseContentOps):
    """Anthropic Messages API content conversion operations.

    All methods are static and stateless. Handles TextPart, ImagePart,
    FilePart, ReasoningPart bidirectional conversion.
    Audio raises NotImplementedError.
    """

    # ==================== Text ====================

    @staticmethod
    def ir_text_to_p(ir_text: TextPart, **kwargs: Any) -> dict:
        """IR TextPart → Anthropic text content block.

        Args:
            ir_text: IR text part.

        Returns:
            Anthropic text content dict: ``{"type": "text", "text": "..."}``
        """
        result: dict[str, Any] = {"type": "text", "text": ir_text["text"]}
        # Preserve provider_metadata for cross-provider round-trip
        pm = ir_text.get("provider_metadata")
        if pm:
            result[CARRIER_KEY] = pm
        # Preserve cache_hint → cache_control
        cache_hint = ir_text.get("cache_hint")
        if cache_hint is not None:
            result["cache_control"] = cache_hint
        return result

    @staticmethod
    def p_text_to_ir(provider_text: Any, **kwargs: Any) -> TextPart:
        """Anthropic text content → IR TextPart.

        Supports both string and dict input formats.

        Args:
            provider_text: Either a plain string or ``{"type": "text", "text": "..."}``.

        Returns:
            IR TextPart.

        Raises:
            ValueError: If input cannot be converted to TextPart.
        """
        if isinstance(provider_text, str):
            return TextPart(type="text", text=provider_text)
        if isinstance(provider_text, dict) and provider_text.get("type") == "text":
            result = TextPart(type="text", text=provider_text["text"])
            # Read back provider_metadata for cross-provider round-trip
            pm = provider_text.get(CARRIER_KEY)
            if pm:
                result["provider_metadata"] = pm
            # Read cache_control → cache_hint
            cache_control = provider_text.get("cache_control")
            if cache_control is not None:
                result["cache_hint"] = cache_control
            return result
        raise ValueError(f"Cannot convert to TextPart: {provider_text!r}")

    # ==================== Image ====================

    @staticmethod
    def ir_image_to_p(ir_image: ImagePart, **kwargs: Any) -> dict:
        """IR ImagePart → Anthropic image content block.

        Handles both URL and base64 image data.

        Args:
            ir_image: IR image part with ``image_url`` or ``image_data``.

        Returns:
            Anthropic image content dict.

        Raises:
            ValueError: If neither ``image_url`` nor ``image_data`` is present.
        """
        image_data = ir_image.get("image_data")
        if image_data:
            result: dict[str, Any] = {
                "type": ANTHROPIC_IMAGE_BLOCK,
                "source": {
                    "type": "base64",
                    "media_type": image_data["media_type"],
                    "data": image_data["data"],
                },
            }
        elif ir_image.get("image_url"):
            result = {
                "type": ANTHROPIC_IMAGE_BLOCK,
                "source": {"type": "url", "url": ir_image["image_url"]},
            }
        else:
            raise ValueError("ImagePart must have either image_url or image_data")
        # Preserve cache_hint → cache_control
        cache_hint = ir_image.get("cache_hint")
        if cache_hint is not None:
            result["cache_control"] = cache_hint
        return result

    @staticmethod
    def p_image_to_ir(provider_image: Any, **kwargs: Any) -> ImagePart:
        """Anthropic image content → IR ImagePart.

        Args:
            provider_image: Anthropic image content dict with ``source``.

        Returns:
            IR ImagePart.
        """
        source = provider_image.get("source", {})
        if source.get("type") == "base64":
            result = ImagePart(
                type="image",
                image_data={
                    "data": source.get("data", ""),
                    "media_type": source.get("media_type", ""),
                },
            )
        elif source.get("type") == "url":
            result = ImagePart(type="image", image_url=source.get("url", ""))
        else:
            result = ImagePart(type="image")
        # Read cache_control → cache_hint
        cache_control = provider_image.get("cache_control")
        if cache_control is not None:
            result["cache_hint"] = cache_control
        return result

    # ==================== File ====================

    @staticmethod
    def ir_file_to_p(ir_file: FilePart, **kwargs: Any) -> dict:
        """IR FilePart → Anthropic document content block.

        Anthropic uses ``document`` type for file content.

        Args:
            ir_file: IR file part with ``file_data`` or ``file_url``.

        Returns:
            Anthropic document content dict.

        Raises:
            ValueError: If neither ``file_data`` nor ``file_url`` is present.
        """
        file_data = ir_file.get("file_data")
        if file_data:
            result: dict[str, Any] = {
                "type": ANTHROPIC_DOCUMENT_BLOCK,
                "source": {
                    "type": "base64",
                    "media_type": file_data["media_type"],
                    "data": file_data["data"],
                },
            }
        elif ir_file.get("file_url"):
            result = {
                "type": ANTHROPIC_DOCUMENT_BLOCK,
                "source": {"type": "url", "url": ir_file["file_url"]},
            }
        else:
            raise ValueError("FilePart must have either file_data or file_url")
        # Preserve cache_hint → cache_control
        cache_hint = ir_file.get("cache_hint")
        if cache_hint is not None:
            result["cache_control"] = cache_hint
        return result

    @staticmethod
    def p_file_to_ir(provider_file: Any, **kwargs: Any) -> FilePart:
        """Anthropic document content → IR FilePart.

        Args:
            provider_file: Anthropic document content dict with ``source``.

        Returns:
            IR FilePart.
        """
        source = provider_file.get("source", {})
        if source.get("type") == "base64":
            result = FilePart(
                type="file",
                file_data={
                    "data": source["data"],
                    "media_type": source["media_type"],
                },
            )
        elif source.get("type") == "url":
            result = FilePart(type="file", file_url=source["url"])
        else:
            result = FilePart(type="file")
        # Read cache_control → cache_hint
        cache_control = provider_file.get("cache_control")
        if cache_control is not None:
            result["cache_hint"] = cache_control
        return result

    # ==================== Audio (not supported) ====================

    @staticmethod
    def ir_audio_to_p(ir_audio: AudioPart, **kwargs: Any) -> Any:
        """IR AudioPart → Anthropic audio content.

        Raises:
            NotImplementedError: Anthropic does not support audio content parts.
        """
        raise NotImplementedError(
            "Anthropic Messages API does not support audio content parts."
        )

    @staticmethod
    def p_audio_to_ir(provider_audio: Any, **kwargs: Any) -> AudioPart:
        """Anthropic audio content → IR AudioPart.

        Raises:
            NotImplementedError: Anthropic does not support audio content parts.
        """
        raise NotImplementedError(
            "Anthropic Messages API does not support audio content parts."
        )

    # ==================== Reasoning ====================

    @staticmethod
    def ir_reasoning_to_p(ir_reasoning: ReasoningPart, **kwargs: Any) -> dict | None:
        """IR ReasoningPart → Anthropic thinking or redacted_thinking block.

        Emits ``redacted_thinking`` when a same-origin ``redacted_data`` is
        present, otherwise ``thinking``.  An opaque value that originated with
        a different provider is dropped — Anthropic rejects foreign opaque
        fields — and ``None`` is returned when nothing Anthropic can consume
        remains, so the caller skips the block.

        Args:
            ir_reasoning: IR reasoning part.

        Returns:
            Anthropic thinking or redacted_thinking content dict, or ``None``.
        """
        redacted_data = ir_reasoning.get("redacted_data")
        if redacted_data is not None and is_own_origin(
            get_opaque_origin(ir_reasoning, "redacted_data"), "messages"
        ):
            return {"type": ANTHROPIC_REDACTED_THINKING_BLOCK, "data": redacted_data}

        text = ir_reasoning.get("reasoning", "")
        result: dict = {"type": ANTHROPIC_THINKING_BLOCK, "thinking": text}

        signature = ir_reasoning.get("signature")
        if signature is not None and is_own_origin(
            get_opaque_origin(ir_reasoning, "signature"), "messages"
        ):
            result["signature"] = signature

        if not text and "signature" not in result:
            # Nothing Anthropic can consume (only a foreign opaque value).
            # This is the *only* case dropped here: a part with text but no
            # signature still goes out unsigned, and the API rejects any
            # thinking block without one (``400 messages.N.content.0.thinking
            # .signature: Field required``).  Suppressing that shape is the
            # shim's ``unsigned_blocks: preserve`` policy, applied by the
            # caller in ``message_ops`` — ``anthropic--messages`` does not
            # declare it yet, so the unsigned-non-empty case is a known
            # reachable 400 (#954).  Widening this guard to drop it too would
            # lose reasoning for every target that accepts it.
            return None

        # Preserve provider_metadata for cross-provider round-trip
        # (e.g. Google thought_signature on reasoning parts).  The reserved
        # origin key is converter bookkeeping, so it is filtered out.
        pm = carrier_metadata(ir_reasoning)
        if pm:
            result[CARRIER_KEY] = pm

        # Preserve cache_hint → cache_control
        cache_hint = ir_reasoning.get("cache_hint")
        if cache_hint is not None:
            result["cache_control"] = cache_hint

        return result

    @staticmethod
    def p_reasoning_to_ir(provider_reasoning: Any, **kwargs: Any) -> ReasoningPart:
        """Anthropic thinking content → IR ReasoningPart.

        Args:
            provider_reasoning: Anthropic thinking content dict.

        Returns:
            IR ReasoningPart.
        """
        result = ReasoningPart(
            type="reasoning",
            reasoning=provider_reasoning.get("thinking", ""),
        )

        signature = provider_reasoning.get("signature")
        if signature is not None:
            result["signature"] = signature

        # Read back provider_metadata for cross-provider round-trip
        pm = provider_reasoning.get(CARRIER_KEY)
        if pm:
            result["provider_metadata"] = pm

        # Record origin so a foreign target can drop this signature.
        if signature is not None:
            set_opaque_origin(result, signature="messages")

        # Read cache_control → cache_hint
        cache_control = provider_reasoning.get("cache_control")
        if cache_control is not None:
            result["cache_hint"] = cache_control

        return result

    @staticmethod
    def p_redacted_thinking_to_ir(provider_part: Any, **kwargs: Any) -> ReasoningPart:
        """Anthropic redacted_thinking → IR ReasoningPart with redacted_data.

        Args:
            provider_part: Anthropic redacted_thinking content dict.

        Returns:
            IR ReasoningPart carrying opaque redacted data.
        """
        result = ReasoningPart(
            type="reasoning",
            redacted_data=provider_part.get("data", ""),
        )
        set_opaque_origin(result, redacted_data="messages")
        return result

    # ==================== Refusal ====================

    @staticmethod
    def ir_refusal_to_p(ir_refusal: RefusalPart, **kwargs: Any) -> dict | None:
        """IR RefusalPart → Anthropic refusal content.

        Anthropic does not have a dedicated refusal content type.
        Converts to a text block with the refusal message.

        Args:
            ir_refusal: IR refusal part.

        Returns:
            Anthropic text content dict with refusal text.
        """
        report_loss(
            "Anthropic does not have a dedicated refusal type; "
            "converting to a text block",
            code=DOWNGRADED,
            subject="refusal",
        )
        return {"type": "text", "text": f"[Refusal] {ir_refusal['refusal']}"}

    @staticmethod
    def p_refusal_to_ir(provider_refusal: Any, **kwargs: Any) -> RefusalPart:
        """Anthropic refusal content → IR RefusalPart.

        Anthropic does not produce dedicated refusal blocks.
        This is provided for completeness.

        Args:
            provider_refusal: Refusal text string.

        Returns:
            IR RefusalPart.
        """
        if isinstance(provider_refusal, str):
            return RefusalPart(type="refusal", refusal=provider_refusal)
        return RefusalPart(type="refusal", refusal=str(provider_refusal))

    # ==================== Citation ====================

    #: The citation kinds this API defines.  Its request validator accepts
    #: exactly these tags — ``text_citation`` and ``url_citation`` are rejected
    #: outright, and each citation has to point at a block the request itself
    #: carries (``document_index``, ``search_result_index``) or at an
    #: ``encrypted_index`` this provider issued.  A citation another dialect
    #: minted therefore has **no** Anthropic form; it is dropped, not invented.
    _DOCUMENT_LOCATION_TYPES = (
        "char_location",
        "page_location",
        "content_block_location",
    )
    _NATIVE_TYPES = (
        *_DOCUMENT_LOCATION_TYPES,
        CITATION_TYPE_SEARCH_RESULT_LOCATION,
        CITATION_TYPE_WEB_SEARCH_RESULT_LOCATION,
    )

    #: Fields the IR keeps, so they are not repeated as provider-private ones.
    _SHARED = ("type", "cited_text", "url", "title", "start_index", "end_index")

    @staticmethod
    def ir_citation_to_p(ir_citation: CitationPart, **kwargs: Any) -> dict | None:
        """IR CitationPart → the Anthropic citation object of a TextBlock.

        Only this API's own kinds are written: the cited block has to exist in
        the message being sent, so a citation read from another dialect cannot
        be fabricated into one without inventing the block it points at.
        Returns ``None`` for those, and the caller reports the loss.
        """
        kind = citation_type_of(ir_citation)
        if kind not in MessagesContentOps._NATIVE_TYPES:
            return None
        fields = {
            k: v
            for k, v in citation_provider_fields(ir_citation, "anthropic").items()
            if not k.startswith("_")
        }
        citation: dict[str, Any] = dict(fields)
        citation["type"] = kind
        cited_text = citation_cited_text(ir_citation)
        if cited_text is not None:
            citation["cited_text"] = cited_text
        if kind == CITATION_TYPE_SEARCH_RESULT_LOCATION:
            url = citation_url(ir_citation)
            if url:
                citation["source"] = url
            title = citation_title(ir_citation)
            if title:
                citation["title"] = title
        elif kind == CITATION_TYPE_WEB_SEARCH_RESULT_LOCATION:
            url = citation_url(ir_citation)
            if url:
                citation["url"] = url
            title = citation_title(ir_citation)
            if title:
                citation["title"] = title
        else:
            title = citation_title(ir_citation)
            if title:
                citation["document_title"] = title
        return citation

    @staticmethod
    def p_citation_to_ir(provider_citation: Any, **kwargs: Any) -> CitationPart:
        """Anthropic citation → IR CitationPart.

        The kind is Anthropic's own name for it — readers branch on
        ``citation_type``, never on which fields happen to be present.  The
        locator fields (``document_index``, the type-specific indices,
        ``encrypted_index``) are private to this API and ride
        ``provider_metadata``; ``document_title`` and ``source`` are the
        shared ``title`` and ``url``.
        """
        if not isinstance(provider_citation, dict):
            return CitationPart(type="citation")
        kind = provider_citation.get("type", "")
        if kind not in MessagesContentOps._NATIVE_TYPES:
            if kind:
                return CitationPart(
                    type="citation",
                    citation_type=kind,
                    provider_metadata={"anthropic": {"_raw": dict(provider_citation)}},
                )
            return CitationPart(type="citation")

        url = None
        title = provider_citation.get("title") or provider_citation.get(
            "document_title"
        )
        if kind == CITATION_TYPE_SEARCH_RESULT_LOCATION:
            source = provider_citation.get("source")
            url = source if isinstance(source, str) and source else None
        elif kind == CITATION_TYPE_WEB_SEARCH_RESULT_LOCATION:
            source = provider_citation.get("url")
            url = source if isinstance(source, str) and source else None

        return make_citation(
            kind,
            url=url,
            title=title if isinstance(title, str) and title else None,
            cited_text=provider_citation.get("cited_text"),
            provider="anthropic",
            provider_fields=extra_fields(
                provider_citation,
                (*MessagesContentOps._SHARED, "document_title", "source"),
            ),
        )
