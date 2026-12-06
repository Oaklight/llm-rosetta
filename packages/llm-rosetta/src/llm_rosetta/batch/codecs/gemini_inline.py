"""The ``gemini_inline`` codec: an inline item array, in and out.

Measured against the Gemini Batch API guide (fetched 2026-11-30):

* Request item (inside ``batch.input_config.requests.requests``):
  ``{"request": GenerateContentRequest, "metadata": {"key": "request-1"}}``.
  The ``metadata.key`` a caller tags a request with is not echoed back on the
  result side, so it is written here for the caller's own bookkeeping but is
  not this dialect's join key.
* Result item (``dest.inlined_responses``, in request order): ``{"response":
  GenerateContentResponse} | {"error": {...}}`` — no key, because this is the
  one dialect whose join key is the ordinal position
  (:data:`~llm_rosetta.formats.batch.BatchItemKey`, ``"index"``).  Shuffling
  this list changes which request a result answers; that is the dialect's own
  design, not a codec choice.

Both legs take the bare items list or the documented wrapper (``{"batch":
{"input_config": {"requests": {"requests": [...]}}}}`` for requests;
``{"inlinedResponses": [...]}`` — or its snake_case spelling, or nested under
``dest`` — for results), so a caller already holding just the array does not
have to rebuild the wrapper first.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from llm_rosetta.ir.model import BatchItem, BatchItemError, BatchResultItem

from .._read_error import BatchReadError
from ._gemini_common import read_job, read_request_body, request_body


def _request_items(container: Any) -> list[Any]:
    """The bare ``requests`` array, from the wrapper or as given.

    A REST client sends the camelCase wrapper (``inputConfig``), while this
    repository's own writer emits the snake_case one; both are read here.
    """
    if isinstance(container, list):
        return container
    if isinstance(container, Mapping):
        node: Any = container
        for key in ("batch", "input_config", "requests", "requests"):
            if isinstance(node, Mapping) and key in node:
                node = node[key]
            elif isinstance(node, Mapping) and key == "input_config":
                node = node.get("inputConfig")
            else:
                node = None
                break
        if isinstance(node, list):
            return node
    raise ValueError(
        "a gemini_inline request container must be a requests array or "
        '{"batch": {"input_config": {"requests": {"requests": [...]}}}}'
    )


def _result_items(container: Any) -> list[Any]:
    """The inline-responses array, from any of the shapes Gemini sends.

    A retrieve answers an Operation: the array sits at
    ``response.inlinedResponses`` (and is mirrored at
    ``metadata.output.inlinedResponses``).  The ``inlinedResponses`` message
    itself nests the array one level down, so both
    ``{"inlinedResponses": [...]}`` and
    ``{"inlinedResponses": {"inlinedResponses": [...]}}`` are read.  A bare
    array, and the ``dest`` container this repository's own writer emits, are
    accepted too.
    """
    if isinstance(container, list):
        return container
    if not isinstance(container, Mapping):
        raise ValueError(
            "a gemini_inline result container must carry an inlined-responses "
            "array, directly or under the Operation's response/metadata.output"
        )

    holders: list[Mapping[str, Any]] = [container]
    response = container.get("response")
    if isinstance(response, Mapping):
        holders.append(response)
    metadata = container.get("metadata")
    if isinstance(metadata, Mapping):
        output = metadata.get("output")
        if isinstance(output, Mapping):
            holders.append(output)
    dest = container.get("dest")
    if isinstance(dest, Mapping):
        holders.append(dest)

    for holder in holders:
        for key in ("inlinedResponses", "inlined_responses"):
            value = holder.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, Mapping):
                for inner_key in ("inlinedResponses", "inlined_responses"):
                    inner = value.get(inner_key)
                    if isinstance(inner, list):
                        return inner
    raise ValueError(
        "a gemini_inline result container must carry an inlined-responses "
        "array, directly or under the Operation's response/metadata.output"
    )


def read_requests(
    container: Any, *, converter: Any, model: str = "", **_: Any
) -> Iterator[BatchItem | BatchReadError]:
    """One ``BatchItem`` per request item, keyed by its position."""
    for index, entry in enumerate(_request_items(container)):
        ref = str(index)
        if not isinstance(entry, Mapping):
            yield BatchReadError.of(
                "malformed_line", "the entry is not a JSON object", client_ref=ref
            )
            continue
        # The REST create wraps each entry as ``{"request": …, "metadata":
        # {"key": …}}``; a client that sends the bare ``GenerateContentRequest``
        # is read the same way, because the wrapper adds nothing at inline time
        # (the key would be the ordinal anyway).
        request: Any = entry.get("request", entry)
        if not isinstance(request, Mapping):
            yield BatchReadError.of(
                "missing_request", "the entry has no request", client_ref=ref
            )
            continue
        try:
            ir_request = read_request_body(converter, request, model=model)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            yield BatchReadError.of("invalid_request", str(exc), client_ref=ref)
            continue
        yield BatchItem(client_ref=ref, request=ir_request)


def write_requests(
    items: Iterable[BatchItem], *, converter: Any, **_: Any
) -> dict[str, Any]:
    """The whole create body, items in their given order (the join key)."""
    ordered = _in_index_order(items)
    requests = [
        {
            "request": request_body(converter, item["request"]),
            "metadata": {"key": item["client_ref"]},
        }
        for item in ordered
    ]
    return {"batch": {"input_config": {"requests": {"requests": requests}}}}


def _in_index_order(items: Iterable[BatchItem]) -> list[BatchItem]:
    """*items*, sorted by their numeric ``client_ref`` when every one has one.

    A round trip through this dialect gives every item a stringified index as
    its ``client_ref``; sorting by it undoes a caller's reordering, because
    position is this dialect's only identity.  An item from a dialect with a
    real id (a cross-format item) has no such number to sort by, so the
    caller's own order is kept — it is the only order there is.
    """
    given = list(items)
    try:
        return sorted(given, key=lambda item: int(item["client_ref"]))
    except (ValueError, TypeError):
        return given


def read_results(
    container: Any, *, converter: Any, **_: Any
) -> Iterator[BatchResultItem | BatchReadError]:
    """One ``BatchResultItem`` per result item, keyed by its position."""
    for index, entry in enumerate(_result_items(container)):
        ref = str(index)
        if not isinstance(entry, Mapping):
            yield BatchReadError.of(
                "malformed_line", "the entry is not a JSON object", client_ref=ref
            )
            continue
        error = entry.get("error")
        response = entry.get("response")
        if error:
            yield BatchResultItem(
                client_ref=ref,
                error=BatchItemError(
                    code=str(error.get("code") or error.get("status") or "error"),
                    message=str(error.get("message") or ""),
                ),
            )
            continue
        if not isinstance(response, Mapping):
            yield BatchReadError.of(
                "unknown_result_shape",
                "the entry has neither response nor error",
                client_ref=ref,
            )
            continue
        try:
            ir_response = converter.response_from_provider(dict(response))
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            yield BatchReadError.of("invalid_response", str(exc), client_ref=ref)
            continue
        yield BatchResultItem(client_ref=ref, response=ir_response)


def write_results(
    results: Iterable[BatchResultItem], *, converter: Any, **_: Any
) -> list[dict[str, Any]]:
    """The inline-responses array, in the order given — this dialect's key."""
    out: list[dict[str, Any]] = []
    for result in results:
        error = result.get("error")
        if error:
            out.append(
                {"error": {"code": error.get("code"), "message": error.get("message")}}
            )
            continue
        response = result.get("response")
        out.append(
            {"response": converter.response_to_provider(response) if response else {}}
        )
    return out


__all__ = [
    "read_job",
    "read_requests",
    "read_results",
    "write_requests",
    "write_results",
]
