"""Same-dialect batch relay routes (#1509 B3).

Three vendor-shaped surfaces, each forwarded to an upstream that speaks the
client's own dialect, byte for byte — no codec, no job table (see
``proxy/batch_relay.py`` for how the one upstream provider is chosen with no
model name in sight).  Auth, key rotation and the request ledger apply the
same way the chat route applies them; conversion does not, because there is
nothing to convert.

* OpenAI: the Files API (``/v1/files...``, multipart upload in, JSON or raw
  bytes out) and the Batches API (``/v1/batches...``).
* Anthropic: the Message Batches API (``/v1/messages/batches...``).
* Gemini: ``POST /v1beta/models/{model}:batchGenerateContent`` is wired into
  the existing chat route's own dispatch in ``routes_llm.py`` (it shares that
  route's path pattern and method); the job-management calls
  (``/v1beta/batches...``) are registered here.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote, urlencode

from llm_rosetta_gateway._vendor.httpserver import App, Response, StreamingResponse

from ..config import GatewayConfig
from ..middleware.headers import build_upstream_extra_headers, get_request_id
from ..proxy.batch_cross import BatchUpstreamError
from ..proxy.batch_relay import (
    ResolvedBatchProvider,
    ResolutionFailure,
    Surface,
    batch_collection_url,
    batch_url,
    error_format as _error_format,
    files_url,
    resolve_batch_provider,
)
from ..proxy.errors import error_response_for_source
from ..proxy.lifecycle import begin_typed, current_lifecycle, instrumented_handler
from ..transport._base import UpstreamConnectionError, UpstreamTimeoutError
from ..transport.http.transport import HttpRawStream
from .batch_cross_routes import (
    CrossRefusal,
    NoBatchState,
    cancel_job,
    create_inline,
    create_openai,
    file_store,
    get_job,
    results_body,
    surface_format,
)

from .google_versions import google_route_paths


#: The upload/inline-create routes' own body-size ceiling.  Short of the
#: documented vendor limits (OpenAI 200 MiB, Anthropic 256 MiB, Gemini's file
#: variant 2 GiB) on purpose: the gateway buffers the whole body in memory
#: before this route ever runs (#1931 tracks giving it a streaming read
#: instead), so this is a memory-safety cap, not a policy choice to raise
#: freely without that fix landing first.  64 MiB covers Gemini's own 20 MiB
#: inline ceiling and a moderate OpenAI/Anthropic file; a client whose batch
#: is bigger gets a 413 from the gateway, not a half-relayed upload.
#:
#: The server's own ``server.max_body_size`` gate runs earlier, over every
#: route, and its default (50 MB) is lower than this cap — so in practice an
#: operator raises that setting before an upload can reach this limit, and a
#: batch upload is never accepted past either one.
MAX_BATCH_BODY_BYTES = 64 * 1024 * 1024


def _query_one(request: Any, name: str) -> str | None:
    values = request.query_params.get(name)
    return values[0] if values else None


def _forwarded_query(request: Any) -> str:
    """The client's query string minus gateway-only parameters.

    ``?provider=`` selects the upstream and means nothing to it, so it is
    dropped before a list call forwards everything else (``limit``,
    ``after``, ``purpose``) unchanged.
    """
    forwarded = [
        (key, value)
        for key in request.query_params
        if key != "provider"
        for value in request.query_params[key]
    ]
    return urlencode(forwarded)


def _resolution_error(
    outcome: ResolutionFailure, surface: Surface, request_id: str
) -> Response:
    """The client-facing answer for a provider that could not be resolved.

    ``unsupported`` and ``ambiguous`` are both the client's to fix by
    configuration, not a retry; ``unknown_provider`` names the bad
    ``?provider=`` value the client sent.
    """
    source_format = _error_format(surface)
    messages: dict[ResolutionFailure, str] = {
        "unsupported": (
            "No configured provider declares a native batch surface for "
            f"this format ({source_format!r})"
        ),
        "ambiguous": (
            "More than one configured provider declares a native batch "
            f"surface for this format ({source_format!r}); name one with "
            "?provider=<name>"
        ),
        "unknown_provider": (
            "?provider= names a provider that is not configured for this "
            "format, or that declares no native batch surface"
        ),
    }
    response = error_response_for_source(
        source_format, 400, messages[outcome], error_type="invalid_request_error"
    )
    response.headers["x-request-id"] = request_id
    return response


def _relay_response(resp: Any, request_id: str) -> Response:
    """An ``UpstreamResponse`` relayed to the client unchanged (as JSON unless
    the body plainly is not — an upstream error page, say)."""
    content_type = "application/json"
    if resp.body is None:
        try:
            json.loads(resp.raw_content or b"")
        except ValueError:
            content_type = "text/plain; charset=utf-8"
    response = Response(
        body=resp.raw_content, status_code=resp.status_code, content_type=content_type
    )
    response.headers["x-request-id"] = request_id
    response.headers["x-rosetta-conversion"] = "passthrough"
    return response


def _transport_failure(request_id: str, exc: Exception, surface: Surface) -> Response:
    source_format = _error_format(surface)
    if isinstance(exc, UpstreamTimeoutError):
        response = error_response_for_source(
            source_format, 504, f"Upstream timeout: {exc}", error_type="upstream_error"
        )
    else:
        response = error_response_for_source(
            source_format,
            502,
            f"Upstream connection failed: {exc}",
            error_type="upstream_error",
        )
    response.headers["x-request-id"] = request_id
    return response


async def _relay(
    request: Any,
    surface: Surface,
    *,
    method: str,
    url: str,
    data: bytes | None,
    content_type: str | None,
    job_id: str | None,
) -> Response:
    """Send one relay call and build the client's response, logging as it goes."""
    request_id = get_request_id(request)
    extra_headers = build_upstream_extra_headers(request, request_id)
    ctx = current_lifecycle()
    status_code = 500
    error_detail: str | None = None
    try:
        resp = await request.app.transport.send_raw(
            request.state.batch_provider.info,
            method,
            url,
            data=data,
            content_type=content_type,
            extra_headers=extra_headers,
        )
        status_code = resp.status_code
        if resp.is_error:
            error_detail = resp.error_text
        return _relay_response(resp, request_id)
    except UpstreamConnectionError as exc:
        status_code = 504 if isinstance(exc, UpstreamTimeoutError) else 502
        error_detail = str(exc)
        return _transport_failure(request_id, exc, surface)
    finally:
        if ctx is not None:
            ctx.note_result(status_code=status_code, error_detail=error_detail)
            ctx.profile = {"batch_mode": "relay", "batch_job_id": job_id or ""}


async def _relay_stream(
    request: Any,
    surface: Surface,
    *,
    method: str,
    url: str,
    job_id: str | None,
) -> Response | StreamingResponse:
    """Like :func:`_relay`, for a download the gateway streams through (#1931:
    only this, the download direction, is genuinely bounded-memory)."""
    request_id = get_request_id(request)
    extra_headers = build_upstream_extra_headers(request, request_id)
    ctx = current_lifecycle()
    if ctx is not None:
        ctx.profile = {"batch_mode": "relay", "batch_job_id": job_id or ""}
    try:
        stream: HttpRawStream = await request.app.transport.send_raw_streaming(
            request.state.batch_provider.info, method, url, extra_headers=extra_headers
        )
    except UpstreamConnectionError as exc:
        if ctx is not None:
            ctx.note_result(
                status_code=504 if isinstance(exc, UpstreamTimeoutError) else 502,
                error_detail=str(exc),
            )
        return _transport_failure(request_id, exc, surface)

    if ctx is not None:
        ctx.note_result(status_code=stream.status_code)
    if stream.is_error:
        body = await stream.read_error()
        await stream.close()
        response = Response(
            body=body,
            status_code=stream.status_code,
            content_type=stream.headers.get("content-type")
            or "text/plain; charset=utf-8",
        )
        response.headers["x-request-id"] = request_id
        return response

    content_type = stream.headers.get("content-type") or "application/octet-stream"

    async def _chunks() -> Any:
        try:
            async for chunk in stream.aiter_bytes():
                yield chunk
        finally:
            await stream.close()

    response = StreamingResponse(
        _chunks(), status_code=stream.status_code, content_type=content_type
    )
    response.headers["x-request-id"] = request_id
    response.headers["x-rosetta-conversion"] = "passthrough"
    return response


def _gate(
    request: Any, config: GatewayConfig, surface: Surface, *, model: str | None = None
) -> Response | None:
    """Resolve the provider for this request, stash it, or answer the refusal.

    A gated batch call is otherwise exactly a typed route: ``begin_typed``
    records it and applies the circuit breaker on the resolved provider.
    """
    outcome = resolve_batch_provider(
        config, surface, explicit_provider=_query_one(request, "provider"), model=model
    )
    if not isinstance(outcome, ResolvedBatchProvider):
        return _resolution_error(outcome, surface, get_request_id(request))
    request.state.batch_provider = outcome
    return begin_typed(
        request,
        source_format=_error_format(surface),
        target_format=_error_format(surface),
        provider_name=outcome.name,
    )


def _body_too_large(request: Any, surface: Surface) -> Response | None:
    if len(request.body) <= MAX_BATCH_BODY_BYTES:
        return None
    response = error_response_for_source(
        _error_format(surface),
        413,
        f"Request body ({len(request.body)} bytes) exceeds this gateway's "
        f"batch relay limit of {MAX_BATCH_BODY_BYTES} bytes (see #1931)",
        error_type="invalid_request_error",
    )
    response.headers["x-request-id"] = get_request_id(request)
    return response


# ===================== Cross-dialect (#1509 B4) =====================
# A batch whose items route to a provider of another dialect cannot be
# relayed: its container is translated before it is submitted, its job is
# read back into the IR, and every answer is rendered in the client's own
# dialect.  The mapping row in `batch_client_jobs` is what later calls look
# the client id up in — see `app/batch_cross_routes.py`.


def _json_response(body: Any, request_id: str) -> Response:
    response = Response(
        body=json.dumps(body).encode("utf-8"),
        status_code=200,
        content_type="application/json",
    )
    response.headers["x-request-id"] = request_id
    response.headers["x-rosetta-conversion"] = "batch-cross"
    return response


def _text_response(body: str, request_id: str) -> Response:
    response = Response(
        body=body.encode("utf-8"),
        status_code=200,
        content_type="text/plain; charset=utf-8",
    )
    response.headers["x-request-id"] = request_id
    response.headers["x-rosetta-conversion"] = "batch-cross"
    return response


def _cross_failure(request: Any, surface: Surface, exc: Exception) -> Response:
    """The client dialect's error envelope for a cross-dialect failure."""
    if isinstance(exc, CrossRefusal):
        status_code, message, error_type = (
            exc.status_code,
            str(exc),
            "invalid_request_error",
        )
    elif isinstance(exc, BatchUpstreamError):
        status_code = 502
        message = f"Upstream batch error: {exc}"
        error_type = "upstream_error"
    elif isinstance(exc, NoBatchState):
        status_code = 503
        message = "batch state is unavailable: this gateway runs without persistence"
        error_type = "server_error"
    else:  # pragma: no cover - callers list what they catch
        raise exc
    response = error_response_for_source(
        surface_format(surface), status_code, message, error_type=error_type
    )
    response.headers["x-request-id"] = get_request_id(request)
    return response


def _note_cross(job_id: str | None) -> None:
    ctx = current_lifecycle()
    if ctx is not None:
        ctx.profile = {"batch_mode": "cross", "batch_job_id": job_id or ""}


def _local_file(request: Any, file_id: str) -> Response | None:
    """A stored client upload's metadata/body, or ``None`` for an upstream id."""
    if not file_id.startswith("bclf_"):
        return None
    try:
        files = file_store(request.app)
    except NoBatchState as exc:
        return _cross_failure(request, "openai", exc)
    record = files.get(file_id)
    if record is None:
        return error_response_for_source(
            _error_format("openai"),
            404,
            "no such file",
            error_type="invalid_request_error",
        )
    return _json_response(
        {
            "id": record.file_id,
            "object": "file",
            "bytes": record.size,
            "created_at": record.created_at,
            "filename": record.filename,
            "purpose": record.purpose,
            "status": "processed",
        },
        get_request_id(request),
    )


def _local_file_content(request: Any, file_id: str) -> Response | None:
    if not file_id.startswith("bclf_"):
        return None
    try:
        files = file_store(request.app)
    except NoBatchState as exc:
        return _cross_failure(request, "openai", exc)
    try:
        data = files.read(file_id)
    except FileNotFoundError:
        return error_response_for_source(
            _error_format("openai"),
            404,
            "no such file",
            error_type="invalid_request_error",
        )
    response = Response(
        body=data, status_code=200, content_type="text/plain; charset=utf-8"
    )
    response.headers["x-request-id"] = get_request_id(request)
    response.headers["x-rosetta-conversion"] = "batch-cross"
    return response


def _local_file_delete(request: Any, file_id: str) -> Response | None:
    if not file_id.startswith("bclf_"):
        return None
    try:
        files = file_store(request.app)
    except NoBatchState as exc:
        return _cross_failure(request, "openai", exc)
    return _json_response(
        {"id": file_id, "object": "file", "deleted": files.delete(file_id)},
        get_request_id(request),
    )


def _first_request_model(data: bytes) -> tuple[str, str] | None:
    """The client format and model an uploaded JSONL's first line names."""
    from ..proxy.batch_cross import openai_client_format

    for line in data.splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            return None
        if not isinstance(entry, dict):
            return None
        body = entry.get("body")
        model = body.get("model") if isinstance(body, dict) else None
        if not isinstance(model, str) or not model:
            return None
        return openai_client_format(entry.get("url")), model
    return None


async def _local_batch_upload(request: Any, config: GatewayConfig) -> Response | None:
    """Keep a batch upload the upstream must not see, or ``None`` to relay it.

    The decision is made from the file's first request line: a model that
    routes to a provider of another dialect makes this a cross-dialect
    batch, so the file is stored under the gateway's own id.  Anything else —
    a same-dialect batch, an unconfigured model, a body that is not the
    gateway's to read — falls through to B3's byte-for-byte relay.
    """
    from ..batch.multipart import parse_multipart
    from ..proxy.batch_cross import (
        CrossTarget,
        resolve_cross_target,
    )
    from .batch_cross_routes import explicit_provider

    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type or not request.body:
        return None
    try:
        parts = parse_multipart(request.body, content_type)
    except ValueError:
        return None
    file_part = parts.get("file")
    purpose = parts.get("purpose")
    if file_part is None or purpose is None or purpose.data.strip() != b"batch":
        return None
    first = _first_request_model(file_part.data)
    if first is None:
        return None
    client_format, model = first
    outcome = resolve_cross_target(
        config,
        client_format=client_format,
        models=[model],
        explicit_provider=explicit_provider(request),
    )
    if not isinstance(outcome, CrossTarget):
        return None
    try:
        files = file_store(request.app)
    except NoBatchState as exc:
        return _cross_failure(request, "openai", exc)
    record = files.put(
        file_part.data,
        filename=file_part.filename or "batch.jsonl",
        purpose="batch",
    )
    return _json_response(
        {
            "id": record.file_id,
            "object": "file",
            "bytes": record.size,
            "created_at": record.created_at,
            "filename": record.filename,
            "purpose": "batch",
            "status": "processed",
        },
        get_request_id(request),
    )


def _gateway_batch_id(batch_id: str) -> bool:
    return batch_id.startswith("bcl_")


def _parsed_json(body: Any) -> Any:
    try:
        return json.loads(body or b"{}")
    except ValueError:
        return None


def _not_found(request: Any, surface: Surface) -> Response:
    response = error_response_for_source(
        surface_format(surface),
        404,
        "no such batch",
        error_type="invalid_request_error",
    )
    response.headers["x-request-id"] = get_request_id(request)
    return response


def _cross_result(
    request: Any, surface: Surface, body: dict[str, Any] | None
) -> Response:
    """A cross-dialect JSON answer, or the surface's 404 for another id."""
    if body is None:
        return _not_found(request, surface)
    _note_cross(body.get("id") or body.get("name"))
    return _json_response(body, get_request_id(request))


# ===================== OpenAI: Files API =====================


async def _openai_files_create(request: Any, config: GatewayConfig) -> Response:
    if (local := await _local_batch_upload(request, config)) is not None:
        return local
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    if (oversized := _body_too_large(request, "openai")) is not None:
        return oversized
    resolved: ResolvedBatchProvider = request.state.batch_provider
    if not resolved.batch.supports_files:
        return _resolution_error("unsupported", "openai", get_request_id(request))
    content_type = request.headers.get("content-type", "multipart/form-data")
    return await _relay(
        request,
        "openai",
        method="POST",
        url=files_url(resolved),
        data=request.body,
        content_type=content_type,
        job_id=None,
    )


async def _openai_files_list(request: Any, config: GatewayConfig) -> Response:
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    qs = _forwarded_query(request)
    return await _relay(
        request,
        "openai",
        method="GET",
        url=f"{files_url(resolved)}?{qs}" if qs else files_url(resolved),
        data=None,
        content_type=None,
        job_id=None,
    )


async def _openai_files_get(
    request: Any, config: GatewayConfig, file_id: str
) -> Response:
    if (local := _local_file(request, file_id)) is not None:
        return local
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "openai",
        method="GET",
        url=files_url(resolved, f"/{file_id}"),
        data=None,
        content_type=None,
        job_id=file_id,
    )


async def _openai_files_content(
    request: Any, config: GatewayConfig, file_id: str
) -> Response | StreamingResponse:
    if (local := _local_file_content(request, file_id)) is not None:
        return local
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay_stream(
        request,
        "openai",
        method="GET",
        url=files_url(resolved, f"/{file_id}/content"),
        job_id=file_id,
    )


async def _openai_files_delete(
    request: Any, config: GatewayConfig, file_id: str
) -> Response:
    if (local := _local_file_delete(request, file_id)) is not None:
        return local
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "openai",
        method="DELETE",
        url=files_url(resolved, f"/{file_id}"),
        data=None,
        content_type=None,
        job_id=file_id,
    )


# ===================== OpenAI: Batches API =====================


async def _openai_batches_create(request: Any, config: GatewayConfig) -> Response:
    try:
        cross = await create_openai(request, config)
    except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
        return _cross_failure(request, "openai", exc)
    if cross is not None:
        _note_cross(cross.get("id"))
        return _json_response(cross, get_request_id(request))
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    if (oversized := _body_too_large(request, "openai")) is not None:
        return oversized
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "openai",
        method="POST",
        url=batch_url(resolved, "create"),
        data=request.body,
        content_type="application/json",
        job_id=None,
    )


async def _openai_batches_get(
    request: Any, config: GatewayConfig, batch_id: str
) -> Response:
    if _gateway_batch_id(batch_id):
        try:
            body = await get_job(request, batch_id)
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "openai", exc)
        return _cross_result(request, "openai", body)
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "openai",
        method="GET",
        url=batch_url(resolved, "retrieve", batch_id=batch_id),
        data=None,
        content_type=None,
        job_id=batch_id,
    )


async def _openai_batches_cancel(
    request: Any, config: GatewayConfig, batch_id: str
) -> Response:
    if _gateway_batch_id(batch_id):
        try:
            body = await cancel_job(request, batch_id)
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "openai", exc)
        return _cross_result(request, "openai", body)
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "openai",
        method="POST",
        url=batch_url(resolved, "cancel", batch_id=batch_id),
        data=None,
        content_type=None,
        job_id=batch_id,
    )


async def _openai_batches_list(request: Any, config: GatewayConfig) -> Response:
    gate = _gate(request, config, "openai")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    base = batch_collection_url(resolved)
    qs = _forwarded_query(request)
    return await _relay(
        request,
        "openai",
        method="GET",
        url=f"{base}?{qs}" if qs else base,
        data=None,
        content_type=None,
        job_id=None,
    )


# ===================== Anthropic: Message Batches API =====================


async def _anthropic_batches_create(request: Any, config: GatewayConfig) -> Response:
    parsed = _parsed_json(request.body)
    if isinstance(parsed, dict) and isinstance(parsed.get("requests"), list):
        try:
            cross = await create_inline(
                request, config, client_format="messages", container=parsed
            )
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "anthropic", exc)
        if cross is not None:
            _note_cross(cross.get("id"))
            return _json_response(cross, get_request_id(request))
    gate = _gate(request, config, "anthropic")
    if gate is not None:
        return gate
    if (oversized := _body_too_large(request, "anthropic")) is not None:
        return oversized
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "anthropic",
        method="POST",
        url=batch_url(resolved, "create"),
        data=request.body,
        content_type="application/json",
        job_id=None,
    )


async def _anthropic_batches_get(
    request: Any, config: GatewayConfig, batch_id: str
) -> Response:
    if _gateway_batch_id(batch_id):
        try:
            body = await get_job(request, batch_id)
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "anthropic", exc)
        return _cross_result(request, "anthropic", body)
    gate = _gate(request, config, "anthropic")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "anthropic",
        method="GET",
        url=batch_url(resolved, "retrieve", batch_id=batch_id),
        data=None,
        content_type=None,
        job_id=batch_id,
    )


async def _anthropic_batches_cancel(
    request: Any, config: GatewayConfig, batch_id: str
) -> Response:
    if _gateway_batch_id(batch_id):
        try:
            body = await cancel_job(request, batch_id)
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "anthropic", exc)
        return _cross_result(request, "anthropic", body)
    gate = _gate(request, config, "anthropic")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "anthropic",
        method="POST",
        url=batch_url(resolved, "cancel", batch_id=batch_id),
        data=None,
        content_type=None,
        job_id=batch_id,
    )


async def _anthropic_batches_results(
    request: Any, config: GatewayConfig, batch_id: str
) -> Response | StreamingResponse:
    if _gateway_batch_id(batch_id):
        try:
            text = await results_body(request, batch_id)
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "anthropic", exc)
        if text is None:
            return _not_found(request, "anthropic")
        _note_cross(batch_id)
        return _text_response(text, get_request_id(request))
    gate = _gate(request, config, "anthropic")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay_stream(
        request,
        "anthropic",
        method="GET",
        url=batch_url(resolved, "results", batch_id=batch_id),
        job_id=batch_id,
    )


async def _anthropic_batches_list(request: Any, config: GatewayConfig) -> Response:
    gate = _gate(request, config, "anthropic")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    base = batch_collection_url(resolved)
    qs = _forwarded_query(request)
    return await _relay(
        request,
        "anthropic",
        method="GET",
        url=f"{base}?{qs}" if qs else base,
        data=None,
        content_type=None,
        job_id=None,
    )


# ===================== Gemini: batch job management =====================
# The create call (``:batchGenerateContent``) is wired into the existing
# google_generate chat route in ``routes_llm.py`` — it shares that route's
# path pattern and method, so it cannot be a second registration here.


async def gemini_batch_create(
    request: Any, config: GatewayConfig, model: str
) -> Response:
    """``POST /v1beta/models/{model}:batchGenerateContent``.

    Called from ``routes_llm.handle_google_generate``'s own suffix dispatch,
    under the same ``instrumented_handler`` wrapper the chat route already
    runs in — so this does not wrap itself a second time the way the other
    batch handlers in this module do via ``_wrap``.

    The path carries the model the *upstream* knows it by: a configured
    rename (``upstream_model``) is applied here, and nowhere else in this
    module, because Gemini's create call is the only batch path with a model
    in it.  The body's own JSON (which carries the request list) is relayed
    verbatim.
    """
    parsed = _parsed_json(request.body)
    if isinstance(parsed, dict) and isinstance(parsed.get("batch"), dict):
        try:
            cross = await create_inline(
                request,
                config,
                client_format="google_generate",
                container=parsed,
                model=model,
            )
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "google", exc)
        if cross is not None:
            _note_cross(cross.get("name"))
            return _json_response(cross, get_request_id(request))
    gate = _gate(request, config, "google", model=model)
    if gate is not None:
        return gate
    if (oversized := _body_too_large(request, "google")) is not None:
        return oversized
    resolved: ResolvedBatchProvider = request.state.batch_provider
    # Keep "/" so a model name that is itself a path (``tunedModels/...``)
    # still reaches the upstream whole.
    upstream_model = quote(resolved.upstream_model or model, safe="/")
    path = batch_url(resolved, "create", model=upstream_model)
    return await _relay(
        request,
        "google",
        method="POST",
        url=path,
        data=request.body,
        content_type="application/json",
        job_id=None,
    )


async def _gemini_batches_get(
    request: Any, config: GatewayConfig, batch_id: str
) -> Response:
    if _gateway_batch_id(batch_id):
        try:
            body = await get_job(request, batch_id)
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "google", exc)
        return _cross_result(request, "google", body)
    gate = _gate(request, config, "google")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "google",
        method="GET",
        url=batch_url(resolved, "retrieve", batch_id=batch_id),
        data=None,
        content_type=None,
        job_id=batch_id,
    )


async def _gemini_batches_cancel(
    request: Any, config: GatewayConfig, batch_id: str
) -> Response:
    if _gateway_batch_id(batch_id):
        try:
            body = await cancel_job(request, batch_id)
        except (CrossRefusal, BatchUpstreamError, NoBatchState) as exc:
            return _cross_failure(request, "google", exc)
        return _cross_result(request, "google", body)
    gate = _gate(request, config, "google")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    return await _relay(
        request,
        "google",
        method="POST",
        url=batch_url(resolved, "cancel", batch_id=batch_id),
        data=None,
        content_type=None,
        job_id=batch_id,
    )


async def _gemini_batches_list(request: Any, config: GatewayConfig) -> Response:
    gate = _gate(request, config, "google")
    if gate is not None:
        return gate
    resolved: ResolvedBatchProvider = request.state.batch_provider
    base = batch_collection_url(resolved)
    qs = _forwarded_query(request)
    return await _relay(
        request,
        "google",
        method="GET",
        url=f"{base}?{qs}" if qs else base,
        data=None,
        content_type=None,
        job_id=None,
    )


# ===================== Registration =====================


def _wrap(handler: Any, *, surface: Surface, model_type: str = "llm") -> Any:
    # ``model_type`` stays "llm": the usage-column shape a row's model_type
    # picks (``contracts.usage.normalize``) only knows the four model-type
    # registry entries, and introducing "batch" there is the whole "Adding a
    # new model type" checklist (routes, admin UI, ...) — far more than a
    # relay needs.  "batch_mode"/"batch_job_id" in ``ctx.profile`` are what
    # tells a batch row apart from an ordinary chat one; see ``_relay``.
    async def _route(request: Any, **path_params: Any) -> Response | StreamingResponse:
        config = request.app.gateway_config
        assert config is not None

        async def _handle(request: Any, config: GatewayConfig) -> Any:
            return await handler(request, config, **path_params)

        return await instrumented_handler(
            request,
            config,
            _handle,
            source_format=_error_format(surface),
            model_type=model_type,
            error_phase="relay",
            error_format=_error_format(surface),
        )

    return _route


def _openai_or_gemini(openai_handler: Any, gemini_handler: Any) -> Any:
    """One route for a path both the OpenAI and the Gemini lane answer.

    ``x-goog-api-key`` is Google's own client credential header and a form the
    gateway's auth already accepts, so its presence says which lane the request
    means (see ``google_versions``); everything else stays with the OpenAI
    relay, which is what the path has served since B3.
    """
    openai_route = _wrap(openai_handler, surface="openai")
    gemini_route = _wrap(gemini_handler, surface="google")

    async def _route(request: Any, **path_params: Any) -> Any:
        if request.headers.get("x-goog-api-key"):
            return await gemini_route(request, **path_params)
        return await openai_route(request, **path_params)

    return _route


def register_batch_routes(app: App) -> None:
    """Register the OpenAI/Anthropic/Gemini batch-management routes.

    The Gemini *create* call is not here: it shares a path and method with
    the existing chat route and is dispatched from inside
    ``routes_llm.handle_google_generate`` instead.
    """
    app.route("/v1/files", methods=["POST"])(
        _wrap(_openai_files_create, surface="openai")
    )
    app.route("/v1/files", methods=["GET"])(_wrap(_openai_files_list, surface="openai"))
    app.route("/v1/files/<file_id>", methods=["GET"])(
        _wrap(_openai_files_get, surface="openai")
    )
    app.route("/v1/files/<file_id>/content", methods=["GET"])(
        _wrap(_openai_files_content, surface="openai")
    )
    app.route("/v1/files/<file_id>", methods=["DELETE"])(
        _wrap(_openai_files_delete, surface="openai")
    )

    app.route("/v1/batches", methods=["POST"])(
        _wrap(_openai_batches_create, surface="openai")
    )
    # Two of these paths are shared with the Gemini lane under ``/v1``
    # (#1936): ``GET /v1/batches/{id}`` and ``GET /v1/batches`` mean the same
    # URL to an OpenAI client and to a Google one.  The request's own Google
    # credential header picks the lane; without it the OpenAI relay answers,
    # which is what every existing client sends.
    app.route("/v1/batches/<batch_id>", methods=["GET"])(
        _openai_or_gemini(_openai_batches_get, _gemini_batches_get)
    )
    app.route("/v1/batches/<batch_id>/cancel", methods=["POST"])(
        _wrap(_openai_batches_cancel, surface="openai")
    )
    app.route("/v1/batches", methods=["GET"])(
        _openai_or_gemini(_openai_batches_list, _gemini_batches_list)
    )

    app.route("/v1/messages/batches", methods=["POST"])(
        _wrap(_anthropic_batches_create, surface="anthropic")
    )
    app.route("/v1/messages/batches/<batch_id>", methods=["GET"])(
        _wrap(_anthropic_batches_get, surface="anthropic")
    )
    app.route("/v1/messages/batches/<batch_id>/cancel", methods=["POST"])(
        _wrap(_anthropic_batches_cancel, surface="anthropic")
    )
    app.route("/v1/messages/batches/<batch_id>/results", methods=["GET"])(
        _wrap(_anthropic_batches_results, surface="anthropic")
    )
    app.route("/v1/messages/batches", methods=["GET"])(
        _wrap(_anthropic_batches_list, surface="anthropic")
    )

    # Gemini's job reads at ``/v1beta``.  Its ``:cancel`` shape collides with
    # nothing, so it gets a plain ``/v1`` twin through the helper; the reads
    # that *do* share a URL with OpenAI are dispatched above, under their
    # ``/v1`` registration.
    cancel = _wrap(_gemini_batches_cancel, surface="google")
    for path in google_route_paths("/v1beta/batches/<batch_id>:cancel"):
        app.route(path, methods=["POST"])(cancel)
    app.route("/v1beta/batches/<batch_id>", methods=["GET"])(
        _wrap(_gemini_batches_get, surface="google")
    )
    app.route("/v1beta/batches", methods=["GET"])(
        _wrap(_gemini_batches_list, surface="google")
    )


__all__ = ["register_batch_routes"]
