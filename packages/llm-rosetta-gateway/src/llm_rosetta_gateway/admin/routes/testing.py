"""Async model test task route handlers."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import TYPE_CHECKING, Any

from llm_rosetta_gateway._vendor.httpserver import (
    JSONResponse,
    Response,
    StreamingResponse,
)

if TYPE_CHECKING:
    from llm_rosetta_gateway.admin_api import GatewayConfig

from ...admin_api import admin_context, catalogue
from ._shared import parse_json_body

# In-memory store: task_id → {status, result, asyncio_task, started, ...}
_test_tasks: dict[str, dict[str, Any]] = {}
_MAX_TASK_AGE = 300  # seconds — auto-cleanup threshold
_TASK_TIMEOUT = 120  # seconds — per-task execution timeout

#: How many tool calls one admin test may answer before it stops following.
#: A well-behaved model finishes after one; the cap only keeps a loop from
#: consuming the whole task budget.
_MAX_TEST_TOOL_TURNS = 3

#: The synthetic result a test hands back for any tool the model calls.  The
#: test is about the call, not the tool's data.
_TEST_TOOL_RESULT = "18C and sunny"


def _response_body(response: Any) -> Any:
    """Parse a self-call's body, falling back to its text."""
    try:
        return response.json()
    except Exception:
        return response.text


def _tool_result_payload(
    payload: dict[str, Any], response: Any
) -> dict[str, Any] | None:
    """Build the follow-up that answers a tool call, when one is due.

    The panel reports the tool-call response, not this follow-up.  The admin
    test is a client that has no tool result of its own, and an ACP lane keeps
    the agent's ``session/prompt`` in flight — holding the agent lock — until
    a request carries the result.  Answering the call once is what gives the
    lane its lock back.  Chat Completions is the shape the built-in LLM tests
    send; another shape returns ``None``.
    """
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message")
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list) or not calls:
        return None
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    results = [
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "content": _TEST_TOOL_RESULT,
        }
        for call in calls
        if isinstance(call, dict) and call.get("id")
    ]
    if not results:
        return None
    follow = dict(payload)
    follow["messages"] = [
        *messages,
        {
            "role": "assistant",
            "content": message.get("content"),
            "tool_calls": calls,
        },
        *results,
    ]
    return follow


def _cleanup_stale_tasks() -> None:
    """Remove tasks older than _MAX_TASK_AGE."""
    now = time.monotonic()
    expired = [
        tid
        for tid, t in _test_tasks.items()
        if now - t.get("started", 0) > _MAX_TASK_AGE
    ]
    for tid in expired:
        task = _test_tasks.pop(tid, None)
        if task and not task.get("_task_obj", asyncio.Future()).done():
            task["_task_obj"].cancel()


async def _run_test_task(
    task_id: str,
    endpoint: str,
    payload: dict[str, Any],
    internal_token: str,
    proxy_url: str | None,  # noqa: ARG001 — reserved for future use
    provider: str | None = None,
) -> None:
    """Execute an upstream test request via a self-call to the gateway.

    Results are stored in ``_test_tasks[task_id]``.  This runs as an
    ``asyncio.Task`` so the admin API handler can return immediately.

    Important: we create a **dedicated** ``AsyncClient`` per task instead
    of reusing the shared pool from ``proxy.get_client()``.  The shared
    client serialises non-streaming requests with an ``asyncio.Lock``,
    which would deadlock when the self-call triggers the proxy handler
    that itself needs the same lock to call the upstream provider.
    """
    try:
        # Use a per-task client to avoid lock contention / deadlock
        # with the shared proxy client.
        client = catalogue().http_client(timeout=float(_TASK_TIMEOUT))
        try:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {internal_token}",
            }
            # Route the test to one provider of a multi-provider model instead
            # of letting the strategy choose.
            if provider:
                headers["X-Rosetta-Provider-Pin"] = provider
            # A tool-bearing request needs a declared conversation: an ACP
            # lane refuses one without a conversation to carry the tool
            # result back to.  The test names its own; the result is the
            # client's next request, not a second call made here.  A request
            # without tools needs no session and leaves no ledger entry.
            if payload.get("tools"):
                headers["x-claude-code-session-id"] = f"admin-test-{task_id}"

            base_url = _test_tasks[task_id].get("_base_url", "http://127.0.0.1:28765")
            url = f"{base_url}{endpoint}"

            # Enforce per-task timeout so hung upstream calls don't
            # linger for the full _MAX_TASK_AGE cleanup window.
            current = payload
            # The panel reports the call the model produced, so keep the
            # first tool-call response.  Following it answers the call and
            # returns the lane's locks; that body is cleanup, not a result.
            reported: tuple[int, Any] | None = None
            for _ in range(_MAX_TEST_TOOL_TURNS):
                resp = await asyncio.wait_for(
                    client.post(url, json=current, headers=headers),
                    timeout=_TASK_TIMEOUT,
                )
                assert catalogue().is_http_response(resp)
                body = _response_body(resp)
                if resp.status_code >= 400:
                    break
                follow = _tool_result_payload(current, body)
                if follow is None:
                    break
                if reported is None:
                    reported = (resp.status_code, body)
                current = follow

            status_code = resp.status_code
            # A later error outranks the call: it means the lane could not
            # carry the synthetic result back, which the test must show.
            if reported is not None and status_code < 400:
                status_code, body = reported

            _test_tasks[task_id].update(
                {
                    "status": "done",
                    "status_code": status_code,
                    "body": body,
                }
            )
        finally:
            await client.aclose()
    except asyncio.CancelledError:
        _test_tasks[task_id]["status"] = "cancelled"
    except asyncio.TimeoutError:
        _test_tasks[task_id].update(
            {
                "status": "error",
                "error": f"Test timed out after {_TASK_TIMEOUT}s",
            }
        )
    except Exception as exc:
        _test_tasks[task_id].update(
            {
                "status": "error",
                "error": str(exc),
            }
        )


def _get_gateway_config(request: Any) -> GatewayConfig | None:
    """Return the live GatewayConfig from the app or module."""
    return admin_context(request).served_config()


async def start_test(request: Any) -> Response:
    """Start an async model test.  Returns a task_id immediately.

    POST /admin/api/test
    Body: {endpoint: "/v1/...", payload: {...}}
    """
    _cleanup_stale_tasks()

    body, err = parse_json_body(request)
    if err:
        return err

    endpoint = body.get("endpoint")
    payload = body.get("payload")
    if not endpoint or not isinstance(payload, dict):
        return JSONResponse({"error": "Missing endpoint or payload"}, status_code=400)

    internal_token = admin_context(request).internal_token()
    if not internal_token:
        return JSONResponse({"error": "No internal token available"}, status_code=500)

    # Determine the base URL the gateway is listening on so the test
    # task can POST back to ourselves.
    host, port = admin_context(request).bind_address()
    # Always use 127.0.0.1 for self-calls — even if bound to 0.0.0.0
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    base_url = f"http://{host}:{port}"

    provider = body.get("provider") or None

    task_id = uuid.uuid4().hex[:12]
    _test_tasks[task_id] = {
        "status": "pending",
        "started": time.monotonic(),
        "_base_url": base_url,
    }

    # Determine proxy from gateway config
    gw_config = _get_gateway_config(request)
    proxy_url = gw_config.proxy if gw_config else None

    asyncio_task = asyncio.create_task(
        _run_test_task(task_id, endpoint, payload, internal_token, proxy_url, provider)
    )
    _test_tasks[task_id]["_task_obj"] = asyncio_task

    return JSONResponse({"task_id": task_id})


async def get_test_result(request: Any, task_id: str = "") -> Response:
    """Poll for a test task result.

    GET /admin/api/test/<task_id>
    """
    task = _test_tasks.get(task_id)
    if not task:
        return JSONResponse({"error": "Task not found"}, status_code=404)

    # Return only serialisable fields (skip _task_obj, _base_url)
    result: dict[str, Any] = {k: v for k, v in task.items() if not k.startswith("_")}
    return JSONResponse(result)


async def cancel_test(request: Any, task_id: str = "") -> Response:
    """Cancel a running test task.

    DELETE /admin/api/test/<task_id>
    """
    task = _test_tasks.get(task_id)
    if not task:
        return JSONResponse({"error": "Task not found"}, status_code=404)

    task_obj = task.get("_task_obj")
    if task_obj and not task_obj.done():
        task_obj.cancel()
        task["status"] = "cancelled"

    return JSONResponse({"ok": True})


async def relay_test_stream(request: Any) -> Response | StreamingResponse:
    """Relay a streaming test for the panel, keeping the token server-side.

    The panel's stream test posts here instead of calling the gateway's own
    ``/v1`` route.  The browser never holds the internal proxy token: this
    handler reads it at request time -- it is rotated on a timer, so a copy
    kept in the page goes stale -- and opens the call itself, relaying the
    bytes as they arrive.  ``/admin/api/test`` cannot carry a stream because
    it stores one terminal body.

    POST /admin/api/test/stream
    Body: {endpoint: "/v1/...", payload: {...}, provider?: "name"}
    """
    body, err = parse_json_body(request)
    if err is not None:
        return err
    if not isinstance(body, dict):
        return JSONResponse({"error": "The body must be an object"}, status_code=400)

    endpoint = body.get("endpoint", "/v1/chat/completions")
    if not isinstance(endpoint, str) or not endpoint.startswith("/"):
        return JSONResponse({"error": "'endpoint' must be a path"}, status_code=400)
    payload = body.get("payload")
    if not isinstance(payload, dict):
        return JSONResponse({"error": "Missing or invalid payload"}, status_code=400)
    provider = body.get("provider")

    internal_token = admin_context(request).internal_token()
    if not internal_token:
        return JSONResponse({"error": "No internal token available"}, status_code=500)

    host, port = admin_context(request).bind_address()
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    url = f"http://{host}:{port}{endpoint}"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {internal_token}",
    }
    # The panel's stream test names one provider's lane when the row carries it.
    if isinstance(provider, str) and provider:
        headers["X-Rosetta-Provider-Pin"] = provider
    # A tool-bearing request needs a declared conversation, the same rule the
    # task path follows; the stream test sends no tools, but a future one may.
    if payload.get("tools"):
        headers["x-claude-code-session-id"] = f"admin-stream-{uuid.uuid4().hex[:12]}"

    client = catalogue().http_client(timeout=float(_TASK_TIMEOUT))
    try:
        upstream = await asyncio.wait_for(
            client.post(url, json=payload, headers=headers, stream=True),
            timeout=_TASK_TIMEOUT,
        )
    except asyncio.TimeoutError:
        await client.aclose()
        return JSONResponse(
            {"error": f"Test timed out after {_TASK_TIMEOUT}s"}, status_code=504
        )
    except Exception as exc:  # noqa: BLE001 - the panel shows the cause
        await client.aclose()
        return JSONResponse({"error": f"The test call failed: {exc}"}, status_code=502)

    # A refusal is one JSON body, not a stream; hand it back with its status.
    if upstream.status_code >= 400:
        try:
            raw = await upstream.aread()
            content_type = upstream.headers.get("content-type", "application/json")
        finally:
            await upstream.aclose()
            await client.aclose()
        return Response(
            body=raw, status_code=upstream.status_code, content_type=content_type
        )

    content_type = upstream.headers.get("content-type", "text/event-stream")

    async def relay() -> Any:
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            # Runs on completion and on client disconnect alike; the upstream
            # connection must not outlive the relay.
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(
        relay(),
        headers={"Cache-Control": "no-cache"},
        content_type=content_type,
    )
