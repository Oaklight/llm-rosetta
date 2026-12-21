"""Async model test task route handlers."""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from typing import TYPE_CHECKING, Any

from llm_rosetta.contracts.usage import read_usage, usage_object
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

#: A 64x64 PNG, small enough to keep the vision probe cheap and large enough
#: that providers rejecting tiny images still answer about the content.
_PROBE_IMAGE = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAXElEQVR42u3PMREAMAzEsMB5OAVb"
    "OAFRCMWQIZt8JqDqZPXcs3oBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIwBOb36Ww4AAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAYNwHFwPxeHkYibMAAAAASUVORK5CYII="
)

_PROBE_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    },
}

#: Words an upstream error must carry before a 4xx is read as "this model
#: cannot do that".  A bare 400 is not evidence: it can be a malformed body,
#: a bad model id, or a provider-specific parameter check.
_CAPABILITY_ERROR_WORDS = {
    "vision": ("image", "vision", "multimodal", "media", "content type"),
    "tools": ("tool", "function", "tool_choice"),
    "reasoning": ("reasoning", "thinking", "effort", "budget"),
    "text": (),
}

#: The probe image's top-left quarter is red.  A vision answer must name that
#: color: an empty answer, a refusal, or a text-only reply says the image was
#: not read, which is exactly the case a vision declaration has to catch.
_VISION_ANSWER_WORDS = ("red", "reddish", "crimson", "scarlet")

#: Binary claims the vision probe asks the model to judge in one JSON object.
#: Each quadrant is paired with the color the *other* half of the image carries
#: there, so a model that answers ``true`` everywhere, echoes the schema, or
#: guesses from the prompt fails the control pair and does not count as seeing.
_VISION_BINARY_CLAIMS: tuple[tuple[str, bool], ...] = (
    ("top_left_red", True),
    ("top_left_green", False),
    ("top_right_red", False),
    ("top_right_green", True),
    ("bottom_left_blue", True),
    ("bottom_left_white", False),
    ("bottom_right_blue", False),
    ("bottom_right_white", True),
)


def _vision_binary_match(content: str) -> bool:
    """Whether *content* carries the probe's exact binary vision judgement.

    The parser reads every JSON object in the text (code fences and a short
    sentence around the object are tolerated) and accepts only values that
    are JSON booleans matching every expected claim.  A missing, string,
    partial or wrong-valued object is not evidence.
    """
    expected = dict(_VISION_BINARY_CLAIMS)
    decoder = json.JSONDecoder()
    cursor = 0
    while cursor < len(content):
        start = content.find("{", cursor)
        if start < 0:
            return False
        try:
            obj, end = decoder.raw_decode(content[start:])
        except json.JSONDecodeError:
            cursor = start + 1
            continue
        cursor = start + end
        if not isinstance(obj, dict):
            continue
        if not all(isinstance(obj.get(key), bool) for key in expected):
            continue
        if all(obj[key] is want for key, want in expected.items()):
            return True
    return False


def _probe_payload(model: str, capability: str) -> dict[str, Any]:
    """The smallest Chat Completions request that can answer *capability*.

    The gateway is the probe's upstream: it converts this request to the
    selected lane's dialect, so one payload shape covers every provider.
    """
    if capability == "text":
        return {
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        }
    if capability == "tools":
        return {
            "model": model,
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": "What is the weather in San Francisco? You must call the get_weather tool.",
                }
            ],
            "tools": [_PROBE_WEATHER_TOOL],
            "tool_choice": "required",
        }
    if capability == "vision":
        keys = ", ".join(f'"{key}"' for key, _ in _VISION_BINARY_CLAIMS)
        return {
            "model": model,
            "max_tokens": 96,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Look at the 2x2 grid of solid colors in this "
                                "image. Reply with only one JSON object whose "
                                f"keys are: {keys}. Set each key to true or "
                                "false according to whether that quadrant has "
                                "that color; add no prose."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": _PROBE_IMAGE}},
                    ],
                }
            ],
        }
    if capability == "reasoning":
        # Keep the budget above the 1024-token floor dialect converters use
        # to derive an Anthropic thinking budget, and ask for an explanation
        # so a model that accepts the control actually exercises it instead
        # of answering the arithmetic directly.  ``reasoning_effort`` is the
        # canonical Chat field; the gateway converts it to each lane's
        # dialect (Responses reasoning.effort, Anthropic output_config.effort,
        # Google thinking_level, ...).
        return {
            "model": model,
            "max_tokens": 2048,
            "reasoning_effort": "medium",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "What is 15 * 37 + 123? Explain your steps briefly, "
                        "then give the final answer."
                    ),
                }
            ],
        }
    raise ValueError(f"Unknown capability: {capability!r}")


def _body_text(body: Any) -> str:
    """The body as lowercase text, for the error-word check."""
    try:
        return json.dumps(body, ensure_ascii=False).lower()
    except Exception:
        return str(body).lower()


def _has_choice(body: Any) -> bool:
    return (
        isinstance(body, dict)
        and isinstance(body.get("choices"), list)
        and bool(body["choices"])
    )


def _has_tool_call(body: Any) -> bool:
    if not _has_choice(body):
        return False
    choice = body["choices"][0]
    if not isinstance(choice, dict):
        return False
    message = choice.get("message")
    if isinstance(message, dict) and message.get("tool_calls"):
        return True
    return choice.get("finish_reason") == "tool_calls"


def _non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return True


def _positive_count(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, str):
        try:
            return int(value) > 0
        except ValueError:
            return False
    return False


_REASONING_MESSAGE_FIELDS = (
    "reasoning_content",
    "reasoning",
    "reasoning_text",
    "reasoning_details",
    "thinking",
    "thinking_blocks",
)
_REASONING_PART_TYPES = (
    "reasoning",
    "reasoning_text",
    "thinking",
    "redacted_thinking",
)


def _part_is_reasoning(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    part_type = str(part.get("type") or "").lower()
    if part_type not in _REASONING_PART_TYPES:
        return False
    if part_type == "redacted_thinking":
        return True
    return any(
        _non_empty(part.get(key)) for key in ("text", "reasoning", "thinking", "data")
    )


def _message_has_reasoning(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    if any(_non_empty(message.get(field)) for field in _REASONING_MESSAGE_FIELDS):
        return True
    content = message.get("content")
    return isinstance(content, list) and any(
        _part_is_reasoning(part) for part in content
    )


def _usage_has_reasoning(body: Any) -> bool:
    if not isinstance(body, dict):
        return False
    usage = body.get("usage")
    if isinstance(usage, dict):
        details_lists = (
            usage.get("completion_tokens_details"),
            usage.get("output_tokens_details"),
            usage,
        )
        if any(
            isinstance(details, dict)
            and _positive_count(details.get("reasoning_tokens"))
            for details in details_lists
        ):
            return True
        if any(
            _positive_count(usage.get(field))
            for field in ("reasoning_tokens", "thoughtsTokenCount")
        ):
            return True
        metadata = usage.get("usage_metadata")
        if isinstance(metadata, dict) and _positive_count(
            metadata.get("thoughtsTokenCount")
        ):
            return True
    usage_obj = usage_object(
        "chat_completions", body if isinstance(body, dict) else None
    )
    if usage_obj is None:
        return False
    return bool(read_usage("chat_completions", usage_obj).get("reasoning_tokens"))


def _has_reasoning(body: Any) -> bool:
    """Whether a 2xx answer shows the model produced reasoning.

    Providers expose the trace under several names after conversion:
    ``reasoning_content`` / ``reasoning`` (Chat Completions), ``reasoning_text``
    (Responses), ``reasoning_details`` (OpenRouter-style), thinking blocks in
    ``content`` or ``thinking_blocks``.  Any non-empty one is evidence, as is
    a positive reasoning-token count in the usage block (raw dialect fields
    included, in case a provider extension bypassed the canonical mapping).
    """
    if not _has_choice(body):
        return False
    choice = body["choices"][0]
    message = choice.get("message") if isinstance(choice, dict) else None
    return _message_has_reasoning(message) or _usage_has_reasoning(body)


def _has_vision(body: Any) -> bool:
    """Whether a 2xx answer shows the model actually read the image.

    A non-empty reply is not enough: a model without vision may answer the
    text prompt anyway, or refuse in prose.  The probe asks for the image's
    four quadrant colors as one JSON object of boolean claims (with control
    claims that must be false); a plain prose answer still has to name the
    top-left quarter's red, as before.
    """
    if not _has_choice(body):
        return False
    choice = body["choices"][0]
    message = choice.get("message") if isinstance(choice, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    if not isinstance(content, str) or not content.strip():
        return False
    if _vision_binary_match(content):
        return True
    text = content.lower()
    return any(
        re.search(rf"\b{re.escape(word)}\b", text) for word in _VISION_ANSWER_WORDS
    )


def interpret_probe(
    capability: str, status_code: int | None, body: Any
) -> dict[str, Any]:
    """Read one probe response as supported, unsupported or unknown.

    The three states are deliberate: a 2xx without the expected field (a model
    that answered instead of calling the tool, a provider that ignored
    ``reasoning_effort``) and every authentication, quota or network failure
    are ``unknown``.  Only a capability-shaped rejection from the upstream is
    allowed to narrow the entry.
    """
    if status_code is None:
        return {"result": "unknown", "reason": "the probe got no response"}
    if 200 <= status_code < 300:
        if capability == "text":
            ok = _has_choice(body)
        elif capability == "tools":
            ok = _has_tool_call(body)
        elif capability == "vision":
            ok = _has_vision(body)
        elif capability == "reasoning":
            ok = _has_reasoning(body)
        else:
            ok = False
        if ok:
            return {"result": "supported"}
        return {
            "result": "unknown",
            "reason": "the response did not show the requested capability",
        }
    if status_code in (400, 404, 405, 415, 422):
        text = _body_text(body)
        words = _CAPABILITY_ERROR_WORDS.get(capability, ())
        if words and any(word in text for word in words):
            return {
                "result": "unsupported",
                "reason": f"the upstream rejected the request with HTTP {status_code}",
            }
    return {
        "result": "unknown",
        "reason": f"the upstream answered HTTP {status_code}",
    }


def _record_probe(
    update: dict[str, Any],
    probe: str | None,
    status_code: int | None = None,
    body: Any = None,
    reason: str | None = None,
) -> None:
    """Attach a probe verdict to a task update, when this is a probe.

    A terminal state that is not a response (cancellation, timeout, transport
    error) passes *reason*: the probe could not reach a verdict, so it is
    ``unknown`` rather than a narrowing of the entry.
    """
    if not probe:
        return
    update["capability"] = probe
    update["probe_result"] = (
        {"result": "unknown", "reason": reason}
        if reason is not None
        else interpret_probe(probe, status_code, body)
    )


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


def _test_request_headers(
    task_id: str,
    internal_token: str,
    payload: dict[str, Any],
    *,
    provider: str | None,
    probe: str | None,
    lane: tuple[str, str | None] | None,
    probe_lane: tuple[str, str | None] | None,
) -> dict[str, str]:
    """Build the internal self-call headers for one test task."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {internal_token}",
    }
    # Route the test to one provider of a multi-provider model instead
    # of letting the strategy choose.
    if provider:
        headers["X-Rosetta-Provider-Pin"] = provider
    # A probe names one exact lane.  The lane flag is what lets the
    # upstream half be absent for a lane that inherits the model-level
    # name, without turning into "pin no lane at all".
    if lane is not None:
        headers["X-Rosetta-Provider-Pin"] = lane[0]
        headers["X-Rosetta-Lane-Pin"] = "1"
        if lane[1] is not None:
            headers["X-Rosetta-Upstream-Pin"] = lane[1]
    if probe:
        headers["X-Rosetta-Capability-Probe"] = probe
    if probe_lane is not None:
        # The fetch drawer probes an unsaved model: name the configured
        # provider and upstream directly instead of a routing-table
        # entry, so the chat route builds a one-lane probe selection.
        headers["X-Rosetta-Probe-Provider"] = probe_lane[0]
        if probe_lane[1]:
            headers["X-Rosetta-Probe-Upstream"] = probe_lane[1]
    # A tool-bearing request needs a declared conversation: an ACP
    # lane refuses one without a conversation to carry the tool
    # result back to.  The test names its own; the result is the
    # client's next request, not a second call made here.  A request
    # without tools needs no session and leaves no ledger entry.
    if payload.get("tools"):
        headers["x-claude-code-session-id"] = f"admin-test-{task_id}"
    return headers


async def _run_test_task(
    task_id: str,
    endpoint: str,
    payload: dict[str, Any],
    internal_token: str,
    proxy_url: str | None,  # noqa: ARG001 — reserved for future use
    provider: str | None = None,
    probe: str | None = None,
    lane: tuple[str, str | None] | None = None,
    probe_lane: tuple[str, str | None] | None = None,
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
            headers = _test_request_headers(
                task_id,
                internal_token,
                payload,
                provider=provider,
                probe=probe,
                lane=lane,
                probe_lane=probe_lane,
            )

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
            # carry the synthetic result back, which the test must show.  A
            # probe is different: the capability was demonstrated by the
            # first response, and the follow-up is only cleanup for a lane
            # that holds its turn open.
            if reported is not None and (status_code < 400 or probe):
                status_code, body = reported

            update: dict[str, Any] = {
                "status": "done",
                "status_code": status_code,
                "body": body,
            }
            _record_probe(update, probe, status_code, body)
            _test_tasks[task_id].update(update)
        finally:
            await client.aclose()
    except asyncio.CancelledError:
        update = {"status": "cancelled"}
        _record_probe(update, probe, reason="the probe was cancelled")
        _test_tasks[task_id].update(update)
    except asyncio.TimeoutError:
        update = {
            "status": "error",
            "error": f"Test timed out after {_TASK_TIMEOUT}s",
        }
        _record_probe(update, probe, reason="the probe timed out")
        _test_tasks[task_id].update(update)
    except Exception as exc:
        update = {
            "status": "error",
            "error": str(exc),
        }
        _record_probe(update, probe, reason=str(exc))
        _test_tasks[task_id].update(update)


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


async def start_capability_probe(request: Any, **kwargs: Any) -> Response:
    """Probe one capability of a saved model entry.

    The edit-model drawer calls this after the entry exists: the probe needs a
    real route, a saved lane and the provider's credential.  The probe runs
    through the gateway's own chat route (the same self-call the model test
    uses), pinned to the lane, and its ``X-Rosetta-Capability-Probe`` header
    keeps the entry's current declaration from hiding the capability being
    tested.

    POST /admin/api/config/models/<name>/probe-capability
    Body: ``{capability, provider?, upstream_model?}``
    """
    body, err = parse_json_body(request)
    if err is not None:
        return err
    if not isinstance(body, dict):
        return JSONResponse({"error": "The body must be an object"}, status_code=400)

    name = request.path_params["name"]
    capability = body.get("capability")
    known = catalogue().entry_capabilities()
    if not isinstance(capability, str) or capability not in known:
        return JSONResponse(
            {"error": (f"'capability' must be one of {', '.join(sorted(known))}")},
            status_code=400,
        )

    config = _get_gateway_config(request)
    if config is None:
        return JSONResponse({"error": "No config loaded"}, status_code=500)
    route = getattr(config, "models", {}).get(name)
    if route is None:
        return JSONResponse({"error": f"Model '{name}' not found"}, status_code=404)

    provider = body.get("provider")
    upstream = body.get("upstream_model")
    provider = provider if isinstance(provider, str) and provider else None
    upstream = upstream if isinstance(upstream, str) else None

    entries = list(getattr(route, "providers", ()) or ())
    # An entry with no upstream of its own serves the model-level fallback,
    # exactly as route resolution reads it.  A probe that named that fallback
    # must find the lane, not miss it because only the model carries the name.
    fallback = (getattr(config, "model_upstream_names", {}) or {}).get(name)

    def _effective_upstream(entry: Any) -> str:
        return getattr(entry, "upstream_model", None) or fallback or ""

    candidates = entries
    if provider:
        candidates = [
            entry for entry in candidates if getattr(entry, "name", "") == provider
        ]
    if upstream is not None:
        candidates = [
            entry for entry in candidates if _effective_upstream(entry) == upstream
        ]
    if not candidates:
        return JSONResponse(
            {
                "error": (
                    f"Model '{name}' has no lane matching provider "
                    f"{provider or '(any)'} and upstream {upstream or '(any)'}"
                )
            },
            status_code=404,
        )
    if len(candidates) > 1:
        return JSONResponse(
            {
                "error": (
                    "This model has more than one matching lane; name both "
                    "provider and upstream_model"
                )
            },
            status_code=400,
        )
    entry = candidates[0]
    provider_name = getattr(entry, "name", "")
    pinfo = getattr(config, "providers", {}).get(provider_name)
    if pinfo is None:
        return JSONResponse(
            {"error": f"Provider '{provider_name}' not found"}, status_code=404
        )
    if getattr(pinfo, "credentials_pending", False):
        return JSONResponse(
            {
                "error": (
                    f"Provider '{provider_name}' is still starting up; retry "
                    "when its credential is ready"
                )
            },
            status_code=409,
        )

    internal_token = admin_context(request).internal_token()
    if not internal_token:
        return JSONResponse({"error": "No internal token available"}, status_code=500)

    host, port = admin_context(request).bind_address()
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    base_url = f"http://{host}:{port}"

    task_id = uuid.uuid4().hex[:12]
    _test_tasks[task_id] = {
        "status": "pending",
        "started": time.monotonic(),
        "_base_url": base_url,
        "capability": capability,
        "provider": provider_name,
    }
    asyncio_task = asyncio.create_task(
        _run_test_task(
            task_id,
            "/v1/chat/completions",
            _probe_payload(name, capability),
            internal_token,
            getattr(config, "proxy", None),
            probe=capability,
            lane=(provider_name, getattr(entry, "upstream_model", None)),
        )
    )
    _test_tasks[task_id]["_task_obj"] = asyncio_task
    return JSONResponse(
        {
            "task_id": task_id,
            "model": name,
            "provider": provider_name,
            "capability": capability,
        }
    )


async def start_provider_capability_probe(request: Any, **kwargs: Any) -> Response:
    """Probe one capability of a model on a configured provider, unsaved.

    The fetch drawer runs this before the model entry exists, so there is no
    saved route to resolve.  The provider is resolved here (credentials must
    already be ready) and the probe self-call carries the provider/upstream
    pair on internal-only headers; the chat route turns that pair into a
    one-lane probe selection.

    POST /admin/api/config/providers/<provider>/probe-capability
    Body: ``{model, capability, upstream_model?}``
    """
    body, err = parse_json_body(request)
    if err is not None:
        return err
    if not isinstance(body, dict):
        return JSONResponse({"error": "The body must be an object"}, status_code=400)

    provider_name = request.path_params["provider"]
    capability = body.get("capability")
    known = catalogue().entry_capabilities()
    if not isinstance(capability, str) or capability not in known:
        return JSONResponse(
            {"error": (f"'capability' must be one of {', '.join(sorted(known))}")},
            status_code=400,
        )
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        return JSONResponse(
            {"error": "'model' must be a non-empty string"}, status_code=400
        )
    model = model.strip()
    raw_upstream = body.get("upstream_model")
    upstream = (
        raw_upstream.strip()
        if isinstance(raw_upstream, str) and raw_upstream.strip()
        else model
    )

    config = _get_gateway_config(request)
    if config is None:
        return JSONResponse({"error": "No config loaded"}, status_code=500)
    pinfo = getattr(config, "providers", {}).get(provider_name)
    if pinfo is None:
        return JSONResponse(
            {"error": f"Provider '{provider_name}' not found"}, status_code=404
        )
    if getattr(pinfo, "credentials_pending", False):
        return JSONResponse(
            {
                "error": (
                    f"Provider '{provider_name}' is still starting up; retry "
                    "when its credential is ready"
                )
            },
            status_code=409,
        )

    internal_token = admin_context(request).internal_token()
    if not internal_token:
        return JSONResponse({"error": "No internal token available"}, status_code=500)
    host, port = admin_context(request).bind_address()
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    base_url = f"http://{host}:{port}"

    task_id = uuid.uuid4().hex[:12]
    _test_tasks[task_id] = {
        "status": "pending",
        "started": time.monotonic(),
        "_base_url": base_url,
        "capability": capability,
        "provider": provider_name,
    }
    asyncio_task = asyncio.create_task(
        _run_test_task(
            task_id,
            "/v1/chat/completions",
            _probe_payload(model, capability),
            internal_token,
            getattr(config, "proxy", None),
            probe=capability,
            probe_lane=(provider_name, upstream),
        )
    )
    _test_tasks[task_id]["_task_obj"] = asyncio_task
    return JSONResponse(
        {
            "task_id": task_id,
            "model": model,
            "provider": provider_name,
            "capability": capability,
        }
    )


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
