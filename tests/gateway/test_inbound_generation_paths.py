"""Client URL variants through the gateway and a recording HTTP upstream."""

from __future__ import annotations

import json

import pytest

from .batch_harness import (
    google_provider,
    openai_provider,
    raw_config,
    serve,
    start_batch_upstream,
)


@pytest.mark.parametrize(
    "path,body,terminal",
    [
        (
            "/v1/models/m:generateContent?alt=sse",
            {"contents": [{"parts": [{"text": "hi"}]}]},
            b"STOP",
        ),
        (
            "/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "model": "m",
                "stream": True,
            },
            b"[DONE]",
        ),
    ],
)
async def test_google_text_in_the_terminal_upstream_chunk(path, body, terminal):
    def reply(fake, net, method, upstream_path):
        assert method == "POST" and upstream_path.endswith("/m:streamGenerateContent")
        chunk = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "last words"}]},
                    "finishReason": "STOP",
                }
            ]
        }
        net.raw(
            200, ("data: " + json.dumps(chunk) + "\n\n").encode(), "text/event-stream"
        )
        return True

    with start_batch_upstream(reply) as (_, url):
        async with serve(
            raw_config(("g", google_provider(url)), models={"m": "g"})
        ) as gateway:
            status, _, wire = await gateway.request(
                "POST",
                path,
                body=json.dumps(body).encode(),
                content_type="application/json",
            )
            assert status == 200 and wire.count(b"last words") == 1 and terminal in wire


def _chat_choice(delta, finish, *, stream=False):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk" if stream else "chat.completion",
        "created": 123,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "delta" if stream else "message": delta,
                "finish_reason": finish,
            }
        ],
    }


def _answer(fake, net, method, path):
    if method != "POST":
        return False
    body = json.loads(fake.requests[-1].body)
    if path == "/v1/embeddings":
        net.json(200, {"model": "e", "data": [{"index": 0, "embedding": [0.5]}]})
    elif path != "/v1/chat/completions":
        return False
    elif body.get("stream"):
        chunks = [
            _chat_choice({"role": "assistant", "content": "hello"}, None, stream=True),
            _chat_choice({}, "stop", stream=True),
        ]
        data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        net.raw(200, (data + "data: [DONE]\n\n").encode(), "text/event-stream")
    elif body.get("tools") and body["messages"][-1]["role"] != "tool":
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        }
        net.json(
            200, _chat_choice({"role": "assistant", "tool_calls": [call]}, "tool_calls")
        )
    else:
        net.json(200, _chat_choice({"role": "assistant", "content": "hello"}, "stop"))
    return True


@pytest.fixture(scope="module")
def upstream():
    with start_batch_upstream(_answer) as (fake, url):
        provider = openai_provider(url)
        provider.update(embeddings_format="openai", embeddings_path="/embeddings")
        config = raw_config(
            ("p", provider),
            models={"m": "p", "e": {"type": "embeddings", "provider": "p"}},
        )
        yield fake, config


_CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
_RESPONSES = {"model": "m", "input": "hi"}
_GEMINI = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}


@pytest.mark.parametrize("prefix", ["", "/v1"])
async def test_openai_paths(upstream, prefix):
    fake, config = upstream
    async with serve(config) as gateway:
        for path, body, shape in [
            ("/chat/completions", _CHAT, "choices"),
            ("/responses", _RESPONSES, "output"),
        ]:
            status, _, answer = await gateway.json_request("POST", prefix + path, body)
            assert status == 200 and "hello" in json.dumps(answer[shape])
            status, headers, wire = await gateway.request(
                "POST",
                prefix + path,
                body=json.dumps({**body, "stream": True}).encode(),
                content_type="application/json",
            )
            assert status == 200 and "text/event-stream" in headers["content-type"]
            assert b"hello" in wire
            assert (
                b"data: [DONE]" if shape == "choices" else b"event: response.completed"
            ) in wire
        status, _, answer = await gateway.json_request(
            "POST", prefix + "/embeddings", {"model": "e", "input": "hi"}
        )
        assert status == 200 and answer["data"][0]["embedding"] == [0.5]
        assert fake.requests[-1].parsed_path == "/v1/embeddings"


@pytest.mark.parametrize("version", ["v1", "v1beta"])
@pytest.mark.parametrize("resource", ["m", "models/m", "publishers/google/models/m"])
async def test_gemini_paths(upstream, version, resource):
    fake, config = upstream
    path = f"/{version}/models/{resource}:"
    # A conflicting body model must never reach the upstream in place of the URL model.
    body = {**_GEMINI, "model": "other"}
    async with serve(config) as gateway:
        status, _, answer = await gateway.json_request(
            "POST", path + "generateContent", body
        )
        assert (
            status == 200
            and answer["candidates"][0]["content"]["parts"][0]["text"] == "hello"
        )
        for action in [
            "streamGenerateContent",
            "generateContent?alt=sse",
            "streamGenerateContent?alt=sse",
        ]:
            status, headers, wire = await gateway.request(
                "POST",
                path + action,
                body=json.dumps(body).encode(),
                content_type="application/json",
            )
            assert status == 200 and "text/event-stream" in headers["content-type"]
            chunks = [
                json.loads(line[6:])
                for line in wire.splitlines()
                if line.startswith(b"data: ")
            ]
            assert any("hello" in json.dumps(chunk["candidates"]) for chunk in chunks)
            assert chunks[-1]["candidates"][0]["finishReason"] == "STOP"
            assert json.loads(fake.requests[-1].body)["model"] == "m"


@pytest.mark.parametrize(
    "path,body",
    [
        ("/chat/completions", _CHAT),
        ("/responses", _RESPONSES),
        ("/v1/models/m:generateContent", _GEMINI),
    ],
)
async def test_client_replays_returned_tool_call(upstream, path, body):
    fake, config = upstream
    function = {"name": "lookup", "parameters": {"type": "object", "properties": {}}}
    if "messages" in body:
        tools = [{"type": "function", "function": function}]
    elif "input" in body:
        tools = [{"type": "function", **function}]
    else:
        tools = [{"functionDeclarations": [function]}]
    request = {**body, "tools": tools}
    async with serve(config) as gateway:
        status, _, answer = await gateway.json_request("POST", path, request)
        assert status == 200
        if "messages" in body:
            message = answer["choices"][0]["message"]
            call = message["tool_calls"][0]
            assert call["function"]["name"] == "lookup"
            request["messages"] = [
                *body["messages"],
                message,
                {"role": "tool", "tool_call_id": call["id"], "content": "found"},
            ]
        elif "input" in body:
            call = next(
                item for item in answer["output"] if item["type"] == "function_call"
            )
            assert call["name"] == "lookup"
            request["input"] = [
                {"role": "user", "content": "hi"},
                call,
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": "found",
                },
            ]
        else:
            message = answer["candidates"][0]["content"]
            call = message["parts"][0]["functionCall"]
            assert call["name"] == "lookup"
            request["contents"] = [
                *body["contents"],
                message,
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": call["name"],
                                "response": {"result": "found"},
                            }
                        }
                    ],
                },
            ]
        status, _, answer = await gateway.json_request("POST", path, request)
        assert status == 200 and "hello" in json.dumps(answer)
        messages = json.loads(fake.requests[-1].body)["messages"]
        assert messages[-1]["role"] == "tool" and "found" in messages[-1]["content"]
        assert messages[-1]["tool_call_id"] == messages[-2]["tool_calls"][0]["id"]


@pytest.mark.parametrize("prefix", ["", "/v1"])
async def test_model_defaults_are_opt_in_and_responses_still_requires_a_model(
    upstream, prefix
):
    _, config = upstream
    chat = {"messages": _CHAT["messages"]}
    embed = {"input": "hi"}
    async with serve(config) as gateway:
        for path, body in [("/chat/completions", chat), ("/embeddings", embed)]:
            status, _, answer = await gateway.json_request("POST", prefix + path, body)
            assert status == 400 and "model" in answer["error"]["message"]
    defaults = {
        **config["server"],
        "default_chat_model": "m",
        "default_embeddings_model": "e",
    }
    async with serve({**config, "server": defaults}) as gateway:
        for path, body in [
            ("/chat/completions", chat),
            ("/embeddings", embed),
            ("/embeddings", {**embed, "model": ""}),
        ]:
            status, _, answer = await gateway.json_request("POST", prefix + path, body)
            assert status == 200
        status, _, answer = await gateway.json_request(
            "POST", prefix + "/responses", embed
        )
        assert status == 400 and "model" in answer["error"]["message"]


async def test_invalid_requests_stay_local(upstream):
    fake, config = upstream
    before = len(fake.requests)
    async with serve(config) as gateway:
        for path, body, expected in [
            ("/chat/completions", {"model": "m"}, 400),
            ("/responses", {"model": "m"}, 400),
            ("/embeddings", {"model": "e"}, 400),
            ("/embeddings", [], 400),
            ("/responses", {"model": "unknown", "input": "hi"}, 404),
            ("/v1beta/models/m", _GEMINI, 400),
            ("/v1/models/:generateContent", _GEMINI, 400),
            ("/v1/models/m:unknown", _GEMINI, 404),
            ("/v1beta/models/unknown:generateContent", _GEMINI, 404),
        ]:
            status, _, wire = await gateway.request(
                "POST",
                path,
                body=json.dumps(body).encode(),
                content_type="application/json",
            )
            assert status == expected and isinstance(json.loads(wire)["error"], dict)
    assert len(fake.requests) == before


async def test_gemini_resource_and_default_chat_share_the_explicit_model_quota(
    upstream,
):
    _, config = upstream
    settings = {
        **config["server"],
        "default_chat_model": "m",
        "rate_limit": {"enabled": True, "per_model": "1/m"},
    }
    async with serve({**config, "server": settings}) as gateway:
        status, _, _ = await gateway.json_request(
            "POST", "/chat/completions", {"messages": _CHAT["messages"]}
        )
        assert status == 200
        status, _, answer = await gateway.json_request(
            "POST", "/v1beta/models/publishers/google/models/m:generateContent", _GEMINI
        )
        assert status == 429 and answer["error"]["status"] == "RESOURCE_EXHAUSTED"
