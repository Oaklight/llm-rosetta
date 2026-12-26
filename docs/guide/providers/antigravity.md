---
title: Google (Antigravity)
---

# Google (Antigravity)

The `antigravity--acp` shim serves a Google **Antigravity** plan through the
vendor's own `agy` CLI. It does not call Google's Code Assist API: the gateway
starts `agy acp` on the host and speaks the
[Agent Client Protocol](https://agentclientprotocol.com/) to it over stdio, so
the Google sign-in, the access token and the project stay with `agy`, exactly
as they do when you run `agy` yourself.

!!! warning "Read this before you point an account at it"
    Google's terms decide what may use the plan, and Google may suspend an
    account it sees used outside Antigravity's own client. Driving `agy` is the
    least indirect way to reach the plan from a gateway — it *is* the vendor's
    client — but it is still a plan you can lose. Use an account you can afford
    to lose, and do not ship this lane to users you cannot support.

## Why `agy` and not the API

Calling Code Assist directly with Antigravity's own OAuth client is the route
Google suspends accounts for: it sees a request that is not coming from
Antigravity's own client. Driving the vendor's CLI keeps every request inside
the client Google expects. `agy` therefore owns the credential, and this shim
declares none.

| Route | Who owns the sign-in | Status |
|:---|:---|:---|
| Code Assist API with Antigravity's OAuth client | the gateway | not offered — accounts get suspended |
| `agy acp` (this shim) | `agy` | the route this repository supports |

## Shims

| Shim Name | Base Type | Transport | Credentials |
|:---|:---|:---|:---|
| `antigravity--acp` | `acp` | `acp` (local process, stdio) | none — `agy` keeps the token |

`acp` is an **upstream-only** format: no client sends it to the gateway. A
provider of this type is a target for the formats you already serve, so a Chat
Completions, Messages, Responses or generateContent request reaches it after
conversion like any other provider.

## Prerequisites

- `agy` installed **on the gateway host**, on `PATH` (or name another command
  in `connection.acp_argv`), and signed in:

  ```bash
  agy            # first run: completes the Google sign-in
  agy acp        # what the gateway starts; Ctrl-D to leave
  ```

- A Google account that already has the Antigravity plan you intend to spend.
- Permission for the gateway process to spawn subprocesses. A container needs
  `agy` inside the image, or a mounted copy.

## Setup

1. Add a provider whose type is `antigravity--acp`. No API key.
2. Name it in a model's `providers` list, asking for a model `agy` serves (see
   [Models](#models)):

```jsonc
{
  "providers": {
    "antigravity": {
      "type": "antigravity--acp"
      // connection comes from the shim: transport "acp", argv ["agy", "acp"]
      // override either here:
      // "transport": "acp",
      // "acp_argv": ["/usr/local/bin/agy", "acp"]
    }
  },
  "models": {
    "gemini-3.1-pro": {
      "providers": [{"name": "antigravity"}]
    }
  }
}
```

3. Send a request. Streaming and non-streaming clients are both served: the
   gateway reads the agent's updates as they arrive and writes the client's own
   dialect.

## Sign-in and a persistent profile

The gateway gives each provider its own directory under its data directory,
`<data_dir>/lanes/<provider>` by default, and starts both the ACP agent and the
admin sign-in with `--gemini-dir` pointing at it. On desktop Linux `agy` keeps
the token in the keyring, which is shared by the machine; on a headless host or
in a container there is no keyring, and `agy` writes its file-based token under
that directory. Mount the gateway's data directory on a volume to reuse the
sign-in after a restart and after a new image is deployed. Set `lane.home` on the
provider entry to use another saved directory:

```jsonc
"antigravity": {
  "type": "antigravity--acp",
  "lane": {"home": "saved/antigravity-work"}
}
```

`lane` is the canonical block in 0.14.0; `acp` is its deprecated alias and still
works for one minor. A provider entry may carry one or the other, never both.

The Authentication card offers **Start browser sign-in**. It runs
`agy acp --login --gemini-dir <home>`, opens the Google URL, accepts the pasted
code, and reports the account. A headless host cannot be asked for the account,
so a successful sign-in also writes a non-secret marker
(`.llm-rosetta-login.json`) in the same directory; that marker is why the panel
still reads **Connected** after a restart. It holds a timestamp, never a token.

## Switching the agent version

The agent command names an **install**; `lane.home` names the **profile**. To
run a different `agy` build, point `lane.argv` at it and leave the home alone:

```jsonc
"antigravity": {
  "type": "antigravity--acp",
  "lane": {
    "home": "saved/antigravity-work",
    "argv": ["/opt/agy-1.7/bin/agy", "acp"]
  }
}
```

The older top-level `acp_argv` still works as an alias. Hardening follows the
executable name by default: a command whose executable is `agy` (`agy`,
`agy.real`, `agy.exe`) keeps `--gemini-dir`, the no-tools agent, the deny-all
`PreToolUse` hook and the session gate, so switching versions neither
re-enables host tools nor costs the sign-in.

A renamed download (`agy-1.7`) or a wrapper script is not recognised by name.
Set `"harden": true` to force the profile on that command — a wrapper must pass
`agy`'s flags through. With `"harden": false` the command runs as written; if
it starts `agy`, it must also name `--gemini-dir`, because otherwise the agent
and the sign-in cannot share a profile and the lane is refused.

A command that hides the whole call in a shell string
(`["bash", "-lc", "… agy acp"]`) has no literal `acp` token, so the panel
refuses to drive its sign-in; use `["<agy>", "acp"]`, or run the CLI's own
sign-in in that profile.

If the command already names `--gemini-dir`, that directory is the home the
sign-in writes. Leave `lane.home` unset, or set it to the same path: two
different directories are refused rather than split between the agent and its
sign-in.

## Models

The model name in the request is handed to the agent's own `model` option for
the session. The names are the agent's, not this repository's — fetch them from
the agent (`agy` lists its models; the ACP session also advertises a `model`
option with its choices). On an existing session whose history extends the
ledger record, a different requested model is switched in place with
`session/set_config_option`: a successful switch updates the ledger, taking the
model the agent reports in force when its answer names one. A refused switch is
logged and non-fatal: the session keeps its old model, the response reports
that old model rather than the requested one, and a later request naming the
new model retries the switch. A history that no longer extends the record
closes the session and replays into a fresh one on the requested model; a
refused switch on a new session likewise reports the session's model. A
`config_option_update` observed during a turn also moves the ledger's model,
while the started or suspended turn keeps the model it began with.

### Model discovery { #model-discovery }

The admin panel's **Fetch Models** action lists the agent's models without a
prompt. The ACP transport opens a throwaway session on the provider's existing
process, reads the session's complete `model` config option (from the
`session/new` response and any complete `config_option_update` already queued),
and closes the session. Discovery never enters the conversation ledger and
registers no MCP endpoint. An agent that advertises no `model` option, or a
`model` option with no values, is reported as such instead of falling back to
the session's current model or a vendor-invented list.

A successful advertised catalogue is cached for five minutes (`MODEL_CACHE_TTL`
= 300 seconds) per provider, keyed by a local, token-free account/plan
fingerprint (credential token digest, declared argv, lane home, and any local
account/plan facts or auth-exchange `account_id` / `describe` summary). The
cache is invalidated by a provider reload or teardown, a dropped process, an
observed `config_option_update`, or a changed fingerprint. A discovery that
began before an invalidation still answers its own caller, but is marked
`stale` and is not written back. ACP has no account/plan push notification, so
without an exchange identity the five-minute TTL is the freshness bound.

Listing failures keep the lane's own guidance in the fetch dialog, including a
sign-in instruction when the agent refuses `session/new` as unsigned-in, and
carry a code such as `discovery_timeout`, `agent_start_failed`,
`agent_refused_session`, `model_option_missing`, `model_option_empty` or
`discovery_failed`.

## What travels

| Request side | Treatment |
|:---|:---|
| System instruction | sent as one string, when the agent accepts one |
| Conversation | rendered as labelled text blocks (`[User]`, `[Assistant]`, `[Tool result]`), in order |
| Images | sent as inline image blocks beside their message's text |
| Tool declarations | served to the agent as a loopback MCP server — the model can call them |
| `tool_choice`, `tool_config` | dropped, and reported |
| `generation`, `response_format`, `reasoning`, cache settings | dropped, and reported |
| File and audio parts | dropped, and reported |

| Response side | Treatment |
|:---|:---|
| Message chunks | streamed as text deltas |
| Thought chunks | streamed as reasoning deltas |
| Usage update | carried as a context-occupancy figure, not a per-turn token bill |
| Stop reason | mapped to the IR finish reason (`end_turn` → `stop`, `max_tokens` → `length`, …) |
| Tool calls | surfaced as tool-call events; the turn stops with `tool_calls` until the next request carries the result |

Every dropped field is a conversion warning, so a request log says what this
lane could not carry.

Client tools keep the client in the loop. A request declares a conversation id
and one or more tools; the agent calls one through the gateway's loopback MCP
endpoint, the gateway ends that response with the call and
`stop_reason: "tool_calls"`, and the client sends the result on its next
request. The gateway answers the pending MCP call and the agent continues the
same turn. A request that declares tools but no conversation id is refused
with `400`, because the result could not find its way back. Verified against
`agy` 1.5.14; 1.5.13 routes the same call through its `call_mcp_tool`
meta-tool.

The declared tool set is a property of the session, not of one turn. The agent
fixes its MCP server list when a session opens, so a request whose tools differ
from that session's — a tool added or removed, a tool disabled, or a refreshed
schema — closes the session and replays the conversation into a fresh one that
lists the new set. Order alone is not a difference: the session's tool digest
is canonical, so the same definitions in another order keep the session. A
tool-result request that also changes the tool set does the same: the gateway
abandons the suspended call and replays the history rather than continuing
with the old bridge.

## Adding another ACP agent { #second-agent }

An ACP agent needs only a shim tree and a provider entry — no gateway Python
change. The vendor manifest declares the vendor; one leaf `provider.yaml` names
the shim, format `acp`, default capabilities and `connection.acp_argv`; the
provider entry selects the shim. `base_url` is a placeholder and is never
dialed.

```yaml
# <shim root>/secondagent/provider.yaml
name: secondagent
connection:
  keyless: true
```

```yaml
# <shim root>/secondagent/llm/provider.yaml
name: secondagent--acp
model_type: llm
format: acp
default_capabilities: [text]
connection:
  base_url: http://second.local   # placeholder; never dialed
  transport: acp
  acp_argv: ["/usr/local/bin/second-acp", "acp"]
```

```jsonc
{
  "providers": { "second": { "type": "secondagent--acp" } },
  "models": { "second-model": { "providers": [{"name": "second"}] } }
}
```

A per-provider `lane.argv` (or legacy `acp.argv` / top-level `acp_argv`) wins
over the shim's `connection.acp_argv`. Hardening follows the executable name:
only an `agy` executable gets the gateway-owned hardened profile; a non-`agy`
command is not hardened and the agy profile is never written. Optional
connection fields include `acp_env`, `acp_env_unset` and `acp_session_meta`
(extra `_meta` passed on `session/new`, `session/load` and `session/resume`),
and `default_capabilities`. The offline contract tests in
`tests/gateway/test_acp_second_agent.py` register a second agent this way and
serve a chat request through it end to end.

## Agent contract { #agent-contract }

The gateway spawns `acp_argv` with stdin/stdout/stderr pipes and speaks
newline-delimited JSON-RPC 2.0 over stdin/stdout. The child inherits the
gateway environment, minus `acp_env_unset`, plus `acp_env` (later wins), plus
`LLM_ROSETTA_ACP_HOME` when the lane has a home. Its working directory is the
provider's `acp_cwd`, else the request's `cwd`, else a per-provider scratch
directory under the system temp dir (`<lane>/workspace` for a hardened `agy`).

Processes and sessions are bounded: one lazily started process per provider
slot (default 1; `lane.processes` may raise it), pooled per provider, with
sessions bound to the slot that opened them and turns of one session or process
serialized. A process that exits or stalls a turn is dropped and replaced on
the next request; every lane transport is closed on app shutdown. Startup
(`initialize`) shares the turn deadline: a process that does not finish the
handshake in time is stopped and the request receives `503`. The child's stderr
is drained in bounded chunks and logged at debug level, so a verbose agent
cannot block on its pipe. The session ledger is in-memory per gateway process,
keyed by `(provider config name, declared conversation id)`; it does not survive
a restart. Default idle TTL is 1800 s, with at most 32 live sessions per
provider and 4096 prompt blocks tracked. A request declaring no conversation id
gets a one-off session; a request declaring tools without an id is refused with
`400` before a process starts. The client advertises no filesystem or terminal
capabilities, so the agent's `fs/*` and `terminal/*` requests receive a
JSON-RPC error (`<method> is not available: agent tools are off`); the agent
must do its own file or terminal work in its own process. Protocol versions 1
and 2 are supported (the client tries v2 first and retries the v1 shape on
`-32022`, `-32600` or `-32602`).

Capacity is observable without starting a process or reading request content:
`AcpTransport.capacity_snapshot()` reports each provider's configured process
slots and active processes, its ledger sessions (limit, active, live, idle TTL)
and suspended tool turns, plus a global total. Authenticated
`GET /admin/api/capacity` returns that per-provider snapshot under `lanes.acp`,
and the public `GET /health` adds an `acp_capacity` block when an ACP lane
exists: `providers`, `processes {limit, active}` and
`sessions {limit, active, live}`. The public block is an aggregate only — no
provider name, command, path, session id or credential appears.

### Required JSON-RPC methods

| Method | When | Required result | If missing or broken |
|--------|------|-----------------|----------------------|
| `initialize` | First call after spawn | `protocolVersion` 1 or 2; `agentInfo`, `agentCapabilities` and `authMethods` are optional | Error or unsupported version → `503` `could not start the ACP agent`, process stopped, no session opened. No answer within the turn deadline → `503`, process stopped and never pooled. |
| `session/new` | Every new session | Request carries `cwd`, `mcpServers` and optional shim `_meta`; the contract requires a non-empty `sessionId` (`modes` and `configOptions` are optional), though the turn path does not currently validate a missing or empty id | JSON-RPC error → `502`, or `503` with sign-in wording when the message matches sign-in hints. No answer within the turn deadline → `503`, process dropped. |
| `session/prompt` | Every turn | Request carries `sessionId` and prompt blocks (`text`, inline `image`). v1 result carries `stopReason` (`end_turn`, `max_tokens`, `max_turn_requests`, `refusal`, `cancelled`); v2 acknowledges with `messageId` and ends with `session/update` `state_update` `{"state":"idle","stopReason":...}` | JSON-RPC error → error chunk and `502`. Process exit mid-turn or turn timeout → failure chunk, session forgotten and process dropped. |
| `session/close` | One-off completion, abandoned or failed stream, ledger eviction | Request is `{"sessionId": ...}`; any result accepted | A method-not-found or missing answer is swallowed after up to 5 s; a completed text turn still succeeds. |

### Optional methods

| Method | When the lane calls it | When absent |
|--------|------------------------|-------------|
| `session/set_mode` | If agent tools are not hardened and the turn declares no tools: uses `plan` when the session advertised it; if the session advertised no modes, probes `plan` | `-32601` with no modes advertised is tolerated for a non-`agy` agent (probed once per process); an `agy` without `plan` fails `502`; any other error fails `502`; no answer fails at the setup deadline (`503`, process dropped). A hardened `agy` skips the call. |
| `session/set_config_option` | When an extending session's model differs from the requested `model` | Success switches in place and updates the ledger (using the model the agent reports in force when its answer names one). A refusal logs a warning and is non-fatal: the turn continues on and reports the session's old model, and a later request retries the switch. A diverging history replays into a fresh session instead. |
| `session/resume` | A ledger session is not live and the agent advertises resume | Falls through to `session/load` if advertised, otherwise a fresh `session/new` with full-history replay. |
| `session/load` | When not resumable and the agent declares load support | Same fallback: fresh session and full-history replay. Replayed updates during `session/load` are drained and not forwarded to the client. |
| `session/cancel` | Notification on timeout, abandonment or a refused tool | Harmless to the gateway; the agent should stop the in-flight turn. |
| `authenticate`, `logout`, `auth/*`, `session/list`, `session/delete` | Not called by the turn path today (`session/list` is not used by model discovery; discovery reads `session/new` config options) | No effect on turns. `authMethods` is logged only; the gateway never passes credentials — sign-in belongs to the agent CLI on the gateway host. |

### `session/update` kinds

Each notification is
`{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":...,"update":{"sessionUpdate":...}}}`.
Unknown kinds are ignored.

| Kind | Behaviour |
|------|-----------|
| `agent_message_chunk` with text content | Text delta. Other content types are ignored. |
| `agent_thought_chunk` with text content | Reasoning delta. Other content types are ignored. |
| `usage_update` | Context usage (`used`, `size`, optional `cost`); rate-limit metadata is recorded for lane quota. A per-turn `usage` object on the `session/prompt` result is read when present. |
| `state_update` with `state: "idle"` | Required end-of-turn signal for ACP v2; `stopReason` is read and `usage` recorded when present. |
| `tool_call` / `tool_call_update` | A frame naming a tool the request declared is remembered by tool-call id so later nameless input deltas stay bridged; the actual tool-call chunk comes from MCP `tools/call`. Any other tool frame (file, shell, web search, …) stops the turn with an error chunk (`502`) after `session/cancel` and session close; no host tool is permitted. |
| Other kinds (`available_commands_update`, `plan`, `current_mode_update`, `config_option_update`, …) | Ignored for turn output; an observed `config_option_update` invalidates the model-discovery cache and, when it names a model, moves the ledger's model without rewriting the started or suspended turn. |

### Client tools over MCP

When a request declares tools, `session/new` carries a loopback HTTP MCP server
named `llm_rosetta_tools` (`{"name":"llm_rosetta_tools","type":"http","url":
"http://127.0.0.1:<port>/mcp/<token>","headers":[]}`). The agent must speak MCP
streamable HTTP via POST JSON-RPC on that URL (GET returns 405); the endpoint
handles `initialize`, `server/discover`, `ping`, `tools/list`, `tools/call`,
`resources/list`, `prompts/list`, `logging/setLevel` and
`notifications/cancelled`, and serves only tools for that session's token.

The agent's MCP server list is fixed for a session: a request whose tool set
differs (added, removed, disabled or schema changed; ordering is ignored)
closes the session and replays into a fresh one. The agent must send
`session/request_permission` for tool calls, offering option kinds
`allow_once`/`allow_always` or `reject_once`/`reject_always`. The gateway
approves only a bridged tool call; every other permission request is refused
with the first reject option (or `{"outcome":{"outcome":"cancelled"}}` when no
reject option was offered), and a missing verdict never becomes an allow.
`tools/call` suspends the agent's turn: the API response ends with the tool
call and the agent's MCP call stays pending until the next API request carries
the matching result (or is abandoned on timeout or close). If the agent never
calls the MCP endpoint, no tool-call chunk is emitted. Commands the agent runs
itself are never allowed; the lane also stops on a built-in `tool_call` frame
before the permission round-trip can matter.

### Behavior when an agent is missing a piece

| Missing or broken piece | Gateway behaviour |
|-------------------------|-------------------|
| `initialize` error | `503` `could not start the ACP agent`; process stopped, no `session/new`. |
| `initialize` hangs | `503` after the turn deadline; process stopped and never pooled. |
| `session/new` error | `502`; `503` with sign-in wording when the message matches sign-in hints. |
| `session/new` timeout | `503` after the turn deadline; process dropped. |
| `session/prompt` error | Error chunk → `502`. |
| `session/prompt` timeout | Failure chunk after the turn deadline; cancel and close attempted, process dropped. |
| `session/close` error or hang | Swallowed after up to 5 s; a completed turn is not failed. |
| `session/set_mode` `-32601`, no modes advertised, non-`agy` | Tolerated; the session runs as started (probed once per process). |
| No `session/resume` and no `session/load` | Fresh session plus full-history replay. |
| Unknown `session/update` kind | Ignored. |
| `session/new` returns a missing or empty `sessionId` | Not validated by the turn path; subsequent `session/prompt` carries it through (agent behaviour decides). Model discovery reports an error instead. |
| Agent starts a built-in tool | Turn stopped with an error chunk → `502`; no host side effect. |

## Limitations

- **Client tools need a conversation id.** The client's result is matched to
  the suspended turn by the conversation, so a one-off request that declares
  tools is refused with `400` rather than losing the call. Declare a session
  id (see the next bullet) when the request carries tools.
- **A changed tool set costs a replay.** The agent's MCP list is fixed for a
  session, so the first request that adds, removes or refreshes a tool opens a
  new session and sends the conversation again. That is correct but not free;
  keep a conversation's tool set stable where latency matters.
- **The agent's own tools stay off.** `agy` runs in a gateway-owned profile: a
  custom agent with no tools, a `PreToolUse` hook that allows only the
  gateway's loopback MCP server, `toolPermission: strict`, and an ACP client
  that refuses every built-in tool. A turn in which a built-in tool starts
  fails with `502` rather than running on the host.
- **One session per conversation, when the client names it.** A request that
  declares a conversation id (`x-claude-code-session-id`, `x-opencode-session`,
  any `x-<vendor>-session-id` with the shape of an id, or the body's
  `metadata.user_id.session_id` / `prompt_cache_key`) keeps its agent session
  across turns: the ledger knows which prompt blocks the agent has already
  seen, so the next turn sends only the new tail. A history that no longer
  extends that record — a rewritten turn, a compaction — closes the session and
  replays everything into a fresh one. A request that declares nothing still
  gets one session per request, because a guessed identity could hand one
  conversation's transcript to another.
- **A restart replays every conversation once.** The ledger is volatile: it
  describes live agent sessions, so it starts empty and the first turn of each
  conversation after a restart sends the whole history again.
- **Processes and sessions are bounded.** `lane.processes` (default 1) sets how
  many agent processes the provider runs — one process serves its sessions one
  turn at a time, so this is what lets two conversations run at once;
  `lane.max_sessions` (default 32) and `lane.session_ttl` (seconds, default
  1800) bound what those processes hold, and an idle session is given back by a
  periodic sweep rather than only when the next request arrives.
- **The working directory is still the host's.** The agent's built-in tools
  cannot run, but the session's `cwd` is real. The gateway points it at a
  scratch directory under the system temp dir (`llm-rosetta-acp/<provider>`)
  unless the request supplies `cwd`.
- **Plan windows and limits are Google's**, and are not visible here.
- **`base_url` is a placeholder.** `http://agy.local` exists because the
  transport contract is shared with the HTTP lanes; nothing dials it.
- **Second-agent contract.** Another ACP agent needs only a shim tree and
  config; the required and optional methods and failure mapping are pinned by
  the offline tests in `tests/gateway/test_acp_second_agent.py` and documented
  on this page. `initialize` shares the turn deadline, the child's stderr is
  drained, and the sign-in `503` hint names the configured agent — the
  Antigravity terminal sign-in hint is shown only when the command is an `agy`
  executable.

## Errors

| Symptom | Meaning | Fix |
|:---|:---|:---|
| `503` “could not open a session … Sign the agent CLI in” | the agent refused `session/new`, usually because nobody is signed in | sign in with `agy` on the gateway host, then retry |
| `503` “could not start the ACP agent ['agy', 'acp']” | the command is not on `PATH`, or exits at startup | install `agy` for the gateway process's user, or set `connection.acp_argv` |
| `502` with the agent's own words | a non-sign-in refusal (a model the agent rejected, an upstream error) | read the message; it is the agent's |
| An error event mid-stream (`finish_reason: error`) | the agent failed after the turn started | the request log carries the reason |
| Every turn is slow | the request declares no conversation id, so each turn opens a session and replays the history | declare a session id (see Limitations) |

## Security

- The gateway never holds, reads or logs a Google token: `agy` stores it in
  the keyring, or headless in the lane's persistent directory. The gateway
  writes only a non-secret timestamp marker in that directory.
- The agent runs in a profile the gateway owns and re-writes before every
  session: its built-in tools cannot run on the host, and client tools reach
  it only through the gateway's loopback MCP endpoint.
- The agent is started once per provider and reused across requests; it is
  stopped when the gateway shuts down. One provider is one process, not one
  process per request.
- The process inherits the gateway's environment. A shim's
  `connection.acp_env` or a provider's `acp_env` adds or overrides named
  variables without dropping `PATH` or the sign-in store; if `agy` reads
  anything sensitive from the environment, use `lane.argv` with a wrapper that
  clears it.
