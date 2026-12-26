---
title: "Agent Client Protocol (ACP)"
---


ACP is an agent session protocol rather than an HTTP model API. Rosetta's `AcpConverter` translates IR into an ACP turn containing prompt, system, tools and tool_results. The gateway's ACP transport manages the process and session; ACP is not exposed as an ordinary HTTP API endpoint.

The gateway's ACP transport runs the agent as a local process over stdio. In the
admin panel, **Fetch Models** reads the agent's own catalogue from a throwaway
`session/new` without a prompt: the session's `model` config option is the
source, not a `/v1/models` URL, and a successful advertised list is cached for
five minutes. Adding another ACP agent needs only a shim tree and
`connection.transport: acp` with `connection.acp_argv`; the agent contract,
method requirements, model-switch semantics and limits are documented in the
[Antigravity / ACP provider guide](../providers/antigravity/). The lane reports
process and session capacity on authenticated `GET /admin/api/capacity`
(`lanes.acp`) and, as a name-free aggregate, under `acp_capacity` on public
`GET /health` when an ACP lane is configured.
