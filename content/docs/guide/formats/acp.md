---
title: "Agent Client Protocol (ACP)"
---


ACP is an agent session protocol rather than an HTTP model API. Rosetta's `AcpConverter` translates IR into an ACP turn containing prompt, system, tools and tool_results. The gateway's ACP transport manages the process and session; ACP is not exposed as an ordinary HTTP API endpoint.
