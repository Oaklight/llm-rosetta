---
title: "Failover and verification"
---


## Circuit Breaker

An optional, opt-in breaker short-circuits requests to a provider that keeps
failing, instead of sending each request upstream only to fail again. It is
disabled by default.

```jsonc
{
  "server": {
    "circuit_breaker": {
      "enabled": true,
      "error_threshold": 5,      // consecutive failures that trip CLOSED -> OPEN
      "cooldown_seconds": 30,    // time in OPEN before a probe is allowed
      "half_open_max_probes": 1  // concurrent probes allowed in HALF_OPEN
    }
  }
}
```

Each provider may override any field with its own `circuit_breaker` object.
The breaker counts consecutive failures per provider: at `error_threshold` the
circuit opens and requests are rejected locally with `503` and `Retry-After`;
after `cooldown_seconds` a limited number of probes are let through, and a
successful probe closes the circuit while a failed one reopens it. The admin
dashboard reports the state of every enabled breaker. The breaker acts on
failures; the health metrics continue to report them.
## Routing Loop Detection

When multiple gateway instances are chained (e.g. a campus gateway forwarding to a cloud gateway), routing loops can occur. The gateway detects these via a hop-count header:

```jsonc
{
  "server": {
    "max_hops": 4              // Default: 4
  }
}
```

Each gateway increments the `X-Rosetta-Hops` header. When the count exceeds `max_hops`, the request is rejected with a 508 (Loop Detected) response.
## Soft Error Detection

Some upstream providers return HTTP 200 with an error body (e.g. rate limit HTML pages, JSON error objects). The gateway can detect these via shim-configured regex patterns and re-wrap them as proper error responses:

```jsonc
// In a provider shim YAML:
soft_error_patterns:
  - pattern: "rate limit exceeded"
    status: 429
  - pattern: "internal server error"
    status: 500
```

When a 200 response body matches a pattern, it is re-wrapped with the configured status code and proper error envelope.
## Fidelity Verification

The gateway verifies conversion fidelity for **same-format routes**
(e.g. OpenAI → OpenAI via different providers) by comparing the
original request/response body against the post-round-trip converted
body.

- **Same-format shadow diffs run always** — no configuration needed.
  When source and target use the same API format, the gateway
  automatically diffs the original vs. converted request and response.
- **Critical-severity diffs** trigger automatic error dumps, visible
  in the admin panel's Error Dumps section.
- Fidelity diff results are stored in the request's profile data
  under the `"fidelity"` key.

Cross-format routes do not run fidelity diffs because the source and
target formats are inherently different.
