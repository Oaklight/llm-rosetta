---
title: "Troubleshooting"
---


| Symptom | Check first |
| --- | --- |
| 401 / 403 | Gateway key, upstream credential, model access |
| 404 | Client endpoint, API format, model alias |
| 429 | Gateway rate limits, upstream quota |
| 502 / 503 | Upstream availability, routing candidates, circuit breaker |
| Timeout | Connection setup, upstream latency, read timeout |
| Interrupted stream | Client disconnect, proxy buffering, upstream stream error |

Reproduce with a minimal request using the same endpoint and model. Compare a direct upstream request where possible. Inspect request records before changing routing or timeout settings. For streaming, distinguish failure before the first event from interruption after output begins; retrying after partial output can duplicate content or tool calls.
