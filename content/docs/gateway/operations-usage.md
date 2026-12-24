---
title: "Usage and quotas"
---


Distinguish gateway rate limits from upstream quota exhaustion. Inspect usage by model and provider in the dashboard, then check provider credentials and quota readings. A 429 can originate at either layer.

Gateway rate limiting uses the `server.rate_limit` object, with separate global, per-IP, per-key and per-model limits. See [quota management](../guide/quota/) and [routing configuration](configuration-routing/). Rotate credentials only after identifying the exhausted or invalid credential; avoid retry storms.
