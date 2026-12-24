---
title: "Logs and request tracing"
---


Start with the request record in the [observability panel](admin-panel-monitoring/). Correlate the client error with the selected model, provider and upstream response. For container logs:

```bash
docker compose logs --tail=200
docker compose logs -f
```

Use verbose logging temporarily. Body logging can expose prompts, tool arguments and credentials in payloads; restrict access and disable it after diagnosis.

Request retention is configured under `server.request_log`: `success_max` defaults to 50,000 and `error_dump_max` to 10,000. Review disk growth and retention before increasing either. See the [observability API](../api/observability/) for programmatic inspection.
