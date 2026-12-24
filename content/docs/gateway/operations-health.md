---
title: "Health and monitoring"
---


Check the gateway from the same network as the client.

```bash
curl -i http://127.0.0.1:8765/health
curl -i http://127.0.0.1:8765/health/live
curl -i http://127.0.0.1:8765/health/ready
```

Use liveness for process supervision and readiness for traffic admission. A healthy gateway does not establish that every upstream model or credential works. Send a small request through the actual client API and model alias to test the complete path.

Monitor request volume, error rate, latency and upstream failures in the [dashboard](admin-panel-monitoring/). Compare trends before and after configuration changes.
