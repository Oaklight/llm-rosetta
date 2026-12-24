---
title: "Production deployment"
---


Use a persistent configuration directory and pin the deployed version. The shipped Docker Compose stack places Caddy in front of the gateway; consult the actual compose file before changing port mappings.

Configure gateway keys and admin authentication before exposing the service. Use TLS at the gateway or a trusted reverse proxy. Configure trusted proxies explicitly, and verify that streaming responses are not buffered.

Before upgrading, back up persistent data, record the running version and test a representative request. After upgrading, repeat health and request checks. Follow the [upgrade and rollback guide](upgrading/) and [connectivity configuration](configuration-connectivity/).
