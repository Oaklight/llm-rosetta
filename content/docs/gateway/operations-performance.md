---
title: "Performance"
---


Measure before tuning: request throughput, time to first token, end-to-end latency, CPU, memory and disk I/O. Separate upstream inference latency from gateway conversion and persistence costs. Compare streaming and non-streaming workloads independently.

Use representative concurrency and payload sizes. Inspect database growth and logging retention before increasing capacity. Avoid enabling full body logging during benchmarks. Change one setting at a time and compare against the same workload.

See [gateway database performance](../blog/gateway-db-scale/) for engineering measurements and [runtime configuration](configuration-runtime/) for operational settings.
