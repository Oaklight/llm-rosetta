---
title: "Testing and verification"
---


Run from the repository root. The unit suite excludes live integration tests.

```bash
make lint
make test
make test-js
make check-public-api
python scripts/dev/run_ty.py
```

To run tests remotely, use the following command with dependencies already installed on the remote host.

```bash
RTEST_HOST=me@build-host scripts/dev/rtest.sh
```

Converter tests should cover requests, responses, streaming events, tool calls and unrepresentable fields. Validate extensions with `llm-rosetta ext check packages/<id>`.
