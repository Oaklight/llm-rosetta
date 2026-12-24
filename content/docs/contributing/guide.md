---
title: "Contributing"
---


## Development setup

```bash
git clone https://github.com/Oaklight/llm-rosetta.git
cd llm-rosetta
python -m pip install -e ".[all]"
pre-commit install
```

Core and gateway live in `packages/llm-rosetta` and `packages/llm-rosetta-gateway`. Before submitting a PR, run relevant tests and describe behavioral changes and verification results. Public API changes must follow the compatibility policy.

[Architecture](../architecture/index/../) · [Testing](testing/) · [Adding an extension](adding-an-extension/)
