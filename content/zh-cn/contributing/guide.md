---
title: "贡献指南"
---


## 开发环境

```bash
git clone https://github.com/Oaklight/llm-rosetta.git
cd llm-rosetta
python -m pip install -e ".[all]"
pre-commit install
```

核心库与网关分别位于 `packages/llm-rosetta` 和 `packages/llm-rosetta-gateway`。提交 PR 前运行相关测试，说明行为变更与验证结果。公开接口变更应遵循兼容性约定。

[架构](../architecture/index/../) · [测试](testing/) · [添加扩展](adding-an-extension/)
