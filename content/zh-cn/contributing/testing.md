---
title: "测试与验证"
---


在仓库根目录执行。单元测试不包含需要真实服务的 integration 测试。

```bash
make lint
make test
make test-js
make check-public-api
python scripts/dev/run_ty.py
```

远程测试可使用以下命令，远程环境需要预装依赖。

```bash
RTEST_HOST=me@build-host scripts/dev/rtest.sh
```

转换器测试应覆盖请求、响应、流式事件、工具调用及不可表达字段。扩展使用 `llm-rosetta ext check packages/<id>`。
