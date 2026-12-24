---
title: 网关快速入门
---

# 网关快速入门

下面通过本地网关，将兼容 OpenAI 接口的客户端接入 Anthropic 模型。

## 安装与配置

```bash
pip install llm-rosetta-gateway
llm-rosetta-gateway init
llm-rosetta-gateway paths
```

根据命令输出的路径打开生成的 `config.jsonc`，配置上游服务：

```jsonc
{
  "providers": {
    "my-anthropic": {
      "type": "messages",
      "api_key": "${ANTHROPIC_API_KEY}",
      "base_url": "https://api.anthropic.com"
    }
  },
  "models": {
    "claude-sonnet-5-6": "my-anthropic"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8765,
    "open_on_no_keys": true
  }
}
```

启动网关前，在环境变量中设置 `ANTHROPIC_API_KEY`，并将示例模型替换为账户可用的模型。

## 启动网关

```bash
llm-rosetta-gateway
```

## 发送请求

```bash
curl http://localhost:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-sonnet-5-6",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

网关将请求转换为 Messages 格式，调用 Anthropic，再将响应转换回 Chat Completions 格式。添加 `"stream": true` 即可使用流式响应。

## 管理网关

打开[管理界面](http://localhost:8765/admin/)，配置服务方、模型、路由和密钥。

示例允许本地请求无需认证。向其他用户开放网关前，请配置网关 API 密钥，并关闭 `server.open_on_no_keys`。

[配置参考](../gateway/configuration.md) · [Docker 安装](installation.md#docker) · [客户端接入](../gateway/cli-integrations.md)
