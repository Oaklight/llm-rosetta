---
title: "认证与访问控制"
---


## 网关 API Key { #gateway-api-keys }

网关 API Key 通过**管理面板**管理——配置文件中不再设置 API Key。

在 `/admin` → **Keys** 标签页中生成、轮换和删除 Key，或通过
[Admin API](../api/admin/#api-key-management) 操作。所有 Key 存储在 SQLite
keystore（`keys.db`）中。

配置了 Key 后，所有 `/v1/*` 端点需要使用对应 API 标准的原生格式进行认证：

| API 标准 | 凭证格式 |
|---------|---------|
| OpenAI Chat / Responses | `Authorization: Bearer <key>` |
| Anthropic | `x-api-key: <key>` |
| Google Generate Content | `x-goog-api-key: <key>` 或 `?key=<key>` 查询参数 |

!!! note "管理面板"
    管理面板（`/admin/*`）**不需要**网关 API Key。可以使用内置的 `admin_password` 选项保护（见下文），也可以通过反向代理实现（如 Caddy 的 `basicauth`、Nginx 的 `auth_basic`）。

未配置任何 Key 时，行为取决于 `open_on_no_keys`（默认：`false`——所有 `/v1/*` 请求被阻止）。
## 管理面板安全 { #admin-panel-security }

### `admin_password`

可选。设置后，访问管理面板（`/admin/*`）前需要密码登录。会话通过服务端内存 session store 追踪。

支持 `${ENV_VAR}` 替换：

```jsonc
{
  "server": {
    "admin_password": "${ADMIN_PASSWORD}"
  }
}
```

!!! tip
    如果网关对公网开放，强烈建议设置 `admin_password`，防止未授权访问提供方配置和请求日志。

!!! warning "未解析的占位符"
    如果 `admin_password` 包含未解析的 `${ENV_VAR}` 占位符（即环境变量未在启动时设置），网关会**拒绝启动**并输出清晰的错误信息，防止将字面量字符串 `${ADMIN_PASSWORD}` 作为密码使用。

!!! info "会话认证与内部令牌"
    浏览器认证使用**基于会话的 cookie**（HttpOnly + SameSite=Lax，
    30 分钟无活动超时）。`X-Admin-Token` 请求头是一个独立的机制，
    用于编程式 API 访问——它通过 HMAC 比较内部代理令牌进行验证，
    而非管理密码。

### `admin_session`

默认空闲超时 `idle_minutes: 30`，记住登录期限 `remember_days: 30`；分别设为 0 可关闭对应机制。

### `credential_visible`

布尔值，默认 `false`。设为 `false` 后，管理界面中所有 API 密钥的值将被隐藏——复制和查看控件均会禁用。适用于网关被多个用户共用、不希望密钥从面板中直接读取的场景。

```jsonc
{
  "server": {
    "credential_visible": false
  }
}
```

!!! note
    此设置仅控制界面可见性。密钥仍会被网关用于上游请求，只是不在管理界面中展示。

### `admin_cors_origins`

允许跨域访问管理 API（`/admin/api/*`）的来源列表。默认为空列表，表示不发送 `Access-Control-Allow-Origin` 响应头，仅允许同源请求。

如需允许特定来源：

```jsonc
{
  "server": {
    "admin_cors_origins": ["https://my-dashboard.example.com"]
  }
}
```

!!! note
    CORS 收紧仅对 `/admin/api/*` 端点生效，`/v1/*` 代理端点不受影响。

### `update_check` 与 `self_update`

管理面板可以提示有新版本，也可以直接安装它。两者是 `server` 下的两个独立开关，默认都是 `true`：

| 键 | 作用 |
|-----|--------|
| `update_check` | 网关向包索引查询最新的 `llm-rosetta` / `llm-rosetta-gateway` 版本，结果缓存六小时；有更新的版本时面板右上角出现气泡，`serve` 也会在 banner 之后打印一行，按本安装形态给出升级方式。只提示非开发版：稳定版看到正式版，候选版看到后续候选版与正式版。设为 `false` 则完全不发外部请求。 |
| `self_update` | 面板里的 **立即更新** 会在当前环境执行 `pip install --upgrade`，然后用同一命令行替换进程。设为 `false` 时气泡和更新日志仍在，只禁用按钮。 |

```jsonc
{
  "server": {
    "update_check": true,
    "self_update": false
  }
}
```

只有字面量 `true` 才会打开这两个开关：手写文件里带引号的 `"true"` 视为关闭，这样一次外部查询 —— 或一次会替换正在运行代码的 pip 安装 —— 不会因为笔误而打开。

!!! warning "可编辑安装与容器"
    从源码目录（可编辑安装）运行的网关会拒绝自更新：pip 会把工作树里的包换成索引上的发行版，之后的修改将不再生效。在容器里，安装结果会保留到容器被重建为止；重建新镜像才是长期做法。
## 限流

限流配置为对象，默认不启用。

```jsonc
{"server":{"rate_limit":{"enabled":true,"algorithm":"sliding_window","per_key":"10/m"}}}
```

支持 `global`、`per_ip`、`per_key`、`per_model`；算法为 `token_bucket`、`sliding_window` 或 `fixed_window`。

## 可信代理 { #trusted-proxies }

`server.trusted_proxies` 以 CIDR 列出网关前面的反向代理（单个地址等同于一个主机）：

```jsonc
{
  "server": {
    "trusted_proxies": ["10.0.0.0/8", "172.16.0.0/12", "127.0.0.1/32"]
  }
}
```

每个请求的客户端地址只解析一次；按 IP 限流、admin 登录锁定、请求日志和被拒请求日志都用它：

- 什么都不列（默认）时，客户端就是 TCP 对端，所有转发头都被忽略。
- 对端不在列表里，不论它发什么头，对端就是客户端。
- 对端在列表里时，才读 `X-Forwarded-For`。链**从右往左**读，跳过列表里的地址，第一个其他地址就是客户端；它左边的项是原始调用方自己写的，不使用。
- 链为空、全部受信，或含有不是 IP 地址的项时，不能指明客户端，使用对端。
- `X-Real-IP` 只在受信对端没有可用 `X-Forwarded-For` 时读取，且不会覆盖由链得出的结论。
- `X-Forwarded-Proto: https`（决定 admin 会话 cookie 的 `Secure` 标志）只在对端受信时算数。

请求日志还会记录 TCP 对端（`peer_ip`）和收到的 `X-Forwarded-For` 原文（`forwarded_for`，截断到 500 个字符），仅供审计，无论对端是否可信都记录。二者不参与任何判定：伪造请求头不能改变限流或登录结果。

条目非法时启动失败并指出是哪一项，例如 `server.trusted_proxies[1]`。配置重载时会重新应用这个列表。

!!! warning "在反向代理后面"
    不列代理时，代理后面的所有客户端都是代理的地址：它们共用一个按 IP 限流和一个 admin 登录计数，输错五次密码会把所有人锁住。请列出代理，地址取网关实际看到的 TCP 对端地址。

!!! note "迁移"
    `rate_limit.trust_proxy` 已删除。配置里还有它时网关拒绝启动；请改用 `server.trusted_proxies`。
