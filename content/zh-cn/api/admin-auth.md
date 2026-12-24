---
title: "认证与 Key"
---


## 认证

### 检查认证要求

检查管理面板是否需要密码。

```
GET /admin/api/auth-check
```

**响应**

```json
{"requires_auth": true}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `requires_auth` | `bool` | 当配置中设置了 `server.admin_password` 时为 `true`。 |

---

### 登录

验证管理员密码并获取会话令牌。每个 IP 最多允许 5 次失败尝试，超过后锁定 5 分钟。

```
POST /admin/api/login
```

**请求体**

```json
{"password": "my-admin-password"}
```

**成功响应**

```json
{"ok": true, "token": "<session-token>"}
```

**错误响应**

| 状态码 | 响应体 | 触发条件 |
|--------|--------|---------|
| 400 | `{"error": "Admin password not configured"}` | 配置中未设置 `server.admin_password` |
| 400 | `{"error": "Invalid JSON body"}` | 请求体格式错误 |
| 401 | `{"error": "Invalid password"}` | 密码错误 |
| 429 | `{"error": "Too many failed attempts. Try again in Ns."}` | 触发速率限制 |

---
## API Key 管理 { #api-key-management }

### 列出所有 Key

返回所有网关 API Key（值已脱敏）。

```
GET /admin/api/keys
```

**响应**

```json
{
  "keys": [
    {
      "id": "a1b2c3d4",
      "key": "rsk-***abcd",
      "label": "production",
      "created": "2025-01-15T10:30:00+00:00"
    }
  ]
}
```



---

### 创建 Key

生成新的网关 API Key（或注册手动指定的 Key）。

```
POST /admin/api/keys
```

**请求体**

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `label` | `string` | 否 | 可读标签。 |
| `key` | `string` | 否 | 手动指定的 Key 值。省略时自动生成 `rsk-<hex>` 格式的随机 Key。 |

**响应**

```json
{
  "ok": true,
  "key": {
    "id": "e5f6a7b8",
    "key": "rsk-0123456789abcdef0123456789abcdef",
    "label": "staging",
    "created": "2025-01-15T12:00:00+00:00"
  }
}
```

!!! warning
    完整 Key 值**仅在此响应中返回一次**。后续 `GET /admin/api/keys`
    调用返回的是脱敏值。

---

### 更新 Key 标签

```
PUT /admin/api/keys/<key_id>
```

**请求体**

```json
{"label": "new-label"}
```

**响应**

```json
{"ok": true, "id": "a1b2c3d4", "label": "new-label"}
```

---

### 删除 Key

```
DELETE /admin/api/keys/<key_id>
```

**响应**

```json
{"ok": true, "deleted": "a1b2c3d4"}
```

---

### Key 用量

按滚动窗口（5h / 24h / 7d / 30d）返回每个 Key 的令牌用量。归属按凭证计算，
因此重命名 Key 不影响其统计，而轮换 Key 会启用一个新的 bucket。没有流量的
Key 也会出现并填零；没有对应存活 Key 的 bucket 会被省略。

!!! note
    `30d` 数值受日志保留策略约束：一旦成功记录上限
    （`RetentionPolicy.success_max`，默认 50 000）触发、旧行被清理，
    最宽的窗口就会少算。

```
GET /admin/api/keys/usage
```

**响应**

```json
{
  "windows": ["5h", "24h", "7d", "30d"],
  "keys": {
    "a1b2c3d4": {
      "label": "production",
      "windows": {
        "5h": {
          "request_count": 412,
          "input_tokens": 1200000,
          "output_tokens": 340000,
          "total_tokens": 1600000,
          "cache_read_tokens": 0,
          "cache_creation_tokens": 0,
          "reasoning_tokens": 0
        },
        "24h": {"...": "..."},
        "7d": {"...": "..."},
        "30d": {"...": "..."}
      }
    }
  }
}
```

---

### 查看 Key 明文

返回指定 API Key 的未脱敏值。需要 `server.credential_visible: true`。

```
GET /admin/api/keys/<key_id>/reveal
```

**响应**

```json
{"key": "rsk-0123456789abcdef0123456789abcdef"}
```

**错误**：403（凭证可见性已禁用）、404（Key 不存在）。

---

### 获取内部令牌

返回管理面板用于测试请求的临时内部令牌。

```
GET /admin/api/internal-token
```

**响应**

```json
{"token": "internal-abc123"}
```

---
