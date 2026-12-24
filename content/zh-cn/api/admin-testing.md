---
title: "模型测试"
---


## 模型测试

Admin API 以异步方式执行模型测试。`POST` 启动任务后，通过 `GET` 轮询结果。

### 启动测试

```
POST /admin/api/test
```

**请求体**

| 字段 | 类型 | 是否必填 | 说明 |
|------|------|---------|------|
| `endpoint` | `string` | 是 | 要调用的网关端点，如 `/v1/chat/completions`。 |
| `payload` | `object` | 是 | 转发到端点的请求体。 |

**响应**

```json
{"task_id": "a1b2c3d4e5f6"}
```

测试请求通过网关自身路由，使用临时内部令牌，因此会经过完整的代理管道。

---

### 轮询测试结果

```
GET /admin/api/test/<task_id>
```

**响应（进行中）**

```json
{"status": "pending"}
```

**响应（已完成）**

```json
{
  "status": "done",
  "status_code": 200,
  "body": {"id": "chatcmpl-...", "choices": [...]}
}
```

**响应（出错）**

```json
{"status": "error", "error": "Connection refused"}
```

| 状态值 | 含义 |
|--------|------|
| `pending` | 任务仍在执行中。 |
| `done` | 上游已响应；检查 `status_code` 和 `body`。 |
| `error` | 请求过程中发生异常。 |
| `cancelled` | 任务已通过 `DELETE` 取消。 |

任务在 5 分钟后自动清理。

---

### 取消测试

```
DELETE /admin/api/test/<task_id>
```

**响应**

```json
{"ok": true}
```

---
## 通用错误格式

所有端点使用一致的错误信封：

```json
{"error": "可读的错误信息"}
```

写入磁盘的端点在配置保存成功但热重载失败时，可能返回部分成功响应：

```json
{
  "error": "Config saved but reload failed: ...",
  "saved": true,
  "reloaded": false
}
```
