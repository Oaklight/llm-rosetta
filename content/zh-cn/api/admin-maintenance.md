---
title: "维护与性能分析"
---


## 维护 { #maintenance }

网关在启动时修复既有数据——在 socket 打开**之后**、绝不阻塞启动——本组端点
用来查看这些修复做了什么，并按需重跑其中一步。正常部署不需要它们：修复每次
启动都会自己跑，且每一步都是幂等的，因此任何时候重跑都安全。

### 列出维护步骤

```
GET /admin/api/maintenance
```

列出本进程拥有的所有 registry、每个 registry 里的每一步、是否跑过、以及跑了什么。
registry 有四种，列表会标明各自是哪一种：

| registry | policy | 是什么 |
| --- | --- | --- |
| `deferred` | `deferred` | socket 打开后跑的修复；失败被记录并继续 |
| `request_log` | `mandatory` | 请求日志 schema 的版本化迁移；失败则中止启动 |
| `api_keys` | `mandatory` | key store 的 schema 及其 usage bucket 回填；失败则中止启动 |
| `config` | `load_time` | 加载配置文档时纠正它的步骤 |

尚未由 registry 打开过的存储、以及不是经由 registry 加载的配置，不会出现在列表里：
"没有 registry"与"有一个什么都没做的 registry"是两个不同的答案。

**响应**

```json
{
  "registries": [
    {
      "name": "deferred",
      "policy": "deferred",
      "steps": [
        {
          "name": "request_log.backfill_provider_names",
          "description": "name the provider on rows written before the column existed",
          "store": "gateway.db",
          "ran": true,
          "ok": true,
          "changed": 128,
          "seconds": 0.041,
          "error": null
        },
        {
          "name": "request_log.backfill_total_tokens",
          "description": "repair totals written while cache tokens were excluded",
          "store": "gateway.db",
          "ran": true,
          "ok": false,
          "changed": 0,
          "seconds": 0.002,
          "error": "OperationalError: database is locked"
        }
      ]
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `registries[].name` | `string` | 这些步骤所属的 registry；`deferred` 是启动后那一组。 |
| `registries[].policy` | `string` | `deferred`（失败被记录并继续）、`mandatory`（失败则中止启动）或 `load_time`（失败则这次加载失败）。 |
| `steps[].store` | `string` | 该步骤修复的存储，按它在磁盘上的名字（`gateway.db`、`keys.db`）；load-time 步骤则是 `config`，它的存储就是文档本身——一次 `partial` 运行之后"哪一个修了一半"的答案，不必从步骤名里反推。 |
| `steps[].ran` | `bool` | 是否已有结果。尚未跑过的步骤以 `ran: false` 列出，而不是被省略。 |
| `steps[].changed` | `int` | 该步骤自己的计量单位——通常是修好的行数。`0` 表示"没有可做的了"，失败的步骤同样报 0：它做了一半的量不算数。 |
| `steps[].error` | `string \| null` | 失败原因（若有）。 |

**错误**：除常规鉴权外没有。本部署没有对应存储的步骤（例如没有 key store 时的
API key 回填）不会出现在列表里。

### 重跑单个步骤

```
POST /admin/api/maintenance/<name>
```

跑指定名字的步骤，返回与上面列表条目同形状的结果。两个 `mandatory` registry
与 `deferred` 的步骤都可以随时重跑：每一步要么有自己的账本，要么有自己的
`WHERE` 子句，因此都是幂等的。

**响应**

```json
{
  "name": "request_log.backfill_total_tokens",
  "store": "gateway.db",
  "ok": true,
  "changed": 42,
  "seconds": 0.318,
  "error": null
}
```

步骤失败时仍返回 `200`，`ok: false` 并带上错误：这次的请求是"跑这一步"，
而"它失败了，原因是这个"就是对它的回答。该失败同样会留给之后查看上面列表的
人。

**错误**：404（没有这个维护步骤）；409（该步骤是 load-time 的——`config.*`——
它只在加载配置时运行、绝不按需运行：它会去纠正的文档是上一次加载读到的那份，
而把结果写回的调用方会据此重写配置）。

### 两个更早的回填路由

它们早于上面这套界面，对调用方保持不变——同样的方法、同样的响应——但现在跑的
是同一些步骤：

| 路由 | 它跑的步骤 |
|------|-----------|
| `POST /admin/api/keys/backfill-last-used` | `api_keys.backfill_last_used` |
| `POST /admin/api/error-dumps/backfill-log-ids` | `error_dumps.backfill_log_ids` |

两者都返回 `{"updated": <行数>}`，未配置持久化时返回 `400`。

### 在就绪探针里

`GET /health/ready` 在 `status` 旁边带一个 `maintenance` 对象，使部署能区分
"修复都完成了"与"启动任务结束了"：

```json
{
  "status": "ready",
  "maintenance": {
    "state": "partial",
    "registry": "deferred",
    "failed": ["request_log.backfill_total_tokens"],
    "steps": [{"name": "request_log.backfill_provider_names", "store": "gateway.db", "ok": true, "changed": 128, "seconds": 0.041}]
  }
}
```

`state` 在步骤跑之前是 `not_started`，任务进行中是 `running`，全部成功是
`done`，有失败则是 `partial`——有步骤压根没跑也算 `partial`。失败的一次修复
**故意**不会把探针变成 `503`：这些步骤可以重试，为一次失败的修复挡住流量，
比修复晚一点更糟。

探针的响应里**不含失败文本**：`/health/ready` 是不设防的路由，而异常字符串
可能带出路径、文件名或一段 SQL。`failed` 给出步骤名；错误原文在步骤自己写的
日志行里，以及上面那个需要鉴权的接口里。

---
## 性能分析 { #profiling }

按需的深度性能分析，内置、开箱即用：分析器是随包提供的 cProfile 实现，不需要安装任何东西。
启用后，网关会对接下来的 *N* 个请求进行性能分析，并保存每次请求的结果 —— 格式化文本与一份
自包含的 HTML 火焰图。

### 获取状态

返回当前的性能分析状态。

```
GET /admin/api/profiling/status
```

**响应**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `enabled` | `bool` | 性能分析是否已启用。 |
| `remaining` | `int` | 剩余待分析的请求数。 |
| `results_count` | `int` | 已存储的分析结果数量。 |
| `max_results` | `int` | 保留的最大结果数（超出时裁剪最旧的）。 |

---

### 启用性能分析

为接下来的 *N* 个请求启用性能分析。

```
POST /admin/api/profiling/enable
```

**请求体**

| 字段 | 类型 | 默认值 | 说明 |
|------|------|-------|------|
| `requests` | `int` | `5` | 要分析的请求数。取值范围 **1–100**。 |

**响应**

```json
{
  "enabled": true,
  "remaining": 10,
  "results_count": 0,
  "max_results": 20
}
```

---

### 禁用性能分析

在剩余计数归零之前手动禁用性能分析。

```
POST /admin/api/profiling/disable
```

**响应**

```json
{
  "enabled": false,
  "remaining": 0,
  "results_count": 3,
  "max_results": 20
}
```

---

### 列出分析结果

返回所有已存储分析结果的摘要（不含完整的 HTML/text 内容以保持响应紧凑）。

```
GET /admin/api/profiling/results
```

**响应**

```json
{
  "results": [
    {
      "timestamp": "2025-01-15T12:00:00+00:00",
      "request_id": "a1b2c3d4",
      "model": "gpt-6.2-sol",
      "source": "chat_completions",
      "target": "openai",
      "is_stream": false,
      "duration_ms": 1234.56
    }
  ],
  "total": 1
}
```

---

### 获取单个结果

按索引（从 0 开始）返回单个分析结果。

```
GET /admin/api/profiling/results/<index>
```

| 查询参数 | 类型 | 默认值 | 说明 |
|---------|------|-------|------|
| `format` | `"html"` \| `"json"` | `"json"` | `html` 直接返回交互式火焰图，Content-Type 为 `text/html`。 |

**响应（JSON，默认）**

返回完整结果对象，包含 `html` 和 `text` 字段。

**响应（HTML）**

直接返回火焰图 HTML 页面（Content-Type 为 `text/html`），可在浏览器中查看。

**错误**：400（无效索引）、404（索引超出范围）。

---

### 下载全部结果

将所有分析结果下载为 ZIP 压缩包。每个结果保存为 HTML 火焰图文件，
命名格式为 `profile-<index>-<model>-<timestamp>.html`。

```
GET /admin/api/profiling/results/download
```

返回 `application/zip` 响应，带 `Content-Disposition: attachment` 头。

**错误**：404（无结果可下载）。

---

### 清除分析结果

删除所有已存储的分析结果。

```
DELETE /admin/api/profiling/results
```

**响应**

```json
{"ok": true}
```

---
