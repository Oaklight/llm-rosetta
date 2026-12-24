# 架构指南

架构设计已迁移至[架构栏目](../architecture/index.md)。

## 转换器结构

[阅读此章节](../architecture/pipeline.md)

### 新代码放哪里

[阅读此章节](../architecture/pipeline.md)

## Shim 层

[阅读此章节](../architecture/provider-adaptation.md)

## 分层 { #layering }

[阅读此章节](../architecture/index.md)

## 添加新的转换器

要添加对新 API 标准的支持：

1. 在 `packages/llm-rosetta/src/llm_rosetta/converters/llm/<name>/` 下创建转换器目录
2. 继承 `BaseConverter` 并实现所有抽象方法
3. 按照上述模式创建 ops 类
4. 在 `packages/llm-rosetta/src/llm_rosetta/formats/catalog.py` 中添加一条 `FormatSpec`，在
   `formats/detect.py` 中注册其请求体探测器，并在 `converters/registry.py`
   中绑定转换器类
5. 在 `packages/llm-rosetta/src/llm_rosetta/shims/builtin/<vendor>/llm/` 下添加 shim（只有存在第二条 lane 时才加 `<format>/`，单条时直接放 `provider.yaml`）
6. 在 `tests/converters/` 下添加测试
7. 提交 PR

这条 catalog 记录决定了该格式能否被看见：模型词表、网关的 provider 表、
SSE／错误信封／用量形状映射、自动检测、admin 选择器以及聊天路由都由它派生，
因此不需要在任何其它文件中为该格式做修改。可参考现有转换器。


## Provider 特定数据保留

[阅读此章节](../architecture/ir.md)

### 流式分派

[阅读此章节](../architecture/ir.md)

## 设计理念：为什么所有请求都走 IR

[阅读此章节](../architecture/ir.md)

## Intrinsic 工具是派生的工具调用

[阅读此章节](../architecture/ir.md)

## 引用（citation）的跨格式转换

[阅读此章节](../architecture/ir.md)

## 响应的两条腿

[阅读此章节](../architecture/pipeline.md)

### 另一个方向：把流折叠回响应体

[阅读此章节](../architecture/pipeline.md)

## Round-Trip 兼容性

[阅读此章节](../architecture/pipeline.md)

## 测试

测试位于 `tests/converters/<name>/` 下，与转换器结构对应。关键模式：

- **单元测试** — 按 ops 模块测试，隔离验证单个转换函数
- **Round-trip 测试** — A → IR → A 转换并断言等价性
- **跨格式测试** — A → IR → B 转换并验证输出符合格式 B 的 spec
- **流式测试** — 验证流事件顺序和生命周期

运行 `make test` 执行完整测试套件（不包括需要 API key 的集成测试）。


## Gateway Ops 层

[阅读此章节](../architecture/gateway.md)

### OpsBase 协议

[阅读此章节](../architecture/gateway.md)

### OpsContext

[阅读此章节](../architecture/gateway.md)

### 模块组织

[阅读此章节](../architecture/gateway.md)

### 使用模式

[阅读此章节](../architecture/gateway.md)

### OpsProxyRequest（特殊情况）

[阅读此章节](../architecture/gateway.md)

## Gateway 路由层

[阅读此章节](../architecture/gateway.md)

### 两个调用点

[阅读此章节](../architecture/gateway.md)

### 阶段

[阅读此章节](../architecture/gateway.md)

### route 身份

[阅读此章节](../architecture/gateway.md)

### 与 Ops 层的对比

[阅读此章节](../architecture/gateway.md)
