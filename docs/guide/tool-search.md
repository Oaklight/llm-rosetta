---
title: 工具搜索
---

# 工具搜索

工具搜索让模型按需加载工具定义，而不是把所有 schema 都带在请求里。客户端声明一个
*搜索工具*，其余工具标记为延迟加载；模型调用搜索，拿到需要的定义，再在下一步调用它们。

只有两种客户端方言具备这个构造：

- **Open Responses** —— `{"type": "tool_search"}`，`execution` 为 `"server"`
  （由服务方执行搜索）或 `"client"`（由客户端回答）。需要按需加载的工具带
  `"defer_loading": true`，namespace 的子工具继承该标记。
- **Anthropic Messages** —— 类型以 `tool_search_tool` 开头的条目，例如
  `tool_search_tool_regex_20251119` 或 `tool_search_tool_bm25_20251119`。

Chat Completions 与 Google 的 body 没有这个构造，因此这两种方言的客户端无法声明工具搜索；
它们作为**上游**仍可以通过下面的桥接收到它。

## 同格式：条目原样通过

Responses 客户端发给 Responses 上游时，`tool_search_call` 与 `tool_search_output`
在 body 和流里都保留，包括 id、`execution` 以及调用加载的 namespace；Messages
客户端保留 `server_tool_use` 与 `tool_search_tool_result`。两个方向都不会改写搜索返回的定义：
客户端看到的就是它自己写下的声明。

## 跨提供方：网关桥接

上游的方言——或厂商——承载不了客户端的构造时，默认会丢弃它。网关可以代替上游执行搜索。
桥接默认关闭：

```jsonc
{
  "tool_search": {
    "bridge": true,            // 代替无法承载的上游执行搜索
    "top_k": 10,               // 每次搜索返回的命中数
    "min_relative_score": 0.3  // 低于最高分这个比例的命中被丢弃
  }
}
```

打开 `bridge` 后，对于**声明了**工具搜索的请求，网关会：

1. 暂时收起延迟加载的工具，用一个人造的 function 工具代替。名字为 `tool_search`；
   客户端已经用了这个名字时改用 `tool_search_2`、`tool_search_3`……
2. 模型调用它时，对请求的整个工具语料做 BM25F 搜索——客户端自己的工具、展开后的
   MCP 服务成员，以及 intrinsic 种类——返回命中的工具描述；
3. 在同一个回合的下一轮上游请求里启用命中的工具；
4. 用客户端自己的方言回答：Responses 得到 `tool_search_call` + `tool_search_output`
   （工具直接取自客户端自己的声明）；Messages 得到 `server_tool_use` +
   `tool_search_tool_result` 与 `tool_reference` 条目——不论上游说的是什么格式。

搜索与 MCP 调用跑在同一个循环里，所以审批、预算、用量和请求日志看到的都是同一种步骤。
一个回合里既有搜索又有 MCP 调用时，客户端记录里的顺序与上游产生的一致；命中一个 MCP
成员只是发现线索——该成员对上游本来就可调用。

从未声明工具搜索的请求不受这个开关影响。声明了原生支持的 shim（见下）也不会被桥接。

## 在 shim 里声明原生支持

确实能渲染这个构造的厂商在 shim 里这样声明：

```yaml
tools:
  search_mode: native
```

原生 shim 永远不会被桥接：声明与条目按厂商写的样子往返。内置的
`openai--open_responses` shim 声明了 `native`。默认值 `disabled` 表示该 shim
不承诺这个构造：桥接关闭时客户端声明走丢弃/报告路径，打开时由网关执行。

## 限制

- 排序由网关完成：对工具名、描述、参数名和组名建本地 BM25F 索引，不使用 embedding 模型。
- 结果文本有上限，一次搜索不会花光请求的预算。
- 搜索质量取决于请求自己的声明：客户端从未发送过的工具无法被搜到。
