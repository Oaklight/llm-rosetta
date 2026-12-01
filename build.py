import html, pathlib, re, subprocess
d = pathlib.Path(".")
def src(n): return html.escape((d / f"{n}.mmd").read_text(encoding="utf-8"), quote=False)
sections = [
 ("core", "1. core 现状:组件与依赖",
  "实线是模块顶层导入,虚线是函数内的懒加载。另一条路径已经隐含的实线导入没有画(传递性约简),带标签和带颜色的线一律保留;完整的边用 python gen_core.py --full 生成。ir、pipeline、formats、auto_detect、contracts 都不导入 shims 与 extensions,shim 名字经 contracts/resolver.py 读取。四个编排器(chat、embeddings、rerank、decisions)都在 pipeline/,converters 不导入 pipeline,ConversionError 只定义在 converters/base/errors.py。IR 是一个包 llm_rosetta.ir:ir/model(数据,只依赖标准库)在底层,ir/primitives、ir/tools、ir/passes 在它之上;types/ 只放提供方参考形状。shims 向 extensions 注册 shims 处理器(绿线),两者不互相导入。红色的依赖只有一条:contracts/transform.py 导入 ir.primitives(边表由 tests/test_core_layering.py 固定)。“转换库”组是三层:pipeline 在最上,converters 在中间,IR 在最下,自上而下依赖;没有 shim 时这一组就是完整的转换库。shims 和 extensions 是它外面的可选层;contracts 在共享基础层,被转换、shim、扩展、cli、devtools 共用;api 是宿主门面,core 内部不导入它(有测试保证)。api 只是把下面各包再导出一遍,这些再导出的边不画,免得遮住真正的依赖。tool_ops(入口便捷层)只画到 converters 的边,它到 ir 和 retired_names 的边在 CORE_EDGES 里有,图里不画。未画的:shims/providers 转发层、弃用的 gateway/ 与 observability/ 转发包。画的是 master 的树。"),
 ("gateway", "2. gateway 后端的组件与关系",
  "这一页同时是现状和目标:#1830(A1 到 A13)已全部完成,原来的“gateway 现实”与“gateway 理想”两页逐边对照后边集合完全相同、没有红线,说明文字也已并入各节点,所以合并成这一页(2026-11-30)。后面的页码因此各提前两页。分层来自 tests/gateway/test_layers.py,只能向下导入;另一条路径已经隐含的包间导入没有画(传递性约简),带标签的线保留,完整的边用 python gen_gateway.py --full 生成;包间的边直接取自该文件的 GATEWAY_EDGES(由 gen_gateway.py 生成)。每个包都会用 core,图里只画了几条代表性的到 CORE 的线。admin 除了 admin_api 之外还有一批 legacy allowlist 导入(config、keystore、maintenance、middleware、observability、ops、quota、routing、shims、transport、updates),名单只允许缩小,图里没画。"),
 ("admin", "3. admin 页面与组件的关系",
  "已核对:页面→脚本、脚本→API 分组(来自各 JS 里的 /admin/api 调用)、9 个标签页及子区域(admin.html)。2026-11-30 复核:自上次起 JS 与 html 只有 providers.js(登出提示)和 i18n 的小改动,页面结构未变;后端组件现在只经 AdminContext 访问。未核对:右半段“API 分组→后端组件”按名字推断;settings 页的 JS 接线只确认了文件;components/ 是否也被 models 等其他页使用。"),
("caps_actual", "4. capabilities 与 transforms 现状:策略层、原语层与运行顺序",
  "按 origin/master 画:声明面(shim yaml、shim 的 transforms.py、converter 的内置变换、gateway 条目的 capabilities)、策略层(pipeline/enforcement.py 与 ir/passes/)、原语层(ir/primitives/ 的 body 与 ir 工厂)和运行顺序。#990 里的重复策略已不存在:strip_non_vision_images 在代码里找不到,strip_images_for_non_vision 只被 enforce_vision 调用。TransformContext.model_capabilities 已填充,但没有任何变换读它。红线是和“未声明 = 没有”冲突的地方:库入口与 gateway 对缺省能力的处理相反;路由把 capabilities 为 None 的条目当成对任何请求都合格;reasoning_cap 缺省时回填被跳过、converter 再套默认方言;converter 里也有读能力的策略。这些读取位置来自一次只读的代码阅读,没有运行验证。跟踪议题:#1908(六个分片 PR,第一个只加类型和解析函数,不改行为)。2026-11-30 按 origin/master 重核:红色的四处冲突仍然成立(行号随代码移动,enforcement.py 现在是 180 与 308,eligibility.py 仍是 377);变化的是运行顺序:请求方向拆成 read_request 与 write_request,网关在两段之间解析 MCP 工具列表,write_request 以 plan_mcp_groups 开头,随后重建 MCP 历史,响应方向多一步 restore_mcp_calls,还有一道拒绝放宽权限(WIDENED 警告变 400)。第 5 页的目标还没有开工,这一页的红色冲突一处都没有消除。"),
("caps_ideal", "5. capabilities 与 transforms 理想:一个策略之家",
  "目标态,依据是 #990 的结论:凡由模型能力决定如何改写请求的取舍都在 capabilities,transforms 只放与模型无关的字段级改动。未声明等于未知等于没有,只有一个二值状态,不再有 None 表示全放行。能力在一处解析并冻结(库入口和 gateway 用同一个函数),策略层、路由和 converter 读同一份;converter 不再自己读能力。请求与响应两个方向用同一张顺序表。这是方向草图;跟踪议题是 #1908(ResolvedCapabilities、唯一的解析函数、六个分片 PR),会改变已部署行为的三点(库入口缺省、路由里 None 条目的兜底、顺序表的声明位置)落地前单独决定。2026-11-30 同步:库入口不再同格式直通(baseline 默认 False),库与网关走同一条经过 IR 的路径;请求方向分 read_request 与 write_request 两段;plan_mcp_groups 是策略层的一员,读 shim 的 tools.mcp。",
  "目标 · #990", ""),
("tools_actual", "6. tools 现状与进度:今天的结构,已合并的,进行中的,仍然存在的缺口",
  "按 #1862 与 origin/master 画,阶段分组与第 7 页的目标图一一对应,左右并排对照:绿色已合并,橙色进行中,灰色虚线未开始,红色是今天仍然成立的缺口。这一页取代了原来的“tools 现状”和“06 工具建模:当前进度”两页:原来的现状图里 custom 降级丢 definition、静默丢弃那几条早已不成立,而且其中“open_responses 的 mcp 定义往返后成了空名 function”并不准确(实测无名的会被丢并记警告,有名的写回 function)。已合并的:ToolSpec 进 IR;custom 降级带 grammar 的 definition,三个没有 custom 类型的格式上的声称也走降级,降级记警告;会放宽权限的损失默认返回 400;强制工具名的读取修复;McpServerDecl 与 Secret;工具调用参数统一成对象加可选的原始字符串;zerodep mcp 0.4.2 从发布 tag 引入网关;取 tools/list 的地址限制(目前没有调用方);convert_request 拆成 read_request 与 write_request;组表与四个 reader 把 MCP 声明读进组表,namespace 的描述迁进组表;Responses 的 converter 读写请求历史里的列表与审批项;两批特征测试(工具呈现 56 个,MCP 75 个)。已合并的还有:历史里已执行的 MCP 调用读成调用加内联结果、非原生目标重建成函数调用对(E1a 第 1 部分,#1882),shim 的 tools.mcp 字段和 OpenAI 原生 writer(C2),以及解析阶段(D):prepare_request 现在是读进 IR、解析、写出,工具列表来自带回的列表项、缓存或实时取,取不到返回 400。plan_mcp_groups 的模式表、受保护集合和成员选择也已合并(E1a 第 2 部分,#1883),执行器也已合并:核心与 call_tool(#1884),接入非流式(#1885),流式(#1886);对声明 MCP 的 Responses 客户端、上游不支持 MCP、不要审批的服务器,网关展开工具、代位执行并返回 mcp_call,2026-11-30 用 Agents SDK 做过端到端实测(贴在 #1862)。要审批的声明(包括 OpenAI 缺省的 always)现在也有服务;Anthropic、Interactions、generateContent 客户端仍没有服务,模型会在没有工具的情况下回答。审批的拦截也已合并(E2,#1887),2026-11-30 用 Agents SDK 做过批准与拒绝的实测(流式也走通,贴在 #1862)。实测发现的三处修正也已合并(#1888):mcp_call 的 error 写成规格要求的对象形状,超过大小上限的工具回答有清楚的类别且响应上限单独成配置键,网关自己处理过的审批在非流式路径不再记警告;之后又实测一次,大页面返回截断后的结果,拒绝是对象形式的错误。未开始的是:响应里合成列表项(F)、ToolChoice 的组值、管理界面的开关,以及 Anthropic 与 Interactions 客户端的执行适配器。最近一次决定(2026-11-30):声明 MCP 的客户端把执行交给了提供方,上游没有原生执行能力时由网关代位执行(取代之前的“网关不执行”);强制建立在网关实际看到的那次调用上,先做拦截,注入推迟。今天仍然成立的缺口画成红色,其中最需要留意的是:三类客户端(Anthropic、Interactions、generateContent)的 MCP 声明被静默丢掉,客户端拿到一份没用工具的回答,响应里没有任何提示。进度来自 PR 与 issue 的记录,合并结果由负责的会话报告并核对过提交的文件清单,没有在每个 PR 上重新跑测试。2026-12-01:又合并 #1899(ToolChoice 组值)、#1901(适配器接口)、#1902(Messages 的 MCP 流式)、#1903(只带 MCP 服务器的请求不再丢 tool_choice)、#1904(Interactions 的 MCP)、#1905(Anthropic 客户端的 MCP)、#1906(generateContent 未读键)、#1907(ACP 名字);之后 ACP 与插件冻结;决定:MCP URL 只支持公网服务,Anthropic 做原生 MCP(进行中)。2026-12-01 深夜:合并 #1915(转换层 MCP 一次做完:共享 CallToolResult、generateContent 的 toolCall/toolResponse、流式、Interactions 流式步骤、Interactions 的 mcp_server 声明与 native)。2026-12-01 晚:合并 #1916(ResolvedCapabilities 接入;四条红线消失;已声明 text-only 的模型收到图片改为路由层 400)与 #1890(模型列表带上下文与输出上限)。 #1908 的 PR1(ResolvedCapabilities 类型与解析函数,还没有调用方)、#1909(Responses 的 mcp_call 结果是文本)、#1910(Interactions 的 MCP 流式)、#1914(Anthropic 原生 MCP 与 Interactions 客户端);规则:一件连贯的工作一个 PR,不切碎;MCP URL 只支持公网服务;ACP 与插件冻结。2026-11-30 晚:又合并 #1896(Messages 的 MCP body 腿)、#1897(流式审批警告)、#1898(库入口同格式经 IR)。2026-11-30 冒烟(四个上游 × 五种格式,含第二轮和 MCP 声明)之后又合并了四处修正(#1891 到 #1894,见图中绿色节点);同一次实测还发现一处新缺口:原生路径流式时终态 output 缺 MCP 项,Agents SDK 流式拿不到批准请求,修复已合并(#1895)。之后的决定(同日):库入口的同格式直通取消(baseline 默认改 False,已分配);MCP 工具在 IR 里透明(列表就是带 tool_group 的 ToolDefinition 成员,原生 writer 由成员合成 mcp_list_tools);审批在响应与流里也是带类型的部件;内置工具以后也要透明可转译(已盘点,见 #1862 评论)。"),
("tools_ideal", "7. tools 理想:读进 IR,解析 MCP 工具列表,规划组,再从 IR 写出",
  "目标图(2026-11-30 同步:MCP 工具列表就是带 tool_group 的组成员,不再是单独的部件;审批在响应与流里也是带类型的部件;ToolChoice 带 tool_group;库入口不再同格式直通)。三条原则:客户端请求始终先读进 IR,再从 IR 写到上游,没有格式到格式的路径;每个 URL 来源的 MCP 声明,不管上游是否原生,网关都在读完之后、写出之前,本地解析出这个会话的具体工具列表,取不到就返回 400;上游不能原生执行时,网关代位执行被批准或不需要批准的调用。组是单值、参与身份的标记:成员是平铺的 ToolDefinition,IRRequest.tool_groups 是一张按组名索引的表,存描述和来源;MCP 服务器就是带来源的组,Responses 的 namespace 是没有来源的组。四家的 MCP 声明形状各不相同,reader 把它们读成同一个 McpServerDecl(Anthropic 的 mcp_servers 加 mcp_toolset 合成一条),令牌、请求头、凭据 ID 读成 Secret。工具列表的来源顺序是历史里带回的列表部件、网关缓存、在公网地址策略下实时取 tools/list:主机名只解析一次并固定连接的地址,只允许公网,不走代理,不跟随重定向,请求时总时限 5 秒,白名单 mcp.fetch.allow_hosts 只由运维配置;带凭据或带 query 的列表不跨请求缓存。connector_id 与 tunnel_id 不解析、不支持,只写回 OpenAI 系目标。解析之后,write_request 最前面的 plan_mcp_groups 按声明、列表和目标能力判定每个 MCP 组走原生还是展开:没有要审批的工具时,目标有原生 MCP 形状就原生,否则展开成 function;有要审批的工具时,能询问的原生目标(OpenAI 系)写原生声明,其余目标一律展开并注入审批工具。目标能不能询问、有没有原生 MCP,取决于 shim 的声明,未声明就是没有。目标带不了 read_only 或 allowed 的形式时,按已解析列表和工具注解编译成明确的名单,只会更窄。审批:先做拦截,被保护的调用被扣下,用真实参数写成客户端的审批项,批准后网关执行并让上游继续;注入 request_approval 工具是以后的可选步骤;强制在网关,无状态,已批准集合从请求自带的历史导出,一次批准只对应一次调用,没有匹配批准的调用不放行、改成审批请求,同一轮并行发出的越权调用也一并拦下;拒绝写成工具结果,之后仍调用就拦下。批准保护的是用户,不是网关。原生路径由提供方连接服务器并执行,函数路径由网关代位执行。字段名来自各家今天的文档;OpenAI 页面显示 connector_id 对 2026-09-01 之后发布的模型已弃用,tunnel_id 仍在文档里。",
  "目标 · #1862", ""),
("calls_actual", "8. tool call 与 tool result 现状:五个格式的呈现与映射",
  "按 origin/master 的代码与今天刷新的规格画:五个格式里调用对象和结果对象的形状(参数是字符串还是对象、id 怎么分、结果放在哪、靠什么和调用对应),到 IR 的 ToolCallPart 与 ToolResultPart,再写回各格式。红色是读代码得到的损失:MCP 基本丢失,Google 的结果内容只读 output 或 error 且按名字配对,Responses 的 status 与 caller 丢失,参数解析失败的兜底形状在 Responses 与 Chat 不一致,内置调用的回放不稳。最下面一块是规格与代码不一致、哪边对没有确认的几处。没有做线上运行验证。2026-11-30 重核:参数解析失败的兜底形状已统一(#1871),Google 的 response 对象已整体保留(#1891),Responses 一侧的 MCP 调用已读成调用加内联结果(Messages 与 Interactions 仍丢);其余红色项没有变化。"),
("calls_ideal", "9. tool call 与 tool result 理想:统一的调用与结果对象(草案)",
  "草案,尚未经过确认。调用对象含规范的 call_id、name、group、kind、executor、caller、解析后的参数对象(解析失败时保留 raw_arguments)和 status;结果对象含 call_id、内容块、is_error、status 和内联标志(提供方执行的调用与结果在同一个 item)。每种线上形状一个读函数和一个写函数,流与 body 共用;目标没有对应形状时归一化成 function_call 加 function_result 并由请求内映射还原,损失进 conversion_warnings;流事件的 done 在真实时刻发。参数是否统一成对象加原始字符串、并行同名调用的配对规则、规格与代码不一致几处以谁为准,都还没有定。2026-11-30 同步:参数统一成对象加原始字符串已定并已合并(#1871);审批部件在输入侧已有,响应与流里也要产出,流要有对应事件;MCP 工具列表不是部件,折成带 tool_group 的组成员;内置工具要走向透明可转译,先统一 web_search 与 code_execution(盘点见 #1862 评论)。",
  "目标 · 草案", ""),
 ]

try:
    master = subprocess.run(["git", "-C", "..", "rev-parse", "--short", "origin/master"], capture_output=True, text=True, check=True).stdout.strip()
except Exception:
    master = "master"

def note_html(text):
    # one sentence per list item; the first sentence stays the lede
    parts = [p.strip() for p in re.split(r"(?<=。)", text) if p.strip()]
    lede = html.escape(parts[0])
    items = "".join(f"<li>{html.escape(p)}</li>" for p in parts[1:])
    return f'<p class="sub">{lede}</p>' + (f'<details class="notes"><summary>说明({len(parts) - 1} 条)</summary><ul>{items}</ul></details>' if items else "")

PAIRS = {
    "caps_actual": ("caps_ideal", "capabilities 与 transforms 的现状与理想"),
    "tools_actual": ("tools_ideal", "tools 的现状与理想"),
    "calls_actual": ("calls_ideal", "tool call 与 tool result 的现状与理想"),
}
SECOND = {v[0] for v in PAIRS.values()}
BY_KEY = {sec[0]: sec for sec in sections}


def panel_html(key, extra):
    tag_text, tag_class = extra if extra else (f"现状 · master @ {master}", "now")
    return f"""<div class="panel">
    <span class="tag {tag_class}">{html.escape(tag_text)}</span>
    <div class="zoom"><label>缩放 <input type="range" min="40" max="200" value="100" step="5" data-target="{key}"> <span id="z-{key}">100%</span></label></div>
    <div class="scroll"><div class="stage" id="stage-{key}"><pre class="mmd-src" id="m-{key}">{src(key)}</pre></div></div>
  </div>"""


blocks = ""
toc = ""
number = 0
for key, title, note, *extra in sections:
    if key in SECOND:
        continue
    number += 1
    if key in PAIRS:
        other_key, label = PAIRS[key]
        halves = ""
        for k in (key, other_key):
            _, t, nt, *ex = BY_KEY[k]
            halves += f'<div class="half"><h3>{html.escape(t.split(". ", 1)[1])}</h3>{note_html(nt)}{panel_html(k, ex)}</div>'
        body = f'<div class="compare">{halves}</div>'
    else:
        label = title.split(". ", 1)[1]
        body = note_html(note) + panel_html(key, extra)
    toc += f'<a href="#{key}">{number:02d} {html.escape(label)}</a>'
    blocks += f"""
<section id="{key}">
  <h2><span class="num">{number:02d}</span>{html.escape(label)}</h2>
  {body}
</section>"""

mansio_css = pathlib.Path(__file__).with_name("page.css").read_text(encoding="utf-8")
page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>llm-rosetta 架构:现状</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
""" + mansio_css + """
</style></head>
<body>
<div class="wrap">
<header>
  <div class="eyebrow">LLM-Rosetta · Architecture</div>
  <h1>现状:core、gateway 与 admin 的组件和依赖,以及 gateway 的理想与现实</h1>
  <p class="lede">前三张图画 master 的实际结构,不画目标态;后面几组都是“现状”与“理想”的并排对照:gateway 的现实与理想(#1830),capabilities 与 transforms,tools,以及 tool call 与 tool result。理想图中标“草案”的尚未经过确认。红色表示还没解决的反向依赖,绿色表示 core 与扩展之间的接线,虚线是函数内的懒加载。合并任一分层 PR 后,本页按 master 更新。</p>
  <div class="meta">
    <span>现状快照:<code>master @ """ + master + """</code></span>
    <span>分支:<code>docs_arch</code></span>
    <button id="themeBtn" type="button">深色主题</button>
  </div>
  <div class="legend">
    <span><i></i>模块顶层导入</span>
    <span><i class="dash"></i>函数内懒加载</span>
    <span><i class="red"></i>有问题的依赖(循环或反向)</span>
    <span><i class="green"></i>接线(注册处理器)</span>
  </div>
</header>
<nav class="toc">""" + toc + """</nav>
""" + blocks + """
<footer><span>由 <code>gen_core.py</code> 生成 core 图,<code>build.py</code> 生成本页;mermaid 在浏览器里渲染。</span><span>分支 <code>docs_arch</code></span></footer>
</div>
<script type="module">
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
try {
  const elk = (await import("https://cdn.jsdelivr.net/npm/@mermaid-js/layout-elk@0/dist/mermaid-layout-elk.esm.min.mjs")).default;
  mermaid.registerLayoutLoaders(elk);
} catch (e) { console.warn("ELK layout unavailable, falling back to dagre: " + e); }
window.mermaid = mermaid;
(function () {
  var KEY = "llm-rosetta-arch-theme", btn = document.getElementById("themeBtn");
  var panes = Array.prototype.map.call(document.querySelectorAll("pre.mmd-src"), function (pre) {
    return { id: pre.id.replace("m-", ""), src: pre.textContent };
  });
  function preferred() {
    var s = null; try { s = localStorage.getItem(KEY); } catch (e) {}
    if (s === "light" || s === "dark") return s;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function apply(t) { document.documentElement.setAttribute("data-theme", t); btn.textContent = t === "dark" ? "浅色主题" : "深色主题"; }
  function zoomTo(id, v) {
    document.getElementById("stage-" + id).style.zoom = v / 100;
    document.getElementById("z-" + id).textContent = v + "%";
    document.querySelector('input[data-target="' + id + '"]').value = v;
  }
  var manual = {};
  async function render(theme) {
    document.body.dataset.done = "";
    mermaid.initialize({ startOnLoad: false, securityLevel: "loose", theme: theme === "dark" ? "dark" : "default",
      fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans SC", sans-serif',
      flowchart: { useMaxWidth: false, htmlLabels: true, curve: "basis", nodeSpacing: 40, rankSpacing: 60 } });
    try { await mermaid.parse("flowchart TB; a --> b"); } catch (e) {}
    for (var p of panes) {
      var stage = document.getElementById("stage-" + p.id);
      try {
        var r = await mermaid.render("svg-" + p.id + "-" + Date.now(), p.src);
        stage.innerHTML = '<div class="rendered" data-ok="1">' + r.svg + '</div>';
        if (!manual[p.id]) {
          var box = stage.parentElement;
          var w = stage.querySelector("svg").getBoundingClientRect().width / (Number(stage.style.zoom) || 1);
          zoomTo(p.id, Math.max(40, Math.min(100, Math.floor(((box.clientWidth - 28) / w) * 20) * 5)));
        }
      } catch (e) {
        stage.innerHTML = '<pre class="error" data-ok="0">' + String(e) + '</pre>';
      }
    }
    document.body.dataset.done = "1";
  }
  document.querySelectorAll("input[type=range]").forEach(function (r) {
    r.addEventListener("input", function () { manual[r.dataset.target] = true; zoomTo(r.dataset.target, Number(r.value)); });
  });
  var theme = preferred(); apply(theme); render(theme);
  btn.addEventListener("click", function () {
    var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    apply(next); try { localStorage.setItem(KEY, next); } catch (e) {}
    render(next);
  });
})();
</script></body></html>"""
(d / "architecture.html").write_text(page, encoding="utf-8")
print("wrote", (d / "architecture.html").stat().st_size, "bytes")
