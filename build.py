import html, pathlib, re, subprocess
d = pathlib.Path(".")
def src(n): return html.escape((d / f"{n}.mmd").read_text(encoding="utf-8"), quote=False)
sections = [
 ("core", "1. core 现状:组件与依赖",
  "实线是模块顶层导入,虚线是函数内的懒加载。另一条路径已经隐含的实线导入没有画(传递性约简),带标签和带颜色的线一律保留;完整的边用 python gen_core.py --full 生成。ir、pipeline、formats、contracts 都不导入 shims 与 extensions,shim 名字经 contracts/resolver.py 读取。四个编排器(chat、embeddings、rerank、decisions)都在 pipeline/,converters 不导入 pipeline,ConversionError 只定义在 converters/base/errors.py。IR 是一个包 llm_rosetta.ir:ir/model(数据,只依赖标准库)在底层,ir/primitives、ir/tools、ir/passes 在它之上;types/ 只放提供方参考形状。shims 向 extensions 注册 shims 处理器(绿线),两者不互相导入。红色的依赖只有一条:contracts/transform.py 导入 ir.primitives(边表由 tests/test_core_layering.py 固定)。“转换库”组是三层:pipeline 在最上,converters 在中间,IR 在最下,自上而下依赖;没有 shim 时这一组就是完整的转换库。shims 和 extensions 是它外面的可选层;contracts 在共享基础层,被转换、shim、扩展、cli、devtools 共用;api 是宿主门面,core 内部不导入它(有测试保证)。api 只是把下面各包再导出一遍,这些再导出的边不画,免得遮住真正的依赖。tool_ops(入口便捷层)只画到 converters 的边,它到 ir 和 retired_names 的边在 CORE_EDGES 里有,图里不画。未画的:0.14.0 已删除的 0.13.0 转发包(gateway/、observability/、types/ir、shims/providers)不再有节点。画的是 master 的树。"),
 ("gateway", "2. gateway 后端的组件与关系",
  "这一页同时是现状和目标:#1830(A1 到 A13)已全部完成,原来的“gateway 现实”与“gateway 理想”两页逐边对照后边集合完全相同、没有红线,说明文字也已并入各节点,所以合并成这一页(2026-11-30)。后面的页码因此各提前两页。分层来自 tests/gateway/test_layers.py,只能向下导入;另一条路径已经隐含的包间导入没有画(传递性约简),带标签的线保留,完整的边用 python gen_gateway.py --full 生成;包间的边直接取自该文件的 GATEWAY_EDGES(由 gen_gateway.py 生成)。每个包都会用 core,图里只画了几条代表性的到 CORE 的线。admin 除了 admin_api 之外还有一批 legacy allowlist 导入(config、keystore、maintenance、middleware、observability、ops、quota、routing、shims、transport、updates),名单只允许缩小,图里没画。2026-12-01:批次 epic #1509 完成——B3 同方言中继(#1935)、B4 跨方言 job 代理(#1943)、B5 无 batch API 上游的仿真(#1948);job 仍是记录单位,仿真项逐项走 chat 管线;Google 的同一份路由同时挂 /v1 与 /v1beta,共享 URL 按 x-goog-api-key 分流(#1939)。"),
 ("admin", "3. admin 页面与组件的关系",
  "已核对:页面→脚本、脚本→API 分组(来自各 JS 里的 /admin/api 调用)、9 个标签页及子区域(admin.html)。2026-11-30 复核:自上次起 JS 与 html 只有 providers.js(登出提示)和 i18n 的小改动,页面结构未变;后端组件现在只经 AdminContext 访问。未核对:右半段“API 分组→后端组件”按名字推断;settings 页的 JS 接线只确认了文件;components/ 是否也被 models 等其他页使用。2026-12-01:settings 增加 MCP tools 面板,provider 编辑器增加 allow permission widening 开关(#1922)。"),
("caps_actual", "4. capabilities 与 transforms:策略层、原语层与运行顺序",
  "节点骨架来自 caps.base.mmd:6 个组、18 个节点。2026-12-02 起 caps 不再分“现状/理想”两页(理想页已无剩余工作),设计原则并入本页说明。绿色 = 目标态已达成;橙色 = 仍未完成的部分或单向工作;红色自环 = 缺口或未决;今天全部绿色。2026-12-01 的状态:声明面(5 个节点)、解析(ResolvedCapabilities · resolve_capabilities,#1911 落地、#1916 接入)、策略层(enforcement · ir/passes · routing)全部落地且读同一份;原语层三个节点落地,TransformContext 的 model_capabilities 字段已删。2026-12-02:#1919 补上了响应方向与流式:响应腿的 IR 级阶段与整条腿的顺序表在同一处声明,正文与流式两条路径都经它(#1919),架构测试断言直接调用阶段即红;唯一只能对完整 body 做的阶段(restore-mcp-calls)在表里记录原因并按现状跳过。2026-12-02(#1930):网关的两套默认来源合一——`extract_model_metadata` 不再写死 [text],未声明的模型经 `config/resolve.py` 调 `resolve_capabilities()` 解析,`/v1/models` 的展示走同一条路径;GWCAP→BASE 的红线消失,#1908 issue 已关闭。按目标态画成绿色的一处是 converter:它仍从 ctx.options 读 reasoning_cap(pipeline 路径上已由策略层算好,#1916;单独调用 converter 类时仍有 config_ops 的 DEFAULT_REASONING_CAPS 兜底)。复核结论(2026-12-02):不是“测试多”的权宜,是 ChatCompletionsConverter/MessagesConverter/OpenResponsesConverter/GoogleGenerateConverter 作为 USER 层公开 API,绕过 pipeline 直调是合法路径,删掉兜底会让这条路径的推理配置静默丢失,是真实行为倒退,不是零成本清理——这是有意的设计(USER 层公开 API 的直调路径靠它才正确),按目标态画成绿色,不再当作例外或欠账。设计原则(合并前的理想页):凡由模型能力决定如何改写请求的取舍都在策略层,transforms 只放与模型无关的字段级改动;未声明 = 未知 = 没有,只有一个二值状态;能力在一处解析并冻结,库入口与网关、策略层、路由、converter 读同一份。#1908 的全部清单(#1911 · #1916 · #1919 · #1930)已完成。",),
("tools_actual", "5. tools:读进 IR,解析 MCP 工具列表,规划组,再从 IR 写出",
  "节点骨架来自 tools.base.mmd:10 个组、32 个节点。2026-12-02 起 tools 不再分“现状/理想”两页(理想页已无剩余工作),设计原则并入本页说明。绿色 = 目标态已达成;橙色 = 仍未完成的部分或单向工作;灰色 = 未开始;红色 = 缺口或未决。2026-12-02 的状态:客户端声明、读进 IR、IR 的四个部件、解析(来源顺序 · 缓存 · 公网地址策略 · 失败 · connector)、plan_mcp_groups(模式表 · 过滤编译)、管线(能力与损失策略 · 权限闸门)、原生与函数两条写出路径、审批三段、回应腿、机密处理与测试全部落地。四种声明 MCP 的客户端(Responses · Anthropic · Interactions · generateContent)都有服务,Anthropic 与 Interactions 走原生。2026-12-02:响应腿的列表项合成(F)已合并(#1920):客户端声明 MCP 且计划走原生时,响应以 mcp_list_tools 开头,工具来自已解析的列表,历史已带回的列表不重复;流式把代执行的调用写成 mcp_call,与真实 API 一致。2026-12-01:管理界面已落地(#1922),provider 编辑器有 allow permission widening 开关,Settings → MCP tools 可看可改 mcp.fetch.allow_hosts 与 mcp.exec 的全部边界(默认值由策略解析器填充)。WOTHER 是最终设计:上游方向本来就是展开成普通 function 工具、网关代执行;generateContent 作为客户端时,回写必须用它自己的 toolCall / toolResponse(实测该部件不能历史回放,历史仍读 functionCall / functionResponse),所以画成绿色。2026-12-02:#1921 合并后,配对规则不再是未决项(见第 6 页)。节点上仍记录的未决项只剩一条:tool search 的 item 只同格式透传。2026-12-02:#1932 把网关的审批循环改成用带类型的部件提问与读回复:问题由 ApprovalRequestPart 构造、回复读成 ApprovalResponsePart,Responses 的拼写走 core 的三个 api 函数,网关不再持有第二份 item 形状;回复严格只认 approve: true;流里的审批请求是 ApprovalRequestEvent,折成部件、再展开,Responses 的 writer 在 added 与 done 各宣告一次并把它列进 completed output,没有对应形状的方言记 DROPPED 而不是静默。合并历史与逐 PR 的证据见各节点说明与 #1862。设计原则(合并前的理想页):客户端请求始终先读进 IR,再从 IR 写到上游,没有格式到格式的路径;每个 URL 来源的 MCP 声明,不管上游是否原生,网关都在读完之后、写出之前本地解析出这个会话的具体工具列表,取不到就返回 400;网关只在上游没有原生执行能力时代位执行,并把已执行的调用写成客户端自己格式的形状。MCP 工具列表就是组成员(带 tool_group 的 ToolDefinition),不是单独的部件;原生 writer 由成员合成列表项;审批在响应与流里也是带类型的部件,终态 output 由它们建出;强制 tool_choice 只管第一步。组是单值、参与身份的标记;MCP 服务器是带来源的组,Responses 的 namespace 是没有来源的组。"),
("calls_actual", "6. tool call 与 tool result 现状:五个格式的呈现与映射",
  "与第 7 页共用同一份节点骨架(calls.base.mmd):同样的 7 个组、15 个节点、同一批边,两页可以逐组对照,只有着色与说明不同。绿色已落地,橙色部分或单向,红色是仍然成立的缺口。2026-12-02 的状态:五种格式的线上形状、IR 的调用与结果、审批部件、配对(按 call_id)、参数解析失败的兜底(tool_input 为空对象 + raw_arguments)、降级成 function 对、写回各格式、流事件、测试全部落地;MCP 在 Messages · Interactions · generateContent 上的读写都已合并(见第 5 页)。2026-12-02:流式把 provider 执行的调用写成 mcp_call 的事件与终态 item,与真实 API 一致(#1920)。2026-12-02:#1921 合并了配对与状态。一条配对规则:先按 id,再按顺序;只靠顺序在同名并行调用中区分时记警告,不再静默。Google 的 functionResponse 先按 id 再按名字,生成的 id 写回。Responses 的调用状态按真实情况写出:完成是 completed,被输出上限截断那一轮正在写的调用是 incomplete;caller 与 async 保留。仍是橙色的只剩一处:内置工具的回放仍不稳(证据缺口——Responses 的 web_search 单独回放 400,shell/computer 的形状模型拒绝声明、没有样本)。流里的 done 已在真实时刻发:#1949 让写侧在 content_block_end 关闭调用,#1953 让 Responses 读侧在 output_item.done 发块结束;Chat 与 generateContent 的协议没有单调用终止帧,done 只能在 finish,这是协议事实不是欠账。tool search 现在是可选桥接(#394):默认关闭,关闭时只走两端原生;打开时网关注入合成搜索工具,在会话的全量工具集上检索,Responses 原生对、Messages(含流式,#1947 让 tool_search 成为目录 kind)与同时展开 MCP 的请求(#1950:语料取展开后、一个 loop、原序交错)都已通。规格与代码不一致处以实机为准。这一页不再有红色节点;“规格与代码不一致处以实机为准”是常设原则,不是欠账。2026-12-02:#1933 把 code_execution 在三个声明它的方言(messages · google_generate · google_interactions)上收敛成一份共享形状,Anthropic 的 command 负载不再在 google_generate 静默变空;这是内置工具按一类处理的第一个行实现。2026-12-02:#1938 落地了“一类处理”:`converters/base/tools/intrinsic_catalogue.py` 一张 kind×格式 目录表,四个方言的本地映射全部改为表的投影;一条统一兜底(表里有就映射 / 同格式透传 / 其余 DROPPED+警告,经同一个 report_intrinsic_dropped 上报,Interactions 原来的静默 {} 不再静默)。行上的 extras / opaque 是命名属性,`_native` 只作同格式回放载体、跨格式路径禁读。特征化矩阵(5 方言×9 kind×两条腿)证明补警告不改变发出的 body。内置工具的跨格式标志按 2026-12-01 的实机探测写进目录表(#1940):Open Responses 与 Messages 的 web_search 只同格式回放(单独的 call 分别被 400,缺 reasoning item / 缺配对结果,外来结果也补不出 encrypted_content);Messages 的 web_fetch 与 Interactions 的 url_context 两条腿都可跨;Interactions 的 google_search · google_maps call 可跨、result 不跨(结果 schema 要 search_suggestions / place_id);file_search 只同格式;retrieval 一行已删除(接口拒绝该声明)。这些标志今天只是记录,读它的运行时层是 #1015,不改变发出的 body。2026-12-02:#1932 让审批请求在流里成为带类型的 ApprovalRequestEvent,折成 ApprovalRequestPart 再展开,Responses 的终态 output 由它建出。"),
("calls_ideal", "7. tool call 与 tool result 理想:统一的调用与结果对象",
  "与第 6 页共用同一份节点骨架(calls.base.mmd):同样的组、节点与边,目标是把第 6 页的橙色与红色都消掉。调用对象含规范的 call_id、name、group、kind、executor、caller、解析后的参数对象(解析失败时保留 raw_arguments)和 status;结果对象含 call_id、内容块、is_error、status 和内联标志。每种线上形状一个读函数和一个写函数,流与 body 共用;目标没有对应形状时归一成 function_call + function_result 对并由请求内映射还原,损失进 conversion_warnings;流事件的 done 在真实时刻发;并行同名调用按出现顺序配并对;tool search 的 item 也带类型跨格式;所有 intrinsic kind 按一类处理——一张 kind×格式 目录表,各格式查表读写,统一兜底(表里有就映射 / 同格式透传 / 其余 DROPPED+警告),不制造对方缺的数据;跨格式标志由实机测量决定,不凭规范推断,能跨的才跨,不能跨的写明原因。",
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
  <h1>现状:core、gateway 与 admin 的组件和依赖,以及 capabilities · tools · tool call 的现状与理想</h1>
  <p class="lede">前三张图画 master 的实际结构,不画目标态;后面三部分:capabilities 与 transforms 一页、tools 一页,tool call 与 tool result 保留“现状/理想”对照(前两者已无剩余工作,设计原则并入说明)。理想图中标“草案”的尚未经过确认。红色表示还没解决的反向依赖,绿色表示 core 与扩展之间的接线,虚线是函数内的懒加载。合并任一分层 PR 后,本页按 master 更新。</p>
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
