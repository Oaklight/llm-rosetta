"""Build the unified architecture page.

The page is one self-contained HTML file, assembled from:

* ``sections/*.html`` — one fragment per section, so a section can be edited
  without touching the others;
* ``*.mmd`` — the Mermaid sources, inlined and rendered in the browser;
* ``notes.json`` — the per-diagram notes preserved from the previous generator;
* ``page.css`` — the shared visual style.

Placeholders in a fragment:

* ``{{diagram:key}}``      a zoomable diagram panel
* ``{{note:key}}``         the preserved note for that diagram
* ``{{compare:key}}``      a two-column current/target comparison
* ``{{diagram-index}}``    the table of all diagrams and their sources

Adding a section is one fragment plus one ``SECTIONS`` row.  Adding a diagram
is one ``.mmd`` file plus one ``DIAGRAMS`` row.
"""

from __future__ import annotations

import html
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent
BRANCH = "docs_arch"
SNAPSHOT = "62552c8a + lane-transport WIP (2026-12-08)"

#: One row per section.  ``title`` is the TOC and ``<h2>`` text; ``file`` is
#: the fragment under ``sections/``.  Order is page order.
SECTIONS: list[dict[str, str]] = [
    {
        "id": "overview",
        "title": "系统总览:两个发行版、分层与扩展",
        "file": "sections/01-overview.html",
    },
    {
        "id": "core",
        "title": "core 库:格式、转换器、IR 与 shim",
        "file": "sections/02-core.html",
    },
    {
        "id": "capabilities",
        "title": "能力、变换与 IR 分层",
        "file": "sections/03-capabilities.html",
    },
    {
        "id": "tools",
        "title": "工具设计:声明、MCP 与 tool call",
        "file": "sections/04-tools.html",
    },
    {
        "id": "gateway",
        "title": "gateway:请求生命周期与路由",
        "file": "sections/05-gateway.html",
    },
    {
        "id": "lanes",
        "title": "lanes:统一 TransportResolver 与可选能力",
        "file": "sections/06-lanes.html",
    },
    {
        "id": "capability-matrix",
        "title": "能力矩阵:transport 支持什么",
        "file": "sections/07-capability-matrix.html",
    },
    {
        "id": "config-admin",
        "title": "配置、admin 与可观测",
        "file": "sections/08-config-admin.html",
    },
    {
        "id": "supporting-services",
        "title": "支撑服务:routing、quota、keystore、jobs",
        "file": "sections/09-supporting-services.html",
    },
    {
        "id": "ext-gateway",
        "title": "扩展与 gateway 的边界:现状与目标",
        "file": "sections/10-ext-gateway.html",
    },
    {
        "id": "diagram-index",
        "title": "图源索引与维护",
        "file": "sections/10-diagram-index.html",
    },
]

#: Diagram metadata.  ``tag``/``class`` control the badge on the panel;
#: ``what`` is the diagram-index row.
DIAGRAMS: dict[str, dict[str, str]] = {
    "system": {
        "tag": "本页新增 · 2026-12-08",
        "class": "now",
        "what": "core 与 gateway 两个发行版、host surface、扩展模型",
    },
    "core": {
        "tag": "现状 · code 62552c8a",
        "class": "now",
        "what": "core 的包与导入边;实线是模块顶层导入,虚线是懒加载",
    },
    "caps_actual": {
        "tag": "现状 · 2026-12-02",
        "class": "now",
        "what": "capability 声明、解析、策略层、原语层与运行顺序",
    },
    "tools_actual": {
        "tag": "现状 · 2026-12-02",
        "class": "now",
        "what": "工具声明读进 IR、MCP 解析、规划组、写出、审批",
    },
    "acp_tools": {
        "tag": "现状 · 2026-12-08",
        "class": "now",
        "what": "ACP loopback MCP bridge 与 tool-call turn 恢复",
    },
    "gateway": {
        "tag": "现状 · code 62552c8a",
        "class": "now",
        "what": "gateway 分层、数据面与到 core 的边界",
    },
    "request-lifecycle": {
        "tag": "现状 · 2026-12-08",
        "class": "now",
        "what": "中间件 → resolver → prepare → 发送 → failover 的请求路径",
    },
    "lanes": {
        "tag": "设计 + 代码 · 2026-12-08",
        "class": "now",
        "what": "TransportResolver、lane 存储、可选能力与 failover 重解析",
    },
    "admin": {
        "tag": "现状 · code 62552c8a",
        "class": "now",
        "what": "admin 页面、脚本、/admin/api 分组与后端",
    },
    "ext_gw_actual": {
        "tag": "现状 · 2026-12-12",
        "class": "now",
        "what": "扩展直读直写 gateway 的 config.jsonc、重实现 shim-auth 与引用解析",
    },
    "ext_gw_ideal": {
        "tag": "目标 · 设计",
        "class": "target",
        "what": "扩展只经 llm-rosetta gateway 的机器可读出口读写宿主状态",
    },
    "calls_actual": {
        "tag": "现状 · 2026-12-02",
        "class": "now",
        "what": "五种格式的 tool call / result 映射(现状)",
    },
    "calls_ideal": {
        "tag": "目标 · 草案",
        "class": "target",
        "what": "统一调用与结果对象(目标 · 草案)",
    },
}

#: ``left key -> (right key, left heading, right heading)``.
COMPARES: dict[str, tuple[str, str, str]] = {
    "calls_actual": ("calls_ideal", "现状", "目标 · 草案"),
    "ext_gw_actual": ("ext_gw_ideal", "现状", "目标 · 设计"),
}

#: The preserved notes.  Missing file is allowed so the generator still runs
#: while a section is being drafted.
NOTES: dict[str, dict[str, str]] = {}
_notes_path = ROOT / "notes.json"
if _notes_path.exists():
    NOTES = json.loads(_notes_path.read_text(encoding="utf-8"))


def src(key: str) -> str:
    """Return the escaped Mermaid source for *key*."""
    path = ROOT / f"{key}.mmd"
    if not path.exists():
        raise FileNotFoundError(f"missing Mermaid source: {path.name}")
    return html.escape(path.read_text(encoding="utf-8"), quote=False)


def note_html(text: str) -> str:
    """Render a preserved note as a lede plus a collapsible list.

    One sentence per list item; the first sentence stays the lede.  This is the
    same shape the previous generator used, so the preserved notes read the
    same way.
    """
    parts = [p.strip() for p in re.split(r"(?<=。)", text) if p.strip()]
    if not parts:
        return ""
    lede = html.escape(parts[0])
    items = "".join(f"<li>{html.escape(p)}</li>" for p in parts[1:])
    details = (
        f'<details class="notes"><summary>说明({len(parts) - 1} 条)</summary>'
        f"<ul>{items}</ul></details>"
        if items
        else ""
    )
    return f'<p class="sub">{lede}</p>{details}'


def note_block(key: str) -> str:
    """The preserved note for *key*, or an empty string."""
    entry = NOTES.get(key)
    return note_html(entry["note"]) if entry else ""


def panel_html(key: str, tag: str | None = None, tag_class: str | None = None) -> str:
    """A diagram panel: badge, zoom slider, scroll box, Mermaid source."""
    meta = DIAGRAMS.get(key, {})
    tag_text = tag or meta.get("tag", f"现状 · {SNAPSHOT}")
    klass = tag_class or meta.get("class", "now")
    return f"""<div class="panel" id="diagram-{key}">
    <span class="tag {klass}">{html.escape(tag_text)}</span>
    <div class="zoom"><label>缩放 <input type="range" min="40" max="200" value="100" step="5" data-target="{key}"> <span id="z-{key}">100%</span></label></div>
    <div class="scroll"><div class="stage" id="stage-{key}"><pre class="mmd-src" id="m-{key}">{src(key)}</pre></div></div>
  </div>"""


def compare_html(key: str) -> str:
    """A two-column current/target comparison for *key*."""
    other, left_heading, right_heading = COMPARES[key]
    left = panel_html(key, DIAGRAMS.get(key, {}).get("tag"), "now")
    right = panel_html(
        other,
        DIAGRAMS.get(other, {}).get("tag", "目标 · 草案"),
        DIAGRAMS.get(other, {}).get("class", "target"),
    )
    left_note = note_block(key)
    right_note = note_block(other)
    return f"""<div class="compare">
    <div class="half"><h3>{html.escape(left_heading)}</h3>{left_note}{left}</div>
    <div class="half"><h3>{html.escape(right_heading)}</h3>{right_note}{right}</div>
  </div>"""


def diagram_index_html() -> str:
    """A table of every diagram: anchor, source file and what it shows."""
    rows = []
    for key, meta in DIAGRAMS.items():
        rows.append(
            "<tr>"
            f'<td><a href="#diagram-{key}"><code>{html.escape(key)}</code></a></td>'
            f"<td><code>{html.escape(key)}.mmd</code></td>"
            f"<td>{html.escape(meta.get('what', ''))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>图</th><th>源文件</th><th>内容</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
    )


def expand_fragment(text: str) -> str:
    """Replace the fragment placeholders with generated HTML."""

    def diagram(match: re.Match[str]) -> str:
        return panel_html(match.group(1).strip())

    def note(match: re.Match[str]) -> str:
        return note_block(match.group(1).strip())

    def compare(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        if key not in COMPARES:
            raise KeyError(f"no comparison registered for {key!r}")
        return compare_html(key)

    text = re.sub(r"\{\{diagram:([^}]+)\}\}", diagram, text)
    text = re.sub(r"\{\{note:([^}]+)\}\}", note, text)
    text = re.sub(r"\{\{compare:([^}]+)\}\}", compare, text)
    text = text.replace("{{diagram-index}}", diagram_index_html())
    text = text.replace("{{snapshot}}", html.escape(SNAPSHOT))
    text = text.replace("{{branch}}", html.escape(BRANCH))
    return text


def section_html(index: int, section: dict[str, str]) -> str:
    """One section: number, title, expanded fragment."""
    fragment_path = ROOT / section["file"]
    if not fragment_path.exists():
        raise FileNotFoundError(f"missing section fragment: {fragment_path}")
    body = expand_fragment(fragment_path.read_text(encoding="utf-8"))
    return f"""
<section id="{section['id']}">
  <h2><span class="num">{index:02d}</span>{html.escape(section['title'])}</h2>
  {body}
</section>"""


def toc_html() -> str:
    """The top navigation, one pill per section."""
    links = "".join(
        f'<a href="#{section["id"]}">{index:02d} {html.escape(section["title"])}</a>'
        for index, section in enumerate(SECTIONS, start=1)
    )
    return f'<nav class="toc">{links}</nav>'


def build() -> pathlib.Path:
    """Assemble and write ``architecture.html``."""
    blocks = "".join(
        section_html(index, section)
        for index, section in enumerate(SECTIONS, start=1)
    )
    css = (ROOT / "page.css").read_text(encoding="utf-8")
    page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>llm-rosetta 架构总览</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
""" + css + """
</style></head>
<body>
<div class="wrap">
<header>
  <div class="eyebrow">LLM-Rosetta · Architecture</div>
  <h1>架构总览:core、gateway、tools 与 lanes</h1>
  <p class="lede">一份覆盖整个系统的 HTML:core 的格式、转换器、IR、shim 与扩展,gateway 的请求生命周期、流式与 failover,工具与 MCP 的跨格式设计,以及统一的 lane 解析器和可选 transport 能力。正文按 <code>sections/*.html</code> 分节,图源仍是仓库里的 <code>.mmd</code>;改一节或一张图不会碰其他部分。</p>
  <div class="meta">
    <span>代码快照:<code>""" + html.escape(SNAPSHOT) + """</code></span>
    <span>分支:<code>""" + html.escape(BRANCH) + """</code></span>
    <span>生成:<code>build.py</code> · <code>python build.py</code></span>
    <button id="themeBtn" type="button">深色主题</button>
  </div>
  <div class="legend">
    <span><i></i>模块顶层导入</span>
    <span><i class="dash"></i>函数内懒加载</span>
    <span><i class="red"></i>有问题的依赖(循环或反向)</span>
    <span><i class="green"></i>接线(注册处理器)</span>
    <span><i class="blue"></i>共享 / HTTP 槽位</span>
    <span><i class="orange"></i>lane / 可选能力</span>
  </div>
</header>
""" + toc_html() + """
""" + blocks + """
<footer>
  <span>由 <code>build.py</code> 从 <code>sections/*.html</code> 与 <code>*.mmd</code> 生成;mermaid 在浏览器里渲染。</span>
  <span>分支 <code>""" + html.escape(BRANCH) + """</code> · 快照 <code>""" + html.escape(SNAPSHOT) + """</code></span>
</footer>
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
    var i = 0;
    for (var p of panes) {
      var stage = document.getElementById("stage-" + p.id);
      try {
        var r = await mermaid.render("svg-" + p.id + "-" + (i++) + "-" + Date.now(), p.src);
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
    out = ROOT / "architecture.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    path = build()
    print(f"wrote {path.name} ({path.stat().st_size} bytes, {len(SECTIONS)} sections, {len(DIAGRAMS)} diagrams)")
