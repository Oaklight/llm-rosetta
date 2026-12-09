# llm-rosetta architecture

One overarching, incrementally editable HTML document for the whole system:
the core library and the gateway, including the tool/MCP design and the
lane/transport design. Open `architecture.html` in a browser.

The page covers:

- the two distributions, their layers, the host surface (`llm_rosetta.api` /
  `llm_rosetta.contracts`) and the extension model;
- core: format catalog, converters, IR, shim layer, extensions and CLI;
- tools: declarations, IR helpers, shim-driven enforcement, the ACP MCP
  bridge and tool-call turn resumption;
- gateway: request lifecycle, streaming, failover, typed routes,
  count-tokens, model listing, batch relay/emulation;
- lanes: `TransportResolver`, optional `count_tokens` / `list_models`
  capabilities, preflight and failover re-resolution;
- config/migration, the admin boundary, observability/ops, keystore, jobs,
  quota and routing;
- a transport capability matrix.

## Layout

| Path | What it is |
|---|---|
| `architecture.html` | the generated, self-contained page (CSS inlined; Mermaid from jsDelivr) |
| `sections/*.html` | the prose, one fragment per section; edit one without touching the others |
| `*.mmd` | Mermaid sources, inlined into the page and kept as the diagram source of truth |
| `notes.json` | per-diagram notes preserved from the previous generator; rendered with `{{note:key}}` |
| `build.py` | assembles `architecture.html` from sections, diagrams, notes and `page.css` |
| `page.css` | shared visual style |
| `verify.py` | static checks: HTML parse, ids, anchors, TOC, Mermaid headers, subgraph balance |
| `check.py` | headless-Chromium render check; auto-discovers every diagram |
| `gen_core.py` / `gen_gateway.py` | generate the core / gateway dependency sources |
| `graph.py` | scans a checkout and prints real import edges between top-level packages |
| `lane-transport-design.md` | the design record behind the lane resolver |

The older PNGs (`core.png`, `gateway.png`, `admin.png`, `calls_*.png`,
`caps_actual.png`, `tools_*.png`) remain as rendered references; they are not
deleted. `check.py` writes its verification screenshots to
`/tmp/llm-rosetta-arch-shots` by default, so the committed PNGs are untouched.

## Design records

| Record | What it decides |
|---|---|
| [`lane-transport-design.md`](lane-transport-design.md) | one `TransportResolver` for every request path; `http` stays in `app.transport`; failover resolves the new provider's lane; `count_tokens` and model listing are optional transport capabilities; only the HTTP lane forwards a count to the Messages sibling — other lanes answer the local estimate; `claude_cli` lists models through its own turn |

## Build and check

```bash
python build.py                 # writes architecture.html
python verify.py .              # static: HTML parse, anchors, TOC, Mermaid headers
/data/pding/miniforge3/envs/llm-rosetta/bin/python check.py "$PWD"
                                # headless Chromium: every diagram must render
/data/pding/miniforge3/envs/llm-rosetta/bin/python layout_check.py "$PWD"
                                # core diagram geometry: tier order and group membership
```

`check.py` needs Playwright and a Chromium (`/usr/bin/chromium`; override with
`CHROMIUM`). It prints `nodes`, `edges`, `clusters` and SVG size per diagram
and fails on any `pre.error`. Sequence diagrams legitimately report zero
nodes/edges; the SVG size is the render evidence.

## Editing incrementally

- **Add or edit prose:** edit the matching `sections/*.html`. A fragment is
  inserted under the section title registered in `build.py`'s `SECTIONS`.
- **Add a section:** add one fragment and one `SECTIONS` row. The TOC and
  numbering are generated.
- **Add or change a diagram:** edit the `.mmd`; a new diagram is one `.mmd`
  file plus one `DIAGRAMS` row. Use `{{diagram:key}}` in a fragment.
- **Preserve or add a note:** `{{note:key}}` renders the entry in
  `notes.json`. New notes can be added there or written directly in the
  fragment.
- **Current/target comparison:** `{{compare:calls_actual}}` renders both
  `calls_actual` and `calls_ideal` side by side.
- **Diagram index:** `{{diagram-index}}` is generated from `DIAGRAMS`.
- **Rebuild and verify:** `python build.py`, `python verify.py .`, then
  `check.py`.

Do not hand-edit `architecture.html` for a durable change: it is generated.
Hand-edit a fragment or a `.mmd`, then rebuild. If the generator is broken,
fix `build.py`; the page itself is the artifact and should stay consistent
with `page.css`.

## Keeping it true to the code

`graph.py` scans a checkout and prints the real import edges between top-level
packages (module-level imports only, `TYPE_CHECKING` excluded). Run it from the
`packages/` directory of a checkout: `python3 -I graph.py core` or
`python3 -I graph.py gw`. A diagram edge is drawn from that output plus the
lazy (function-local) imports read by hand; dashed edges are lazy.

The gateway layer order and the package edges come from
`tests/gateway/test_layers.py` (`LAYERS`, `GATEWAY_EDGES`); the admin boundary
comes from `tests/gateway/test_admin_import_boundary.py`. Update the source
diagram when one of those changes, then rebuild and run both checks.

Update rule: after each merged change that moves a dependency (a layering or
boundary PR), edit the `.mmd` of the diagram it affects, rebuild, run
`verify.py` and `check.py`, and commit with the PR number in the message.

What is verified and what is inferred is stated in the note above each diagram
in `architecture.html`, and in the "已知缺口" list in the last section.
