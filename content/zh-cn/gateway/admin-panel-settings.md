---
title: "设置与维护"
---


## 设置（Settings）

**Settings** 是整页控制台，左侧有子导航，而不是一叠卡片。每行一项设置，控件按内容宽度排布，不横跨整页。服务端范围内的分组改动即保存；涉及数据库的分组保留显式的 **Save**。

![设置 —— 安全](/assets/zh-cn/gateway/images/admin-settings-security.png)

| 分栏 | 内容 |
|------|------|
| **Appearance** | 配色方案、模式、语言、模型类型名称、自动刷新间隔与主题覆盖 |
| **Behavior** | 控制台输出级别、错误详情、凭据明文显示、全局代理 URL |
| **Rate limiting** | 开关、算法（滑动窗口、令牌桶、固定窗口、GCRA）与作用范围（全局、按 IP、按密钥、按模型） |
| **Logging & data** | 请求日志上限与保留天数、错误转储上限、导出与清理、运维日志保留 |
| **Security** | 管理令牌及其轮换、**Logout All**、密码表单与会话有效期 |
| **About** | 配置文件路径、版本与链接 |

**全局代理 URL** 放在这里而不是提供方页：它是服务端级设置，对所有未单独覆盖的提供方生效。

### 主题覆盖

**Appearance → Theme override** 在内置方案与下游片段之后追加 CSS。它保存到 `server.admin_custom_css`，保存即生效，之后每次加载页面也生效 —— 运维可以在控制台里改外观，不必从代码里下发 `custom_head`。要改主题 token 的规则需要使用对应方案自己的选择器。

### 会话有效期

**Security → Sessions** 用两个答案描述会话，同一个会话只会适用其中一个：

- **Sign out after inactivity** —— 会话在每个已认证请求上滑动的窗口（`server.admin_session.idle_minutes`，默认 30，`0` 表示永不过期）。面板自己的空闲计时器读的是同一个数。
- **Stay signed in for** —— "保持登录"会话拿到的持久 cookie 有效期（`server.admin_session.remember_days`，默认 30，`0` 表示登录页不提供该选项）。被记住的会话忽略空闲窗口，只在自己的有效期结束时终止。

两者都在下一个请求生效；登录前 `/admin/api/auth-check` 就会返回这两个值，登录卡片据此说明当前适用哪一条。
## 主题 { #themes }

管理面板提供三种配色方案：**Minimal**、**Emerald** 与 **TypeSafe**，各有浅色与深色模式。侧栏的模式按钮在浅色 / 深色 / 跟随系统之间循环，**Settings → Appearance** 里有同样的下拉选择。选择按浏览器配置保存在 `localStorage`（`llm-rosetta-scheme` 与 `llm-rosetta-mode`），并在首次绘制前应用，因此已保存的方案不会先闪一下默认方案。登录卡片上也有同样的模式与语言按钮 —— 这两项都保存在 `localStorage`，登录页语言不对就成了一处死胡同。

**TypeSafe** 是方角的一套：方案自己拥有的角全部为 0——卡片、面板、对话框、两个抽屉——控件保留共享的 2 px 圆角，状态标签保留胶囊（`--radius-pill`：minimal 20 px、emerald 10 px、TypeSafe 10 px）。它用中性灰阶（浅色 `#fefefe` 页面、`#f7f7f7` 面板、`#efefef` 悬停行、`#1e1e1e` 正文；深色 `#0b0b0b`、`#101010`、`#161616`、`#ededed`），强调色取自 TypeSafe 的品红：浅色 `#d45bb6`，强调填充上的文字用 `#161616`（5.15:1）；深色 `#f386a1`，其上文字用 `#0b0b0b`（8.19:1）。卡片边框在浅色是 1 px 黑（`#161616`），深色换成发丝线灰（`#262626`）——黑框压在 `#0b0b0b` 上是看不见的。内容列背后那条 32 px 网格属于外壳而不是配色方案，任何方案都不再画第二层。

标签的颜色是 `--tag-*` 墨色，而不是它所代表的语义 token：标签用墨色画文字，再以 `color-mix(in srgb, currentColor 8%, transparent)` 从同一墨色派生填充，因此要满足 WCAG AA 的是墨色对它自己那层浅底的比值。按此口径在标签可能落座的每一块底色上——页面（`--bg`）、卡片（`--surface`）与悬停行（`--surface-2`）——以 `--fs-micro`（10.5 px）实测，三种方案 × 两种模式下每个变体都过 4.5:1，最低 4.60:1；而在该改动之前，minimal 浅色有 8 个、emerald 浅色有 9 个变体不合格，且只在卡片上调好的值在悬停行上仍只有 4.43。语义 token（`--pos`、`--neg`、`--warn`、`--info`、`--accent`）继续承担圆点、边框、危险按钮填充与焦点环。用作分组标题和表头的安静灰 `--text-muted` 同样按它落座的最严底色（`--surface-2`）计量，六个方案/模式格全部过 4.5:1。

这条下限也顺带定下了第二层。在 4.5:1 上，接近白底的灰色必然逼近下一层，于是新的 `--text-muted` 会和 `--text-dim` 塌在一起——minimal 浅色是 `#6b6b6b` 的 5.33:1 对 `#666` 的 5.74，只差 0.41，肉眼分不出。因此 `--text-dim` 一并下压，三层在 `--surface-2` 上的比值现在是：正文 / dim / muted，minimal 浅色 16.44 / 7.17 / 4.89（`#171717` / `#525252` / `#6b6b6b`）、emerald 浅色 15.85 / 6.98 / 4.70、TypeSafe 浅色 14.50 / 7.24 / 4.85；三个深色模式分别为 16.13 / 7.05 / 4.78、13.79 / 7.61 / 5.21、15.46 / 7.17 / 5.24。

配色方案只声明 token 值，由组件决定这些值落在哪里。如果要新增方案，见[管理面板主题](../contributing/admin-themes/)：契约由 `make test-js` 强制执行，`make theme-matrix` 会对真实运行的面板渲染每个方案 × 模式 × 宽度并保存截图。
## 更新 { #updates }

控制台可以提示有新版本、展示更新内容，并在面板内直接安装。

**气泡。** 网关每六小时向包索引查询一次最新版本（`server.update_check`）；当最新版本高于正在运行的版本时，右上角出现一个小气泡 —— `可更新到 v0.14.4`。点击展开详情：当前运行的版本、可用版本、指向 Read the Docs 完整更新日志的链接（跟随界面语言），以及 **立即更新**。

**更新。** **立即更新** 会为该版本已发布的分发执行 `pip install --upgrade`，然后用同一命令行替换进程镜像。PID 保持不变，因此 systemd unit 或容器重启策略并不是网关恢复的原因。面板轮询 `/health`，新版本应答后自动刷新页面；如果安装失败，旧版本继续服务，并显示 pip 给出的原因。

有两种情况会被拒绝，原因显示在气泡里：

- **可编辑安装**（源码目录）—— pip 会用索引上的发行版替换工作树里的包；
- 环境里没有 `pip`，或配置文件里 `server.self_update: false`。

在容器里，安装结果保留到容器被重建为止；重建新镜像才是长期做法。

**更新日志对话框。** 更新之后第一次加载面板时，会打开新版本的更新说明，内容来自打进 wheel 的更新日志文件。**关闭** 只是关掉对话框 —— 下次加载还会出现；**不再提示** 会把该版本记进 `localStorage`，之后不再出现。没有该文件的构建（从未运行过 `scripts/dev/sync_changelog.py` 的源码目录）不会弹出对话框。
## 国际化

控制台支持 English 与中文。语言按钮在侧栏底部，登录卡片上也有一个。每一处界面文案 —— 包括 tooltip、placeholder、aria-label 与 toast —— 都走翻译层；选择保存在 `localStorage`。

模型类型名称是例外，它有自己的开关：面板在所有位置 —— 徽章、警告行、分面、类型单选与模型行 —— 都按 API 的拼法写作 `llm`、`embeddings`、`rerank`、`decisions`，hover 里给出中文。**Settings → Appearance → Model type names** 把两者对调，希望屏幕上的词跟随语言的运维可以切到中文，此时 hover 里给出英文。默认是英文。About 面板里的 **Docs** 链接同样跟随界面语言：中文模式打开 Read the Docs 的 `/zh-cn/latest/`，而不是站根节点的英文跳转。

!!! note "中文翻译更新"
    "provider"的中文译名已由**服务商**更新为**服务方**，更贴合本地惯用表达。
## 数据持久化

指标和请求日志数据持久化到 ROOT 的 `data/` 目录，与配置文件同处 ROOT：

```
~/.local/share/llm-rosetta/
    config.jsonc
    data/
        gateway.db    # SQLite 数据库 — 请求日志 + 指标（WAL 模式）
        keys.db       # 网关 API key
```

Windows 上 `<ROOT>` 为 `%LOCALAPPDATA%\llm-rosetta`，macOS 上为 `~/Library/Application Support/llm-rosetta`；见[路径与 ROOT](paths/)。

### 工作原理

- **请求日志**条目在每次请求时直接写入 `gateway.db`
- **指标计数器**在每次更新后保存到 `gateway.db`
- **启动时**加载持久化数据——指标和日志在重启后恢复
- **WAL 模式**确保写入崩溃安全，同时不阻塞读取

### 数据保留

最多保留 **5,000** 条请求日志。超出上限时，最旧的条目会自动删除。

### 历史数据迁移

首次启动时，如果数据目录中存在旧版的 `request_log.jsonl` 或 `metrics.json` 文件，会自动导入 `gateway.db` 并重命名为 `*.migrated`。
## 从 Docker 访问宿主机服务

当网关在 Docker 容器中运行，且需要访问宿主机上的服务（例如运行在 `localhost:44501` 的另一个 API 代理）时，不能使用 `127.0.0.1` 作为 Base URL——该地址在容器内指向的是容器自身。

应使用仪表盘网络诊断中显示的 **Host IP**。这是 Docker 桥接网络的网关地址（通常为 `172.x.0.1`），由容器的默认路由自动检测。管理面板中的提供方代理 URL 占位符会动态显示检测到的 Host IP，可直接复制使用。

### 防火墙配置（ufw）

如果宿主机运行了 `ufw`，即使容器和宿主机共享桥接网络，Docker 容器的流量默认也会被阻止。需要显式允许 Docker 子网。

推荐的做法是用一条规则放行整个 Docker 私有地址段（`172.16.0.0/12`）。这涵盖了所有 Docker 网络——默认 bridge、compose 创建的网络，以及未来新建的任何网络——无需逐个网络添加规则：

```bash
sudo ufw allow from 172.16.0.0/12 comment 'Docker all subnets'
```

这是安全的，因为 `172.16.0.0/12` 是 [RFC 1918](https://datatracker.ietf.org/doc/html/rfc1918) 私有地址段，不会在公网上路由。只有运行在同一宿主机上的容器才能使用这些地址。

!!! warning "为什么按网络添加规则不可靠"
    Docker 动态分配子网。如果只放行某个特定的 `/16`（如 `172.29.0.0/16`），用 `docker run` 而非 `docker compose` 启动的容器可能会分配到不同的子网（如 `172.17.0.0/16`），从而无法访问宿主机服务。使用 `/12` 规则可以彻底避免这个问题。

如果防火墙阻止了流量，"从提供方获取"和模型测试会显示超时错误。检查网络诊断中的 Host IP 并添加相应的 ufw 规则即可解决。
## 缓存 / 反向代理

管理面板在所有 `/admin/api/*` 响应上设置 `Cache-Control: no-cache, no-store, must-revalidate`。这可以防止激进的反向代理缓存（例如 Caddy 搭配 Souin 插件）返回过期的仪表盘指标或请求日志数据。

模型测试轮询使用 POST 请求而非 GET，以避免被中间代理缓存。
