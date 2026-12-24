---
title: "连接配置"
---


## 代理配置

可在 `server` 部分设置全局代理，适用于所有提供方（除非逐提供方覆盖）：

```jsonc
{
  "server": {
    "host": "0.0.0.0",
    "port": 8765,
    "proxy": "http://proxy.example.com:8080"
  }
}
```

同时支持 HTTP 和 SOCKS5 代理：

```jsonc
// HTTP 代理
"proxy": "http://proxy.example.com:8080"

// SOCKS5 代理（无认证）
"proxy": "socks5://proxy.example.com:1080"

// SOCKS5 代理（用户名/密码认证）
"proxy": "socks5://username:password@proxy.example.com:1080"
```

CLI `--proxy` 参数会覆盖配置文件中的全局代理设置。
## Unix 域套接字

Gateway 可以监听 Unix 域套接字而非 TCP。适用于共享多用户主机（如 HPC 登录节点），在这些环境中绑定 `127.0.0.1` 仍会暴露服务给所有本地用户：

```jsonc
{
  "server": {
    "socket": "/run/user/1000/rosetta.sock"
  }
}
```

或通过 CLI：

```bash
llm-rosetta-gateway --socket /run/user/$(id -u)/rosetta.sock
```

设置 `socket` 后，`host` 和 `port` 将被忽略。套接字文件：

- 创建时设置为**仅所有者可访问**（`0600`）——主机上的其他用户无法连接
- 关闭时**自动删除**
- 启动时**自动清理残留套接字**（如果上一个实例崩溃）

结合 SSH `LocalForward`，可实现端到端的访问控制。
## 出站连接 { #outbound-connectivity }

网关可以通过隧道发布自己的监听地址。默认关闭；只有顶层 `connectivity` 段选中
提供方时才启用：

```jsonc
{
  "connectivity": {
    "provider": "cloudflare_auth",   // cloudflare_quick | cloudflare_auth | reverse_tunnel
    "fallback": false,
    "options": {
      "token_file": "/run/secrets/cf-tunnel-token",
      "hostname": "llm.example.com"
    }
  }
}
```

`cloudflare_quick` 不需要账号，会打印一个临时的 `trycloudflare.com` URL；
`cloudflare_auth` 使用命名隧道和固定主机名；`reverse_tunnel` 通过网关可访问的入站
地址转发。提供方自己的选项放在 `options` 下，新提供方增加键时无需改 schema。
`serve --connectivity <provider>` 可覆盖文件中的设置。

暴露的监听同时到达管理面板和 API，因此只有满足以下条件才允许：`server.admin_password`
足够强（至少 12 个字符，含大写、小写、数字和符号）、API 要求认证（`open_on_no_keys:
false` 且至少有一个密钥）、监听是 TCP 且端口固定。管理面板可以启动和停止暴露并显示
状态。`llm-rosetta gateway connectivity install-cloudflared` 安装固定版本的
`cloudflared`（[CLI](cli/#connectivity-install-cloudflared)）。
