---
title: "下载与发布"
---

## 稳定版

| 分发形式 | 最新版本 | 安装或下载 |
| --- | --- | --- |
| Python 库 | [![version](https://img.shields.io/pypi/v/llm-rosetta?label=version&color=087d59&style=flat&labelColor=374151)](https://pypi.org/project/llm-rosetta/) | `pip install llm-rosetta` · [PyPI](https://pypi.org/project/llm-rosetta/) |
| 网关 Python 包 | [![version](https://img.shields.io/pypi/v/llm-rosetta-gateway?label=version&color=087d59&style=flat&labelColor=374151)](https://pypi.org/project/llm-rosetta-gateway/) | `pip install llm-rosetta-gateway` · [PyPI](https://pypi.org/project/llm-rosetta-gateway/) |
| 独立二进制 | [![release](https://img.shields.io/github/v/release/Oaklight/llm-rosetta?label=release&color=087d59&style=flat&labelColor=374151)](https://github.com/Oaklight/llm-rosetta/releases/latest) | [GitHub 最新发布](https://github.com/Oaklight/llm-rosetta/releases/latest) |
| 容器镜像（默认） | [![latest](https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?sort=semver&filter=*.*.*&label=latest&color=087d59&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags) | `docker pull oaklight/llm-rosetta-gateway:latest` |
| 容器镜像（Python 基础镜像） | [![python](https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?sort=semver&filter=*.*.*-python&label=python&color=087d59&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=python) | `docker pull oaklight/llm-rosetta-gateway:latest-python` |
| 容器镜像（二进制） | [![binary](https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?sort=semver&filter=*.*.*-alpine&label=binary&color=087d59&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=latest-binary) | `docker pull oaklight/llm-rosetta-gateway:latest-binary` |
| 社区扩展 | [![release](https://img.shields.io/github/v/release/Oaklight/llm-rosetta-ext-contrib?label=release&color=087d59&style=flat&labelColor=374151)](https://github.com/Oaklight/llm-rosetta-ext-contrib/releases) | [ext-contrib releases](https://github.com/Oaklight/llm-rosetta-ext-contrib/releases) |
| 机构扩展 | [![release](https://img.shields.io/github/v/release/Oaklight/llm-rosetta-ext-argonne?label=release&color=087d59&style=flat&labelColor=374151)](https://github.com/Oaklight/llm-rosetta-ext-argonne/releases) | [ext-argonne releases](https://github.com/Oaklight/llm-rosetta-ext-argonne/releases) |

[安装指南](installation/) · [全部发布](https://github.com/Oaklight/llm-rosetta/releases) · [更新日志](../changelog/)

机构扩展需要访问相应服务。独立二进制请选择与操作系统和架构匹配的发布附件。

## 预览版

预览版由 test-release 工作流构建。它们不是稳定版，可能随时变化。预览版不提供独立二进制。

| 分发形式 | 最新预览 | 安装 |
| --- | --- | --- |
| Python 库（TestPyPI） | [![preview](https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Ftest.pypi.org%2Frss%2Fproject%2Fllm-rosetta%2Freleases.xml&query=%2F%2Fitem%5B1%5D%2Ftitle&label=preview&color=64748b&style=flat&labelColor=374151)](https://test.pypi.org/project/llm-rosetta/) | `pip install --pre --extra-index-url https://test.pypi.org/simple/ llm-rosetta` |
| 网关包（TestPyPI） | [![preview](https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Ftest.pypi.org%2Frss%2Fproject%2Fllm-rosetta-gateway%2Freleases.xml&query=%2F%2Fitem%5B1%5D%2Ftitle&label=preview&color=64748b&style=flat&labelColor=374151)](https://test.pypi.org/project/llm-rosetta-gateway/) | `pip install --pre --extra-index-url https://test.pypi.org/simple/ llm-rosetta-gateway` |
| 容器镜像 | [![dev](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhub.docker.com%2Fv2%2Frepositories%2Foaklight%2Fllm-rosetta-gateway%2Ftags%3Fname%3D-dev%26ordering%3Dlast_updated&query=%24.results%5B0%5D.name&label=dev&color=64748b&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=dev) | `docker pull oaklight/llm-rosetta-gateway:dev` |
| 容器镜像（Python 基础镜像） | [![dev-python](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhub.docker.com%2Fv2%2Frepositories%2Foaklight%2Fllm-rosetta-gateway%2Ftags%3Fname%3D-dev-python%26ordering%3Dlast_updated&query=%24.results%5B0%5D.name&label=dev-python&color=64748b&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=dev-python) | `docker pull oaklight/llm-rosetta-gateway:<version>-dev-python` |

版本徽章从各分发渠道动态获取，可能存在缓存。

`dev` 镜像标签与 `<version>-dev` 标签指向上述版本对应的同一构建。
