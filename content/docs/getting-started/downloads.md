---
title: "Downloads and releases"
---

## Stable releases

| Distribution | Latest version | Install or download |
| --- | --- | --- |
| Python library | [![version](https://img.shields.io/pypi/v/llm-rosetta?label=version&color=087d59&style=flat&labelColor=374151)](https://pypi.org/project/llm-rosetta/) | `pip install llm-rosetta` · [PyPI](https://pypi.org/project/llm-rosetta/) |
| Gateway Python package | [![version](https://img.shields.io/pypi/v/llm-rosetta-gateway?label=version&color=087d59&style=flat&labelColor=374151)](https://pypi.org/project/llm-rosetta-gateway/) | `pip install llm-rosetta-gateway` · [PyPI](https://pypi.org/project/llm-rosetta-gateway/) |
| Standalone binaries | [![release](https://img.shields.io/github/v/release/Oaklight/llm-rosetta?label=release&color=087d59&style=flat&labelColor=374151)](https://github.com/Oaklight/llm-rosetta/releases/latest) | [GitHub latest release](https://github.com/Oaklight/llm-rosetta/releases/latest) |
| Container image (default) | [![latest](https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?sort=semver&filter=*.*.*&label=latest&color=087d59&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags) | `docker pull oaklight/llm-rosetta-gateway:latest` |
| Container image (Python base) | [![python](https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?sort=semver&filter=*.*.*-python&label=python&color=087d59&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=python) | `docker pull oaklight/llm-rosetta-gateway:latest-python` |
| Container image (binary) | [![binary](https://img.shields.io/docker/v/oaklight/llm-rosetta-gateway?sort=semver&filter=*.*.*-alpine&label=binary&color=087d59&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=latest-binary) | `docker pull oaklight/llm-rosetta-gateway:latest-binary` |
| Community extensions | [![release](https://img.shields.io/github/v/release/Oaklight/llm-rosetta-ext-contrib?label=release&color=087d59&style=flat&labelColor=374151)](https://github.com/Oaklight/llm-rosetta-ext-contrib/releases) | [ext-contrib releases](https://github.com/Oaklight/llm-rosetta-ext-contrib/releases) |
| Institutional extensions | [![release](https://img.shields.io/github/v/release/Oaklight/llm-rosetta-ext-argonne?label=release&color=087d59&style=flat&labelColor=374151)](https://github.com/Oaklight/llm-rosetta-ext-argonne/releases) | [ext-argonne releases](https://github.com/Oaklight/llm-rosetta-ext-argonne/releases) |

[Installation guide](installation/) · [All releases](https://github.com/Oaklight/llm-rosetta/releases) · [Changelog](../changelog/)

Institutional extensions require access to the corresponding services. For standalone binaries, select the release asset matching your operating system and architecture.

## Preview releases

Preview builds come from the test-release workflow. They are not stable releases and may change without notice. Standalone binaries are not published for preview builds.

| Distribution | Latest preview | Install |
| --- | --- | --- |
| Python library (TestPyPI) | [![preview](https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Ftest.pypi.org%2Frss%2Fproject%2Fllm-rosetta%2Freleases.xml&query=%2F%2Fitem%5B1%5D%2Ftitle&label=preview&color=64748b&style=flat&labelColor=374151)](https://test.pypi.org/project/llm-rosetta/) | `pip install --pre --extra-index-url https://test.pypi.org/simple/ llm-rosetta` |
| Gateway package (TestPyPI) | [![preview](https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Ftest.pypi.org%2Frss%2Fproject%2Fllm-rosetta-gateway%2Freleases.xml&query=%2F%2Fitem%5B1%5D%2Ftitle&label=preview&color=64748b&style=flat&labelColor=374151)](https://test.pypi.org/project/llm-rosetta-gateway/) | `pip install --pre --extra-index-url https://test.pypi.org/simple/ llm-rosetta-gateway` |
| Container image | [![dev](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhub.docker.com%2Fv2%2Frepositories%2Foaklight%2Fllm-rosetta-gateway%2Ftags%3Fname%3D-dev%26ordering%3Dlast_updated&query=%24.results%5B0%5D.name&label=dev&color=64748b&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=dev) | `docker pull oaklight/llm-rosetta-gateway:dev` |
| Container image (Python base) | [![dev-python](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhub.docker.com%2Fv2%2Frepositories%2Foaklight%2Fllm-rosetta-gateway%2Ftags%3Fname%3D-dev-python%26ordering%3Dlast_updated&query=%24.results%5B0%5D.name&label=dev-python&color=64748b&style=flat&labelColor=374151)](https://hub.docker.com/r/oaklight/llm-rosetta-gateway/tags?name=dev-python) | `docker pull oaklight/llm-rosetta-gateway:<version>-dev-python` |

Version badges are fetched from the distribution channels and may be cached.

The `dev` image tags and the `<version>-dev` tags point to the same build as the version shown.
