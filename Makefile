# Makefile for llm-rosetta package

# Variables
PACKAGE_NAME := llm-rosetta
DOCKER_IMAGE := oaklight/llm-rosetta-gateway
DIST_DIR := dist
VERSION := $(shell sed -n 's/^__version__ = "\(.*\)"/\1/p' packages/llm-rosetta/src/llm_rosetta/__init__.py || echo "0.1.0")

# Optional variables
V ?= $(VERSION)
PYPI_MIRROR ?=
REGISTRY_MIRROR ?=

# Default target
all: lint test test-js build

# ──────────────────────────────────────────────
# Linting & Formatting
# ──────────────────────────────────────────────

# Run ruff linter
lint:
	@echo "Running ruff check..."
	ruff check packages/ tests/
	@echo "Running ruff format check..."
	ruff format --check packages/ tests/
	@echo "Lint complete."

# Auto-fix lint issues
lint-fix:
	@echo "Auto-fixing lint issues..."
	ruff check --fix packages/ tests/
	ruff format packages/ tests/
	@echo "Lint fix complete."

# ──────────────────────────────────────────────
# Testing
# ──────────────────────────────────────────────

# Run tests
test:
	@echo "Running tests..."
	pytest tests/ --ignore=tests/integration -v --tb=short
	@echo "Tests completed."

# Run tests with coverage.  Not the default: coverage costs 1.7-5x, and no
# workflow consumes the report.  The measured scope comes from
# pyproject.toml's [tool.coverage.run]; this target only turns it on.
test-cov:
	@echo "Running tests with coverage..."
	pytest tests/ --ignore=tests/integration -v --tb=short --cov --cov-report=term-missing
	@echo "Tests completed."

# Run the admin UI's JavaScript tests.  The picker's tree builder is a pure ES
# module, so node's own test runner covers it; node is not a build dependency,
# so a machine without it skips rather than fails.
test-js:
	@if command -v node >/dev/null 2>&1; then \
		echo "Running JS tests..."; \
		node --test tests/js/*.test.mjs; \
	else \
		echo "WARNING: node not found - skipping JS tests"; \
	fi


# Render the admin panel for every scheme x mode x width, assert the
# render-level contract and save screenshots under theme-matrix-out/.
# Needs Playwright: pip install playwright && python -m playwright install chromium
theme-matrix:
	@echo "Rendering the admin theme matrix..."
	python -m tools.theme_matrix --out theme-matrix-out


# Drive the permission-widening switch and the MCP settings pane against a
# throwaway gateway, then ask the live gateway whether the reload took effect.
# Needs Playwright, as theme-matrix does.
admin-settings-check:
	@echo "Checking the admin widening switch and MCP settings..."
	python -m tools.admin_settings_check --out admin-settings-out


# Drive the extension panel against a throwaway gateway: an extension outside
# the extensions directory, a disable and an enable each surviving a restart,
# and a leftover shim with no installation record.  Needs Playwright.
admin-extension-check:
	@echo "Checking the extension panel: image row, disable, restart, orphan..."
	python -m tools.admin_extension_check --out admin-extension-out


# ──────────────────────────────────────────────
# Shim source drift
# ──────────────────────────────────────────────

# Fail when a shim source repository the account publishes is missing from
# SHIM_SOURCES, or its repository URL has moved.  Needs network; CI runs it
# with a token.
check-shim-catalog:
	@echo "Comparing the shim sources with the published repositories..."
	python scripts/dev/check_shim_catalog.py
	@echo "Shim catalogue check complete."


# ──────────────────────────────────────────────
# Public API compatibility
# ──────────────────────────────────────────────

# Compare the public surface (__all__ names and signatures) against the latest
# stable vX.Y.Z tag.  A removed name or parameter must keep a deprecated alias,
# or be recorded in scripts/dev/public_api_allowlist.json.
check-public-api:
	@echo "Comparing public API with the latest stable release..."
	python scripts/dev/public_api_diff.py
	@echo "Public API check complete."


# Run conversion pipeline benchmarks
BENCH_ROUNDS ?= 5
bench:
	@echo "Running pipeline benchmarks..."
	python scripts/bench_pipeline.py --rounds $(BENCH_ROUNDS)
	@echo ""

# Run integration tests (requires API keys; uses proxychains if available)
test-integration:
	@echo "Running integration tests..."
	@if command -v proxychains >/dev/null 2>&1; then \
		echo "(using proxychains)"; \
		proxychains -q pytest tests/integration/ -v --tb=short; \
	else \
		pytest tests/integration/ -v --tb=short; \
	fi
	@echo "Integration tests completed."

# Run gateway integration tests (all SDKs × all models via llm_api_simple_tests)
test-gateway:
	@echo "Running gateway integration tests..."
	@./scripts/run_gateway_integration.sh
	@echo "Gateway integration tests completed."

# ──────────────────────────────────────────────
# Package targets
# ──────────────────────────────────────────────

# Build the Python package
build-package: clean-package
	@echo "Building $(PACKAGE_NAME) and llm-rosetta-gateway packages..."
	python -m build packages/llm-rosetta --outdir $(DIST_DIR)
	python -m build packages/llm-rosetta-gateway --outdir $(DIST_DIR)
	@echo "Build complete. Distribution files are in $(DIST_DIR)/"

# Build wheel with dev version stamp (x.y.z.devN+gHASH)
build-wheel: clean-package
	@set -e; \
	ORIG_VER=$(VERSION); \
	COMMIT=$$(git rev-parse --short HEAD); \
	DEV_VER=$$(printf '%s' "$$ORIG_VER" | grep -q '\.dev[0-9]' && printf '%s+g%s' "$$ORIG_VER" "$$COMMIT" || printf '%s.dev0+g%s' "$$ORIG_VER" "$$COMMIT"); \
	CORE_INIT=packages/llm-rosetta/src/llm_rosetta/__init__.py; \
	GW_INIT=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/__init__.py; \
	ADMIN_BACKUP=$$(mktemp -d); \
	cp "$$CORE_INIT" "$$CORE_INIT.bak"; cp "$$GW_INIT" "$$GW_INIT.bak"; \
	trap 'mv "$$CORE_INIT.bak" "$$CORE_INIT"; mv "$$GW_INIT.bak" "$$GW_INIT"; python scripts/dev/minify_admin.py --restore-from "$$ADMIN_BACKUP" >/dev/null; rm -rf "$$ADMIN_BACKUP"' EXIT; \
	sed 's/^__version__ = ".*"/__version__ = "'"$$DEV_VER"'"/' "$$CORE_INIT.bak" > "$$CORE_INIT"; \
	sed 's/^__version__ = ".*"/__version__ = "'"$$DEV_VER"'"/' "$$GW_INIT.bak" > "$$GW_INIT"; \
	python scripts/dev/minify_admin.py --backup-to "$$ADMIN_BACKUP"; \
	echo "Building wheels $$DEV_VER..."; \
	python -m build --wheel -q packages/llm-rosetta --outdir dist; \
	python -m build --wheel -q packages/llm-rosetta-gateway --outdir dist; \
	echo "Built: $$(ls dist/*.whl)"

# Push the package to PyPI
push-package:
	@echo "Pushing $(PACKAGE_NAME) to PyPI..."
	twine upload $(DIST_DIR)/*
	@echo "Package pushed to PyPI."

# Clean up build and distribution files
clean-package:
	@echo "Cleaning up build and distribution files..."
	rm -rf $(DIST_DIR) *.egg-info build/
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	@echo "Cleanup complete."

# Aliases
build: build-package
push: push-package
clean: clean-package

# ──────────────────────────────────────────────
# Nuitka binary builds
# ──────────────────────────────────────────────

# Detect platform
UNAME_S := $(shell uname -s 2>/dev/null || echo Windows)
UNAME_M := $(shell uname -m 2>/dev/null || echo x86_64)
ifeq ($(UNAME_S),Linux)
  BINARY_OS := linux
else ifeq ($(UNAME_S),Darwin)
  BINARY_OS := macos
else
  BINARY_OS := windows
endif
ifeq ($(UNAME_M),aarch64)
  BINARY_ARCH := arm64
else ifeq ($(UNAME_M),arm64)
  BINARY_ARCH := arm64
else
  BINARY_ARCH := x86_64
endif

BINARY_NAME = llm-rosetta-gateway-$(VERSION)-$(BINARY_OS)-$(BINARY_ARCH)
BINARY_NAME_MUSL = llm-rosetta-gateway-$(VERSION)-linux-$(BINARY_ARCH)-musl
BINARY_DIR := build
NUITKA_ENTRY := _nuitka_entry.py
NUITKA_JOBS := $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)
NUITKA_EXTRA_FLAGS ?=

# Modules excluded from binary — validated against packages/*/src imports.
# Do NOT add concurrent (asyncio imports it) or multiprocessing (Nuitka
# plugin conflict).
NUITKA_NOFOLLOW := \
	pytest setuptools pip _pytest \
	tkinter unittest pydoc doctest test \
	distutils ensurepip idlelib lib2to3 \
	turtle turtledemo xmlrpc curses

NUITKA_NOFOLLOW_FLAGS := $(foreach m,$(NUITKA_NOFOLLOW),--nofollow-import-to=$m)

# C accelerators the standard library imports inside ``try/except ImportError``.
# Nuitka does not follow such an import, so a binary without these flags runs the
# pure-Python ``json`` (``json.decoder.c_scanstring is None``): measured on the
# 0.14.3 production binary, JSON parse and dump held ~35% of the GIL time.
NUITKA_ACCELERATORS := --include-module=_json --include-module=_bisect

NUITKA_FLAGS = \
	--standalone \
	--onefile \
	--jobs=$(NUITKA_JOBS) \
	--output-dir=$(BINARY_DIR) \
	--lto=yes \
	--python-flag=no_docstrings \
	--python-flag=-O \
	--python-flag=no_warnings \
	--no-deployment-flag=self-execution \
	--include-package=llm_rosetta \
	--include-package=llm_rosetta_gateway \
	$(NUITKA_ACCELERATORS) \
	--include-data-files=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/admin.html=llm_rosetta_gateway/admin/admin.html \
	--include-data-dir=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/css=llm_rosetta_gateway/admin/css \
	--include-data-dir=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js=llm_rosetta_gateway/admin/js \
	--include-data-dir=packages/llm-rosetta/src/llm_rosetta/shims/builtin=llm_rosetta/shims/builtin \
	--include-data-dir=packages/llm-rosetta/src/llm_rosetta/authoring/_ext_template=llm_rosetta/authoring/_ext_template \
	--include-data-dir=packages/llm-rosetta/src/llm_rosetta/authoring/_shim_template=llm_rosetta/authoring/_shim_template \
	--include-data-files=packages/llm-rosetta/src/llm_rosetta/shims/_loader/provider.schema.json=llm_rosetta/shims/_loader/provider.schema.json \
	--include-data-files=packages/llm-rosetta/src/llm_rosetta/contracts/extension_manifest.schema.json=llm_rosetta/contracts/extension_manifest.schema.json \
	$(NUITKA_NOFOLLOW_FLAGS) \
	--assume-yes-for-downloads \
	$(NUITKA_EXTRA_FLAGS)

# Build native binary (glibc on Linux, system libc on macOS, MSVC on Windows)
build-binary:
	@echo "Building native binary: $(BINARY_NAME)..."
	@printf 'from llm_rosetta_gateway import main\nraise SystemExit(main())\n' > $(NUITKA_ENTRY)
	python -m nuitka $(NUITKA_FLAGS) \
		--output-filename=$(BINARY_NAME)$(if $(filter windows,$(BINARY_OS)),.exe,) \
		$(NUITKA_ENTRY); \
	ret=$$?; rm -f $(NUITKA_ENTRY); exit $$ret
	@ls -lh $(BINARY_DIR)/$(BINARY_NAME)*
	@echo "Binary build complete."

# Build musl-linked binary via Alpine Docker container (Linux only)
#
# Nuitka is pinned here: 4.4 stops the Alpine build before it compiles anything,
# "FATAL: Error, 'ldd' failed with exit code 127 for .../lib-dynload/_asyncio.cpython-312-x86_64-linux-musl.so"
# (found on 2026-11-26 with the unpinned install).  4.2.1 is the release the last
# green CI run of this target used (2026-09-05, v0.12.0), and it built the
# binary of 2026-11-26 that passed the frozen-build checks.  Move the pin only
# with a musl build that finishes and runs.
build-binary-musl:
	@echo "Building musl binary: $(BINARY_NAME_MUSL)..."
	@mkdir -p $(BINARY_DIR)
	docker run --rm \
		-v $(CURDIR):/workspace:ro \
		-v $(CURDIR)/$(BINARY_DIR):/output \
		$(REGISTRY_MIRROR:%=%/)python:3.12-alpine \
		/bin/sh -c '\
			mkdir -p /tmp/build && tar -cf - -C /workspace --exclude=.git --exclude=__pycache__ . | tar -xf - -C /tmp/build && cd /tmp/build && \
			apk add --no-cache gcc musl-dev python3-dev git >/dev/null && \
			pip install --break-system-packages patchelf -q && \
			pip install --break-system-packages -e packages/llm-rosetta -e packages/llm-rosetta-gateway -q && \
			pip install --break-system-packages "nuitka[onefile]==4.2.1" ordered-set -q && \
			printf "from llm_rosetta_gateway import main\nraise SystemExit(main())\n" > /tmp/_entry.py && \
			python -m nuitka \
				--standalone --onefile \
				--jobs=$$(nproc) \
				--output-dir=/output \
				--output-filename=$(BINARY_NAME_MUSL) \
				--lto=yes \
				--python-flag=no_docstrings \
				--python-flag=-O \
				--python-flag=no_warnings \
				--no-deployment-flag=self-execution \
				--include-package=llm_rosetta \
				--include-package=llm_rosetta_gateway \
				$(NUITKA_ACCELERATORS) \
				--include-data-files=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/admin.html=llm_rosetta_gateway/admin/admin.html \
				--include-data-dir=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/css=llm_rosetta_gateway/admin/css \
				--include-data-dir=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js=llm_rosetta_gateway/admin/js \
				--include-data-dir=packages/llm-rosetta/src/llm_rosetta/shims/builtin=llm_rosetta/shims/builtin \
				--include-data-dir=packages/llm-rosetta/src/llm_rosetta/authoring/_ext_template=llm_rosetta/authoring/_ext_template \
				--include-data-dir=packages/llm-rosetta/src/llm_rosetta/authoring/_shim_template=llm_rosetta/authoring/_shim_template \
				--include-data-files=packages/llm-rosetta/src/llm_rosetta/shims/_loader/provider.schema.json=llm_rosetta/shims/_loader/provider.schema.json \
				--include-data-files=packages/llm-rosetta/src/llm_rosetta/contracts/extension_manifest.schema.json=llm_rosetta/contracts/extension_manifest.schema.json \
				$(NUITKA_NOFOLLOW_FLAGS) \
				--assume-yes-for-downloads \
				$(NUITKA_EXTRA_FLAGS) \
				/tmp/_entry.py && \
			rm -rf /output/_entry.* '
	@ls -lh $(BINARY_DIR)/$(BINARY_NAME_MUSL)
	@echo "Musl binary build complete."

clean-binary:
	@echo "Cleaning binary build artifacts..."
	rm -rf $(BINARY_DIR)/_nuitka_entry.* $(BINARY_DIR)/_entry.* $(NUITKA_ENTRY)
	@echo "Clean complete. Binaries in $(BINARY_DIR)/ preserved."

clean-binary-all:
	@echo "Cleaning all binary artifacts..."
	rm -rf $(BINARY_DIR)
	rm -f $(NUITKA_ENTRY)
	@echo "Clean complete."

# ──────────────────────────────────────────────
# Docker
# ──────────────────────────────────────────────

# Build Alpine Docker image with musl binary
build-docker-alpine:
	@BINARY=$(BINARY_DIR)/$(BINARY_NAME_MUSL); \
	if [ ! -f "$$BINARY" ]; then \
		echo "::error::Musl binary not found: $$BINARY"; \
		echo "Run 'make build-binary-musl' first."; \
		exit 1; \
	fi; \
	echo "Building Alpine Docker image $(DOCKER_IMAGE):$(V)-alpine..."; \
	docker build -f docker/Dockerfile.binary \
		--build-arg BASE_IMAGE=$(REGISTRY_MIRROR:%=%/)alpine \
		--build-arg BINARY=$$BINARY \
		-t $(DOCKER_IMAGE):$(V)-alpine \
		-t $(DOCKER_IMAGE):$(V) \
		-t $(DOCKER_IMAGE):latest \
		-t $(DOCKER_IMAGE):latest-binary .
	@echo "Alpine Docker image built successfully."

# Build glibc Docker image with native binary
build-docker-glibc:
	@BINARY=$(BINARY_DIR)/$(BINARY_NAME); \
	if [ ! -f "$$BINARY" ]; then \
		echo "::error::Native binary not found: $$BINARY"; \
		echo "Run 'make build-binary' first."; \
		exit 1; \
	fi; \
	echo "Building glibc Docker image $(DOCKER_IMAGE):$(V)-glibc..."; \
	docker build -f docker/Dockerfile.binary \
		--build-arg BASE_IMAGE=$(REGISTRY_MIRROR:%=%/)busybox:glibc \
		--build-arg BINARY=$$BINARY \
		-t $(DOCKER_IMAGE):$(V)-glibc .
	@echo "Glibc Docker image built successfully."

# Build Python-based Docker image (existing, with pip install)
build-docker-python:
	@echo "Building Python Docker image $(DOCKER_IMAGE):$(V)-python..."
	@BUILD_ARGS=""; \
	if [ -n "$(REGISTRY_MIRROR)" ]; then \
		echo "Using registry mirror: $(REGISTRY_MIRROR)"; \
		BUILD_ARGS="$$BUILD_ARGS --build-arg REGISTRY_MIRROR=$(REGISTRY_MIRROR)"; \
	fi; \
	LOCAL_WHEEL=""; \
	if [ -d "dist" ] && [ -n "$$(ls -A dist/*$(V)*.whl 2>/dev/null)" ]; then \
		LOCAL_WHEEL=$$(ls dist/*$(V)*.whl | head -n 1 | xargs basename); \
		echo "Found local wheel: $$LOCAL_WHEEL"; \
		BUILD_ARGS="$$BUILD_ARGS --build-arg LOCAL_WHEEL=$$LOCAL_WHEEL"; \
	elif echo "$(V)" | grep -qE '^[0-9]+\.[0-9]+'; then \
		echo "Using version from PyPI: $(V)"; \
		BUILD_ARGS="$$BUILD_ARGS --build-arg PACKAGE_VERSION=$(V)"; \
	elif [ -d "dist" ] && [ -n "$$(ls -A dist/*.whl 2>/dev/null)" ]; then \
		LOCAL_WHEEL=$$(ls dist/*.whl | head -n 1 | xargs basename); \
		echo "Non-version tag '$(V)', using local wheel: $$LOCAL_WHEEL"; \
		BUILD_ARGS="$$BUILD_ARGS --build-arg LOCAL_WHEEL=$$LOCAL_WHEEL"; \
	else \
		echo "No local wheel found, will install latest from PyPI"; \
	fi; \
	if [ -n "$(PYPI_MIRROR)" ]; then \
		echo "Using PyPI mirror: $(PYPI_MIRROR)"; \
		BUILD_ARGS="$$BUILD_ARGS --build-arg PYPI_MIRROR=$(PYPI_MIRROR)"; \
	fi; \
	cd docker && docker build -f Dockerfile $$BUILD_ARGS -t $(DOCKER_IMAGE):$(V)-python -t $(DOCKER_IMAGE):latest-python ..
	@echo "Python Docker image built successfully."

# Legacy alias
build-docker: build-docker-python

push-docker:
	@echo "Pushing Docker images..."
	@for tag in $(V)-alpine $(V) latest latest-binary $(V)-glibc $(V)-python latest-python; do \
		if docker image inspect $(DOCKER_IMAGE):$$tag >/dev/null 2>&1; then \
			echo "  Pushing $(DOCKER_IMAGE):$$tag"; \
			docker push $(DOCKER_IMAGE):$$tag; \
		fi; \
	done
	@echo "Docker images pushed successfully."

clean-docker:
	@echo "Cleaning Docker images..."
	@for tag in $(V)-alpine $(V) latest latest-binary $(V)-glibc $(V)-python latest-python; do \
		docker rmi $(DOCKER_IMAGE):$$tag 2>/dev/null || true; \
	done

# ──────────────────────────────────────────────
# Dev-test deployment
# ──────────────────────────────────────────────

SSH_TARGET ?=
DEVTEST_STACK ?= /dockervol/dockge/stacks/llm-rosetta-devtest
DEVTEST_CONTAINER ?= llm-rosetta-devtest-llm-rosetta-gateway-devtest-1

deploy-dev: build-wheel
ifndef SSH_TARGET
	$(error SSH_TARGET is required. Usage: make deploy-dev SSH_TARGET=cloud.usa2)
endif
	@set -e; \
	WHEEL=$$(ls dist/*.whl | head -1 | xargs basename); \
	echo "==> Building Docker image from $$WHEEL..."; \
	docker build -f docker/Dockerfile --build-arg LOCAL_WHEEL=$$WHEEL -t $(DOCKER_IMAGE):dev-test -q .; \
	echo "==> Deploying to $(SSH_TARGET) via zstd..."; \
	docker save $(DOCKER_IMAGE):dev-test | zstd -3 | ssh $(SSH_TARGET) \
		'zstd -d | docker load && \
		 cd $(DEVTEST_STACK) && \
		 docker compose up -d --force-recreate && \
		 for i in 1 2 3 4 5 6 7 8 9 10; do \
		   curl -sS http://127.0.0.1:54982/health && break; \
		   echo "  waiting for gateway ($$i/10)..."; sleep 3; \
		 done && echo && \
		 docker exec $(DEVTEST_CONTAINER) python -c "import llm_rosetta; print(llm_rosetta.__version__)"'; \
	echo "==> Dev-test deployed successfully."

# Help target
help:
	@echo "Available targets:"
	@echo ""
	@echo "Development:"
	@echo "  lint           - Run ruff linter and format check"
	@echo "  lint-fix       - Auto-fix lint and formatting issues"
	@echo "  test               - Run unit tests with pytest"
	@echo "  test-cov           - Run unit tests with coverage (opt-in)"
	@echo "  test-integration   - Run integration tests via proxychains"
	@echo "  test-gateway       - Run gateway integration tests (all SDKs × all models)"
	@echo ""
	@echo "Package:"
	@echo "  build-package  - Build the Python package"
	@echo "  build-wheel    - Build wheel with dev version stamp (+gHASH)"
	@echo "  push-package   - Push the package to PyPI"
	@echo "  clean-package  - Clean up build and distribution files"
	@echo ""
	@echo "Binary:"
	@echo "  build-binary       - Build native Nuitka binary for current platform"
	@echo "  build-binary-musl  - Build musl-linked binary via Alpine Docker"
	@echo "  clean-binary       - Clean build artifacts (keep binaries)"
	@echo "  clean-binary-all   - Clean all binary artifacts"
	@echo ""
	@echo "Docker:"
	@echo "  build-docker-alpine  - Build Alpine Docker image (musl binary)"
	@echo "  build-docker-glibc   - Build glibc Docker image (native binary)"
	@echo "  build-docker-python  - Build Python Docker image (pip install)"
	@echo "  build-docker         - Alias for build-docker-python"
	@echo "  push-docker          - Push all Docker images"
	@echo "  clean-docker         - Clean Docker images"
	@echo ""
	@echo "Aliases:"
	@echo "  build          - Alias for build-package"
	@echo "  push           - Alias for push-package"
	@echo "  clean          - Alias for clean-package"
	@echo ""
	@echo "Composite targets:"
	@echo "  all            - Run lint, test, and build (default)"
	@echo ""
	@echo "Usage examples:"
	@echo "  make build-docker                  # build from local wheel or PyPI, tag=VERSION"
	@echo "  make build-docker V=0.5.0          # install 0.5.0 from PyPI, tag=0.5.0"
	@echo "  make build-docker V=dev-test       # use local wheel in dist/, tag=dev-test"
	@echo "  make build-docker PYPI_MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"
	@echo "  make build-docker REGISTRY_MIRROR=docker.1ms.run"
	@echo ""
	@echo "Variables:"
	@echo "  V=<version|tag>          - Docker image tag (default: auto-detected from __init__.py)"
	@echo "                             Semver values also set the PyPI install version"
	@echo "                             Non-semver values (e.g. dev-test) use local wheel in dist/"
	@echo "  PYPI_MIRROR=<url>        - PyPI mirror URL"
	@echo "  REGISTRY_MIRROR=<host>   - Docker registry mirror"
	@echo ""
	@echo "Deployment:"
	@echo "  deploy-dev     - Build dev image and deploy to remote dev-test gateway"
	@echo ""
	@echo "  SSH_TARGET=<host>        - SSH target for deploy-dev (required)"
	@echo "  DEVTEST_STACK=<path>     - Remote compose stack path (default: /dockervol/dockge/stacks/llm-rosetta-devtest)"
	@echo ""
	@echo "Usage examples:"
	@echo "  make deploy-dev SSH_TARGET=cloud.usa2"
	@echo ""
	@echo "Detected version: $(VERSION)"

.PHONY: all lint bench lint-fix test test-cov test-js theme-matrix test-integration test-gateway check-shim-catalog check-public-api build-package build-wheel push-package clean-package build push clean build-binary build-binary-musl clean-binary clean-binary-all build-docker-alpine build-docker-glibc build-docker-python build-docker push-docker clean-docker deploy-dev help
