"""Cost of the admin's extension listing (SYNTHETIC manifests: N copies of one real shape).

usage: bench_extlist.py [--n 20] [--reps 200]
Builds ``<tmp>/llm_rosetta_ext/<id>/plugin.yaml`` N times and times
``installed_extensions()`` and the gateway's ``extension_listing()``.
"""

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--reps", type=int, default=200)
a = ap.parse_args()

MANIFEST = """\
id: {id}
name: Synthetic extension {id}
version: 0.6.2
maturity: experimental
tags: ["tier:subscription", "auth:cli"]
homepage: https://example.invalid/{id}
requires:
  surface: 1
  ir: 1
provides:
  shims: ["{id}--messages"]
  transports: ["{id}_cli"]
  commands:
    init:
      en: "Add the provider to the gateway config"
    login:
      en: "Sign in through the gateway"
external:
  - name: {id}
    check: ["{id}", "--version"]
    minimum: "2.1.299"
    install_hint: "npm install -g @example/{id}"
    install:
      npm: "@example/{id}"
      version: "2.1.299"
platforms: ["linux", "darwin"]
summary:
  en: "A synthetic extension used to time the listing."
  zh: "用于测量扩展列表耗时的合成扩展。"
"""

root = Path(tempfile.mkdtemp(prefix="extlist-"))
os.environ["LLM_ROSETTA_EXTENSIONS_DIR"] = str(root)
for i in range(a.n):
    ext = f"ext{i:02d}"
    d = root / "llm_rosetta_ext" / ext
    d.mkdir(parents=True)
    manifest = d / "plugin.yaml"
    manifest.write_text(MANIFEST.format(id=ext), encoding="utf-8")
    past = (
        time.time() - 3600
    )  # an installed extension is older than the cache's settle window
    os.utime(manifest, (past, past))

from llm_rosetta.api import installed_extensions  # noqa: E402
from llm_rosetta_gateway.shims.extension_view import extension_listing  # noqa: E402


def timed(fn):
    fn()
    ts = []
    for _ in range(a.reps):
        t = time.process_time()
        fn()
        ts.append((time.process_time() - t) * 1e3)
    return {
        "median_ms": round(statistics.median(ts), 3),
        "min": round(min(ts), 3),
        "max": round(max(ts), 3),
    }


print(
    json.dumps(
        {
            "n": a.n,
            "installed_extensions": timed(installed_extensions),
            "extension_listing": timed(extension_listing),
            "count": len(installed_extensions()),
        }
    )
)
