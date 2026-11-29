"""``import llm_rosetta`` loads the installed extensions, and the shim layer does not.

The composition root (``llm_rosetta/__init__``) calls ``load_extensions()`` once
the shim layer has imported and registered its ``shims`` kind handler; importing
:mod:`llm_rosetta.shims` itself loads the built-in shims only (#1706).  Each case
runs in a fresh interpreter, because what is under test is import time.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from llm_rosetta.contracts import SURFACE_VERSION

_MANIFEST = textwrap.dedent(f"""\
    id: acme
    name: acme test
    version: 0.1.0
    maturity: experimental
    requires:
      surface: {SURFACE_VERSION}
      ir: 1
    provides:
      shims: [acme--chat_completions]
    """)


def _extension(root: Path, *, manifest: str = _MANIFEST) -> None:
    folder = root / "llm_rosetta_ext" / "acme"
    (folder / "llm" / "chat_completions").mkdir(parents=True)
    (folder / "plugin.yaml").write_text(manifest)
    (folder / "provider.yaml").write_text(
        "connection:\n  base_url: https://example.invalid\n"
    )
    (folder / "llm" / "chat_completions" / "provider.yaml").write_text(
        "name: acme--chat_completions\nmodel_type: llm\nformat: chat_completions\n"
    )


def _run(root: Path, code: str) -> dict:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(root), *sys.path]),
        "LLM_ROSETTA_EXTENSIONS_DIR": str(root / "none"),
    }
    done = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


_REGISTERED = """
    import json, llm_rosetta
    from llm_rosetta.extensions import list_extensions
    print(json.dumps({
        "acme": llm_rosetta.get_shim("acme--chat_completions") is not None,
        "builtin": llm_rosetta.get_shim("openai--chat_completions") is not None,
        "states": {s.id: s.state for s in list_extensions()},
    }))
"""


def test_an_import_with_no_extension_registers_the_built_in_shims(tmp_path):
    answer = _run(tmp_path, _REGISTERED)

    assert answer == {"acme": False, "builtin": True, "states": {}}


def test_an_import_registers_the_shims_of_an_installed_extension(tmp_path):
    _extension(tmp_path)

    answer = _run(tmp_path, _REGISTERED)

    assert answer["acme"] is True
    assert answer["builtin"] is True
    assert answer["states"] == {"acme": "loaded"}


def test_an_import_survives_an_extension_that_cannot_load(tmp_path):
    _extension(tmp_path, manifest="id: acme\n: not a manifest [\n")

    answer = _run(tmp_path, _REGISTERED)

    assert answer["acme"] is False
    assert answer["builtin"] is True
    assert answer["states"] == {"acme": "failed"}


def test_loading_the_built_in_shims_alone_runs_no_extension(tmp_path):
    _extension(tmp_path)

    answer = _run(
        tmp_path,
        """
        import json, sys
        import llm_rosetta.extensions._load as load
        calls = []
        real = load.load_extensions
        load.load_extensions = lambda: calls.append(1) or real()
        sys.modules["llm_rosetta.extensions"].load_extensions = load.load_extensions
        from llm_rosetta.shims._loader import load_builtin_providers
        names = [shim.name for shim in load_builtin_providers()]
        print(json.dumps({"calls": len(calls), "acme": "acme--chat_completions" in names}))
        """,
    )

    assert answer == {"calls": 0, "acme": False}
