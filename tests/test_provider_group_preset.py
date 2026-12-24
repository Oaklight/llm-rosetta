"""The vendor ``provider_group:`` preset: parsing, validation and routing."""

from __future__ import annotations

import textwrap

import pytest

from llm_rosetta.api import describe_vendor_manifest
from llm_rosetta.shims._loader import load_providers_from_dir


def _vendor(tmp_path, preset: str | None, leaves: dict[str, str] | None = None):
    vendor = tmp_path / "acme"
    leaves = leaves or {
        "llm/chat_completions": "name: acme--chat_completions\nmodel_type: llm\nformat: chat_completions\n",
        "llm/messages": "name: acme--messages\nmodel_type: llm\nformat: messages\n",
        "embeddings": "name: acme--embeddings\nmodel_type: embeddings\nformat: openai\n",
    }
    for path, body in leaves.items():
        leaf = vendor / path
        leaf.mkdir(parents=True, exist_ok=True)
        (leaf / "provider.yaml").write_text(textwrap.dedent(body))
    (vendor / "provider.yaml").write_text("connection:\n  api_key_env: ACME_KEY\n")
    if preset is not None:
        (vendor / "provider_group.yaml").write_text(textwrap.dedent(preset))
    return vendor


_PRESET = """\
label: Acme
channels:
  chat: acme--chat_completions
  messages: acme--messages
default_channel: chat
typed_faces:
  embeddings: acme--embeddings
model_routes:
  acme-claude-1: messages
"""


def test_the_preset_reaches_every_leaf_manifest(tmp_path):
    _vendor(tmp_path, _PRESET)
    shims = load_providers_from_dir(tmp_path)
    assert shims
    for shim in shims:
        assert shim.manifest is not None
        preset = shim.manifest.provider_group
        assert preset is not None
        assert preset.vendor == "acme"
        assert preset.label == "Acme"
        assert preset.default_channel == "chat"
        assert [(c.id, c.shim) for c in preset.channels] == [
            ("chat", "acme--chat_completions"),
            ("messages", "acme--messages"),
        ]
        assert preset.typed_faces == (("embeddings", "acme--embeddings"),)
        assert preset.channel_for("acme-claude-1") == "messages"
        assert preset.channel_for("acme-other") is None


def test_the_described_manifest_carries_the_preset(tmp_path):
    vendor = _vendor(tmp_path, _PRESET)
    d = describe_vendor_manifest(vendor)
    assert d.provider_group is not None
    assert d.provider_group.label == "Acme"


def test_a_vendor_without_a_preset_has_none(tmp_path):
    vendor = _vendor(tmp_path, None)
    assert describe_vendor_manifest(vendor).provider_group is None


def test_the_default_channel_defaults_to_the_first(tmp_path):
    vendor = _vendor(
        tmp_path,
        "channels:\n  chat: acme--chat_completions\n",
    )
    preset = describe_vendor_manifest(vendor).provider_group
    assert preset is not None
    assert preset.default_channel == "chat"


@pytest.mark.parametrize(
    "block, message",
    [
        ("nope\n", "must be a mapping"),
        ("unknown: 1\n", "may declare"),
        ("channels: {}\n", "at least one channel"),
        (
            "channels:\n  chat: acme--chat_completions\ndefault_channel: nope\n",
            "not one of the declared channels",
        ),
        (
            "channels:\n  chat: acme--chat_completions\nmodel_routes:\n  m: nope\n",
            "undeclared channel",
        ),
        (
            "channels:\n  chat: acme--chat_completions\n"
            "typed_faces:\n  llm: acme--chat_completions\n",
            "not a typed model type",
        ),
    ],
)
def test_a_malformed_preset_is_refused(tmp_path, block, message):
    vendor = _vendor(tmp_path, block)
    with pytest.raises(ValueError, match=message):
        describe_vendor_manifest(vendor)
