"""The contract re-export of the vendored YAML reader.

Extensions may not import a private core module, so ``contracts.yaml`` is the
one place a migration command reads a legacy config from.  These tests pin
that it reads the shapes the old servers wrote and refuses nothing common.
"""

from __future__ import annotations

from llm_rosetta.contracts.yaml import load, load_all


def test_load_reads_a_flat_legacy_config() -> None:
    document = load(
        """
        # comments are ignored
        config_version: '3'
        user: 'alice'
        host: 0.0.0.0
        port: 44497
        verbose: true
        resolve_overrides: {}
        """
    )

    assert document == {
        "config_version": "3",
        "user": "alice",
        "host": "0.0.0.0",
        "port": 44497,
        "verbose": True,
        "resolve_overrides": {},
    }


def test_load_reads_a_sequence_of_mappings() -> None:
    document = load(
        """
        api_keys:
          - key: k-1
            weight: 2.0
            name: primary
          - key: k-2
        """
    )

    assert document["api_keys"] == [
        {"key": "k-1", "weight": 2.0, "name": "primary"},
        {"key": "k-2"},
    ]


def test_load_all_reads_every_document() -> None:
    assert list(load_all("a: 1\n---\nb: 2\n")) == [{"a": 1}, {"b": 2}]
