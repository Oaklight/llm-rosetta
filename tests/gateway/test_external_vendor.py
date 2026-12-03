"""``external_vendor()``: one lookup for both externalized-vendor tables.

``retired_names.MOVED_VENDORS`` (core, vendors removed from core in 0.14) and
``catalog.STANDALONE_VENDORS`` (gateway, vendors that were always external)
stay separate data with their own historical meaning; this is the one place
that reads both and answers in the same shape, so every consumer applies one
runtime policy regardless of which table a vendor is listed in.
"""

from __future__ import annotations

from llm_rosetta.api import retired_names

from llm_rosetta_gateway.shims.catalog import (
    STANDALONE_VENDORS,
    ExternalVendorRef,
    external_vendor,
    external_vendor_for_probe,
    get_standalone,
)


def test_a_moved_vendor_carries_the_release_it_left_core_in():
    ref = external_vendor("volcengine--chat_completions")
    assert ref == ExternalVendorRef(
        vendor="volcengine",
        source="contrib",
        install_selector="contrib:volcengine",
        moved_in="0.14",
    )


def test_a_bare_moved_vendor_name_resolves_too():
    ref = external_vendor("xai")
    assert ref is not None
    assert (ref.vendor, ref.source, ref.moved_in) == ("xai", "contrib", "0.14")
    assert ref.install_selector == "contrib:xai"


def test_a_standalone_vendor_carries_no_moved_in():
    ref = external_vendor("alcf_metis--chat_completions")
    assert ref == ExternalVendorRef(
        vendor="alcf",
        source="argonne",
        install_selector="argonne:alcf",
        moved_in=None,
    )


def test_every_standalone_vendor_resolves_to_itself():
    for group in STANDALONE_VENDORS:
        for shim_name, vendor in zip(group.shims, _vendors_for(group)):
            ref = external_vendor(shim_name)
            assert ref is not None, shim_name
            assert ref.vendor == vendor
            assert ref.source == group.source
            assert ref.install_selector == group.install
            assert ref.moved_in is None


def _vendors_for(group):
    """The vendor each of *group*'s shims belongs to, by position."""
    if len(group.vendors) == 1:
        return [group.vendors[0]] * len(group.shims)
    return list(group.vendors)


def test_the_free_tag_groups_four_vendors_share_one_install_selector():
    group = get_standalone("free")
    assert group is not None
    assert group.install == "contrib:tag:tier:free"
    for vendor, shim_name in zip(
        ("kilo_free", "llm7", "opencode_zen_free", "ovhcloud"), group.shims
    ):
        ref = external_vendor(shim_name)
        assert ref is not None
        assert ref.vendor == vendor
        assert ref.install_selector == "contrib:tag:tier:free"


def test_a_name_in_neither_table_is_none():
    assert external_vendor("chat_completions") is None
    assert external_vendor("deepseek--chat_completions") is None
    assert external_vendor(None) is None
    assert external_vendor("") is None


def test_a_probe_resolves_only_through_the_moved_table():
    ref = external_vendor_for_probe("openai_codex")
    assert ref == ExternalVendorRef(
        vendor="openai_chatgpt",
        source="contrib",
        install_selector="contrib:openai_chatgpt",
        moved_in="0.14",
    )
    # No standalone vendor declares a quota probe.
    assert external_vendor_for_probe("not_a_probe") is None
    assert external_vendor_for_probe(None) is None


def test_the_moved_table_still_wins_on_a_conflict_if_one_ever_existed():
    """Every moved vendor is checked before any standalone group, by design."""
    for row in retired_names.MOVED_VENDORS:
        ref = external_vendor(row.vendor)
        assert ref is not None and ref.moved_in == row.moved_in
