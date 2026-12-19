"""A rename-merge that cannot add the provider must not drop a model (#1429).

Renaming a model onto a name already served by the *same* provider used to
report success while deleting the source: the merge helper saw the provider in
the target's list, added nothing, and the handler deleted ``rename_from``
anyway.  The target kept its first upstream (``deepseek-v4.1-flash``) and the
requested one (``deepseek-v4.1-flash-eco``) vanished with its model.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_rosetta_gateway.app.admin_context import GatewayAdminContext
from llm_rosetta_gateway.admin.routes.config.models import put_model
from llm_rosetta_gateway.admin.routes.config.providers import _handle_rename_merge
from llm_rosetta_gateway.config import ConfigDocument, JsoncConfigIO

PROVIDER = {"type": "openai", "base_url": "https://a.example/v1"}

TARGET = "deepseek-v4.1-flash"
SOURCE = "deepseek-v4.1-flash-eco"


def _raw(*providers: str) -> dict[str, Any]:
    """A config whose two models route the first provider to different upstreams."""
    return {
        "providers": {name: dict(PROVIDER) for name in providers},
        "models": {
            TARGET: {"provider": providers[0], "upstream_model": TARGET},
            SOURCE: {"provider": providers[0], "upstream_model": SOURCE},
        },
    }


def _same_lane_raw(*providers: str) -> dict[str, Any]:
    """Both models ask their provider for the *same* upstream model."""
    raw = _raw(*providers)
    raw["models"][SOURCE]["upstream_model"] = TARGET
    return raw


def _request(
    tmp_path: Path, raw: dict[str, Any], *, name: str, body: dict[str, Any]
) -> SimpleNamespace:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    app = SimpleNamespace(
        config_path=str(path),
        config_io=JsoncConfigIO(),
        gateway_config=None,
        provider_validation_warnings=[],
        shim_source_signature=None,
        rate_limit_state=None,
    )
    app.admin = GatewayAdminContext(app)
    return SimpleNamespace(
        app=app,
        path_params={"name": name},
        method="PUT",
        headers={},
        # The body object itself: a test may hand in a dict whose answers
        # change after the first read, to pin that the handler reads it once.
        json=lambda: body,
    )


def _on_disk(request: SimpleNamespace) -> dict[str, Any]:
    """The saved document (the loader adds config_version and canonical types)."""
    return json.loads(Path(request.app.config_path).read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_the_same_lane_twice_is_refused_and_drops_nothing(tmp_path: Path):
    raw = _same_lane_raw("opendesign-go")
    request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "opendesign-go", "rename_from": SOURCE, "merge": True},
    )

    response = await put_model(request)
    payload = json.loads(response.body)

    assert response.status_code == 409
    assert "already routes provider 'opendesign-go'" in payload["error"]
    assert "cannot appear twice" in payload["error"]
    # The refusal names the upstream the target already uses.
    assert f"{TARGET}" in payload["error"]
    # Nothing to confirm: the merge can never succeed.
    assert "merge_possible" not in payload
    on_disk = _on_disk(request)["models"]
    assert on_disk[SOURCE] == raw["models"][SOURCE]
    assert on_disk[TARGET] == raw["models"][TARGET]


@pytest.mark.asyncio
async def test_the_offered_merge_only_appears_when_it_can_happen(tmp_path: Path):
    """The first 409 asks for confirmation only for a merge that adds a lane."""
    raw = _same_lane_raw("opendesign-go")
    request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "opendesign-go", "rename_from": SOURCE},
    )

    payload = json.loads((await put_model(request)).body)

    assert "merge_possible" not in payload
    assert "already routes provider" in payload["error"]
    assert "cannot appear twice" in payload["error"]
    on_disk = _on_disk(request)["models"]
    assert on_disk[SOURCE] == raw["models"][SOURCE]
    assert on_disk[TARGET] == raw["models"][TARGET]


@pytest.mark.asyncio
async def test_a_different_provider_still_merges(tmp_path: Path):
    raw = _raw("opendesign-go", "backup-go")
    request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "backup-go", "rename_from": SOURCE},
    )

    # Without the flag the first answer offers the merge.
    offer = json.loads((await put_model(request)).body)
    assert offer["merge_possible"] is True
    assert offer["existing_provider"] == "opendesign-go"
    assert _on_disk(request)["models"] == raw["models"]

    request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "backup-go", "rename_from": SOURCE, "merge": True},
    )
    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    assert payload["merged"] is True
    on_disk = _on_disk(request)
    assert SOURCE not in on_disk["models"]
    providers = on_disk["models"][TARGET]["providers"]
    assert [(p["name"], p.get("upstream_model")) for p in providers] == [
        ("opendesign-go", TARGET),
        ("backup-go", SOURCE),
    ]


@pytest.mark.asyncio
async def test_the_merged_lane_keeps_the_source_upstream(tmp_path: Path):
    """Omitting `upstream_model` must not substitute the source model's name.

    The source entry asks its provider for ``source-real-upstream``; the model
    is *named* ``deepseek-v4.1-flash-eco``.  The new leg must carry the former.
    """
    raw = {
        "providers": {"opendesign-go": dict(PROVIDER), "backup-go": dict(PROVIDER)},
        "models": {
            TARGET: {"provider": "opendesign-go", "upstream_model": TARGET},
            SOURCE: {"provider": "backup-go", "upstream_model": "source-real-upstream"},
        },
    }
    request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "backup-go", "rename_from": SOURCE, "merge": True},
    )

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    providers = _on_disk(request)["models"][TARGET]["providers"]
    assert [(p["name"], p.get("upstream_model")) for p in providers] == [
        ("opendesign-go", TARGET),
        ("backup-go", "source-real-upstream"),
    ]


@pytest.mark.asyncio
async def test_a_plain_rename_moves_the_entry_and_nothing_else(tmp_path: Path):
    """Target absent, source present: the entry moves, the rest is untouched."""
    raw = _raw("opendesign-go")
    request = _request(
        tmp_path,
        raw,
        name="deepseek-v4.1-flash-next",
        body={
            "provider": "opendesign-go",
            "upstream_model": "deepseek-v4.1-flash",
            "rename_from": TARGET,
        },
    )

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    # A plain rename is not a merge: nothing was combined.
    assert "merged" not in payload
    models = _on_disk(request)["models"]
    assert TARGET not in models
    assert models["deepseek-v4.1-flash-next"]["provider"] == "opendesign-go"
    assert models["deepseek-v4.1-flash-next"]["upstream_model"] == TARGET
    assert models[SOURCE] == raw["models"][SOURCE]


@pytest.mark.asyncio
async def test_one_provider_two_upstreams_merge_into_two_lanes(tmp_path: Path):
    """The shape #1430 exists for: `-eco` joins `...` as a second lane.

    Both models name one provider; they ask it for different upstream models,
    so the merge adds a lane instead of being refused.
    """
    raw = _raw("opendesign-go")
    request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "opendesign-go", "rename_from": SOURCE, "merge": True},
    )

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    models = _on_disk(request)["models"]
    assert SOURCE not in models
    lanes = models[TARGET]["providers"]
    assert [(lane["name"], lane.get("upstream_model")) for lane in lanes] == [
        ("opendesign-go", TARGET),
        ("opendesign-go", SOURCE),
    ]


class _OneReadBody(dict):
    """A body whose ``upstream_model`` answer changes after the first read.

    If the handler judged the lane and then asked the body again to write it,
    the two answers could differ — the same divergence a concurrent config
    edit would cause.
    """

    def get(self, key, default=None):
        value = super().get(key, default)
        if key == "upstream_model" and key in self:
            super().__setitem__(key, "changed-after-first-read")
        return value


@pytest.mark.asyncio
async def test_the_lane_is_read_from_the_body_once(tmp_path: Path):
    """The lane that is judged is the lane that is written."""
    raw = _raw("opendesign-go", "backup-go")
    raw["models"][SOURCE]["upstream_model"] = "real"
    body = _OneReadBody({"provider": "backup-go", "rename_from": SOURCE, "merge": True})
    body["upstream_model"] = "eco"
    request = _request(tmp_path, raw, name=TARGET, body=body)

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    lanes = _on_disk(request)["models"][TARGET]["providers"]
    assert [lane.get("upstream_model") for lane in lanes] == [TARGET, "eco"]


@pytest.mark.parametrize("source_lanes", ["declared-first", "declared-second"])
@pytest.mark.asyncio
async def test_the_source_upstream_is_found_on_any_lane(
    tmp_path: Path, source_lanes: str
):
    """The source may list one provider twice; the declared upstream wins.

    Both orders are legal in a config (the keys differ), so the lookup must
    not stop at a lane that merely names the provider.
    """
    lanes = (
        [{"name": "backup-go"}, {"name": "backup-go", "upstream_model": "real"}]
        if source_lanes == "declared-second"
        else [{"name": "backup-go", "upstream_model": "real"}, {"name": "backup-go"}]
    )
    raw = {
        "providers": {"opendesign-go": dict(PROVIDER), "backup-go": dict(PROVIDER)},
        "models": {
            TARGET: {"provider": "opendesign-go", "upstream_model": TARGET},
            SOURCE: {"providers": lanes, "capabilities": ["text"]},
        },
    }
    request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "backup-go", "rename_from": SOURCE, "merge": True},
    )

    payload = json.loads((await put_model(request)).body)

    assert payload["ok"] is True
    providers = _on_disk(request)["models"][TARGET]["providers"]
    assert [(p["name"], p.get("upstream_model")) for p in providers] == [
        ("opendesign-go", TARGET),
        ("backup-go", "real"),
    ]


@pytest.mark.parametrize(
    ("existing", "outcome_hint"),
    [
        ({"provider": "p", "upstream_model": SOURCE}, "same lane"),
        ({"providers": [{"name": "p", "upstream_model": SOURCE}]}, "provider list"),
        (42, "unrecognised entry"),
    ],
)
def test_the_handler_refuses_without_touching_the_models(
    existing: Any, outcome_hint: str
):
    """Unit-level: every unmergeable shape leaves both entries as they were."""
    models = {TARGET: existing, SOURCE: {"provider": "p", "upstream_model": SOURCE}}
    before = json.loads(json.dumps(models, default=str))

    response = _handle_rename_merge(
        ConfigDocument({"models": models}),
        TARGET,
        SOURCE,
        {"provider": "p", "merge": True},
        "p",
    )

    assert response is not None
    assert response.status_code == 409
    assert outcome_hint
    left = json.loads(json.dumps(models, default=str))
    assert left[SOURCE] == before[SOURCE]
    assert left[TARGET] == before[TARGET]


@pytest.mark.asyncio
async def test_merge_preview_lists_added_and_skipped_lanes(tmp_path: Path):
    """The confirmation names what changes: added lanes, duplicates, source."""
    raw = {
        "providers": {"opendesign-go": dict(PROVIDER), "backup-go": dict(PROVIDER)},
        "models": {
            TARGET: {"provider": "opendesign-go", "upstream_model": TARGET},
            SOURCE: {
                "providers": [
                    {"name": "opendesign-go", "upstream_model": TARGET},
                    {"name": "backup-go", "upstream_model": SOURCE},
                ],
                "capabilities": ["text"],
            },
        },
    }
    offer_request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "backup-go", "rename_from": SOURCE},
    )
    offer = json.loads((await put_model(offer_request)).body)

    assert offer["merge_possible"] is True
    preview = offer["merge_preview"]
    assert preview["target"] == TARGET
    assert preview["source"] == SOURCE
    assert preview["lanes_to_add"] == [
        {"provider": "backup-go", "upstream_model": SOURCE}
    ]
    assert preview["duplicate_lanes"] == [
        {"provider": "opendesign-go", "upstream_model": TARGET}
    ]
    assert preview["remove_source"] == SOURCE
    assert preview["target_fields_preserved"] is True
    assert _on_disk(offer_request)["models"] == raw["models"]

    merge_request = _request(
        tmp_path,
        raw,
        name=TARGET,
        body={"provider": "backup-go", "rename_from": SOURCE, "merge": True},
    )
    payload = json.loads((await put_model(merge_request)).body)

    assert payload["ok"] is True
    assert payload["merge_result"] == {
        "added_lanes": [{"provider": "backup-go", "upstream_model": SOURCE}],
        "duplicate_lanes": [{"provider": "opendesign-go", "upstream_model": TARGET}],
        "removed_source": SOURCE,
    }
    models = _on_disk(merge_request)["models"]
    assert SOURCE not in models
    assert "provider" not in models[TARGET]
    assert [
        (p["name"], p.get("upstream_model")) for p in models[TARGET]["providers"]
    ] == [
        ("opendesign-go", TARGET),
        ("backup-go", SOURCE),
    ]
