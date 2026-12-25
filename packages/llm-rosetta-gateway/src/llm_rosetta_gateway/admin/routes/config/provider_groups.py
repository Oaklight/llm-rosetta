"""Provider-group card: channel CRUD, impact reports and shared aliases.

A group is one account with several LLM channels.  The admin edits the grouped
document, never the compiled ``<group>/<channel>`` runtime entries: those are
derived on every load and are not written back.  This module is the route layer
over :class:`~llm_rosetta_gateway.config.document.ConfigDocument`, which owns
the reference rules (renaming a channel rewrites every model lane; removing
one reports or cascades the lanes it would orphan).

A compiled id carries ``/``, so it cannot travel through a ``<name>`` route
parameter (which stops at the separator).  The group routes therefore name the
group and the channel separately and pass the compiled id to the shared fetch
and connectivity handlers explicitly.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from typing import Any, TypedDict

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import catalogue
from llm_rosetta.api import (
    PROVIDER_GROUP_FILE,
    describe_vendor_manifest,
    get_shim,
    list_extensions,
)

from ..connectivity import test_provider_connectivity

from .._shared import (
    _apply_auth_fields,
    _get_config_io,
    _get_config_path,
    _qp,
    config_mutate,
    optional_enabled,
    parse_json_body,
)

from .payload import _get_gateway_config
from .upstream import discover_upstream_models, fetch_upstream_models
from .shim_files import _shim_roots

#: The group credential keys a channel may not carry.  They are refused with a
#: clear message rather than dropped, so a caller that posts one learns the
#: account rule instead of silently losing the value.
_CREDENTIAL_KEYS = frozenset(
    {
        "api_key",
        "auth_fields",
        "token_command",
        "token_command_env",
        "token_refresh_interval",
    }
)


def _compiled(group_id: str, channel_id: str) -> str:
    """The runtime id one channel compiles to."""
    return f"{group_id}/{channel_id}"


def _error_response(exc: ValueError) -> Response:
    """Map a document-layer refusal to HTTP, keeping its reason code."""
    kind = getattr(exc, "kind", None)
    if kind in ("missing_group", "missing_channel"):
        return JSONResponse({"error": str(exc)}, status_code=404)
    if kind in ("channel_exists", "provider_in_use", "last_channel"):
        return JSONResponse({"error": str(exc), "kind": kind}, status_code=409)
    return JSONResponse({"error": str(exc), "kind": kind}, status_code=400)


def _cascade_mode(request: Any) -> str:
    """Read the ``cascade`` query value the provider delete route uses."""
    value = _qp(request, "cascade")
    if value in ("true", "1", "trim"):
        return "trim"
    if value == "delete":
        return "delete"
    return "refuse"


def _channel_entry_from_body(body: dict[str, Any], existing: Any) -> dict[str, Any]:
    """Build a channel entry from a card form, keeping fields it omitted.

    Every key the channel may declare is copied from the form; a key absent
    from the body keeps what the file already holds, so an editor that sends
    only the fields it changed cannot drop a hand-written lane setting.  The
    group's credential keys are refused rather than ignored.

    Raises:
        ValueError: The body names a group credential key.
    """
    named = sorted(_CREDENTIAL_KEYS & set(body))
    if named:
        raise ValueError(
            f"a channel cannot set the group credential ({named[0]!r}); "
            "set it on the group"
        )
    allowed = catalogue().provider_channel_keys()
    entry: dict[str, Any] = (
        copy.deepcopy(existing) if isinstance(existing, dict) else {}
    )
    for key in allowed:
        if key not in body:
            continue
        value = body[key]
        if key == "enabled":
            if value is False:
                entry["enabled"] = False
            else:
                entry.pop("enabled", None)
            continue
        if value in (None, "", {}, []):
            entry.pop(key, None)
        else:
            entry[key] = value
    return entry


def _group_settings_from_body(
    body: dict[str, Any], existing: dict[str, Any]
) -> dict[str, Any]:
    """Apply the group-level settings the card edits, keeping everything else.

    The credential and the channel list are not reachable from this form: the
    first is a credential surface, the second has its own routes.
    """
    entry = copy.deepcopy(existing)
    for key in catalogue().provider_group_setting_keys():
        if key not in body:
            continue
        value = body[key]
        if value in (None, ""):
            entry.pop(key, None)
        else:
            entry[key] = value
    return entry


def _preflight(ctx: Any, data_dir: str | None) -> Response | None:
    """Refuse a grouped document the next load would reject."""
    message = catalogue().provider_groups_preflight_error(ctx.data, data_dir)
    if message is None:
        return None
    return JSONResponse({"error": message}, status_code=400)


async def put_group_channel(request: Any, **kwargs: Any) -> Response:
    """Create or update one channel; a rename rewrites the lanes that name it."""
    group_id = request.path_params["group"]
    channel_id = request.path_params["channel"]
    body, err = parse_json_body(request)
    if err:
        return err

    current_config = _get_gateway_config(request)
    data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        if document.group_entry(group_id) is None:
            return JSONResponse(
                {"error": f"Provider group '{group_id}' not found"}, status_code=404
            )

        renamed_lanes: list[dict[str, str]] = []
        try:
            rename_from = body.get("rename_from")
            if rename_from and rename_from != channel_id:
                renamed_lanes = document.rename_channel(
                    group_id, str(rename_from), channel_id
                )
            entry = _channel_entry_from_body(
                body, document.channel_entry(group_id, channel_id)
            )
            document.set_channel(group_id, channel_id, entry)
        except ValueError as exc:
            return _error_response(exc)

        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    result: dict[str, Any] = {
        "ok": True,
        "group": group_id,
        "channel": channel_id,
        "id": f"{group_id}/{channel_id}",
        "renamed_lanes": renamed_lanes,
    }
    return JSONResponse(result)


async def delete_group_channel(request: Any, **kwargs: Any) -> Response:
    """Remove one channel, refusing or cascading the model lanes that name it."""
    group_id = request.path_params["group"]
    channel_id = request.path_params["channel"]
    cascade = _cascade_mode(request)
    current_config = _get_gateway_config(request)
    data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        impact = document.channel_impact(group_id, channel_id)
        try:
            removal = document.delete_channel(group_id, channel_id, cascade=cascade)
        except ValueError as exc:
            response = _error_response(exc)
            if getattr(exc, "kind", None) in (
                "missing_group",
                "missing_channel",
                "last_channel",
            ):
                return response
            # A refused removal says every lane it would have orphaned, not
            # only the model names the exception could fit in a sentence.
            return JSONResponse(
                {"error": str(exc), "impact": impact}, status_code=response.status_code
            )

        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    result: dict[str, Any] = {
        "ok": True,
        "group": group_id,
        "deleted": channel_id,
        "providers": list(ctx.new_config.providers.keys()),
    }
    if removal.deleted_models:
        result["cascade_deleted_models"] = list(removal.deleted_models)
    if removal.trimmed_models:
        result["cascade_trimmed_models"] = list(removal.trimmed_models)
    return JSONResponse(result)


async def toggle_group_channel(request: Any, **kwargs: Any) -> Response:
    """Flip one channel's own switch without touching its siblings.

    A body of ``{"enabled": bool}`` sets that state instead of flipping it;
    an empty body keeps the original flip behaviour.
    """
    group_id = request.path_params["group"]
    channel_id = request.path_params["channel"]
    desired, err = optional_enabled(request)
    if err:
        return err
    current_config = _get_gateway_config(request)
    data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        entry = document.channel_entry(group_id, channel_id)
        if not isinstance(entry, dict):
            return JSONResponse(
                {"error": f"Channel '{channel_id}' not found in group '{group_id}'"},
                status_code=404,
            )
        enabled = entry.get("enabled", True) is not False
        next_enabled = not enabled if desired is None else desired
        if next_enabled:
            entry.pop("enabled", None)
        else:
            entry["enabled"] = False

        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None
    live = f"{group_id}/{channel_id}" in ctx.new_config.providers
    return JSONResponse(
        {
            "ok": True,
            "group": group_id,
            "channel": channel_id,
            "enabled": live,
        }
    )


async def put_provider_group(request: Any, **kwargs: Any) -> Response:
    """Edit a group's label, logo or default models path."""
    group_id = request.path_params["group"]
    body, err = parse_json_body(request)
    if err:
        return err
    current_config = _get_gateway_config(request)
    data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        group = document.group_entry(group_id)
        if not isinstance(group, dict):
            return JSONResponse(
                {"error": f"Provider group '{group_id}' not found"}, status_code=404
            )
        document.set_group(group_id, _group_settings_from_body(body, group))

        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()

    if ctx.error:
        return ctx.error
    return JSONResponse({"ok": True, "group": group_id})


async def delete_provider_group(request: Any, **kwargs: Any) -> Response:
    """Remove a whole group, refusing or cascading the lanes that name it."""
    group_id = request.path_params["group"]
    cascade = _cascade_mode(request)
    current_config = _get_gateway_config(request)
    data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        if document.group_entry(group_id) is None:
            return JSONResponse(
                {"error": f"Provider group '{group_id}' not found"}, status_code=404
            )
        try:
            removal = document.delete_group(group_id, cascade=cascade)
        except ValueError as exc:
            return _error_response(exc)

        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    result: dict[str, Any] = {
        "ok": True,
        "deleted": group_id,
        "providers": list(ctx.new_config.providers.keys()),
    }
    if removal.deleted_models:
        result["cascade_deleted_models"] = list(removal.deleted_models)
    if removal.trimmed_models:
        result["cascade_trimmed_models"] = list(removal.trimmed_models)
    return JSONResponse(result)


async def get_group_channel_impact(request: Any, **kwargs: Any) -> Response:
    """Report the model lanes a channel removal or rename touches."""
    group_id = request.path_params["group"]
    channel_id = request.path_params["channel"]
    config_path = _get_config_path(request)
    try:
        raw = _get_config_io(request).load_raw(config_path)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return JSONResponse({"error": f"Failed to read config: {exc}"}, status_code=500)
    document = catalogue().config_document(raw)
    if document.group_entry(group_id) is None:
        return JSONResponse(
            {"error": f"Provider group '{group_id}' not found"}, status_code=404
        )
    if document.channel_entry(group_id, channel_id) is None:
        return JSONResponse(
            {"error": f"Channel '{channel_id}' not found in group '{group_id}'"},
            status_code=404,
        )
    return JSONResponse({"ok": True, **document.channel_impact(group_id, channel_id)})


async def fetch_group_channel_models(request: Any, **kwargs: Any) -> Response:
    """Fetch one channel's model list through the shared upstream reader."""
    group_id = request.path_params["group"]
    channel_id = request.path_params["channel"]
    return await fetch_upstream_models(request, name=_compiled(group_id, channel_id))


async def test_group_channel(request: Any, **kwargs: Any) -> Response:
    """Probe one channel's base URL and endpoints."""
    group_id = request.path_params["group"]
    channel_id = request.path_params["channel"]
    return await test_provider_connectivity(
        request, name=_compiled(group_id, channel_id)
    )


def _alias_request(
    body: dict[str, Any],
) -> tuple[str, list[tuple[str, str | None]], list[str] | None, Response | None]:
    """Read an alias request, or say why it cannot be one.

    Returns:
        ``(model, lanes, capabilities, error)``.  ``error`` is a response when
        the body is malformed; the other values are then empty.
    """
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        return (
            "",
            [],
            None,
            JSONResponse({"error": "'model' is required"}, status_code=400),
        )
    model = model.strip()
    raw_lanes = body.get("lanes")
    if not isinstance(raw_lanes, list) or not raw_lanes:
        return (
            "",
            [],
            None,
            JSONResponse(
                {"error": "'lanes' must be a non-empty list"}, status_code=400
            ),
        )
    lanes: list[tuple[str, str | None]] = []
    for item in raw_lanes:
        if not isinstance(item, dict):
            return (
                "",
                [],
                None,
                JSONResponse({"error": "each lane must be an object"}, status_code=400),
            )
        channel_id = item.get("channel")
        upstream = item.get("upstream_model")
        if not isinstance(channel_id, str) or not channel_id:
            return (
                "",
                [],
                None,
                JSONResponse({"error": "each lane needs a 'channel'"}, status_code=400),
            )
        if upstream is not None and not isinstance(upstream, str):
            return (
                "",
                [],
                None,
                JSONResponse(
                    {"error": "'upstream_model' must be a string"}, status_code=400
                ),
            )
        lanes.append((channel_id, upstream or None))
    capabilities = body.get("capabilities")
    if capabilities is not None and not (
        isinstance(capabilities, list)
        and all(isinstance(item, str) for item in capabilities)
    ):
        return (
            "",
            [],
            None,
            JSONResponse(
                {"error": "'capabilities' must be a list of names"}, status_code=400
            ),
        )
    return model, lanes, capabilities, None


def _apply_alias(
    document: Any,
    group_id: str,
    model: str,
    lanes: list[tuple[str, str | None]],
    capabilities: list[str] | None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], Response | None]:
    """Add the requested channel lanes to *model*, never rewriting one.

    Returns:
        ``(added, skipped, error)``; an error response means nothing changed.
    """
    channels = document.group_channels(group_id)
    if channels is None:
        return (
            [],
            [],
            JSONResponse(
                {"error": f"Provider group '{group_id}' not found"}, status_code=404
            ),
        )
    for channel_id, _upstream in lanes:
        if channel_id not in channels:
            return (
                [],
                [],
                JSONResponse(
                    {
                        "error": f"Channel '{channel_id}' not found in group "
                        f"'{group_id}'"
                    },
                    status_code=404,
                ),
            )

    existing = document.model_entry(model)
    if existing is not None:
        model_type = (
            existing.get("type", "llm") if isinstance(existing, dict) else "llm"
        )
        if model_type != "llm":
            return (
                [],
                [],
                JSONResponse(
                    {
                        "error": f"Model '{model}' is not a chat alias; a "
                        "channel alias may only hold chat lanes"
                    },
                    status_code=400,
                ),
            )

    added: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for index, (channel_id, upstream) in enumerate(lanes):
        compiled = f"{group_id}/{channel_id}"
        lane = {"channel": channel_id, "upstream_model": upstream or ""}
        if existing is None and index == 0:
            fields: dict[str, Any] = {}
            if capabilities:
                fields["capabilities"] = list(capabilities)
            document.set_model(model, compiled, upstream_model=upstream, fields=fields)
            added.append(lane)
            continue
        outcome = document.add_lane(
            model,
            compiled,
            upstream=upstream,
            weight=None,
            string_capabilities=capabilities or ["text"],
        )
        if outcome == "merged":
            added.append(lane)
        else:
            skipped.append(lane)
    return added, skipped, None


async def create_group_alias(request: Any, **kwargs: Any) -> Response:
    """Create one explicit model alias from several channels' lanes.

    This is the only place the panel combines channels into one model.  It
    never merges automatically and never rewrites an existing lane: each
    requested lane is added only when ``(channel, upstream_model)`` is absent,
    and a model that already has every requested lane is refused rather than
    reported as a change.
    """
    group_id = request.path_params["group"]
    body, err = parse_json_body(request)
    if err:
        return err
    model, lanes, capabilities, request_error = _alias_request(body)
    if request_error is not None:
        return request_error
    current_config = _get_gateway_config(request)
    data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        added, skipped, alias_error = _apply_alias(
            document, group_id, model, lanes, capabilities
        )
        if alias_error is not None:
            return alias_error
        if not added:
            return JSONResponse(
                {
                    "error": f"Model '{model}' already routes every requested "
                    "channel lane; nothing was changed",
                    "added": [],
                    "skipped": skipped,
                },
                status_code=409,
            )

        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None
    return JSONResponse(
        {
            "ok": True,
            "model": model,
            "group": group_id,
            "added": added,
            "skipped": skipped,
            "models": list(ctx.new_config.models),
        }
    )


class _FetchAllLane(TypedDict):
    """One explicitly reviewed channel and its upstream model id."""

    channel: str
    upstream_model: str | None


def _fetch_all_error(message: str) -> Response:
    """One malformed fetch-all payload, with the route's usual status."""
    return JSONResponse({"error": message}, status_code=400)


def _fetch_all_lane(
    raw_lane: Any, model: str, seen: set[tuple[str, str | None]]
) -> tuple[_FetchAllLane | None, Response | None]:
    """Validate one channel lane in a fetched model row."""
    if not isinstance(raw_lane, dict):
        return None, _fetch_all_error("each lane must be an object")
    channel = raw_lane.get("channel")
    upstream = raw_lane.get("upstream_model")
    if not isinstance(channel, str) or not channel:
        return None, _fetch_all_error("each lane needs a 'channel'")
    if upstream is not None and not isinstance(upstream, str):
        return None, _fetch_all_error("'upstream_model' must be a string or null")
    upstream = upstream or None
    key = (channel, upstream)
    if key in seen:
        return None, _fetch_all_error(
            f"Model '{model}' names channel '{channel}' twice"
        )
    seen.add(key)
    return {"channel": channel, "upstream_model": upstream}, None


def _fetch_all_lanes(
    raw_lanes: Any, model: str
) -> tuple[list[_FetchAllLane], Response | None]:
    """Validate all lanes before any part of the account apply is written."""
    if not isinstance(raw_lanes, list) or not raw_lanes:
        return [], _fetch_all_error(f"Model '{model}' needs at least one channel lane")
    lanes: list[_FetchAllLane] = []
    seen: set[tuple[str, str | None]] = set()
    for raw_lane in raw_lanes:
        lane, error = _fetch_all_lane(raw_lane, model, seen)
        if error is not None:
            return [], error
        assert lane is not None
        lanes.append(lane)
    return lanes, None


def _fetch_all_capabilities(
    raw_capabilities: Any,
) -> tuple[list[str] | None, Response | None]:
    """Read optional model capabilities without coercing malformed values."""
    if raw_capabilities is None:
        return None, None
    if not isinstance(raw_capabilities, list) or not all(
        isinstance(item, str) and item for item in raw_capabilities
    ):
        return None, _fetch_all_error("'capabilities' must be a list of names")
    return raw_capabilities, None


def _fetch_all_model(
    raw_model: Any, names: set[str]
) -> tuple[dict[str, Any] | None, Response | None]:
    """Validate one selected model and its explicitly reviewed lanes."""
    if not isinstance(raw_model, dict):
        return None, _fetch_all_error("each model must be an object")
    name = raw_model.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, _fetch_all_error("each model needs a non-empty 'name'")
    name = name.strip()
    if name in names:
        return None, _fetch_all_error(f"Model '{name}' is selected more than once")
    lanes, lane_error = _fetch_all_lanes(raw_model.get("lanes"), name)
    if lane_error is not None:
        return None, lane_error
    capabilities, capability_error = _fetch_all_capabilities(
        raw_model.get("capabilities")
    )
    if capability_error is not None:
        return None, capability_error
    names.add(name)
    return {"name": name, "lanes": lanes, "capabilities": capabilities}, None


def _fetch_all_request(
    body: dict[str, Any],
) -> tuple[list[dict[str, Any]], Response | None]:
    """Validate the merged catalogue an account-level apply will write.

    The browser sends one row per selected model and the successful channels
    that listed it.  Validation is deliberately separate from mutation so a
    bad row cannot leave a partially applied account fetch behind.
    """
    raw_models = body.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        return [], _fetch_all_error("'models' must be a non-empty list")
    models: list[dict[str, Any]] = []
    names: set[str] = set()
    for raw_model in raw_models:
        model, error = _fetch_all_model(raw_model, names)
        if error is not None:
            return [], error
        assert model is not None
        models.append(model)
    return models, None


def _fetch_all_channel(
    document: Any,
    group_id: str,
    channels: dict[str, Any],
    model: str,
    lane: _FetchAllLane,
    existing: Any,
) -> Response | None:
    """Validate one requested lane against the current grouped document."""
    channel = lane["channel"]
    entry = channels.get(channel)
    if not isinstance(entry, dict):
        return JSONResponse(
            {"error": f"Channel '{channel}' not found in group '{group_id}'"},
            status_code=404,
        )
    if entry.get("enabled", True) is False:
        return JSONResponse(
            {"error": f"Channel '{channel}' is disabled"}, status_code=409
        )
    if existing is not None:
        outcome = document.lane_outcome(
            model,
            f"{group_id}/{channel}",
            lane["upstream_model"],
        )
        if outcome == "ignored":
            return JSONResponse(
                {"error": f"Model '{model}' cannot hold another channel lane"},
                status_code=400,
            )
    return None


def _validate_fetch_all_model(
    document: Any,
    group_id: str,
    channels: dict[str, Any],
    model: dict[str, Any],
) -> Response | None:
    """Validate one model row and all of its channel references."""
    name = model["name"]
    existing = document.model_entry(name)
    if isinstance(existing, dict) and existing.get("type", "llm") != "llm":
        return JSONResponse(
            {"error": f"Model '{name}' is not a chat alias"}, status_code=400
        )
    for lane in model["lanes"]:
        error = _fetch_all_channel(document, group_id, channels, name, lane, existing)
        if error is not None:
            return error
    return None


def _validate_fetch_all(
    document: Any, group_id: str, models: list[dict[str, Any]]
) -> Response | None:
    """Refuse unknown channels or entries that cannot hold the requested lanes."""
    channels = document.group_channels(group_id)
    if channels is None:
        return JSONResponse(
            {"error": f"Provider group '{group_id}' not found"}, status_code=404
        )
    for model in models:
        error = _validate_fetch_all_model(document, group_id, channels, model)
        if error is not None:
            return error
    return None


def _apply_fetch_all_lane(
    document: Any,
    group_id: str,
    model: dict[str, Any],
    lane: _FetchAllLane,
    first: bool,
) -> tuple[str, dict[str, Any]]:
    """Add one validated lane, returning ``added``/``skipped`` and its result."""
    name = model["name"]
    channel = lane["channel"]
    upstream = lane["upstream_model"]
    compiled = _compiled(group_id, channel)
    result = {"model": name, **lane}
    if first:
        fields = (
            {"capabilities": list(model["capabilities"])}
            if model["capabilities"]
            else {}
        )
        document.set_model(name, compiled, upstream_model=upstream, fields=fields)
        return "added", result
    outcome = document.add_lane(
        name,
        compiled,
        upstream=upstream,
        string_capabilities=model["capabilities"] or ["text"],
    )
    return ("added" if outcome == "merged" else "skipped"), result


def _apply_fetch_all_model(
    document: Any,
    group_id: str,
    model: dict[str, Any],
    added: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
) -> bool:
    """Apply one model row and report whether it created a new model."""
    exists = document.model_entry(model["name"]) is not None
    for index, lane in enumerate(model["lanes"]):
        outcome, result = _apply_fetch_all_lane(
            document,
            group_id,
            model,
            lane,
            first=not exists and index == 0,
        )
        (added if outcome == "added" else skipped).append(result)
    return not exists


async def apply_group_models(request: Any, **kwargs: Any) -> Response:
    """Apply an operator-reviewed merge of several channels' model catalogues.

    Existing lanes and model settings are preserved.  A selected model that
    already has one of the requested lanes reports it as skipped; only missing
    lanes are added.  Every row and channel is validated before the first
    write, and the grouped document remains the only config representation
    edited here.
    """
    group_id = request.path_params["group"]
    body, err = parse_json_body(request)
    if err:
        return err
    models, request_error = _fetch_all_request(body)
    if request_error is not None:
        return request_error
    current_config = _get_gateway_config(request)
    data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None
        validation_error = _validate_fetch_all(document, group_id, models)
        if validation_error is not None:
            return validation_error

        added: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        created_models: list[str] = []
        for model in models:
            if _apply_fetch_all_model(document, group_id, model, added, skipped):
                created_models.append(model["name"])

        if not added:
            return JSONResponse(
                {
                    "error": "Every requested channel lane is already configured; "
                    "nothing was changed",
                    "added": [],
                    "skipped": skipped,
                },
                status_code=409,
            )
        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None
    return JSONResponse(
        {
            "ok": True,
            "group": group_id,
            "added": added,
            "skipped": skipped,
            "created_models": created_models,
            "models": list(ctx.new_config.models),
        }
    )


# ---------------------------------------------------------------------------
# Vendor presets: one registration from a vendor's declared channels
# ---------------------------------------------------------------------------

#: Credential keys a preset registration never moves to a channel.
_PRESET_CREDENTIAL_KEYS = frozenset(
    {
        "api_key",
        "auth_fields",
        "token_command",
        "token_command_env",
        "token_refresh_interval",
    }
)


def _iter_vendor_presets(request: Any):
    """Yield ``(origin, preset)`` for every vendor group preset on disk.

    A vendor root is any ``provider.yaml`` that declares ``provider_group``;
    the loader validates the block, so this walk only decides what to show.  A
    malformed block is yielded as ``(origin, ValueError)`` rather than hidden:
    a vendor that ships a broken preset should fail visibly in the panel.
    """
    roots = [(origin, root) for origin, _location, root in _shim_roots(request)]
    # Installed extensions carry their own vendor tree, which the shim-source
    # report does not list; their presets must still reach the panel.
    for status in list_extensions():
        if getattr(status, "state", None) == "loaded" and status.path:
            roots.append(("extension", status.path))
    for origin, root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob(PROVIDER_GROUP_FILE)):
            if any(
                part.startswith(("_", ".")) for part in path.relative_to(root).parts
            ):
                continue
            try:
                described = describe_vendor_manifest(path.parent)
            except (OSError, ValueError) as exc:
                yield origin, exc
                continue
            if described.provider_group is not None:
                yield origin, (described.provider_group, described.fields)


def _preset_payload(
    request: Any, origin: str, preset: Any, fields: tuple[dict[str, Any], ...] = ()
) -> dict[str, Any]:
    """One preset as the admin card reads it."""
    config = _get_gateway_config(request)
    groups = getattr(config, "provider_groups", {}) if config else {}
    channels = [
        {
            "id": channel.id,
            "shim": channel.shim,
            "available": get_shim(channel.shim) is not None,
        }
        for channel in preset.channels
    ]
    faces = [
        {
            "model_type": model_type,
            "shim": shim,
            "available": get_shim(shim) is not None,
        }
        for model_type, shim in preset.typed_faces
    ]
    return {
        "vendor": preset.vendor,
        "origin": origin,
        "label": preset.label,
        "channels": channels,
        "default_channel": preset.default_channel,
        "typed_faces": faces,
        "model_routes": [
            {"model": model, "channel": channel}
            for model, channel in preset.model_routes
        ],
        "registered": isinstance(groups, dict) and preset.vendor in groups,
        "available": all(row["available"] for row in channels),
        "auth_fields": list(fields),
    }


async def list_vendor_group_presets(request: Any, **kwargs: Any) -> Response:
    """Every vendor group preset the installed shim trees declare."""
    presets: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    for origin, item in _iter_vendor_presets(request):
        if isinstance(item, Exception):
            errors.append({"origin": origin, "error": str(item)})
            continue
        preset, fields = item
        if preset.vendor in presets:
            continue
        presets[preset.vendor] = _preset_payload(request, origin, preset, fields)
    return JSONResponse(
        {
            "presets": sorted(presets.values(), key=lambda row: row["vendor"]),
            "errors": errors,
        }
    )


def _preset_for(
    request: Any, vendor: str
) -> tuple[Any | None, tuple[dict[str, Any], ...], Response | None]:
    """Look up one vendor's preset and declared auth fields, or the refusal."""
    for _origin, item in _iter_vendor_presets(request):
        if isinstance(item, Exception):
            continue
        preset, fields = item
        if preset.vendor == vendor:
            return preset, fields, None
    return (
        None,
        (),
        JSONResponse(
            {"error": f"No vendor group preset named '{vendor}' is installed"},
            status_code=404,
        ),
    )


def _preset_auth(
    body: dict[str, Any], fields: tuple[dict[str, Any], ...] = ()
) -> tuple[str | None, dict[str, str] | None]:
    """Read and validate the one credential a registration collects.

    ``auth_fields`` goes through the same validator a provider save uses (key
    shape, string values, length bounds) and may name only the inputs this
    vendor's manifest declares.  An undeclared key is refused rather than
    stored, so every channel cannot inherit a field no exchange reads.
    """
    api_key = body.get("api_key")
    if api_key is not None and not isinstance(api_key, str):
        raise ValueError("api_key must be a string")
    if "auth_fields" not in body:
        return (api_key or None), None
    entry: dict[str, Any] = {}
    _apply_auth_fields(entry, body, None)
    cleaned = entry.get("auth_fields")
    if not cleaned:
        return (api_key or None), None
    declared = {str(field.get("key")) for field in fields if field.get("key")}
    unexpected = sorted(set(cleaned) - declared)
    if unexpected:
        raise ValueError(
            f"auth_fields names undeclared field(s) {', '.join(unexpected)}; "
            f"this vendor declares {', '.join(sorted(declared)) or 'none'}"
        )
    return (api_key or None), cleaned


def _preset_name_ok(name: Any) -> str:
    """A flat provider id a single registration writes."""
    problem = catalogue().provider_id_problem(name)
    if problem is not None:
        raise ValueError(problem)
    return name


async def _register_single(
    request: Any,
    preset: Any,
    fields: tuple[dict[str, Any], ...],
    body: dict[str, Any],
) -> Response:
    """Register one channel as a flat provider, never a group."""
    name = _preset_name_ok(body.get("name") or preset.vendor)
    api_key, auth_fields = _preset_auth(body, fields)
    overrides = body.get("overrides") or {}
    if not isinstance(overrides, dict):
        return JSONResponse({"error": "overrides must be an object"}, status_code=400)
    try:
        entry = catalogue().vendor_group_single_entry(
            preset,
            channel=body.get("channel"),
            api_key=api_key,
            auth_fields=auth_fields,
            overrides=overrides,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    current = _get_gateway_config(request)
    data_dir = getattr(current, "data_dir", None)
    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None
        if document.provider_entry(name) is not None and not body.get("replace"):
            return JSONResponse(
                {
                    "error": f"Provider '{name}' already exists",
                    "kind": "provider_exists",
                },
                status_code=409,
            )
        document.set_provider(name, entry)
        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()
    if ctx.error:
        return ctx.error

    result: dict[str, Any] = {
        "ok": True,
        "mode": "single",
        "provider": name,
        "shim": entry.get("shim"),
    }
    if body.get("discover", True):
        await _await_credentials(request, [name])
        payload, status = await discover_upstream_models(request, name)
        if status == 200 and "models" in payload:
            bound = {
                model: (name, (payload.get("upstream_map") or {}).get(model))
                for model in payload["models"]
            }
            created, write_error = await _write_bound_models(request, bound)
            if write_error is not None:
                return JSONResponse(
                    {
                        "error": (
                            "Provider saved, but its discovered models were not: "
                            + _response_message(write_error)
                        ),
                        "provider": name,
                        "saved": True,
                        "created_models": [],
                    },
                    status_code=write_error.status_code,
                )
            result["created_models"] = created
        else:
            result["discovery_error"] = payload.get("error")
    return JSONResponse(result)


async def _await_credentials(
    request: Any, runtime_ids: list[str], timeout: float = 5.0
) -> None:
    """Wait briefly for a just-saved provider's exchange to mint its token.

    A shim with an ``auth.py`` exchange mints the credential asynchronously
    after the reload; a discovery sent in that window is refused with "still
    starting up", which would make a first registration always report failed
    discovery.  The wait is bounded: a pending exchange that does not settle
    is reported as the discovery error it is.
    """
    deadline = time.monotonic() + timeout
    while True:
        config = _get_gateway_config(request)
        providers = getattr(config, "providers", {}) or {}
        pending = any(
            getattr(providers.get(runtime_id), "credentials_pending", False)
            for runtime_id in runtime_ids
        )
        if not pending or time.monotonic() >= deadline:
            return
        await asyncio.sleep(0.1)


def _response_message(response: Response) -> str:
    """The ``error`` text of a JSON response, for a caller's own envelope."""
    try:
        body = getattr(response, "body", b"")
        data = json.loads(
            body.decode() if isinstance(body, (bytes, bytearray)) else str(body)
        )
    except (ValueError, TypeError):
        return "the model write was refused"
    if isinstance(data, dict):
        return str(data.get("error") or "the model write was refused")
    return "the model write was refused"


async def _rollback_group(
    request: Any,
    group_id: str,
    previous: Any,
    existed: bool,
) -> bool:
    """Undo a group write after its model phase failed.

    A first registration removes the group; a replace restores the entry that
    was there before.  The credential of a removed group is not retained
    anywhere else, so a failure leaves the document as it was.

    Returns:
        Whether the rollback was saved and reloaded.
    """
    current = _get_gateway_config(request)
    data_dir = getattr(current, "data_dir", None)
    async with config_mutate(request) as ctx:
        if ctx.error:
            return False
        document = ctx.document
        assert document is not None
        if existed and isinstance(previous, dict):
            document.set_group(group_id, copy.deepcopy(previous))
        else:
            document.delete_group_entry(group_id)
        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return False
        ctx.commit()
    return ctx.error is None


async def _write_bound_models(
    request: Any, bound: dict[str, tuple[str, str | None]]
) -> tuple[list[str], Response | None]:
    """Write model entries a registration discovered; existing ones stay.

    Nothing is reported as created unless the write was saved and the config
    reloaded: a refusal or a save failure returns the error and no names, so
    the caller never tells the operator a model is bound when it is not.
    """
    if not bound:
        return [], None
    current = _get_gateway_config(request)
    data_dir = getattr(current, "data_dir", None)
    created: list[str] = []
    async with config_mutate(request) as ctx:
        if ctx.error:
            return [], ctx.error
        document = ctx.document
        assert document is not None
        existing = set(document.model_names())
        for model, (provider, upstream) in bound.items():
            if model in existing:
                continue
            document.set_model(model, provider, upstream_model=upstream)
            created.append(model)
        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return [], refusal
        ctx.commit()
    if ctx.error:
        return [], ctx.error
    return created, None


async def register_vendor_group(request: Any, **kwargs: Any) -> Response:
    """Register a vendor from its preset: single provider or provider group.

    Group mode writes one credential scope with every declared channel, then
    discovers each channel's models and binds each model to exactly one
    channel.  Single mode writes one flat provider.  Either mode keeps an
    existing model entry untouched, so an operator's explicit lane choice
    survives a re-registration.
    """
    vendor = request.path_params["vendor"]
    body, err = parse_json_body(request)
    if err:
        return err
    mode = body.get("mode") or "group"
    if mode not in ("group", "single"):
        return JSONResponse(
            {"error": "mode must be 'group' or 'single'"}, status_code=400
        )
    preset, fields, refusal = _preset_for(request, vendor)
    if refusal is not None:
        return refusal
    assert preset is not None
    if mode == "single":
        return await _register_single(request, preset, fields, body)
    return await _register_group(request, preset, fields, body)


async def _register_group(
    request: Any,
    preset: Any,
    fields: tuple[dict[str, Any], ...],
    body: dict[str, Any],
) -> Response:
    """Group mode: write the credential scope, discover, bind, or roll back."""
    try:
        api_key, auth_fields = _preset_auth(body, fields)
        plan = catalogue().vendor_group_plan(
            preset,
            api_key=api_key,
            auth_fields=auth_fields,
            label=body.get("label") or None,
            enabled_channels=(
                set(body["channels"])
                if isinstance(body.get("channels"), list)
                else None
            ),
            channel_overrides=body.get("channel_overrides") or None,
            enabled_faces=(
                set(body["typed_faces"])
                if isinstance(body.get("typed_faces"), list)
                else None
            ),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    current = _get_gateway_config(request)
    data_dir = getattr(current, "data_dir", None)
    previous_entry: Any = None
    existed = False
    group_entry = plan.group
    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None
        existing_entry = document.group_entry(plan.group_id)
        existed = isinstance(existing_entry, dict)
        if existed and not body.get("replace"):
            return JSONResponse(
                {
                    "error": f"Provider group '{plan.group_id}' already exists",
                    "kind": "group_exists",
                },
                status_code=409,
            )
        if existed:
            previous_entry = copy.deepcopy(existing_entry)
            # A replace updates the preset's channels and keeps what this
            # registration did not set: the stored credential, the operator's
            # logo and group settings.
            group_entry = copy.deepcopy(existing_entry)
            group_entry.update(plan.group)
            for key in list(group_entry):
                if isinstance(key, str) and key.endswith("_shim"):
                    if key not in plan.group:
                        group_entry.pop(key)
        document.set_group(plan.group_id, group_entry)
        refusal = _preflight(ctx, data_dir)
        if refusal is not None:
            return refusal
        ctx.commit()
    if ctx.error:
        return ctx.error

    result: dict[str, Any] = {
        "ok": True,
        "mode": "group",
        "group": plan.group_id,
        "channels": list(plan.group["channels"]),
        "created_models": [],
        "unbound": [],
        "discovery_errors": {},
    }
    if not body.get("discover", True):
        return JSONResponse(result)
    await _await_credentials(
        request, [f"{plan.group_id}/{channel}" for channel in plan.group["channels"]]
    )
    discovered: dict[str, dict[str, Any]] = {}
    for channel in plan.group["channels"]:
        payload, status = await discover_upstream_models(
            request, f"{plan.group_id}/{channel}"
        )
        if status == 200 and "models" in payload:
            discovered[channel] = payload
        else:
            result["discovery_errors"][channel] = payload.get("error") or (
                f"HTTP {status}"
            )
    if discovered:
        current = _get_gateway_config(request)
        existing = set(getattr(current, "models", {}) or {})
        bound, unbound = catalogue().vendor_group_bind(
            preset,
            discovered,
            existing=existing,
            enabled_channels=set(plan.group["channels"]),
        )
        created, write_error = await _write_bound_models(request, bound)
        if write_error is not None:
            rolled_back = await _rollback_group(
                request, plan.group_id, previous_entry, existed
            )
            return JSONResponse(
                {
                    "error": (
                        "Group saved, but its discovered models were not: "
                        + _response_message(write_error)
                    ),
                    "kind": "models_not_saved",
                    "group": plan.group_id,
                    "saved": not rolled_back,
                    "rolled_back": rolled_back,
                    "created_models": [],
                },
                status_code=write_error.status_code,
            )
        result["created_models"] = created
        result["unbound"] = list(unbound)
    return JSONResponse(result)
