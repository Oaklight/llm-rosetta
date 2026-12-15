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

import copy
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import catalogue

from ..connectivity import test_provider_connectivity

from .._shared import (
    _get_config_io,
    _get_config_path,
    _qp,
    config_mutate,
    optional_enabled,
    parse_json_body,
)

from .payload import _get_gateway_config
from .upstream import fetch_upstream_models

#: The group credential keys a channel may not carry.  They are refused with a
#: clear message rather than dropped, so a caller that posts one learns the
#: account rule instead of silently losing the value.
_CREDENTIAL_KEYS = frozenset(
    {"api_key", "token_command", "token_command_env", "token_refresh_interval"}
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
