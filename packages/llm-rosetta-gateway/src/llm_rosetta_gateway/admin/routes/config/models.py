"""Model CRUD: create, update, delete, toggle, bulk edit."""

from __future__ import annotations

import logging
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import catalogue

from .._shared import (
    optional_enabled,
    retired_type_error,
    config_mutate,
    parse_json_body,
)

from .bulk import Lane, lane_key
from .providers import _handle_rename_merge

logger = logging.getLogger("llm-rosetta-gateway")


async def toggle_model(request: Any, **kwargs: Any) -> Response:
    """Toggle a model's enabled/disabled state.

    A body of ``{"enabled": bool}`` sets that state instead of flipping the
    current one; an empty body keeps the original flip behaviour.
    """
    name = request.path_params["name"]
    desired, err = optional_enabled(request)
    if err:
        return err

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        if not document.has_model(name):
            return JSONResponse({"error": f"Model '{name}' not found"}, status_code=404)

        currently_enabled = True
        entry = document.model_entry(name)
        if isinstance(entry, dict):
            currently_enabled = entry.get("enabled", True)
        new_enabled = not currently_enabled if desired is None else desired
        document.set_model_enabled(name, new_enabled)

        ctx.commit()

    if ctx.error:
        return ctx.error

    return JSONResponse({"ok": True, "model": name, "enabled": new_enabled})


async def bulk_update_models(request: Any) -> Response:
    """Bulk enable, disable, or delete models."""
    body, err = parse_json_body(request)
    if err:
        return err

    action = body.get("action")
    names = body.get("models", [])
    if action not in ("enable", "disable", "delete") or not names:
        return JSONResponse(
            {"error": "'action' (enable/disable/delete) and 'models' are required"},
            status_code=400,
        )

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        affected: list[str] = []
        for name in names:
            if not document.has_model(name):
                continue
            if action == "delete":
                if document.delete_model(name):
                    affected.append(name)
            elif document.set_model_enabled(name, action == "enable"):
                affected.append(name)

        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    return JSONResponse(
        {
            "ok": True,
            "action": action,
            "affected": affected,
            "models": list(ctx.new_config.models),
        }
    )


#: Provider-level transform switches a model entry may override.  ``None`` in
#: a request body means "inherit from the provider" and removes the key.
_MODEL_TRANSFORM_FLAGS = (
    "supports_custom_tools",
    "hoist_system_messages",
    "preflight_token_count",
)


def _model_fields(
    body: dict[str, Any],
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the non-reference fields of a model entry.

    The provider and its upstream are written by
    :meth:`ConfigDocument.set_model`; everything here belongs to the model as a
    whole.  The model type is validated against the registry so a new type
    registered through :func:`~model_types.register_model_type` is accepted
    without a code change here.

    ``existing`` is the entry being replaced: an option the editor does not
    render (yet) is carried over rather than silently dropped by a save that
    never knew about it.
    """
    model_type = body.get("type", "llm")
    valid_types = catalogue().registered_type_names()
    if model_type not in valid_types:
        # Fall back to "llm" for unrecognised types — maintains backward
        # compat with configs that omit the type field entirely.
        model_type = "llm"
    fields: dict[str, Any] = {"capabilities": body.get("capabilities", ["text"])}
    if model_type != "llm":
        fields["type"] = model_type
    for opt_key in ("url_template", "stream_url_template"):
        if body.get(opt_key):
            fields[opt_key] = body[opt_key]
    if body.get("flatten_system") is not None:
        fields["flatten_system"] = bool(body["flatten_system"])
    if body.get("timeout") not in (None, ""):
        fields["timeout"] = float(body["timeout"])
    for flag_key in _MODEL_TRANSFORM_FLAGS:
        if body.get(flag_key) is not None:
            fields[flag_key] = bool(body[flag_key])
    if body.get("max_tool_description_length") not in (None, ""):
        fields["max_tool_description_length"] = int(body["max_tool_description_length"])
    reasoning_override = body.get("reasoning_override")
    if isinstance(reasoning_override, dict):
        cleaned = {k: v for k, v in reasoning_override.items() if v is not None}
        if cleaned:
            fields["reasoning_override"] = cleaned
    failover = body.get("failover_on_error", body.get("failover_on_quota"))
    if failover is not None:
        # On is the default, so only an opt-out needs the key.
        if not failover:
            fields["failover_on_error"] = False
    elif existing and (
        existing.get("failover_on_error") is False
        or existing.get("failover_on_quota") is False
    ):
        fields["failover_on_error"] = False
    return fields


def _merge_failover_flag(existing: dict[str, Any], body: dict[str, Any]) -> None:
    """Merge the cross-provider failover flag, accepting the older spelling.

    Failover is on by default, so only an explicit ``false`` writes a key; a
    body that turns it on removes the key, and an explicit ``None`` restores
    the default.  ``failover_on_quota`` is the older spelling, and its
    explicit ``false`` is an opt-out too.  The old key is removed whenever the
    entry is written.
    """
    value = body.get("failover_on_error", body.get("failover_on_quota"))
    if value is not None:
        if value:
            existing.pop("failover_on_error", None)
        else:
            existing["failover_on_error"] = False
    elif "failover_on_error" in body or "failover_on_quota" in body:
        existing.pop("failover_on_error", None)
    elif existing.get("failover_on_quota") is False:
        existing["failover_on_error"] = False
    existing.pop("failover_on_quota", None)


def _declared_providers(entry: dict[str, Any]) -> list[str]:
    """The provider names an entry already lists, in order."""
    return [lane[0] for lane in _declared_lanes(entry)]


def _declared_lanes(entry: dict[str, Any]) -> list[Lane]:
    """The lanes an entry already lists, in declared order.

    One provider may appear several times, each lane asking for its own
    upstream model; the pair is what makes a lane distinct.
    """
    raw = entry.get("providers")
    if isinstance(raw, list):
        return [
            lane_key(p, None)
            if isinstance(p, str)
            else lane_key(p.get("name", ""), p.get("upstream_model"))
            for p in raw
        ]
    provider = entry.get("provider")
    if isinstance(provider, str) and provider:
        return [lane_key(provider, entry.get("upstream_model"))]
    return []


def _to_multi_provider_entry(
    document: Any, name: str, new_provider: str, body: dict[str, Any]
) -> Any:
    """Merge a second provider into a single-provider model entry.

    The document layer converts the entry and moves a single-provider
    ``upstream_model`` onto its own lane.  The fields the editor just saved
    then apply to the model as a whole.
    """
    document.add_lane(
        name,
        new_provider,
        upstream=body.get("upstream_model"),
        weight=1,
        string_capabilities=body.get("capabilities") or ["text"],
    )
    return _update_multi_provider_entry(document, name, body)


def _update_multi_provider_entry(
    document: Any, name: str, body: dict[str, Any], provider: str = ""
) -> Any:
    """Update a multi-provider model entry without destroying the lane list.

    ``provider`` joins the list when the caller asked to add a lane — either
    ``add_lane`` (the editor's own "+ add lane") or ``merge`` (the confirmed
    second-provider path) — and the entry does not name it yet.
    """
    if provider and (body.get("merge") or body.get("add_lane")):
        document.add_lane(name, provider, upstream=body.get("upstream_model"))
    entry = document.model_entry(name)
    if not isinstance(entry, dict):
        return entry
    _apply_model_field_updates(document, name, entry, body)
    return entry


def _apply_model_field_updates(
    document: Any, name: str, entry: dict[str, Any], body: dict[str, Any]
) -> None:
    """Apply the editor's non-reference fields to one model entry."""
    if "capabilities" in body:
        entry["capabilities"] = body["capabilities"]
    model_type = body["type"] if body.get("type") else None
    if model_type and model_type != "llm":
        entry["type"] = model_type
    elif "type" in entry and (not model_type or model_type == "llm"):
        del entry["type"]
    # The entry-level ``upstream_model`` is the resolver's fallback for a
    # lane that declares none (``entry.upstream_model or
    # config.model_upstream_names.get(model)``); it is never written here,
    # and removed only when the caller asks.
    if body.get("clear_upstream_fallback"):
        entry.pop("upstream_model", None)
    _apply_model_overrides(entry, body)
    # ``failover_on_error`` is canonical; ``failover_on_quota`` is the older
    # spelling an existing entry may still carry.  A body that mentions
    # neither keeps the current behaviour.
    _merge_failover_flag(entry, body)
    if "routing" in body:
        document.set_model_routing(name, body["routing"])
    if body.get("enabled") is not None:
        entry["enabled"] = body["enabled"]


def _apply_model_overrides(entry: dict[str, Any], body: dict[str, Any]) -> None:
    """Apply the per-model options the editor writes whole."""
    for key in ("url_template", "stream_url_template"):
        if body.get(key):
            entry[key] = body[key]
        elif key in entry and key in body:
            del entry[key]
    if body.get("flatten_system") is not None:
        entry["flatten_system"] = bool(body["flatten_system"])
    if body.get("timeout") not in (None, ""):
        entry["timeout"] = float(body["timeout"])
    elif "timeout" in entry and "timeout" in body:
        del entry["timeout"]
    # The tri-state switches: an explicit null clears the override so the
    # model inherits the provider's value again.
    for flag_key in _MODEL_TRANSFORM_FLAGS:
        if flag_key not in body:
            continue
        if body[flag_key] is None:
            entry.pop(flag_key, None)
        else:
            entry[flag_key] = bool(body[flag_key])
    if "max_tool_description_length" in body:
        raw_mtdl = body["max_tool_description_length"]
        if raw_mtdl in (None, ""):
            entry.pop("max_tool_description_length", None)
        else:
            entry["max_tool_description_length"] = int(raw_mtdl)
    reasoning_override = body.get("reasoning_override")
    if isinstance(reasoning_override, dict):
        cleaned = {k: v for k, v in reasoning_override.items() if v is not None}
        if cleaned:
            entry["reasoning_override"] = cleaned
        elif "reasoning_override" in entry:
            del entry["reasoning_override"]


def _second_lane_confirmation(
    name: str, provider: str, existing: dict[str, Any]
) -> JSONResponse:
    """409 offering to add a second lane of *provider* instead of replacing one.

    The upstream named in the message comes from the lanes themselves: a
    ``providers[]`` entry keeps each lane's upstream on that lane, so reading
    the entry-level field there would report the model name as an upstream.
    """
    upstreams = [
        lane[1] or name for lane in _declared_lanes(existing) if lane[0] == provider
    ]
    shown = ", ".join(f"'{upstream}'" for upstream in upstreams) or f"'{name}'"
    return JSONResponse(
        {
            "error": f"Model '{name}' already routes '{provider}' to {shown}",
            "merge_possible": True,
            "existing_provider": provider,
        },
        status_code=409,
    )


def _write_model_entry(
    document: Any,
    name: str,
    provider: str,
    body: dict[str, Any],
) -> tuple[Response | None, bool]:
    """Store one model entry, merging a second provider when asked.

    Returns ``(error, merged)``.  The error is a 409 when *name* is already
    routed through a different provider and the caller did not ask to merge:
    silently replacing the entry would drop the first provider's model.

    A lane the entry does not list is added only on an explicit request —
    ``add_lane`` from the editor's "+ add lane", or the confirmed ``merge``.
    An absent ``upstream_model`` is a lane (the one serving the model's own
    name), not "no lane": treating it as an edit silently dropped every lane
    the operator added with a blank upstream field, and rewriting a
    single-provider entry that way dropped its upstream alias.

    Args:
        document: The reference-aware document, changed in place.
        name: Model name being written.
        provider: Provider the request names.
        body: The request body.

    Returns:
        ``(None, merged)`` on success, or ``(error_response, False)``.
    """
    existing = document.normalize_model(name)
    add_lane = bool(body.get("add_lane"))
    if (
        isinstance(existing, dict)
        and "providers" in existing
        and not body.get("_force_single")
    ):
        # Naming a lane the entry does not list is a request to add it; that
        # still needs the caller to confirm, exactly as a second provider does
        # — unless the caller already said ``add_lane``.
        body_upstream = body.get("upstream_model")
        lane = lane_key(provider, body_upstream)
        if lane not in document.entry_lanes(existing) and not (
            add_lane or body.get("merge")
        ):
            # An unnamed lane is not distinguishable from an edit of the model
            # as a whole here, so only a named one is offered as a lane.
            if body_upstream is not None:
                return _second_lane_confirmation(name, provider, existing), False
        _update_multi_provider_entry(document, name, body, provider)
        entry = document.model_entry(name)
        return None, lane in document.entry_lanes(entry)
    if isinstance(existing, dict) and existing.get("provider") != provider:
        if not (body.get("merge") or add_lane):
            return (
                JSONResponse(
                    {
                        "error": f"Model '{name}' is already served by "
                        f"'{existing.get('provider')}'",
                        "merge_possible": True,
                        "existing_provider": existing.get("provider"),
                    },
                    status_code=409,
                ),
                False,
            )
        _to_multi_provider_entry(document, name, provider, body)
        return None, True
    if (
        isinstance(existing, dict)
        and body.get("upstream_model") is not None
        and (
            lane_key(provider, body.get("upstream_model"))
            != lane_key(existing.get("provider", ""), existing.get("upstream_model"))
        )
    ):
        # The same provider, a different upstream model: that is a second lane,
        # not an edit of the first one.  Silently replacing the entry would
        # drop the lane the model already serves.
        if not (body.get("merge") or add_lane):
            return _second_lane_confirmation(name, provider, existing), False
        _to_multi_provider_entry(document, name, provider, body)
        return None, True
    if (
        add_lane
        and isinstance(existing, dict)
        and lane_key(provider, body.get("upstream_model"))
        != lane_key(provider, existing.get("upstream_model"))
    ):
        # The editor's own lane add: the lane names no upstream (it serves the
        # model's name), which no branch above can tell from an edit.  The
        # single-provider entry becomes a ``providers[]`` entry rather than
        # being rewritten, so the lane it already serves keeps its upstream.
        _to_multi_provider_entry(document, name, provider, body)
        return None, True
    document.set_model(
        name,
        provider,
        upstream_model=body.get("upstream_model") or None,
        fields=_model_fields(body, existing if isinstance(existing, dict) else None),
    )
    return None, False


async def put_model(request: Any, **kwargs: Any) -> Response:
    """Add or update a model routing entry."""
    name = request.path_params["name"]

    body, err = parse_json_body(request)
    if err:
        return err

    retired = retired_type_error(body)
    if retired is not None:
        return retired

    provider = body.get("provider")
    if not provider:
        return JSONResponse({"error": "'provider' is required"}, status_code=400)

    merged = False
    merge_summary: dict[str, Any] | None = None

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        # Validate that the provider exists.  A model may name a compiled
        # group channel or a group's typed face, which the raw ``providers``
        # section does not hold.
        if document.runtime_provider_entry(provider) is None:
            return JSONResponse(
                {"error": f"Provider '{provider}' not found in config"},
                status_code=400,
            )

        # Handle rename: move the old entry, or merge into the existing model
        rename_from = body.get("rename_from")
        if rename_from and rename_from != name:
            if not document.has_model(rename_from):
                return JSONResponse(
                    {"error": f"Original model '{rename_from}' not found"},
                    status_code=404,
                )
            if document.has_model(name):
                merge_summary = {}
                merge_err = _handle_rename_merge(
                    document, name, rename_from, body, provider, merge_summary
                )
                if merge_err is not None:
                    return merge_err
                # Merge succeeded — commit and let response be built after
                merged = True
                ctx.commit()
            else:
                # Move the entry whole: a delete plus a fresh write would
                # rebuild it from the single lane the editor named and lose
                # every other lane on a multi-provider model.
                document.rename_model(rename_from, name)

        if not merged:
            err, merged = _write_model_entry(document, name, provider, body)
            if err is not None:
                return err
            ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    result: dict[str, Any] = {
        "ok": True,
        "model": name,
        "provider": provider,
        "capabilities": body.get("capabilities", ["text"]),
        "models": list(ctx.new_config.models),
        # The entry as stored, so the editor can check that what it sent is
        # what the server kept: a lane it added must appear here.  The answer
        # used to say only `ok`, and a dropped lane still showed "saved".
        "entry": document.model_entry(name),
    }
    if merged:
        result["merged"] = True
        if merge_summary:
            result["merge_result"] = merge_summary
    return JSONResponse(result)


async def delete_model(request: Any, **kwargs: Any) -> Response:
    """Remove a model routing entry."""
    name = request.path_params["name"]

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        if not document.has_model(name):
            return JSONResponse({"error": f"Model '{name}' not found"}, status_code=404)

        document.delete_model(name)
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    return JSONResponse(
        {
            "ok": True,
            "deleted": name,
            "models": list(ctx.new_config.models),
        }
    )
