"""Provider CRUD: create, update, delete, toggle, rename-merge."""

from __future__ import annotations

import logging
import os
import shutil
import time
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import admin_context, catalogue
from llm_rosetta.api import get_shim

from .._shared import (
    _build_provider_entry,
    _config_preflight_error,
    _handle_provider_rename,
    _shim_ships_credential_command,
    _shim_ships_credential_exchange,
    config_mutate,
    optional_enabled,
    parse_json_body,
)
from .payload import _get_gateway_config

from .bulk import Lane, lane_key

logger = logging.getLogger("llm-rosetta-gateway")


def _remove_profile(path: str, report: dict[str, Any]) -> None:
    if not os.path.isdir(path):
        return
    try:
        shutil.rmtree(path)
    except OSError as exc:
        report["warnings"].append(f"could not remove the old profile {path!r}: {exc}")
        return
    report["removed"].append(path)


def _managed_paths(pinfo: Any) -> dict[str, str]:
    """The profile directories the gateway owns for one built provider.

    The builder already decided which paths are the gateway's (a managed
    ``<data>/acp/<entry>`` and, for a shim exchange, ``<data>/shim-auth/<entry>``)
    and left an operator's own ``acp.home`` out.  Reading that decision keeps
    the lifecycle from guessing a path from raw config, and keeps this module
    free of a config import.
    """
    paths: dict[str, str] = {}
    if pinfo is None:
        return paths
    for kind, attribute in (
        ("acp", "managed_acp_state_dir"),
        ("auth", "managed_auth_state_dir"),
    ):
        path = getattr(pinfo, attribute, None)
        if path:
            paths[kind] = str(path)
    return paths


def _warn(report: dict[str, Any], message: str) -> None:
    """Keep a lifecycle warning in the response and in the log."""
    report["warnings"].append(message)
    logger.warning("%s", message)


def _empty_directory(path: str) -> bool:
    """Whether *path* is a directory with no entries, so it may be replaced.

    A symlink is never "empty": ``os.rmdir`` on one fails, and a link is
    something an operator made on purpose, so it is set aside like any other
    occupant.
    """
    try:
        if os.path.islink(path):
            return False
        return os.path.isdir(path) and not os.listdir(path)
    except OSError:
        return False


def _set_aside(path: str) -> str:
    """Rename one profile to a timestamped sibling and return the new path.

    A rename target can already exist — an earlier entry of that name, or a
    request that created its lane directory.  Overwriting it would destroy a
    sign-in, and leaving it would keep the renamed entry's own sign-in behind,
    so the occupant is kept under a sibling name an operator can inspect.
    """
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    candidate = f"{path}.superseded-{stamp}"
    suffix = 1
    while os.path.lexists(candidate):
        candidate = f"{path}.superseded-{stamp}-{suffix}"
        suffix += 1
    shutil.move(path, candidate)
    return candidate


def _make_room(
    new_path: str, old_path: str, report: dict[str, Any]
) -> tuple[bool, str | None]:
    """Clear a rename target; return whether to proceed and what was set aside.

    An empty directory is replaced silently.  A non-empty one is kept as a
    timestamped sibling: the rename must carry its own profile into place, and
    the occupant may still be the only copy of another sign-in.
    """
    if not os.path.lexists(new_path):
        return True, None
    if _empty_directory(new_path):
        try:
            os.rmdir(new_path)
        except OSError as exc:
            _warn(
                report,
                f"could not clear the empty profile {new_path!r}: {exc}; "
                f"the old profile {old_path!r} was left in place",
            )
            return False, None
        return True, None
    try:
        return True, _set_aside(new_path)
    except OSError as exc:
        _warn(
            report,
            f"could not set aside the existing profile {new_path!r}: {exc}; "
            f"the old profile {old_path!r} was left in place",
        )
        return False, None


def _move_profile(
    old_path: str,
    new_path: str,
    kept_at: str | None,
    report: dict[str, Any],
) -> bool:
    """Move one profile into place, restoring what was set aside on failure."""
    try:
        os.makedirs(os.path.dirname(new_path), exist_ok=True)
        shutil.move(old_path, new_path)
    except OSError as exc:
        if kept_at is not None:
            try:
                shutil.move(kept_at, new_path)
            except OSError:
                pass
        _warn(
            report,
            f"could not move the profile {old_path!r} to {new_path!r}: {exc}",
        )
        return False
    report["moved"].append({"from": old_path, "to": new_path})
    if kept_at is not None:
        report["superseded"].append({"profile": new_path, "kept_at": kept_at})
        _warn(
            report,
            f"the new profile {new_path!r} already existed; it was kept as "
            f"{kept_at!r} and the old profile {old_path!r} was moved into place",
        )
    return True


def _relocate_profiles(
    *,
    old_info: Any,
    new_info: Any | None,
    remove: bool = False,
) -> dict[str, Any]:
    """Move a renamed entry's profile, or remove a deleted entry's.

    Only gateway-managed directories are touched.  A delete (``remove=True``,
    the delete route) removes them.  A rename moves the ones the new entry
    still owns; a profile the new entry no longer owns — it was disabled in
    the same save, switched away from the lane, or now names a profile of its
    own — is left on disk with a warning.  A rename must never delete a
    sign-in: disabling an entry or switching its lane may be temporary, and
    the profile is what makes switching back cheap.

    When the target name already has a profile, that profile is set aside to
    ``<path>.superseded-<stamp>`` and the old profile is moved into place.
    A rename carries the entry's sign-in with it; the earlier warning-only
    behaviour left the login under the old name, so the panel said the new
    entry needed authentication right after a successful sign-in.
    """
    report: dict[str, Any] = {
        "moved": [],
        "removed": [],
        "superseded": [],
        "warnings": [],
    }
    old_paths = _managed_paths(old_info)
    if remove:
        for old_path in old_paths.values():
            _remove_profile(old_path, report)
        return report

    new_paths = _managed_paths(new_info) if new_info is not None else {}
    for kind, old_path in old_paths.items():
        if not os.path.isdir(old_path):
            continue
        new_path = new_paths.get(kind)
        if not new_path:
            _warn(
                report,
                f"the renamed entry no longer owns a managed {kind} profile; "
                f"{old_path!r} was kept",
            )
            continue
        if os.path.abspath(old_path) == os.path.abspath(new_path):
            continue
        ready, kept_at = _make_room(new_path, old_path, report)
        if ready:
            _move_profile(old_path, new_path, kept_at, report)
    return report


async def _close_lane_processes(request: Any, names: list[str]) -> None:
    """Drop the agent processes bound to a renamed or deleted entry."""
    transports = list(admin_context(request).transports().values())
    seen: set[int] = set()
    for transport in transports:
        if id(transport) in seen:
            continue
        seen.add(id(transport))
        close = getattr(transport, "aclose_provider", None)
        if not callable(close):
            continue
        for name in names:
            try:
                await close(name)
            except Exception:  # noqa: BLE001 - the config change already won
                logger.debug("could not close the lane for %r", name, exc_info=True)


def _missing_provider_fields_error(
    body: dict[str, Any],
    api_key: str,
    base_url: str,
    resolve_name: str,
    existing_providers: dict[str, Any],
) -> Response | None:
    """Refuse a body that names no usable connection, if it does not.

    A shim can supply the connection defaults, so neither field is mandatory
    when the selected type is one: the shim's base_url, and — for a keyless
    shim (free resource) — no credential at all.  A non-LLM endpoint shim
    (``embeddings_shim``, …) counts too, so a provider defined only by that
    shim needs no duplicated credentials.
    """
    shims = [get_shim(body.get("type") or resolve_name)]
    for desc in catalogue().model_types():
        if desc.is_llm or not desc.config_shim_key:
            continue
        # The endpoint block first, the flat key after it — the runtime's own
        # order.  Reading only the flat key made an entry the v5 fold had
        # already moved unsaveable: the shim that supplies its connection was
        # no longer where this looked, and the save answered 400 asking for a
        # base_url the operator had never typed (#1595 review).
        named = catalogue().face_value(body, desc.config_shim_key, desc.name)
        shims.append(get_shim(named or ""))
    shim_base = any(s is not None and s.connection.base_url for s in shims)
    keyless_ok = any(s is not None and s.connection.keyless for s in shims)
    # A shim that ships ``auth.py`` mints the credential itself, so the
    # operator has no key to type here either.
    shim_exchange_ok = any(_shim_ships_credential_exchange(s) for s in shims)
    # The argv form of the same declaration: the shim's own command is the
    # credential source, so an empty key is the correct body.
    shim_command_ok = any(_shim_ships_credential_command(s) for s in shims)
    # A provider that mints its credential from a command stores no key — the
    # two sources are mutually exclusive, so demanding one here made every
    # ``token_command`` provider unsaveable from the panel: the editor
    # legitimately sends an empty key and the save came back 400.
    token_command = body.get("token_command")
    if token_command is None and resolve_name in existing_providers:
        token_command = existing_providers[resolve_name].get("token_command")
    missing = []
    if not base_url and not shim_base:
        missing.append("base_url")
    if (
        not api_key
        and not keyless_ok
        and not token_command
        and not shim_exchange_ok
        and not shim_command_ok
    ):
        missing.append("api_key")
    if not missing:
        return None
    # The editor has no key box for a command provider, so "missing api_key"
    # names a field the operator cannot see.  When the save just cleared the
    # command, say what the save would leave behind — and still name any other
    # missing field, so clearing the command and the base_url together does
    # not hide the second problem.
    clearing = "token_command" in body and not body.get("token_command")
    if clearing and "api_key" in missing:
        message = (
            "This provider would have no credential: the token command is "
            "empty and no API key is set."
        )
        others = [field for field in missing if field != "api_key"]
        if others:
            message += f" Missing required field(s): {', '.join(others)}."
        return JSONResponse({"error": message}, status_code=400)
    return JSONResponse(
        {"error": f"Missing required field(s): {', '.join(missing)}"},
        status_code=400,
    )


async def put_provider(request: Any, **kwargs: Any) -> Response:
    """Add or update a provider entry."""
    name = request.path_params["name"]

    body, err = parse_json_body(request)
    if err:
        return err

    api_key = body.get("api_key", "")
    base_url = body.get("base_url", "")

    current_config = _get_gateway_config(request)
    resolved_data_dir = getattr(current_config, "data_dir", None)
    current_pinfo = (
        current_config.providers.get(body.get("rename_from") or name)
        if current_config is not None
        else None
    )

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        existing_providers = ctx.data.get("providers", {})
        resolve_name = body.get("rename_from", name) or name

        # When api_key is omitted/empty and we're editing, keep the existing key
        if not api_key and resolve_name in existing_providers:
            api_key = existing_providers[resolve_name].get("api_key", "")
        # ...unless the editor switched away from the static key, which asks
        # for the stored one to be removed.  The save then has to be judged on
        # the credential it will actually leave behind, not on the old key.
        if body.get("clear_api_key") is True:
            api_key = ""

        missing_err = _missing_provider_fields_error(
            body, api_key, base_url, resolve_name, existing_providers
        )
        if missing_err is not None:
            return missing_err

        try:
            provider_entry = _build_provider_entry(
                body, api_key, base_url, existing_providers, resolve_name
            )
        except ValueError as exc:
            # A declared setup input the entry cannot hold: refused before it
            # reaches the config file, with the field named.
            return JSONResponse({"error": str(exc)}, status_code=400)

        # Handle rename: the document rewrites the old entry and every model
        # reference to it in one place.
        rename_from = body.get("rename_from")
        if rename_from and rename_from != name:
            rename_err = _handle_provider_rename(document, rename_from, name)
            if rename_err is not None:
                return rename_err

        document.set_provider(name, provider_entry)

        # Write only what the loader will accept.  Saving first and reloading
        # second left a rejected document on disk, and the next process start
        # failed on it; this turns that 500 into a 400 that writes nothing.
        load_error = _config_preflight_error(ctx.data, resolved_data_dir)
        if load_error is not None:
            return JSONResponse({"error": load_error}, status_code=400)

        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    renamed = bool(body.get("rename_from") and body.get("rename_from") != name)
    profile_report: dict[str, Any] | None = None
    if renamed:
        new_pinfo = ctx.new_config.providers.get(name)
        # Stop the old lane before its profile moves: a running vendor CLI
        # still holds paths inside that directory and can write to them (or
        # re-create them) after the move, which would leave the renamed entry
        # with a stale skeleton and no sign-in.
        await _close_lane_processes(request, [resolve_name, name])
        profile_report = _relocate_profiles(
            old_info=current_pinfo,
            new_info=new_pinfo,
        )

    result: dict[str, Any] = {
        "ok": True,
        "provider": name,
        "providers": list(ctx.new_config.providers.keys()),
        "provider_warnings": ctx.warnings,
    }
    if profile_report is not None:
        result["profile"] = profile_report
    return JSONResponse(result)


async def delete_provider(request: Any, **kwargs: Any) -> Response:
    """Remove a provider entry."""
    name = request.path_params["name"]

    current_config = _get_gateway_config(request)
    current_pinfo = (
        current_config.providers.get(name) if current_config is not None else None
    )

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        if document.provider_entry(name) is None:
            return JSONResponse(
                {"error": f"Provider '{name}' not found"}, status_code=404
            )

        # Check if any model still references this provider
        referencing = document.models_using_provider(name)

        from .._shared import _qp

        cascade_value = _qp(request, "cascade")
        if cascade_value in ("true", "1", "trim"):
            cascade = "trim"
        elif cascade_value == "delete":
            cascade = "delete"
        else:
            cascade = "refuse"
        if referencing and cascade == "refuse":
            return JSONResponse(
                {
                    "error": f"Cannot delete provider '{name}': referenced by models: {referencing}"
                },
                status_code=409,
            )

        # Cascade: trim the provider's lanes, or delete the affected models
        # whole.  The document layer owns both outcomes and the provider entry.
        removal = document.remove_provider(name, cascade=cascade)
        cascade_deleted = list(removal.deleted_models)
        cascade_trimmed = list(removal.trimmed_models)
        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    profile_report = _relocate_profiles(
        old_info=current_pinfo, new_info=None, remove=True
    )
    await _close_lane_processes(request, [name])

    result: dict[str, Any] = {
        "ok": True,
        "deleted": name,
        "providers": list(ctx.new_config.providers.keys()),
        "profile": profile_report,
    }
    if cascade_deleted:
        result["cascade_deleted_models"] = cascade_deleted
    if cascade_trimmed:
        result["cascade_trimmed_models"] = cascade_trimmed
    return JSONResponse(result)


async def toggle_provider(request: Any, **kwargs: Any) -> Response:
    """Toggle a provider's enabled/disabled state.

    A body of ``{"enabled": bool}`` sets that state instead of flipping the
    current one, so a client that coalesces rapid clicks can send the final
    value once.  An empty body keeps the original flip behaviour.
    """
    name = request.path_params["name"]
    desired, err = optional_enabled(request)
    if err:
        return err
    current_config = _get_gateway_config(request)
    resolved_data_dir = getattr(current_config, "data_dir", None)

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        provider = document.provider_entry(name)
        if not isinstance(provider, dict):
            return JSONResponse(
                {"error": f"Provider '{name}' not found"}, status_code=404
            )

        # Toggle: if currently enabled (or unset → default True), disable;
        # otherwise enable.  A desired state in the body sets it directly.
        currently_enabled = provider.get("enabled", True)
        new_enabled = not currently_enabled if desired is None else desired

        if new_enabled:
            # Remove the key entirely when re-enabling (True is the default).
            # A prior automatic disable is no longer authoritative after an
            # explicit operator action; the next reload will revalidate it.
            provider.pop("enabled", None)
            provider.pop("_auto_disabled", None)
            # Enabling is the moment a broken entry becomes loadable — or
            # fatal.  Validate before the switch is written, not after.
            load_error = _config_preflight_error(ctx.data, resolved_data_dir)
            if load_error is not None:
                return JSONResponse({"error": load_error}, status_code=400)
        else:
            provider["enabled"] = False

        ctx.commit()

    if ctx.error:
        return ctx.error

    warnings = ctx.warnings
    effective_enabled = (
        name in ctx.new_config.providers if ctx.new_config is not None else new_enabled
    )
    response: dict[str, Any] = {
        "ok": True,
        "provider": name,
        "enabled": effective_enabled,
    }
    if warnings:
        response["provider_warnings"] = warnings
    return JSONResponse(response)


def _get_existing_provider_label(existing: Any) -> str:
    """Return a human-readable provider label for an existing model entry."""
    if isinstance(existing, str):
        return existing
    if isinstance(existing, dict) and "providers" in existing:
        names = [
            p if isinstance(p, str) else p.get("name", "")
            for p in existing["providers"]
        ]
        return ", ".join(filter(None, names))
    return existing.get("provider", "") if isinstance(existing, dict) else ""


def _one_provider(entry: Any) -> str:
    """Name one provider leg, with the upstream model it asks for."""
    if isinstance(entry, str):
        return entry
    name = entry.get("name", "")
    upstream = entry.get("upstream_model")
    return f"{name} -> {upstream}" if upstream else name


def _source_upstream(entry: Any, provider: str) -> str | None:
    """The upstream model the source entry asks *provider* for, if it names one.

    The source of a rename-merge may be a bare name, a single-provider entry or
    a provider list; only the leg naming the provider being merged says which
    upstream model the new entry should keep.
    """
    if not isinstance(entry, dict):
        return None
    if "providers" in entry:
        # The same provider may appear on several lanes; the source's upstream
        # is the first *declared* one among them, not the first lane that
        # happens to name the provider and declares nothing.
        for lane in entry["providers"]:
            name = lane if isinstance(lane, str) else lane.get("name", "")
            if name != provider:
                continue
            upstream = None if isinstance(lane, str) else lane.get("upstream_model")
            if upstream:
                return upstream
        return None
    if entry.get("provider") == provider:
        upstream = entry.get("upstream_model")
        return upstream or None
    return None


def _describe_routing(entry: Any) -> str:
    """Name each provider a model entry routes through, with its upstream."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict) and "providers" in entry:
        return ", ".join(_one_provider(p) for p in entry["providers"])
    if isinstance(entry, dict) and "provider" in entry:
        return _one_provider(
            {"name": entry["provider"], "upstream_model": entry.get("upstream_model")}
        )
    return ""


def _rename_merge_conflict(
    name: str,
    rename_from: str,
    provider: str,
    existing: Any,
    outcome: str,
    lane: Lane,
) -> JSONResponse:
    """409 for a rename-merge that could not add the lane.

    The caller deletes the source model once the merge reports success, so a
    merge that adds nothing must refuse instead of reporting while losing a
    model (#1429).  A provider may serve several upstream models, so only the
    same ``(provider, upstream_model)`` pair twice is refused.
    """
    if outcome == "skipped":
        upstream = lane[1]
        target = (
            f"provider '{provider}' to upstream '{upstream}'"
            if upstream
            else f"provider '{provider}'"
        )
        reason = (
            f"Model '{name}' already routes {target}"
            f" ({_describe_routing(existing)}); that lane cannot appear twice"
            " under one model name."
        )
    else:
        routing = _describe_routing(existing) or "unrecognised entry"
        reason = f"Model '{name}' cannot take another provider ({routing})."
    return JSONResponse(
        {
            "error": f"{reason} '{rename_from}' was not merged; both models are unchanged."
        },
        status_code=409,
    )


def _lane_records(lanes: list[Lane]) -> list[dict[str, str | None]]:
    """Serialise lanes for a merge preview payload."""
    return [{"provider": p, "upstream_model": u} for p, u in lanes]


def _rename_merge_lanes(
    document: Any,
    rename_from: str,
    provider: str,
    raw_upstream: Any,
) -> list[Lane]:
    """The lanes a rename-merge carries from *rename_from* into the target.

    Lanes of other providers are kept so a multi-provider source loses
    nothing.  The edited form names one provider; its lane asks for an
    explicit ``upstream_model`` when given, else for the source's own declared
    upstream (or the source model name as the last resort).
    """
    source = document.model_entry(rename_from)
    # A multi-provider source keeps its other providers; the lane for the
    # provider the form names is the one being edited.  A single-provider
    # source is being moved onto the named provider, so its old lane is
    # replaced rather than kept alongside.
    source_lanes = document.entry_lanes(source)
    if isinstance(source, dict) and "providers" in source:
        lanes = [lane for lane in source_lanes if lane[0] != provider]
    else:
        lanes = []
    if raw_upstream is not None:
        # An explicit field means the edited lane asks for this upstream.
        lanes.append(lane_key(provider, raw_upstream))
    else:
        # Omitting the field means "keep what the source lane asked for".
        upstream = _source_upstream(source, provider) or rename_from
        lanes.append(lane_key(provider, upstream))
    seen: set[Lane] = set()
    unique: list[Lane] = []
    for lane in lanes:
        if lane in seen:
            continue
        seen.add(lane)
        unique.append(lane)
    return unique


def _handle_rename_merge(
    document: Any,
    name: str,
    rename_from: str,
    body: dict[str, Any],
    provider: str,
    summary: dict[str, Any] | None = None,
) -> JSONResponse | None:
    """Handle the merge branch of a rename collision.

    Returns a 409 JSONResponse if the merge cannot happen or was not
    requested, or ``None`` after performing the merge (caller should save and
    reload).  A 409 leaves both models untouched.  Every source lane that the
    target does not already have is added; identical ``(provider, upstream)``
    lanes are skipped.  The source alias is deleted only after every addition
    succeeds.  The pre-check and the mutation both go through the document
    layer, so they cannot disagree about which lanes are new.
    """
    existing = document.model_entry(name)
    raw_upstream = body.get("upstream_model")
    lanes = _rename_merge_lanes(document, rename_from, provider, raw_upstream)
    to_add: list[Lane] = []
    duplicates: list[Lane] = []
    for lane in lanes:
        outcome = document.lane_outcome(name, lane[0], lane[1])
        if outcome == "merged":
            to_add.append(lane)
        elif outcome == "skipped":
            duplicates.append(lane)
        else:
            return _rename_merge_conflict(
                name, rename_from, lane[0], existing, outcome, lane
            )
    if not to_add:
        # A merge that adds nothing must refuse instead of deleting the source
        # model (#1429).  Use the first duplicate so the message names the
        # lane that could not appear twice.
        lane = duplicates[0] if duplicates else (provider, raw_upstream or None)
        outcome = "skipped" if duplicates else "ignored"
        return _rename_merge_conflict(
            name, rename_from, lane[0], existing, outcome, lane
        )
    existing_provider = _get_existing_provider_label(existing)
    if not body.get("merge"):
        preview: dict[str, Any] = {
            "target": name,
            "source": rename_from,
            "lanes_to_add": _lane_records(to_add),
            "duplicate_lanes": _lane_records(duplicates),
            "remove_source": rename_from,
            "target_fields_preserved": True,
        }
        return JSONResponse(
            {
                "error": f"Model '{name}' already exists",
                "merge_possible": True,
                "existing_provider": existing_provider,
                "merge_preview": preview,
            },
            status_code=409,
        )
    string_caps = body.get("capabilities", ["text"])
    added: list[Lane] = []
    for p, u in to_add:
        merged = document.add_lane(
            name,
            p,
            upstream=u,
            weight=1,
            string_capabilities=string_caps,
        )
        if merged != "merged":  # defensive: the entry changed shape under us
            return _rename_merge_conflict(
                name, rename_from, p, existing, merged, (p, u)
            )
        added.append((p, u))
    document.delete_model(rename_from)
    if summary is not None:
        summary.update(
            {
                "added_lanes": _lane_records(added),
                "duplicate_lanes": _lane_records(duplicates),
                "removed_source": rename_from,
            }
        )
    return None
