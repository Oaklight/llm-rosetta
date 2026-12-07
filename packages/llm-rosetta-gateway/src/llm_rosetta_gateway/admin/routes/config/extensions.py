"""Extensions: install declaration, installed extensions and their switches.

``GET/PUT /admin/api/config/extensions`` reads and writes the canonical
``extensions.sources`` and ``extensions.install`` declarations.  ``GET
/admin/api/extensions`` lists what core found and what is installed: the
state and reason of each, the shims and transports it provides, the external
programs it drives and the extensions it still needs.  The listing is read-only;
the one write is ``POST /admin/api/extensions/<id>/install-cli``, which installs
a program the extension declares at the version its manifest pins (#1820).

The extensions themselves are managed here too (#1829): the plan of a removal,
the removal (with the programs the extension installed), the update check
against the manifest sources and the update.  Each write is recorded in the ops
log, and each one that changes what is installed reloads the shims.

The enable switch (#1923) is the one write that does not touch the installed
files: it records the id in ``extensions.disabled``, so the extension stays on
the host and its shims and transports stop resolving until it is switched back
on.  An enable reloads with ``force_shims=True`` because the loader has to run
again to register what a disable dropped.
"""

from __future__ import annotations

import asyncio
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import (
    ExtensionInstallRefused,
    admin_context,
    catalogue,
)

from .._shared import (
    _get_config_io,
    _get_config_path,
    _reload_gateway_config,
    config_mutate,
    parse_json_body,
)


def _extension_status(request: Any) -> dict[str, Any]:
    """The last shim load report, in the shape the settings pane reads."""
    report = admin_context(request).shim_source_report()
    if report is None:
        return {
            "sources": [],
            "total_shims": 0,
            "rebuilt_at": 0.0,
            "failure_count": 0,
        }
    return report.to_dict()


async def get_extension_config(request: Any) -> Response:
    """Read the canonical ``extensions`` section and the last load report.

    Returns:
        ``{"extensions": {"sources", "install", "disabled"}, "status": ...}``.
        The disabled ids are read here so the panel can compose the effective
        state, but this route never writes them: that is the enable switch's
        own record.
    """
    config_path = _get_config_path(request)
    try:
        raw = _get_config_io(request).load_raw(config_path)
    except Exception as exc:  # noqa: BLE001 - the page must still render
        return JSONResponse(
            {"error": f"Cannot read extensions: {exc}"}, status_code=500
        )
    section = raw.get("extensions")
    if not isinstance(section, dict):
        section = {}
    return JSONResponse(
        {
            "extensions": {
                "sources": section.get("sources", []),
                "install": section.get("install", []),
                "disabled": section.get("disabled", []),
            },
            "status": _extension_status(request),
        }
    )


def _merge_extension_section(
    existing: dict[str, Any] | None, body: dict[str, Any]
) -> dict[str, Any]:
    """Apply a PUT body to the declared section with the route's write rules."""
    section = dict(existing or {})
    for key in ("sources", "install"):
        if key not in body or body[key] is None:
            continue
        if body[key]:
            section[key] = body[key]
        else:
            section.pop(key, None)
    return section


def _validate_extension_config_put(
    body: dict[str, Any],
    existing: dict[str, Any] | None,
    config_path: str,
    shims_section: Any,
) -> tuple[dict[str, Any] | None, Response | None]:
    """Reject an extensions PUT by validating the section it would write."""
    extra = set(body) - {"sources", "install"}
    if extra:
        return None, JSONResponse(
            {
                "error": "Only 'sources' and 'install' may be given; "
                "'disabled' is written by the enable switch",
                "reason": "bad_body",
            },
            status_code=400,
        )
    for key in ("sources", "install"):
        if body.get(key) is not None and not isinstance(body[key], list):
            return None, JSONResponse(
                {"error": f"'{key}' must be an array"}, status_code=400
            )
    section = _merge_extension_section(existing, body)
    try:
        catalogue().resolve_source_config(
            section,
            config_path,
            shims_section=shims_section if isinstance(shims_section, dict) else None,
        )
    except ValueError as exc:
        return None, JSONResponse({"error": str(exc)}, status_code=400)
    return section, None


async def put_extension_config(request: Any) -> Response:
    """Replace the declared extension sources and install selectors.

    The body carries ``sources`` and/or ``install``; an omitted or null key is
    left alone, and an empty array clears the declaration.  The merged section
    is validated before anything is written, so a selector that loses its
    source is refused instead of breaking the next load.  ``disabled`` is
    never written here, so changing a source cannot silently enable a shim an
    operator switched off.
    """
    body, error = parse_json_body(request)
    if error is not None:
        return error
    if not isinstance(body, dict):
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

    config_path = _get_config_path(request)
    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        existing = ctx.data.get("extensions")
        if existing is not None and not isinstance(existing, dict):
            return JSONResponse(
                {"error": "'extensions' in the config is not an object"},
                status_code=400,
            )
        section, validation_error = _validate_extension_config_put(
            body, existing, config_path, ctx.data.get("shims")
        )
        if validation_error is not None:
            return validation_error
        if section:
            ctx.data["extensions"] = section
        else:
            ctx.data.pop("extensions", None)
        ctx.commit()

    if ctx.error:
        return ctx.error
    return JSONResponse(
        {
            "ok": True,
            "extensions": ctx.data.get("extensions", {}),
            "status": _extension_status(request),
        }
    )


async def get_extensions(request: Any) -> Response:
    """List every extension, loaded or not.

    Returns:
        ``{"extensions": [...]}``; each record is documented on
        :meth:`llm_rosetta_gateway.admin_api.AdminExtensions.extension_listing`.
    """
    loop = asyncio.get_running_loop()
    try:
        rows = await loop.run_in_executor(
            None, admin_context(request).extension_listing
        )
    except Exception as exc:  # noqa: BLE001 - the page must still render
        return JSONResponse(
            {"error": f"Cannot list the extensions: {exc}"}, status_code=500
        )
    return JSONResponse({"extensions": rows})


async def post_extension_install_cli(request: Any, ext_id: str) -> Response:
    """Install a program the extension declares, at the version it pins.

    The body may hold only ``program`` (a name; optional when the extension has
    one installable program).  Nothing else is read: no version, URL, checksum
    or command comes from the request.

    Returns:
        ``{"extension", "program", "state", "version", "found"}`` on success;
        ``{"error", "reason"}`` with 400, 404, 409 or 502 otherwise.
    """
    body, error = parse_json_body(request)
    if error is not None:
        return error
    if not isinstance(body, dict) or set(body) - {"program"}:
        return JSONResponse(
            {"error": "Only 'program' may be given", "reason": "bad_body"},
            status_code=400,
        )
    program = body.get("program")
    if program is not None and not isinstance(program, str):
        return JSONResponse(
            {"error": "'program' must be a string", "reason": "bad_body"},
            status_code=400,
        )
    try:
        result = await admin_context(request).install_extension_cli(ext_id, program)
    except ExtensionInstallRefused as exc:
        return JSONResponse(
            {"error": exc.message, "reason": exc.reason}, status_code=exc.status
        )
    return JSONResponse(result)


def _refusal(exc: ExtensionInstallRefused) -> Response:
    return JSONResponse(
        {"error": exc.message, "reason": exc.reason}, status_code=exc.status
    )


def _bad_body(message: str) -> Response:
    return JSONResponse({"error": message, "reason": "bad_body"}, status_code=400)


async def _reload_shims(request: Any) -> str | None:
    """Re-register the shims after the installed extensions changed.

    Returns:
        ``None`` on success, else one sentence: the files changed, so a failed
        reload is reported to the operator, never swallowed.
    """
    try:
        await _reload_gateway_config(
            request, _get_config_path(request), force_shims=True
        )
    except Exception as exc:  # noqa: BLE001 - reported in the answer
        return f"shim reload failed: {exc}"
    return None


async def get_extension_removal_plan(request: Any, ext_id: str) -> Response:
    """Say what removing the extension deletes and keeps, changing nothing.

    Returns:
        The plan (see
        :meth:`llm_rosetta_gateway.admin_api.AdminExtensions.extension_removal_plan`),
        or 404 for an extension that is not installed.
    """
    loop = asyncio.get_running_loop()
    plan = await loop.run_in_executor(
        None, admin_context(request).extension_removal_plan, ext_id
    )
    if plan is None:
        return JSONResponse(
            {"error": f"no extension {ext_id!r}", "reason": "unknown_extension"},
            status_code=404,
        )
    return JSONResponse(plan)


async def post_extension_remove(request: Any, ext_id: str) -> Response:
    """Remove the extension and the programs it installed, then reload the shims.

    The body may hold only ``replace`` (a boolean that marks the removal as the
    first half of a replacement, for the audit record).

    Returns:
        ``{"extension", "deleted", "failed", "reload_error"}`` on success;
        ``{"error", "reason"}`` with 404, 409 or 502 otherwise.
    """
    body, error = parse_json_body(request)
    if error is not None:
        return error
    if not isinstance(body, dict) or set(body) - {"replace"}:
        return _bad_body("Only 'replace' may be given")
    replace = body.get("replace", False)
    if not isinstance(replace, bool):
        return _bad_body("'replace' must be a boolean")
    try:
        result = await admin_context(request).remove_extension(ext_id, replace=replace)
    except ExtensionInstallRefused as exc:
        return _refusal(exc)
    result["reload_error"] = await _reload_shims(request)
    return JSONResponse(result)


async def post_extension_enabled(request: Any, ext_id: str) -> Response:
    """Switch one installed extension on or off, whatever its origin.

    The body holds only ``enabled`` (a boolean).  The record is
    ``extensions.disabled`` in the config, written through ``config_mutate``;
    a disable takes effect on that reload, and an enable forces the shim
    loader to run so the shims a disable dropped are registered again.  The
    installed files are not touched: a row the panel cannot remove can still
    be put away.

    Returns:
        ``{"ok": True, "extension", "enabled", "disabled", "reload_error"}``;
        ``{"error", "reason"}`` with 400 or 404 otherwise.
    """
    body, error = parse_json_body(request)
    if error is not None:
        return error
    if not isinstance(body, dict) or set(body) != {"enabled"}:
        return _bad_body("Only 'enabled' may be given")
    enabled = body["enabled"]
    if not isinstance(enabled, bool):
        return _bad_body("'enabled' must be a boolean")

    loop = asyncio.get_running_loop()
    known = await loop.run_in_executor(None, catalogue().extension_exists, ext_id)
    if not known:
        return JSONResponse(
            {"error": f"no extension {ext_id!r}", "reason": "unknown_extension"},
            status_code=404,
        )

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        section = ctx.data.setdefault("extensions", {})
        if not isinstance(section, dict):
            return _bad_body("'extensions' in the config is not an object")
        current = list(section.get("disabled") or [])
        if enabled:
            current = [item for item in current if item != ext_id]
        elif ext_id not in current:
            current.append(ext_id)
        if current:
            section["disabled"] = current
        else:
            section.pop("disabled", None)
        if not section:
            ctx.data.pop("extensions", None)
        ctx.commit()

    if ctx.error:
        return ctx.error

    reload_error = None
    if enabled:
        # A plain reload applies the record but never re-runs the loader, so
        # the extension's shims would stay unregistered until a restart.
        reload_error = await _reload_shims(request)
    disabled = list((ctx.data.get("extensions") or {}).get("disabled") or [])
    return JSONResponse(
        {
            "ok": True,
            "extension": ext_id,
            "enabled": enabled,
            "disabled": disabled,
            "reload_error": reload_error,
        }
    )


async def post_extension_check_updates(request: Any) -> Response:
    """Compare the installed extensions with the manifest sources.

    The body may hold only ``ids`` (a list of extension ids; every extension by
    default).  The sources are read again, not from the cache.

    Returns:
        ``{"updates": [...]}``; see
        :meth:`llm_rosetta_gateway.admin_api.AdminExtensions.check_extension_updates`.
    """
    body, error = parse_json_body(request)
    if error is not None:
        return error
    if not isinstance(body, dict) or set(body) - {"ids"}:
        return _bad_body("Only 'ids' may be given")
    ids = body.get("ids")
    if ids is not None and not (
        isinstance(ids, list) and all(isinstance(i, str) for i in ids)
    ):
        return _bad_body("'ids' must be a list of strings")
    config = admin_context(request).served_config()
    report = admin_context(request).shim_source_report()
    try:
        updates = await admin_context(request).check_extension_updates(
            config, report, ids
        )
    except Exception as exc:  # noqa: BLE001 - the answer says why, never silent
        return JSONResponse(
            {"error": f"The update check failed: {exc}", "reason": "failed"},
            status_code=502,
        )
    return JSONResponse({"updates": updates})


async def post_extension_update(request: Any, ext_id: str) -> Response:
    """Install the newest release (or ``version``) of the extension, then reload.

    The body may hold only ``version`` (one the extension's source publishes).

    Returns:
        ``{"extension", "before", "after", "reload_error"}`` on success;
        ``{"error", "reason"}`` with 400, 404, 409 or 502 otherwise.
    """
    body, error = parse_json_body(request)
    if error is not None:
        return error
    if not isinstance(body, dict) or set(body) - {"version"}:
        return _bad_body("Only 'version' may be given")
    version = body.get("version")
    if version is not None and not isinstance(version, str):
        return _bad_body("'version' must be a string")
    config = admin_context(request).served_config()
    report = admin_context(request).shim_source_report()
    try:
        result = await admin_context(request).update_extension(
            ext_id, config, report, version
        )
    except ExtensionInstallRefused as exc:
        return _refusal(exc)
    result["reload_error"] = await _reload_shims(request)
    return JSONResponse(result)
