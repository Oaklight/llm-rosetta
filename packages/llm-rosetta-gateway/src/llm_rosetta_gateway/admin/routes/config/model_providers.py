"""Model-to-provider links: weights and removal."""

from __future__ import annotations

import logging
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import catalogue

from .._shared import (
    config_mutate,
    parse_json_body,
)

logger = logging.getLogger("llm-rosetta-gateway")


def _target_lane_error(name: str, provider: str, exc: ValueError) -> Response:
    """Map a lane-resolution refusal from the document layer to HTTP."""
    kind = getattr(exc, "kind", None)
    if kind == "ambiguous_lane":
        return JSONResponse({"error": str(exc)}, status_code=409)
    return JSONResponse(
        {"error": f"Provider '{provider}' not found on model '{name}'"},
        status_code=404,
    )


def _remove_provider_from_entry(
    document: Any,
    name: str,
    provider: str,
    upstream: str | None = None,
) -> Response | None:
    """Remove one lane of *provider* from the model entry *name*.

    Returns a :class:`JSONResponse` error on failure, or ``None`` on success
    (the caller should commit).  The reference rules live in the config
    document layer; this function only maps its outcome to HTTP.
    """
    existing = document.model_entry(name)
    if existing is None:
        return JSONResponse({"error": f"Model '{name}' not found"}, status_code=404)

    try:
        lane = document.resolve_lane(name, provider, upstream)
    except ValueError as exc:
        return _target_lane_error(name, provider, exc)

    single = existing.get("provider") if isinstance(existing, dict) else None
    if isinstance(existing, str) or (isinstance(single, str) and single):
        return _last_lane_refusal(name)

    try:
        removed = document.remove_lane(name, provider, lane[1], exact=True)
    except ValueError as exc:
        if getattr(exc, "kind", None) == "last_lane":
            return _last_lane_refusal(name)
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not removed:
        return JSONResponse(
            {"error": f"Provider '{provider}' not found on model '{name}'"},
            status_code=404,
        )
    return None


def _last_lane_refusal(name: str) -> JSONResponse:
    """The 409 for removing a model's only lane.

    A model entry needs one lane to stay routable.  Removing the last one is
    the model delete action, a different button with its own confirmation, so
    the removal route points at it instead of deleting the model here.
    """
    return JSONResponse(
        {
            "error": f"'{name}' has one lane left; turn it off, or delete "
            "the model instead"
        },
        status_code=409,
    )


def _remove_all_lanes_of_provider(
    document: Any, name: str, provider: str
) -> str | None:
    """Remove every lane of *provider* from the model entry *name*.

    The provider is being deleted, so every lane that names it is unusable.
    The entry survives with its other providers.  The mutation itself lives
    in the config document layer.

    Args:
        document: The reference-aware document, changed in place.
        name: The model entry to trim.
        provider: The provider being removed from the document.

    Returns:
        ``"deleted"`` when the entry named no other lane and is gone;
        ``"trimmed"`` when it kept the lanes that remain; ``None`` when it
        does not name *provider* at all.
    """
    return document.remove_provider_lanes(name, provider)


def _reorder_providers(
    document: Any,
    name: str,
    providers: Any,
) -> Response | None:
    """Put a model's providers in the order given, or say why not.

    The order is the route the selector reads — the first eligible provider of
    an ``ordered`` model, the tie-break of every other strategy — so it is
    written where the route is declared, not kept in the panel.  The document
    layer owns the shape checks and the hidden-lane rule.

    Returns a :class:`JSONResponse` error, or ``None`` on success (the caller
    commits).
    """
    try:
        document.reorder_lanes(name, providers)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return None


async def reorder_model_providers(request: Any, **kwargs: Any) -> Response:
    """Write a multi-provider model's provider order."""
    name = request.path_params["name"]

    body, err = parse_json_body(request)
    if err:
        return err

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        if not document.has_model(name):
            return JSONResponse({"error": f"Model '{name}' not found"}, status_code=404)

        err_resp = _reorder_providers(document, name, body.get("providers"))
        if err_resp is not None:
            return err_resp

        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    return JSONResponse({"ok": True, "model": name, "providers": body.get("providers")})


def _lane_request_fields(
    body: dict[str, Any],
) -> tuple[str, str | None, Response | None]:
    """Read the lane a request addresses: provider, upstream model, error."""
    provider = body.get("provider")
    if not provider:
        return (
            "",
            None,
            JSONResponse({"error": "'provider' is required"}, status_code=400),
        )
    upstream = body.get("upstream_model")
    if upstream is not None and not isinstance(upstream, str):
        return (
            "",
            None,
            JSONResponse(
                {"error": "'upstream_model' must be a string"}, status_code=400
            ),
        )
    return provider, upstream, None


async def remove_model_provider(request: Any, **kwargs: Any) -> Response:
    """Remove a single provider from a multi-provider model entry."""
    name = request.path_params["name"]

    body, err = parse_json_body(request)
    if err:
        return err

    provider, upstream, fields_err = _lane_request_fields(body)
    if fields_err is not None:
        return fields_err

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        if not document.has_model(name):
            return JSONResponse({"error": f"Model '{name}' not found"}, status_code=404)

        err_resp = _remove_provider_from_entry(document, name, provider, upstream)
        if err_resp is not None:
            return err_resp

        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    # The model is never deleted here: the last lane is refused, so a model
    # with lanes left always survives with the lanes that remain.
    result: dict[str, Any] = {
        "ok": True,
        "model": name,
        "removed_provider": provider,
        "removed_upstream_model": upstream,
    }
    result["models"] = list(ctx.new_config.models)
    return JSONResponse(result)


def _validate_weight(raw: Any) -> tuple[int | None, Response | None]:
    """Parse and validate a weight value from a request body.

    Returns ``(weight, None)`` on success or ``(None, error_response)``
    on failure.
    """
    if raw is None:
        return None, None
    try:
        w = int(raw)
    except (TypeError, ValueError):
        return None, JSONResponse(
            {"error": "'weight' must be an integer"}, status_code=400
        )
    if w < 1:
        return None, JSONResponse({"error": "'weight' must be >= 1"}, status_code=400)
    if w > 100:
        return None, JSONResponse({"error": "'weight' must be <= 100"}, status_code=400)
    return w, None


#: Marks "the caller did not send this field", which is not the same as an
#: explicit ``None`` that clears it.
_UNSET: Any = object()


def _apply_single_lane_update(
    document: Any,
    name: str,
    weight: int | None,
    enabled: bool | None,
    capabilities: Any,
    new_provider: str | None,
    new_upstream: str | None,
) -> Response | None:
    """Apply a switch to a single-provider entry, refusing lane-list fields."""
    if new_provider is not None or new_upstream is not None:
        return JSONResponse(
            {"error": "Lanes are only supported for multi-provider models"},
            status_code=400,
        )
    if weight is not None or capabilities is not _UNSET:
        return JSONResponse(
            {"error": "Weights are only supported for multi-provider models"},
            status_code=400,
        )
    if enabled is None:
        return JSONResponse(
            {"error": "One of 'weight', 'enabled' or 'capabilities' is required"},
            status_code=400,
        )
    document.set_model_enabled(name, enabled)
    return None


def _apply_lane_identity(
    document: Any,
    name: str,
    provider: str,
    upstream: str | None,
    lane: Any,
    new_provider: str | None,
    new_upstream: str | None,
) -> tuple[str, Any, Response | None]:
    """Move a lane to a new provider or upstream, or keep it as it was."""
    if new_provider is None and new_upstream is None:
        return provider, lane, None
    target_provider = new_provider or provider
    target_upstream = (upstream if new_upstream is None else new_upstream) or None
    if target_provider == provider and target_upstream == lane[1]:
        return provider, lane, None
    try:
        found = document.set_lane_identity(
            name,
            provider,
            lane[1],
            new_provider=target_provider,
            new_upstream=target_upstream,
        )
    except ValueError as exc:
        status = 409 if getattr(exc, "kind", None) == "duplicate_lane" else 400
        return provider, lane, JSONResponse({"error": str(exc)}, status_code=status)
    if not found:
        return (
            provider,
            lane,
            JSONResponse(
                {"error": f"Provider '{provider}' not found on model '{name}'"},
                status_code=404,
            ),
        )
    return target_provider, (target_provider, target_upstream), None


def _apply_lane_update(
    document: Any,
    name: str,
    provider: str,
    upstream: str | None,
    weight: int | None,
    enabled: bool | None,
    capabilities: Any,
    new_provider: str | None = None,
    new_upstream: str | None = None,
) -> Response | None:
    """Apply one lane's identity, weight, switch or capabilities, or say why not."""
    if not document.has_model(name):
        return JSONResponse({"error": f"Model '{name}' not found"}, status_code=404)
    existing = document.model_entry(name)
    has_lanes = isinstance(existing, dict) and isinstance(
        existing.get("providers"), list
    )
    try:
        lane = document.resolve_lane(name, provider, upstream or None)
    except ValueError as exc:
        return _target_lane_error(name, provider, exc)
    if not has_lanes:
        # A single-provider entry has no lane list: its entry-level switch is
        # the lane's switch, so this writes the model-level flag instead of
        # demanding a rewrite into ``providers[]``.  Weight and capability
        # overrides still need a lane list.
        return _apply_single_lane_update(
            document, name, weight, enabled, capabilities, new_provider, new_upstream
        )
    provider, lane, error = _apply_lane_identity(
        document, name, provider, upstream, lane, new_provider, new_upstream
    )
    if error is not None:
        return error
    try:
        found = document.set_lane_attrs(
            name,
            provider,
            upstream=lane[1],
            weight=weight,
            enabled=enabled,
            capabilities=capabilities,
            set_capabilities=capabilities is not _UNSET,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not found:
        return JSONResponse(
            {"error": f"Provider '{provider}' not found on model '{name}'"},
            status_code=404,
        )
    return None


async def update_model_provider(request: Any, **kwargs: Any) -> Response:
    """Update a provider's attributes (e.g. weight) on a multi-provider model."""
    name = request.path_params["name"]

    body, err = parse_json_body(request)
    if err:
        return err

    provider, upstream, fields_err = _lane_request_fields(body)
    if fields_err is not None:
        return fields_err

    weight, weight_err = _validate_weight(body.get("weight"))
    if weight_err:
        return weight_err

    enabled = body.get("enabled")
    if enabled is not None and not isinstance(enabled, bool):
        return JSONResponse({"error": "'enabled' must be a boolean"}, status_code=400)

    capabilities = body.get("capabilities", _UNSET)
    if capabilities is not _UNSET and not (
        capabilities is None
        or (
            isinstance(capabilities, list)
            and all(isinstance(c, str) for c in capabilities)
        )
    ):
        return JSONResponse(
            {"error": "'capabilities' must be a list of names"}, status_code=400
        )
    # The same vocabulary and the same normalisation the file parser applies,
    # so a value saved here cannot come back as an unknown name later.
    if isinstance(capabilities, list):
        names = [item.strip().lower() for item in capabilities]
        unknown = sorted(set(names) - catalogue().entry_capabilities())
        if unknown:
            return JSONResponse(
                {
                    "error": f"Unknown capabilities: {', '.join(unknown)}; "
                    f"known: {', '.join(sorted(catalogue().entry_capabilities()))}"
                },
                status_code=400,
            )
        capabilities = names

    new_provider = body.get("new_provider")
    if new_provider is not None and (
        not isinstance(new_provider, str) or not new_provider
    ):
        return JSONResponse(
            {"error": "'new_provider' must be a non-empty string"}, status_code=400
        )
    new_upstream = body.get("new_upstream_model")
    if new_upstream is not None and not isinstance(new_upstream, str):
        return JSONResponse(
            {"error": "'new_upstream_model' must be a string"}, status_code=400
        )

    if (
        weight is None
        and enabled is None
        and capabilities is _UNSET
        and new_provider is None
        and new_upstream is None
    ):
        return JSONResponse(
            {"error": "One of 'weight', 'enabled' or 'capabilities' is required"},
            status_code=400,
        )

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        err_resp = _apply_lane_update(
            document,
            name,
            provider,
            upstream,
            weight,
            enabled,
            capabilities,
            new_provider=new_provider,
            new_upstream=new_upstream,
        )
        if err_resp is not None:
            return err_resp

        ctx.commit()

    if ctx.error:
        return ctx.error

    return JSONResponse(
        {
            "ok": True,
            "model": name,
            "provider": new_provider or provider,
            "upstream_model": (new_upstream if new_upstream is not None else upstream),
            "weight": weight,
            "enabled": enabled,
            "capabilities": (None if capabilities is _UNSET else capabilities),
        }
    )
