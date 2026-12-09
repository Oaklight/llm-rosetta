"""Bulk add: merge providers into model entries, then create them."""

from __future__ import annotations

from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response

from .._shared import (
    retired_type_error,
    config_mutate,
    parse_json_body,
)


def _add_new_models(
    document: Any,
    models_to_add: list[str],
    provider: str,
    prefix: str,
    upstream_map: dict[str, str],
    body: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Add new model entries through the document layer.

    Returns (added, skipped) display name lists.
    """
    added: list[str] = []
    skipped: list[str] = []
    for model_id in models_to_add:
        display_name = f"{prefix}{model_id}" if prefix else model_id
        if document.has_model(display_name):
            skipped.append(display_name)
            continue
        model_type = body.get("type", "llm")
        fields: dict[str, Any] = {
            "capabilities": body.get("capabilities", ["text", "vision", "tools"]),
        }
        if model_type != "llm":
            fields["type"] = model_type
        document.set_model(
            display_name,
            provider,
            upstream_model=_lane_upstream(model_id, prefix, upstream_map),
            fields=fields,
        )
        added.append(display_name)
    return added, skipped


def _lane_upstream(
    model_id: str, prefix: str, upstream_map: dict[str, str]
) -> str | None:
    """The upstream model a bulk lane asks for, or ``None`` for the model name.

    A mapped id wins; a prefix means the request names the vendor's model with
    it, so the unprefixed id is the upstream.  Neither means the lane serves
    the model's own name.
    """
    mapped = upstream_map.get(model_id)
    if mapped:
        return mapped
    return model_id if prefix else None


#: What identifies one candidate lane: the provider and the upstream model it
#: asks for.  Two lanes of one provider are two candidates; the same pair is
#: one candidate written twice.  Mirrors
#: :attr:`~llm_rosetta_gateway.routing.strategy.ProviderEntry.key`.
Lane = tuple[str, str | None]


def lane_key(name: str, upstream: Any) -> Lane:
    """The identity of one lane.  An absent and an empty upstream are one."""
    return (name, upstream or None)


def _lane_keys(entry: Any) -> list[Lane]:
    """The lanes a model entry already lists, in declared order."""
    if isinstance(entry, str):
        return [lane_key(entry, None)]
    if not isinstance(entry, dict):
        return []
    if "providers" in entry:
        return [
            lane_key(p, None)
            if isinstance(p, str)
            else lane_key(p.get("name", ""), p.get("upstream_model"))
            for p in entry["providers"]
        ]
    if "provider" in entry:
        return [lane_key(entry["provider"], entry.get("upstream_model"))]
    return []


def _merge_outcome(existing: Any, lane: Lane) -> str:
    """Say what adding *lane* to *existing* would do.

    A merge that adds nothing is not a no-op the caller may ignore: in the
    rename flow the caller deletes the source model afterwards, so a silent
    skip loses a model.  Deciding here, without mutating, lets the handler
    offer the merge only when it can happen and refuse it otherwise.

    The decision is per **lane**, not per provider: one provider may serve
    several upstream models, and only the same ``(provider, upstream_model)``
    pair twice is a duplicate.

    Returns:
        ``"merged"`` when the entry can take the lane (a new provider, or a
        second lane of one already listed), ``"skipped"`` when that exact lane
        is already there, or ``"ignored"`` when the entry is not a shape that
        can hold a provider list.
    """
    if isinstance(existing, str):
        return "skipped" if lane_key(existing, None) == lane else "merged"
    if not isinstance(existing, dict):
        return "ignored"
    if "providers" in existing:
        return "skipped" if lane in _lane_keys(existing) else "merged"
    if "provider" in existing:
        existing_lane = lane_key(existing["provider"], existing.get("upstream_model"))
        return "skipped" if existing_lane == lane else "merged"
    return "ignored"


def _merge_provider_into_model(
    document: Any,
    display_name: str,
    new_provider_entry: dict[str, Any],
    capabilities: list[str],
) -> str:
    """Merge a provider entry into an existing model, converting to multi-provider.

    The document layer owns the conversion and the duplicate check.

    Returns:
        ``"merged"`` when the provider was added, ``"skipped"`` when the entry
        already routes through it, or ``"ignored"`` when the entry cannot hold
        a provider list.
    """
    return document.add_lane(
        display_name,
        new_provider_entry["name"],
        upstream=new_provider_entry.get("upstream_model"),
        weight=new_provider_entry.get("weight", 1),
        string_capabilities=capabilities,
    )


def _append_provider_to_model(
    document: Any,
    display_name: str,
    provider: str,
    model_id: str,
    prefix: str,
    upstream_map: dict[str, str],
    capabilities: list[str],
    upstream: str | None = None,
) -> str:
    """Append a lane to an existing model entry.

    Returns "appended", "skipped", or "ignored".  A provider may appear more
    than once; only the same ``(provider, upstream_model)`` pair is a skip.
    The document layer owns the lane shape and the conversion.
    """
    target = upstream or _lane_upstream(model_id, prefix, upstream_map)
    outcome = document.add_lane(
        display_name,
        provider,
        upstream=target,
        weight=1,
        string_capabilities=capabilities,
    )
    # The document's vocabulary calls an added lane "merged"; this helper and
    # its callers have always called that "appended".
    return "appended" if outcome == "merged" else outcome


async def bulk_add_models(request: Any) -> Response:
    """Bulk-add multiple models for a given provider."""
    body, err = parse_json_body(request)
    if err:
        return err

    retired = retired_type_error(body)
    if retired is not None:
        return retired

    provider = body.get("provider")
    models_to_add: list[str] = body.get("models", [])
    models_to_append: list[str] = body.get("models_append", [])
    prefix = body.get("prefix", "")
    upstream_map: dict[str, str] = body.get("upstream_map", {})

    if not provider or (not models_to_add and not models_to_append):
        return JSONResponse(
            {
                "error": (
                    "'provider' and at least one of 'models'/'models_append' required"
                )
            },
            status_code=400,
        )

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error
        document = ctx.document
        assert document is not None

        # Validate provider exists
        if document.provider_entry(provider) is None:
            return JSONResponse(
                {"error": f"Provider '{provider}' not found"}, status_code=400
            )

        added, skipped = _add_new_models(
            document,
            models_to_add,
            provider,
            prefix,
            upstream_map,
            body,
        )

        # Append provider to existing models (multi-provider support)
        appended: list[str] = []
        ignored: list[str] = []
        for model_id in models_to_append:
            display_name = f"{prefix}{model_id}" if prefix else model_id
            if not document.has_model(display_name):
                continue
            result = _append_provider_to_model(
                document,
                display_name,
                provider,
                model_id,
                prefix,
                upstream_map,
                body.get("capabilities", ["text", "vision", "tools"]),
            )
            if result == "appended":
                appended.append(display_name)
            elif result == "skipped":
                skipped.append(display_name)
            elif result == "ignored":
                # The entry is neither a provider name nor an object with one,
                # so there is no lane to add.  Say so instead of reporting a
                # batch that silently did nothing for this name.
                ignored.append(display_name)

        if not added and not appended:
            response: dict[str, Any] = {
                "ok": True,
                "added": [],
                "appended": [],
                "skipped": skipped,
                "ignored": ignored,
            }
            if not ignored:
                response["message"] = "All models already exist"
            return JSONResponse(response)

        ctx.commit()

    if ctx.error:
        return ctx.error
    assert ctx.new_config is not None

    return JSONResponse(
        {
            "ok": True,
            "added": added,
            "appended": appended,
            "skipped": skipped,
            "ignored": ignored,
            "models": list(ctx.new_config.models),
        }
    )
