"""Vendor group registration: a preset to one credential scope with channels.

A vendor ships its group preset as data in the shim tree (the vendor
manifest's ``provider_group:`` block).  This module turns that declaration into
the two documents the config layer already understands:

* a ``provider_groups`` entry — one credential, one channel per declared shim,
  the typed faces that share the same account;
* model entries — each discovered upstream model bound to exactly one channel.

The rules are here rather than in a route so the admin API, a command and a
test all apply the same ones.  No conversion behaviour changes: a channel is an
ordinary provider entry once compiled, and a model is an ordinary single-lane
model entry once bound.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_rosetta.contracts.shim import ProviderGroupPreset


@dataclass(frozen=True)
class RegistrationPlan:
    """What a vendor registration writes, before it touches the document.

    Attributes:
        group_id: The ``provider_groups`` key (the vendor id).
        group: The grouped document entry.
        models: ``{model: (runtime provider id, upstream model or None)}``.
        unbound: Models that were reported by more than one channel, with no
            exact route and no default among them.  They are listed, never
            guessed onto a lane.
    """

    group_id: str
    group: dict[str, Any]
    models: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    unbound: tuple[str, ...] = ()


def group_entry_from_preset(
    preset: ProviderGroupPreset,
    *,
    api_key: str | None = None,
    auth_fields: dict[str, Any] | None = None,
    label: str | None = None,
    enabled_channels: set[str] | None = None,
    channel_overrides: dict[str, dict[str, Any]] | None = None,
    enabled_faces: set[str] | None = None,
) -> dict[str, Any]:
    """Build the grouped document entry a preset declares.

    The credential is written **once**, on the group: every channel and every
    typed face inherits it.  A channel may override endpoint behaviour through
    *channel_overrides*, but never the credential.

    Args:
        preset: The vendor's declaration.
        api_key: The account credential, when the vendor takes one.
        auth_fields: Extra credential inputs (an email, a workspace), when the
            vendor's exchange needs them.
        label: An operator title; the preset's label otherwise.
        enabled_channels: Channels to write enabled; ``None`` writes all.
        channel_overrides: Per-channel endpoint fields (``base_url``,
            ``models_path``, ...).  The credential keys are refused.
        enabled_faces: Typed faces to declare; ``None`` declares all.

    Returns:
        The ``provider_groups.<vendor>`` entry.

    Raises:
        ValueError: An override names an undeclared channel or a credential
            key, or would leave the group with no channel.
    """
    declared = {channel.id for channel in preset.channels}
    overrides = channel_overrides or {}
    if not isinstance(overrides, dict):
        raise ValueError("channel_overrides must be a mapping of channel id to fields")
    unknown = set(overrides) - declared
    if unknown:
        raise ValueError(
            f"channel override names undeclared channel(s) {', '.join(sorted(unknown))}"
        )
    for channel_id, values in overrides.items():
        if not isinstance(values, dict):
            raise ValueError(
                f"channel_overrides.{channel_id} must be a mapping of fields"
            )
    credentials = {
        "api_key",
        "token_command",
        "token_command_env",
        "token_refresh_interval",
        "auth_fields",
    }
    channels: dict[str, Any] = {}
    for channel in preset.channels:
        if enabled_channels is not None and channel.id not in enabled_channels:
            continue
        entry: dict[str, Any] = {"shim": channel.shim}
        for key, value in (overrides.get(channel.id) or {}).items():
            if key in credentials:
                raise ValueError(
                    f"channel {channel.id!r} cannot override the group "
                    f"credential ({key!r}); set it on the group"
                )
            entry[key] = value
        channels[channel.id] = entry
    if not channels:
        raise ValueError("a vendor group needs at least one enabled channel")
    group: dict[str, Any] = {
        "label": label or preset.label,
        "channels": channels,
    }
    if api_key:
        group["api_key"] = api_key
    if auth_fields:
        group["auth_fields"] = dict(auth_fields)
    faces = preset.typed_faces
    if enabled_faces is not None:
        faces = tuple(face for face in faces if face[0] in enabled_faces)
    for model_type, shim in faces:
        group[f"{model_type}_shim"] = shim
    return group


def single_entry_from_preset(
    preset: ProviderGroupPreset,
    *,
    channel: str | None = None,
    api_key: str | None = None,
    auth_fields: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a flat provider entry for one channel of the vendor.

    This is the "single provider" peer of group registration: the operator
    registers the vendor with one concrete wire format, and nothing is
    grouped.

    Args:
        preset: The vendor's declaration.
        channel: The channel id to register; the default channel otherwise.
        api_key: The account credential.
        auth_fields: Extra credential inputs.
        overrides: Endpoint fields (``base_url``, ``models_path``, ...).

    Returns:
        A flat ``providers:`` entry.

    Raises:
        ValueError: The channel is not declared by the preset.
    """
    chosen = channel or preset.default_channel
    match = next((c for c in preset.channels if c.id == chosen), None)
    if match is None:
        raise ValueError(
            f"channel {chosen!r} is not declared by vendor {preset.vendor!r}"
        )
    entry: dict[str, Any] = {"shim": match.shim}
    if api_key:
        entry["api_key"] = api_key
    if auth_fields:
        entry["auth_fields"] = dict(auth_fields)
    for key, value in (overrides or {}).items():
        entry[key] = value
    return entry


def bind_discovered_models(
    preset: ProviderGroupPreset,
    discovered: dict[str, dict[str, Any]],
    *,
    existing: set[str] | None = None,
    enabled_channels: set[str] | None = None,
) -> tuple[dict[str, tuple[str, str | None]], tuple[str, ...]]:
    """Bind each discovered model to exactly one channel.

    Precedence, highest first:

    1. An exact ``model_routes`` entry.  The route is evidence the vendor
       measured for that id on that deployment; it wins even when the lane's
       own listing failed or the id also appears elsewhere.  Matching is exact
       — a new id is never inferred from a prefix.
    2. The only channel that reported the model.
    3. The preset's default channel, when it reported the model.
    4. Nothing: a model reported by several channels with no route and no
       default among them is returned as unbound rather than guessed.

    A model already present in *existing* is never touched, so an operator's
    explicit lane choice survives a re-registration.

    Args:
        preset: The vendor's declaration.
        discovered: ``{channel id: {"models": [...], "upstream_map": {...}}}``.
        existing: Model names the document already defines.
        enabled_channels: Channels the registration actually wrote.  A route
            to any other channel is ineligible, so a model is never bound to
            a provider id that does not exist.

    Returns:
        ``(bound, unbound)`` where *bound* maps a model to
        ``(runtime provider id, upstream model or None)``.
    """
    existing = existing or set()
    enabled = (
        set(enabled_channels)
        if enabled_channels is not None
        else {c.id for c in preset.channels}
    )
    reported: dict[str, list[str]] = {}
    upstream: dict[str, dict[str, str]] = {}
    for channel_id, payload in discovered.items():
        if channel_id not in {c.id for c in preset.channels}:
            continue
        models = payload.get("models") or []
        mapping = payload.get("upstream_map") or {}
        upstream[channel_id] = mapping
        for model in models:
            reported.setdefault(model, []).append(channel_id)
    bound: dict[str, tuple[str, str | None]] = {}
    unbound: list[str] = []
    for model in sorted(reported):
        if model in existing:
            continue
        routed = preset.channel_for(model)
        if routed is not None and routed in enabled:
            channel = routed
        else:
            channels = reported[model]
            if len(channels) == 1:
                channel = channels[0]
            elif preset.default_channel in channels:
                channel = preset.default_channel
            else:
                unbound.append(model)
                continue
        bound[model] = (
            f"{preset.vendor}/{channel}",
            upstream.get(channel, {}).get(model),
        )
    return bound, tuple(unbound)


def plan_registration(
    preset: ProviderGroupPreset,
    *,
    discovered: dict[str, dict[str, Any]] | None = None,
    existing: set[str] | None = None,
    api_key: str | None = None,
    auth_fields: dict[str, Any] | None = None,
    label: str | None = None,
    enabled_channels: set[str] | None = None,
    channel_overrides: dict[str, dict[str, Any]] | None = None,
    enabled_faces: set[str] | None = None,
) -> RegistrationPlan:
    """The whole write a group registration performs, before the document."""
    group = group_entry_from_preset(
        preset,
        api_key=api_key,
        auth_fields=auth_fields,
        label=label,
        enabled_channels=enabled_channels,
        channel_overrides=channel_overrides,
        enabled_faces=enabled_faces,
    )
    models, unbound = bind_discovered_models(
        preset,
        discovered or {},
        existing=existing,
        enabled_channels=set(group["channels"]),
    )
    return RegistrationPlan(
        group_id=preset.vendor,
        group=group,
        models=models,
        unbound=unbound,
    )
