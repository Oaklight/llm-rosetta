"""``provider_groups``: one account that declares several LLM channels.

A flat ``providers:`` entry carries exactly one LLM identity — one shim, one
``base_url`` and one credential source.  A vendor that exposes several LLM
protocols under one account therefore needs several entries, and nothing in
the config says they are one account.

``provider_groups`` makes that relationship explicit.  A group is one
credential scope; its channels are ordinary LLM candidates.  The loader
compiles each channel into a flat runtime entry with the stable id
``<group>/<channel>`` and leaves the grouped document alone, so:

* routing, health, quota and telemetry keep seeing one ``ProviderInfo`` per
  channel (nothing is flattened in the runtime pool);
* the grouped document survives a load/save round trip (the panel edits the
  group, not the compiled entries);
* the credential is built once per group: one key ring, one token refresh and,
  for a command or ``auth.py`` exchange, one sign-in.

Validation lives here too: ids are checked against the flat providers and the
reserved section names, and a closed key set refuses a typo instead of
silently ignoring it.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

#: Ids that name a config section rather than a provider.  A group or channel
#: with one of these names would make ``<group>/<channel>`` or a typed-face
#: entry ambiguous with the section itself.
RESERVED_IDS: frozenset[str] = frozenset(
    {
        "batch",
        "config_version",
        "debug",
        "decisions_models",
        "decisions_providers",
        "default_decisions_format",
        "default_embeddings_format",
        "default_rerank_format",
        "embeddings_models",
        "embeddings_providers",
        "emulated_batch",
        "extensions",
        "mcp",
        "model_defaults",
        "models",
        "provider_groups",
        "providers",
        "rerank_models",
        "rerank_providers",
        "routing",
        "server",
        "shims",
        "tool_search",
    }
)

#: One provider id is ``[A-Za-z0-9][A-Za-z0-9_.-]*`` — the same shape the CLI
#: accepts for a flat provider name.  ``/`` is the group separator, so neither
#: half may contain one.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

#: Keys the group owns and every channel inherits.  They describe the account
#: (credential, proxy) or a catalogue default (``models_path``), never one
#: channel's host.
_GROUP_SHARED_KEYS: tuple[str, ...] = (
    "api_key",
    "auth_fields",
    "token_command",
    "token_command_env",
    "token_refresh_interval",
    "proxy",
    "models_path",
    # Account-scoped settings.  Every channel of the group serves the same
    # credential, so a probe or an affinity preference belongs to the group,
    # not to one endpoint; the compiler copies them to each channel.
    "quota",
    "key_affinity",
)

#: The keys only a group may declare: its label, its logo, its channels, and
#: the shared keys above.  Typed faces are added from the model-type registry
#: because their spelling is descriptor-driven.
_GROUP_BASE_KEYS: tuple[str, ...] = (
    "label",
    "logo",
    "logo_dark",
    "channels",
    *_GROUP_SHARED_KEYS,
)

#: The keys one channel may declare.  A channel owns its endpoint, not the
#: account: it may name a shim/format, a host, its catalogue path, URL
#: templates and its lane (HTTP or ACP).  ``api_key`` and the other credential
#: keys are deliberately absent; a group is one credential scope.
_CHANNEL_KEYS: tuple[str, ...] = (
    "type",
    "shim",
    "base_url",
    "models_path",
    "url_template",
    "stream_url_template",
    "enabled",
    "timeout",
    "proxy",
    "session_header",
    "transport",
    "transport_options",
    "lane",
    "acp",
    "acp_argv",
    "acp_env",
    # Endpoint behaviour: each channel can differ from its siblings, so a
    # flat provider being moved into a group keeps these on the channel.
    "circuit_breaker",
    "supports_custom_tools",
    "hoist_system_messages",
    "preflight_token_count",
    "max_tool_description_length",
    "allow_permission_widening",
)

#: Keys that belong to the group credential.  Naming one on a channel is
#: reported with this reason rather than as a generic unknown key.
_CREDENTIAL_KEYS = frozenset(
    {
        "api_key",
        "auth_fields",
        "token_command",
        "token_command_env",
        "token_refresh_interval",
    }
)


def group_account_token(group_id: str) -> str:
    """The account identity a group holds before its exchange names one.

    A shim exchange reports an account id after sign-in; before that the
    builder has none, and a flat provider would stay ungrouped.  A group is
    declared to be one account, so its channels must still share one identity
    — tier-2 routing and quota ownership read it.  The digest is opaque and
    stable across reloads; once the exchange reports a real account id, the
    next load uses that instead.

    Args:
        group_id: The group's config key.

    Returns:
        The group's opaque account token.
    """
    return "grp:" + hashlib.sha256(group_id.encode()).hexdigest()


@dataclass(frozen=True)
class CompiledChannel:
    """One channel compiled into a flat runtime entry.

    Attributes:
        id: The runtime provider id, ``<group>/<channel>``.
        channel: The channel's own id inside the group.
        entry: The flat provider entry handed to the provider factory.
        enabled: Whether the channel takes traffic.
    """

    id: str
    channel: str
    entry: dict[str, Any]
    enabled: bool


@dataclass(frozen=True)
class GroupCompilation:
    """The result of reading ``provider_groups``.

    Attributes:
        groups: Admin-safe metadata per group: id, label, logo, channels with
            their compiled ids, typed faces and the credential owner.  No
            credential value is included.
        compiled: Every compiled channel entry, keyed by ``<group>/<channel>``,
            disabled channels included.
        typed_entries: A typed-only runtime entry per group that declares an
            endpoint face (``embeddings``, ``rerank``, ``decisions``), keyed by
            the group id.  The group id is the account the face belongs to.
        credential_owners: The runtime id that mints each group's credential,
            keyed by group id.  Absent when the group has no enabled entry.
        members: Every enabled runtime id of each group, owner first.
        scope_of: ``{runtime id: group id}`` for the credential scope.
    """

    groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    compiled: dict[str, dict[str, Any]] = field(default_factory=dict)
    typed_entries: dict[str, dict[str, Any]] = field(default_factory=dict)
    credential_owners: dict[str, str] = field(default_factory=dict)
    members: dict[str, tuple[str, ...]] = field(default_factory=dict)
    scope_of: dict[str, str] = field(default_factory=dict)

    def runtime_entries(self) -> dict[str, dict[str, Any]]:
        """The compiled entries and the typed-face entries, in one mapping."""
        entries = dict(self.compiled)
        entries.update(self.typed_entries)
        return entries


def _typed_face_keys() -> list[tuple[str, tuple[str, ...], str, str]]:
    """Return ``(model_type, keys, shim_key, format_key)`` for each typed face.

    The spelling comes from the model-type registry, so a new typed endpoint
    joins the group schema without an edit here.  A face is declared either
    as a ``<type>:`` block or with the flat ``<type>_shim`` /
    ``<type>_format`` / ``<type>_path`` / ``<type>_enabled`` keys.
    """
    from ..model_types import all_model_types

    faces: list[tuple[str, tuple[str, ...], str, str]] = []
    for desc in all_model_types():
        if desc.is_llm or desc.config_format_key is None:
            continue
        keys = [desc.name]
        for key in (
            desc.config_shim_key,
            desc.config_format_key,
            desc.config_path_key,
        ):
            if key:
                keys.append(key)
        keys.append(f"{desc.name}_enabled")
        faces.append(
            (
                desc.name,
                tuple(keys),
                desc.config_shim_key or "",
                desc.config_format_key,
            )
        )
    return faces


def _group_keys(faces: list[tuple[str, tuple[str, ...], str, str]]) -> tuple[str, ...]:
    """Every key a group may declare, in a stable order."""
    typed = [key for _name, keys, _shim, _format in faces for key in keys]
    return (*_GROUP_BASE_KEYS, *typed)


def _unknown_keys(raw: Any, known: tuple[str, ...], where: str) -> None:
    """Refuse a key the section does not define.

    Raises:
        ValueError: Naming the unknown keys and the ones the section accepts.
    """
    unknown = sorted(key for key in raw if key not in known)
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {', '.join(unknown)}; "
            f"known keys are {', '.join(known)}"
        )


def _check_id(value: Any, where: str) -> str:
    """Validate one group or channel id.

    Raises:
        ValueError: The id is empty, malformed, or reserved.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: a group and channel id must be a non-empty string")
    if value in RESERVED_IDS:
        raise ValueError(
            f"{where}: {value!r} is reserved and cannot name a provider group "
            "or channel"
        )
    if not _ID_RE.match(value):
        raise ValueError(
            f"{where}: {value!r} is not a valid id; use letters, digits, "
            "'.', '_' and '-', beginning with a letter or digit"
        )
    return value


def _non_empty_text(value: Any, where: str) -> str:
    """Validate a display string.

    Raises:
        ValueError: The value is not a non-empty string.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


def _mapping(value: Any, where: str) -> dict[str, Any]:
    """Require a JSON object.

    Raises:
        ValueError: The value is not an object.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an object")
    return value


def parse_provider_groups(
    raw_groups: Any,
    flat_providers: dict[str, Any] | None = None,
) -> GroupCompilation:
    """Read and validate ``provider_groups``, compiling its channels.

    ``provider_groups`` is additive: an absent section yields an empty
    compilation, and a document that uses only ``providers:`` keeps exactly
    the entries it wrote.

    Args:
        raw_groups: The document's ``provider_groups`` value, or ``None``.
        flat_providers: The document's ``providers`` mapping, used to refuse
            an id that collides with an existing flat provider.

    Returns:
        The compiled groups.  The grouped document itself is not mutated.

    Raises:
        ValueError: An id is empty, malformed, reserved or collides with a
            flat provider; a group or channel has an unknown key, a channel
            tries to override the group credential, or a channel declares no
            shim or type.
    """
    flat = flat_providers or {}
    compilation = GroupCompilation()
    if raw_groups is None:
        return compilation

    groups = _mapping(raw_groups, "provider_groups")
    faces = _typed_face_keys()
    group_keys = _group_keys(faces)
    for raw_group_id, raw_group in groups.items():
        _compile_group(raw_group_id, raw_group, flat, faces, group_keys, compilation)
    return compilation


def _compile_group(
    raw_group_id: Any,
    raw_group: Any,
    flat: dict[str, Any],
    faces: list[tuple[str, tuple[str, ...], str, str]],
    group_keys: tuple[str, ...],
    compilation: GroupCompilation,
) -> None:
    """Validate and compile one group into *compilation*."""
    group_id = _check_id(raw_group_id, f"provider_groups.{raw_group_id}")
    where = f"provider_groups.{group_id}"
    group = _mapping(raw_group, where)
    _unknown_keys(group, group_keys, where)
    if group_id in flat:
        raise ValueError(
            f"provider group {group_id!r} collides with the flat provider "
            f"{group_id!r} in 'providers'; rename one of them"
        )
    label = _non_empty_text(group.get("label", group_id), f"{where}.label")
    logo = group.get("logo")
    if logo is not None:
        logo = _non_empty_text(logo, f"{where}.logo")
    logo_dark = group.get("logo_dark")
    if logo_dark is not None:
        logo_dark = _non_empty_text(logo_dark, f"{where}.logo_dark")
    raw_channels = _mapping(group.get("channels"), f"{where}.channels")
    if not raw_channels:
        raise ValueError(f"{where}.channels must declare at least one channel")
    shared = {
        key: copy.deepcopy(group[key]) for key in _GROUP_SHARED_KEYS if key in group
    }
    compiled_channels, channel_metadata = _compile_channels(
        group_id, group, raw_channels, flat, shared, where, compilation
    )
    typed_faces = [
        name
        for name, _keys, shim_key, format_key in sorted(faces, key=lambda face: face[0])
        if _declares_face(group, name, shim_key, format_key)
    ]
    typed_entry = _typed_entry(group, shared, typed_faces, faces, compiled_channels)
    runtime_ids = [c.id for c in compiled_channels.values() if c.enabled]
    if typed_entry is not None:
        compilation.typed_entries[group_id] = typed_entry
        compilation.scope_of[group_id] = group_id
        runtime_ids.append(group_id)
    if runtime_ids:
        compilation.credential_owners[group_id] = runtime_ids[0]
        compilation.members[group_id] = tuple(runtime_ids)
    compilation.groups[group_id] = {
        "label": label,
        "logo": logo,
        "logo_dark": logo_dark,
        "models_path": group.get("models_path"),
        "channels": channel_metadata,
        "typed_faces": typed_faces,
        "credential_owner": runtime_ids[0] if runtime_ids else None,
    }


def _compile_channels(
    group_id: str,
    group: dict[str, Any],
    raw_channels: dict[str, Any],
    flat: dict[str, Any],
    shared: dict[str, Any],
    where: str,
    compilation: GroupCompilation,
) -> tuple[dict[str, CompiledChannel], dict[str, dict[str, Any]]]:
    """Validate and compile one group's channels."""
    compiled_channels: dict[str, CompiledChannel] = {}
    channel_metadata: dict[str, dict[str, Any]] = {}
    for raw_channel_id, raw_channel in raw_channels.items():
        channel_id = _check_id(raw_channel_id, f"{where}.channels.{raw_channel_id}")
        channel_where = f"{where}.channels.{channel_id}"
        channel = _mapping(raw_channel, channel_where)
        _reject_channel_credential(channel, channel_where)
        _unknown_keys(channel, _CHANNEL_KEYS, channel_where)
        if not channel.get("shim") and not channel.get("type"):
            raise ValueError(
                f"{channel_where}: a channel must declare 'shim' or 'type'"
            )
        compiled_id = f"{group_id}/{channel_id}"
        _refuse_channel_collisions(group_id, channel_id, compiled_id, flat)
        entry = {**shared, **copy.deepcopy(channel)}
        enabled = entry.get("enabled", True) is not False
        compiled_channels[channel_id] = CompiledChannel(
            id=compiled_id, channel=channel_id, entry=entry, enabled=enabled
        )
        compilation.compiled[compiled_id] = entry
        compilation.scope_of[compiled_id] = group_id
        channel_metadata[channel_id] = {
            "id": compiled_id,
            "shim": channel.get("shim"),
            "type": channel.get("type"),
            "base_url": channel.get("base_url"),
            "models_path": channel.get("models_path") or group.get("models_path"),
            "enabled": enabled,
        }
    return compiled_channels, channel_metadata


def _refuse_channel_collisions(
    group_id: str, channel_id: str, compiled_id: str, flat: dict[str, Any]
) -> None:
    """Refuse a channel whose bare or compiled id names a flat provider."""
    if compiled_id in flat:
        raise ValueError(
            f"provider channel {group_id!r}/{channel_id!r} compiles to "
            f"{compiled_id!r}, which collides with the flat provider "
            f"{compiled_id!r} in 'providers'"
        )
    if channel_id in flat:
        raise ValueError(
            f"channel id {channel_id!r} of group {group_id!r} collides "
            f"with the flat provider {channel_id!r} in 'providers'; "
            "rename one of them"
        )


def _declares_face(
    group: dict[str, Any],
    name: str,
    shim_key: str,
    format_key: str,
) -> bool:
    """Whether the group declares a usable typed endpoint *name*.

    The endpoint parser needs an explicit shim or format; a face written as an
    empty block, or as ``<type>_enabled`` alone, would create a runtime entry
    with no typed identity — a phantom LLM provider on the group id.  An
    explicitly disabled face (``<type>: {enabled: false}`` or
    ``<type>_enabled: false``) is not a declaration either: it would make the
    group id a runtime entry that no typed pool serves.  Only an enabled block
    or flat key that names the endpoint counts.
    """
    from .typed import face_value

    if face_value(group, f"{name}_enabled", name) is False:
        return False
    if (shim_key and face_value(group, shim_key, name)) or face_value(
        group, format_key, name
    ):
        return True
    return False


def _face_keys(
    faces: list[tuple[str, tuple[str, ...], str, str]], name: str
) -> tuple[str, ...]:
    """The config keys one typed face may use."""
    for face_name, keys, _shim, _format in faces:
        if face_name == name:
            return keys
    return ()


def _reject_channel_credential(channel: dict[str, Any], where: str) -> None:
    """Refuse a credential key on a channel.

    A group is strictly one credential scope; a channel that carried
    ``api_key`` would silently be a second account.

    Raises:
        ValueError: The channel names one of the group's credential keys.
    """
    for key in sorted(_CREDENTIAL_KEYS & set(channel)):
        raise ValueError(
            f"{where}: a channel cannot override the group credential "
            f"({key!r}); set it on the group"
        )


def _typed_entry(
    group: dict[str, Any],
    shared: dict[str, Any],
    typed_faces: list[str],
    faces: list[tuple[str, tuple[str, ...], str, str]],
    compiled: dict[str, CompiledChannel],
) -> dict[str, Any] | None:
    """Build the group's typed-face runtime entry, or ``None``.

    Typed endpoints belong to the group (one credential/account), so they are
    represented once, under the group id, rather than duplicated on every
    channel.  A typed face that declares no host inherits the first enabled
    channel's, which is the only endpoint the group names.

    Returns:
        The flat entry keyed by the group id, or ``None`` when the group
        declares no typed face.
    """
    if not typed_faces:
        return None
    entry = dict(shared)
    for name in typed_faces:
        for key in _face_keys(faces, name):
            if key in group:
                entry[key] = copy.deepcopy(group[key])
    if "base_url" not in entry:
        for channel in compiled.values():
            if channel.enabled and channel.entry.get("base_url"):
                entry["base_url"] = channel.entry["base_url"]
                break
    if "base_url" not in entry:
        # Every channel may be disabled; the face's own host is still the
        # right default, and the builder needs one to construct the owner.
        for name in typed_faces:
            block = group.get(name)
            if isinstance(block, dict) and block.get("base_url"):
                entry["base_url"] = block["base_url"]
                break
    return entry
