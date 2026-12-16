"""Provider references inside a raw gateway config document.

A provider name is not stored in one place.  A model entry may name it as a
bare string, as ``provider``, as one or more lanes in ``providers[]``, and as
the target of a ``routing.rules`` action.  These helpers are the single place
that knows those shapes, so a rename, a lane removal and the editor's
validation all read and write them the same way.

The functions here are pure: they mutate the value they are given, but they
never read a file, build a ``GatewayConfig`` or depend on the admin layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

#: The identity of one provider lane: provider name and upstream model.
Lane = tuple[str, str | None]

#: The model-entry keys that can name a provider.  ``config.parse`` reads a
#: model entry through these names, and the inventory below must hold a row
#: for each; ``tests/gateway/test_config_reference_inventory.py`` ties the two
#: together.
MODEL_PROVIDER_KEYS: tuple[str, ...] = ("provider", "providers")


@dataclass(frozen=True)
class ProviderNameField:
    """One config field that can carry a provider name.

    The inventory of these fields is the registry the reference map is held
    to: a rename must rewrite a handled field, and a field with no rewrite
    rule needs a written reason.

    Attributes:
        path: The field's path in a config document.  ``*`` matches one whole
            segment, or a part of one (``*_models``), and ``[]`` stands for
            one array item.
        shape: What the field holds, e.g. "lane as a bare name".
        rewrite: The name of the reference-map function that rewrites the
            field on a rename, or ``None`` when it needs no rewrite.
        exemption: Why a field needs no rewrite.  Required when ``rewrite``
            is ``None``; empty otherwise.
    """

    path: str
    shape: str
    rewrite: str | None = None
    exemption: str = ""


def lane_key(name: str, upstream: Any) -> Lane:
    """Return the identity of one lane.

    An absent and an empty upstream are the same lane, which is how the route
    builder keys a provider entry.
    """
    return (name, upstream or None)


def lane_of(item: Any) -> Lane | None:
    """Return the lane one ``providers[]`` item describes.

    A bare string names a lane with no upstream override.  A mapping names one
    through ``name`` and optionally ``upstream_model``.
    """
    if isinstance(item, str):
        return lane_key(item, None)
    if isinstance(item, dict) and isinstance(item.get("name"), str):
        return lane_key(item["name"], item.get("upstream_model"))
    return None


def entry_name(item: Any) -> str:
    """Return the provider name a lane item carries, or an empty string."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        name = item.get("name")
        if isinstance(name, str):
            return name
    return ""


def lane_hidden(item: Any, raw_providers: dict[str, Any] | None) -> bool:
    """Whether the routing board skips this lane, so a drag cannot name it.

    A lane is off the board when its own entry is switched off, or when the
    provider behind it is not in the document at all — a disabled provider is
    dropped before the route is built, and the model entry it leaves behind is
    inert.  Reordering keeps such a lane at the index it already holds.
    """
    if isinstance(item, dict) and item.get("enabled") is False:
        return True
    if raw_providers is None:
        return False
    provider = raw_providers.get(entry_name(item))
    if provider is None:
        return True
    return isinstance(provider, dict) and provider.get("enabled") is False


def entry_uses_single_provider(entry: Any) -> bool:
    """Return whether *entry* has a usable single-provider declaration.

    The singular ``provider`` key wins when an invalid document carries both
    keys, matching :func:`model_provider_names` and the parser's precedence.
    A non-string or empty ``provider`` is not a declaration, so the lane list
    is read instead.  The structural checks use this helper so they read the
    same key as the reference helpers.
    """
    if isinstance(entry, str):
        return True
    if not isinstance(entry, dict):
        return False
    provider = entry.get("provider")
    return isinstance(provider, str) and bool(provider)


def model_provider_names(value: Any) -> list[str]:
    """Return every provider name a model entry names.

    The single-provider ``provider`` key wins when present, matching the
    parser's own precedence.  A lane list contributes every string entry and
    every mapping's ``name``.
    """
    if isinstance(value, str):
        return [value] if value else []
    if not isinstance(value, dict):
        return []
    if entry_uses_single_provider(value):
        return [value["provider"]]
    lanes = value.get("providers")
    if not isinstance(lanes, list):
        return []
    names: list[str] = []
    for lane in lanes:
        name = entry_name(lane)
        if name:
            names.append(name)
    return names


def lanes_named(entry: Any, provider: str) -> list[Lane]:
    """Return every lane of *provider* the model entry lists, in order.

    The singular ``provider`` key wins when an invalid document carries both
    keys, the same precedence :func:`model_provider_names` uses.
    """
    if isinstance(entry, str):
        return [lane_key(entry, None)] if entry == provider else []
    if not isinstance(entry, dict):
        return []
    if entry_uses_single_provider(entry):
        lane = lane_key(entry["provider"], entry.get("upstream_model"))
        return [lane] if lane[0] == provider else []
    lanes = entry.get("providers")
    if not isinstance(lanes, list):
        return []
    resolved = [lane_of(item) for item in lanes]
    return [lane for lane in resolved if lane is not None and lane[0] == provider]


def entry_lanes(entry: Any) -> list[Lane]:
    """Return every lane a model entry declares, in declared order.

    The singular ``provider`` key wins when present, the same precedence the
    parser's structural checks and :func:`model_provider_names` use.  A bare
    string is one lane without an upstream override.
    """
    if isinstance(entry, str):
        return [lane_key(entry, None)] if entry else []
    if not isinstance(entry, dict):
        return []
    if entry_uses_single_provider(entry):
        return [lane_key(entry["provider"], entry.get("upstream_model"))]
    lanes = entry.get("providers")
    if not isinstance(lanes, list):
        return []
    resolved = [lane_of(item) for item in lanes]
    return [lane for lane in resolved if lane is not None]


def routing_references(entry: Any) -> list[dict[str, str]]:
    """Return the provider targets in a model entry's ``routing.rules``.

    Each rule names one provider through a ``use`` or ``pause`` action; the
    list preserves rule order and records which action named the provider.
    Malformed entries are skipped here, as validation reports them at load.

    Args:
        entry: A model entry value, in any of its shapes.

    Returns:
        One ``{"action": "use" | "pause", "provider": name}`` mapping per
        rule target.
    """
    if not isinstance(entry, dict):
        return []
    routing = entry.get("routing")
    if not isinstance(routing, dict):
        return []
    rules = routing.get("rules")
    if not isinstance(rules, list):
        return []
    refs: list[dict[str, str]] = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        for action in ("use", "pause"):
            target = rule.get(action)
            if isinstance(target, str) and target:
                refs.append({"action": action, "provider": target})
    return refs


def _document_models(document: dict[str, Any]) -> dict[str, Any]:
    """Return every model entry a raw document declares, unified keys last."""
    models: dict[str, Any] = {}
    for key, section in document.items():
        if (
            isinstance(key, str)
            and key.endswith("_models")
            and isinstance(section, dict)
        ):
            models.update(section)
    unified = document.get("models")
    if isinstance(unified, dict):
        models.update(unified)
    return models


def _ordered_providers(lanes: list[Lane], routing: list[dict[str, str]]) -> list[str]:
    """Return the provider names a model references, in declared lane order.

    One entry is kept per declared lane, so the historical multiplicity of two
    lanes naming the same provider survives.  Routing targets that no lane
    names are appended after the lanes, in rule order.
    """
    providers = [name for name, _upstream in lanes]
    for ref in routing:
        if ref["provider"] not in providers:
            providers.append(ref["provider"])
    return providers


def _lanes_json(lanes: list[Lane]) -> list[dict[str, Any]]:
    """Return the JSON shape of one model's declared lanes."""
    return [{"provider": name, "upstream_model": upstream} for name, upstream in lanes]


def document_references(
    document: dict[str, Any], prefix: str | None = None
) -> dict[str, Any]:
    """Build the complete model/provider reference graph of a raw document.

    The graph is the machine-readable form of the reference rules this module
    owns: every lane's identity ``(provider, upstream_model)`` and every
    ``routing.rules`` action target.  ``model_to_providers`` and
    ``provider_to_models`` keep their historical shape: one entry per declared
    lane, so a model with two lanes of one provider names it twice; a routing
    target no lane names is appended once.  ``model_lanes`` and
    ``routing_rules`` carry the structured detail.  A malformed lane with an
    empty provider name is skipped.

    Args:
        document: The raw gateway config document.
        prefix: When given, keep a model when its name or any provider it
            references starts with *prefix*, and keep a provider mapping row
            only when the provider name starts with *prefix*.  The model's own
            lanes and rules stay whole so a caller still sees every provider a
            selected model references.

    Returns:
        A mapping with keys ``model_to_providers``, ``provider_to_models``,
        ``model_lanes`` and ``routing_rules``.
    """
    model_to_providers: dict[str, list[str]] = {}
    provider_to_models: dict[str, list[str]] = {}
    model_lanes: dict[str, list[dict[str, Any]]] = {}
    routing_rules: dict[str, list[dict[str, str]]] = {}

    for model_name, entry in _document_models(document).items():
        lanes = [lane for lane in entry_lanes(entry) if lane[0]]
        routing = routing_references(entry)
        model_to_providers[model_name] = _ordered_providers(lanes, routing)
        model_lanes[model_name] = _lanes_json(lanes)
        routing_rules[model_name] = routing

    for model_name, providers in model_to_providers.items():
        for provider in providers:
            provider_to_models.setdefault(provider, []).append(model_name)

    if not prefix:
        return {
            "model_to_providers": model_to_providers,
            "provider_to_models": provider_to_models,
            "model_lanes": model_lanes,
            "routing_rules": routing_rules,
        }

    selected = [
        model_name
        for model_name, providers in model_to_providers.items()
        if model_name.startswith(prefix)
        or any(provider.startswith(prefix) for provider in providers)
    ]
    return {
        "model_to_providers": {name: model_to_providers[name] for name in selected},
        "provider_to_models": {
            provider: models
            for provider, models in provider_to_models.items()
            if provider.startswith(prefix)
        },
        "model_lanes": {name: model_lanes[name] for name in selected},
        "routing_rules": {name: routing_rules[name] for name in selected},
    }


def lane_outcome(entry: Any, lane: Lane) -> str:
    """Say what adding *lane* to a model entry would do, without mutating it.

    A merge that adds nothing is not a no-op a caller may ignore: the
    rename-merge flow deletes the source model afterwards, so a silent skip
    would lose a model.  Deciding without mutating lets the caller offer a
    merge only when it can happen.
    """
    if isinstance(entry, str):
        return "skipped" if lane_key(entry, None) == lane else "merged"
    if not isinstance(entry, dict):
        return "ignored"
    if "providers" in entry:
        return "skipped" if lane in entry_lanes(entry) else "merged"
    provider = entry.get("provider")
    if isinstance(provider, str) and provider:
        existing = lane_key(provider, entry.get("upstream_model"))
        return "skipped" if existing == lane else "merged"
    return "ignored"


def make_lane(
    provider: str,
    upstream: str | None = None,
    *,
    weight: int | None = None,
    capabilities: list[str] | None = None,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Build one ``providers[]`` lane for *provider*.

    ``weight`` is written only when given: the editor's own lane add stores no
    weight and lets the default apply, while a bulk append writes ``1`` so the
    lane reads back the same way the file spells it.  ``capabilities`` is
    written only when non-empty; an empty list means "inherit the provider's",
    which is the absence of the key.
    """
    item: dict[str, Any] = {"name": provider}
    if weight is not None:
        item["weight"] = weight
    if upstream:
        item["upstream_model"] = upstream
    if capabilities:
        item["capabilities"] = list(capabilities)
    if enabled is False:
        item["enabled"] = False
    return item


def make_model_entry(
    provider: str,
    *,
    upstream: str | None = None,
    fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a single-provider model entry.

    *fields* carries everything that belongs to the model rather than to the
    lane (capabilities, type, templates, limits).  The provider and its
    upstream are written here so no caller has to spell the reference.
    """
    entry: dict[str, Any] = {"provider": provider}
    if fields:
        entry.update(fields)
    if upstream:
        entry["upstream_model"] = upstream
    return entry


def legacy_types_shadowed_by(data: dict[str, Any], provider: str) -> tuple[str, ...]:
    """The typed model types whose legacy entry the unified *provider* shadows.

    The loader merges the unified pool and a legacy ``<type>_providers``
    section per type, with the unified entry winning **only when it declares
    that type's endpoint**.  A chat-only entry and a same-named
    ``embeddings_providers`` entry are therefore two different accounts: the
    legacy one is live, and a rename or removal of the chat entry must not
    touch it.

    Args:
        data: The raw config document.
        provider: A unified ``providers:`` key.

    Returns:
        The type names the unified entry participates in, in registry order.
    """
    from .typed import _typed_descriptors, declares_typed_endpoint

    providers = data.get("providers")
    cfg = providers.get(provider) if isinstance(providers, dict) else None
    if not isinstance(cfg, dict):
        return ()
    return tuple(
        descriptor.name
        for descriptor in _typed_descriptors()
        if declares_typed_endpoint(cfg, descriptor)
    )


def _legacy_types(types: tuple[str, ...] | None) -> tuple[str, ...]:
    """The legacy section type names to read; every registered type for ``None``."""
    if types is not None:
        return types
    from .typed import _typed_descriptors

    return tuple(descriptor.name for descriptor in _typed_descriptors())


def legacy_model_sections(
    data: dict[str, Any], types: tuple[str, ...] | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """Return each legacy ``<type>_models`` section paired with its type name.

    Only registered model types are read, so an unrelated top-level key that
    happens to end in ``_models`` is left alone.

    Args:
        data: The raw config document.
        types: The type names to read; every registered type when ``None``.

    Returns:
        ``(type_name, section)`` for each section the document has.
    """
    sections: list[tuple[str, dict[str, Any]]] = []
    for type_name in _legacy_types(types):
        models = data.get(f"{type_name}_models")
        if isinstance(models, dict):
            sections.append((type_name, models))
    return sections


def legacy_provider_sections(
    data: dict[str, Any], types: tuple[str, ...] | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """Return each legacy ``<type>_providers`` section paired with its type."""
    sections: list[tuple[str, dict[str, Any]]] = []
    for type_name in _legacy_types(types):
        providers = data.get(f"{type_name}_providers")
        if isinstance(providers, dict):
            sections.append((type_name, providers))
    return sections


def rename_model_section_refs(
    models: dict[str, Any], rename_from: str, name: str
) -> None:
    """Rewrite every provider reference in one ``models`` section.

    Both model-entry shapes are handled: a bare provider name, and the
    object form whose ``provider`` key, ``providers`` lanes and routing rules
    each name a provider.

    Args:
        models: One model section, changed in place.
        rename_from: The provider's current config key.
        name: The new config key.
    """
    for model_name, value in models.items():
        if isinstance(value, str):
            if value == rename_from:
                models[model_name] = name
        else:
            rename_model_provider_refs(value, rename_from, name)


def rename_legacy_refs(data: dict[str, Any], rename_from: str, name: str) -> None:
    """Rewrite the legacy ``<type>_models`` references that follow the rename.

    Only the types the unified entry shadows are rewritten: a legacy section
    for a type the entry does not participate in names the *legacy* account,
    which keeps its name.
    """
    types = legacy_types_shadowed_by(data, rename_from)
    for _type_name, models in legacy_model_sections(data, types):
        rename_model_section_refs(models, rename_from, name)


def rename_provider_key(providers: dict[str, Any], rename_from: str, name: str) -> None:
    """Move one provider definition onto *name*, keeping its position.

    The key is the provider's identity, so it moves with the references that
    name it.  Rebuilding the mapping in place keeps the operator's order.

    Args:
        providers: One provider section, changed in place.
        rename_from: The provider's current config key.
        name: The new config key.
    """
    items = list(providers.items())
    providers.clear()
    for key, value in items:
        providers[name if key == rename_from else key] = value


def rename_legacy_provider(data: dict[str, Any], rename_from: str, name: str) -> None:
    """Move a shadowed legacy provider entry onto the new name.

    Only the types the unified entry participates in are considered.  Every
    section is checked before any is changed, so a conflict leaves the
    document untouched.

    Raises:
        ValueError: A shadowed legacy section already defines *name*, so the
            rename would silently replace an account.  The caller maps this
            to its own conflict response.
    """
    types = legacy_types_shadowed_by(data, rename_from)
    sections = legacy_provider_sections(data, types)
    for type_name, providers in sections:
        if name in providers:
            raise ValueError(f"{type_name}_providers already defines {name!r}")
    for _type_name, providers in sections:
        if rename_from not in providers:
            continue
        rename_provider_key(providers, rename_from, name)


def drop_legacy_provider(data: dict[str, Any], name: str) -> None:
    """Remove the shadowed same-named legacy provider entries.

    A legacy entry the unified entry does not shadow is a live, distinct
    account and stays.

    Args:
        data: The raw config document.  The unified entry must still be
            present, because it decides which types are shadowed.
        name: The unified ``providers:`` key being removed.
    """
    types = legacy_types_shadowed_by(data, name)
    for _type_name, providers in legacy_provider_sections(data, types):
        providers.pop(name, None)


def _rename_lane_refs(lanes: Any, rename_from: str, name: str) -> None:
    """Rewrite provider names in a model entry's lane list."""
    if not isinstance(lanes, list):
        return
    for index, lane in enumerate(lanes):
        if isinstance(lane, str):
            if lane == rename_from:
                lanes[index] = name
        elif isinstance(lane, dict) and lane.get("name") == rename_from:
            cast("dict[str, Any]", lane)["name"] = name


def _rename_rule_refs(routing: Any, rename_from: str, name: str) -> None:
    """Rewrite provider names in a model entry's routing rules."""
    if not isinstance(routing, dict):
        return
    rules = routing.get("rules")
    if not isinstance(rules, list):
        return
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        for action in ("use", "pause"):
            if rule.get(action) == rename_from:
                rule[action] = name


def rename_model_provider_refs(entry: Any, rename_from: str, name: str) -> None:
    """Rewrite every provider name one model entry carries, in place.

    A model can name a provider in three places, and all three survive the
    rename as stale text if only ``provider`` is rewritten:

    - the single-provider ``provider`` key;
    - the ``providers`` lane list, whose entries are a bare name or a
      ``{"name": ...}`` mapping;
    - a ``routing.rules`` action (``use`` or ``pause``), which names a member
      of the model's own route.

    ``upstream_model`` and every other lane field are left alone: they name
    the vendor's model, not the provider.
    """
    if not isinstance(entry, dict):
        return
    if entry.get("provider") == rename_from:
        entry["provider"] = name
    _rename_lane_refs(entry.get("providers"), rename_from, name)
    _rename_rule_refs(entry.get("routing"), rename_from, name)


def drop_rules_naming(entry: Any, provider: str) -> None:
    """Drop routing rules that name a provider the entry no longer lists.

    A rule may only name a member of the model's own route, so a rule that
    survives the removal of its provider would make the document fail its next
    load.  Only the rules that name *provider* go: the others are still valid,
    and so is every other field of the ``routing`` block.
    """
    if not isinstance(entry, dict):
        return
    routing = entry.get("routing")
    if not isinstance(routing, dict):
        return
    rules = routing.get("rules")
    if not isinstance(rules, list):
        return
    kept = [
        rule
        for rule in rules
        if not (
            isinstance(rule, dict)
            and (rule.get("use") == provider or rule.get("pause") == provider)
        )
    ]
    if len(kept) == len(rules):
        return
    if kept:
        routing["rules"] = kept
        return
    routing.pop("rules", None)
    if not routing:
        entry.pop("routing", None)


#: Every config field that can carry a provider name, and how a rename treats it.
#:
#: The paths use ``*`` for one mapping key or array item and ``[]`` for one
#: array item.  A row with no rewrite must carry an exemption reason; the
#: registry test refuses the table otherwise, so a new shape cannot be added
#: without a rule or a stated reason.
PROVIDER_NAME_FIELDS: tuple[ProviderNameField, ...] = (
    ProviderNameField(
        "providers.*",
        "provider definition key",
        "rename_provider_key",
    ),
    ProviderNameField(
        "models.*",
        "model entry as a bare provider name",
        "rename_model_section_refs",
    ),
    ProviderNameField(
        "models.*.provider",
        "single-provider key",
        "rename_model_provider_refs",
    ),
    ProviderNameField(
        "models.*.providers.[]",
        "lane as a bare provider name",
        "rename_model_provider_refs",
    ),
    ProviderNameField(
        "models.*.providers.[].name",
        "lane object's name",
        "rename_model_provider_refs",
    ),
    ProviderNameField(
        "models.*.routing.rules.[].use",
        "routing rule that promotes a provider",
        "rename_model_provider_refs",
    ),
    ProviderNameField(
        "models.*.routing.rules.[].pause",
        "routing rule that pauses a provider",
        "rename_model_provider_refs",
    ),
    # Legacy rows are conditional by design: ``rename_legacy_provider`` and
    # ``rename_legacy_refs`` only touch a section the unified entry shadows
    # for that type.  A chat-only provider leaves a same-named live typed
    # account alone (see ``test_config_document``).
    ProviderNameField(
        "*_providers.*",
        "legacy typed provider definition key",
        "rename_legacy_provider",
    ),
    ProviderNameField(
        "*_models.*",
        "legacy typed model entry as a bare provider name",
        "rename_legacy_refs",
    ),
    ProviderNameField(
        "*_models.*.provider",
        "legacy typed single-provider key",
        "rename_legacy_refs",
    ),
    ProviderNameField(
        "*_models.*.providers.[]",
        "legacy typed lane as a bare provider name",
        "rename_legacy_refs",
    ),
    ProviderNameField(
        "*_models.*.providers.[].name",
        "legacy typed lane object's name",
        "rename_legacy_refs",
    ),
    ProviderNameField(
        "*_models.*.routing.rules.[].use",
        "legacy typed routing rule that promotes a provider",
        "rename_legacy_refs",
    ),
    ProviderNameField(
        "*_models.*.routing.rules.[].pause",
        "legacy typed routing rule that pauses a provider",
        "rename_legacy_refs",
    ),
)


def unhandled_reference_fields(
    fields: Sequence[ProviderNameField] | None = None,
) -> list[ProviderNameField]:
    """Return the inventory rows with neither a rewrite rule nor an exemption.

    This is the registry law in code: a provider-name-bearing field must be
    rewritten by the reference map, or say why it is not.  A row that does
    neither would let a rename leave the old provider name in the document.

    Args:
        fields: The rows to check; :data:`PROVIDER_NAME_FIELDS` when omitted.

    Returns:
        The offending rows, in table order.  Empty when the inventory is
        complete.
    """
    rows = PROVIDER_NAME_FIELDS if fields is None else fields
    return [row for row in rows if row.rewrite is None and not row.exemption.strip()]
