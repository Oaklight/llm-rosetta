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

from typing import Any, cast

#: The identity of one provider lane: provider name and upstream model.
Lane = tuple[str, str | None]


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
