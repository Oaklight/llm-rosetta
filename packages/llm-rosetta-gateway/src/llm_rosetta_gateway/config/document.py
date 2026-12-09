"""A raw gateway config document that knows its own provider references.

The admin routes and ``ConfigDraft`` both edit a raw JSONC document.  This
module is the shared realization layer for the mutations that must keep more
than one field in step: renaming a provider rewrites every model reference,
and removing a provider lane drops the routing rules that named it.

It does not write a file, reload the gateway or record an audit row.  Those
remain the job of ``config_mutate`` for admin requests and ``ConfigDraft`` for
the CLI.  Keeping the document mutations here means both callers apply the
same reference rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .model_limits import CONTEXT_WINDOW_KEYS, MAX_OUTPUT_TOKENS_KEYS
from .references import (
    Lane,
    drop_legacy_provider,
    drop_rules_naming,
    entry_lanes as entry_lanes_of,
    entry_name,
    entry_uses_single_provider,
    lane_hidden,
    lane_key,
    lane_of,
    lane_outcome as lane_outcome_of,
    lanes_named,
    legacy_model_sections,
    legacy_types_shadowed_by,
    make_lane,
    make_model_entry,
    model_provider_names,
    rename_legacy_provider,
    rename_legacy_refs,
    rename_model_provider_refs,
)


@dataclass(frozen=True)
class ProviderRemoval:
    """What removing one provider did to the models that named it.

    Attributes:
        deleted_models: Model entries removed because no lane remained.
        trimmed_models: Model entries that kept the lanes another provider
            serves.
    """

    deleted_models: tuple[str, ...] = ()
    trimmed_models: tuple[str, ...] = ()


class ConfigDocumentError(ValueError):
    """A config document cannot make the requested mutation.

    Attributes:
        kind: A stable reason code the caller may map to its own response.
    """

    def __init__(self, message: str, *, kind: str) -> None:
        self.kind = kind
        super().__init__(message)


class ConfigDocument:
    """A mutable raw gateway config document.

    The wrapper holds the same dictionary the caller loaded.  Every method
    changes it in place, so a caller that later writes the dictionary writes
    the realized result.
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    @property
    def providers(self) -> dict[str, Any]:
        """The LLM provider mapping, created when the document has none.

        Returns:
            The mutable provider mapping.

        Raises:
            ConfigDocumentError: The section exists but is not an object.
        """
        return self._section("providers")

    @property
    def models(self) -> dict[str, Any]:
        """The model mapping, created when the document has none.

        Returns:
            The mutable model mapping.

        Raises:
            ConfigDocumentError: The section exists but is not an object.
        """
        return self._section("models")

    def provider_names(self) -> list[str]:
        """Return the configured provider names in document order."""
        return [name for name in self.providers if isinstance(name, str)]

    def models_using_provider(self, provider: str) -> list[str]:
        """Return the model names that route through *provider* on any lane.

        The legacy ``<type>_models`` sections are included: a same-named entry
        is the same account, because the loader merges the typed pools with the
        unified one winning over the legacy name.
        """
        names: list[str] = []
        models = self.data.get("models")
        if isinstance(models, dict):
            names.extend(
                str(model)
                for model, value in models.items()
                if provider in model_provider_names(value)
            )
        for _type_name, section in legacy_model_sections(
            self.data, legacy_types_shadowed_by(self.data, provider)
        ):
            names.extend(
                str(model)
                for model, value in section.items()
                if provider in model_provider_names(value)
            )
        return list(dict.fromkeys(names))

    def lanes(self, entry: Any, provider: str) -> list[Lane]:
        """Return every lane of *provider* a model entry lists."""
        return lanes_named(entry, provider)

    def provider_entry(self, name: str) -> Any:
        """Return one provider entry, or ``None`` when it is not configured."""
        providers = self._existing_section("providers")
        if providers is None:
            return None
        return providers.get(name)

    def set_provider(self, name: str, entry: Any) -> Any:
        """Store *entry* under *name* in the ``providers`` section."""
        self.providers[name] = entry
        return entry

    def model_names(self) -> list[str]:
        """Return the configured model names in document order."""
        models = self._existing_section("models")
        return [str(name) for name in models] if models is not None else []

    def has_model(self, name: str) -> bool:
        """Whether the document defines model *name*."""
        models = self._existing_section("models")
        return models is not None and name in models

    def model_entry(self, name: str) -> Any:
        """Return one model entry, or ``None`` when it is not defined."""
        models = self._existing_section("models")
        if models is None:
            return None
        return models.get(name)

    def entry_lanes(self, entry: Any) -> list[Lane]:
        """Return every lane a model entry declares, in declared order."""
        return entry_lanes_of(entry)

    def model_lanes(self, model: str, provider: str) -> list[Lane]:
        """Return every lane of *provider* model *model* declares."""
        return lanes_named(self.model_entry(model), provider)

    def lane_outcome(
        self, model: str, provider: str, upstream: str | None = None
    ) -> str:
        """Say what adding one lane to *model* would do, without changing it.

        Returns ``"merged"`` when the lane can be added, ``"skipped"`` when it
        is already there, or ``"ignored"`` when the entry cannot hold a lane.
        """
        return lane_outcome_of(self.model_entry(model), lane_key(provider, upstream))

    def normalize_model(self, name: str) -> Any:
        """Return model *name* as an object, converting a bare provider name.

        Returns ``None`` when the model is not defined.  An entry of any other
        non-object shape is returned unchanged for the caller to refuse.
        """
        models = self._existing_section("models")
        if models is None or name not in models:
            return None
        entry = models[name]
        if isinstance(entry, str):
            entry = make_model_entry(entry)
            models[name] = entry
        return entry

    def set_model(
        self,
        name: str,
        provider: str,
        *,
        upstream_model: str | None = None,
        fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write a single-provider model entry.

        *fields* carries every non-reference field the caller decided
        (capabilities, type, templates, limits).  The provider and its
        upstream are written here so no caller spells the reference.
        """
        entry = make_model_entry(provider, upstream=upstream_model, fields=fields)
        self.models[name] = entry
        return entry

    def set_model_enabled(self, name: str, enabled: bool) -> bool:
        """Turn model *name* on or off, converting a bare provider name.

        Returns ``False`` when the model is not defined or is not an entry the
        switch can be written on.
        """
        entry = self.normalize_model(name)
        if not isinstance(entry, dict):
            return False
        if enabled:
            entry.pop("enabled", None)
        else:
            entry["enabled"] = False
        return True

    def delete_model(self, name: str) -> bool:
        """Remove model *name*, returning whether it was there."""
        models = self._existing_section("models")
        if models is None or name not in models:
            return False
        del models[name]
        return True

    def set_model_routing(self, model: str, routing: Any) -> None:
        """Write or clear model *model*'s ``routing`` block.

        A bare provider name is promoted to the object form the block needs.
        The route validates the block before calling this; here it is only
        stored, or removed for ``None`` / ``{}``.

        Raises:
            ConfigDocumentError: The model is missing or is not an object.
        """
        entry = self.normalize_model(model)
        if entry is None:
            raise ConfigDocumentError(f"Unknown model: '{model}'", kind="missing_model")
        if not isinstance(entry, dict):
            raise ConfigDocumentError(
                f"Model '{model}' is not an object entry", kind="invalid_model"
            )
        if routing in (None, {}):
            entry.pop("routing", None)
        else:
            entry["routing"] = routing

    def add_lane(
        self,
        model: str,
        provider: str,
        *,
        upstream: str | None = None,
        weight: int | None = None,
        capabilities: list[str] | None = None,
        string_capabilities: list[str] | None = None,
    ) -> str:
        """Add one provider lane to *model*, converting the entry if needed.

        A bare name or a single-provider entry becomes a ``providers[]`` entry
        so the lane it already serves keeps its upstream.  A provider may join
        several times, each with its own upstream model; only the same lane
        twice is skipped.

        Args:
            model: The model entry's name.
            provider: The provider the new lane names.
            upstream: The lane's upstream model, or ``None``.
            weight: The new lane's weight.  ``None`` writes no weight, which is
                how the editor's own lane add leaves the default.
            capabilities: Capabilities for the new lane; written only when
                non-empty.
            string_capabilities: Capabilities written when a bare string entry
                becomes a provider list; it stores no capabilities of its own.

        Returns:
            ``"merged"`` when the lane was added, ``"skipped"`` when it was
            already there, ``"ignored"`` when the entry cannot hold a lane.
        """
        models = self._existing_section("models")
        if models is None or model not in models:
            return "ignored"
        existing = models[model]
        outcome = lane_outcome_of(existing, lane_key(provider, upstream))
        if outcome != "merged":
            return outcome
        link = make_lane(provider, upstream, weight=weight, capabilities=capabilities)
        if isinstance(existing, str):
            old = make_lane(existing, None, weight=1)
            models[model] = {
                "providers": [old, link],
                "capabilities": list(
                    ["text"] if string_capabilities is None else string_capabilities
                ),
            }
            return "merged"
        if not isinstance(existing, dict):
            return "ignored"
        if isinstance(existing.get("providers"), list):
            existing["providers"].append(link)
            return "merged"
        provider_name = existing.get("provider")
        if isinstance(provider_name, str) and provider_name:
            old_upstream = existing.pop("upstream_model", None)
            existing.pop("provider")
            existing["providers"] = [
                make_lane(provider_name, old_upstream, weight=1),
                link,
            ]
            return "merged"
        return "ignored"

    def resolve_lane(
        self, model: str, provider: str, upstream: str | None = None
    ) -> Lane:
        """Return the lane a request addresses, or raise why it cannot.

        A provider that appears on several lanes needs *upstream*: guessing
        would edit or remove a lane the operator did not mean.

        Raises:
            ConfigDocumentError: The model is missing, the provider is not on
                it, or the name alone is ambiguous.
        """
        entry = self.model_entry(model)
        if entry is None:
            raise ConfigDocumentError(
                f"Model '{model}' not found", kind="missing_model"
            )
        lanes = lanes_named(entry, provider)
        if upstream is not None:
            lane = lane_key(provider, upstream)
            if lane in lanes:
                return lane
            raise ConfigDocumentError(
                f"Provider '{provider}' not found on model '{model}'",
                kind="missing_lane",
            )
        if len(lanes) > 1:
            listed = ", ".join(
                repr(lane[1]) if lane[1] else "no upstream" for lane in lanes
            )
            raise ConfigDocumentError(
                f"Provider '{provider}' appears on {len(lanes)} lanes of "
                f"model '{model}' ({listed}); send 'upstream_model' to name one",
                kind="ambiguous_lane",
            )
        if not lanes:
            raise ConfigDocumentError(
                f"Provider '{provider}' not found on model '{model}'",
                kind="missing_lane",
            )
        return lanes[0]

    def set_lane_attrs(
        self,
        model: str,
        provider: str,
        *,
        upstream: str | None = None,
        weight: int | None = None,
        enabled: bool | None = None,
        capabilities: Any = None,
        set_capabilities: bool = False,
    ) -> bool:
        """Change one lane's weight, switch or capability override.

        A provider entry turned off keeps its place in the list with
        ``enabled: false``, so the operator can turn it back on instead of
        re-adding it.  ``enabled`` true removes the key, which is the default.
        A lane stored as a bare name is promoted to an object to hold the
        value.

        Returns:
            ``True`` when the lane was found, ``False`` otherwise.

        Raises:
            ConfigDocumentError: The model is missing or cannot hold lanes.
        """
        entry = self.model_entry(model)
        if not isinstance(entry, dict) or not isinstance(entry.get("providers"), list):
            raise ConfigDocumentError(
                "Weights are only supported for multi-provider models",
                kind="not_multi_provider",
            )
        target = lane_key(provider, upstream)
        for index, item in enumerate(entry["providers"]):
            if lane_of(item) != target:
                continue
            if isinstance(item, str):
                item = make_lane(item)
                entry["providers"][index] = item
            if weight is not None:
                if weight == 1:
                    item.pop("weight", None)
                else:
                    item["weight"] = weight
            if enabled is not None:
                if enabled:
                    item.pop("enabled", None)
                else:
                    item["enabled"] = False
            if set_capabilities:
                if capabilities:
                    item["capabilities"] = list(capabilities)
                else:
                    item.pop("capabilities", None)
            return True
        return False

    def reorder_lanes(self, model: str, providers: Any) -> None:
        """Put a model's provider lanes in the order given.

        Two lists are legal.  One names every entry and is written as given, so
        the Models page's menu can carry a switched-off lane too.  The other
        names only the lanes the Routing board reads; a hidden lane keeps the
        slot it already holds.

        Raises:
            ConfigDocumentError: The entry has no lane list, the order is not a
                list of names, a name is not on the model, or the list is not a
                permutation of the visible lanes.
        """
        entry = self.model_entry(model)
        if not isinstance(entry, dict) or "providers" not in entry:
            raise ConfigDocumentError(
                "Order is only supported for multi-provider models",
                kind="not_multi_provider",
            )
        if not isinstance(providers, list) or not all(
            isinstance(item, str) for item in providers
        ):
            raise ConfigDocumentError(
                "'providers' must be a list of provider names",
                kind="invalid_order",
            )
        raw = entry["providers"]
        if not isinstance(raw, list):
            raise ConfigDocumentError(
                "Order is only supported for multi-provider models",
                kind="not_multi_provider",
            )
        by_name = {entry_name(item): item for item in raw}
        if len(providers) == len(by_name) and set(providers) == set(by_name):
            entry["providers"] = [by_name[name] for name in providers]
            return
        raw_providers = self._existing_section("providers")
        visible = [item for item in raw if not lane_hidden(item, raw_providers)]
        visible_names = {entry_name(item) for item in visible}
        unknown = [name for name in providers if name not in visible_names]
        if unknown:
            raise ConfigDocumentError(
                f"Provider '{unknown[0]}' is not on model '{model}'",
                kind="unknown_provider",
            )
        if len(providers) != len(visible) or len(set(providers)) != len(providers):
            missing = sorted(visible_names - set(providers))
            detail = (
                f"missing {', '.join(repr(item) for item in missing)}"
                if missing
                else "a name appears twice"
            )
            raise ConfigDocumentError(
                f"The new order must name every provider of model "
                f"'{model}' once: {detail}",
                kind="invalid_order",
            )
        wanted = iter([str(item) for item in providers])
        entry["providers"] = [
            by_name[next(wanted)] if not lane_hidden(item, raw_providers) else item
            for item in raw
        ]

    def rename_provider(self, rename_from: str, name: str) -> None:
        """Rename one provider and rewrite every model reference to it.

        Args:
            rename_from: The provider's current config key.
            name: The new config key.

        Raises:
            ConfigDocumentError: The old provider is missing or the new name
                is already used.
        """
        if not isinstance(name, str) or not name:
            raise ConfigDocumentError(
                "A provider name is required", kind="invalid_provider_name"
            )
        if rename_from == name:
            return
        providers = self._existing_section("providers")
        if providers is None or rename_from not in providers:
            raise ConfigDocumentError(
                f"Original provider '{rename_from}' not found",
                kind="missing_provider",
            )
        if name in providers:
            raise ConfigDocumentError(
                f"Provider '{name}' already exists", kind="provider_exists"
            )

        # The shadowed legacy sections follow the rename, and a shadowed
        # section that already defines the new name would have its account
        # replaced: refuse before anything changes.  ``legacy_types_shadowed_by``
        # reads the unified entry, so this runs while it still has its old name.
        try:
            rename_legacy_provider(self.data, rename_from, name)
        except ValueError as exc:
            raise ConfigDocumentError(str(exc), kind="legacy_conflict") from exc
        rename_legacy_refs(self.data, rename_from, name)

        # Rebuild in place so the renamed entry keeps its position.
        items = list(providers.items())
        providers.clear()
        for key, value in items:
            providers[name if key == rename_from else key] = value

        models = self.data.get("models")
        if isinstance(models, dict):
            for model_name, value in models.items():
                if isinstance(value, str):
                    if value == rename_from:
                        models[model_name] = name
                else:
                    rename_model_provider_refs(value, rename_from, name)

    def remove_lane(
        self,
        model: str,
        provider: str,
        upstream: str | None = None,
        *,
        exact: bool = False,
    ) -> bool:
        """Remove one provider lane from *model*.

        The last lane is refused: an entry with no lane is not routable, so
        deleting the model is a different action.  A provider that appears on
        several lanes must name the lane with *upstream*, unless the caller
        already resolved it and passes *exact*.

        Args:
            model: The model entry's name.
            provider: The provider whose lane is removed.
            upstream: The lane's upstream model, or ``None`` when the provider
                appears once.
            exact: Use *upstream* as the lane key without re-resolving it.
                An empty string and ``None`` both name the lane without an
                upstream override.

        Returns:
            ``True`` when a lane was removed, ``False`` when the model does
            not name that lane.

        Raises:
            ConfigDocumentError: The model is missing, the lane is ambiguous,
                or it is the model's last lane.
        """
        models = self._existing_section("models")
        if models is None or model not in models:
            raise ConfigDocumentError(
                f"Model '{model}' not found", kind="missing_model"
            )
        existing = models[model]
        target = lane_key(provider, upstream)
        if upstream is None and not exact:
            lanes = lanes_named(existing, provider)
            if len(lanes) > 1:
                listed = ", ".join(
                    repr(lane[1]) if lane[1] else "no upstream" for lane in lanes
                )
                raise ConfigDocumentError(
                    f"Provider '{provider}' appears on {len(lanes)} lanes of "
                    f"model '{model}' ({listed}); send 'upstream_model' to "
                    "name one",
                    kind="ambiguous_lane",
                )
            if lanes:
                target = lanes[0]

        if entry_uses_single_provider(existing):
            if target in lanes_named(existing, provider):
                raise ConfigDocumentError(
                    f"'{model}' has one lane left; turn it off, or delete "
                    "the model instead",
                    kind="last_lane",
                )
            return False
        if not isinstance(existing, dict):
            raise ConfigDocumentError("Invalid model entry", kind="invalid_model")

        lanes = existing.get("providers")
        if not isinstance(lanes, list):
            raise ConfigDocumentError("Invalid model entry", kind="invalid_model")
        remaining = [item for item in lanes if lane_of(item) != target]
        if len(remaining) == len(lanes):
            return False
        if not remaining:
            raise ConfigDocumentError(
                f"'{model}' has one lane left; turn it off, or delete "
                "the model instead",
                kind="last_lane",
            )

        # A rule may only name a provider the route still lists.  It survives
        # while another lane of the same provider remains.
        if not any(
            (lane := lane_of(item)) is not None and lane[0] == provider
            for item in remaining
        ):
            drop_rules_naming(existing, provider)
        if len(remaining) == 1:
            self._collapse_to_single_provider(
                self.models, model, existing, remaining[0]
            )
        else:
            existing["providers"] = remaining
        return True

    def remove_provider_lanes(self, model: str, provider: str) -> str | None:
        """Remove every lane of *provider* from *model*.

        Args:
            model: The model entry's name.
            provider: The provider being removed from the document.

        Returns:
            ``"deleted"`` when the entry named no other lane and is gone;
            ``"trimmed"`` when it kept the lanes that remain; ``None`` when it
            does not name *provider* at all.
        """
        models = self._existing_section("models")
        if models is None:
            return None
        return self._remove_provider_lanes_from(models, model, provider)

    def _remove_provider_lanes_from(
        self, section: dict[str, Any], model: str, provider: str
    ) -> str | None:
        """Remove every lane of *provider* from one section's model entry."""
        existing = section.get(model)
        if existing is None:
            return None
        lanes = lanes_named(existing, provider)
        if not lanes:
            return None
        drop_rules_naming(existing, provider)
        if entry_uses_single_provider(existing):
            del section[model]
            return "deleted"
        if not isinstance(existing, dict):
            return None
        raw_lanes = existing.get("providers")
        if not isinstance(raw_lanes, list):
            return None
        remaining = [item for item in raw_lanes if lane_of(item) not in lanes]
        if not remaining:
            del section[model]
            return "deleted"
        if len(remaining) == 1:
            self._collapse_to_single_provider(section, model, existing, remaining[0])
        else:
            existing["providers"] = remaining
        return "trimmed"

    def remove_provider(self, name: str, *, cascade: str = "refuse") -> ProviderRemoval:
        """Remove a provider entry from the document.

        Args:
            name: The provider's config key.
            cascade: What to do with models that name the provider.
                ``"refuse"`` leaves the document untouched and raises
                ``provider_in_use``; ``"trim"`` removes the provider's lanes
                and deletes a model only when no lane remains; ``"delete"``
                deletes every affected model whole.

        Returns:
            The models that were trimmed or deleted with the provider.

        Raises:
            ConfigDocumentError: The provider is missing, *cascade* is not a
                known mode, or models still use it while *cascade* is
                ``"refuse"``.
        """
        if cascade not in ("refuse", "trim", "delete"):
            raise ConfigDocumentError(
                f"unknown cascade {cascade!r}; expected 'refuse', 'trim' or 'delete'",
                kind="invalid_cascade",
            )
        providers = self._existing_section("providers")
        if providers is None or name not in providers:
            raise ConfigDocumentError(
                f"provider {name!r} does not exist", kind="missing_provider"
            )
        used = self.models_using_provider(name)
        if used and cascade == "refuse":
            raise ConfigDocumentError(
                f"provider {name!r} is used by models: {', '.join(sorted(used))}",
                kind="provider_in_use",
            )
        deleted, trimmed = self._cascade_provider_removal(name, cascade)
        self.delete_provider_entry(name)
        return ProviderRemoval(
            tuple(dict.fromkeys(deleted)), tuple(dict.fromkeys(trimmed))
        )

    def _cascade_provider_removal(
        self, name: str, cascade: str
    ) -> tuple[list[str], list[str]]:
        """Remove the provider's lanes or affected models from every section.

        The main model section and the legacy typed sections both name the
        provider.  A same-named legacy entry is the same account: the loader
        merges the typed pools with the unified one winning, so it must not
        become live when the unified entry leaves.
        """
        deleted: list[str] = []
        trimmed: list[str] = []
        sections: list[dict[str, Any]] = []
        main_models = self._existing_section("models")
        if main_models is not None:
            sections.append(main_models)
        sections.extend(
            section
            for _type_name, section in legacy_model_sections(
                self.data, legacy_types_shadowed_by(self.data, name)
            )
        )
        for section in sections:
            affected = [
                str(model)
                for model, value in section.items()
                if name in model_provider_names(value)
            ]
            for model in affected:
                if cascade == "delete":
                    section.pop(model, None)
                    deleted.append(model)
                    continue
                outcome = self._remove_provider_lanes_from(section, model, name)
                if outcome == "deleted":
                    deleted.append(model)
                elif outcome == "trimmed":
                    trimmed.append(model)
        return deleted, trimmed

    def delete_provider_entry(self, name: str) -> Any:
        """Remove one provider entry and return it.

        A same-named entry in a legacy ``<type>_providers`` section goes with
        it, for the same reason: it is shadowed while the unified entry exists
        and would otherwise start serving when that entry is deleted.

        Raises:
            ConfigDocumentError: The provider is missing.
        """
        providers = self._existing_section("providers")
        if providers is None or name not in providers:
            raise ConfigDocumentError(
                f"Provider '{name}' not found", kind="missing_provider"
            )
        entry = providers[name]
        # ``drop_legacy_provider`` reads the unified entry to decide which
        # legacy sections it shadows, so it runs before the entry goes.
        drop_legacy_provider(self.data, name)
        del providers[name]
        return entry

    def _existing_section(self, key: str) -> dict[str, Any] | None:
        value = self.data.get(key)
        return value if isinstance(value, dict) else None

    def _section(self, key: str) -> dict[str, Any]:
        value = self.data.get(key)
        if value is None:
            value = {}
            self.data[key] = value
        if not isinstance(value, dict):
            raise ConfigDocumentError(f"'{key}' must be an object", kind="invalid")
        return value

    def _collapse_to_single_provider(
        self, section: dict[str, Any], name: str, existing: dict[str, Any], sole: Any
    ) -> None:
        """Collapse a multi-provider model to the single-provider format.

        The survivor keeps the lane row's on/off state and capability
        override.  The entry-level fields and the routing block stay because
        they belong to the model, not to the lane that was removed.
        """
        sole_name = sole if isinstance(sole, str) else sole.get("name", "")
        entry: dict[str, Any] = {"provider": sole_name}
        declared = sole.get("upstream_model") if isinstance(sole, dict) else None
        upstream = declared or existing.get("upstream_model")
        if upstream:
            entry["upstream_model"] = upstream
        for key in (
            "capabilities",
            "type",
            "enabled",
            "flatten_system",
            "timeout",
            "reasoning_override",
            "url_template",
            "stream_url_template",
            "max_tool_description_length",
            # The limits are entry-level fields, not the lane's: dropping
            # them would silently remove a cap from a model that lost one lane.
            *CONTEXT_WINDOW_KEYS,
            *MAX_OUTPUT_TOKENS_KEYS,
            "routing",
            "strategy",
            "failover_on_error",
            "failover_on_quota",
        ):
            if key in existing:
                entry[key] = existing[key]
        if isinstance(sole, dict):
            if sole.get("enabled") is False:
                entry["enabled"] = False
            caps = sole.get("capabilities")
            if caps:
                entry["capabilities"] = caps
        section[name] = entry
