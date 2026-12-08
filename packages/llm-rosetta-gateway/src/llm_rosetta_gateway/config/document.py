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
    drop_rules_naming,
    entry_uses_single_provider,
    lane_key,
    lane_of,
    lanes_named,
    model_provider_names,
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
        """Return the model names that route through *provider* on any lane."""
        models = self.data.get("models")
        if not isinstance(models, dict):
            return []
        return [
            str(model)
            for model, value in models.items()
            if provider in model_provider_names(value)
        ]

    def lanes(self, entry: Any, provider: str) -> list[Lane]:
        """Return every lane of *provider* a model entry lists."""
        return lanes_named(entry, provider)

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

        # Rebuild in place so the renamed entry keeps its position.
        items = list(providers.items())
        providers.clear()
        for key, value in items:
            providers[name if key == rename_from else key] = value

        models = self.data.get("models")
        if not isinstance(models, dict):
            return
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
            self._collapse_to_single_provider(model, existing, remaining[0])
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
        existing = models.get(model)
        if existing is None:
            return None
        lanes = lanes_named(existing, provider)
        if not lanes:
            return None
        drop_rules_naming(existing, provider)
        if entry_uses_single_provider(existing):
            del models[model]
            return "deleted"
        if not isinstance(existing, dict):
            return None
        raw_lanes = existing.get("providers")
        if not isinstance(raw_lanes, list):
            return None
        remaining = [item for item in raw_lanes if lane_of(item) not in lanes]
        if not remaining:
            del models[model]
            return "deleted"
        if len(remaining) == 1:
            self._collapse_to_single_provider(model, existing, remaining[0])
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
        deleted: list[str] = []
        trimmed: list[str] = []
        if cascade == "trim":
            for model in used:
                outcome = self.remove_provider_lanes(model, name)
                if outcome == "deleted":
                    deleted.append(model)
                elif outcome == "trimmed":
                    trimmed.append(model)
        elif cascade == "delete":
            models = self.models
            for model in used:
                models.pop(model, None)
                deleted.append(model)
        self.delete_provider_entry(name)
        return ProviderRemoval(tuple(deleted), tuple(trimmed))

    def delete_provider_entry(self, name: str) -> Any:
        """Remove one provider entry and return it.

        Raises:
            ConfigDocumentError: The provider is missing.
        """
        providers = self._existing_section("providers")
        if providers is None or name not in providers:
            raise ConfigDocumentError(
                f"Provider '{name}' not found", kind="missing_provider"
            )
        return providers.pop(name)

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
        self, name: str, existing: dict[str, Any], sole: Any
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
        self.models[name] = entry
