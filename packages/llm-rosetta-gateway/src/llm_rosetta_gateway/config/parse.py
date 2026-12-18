"""Provider and model parsing.

Everything that turns the ``providers`` / ``models`` sections of a document
into the pools :class:`~config.core.GatewayConfig` routes through.  Each
function takes the config object it fills, so the parsing reads as it did as a
method while living in its own module.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .errors import RetiredConfigName
from .references import MODEL_PROVIDER_KEYS
from ..routing import ModelRoute, ProviderEntry, strategy_for
from ..routing.model_routing import parse_model_routing, routing_from_legacy

if TYPE_CHECKING:
    from .core import GatewayConfig


logger = logging.getLogger("llm-rosetta-gateway")

#: The capabilities a provider entry may declare.  These are the only names a
#: request can require, so an unknown one reserves nothing: a typo would
#: silently narrow the entry to no traffic at all, which is why it is refused.
ENTRY_CAPABILITIES = frozenset({"text", "vision", "tools", "reasoning"})


@dataclass(frozen=True, slots=True)
class EmulatedBatchLimits:
    """What an emulated batch may carry, and how it runs (#1509 B5).

    An emulated batch spends the interactive pool: every item is an ordinary
    request, so the defaults are deliberately low — a 50 000-item batch must
    be a configuration change, not an accident.

    Attributes:
        max_items: The most items one emulated batch may carry.
        max_bytes: The most request bytes one emulated batch may carry.
        window_seconds: How long an emulated batch may run before its
            unfinished items are marked expired.
        attempts: How many times one item is tried before its failure line.
        concurrency: Bounded in-flight requests per provider.
        workers: How many emulated batches may run at once.
    """

    max_items: int = 500
    max_bytes: int = 5_000_000
    window_seconds: int = 86_400
    attempts: int = 3
    concurrency: int = 4
    workers: int = 2


#: What ``emulated_batch`` may declare.
_EMULATED_BATCH_KEYS: tuple[str, ...] = (
    "max_items",
    "max_bytes",
    "window_seconds",
    "attempts",
    "concurrency",
    "workers",
)


def parse_emulated_batch(raw: Any) -> EmulatedBatchLimits:
    """Read the ``emulated_batch`` section, or the defaults.

    Args:
        raw: The section's value, or ``None`` when it is absent.

    Returns:
        The limits.

    Raises:
        ValueError: The section is not a mapping, carries an unknown key, or
            a value is not a positive integer.
    """
    if raw is None:
        return EmulatedBatchLimits()
    if not isinstance(raw, dict):
        raise ValueError("emulated_batch must be a mapping")
    unknown = sorted(set(raw) - set(_EMULATED_BATCH_KEYS))
    if unknown:
        raise ValueError(
            f"emulated_batch: unknown key(s) {', '.join(unknown)}; "
            f"known keys are {', '.join(_EMULATED_BATCH_KEYS)}"
        )
    values: dict[str, int] = {}
    for key in _EMULATED_BATCH_KEYS:
        value = raw.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"emulated_batch.{key} must be a positive integer")
        values[key] = value
    return EmulatedBatchLimits(**values)


#: The retention a batch result gets when its dialect has no setting: the
#: window the vendor itself keeps the result (Gemini's is 24 hours).
_VENDOR_TTL_DAYS: Mapping[str, int] = {
    "openai_file": 30,
    "anthropic_inline": 29,
    "gemini_inline": 1,
    "gemini_file": 1,
}


@dataclass(frozen=True, slots=True)
class BatchResultsSettings:
    """Where a batch's stored results live, and how long they are kept.

    Attributes:
        dir: The directory result files and client uploads are stored in.
            ``None`` means the gateway's data directory (``batch_files/``
            beside ``gateway.db``), which is what every deployment used before
            this section existed.
        ttl_days: The fallback retention for a result whose dialect has no
            explicit entry.  An explicitly configured value also replaces the
            vendor-matched per-dialect defaults; per-dialect entries still win.
        ttl_days_by_dialect: Per-dialect retention, overriding *ttl_days*.
            Unset, it holds the vendor windows the batch records carry
            (OpenAI 30 days, Anthropic 29, Gemini 24 hours).
        max_bytes: The largest client-facing result a terminal batch may
            materialize.  A JSONL result is counted as it is written; a
            Gemini inline container must be whole in memory, so this is that
            container's hard ceiling.
    """

    dir: str | None = None
    ttl_days: int = 30
    ttl_days_by_dialect: Mapping[str, int] = field(
        default_factory=lambda: dict(_VENDOR_TTL_DAYS)
    )
    max_bytes: int = 16 * 1024 * 1024

    def ttl_for(self, dialect: str) -> int:
        """The retention, in days, for *dialect*."""
        return self.ttl_days_by_dialect.get(dialect, self.ttl_days)


@dataclass(frozen=True, slots=True)
class BatchCleanupSettings:
    """The periodic purge of expired batch results.

    Attributes:
        enabled: Run the purge at all.  A deployment that cleans its data
            directory another way turns this off.
        interval_hours: How often a successful purge may run again.  The
            schedule survives a restart through the jobs table.
    """

    enabled: bool = True
    interval_hours: int = 6


@dataclass(frozen=True, slots=True)
class BatchSettings:
    """The ``batch`` section: result storage and its periodic cleanup."""

    results: BatchResultsSettings = field(default_factory=BatchResultsSettings)
    cleanup: BatchCleanupSettings = field(default_factory=BatchCleanupSettings)


_BATCH_KEYS: tuple[str, ...] = ("results", "cleanup")
_BATCH_RESULTS_KEYS: tuple[str, ...] = (
    "dir",
    "ttl_days",
    "ttl_days_by_dialect",
    "max_bytes",
)
_BATCH_CLEANUP_KEYS: tuple[str, ...] = ("enabled", "interval_hours")


def _positive_int(raw: Mapping[str, Any], key: str, where: str) -> int:
    value = raw[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{where}.{key} must be a positive integer")
    return value


def _unknown_keys(raw: Mapping[str, Any], known: tuple[str, ...], where: str) -> None:
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {', '.join(unknown)}; "
            f"known keys are {', '.join(known)}"
        )


def parse_batch_settings(raw: Any) -> BatchSettings:
    """Read the ``batch`` section, or the defaults.

    Args:
        raw: The section's value, or ``None`` when it is absent.

    Returns:
        The settings.

    Raises:
        ValueError: A section is not a mapping, carries an unknown key, or a
            value has the wrong shape or is not positive.
    """
    if raw is None:
        return BatchSettings()
    if not isinstance(raw, Mapping):
        raise ValueError("batch must be a mapping")
    _unknown_keys(raw, _BATCH_KEYS, "batch")

    raw_results = raw.get("results")
    if raw_results is None:
        raw_results = {}
    if not isinstance(raw_results, Mapping):
        raise ValueError("batch.results must be a mapping")
    _unknown_keys(raw_results, _BATCH_RESULTS_KEYS, "batch.results")

    directory = raw_results.get("dir")
    if directory is not None and (not isinstance(directory, str) or not directory):
        raise ValueError("batch.results.dir must be a non-empty string")

    ttl_days = (
        _positive_int(raw_results, "ttl_days", "batch.results")
        if "ttl_days" in raw_results
        else 30
    )
    max_bytes = (
        _positive_int(raw_results, "max_bytes", "batch.results")
        if "max_bytes" in raw_results
        else 16 * 1024 * 1024
    )
    raw_by_dialect = raw_results.get("ttl_days_by_dialect")
    if raw_by_dialect is None:
        raw_by_dialect = {}
    if not isinstance(raw_by_dialect, Mapping):
        raise ValueError("batch.results.ttl_days_by_dialect must be a mapping")
    # An explicit global retention replaces the vendor-matched defaults;
    # per-dialect entries then override either base.
    by_dialect: dict[str, int] = (
        {} if "ttl_days" in raw_results else dict(_VENDOR_TTL_DAYS)
    )
    for dialect, value in raw_by_dialect.items():
        if not isinstance(dialect, str) or not dialect:
            raise ValueError(
                "batch.results.ttl_days_by_dialect keys must be dialect names"
            )
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(
                f"batch.results.ttl_days_by_dialect.{dialect} must be a "
                "positive integer"
            )
        by_dialect[dialect] = value

    raw_cleanup = raw.get("cleanup")
    if raw_cleanup is None:
        raw_cleanup = {}
    if not isinstance(raw_cleanup, Mapping):
        raise ValueError("batch.cleanup must be a mapping")
    _unknown_keys(raw_cleanup, _BATCH_CLEANUP_KEYS, "batch.cleanup")
    enabled = raw_cleanup.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("batch.cleanup.enabled must be true or false")
    interval_hours = (
        _positive_int(raw_cleanup, "interval_hours", "batch.cleanup")
        if "interval_hours" in raw_cleanup
        else 6
    )

    return BatchSettings(
        results=BatchResultsSettings(
            dir=directory,
            ttl_days=ttl_days,
            ttl_days_by_dialect=by_dialect,
            max_bytes=max_bytes,
        ),
        cleanup=BatchCleanupSettings(enabled=enabled, interval_hours=interval_hours),
    )


def parse_entry_capabilities(raw: Any, *, label: str) -> tuple[str, ...] | None:
    """Read one provider entry's ``capabilities`` field.

    ``None`` and ``[]`` both mean "declares nothing": the entry inherits the
    provider's own capabilities.  The file and the admin therefore agree on
    what an empty list means, instead of one deleting the key and the other
    keeping a declaration that covers nothing.

    Args:
        raw: The field's value, or ``None`` when it is absent.
        label: The config path, for the error message.

    Returns:
        The capability names, lowercased, or ``None`` for "inherit".

    Raises:
        ValueError: If the value is not a list of known names.
    """
    if raw is None:
        return None
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        raise ValueError(
            f"config: {label} has invalid capabilities {raw!r} (must be a list of names)"
        )
    names = [item.strip().lower() for item in raw]
    unknown = sorted(set(names) - ENTRY_CAPABILITIES)
    if unknown:
        raise ValueError(
            f"config: {label} declares unknown "
            f"{'capability' if len(unknown) == 1 else 'capabilities'} "
            f"{', '.join(unknown)}; known: {', '.join(sorted(ENTRY_CAPABILITIES))}"
        )
    return tuple(names) or None


def parse_models(
    raw_models: dict[str, Any],
    raw_providers: dict[str, dict[str, str]],
    known_providers: dict[str, dict[str, str]] | None = None,
) -> tuple[dict[str, ModelRoute], dict[str, list[str]], dict[str, str]]:
    """Parse model routing entries from config.

    Supports string, single-provider dict, and multi-provider formats:
      - ``"model": "provider"`` (legacy)
      - ``"model": {"provider": "p", "capabilities": [...]}``
      - ``"model": {"providers": ["p1", "p2"]}`` (equal weight)
      - ``"model": {"providers": [{"name": "p1", "weight": 3}, ...]}``

    Models referencing missing providers are skipped.  A provider the operator
    switched off keeps its place in the document but takes no traffic, so its
    lanes are skipped too — and named as disabled rather than missing, which
    is what *known_providers* is for: it is the unfiltered map, and the only
    way to tell the two apart.

    Returns:
        Tuple of (models, model_capabilities, model_upstream_names).
    """
    models: dict[str, ModelRoute] = {}
    model_capabilities: dict[str, list[str]] = {}
    model_upstream_names: dict[str, str] = {}
    for name, value in raw_models.items():
        route = parse_model_route(
            name, value, raw_providers, known_providers=known_providers
        )
        if route is None:
            continue
        models[name] = route
        caps, upstream = extract_model_metadata(value)
        if caps is not None:
            model_capabilities[name] = caps
        if upstream:
            model_upstream_names[name] = upstream
    return models, model_capabilities, model_upstream_names


def _note_skipped_provider(
    model_name: str,
    provider: str,
    known_providers: dict[str, dict[str, str]] | None,
) -> None:
    """Say why a lane was dropped, and whether the provider exists at all.

    The routed map has the disabled providers filtered out, so a lane naming
    one used to be reported as "not found" — a statement the document
    contradicts, and the only trace of a lane the panel still shows.
    """
    if known_providers is not None and provider in known_providers:
        logger.warning(
            "Model %r: provider %r is disabled, skipping", model_name, provider
        )
    else:
        logger.warning(
            "Model %r: provider %r not found, skipping", model_name, provider
        )


def apply_shim_default_capabilities(
    raw_models: dict[str, Any],
    models: dict[str, ModelRoute],
    model_capabilities: dict[str, list[str]],
    shim_names: dict[str, str | None],
) -> set[str]:
    """Give a model with no ``capabilities`` its first provider's shim default.

    An explicit per-model ``capabilities`` list is never touched.  The shim of
    the route's first provider decides, the same provider ``/v1/models`` names.

    Returns:
        The model names this filled from a shim's ``default_capabilities``.
        Together with the models carrying an explicit ``capabilities`` list,
        these are the models whose capabilities someone actually *declared* —
        the only ones routing and the proxy's enforcement treat as declared
        (#1908).  A model absent from both is undeclared and carries no key
        in ``model_capabilities`` at all; ``config/resolve.py`` resolves it
        through ``resolve_capabilities()`` instead of reading a hardcoded
        guess.
    """
    from llm_rosetta.api import resolve_shim

    filled: set[str] = set()
    for name, route in models.items():
        value = raw_models.get(name)
        if isinstance(value, dict) and "capabilities" in value:
            continue
        shim_name = shim_names.get(route.providers[0].name)
        shim = resolve_shim(shim_name) if shim_name else None
        if shim is not None and shim.default_capabilities:
            model_capabilities[name] = list(shim.default_capabilities)
            filled.add(name)
    return filled


def declared_capability_models(
    raw_models: dict[str, Any],
    shim_filled: set[str],
    model_capabilities: dict[str, list[str]],
) -> frozenset[str]:
    """The models whose capabilities someone declared, explicitly or via a shim.

    A model absent from this set is *undeclared*: nobody said anything, so
    routing must not narrow on it, and the proxy resolves it through the
    shim's own declaration or the wire format's baseline
    (``resolve_capabilities()``) rather than a model-level claim (#1908).

    Args:
        raw_models: The document's ``models:`` section, unfiltered.
        shim_filled: Names :func:`apply_shim_default_capabilities` filled in;
            already a subset of ``model_capabilities`` (it only ever writes
            a key there alongside adding the name).
        model_capabilities: ``GatewayConfig.model_capabilities``, the table
            ``config/resolve.py`` indexes with this function's result.  An
            explicit ``capabilities:`` entry whose provider was removed or
            disabled never gets a key here (``parse_models`` skips it before
            that assignment), so it is filtered against this table's own
            keys rather than a second, separately-derived "did it route"
            set: the result can then never claim a name the table itself
            does not carry, by construction — not by two collections that
            have to be kept in sync by hand.
    """
    explicit = {
        name
        for name, value in raw_models.items()
        if isinstance(value, dict)
        and "capabilities" in value
        and name in model_capabilities
    }
    return frozenset(explicit | shim_filled)


def warn_undeclared_capabilities(
    models: dict[str, ModelRoute],
    declared_models: frozenset[str],
    shim_names: dict[str, str | None],
) -> tuple[str, ...]:
    """Name the providers serving a model that declares no capabilities.

    From #1908 on, a route narrows a request by capability only when the model
    (or the entry) declared one.  A model nobody declared anything for is left
    permissive — routing does not narrow it, and the proxy resolves its
    capabilities through the target shim's own declaration or the wire
    format's baseline (``resolve_capabilities()``), never the generic
    ``["text"]`` this gateway used to hardcode — so no deployed config becomes
    ineligible, or suddenly loses vision/tools/reasoning, overnight.  That
    permissive default is also why an operator who wants capability-aware
    routing must declare it.  This logs one line at load time naming every
    provider in that position, so the omission is visible rather than silent.

    Args:
        models: The parsed routes, by model name.
        declared_models: The models whose capabilities were declared; see
            :func:`declared_capability_models`.
        shim_names: Provider name → its shim name, to name the lever per
            provider.

    Returns:
        The provider names that had at least one undeclared model, sorted.
        Empty when every served model declared its capabilities.
    """
    undeclared: dict[str, set[str]] = {}
    for name, route in models.items():
        if name in declared_models:
            continue
        for entry in route.providers:
            undeclared.setdefault(entry.name, set()).add(name)

    if not undeclared:
        return ()

    names = sorted(undeclared)
    details = "; ".join(
        f"{provider} (models: {', '.join(sorted(undeclared[provider]))}; "
        f"shim: {shim_names.get(provider) or 'none'})"
        for provider in names
    )
    logger.warning(
        "Capability routing is not active for these providers because none of "
        "their models declares capabilities: %s.  A request is not narrowed by "
        "vision/tools/reasoning for them.  Declare `capabilities:` on a model "
        "entry, or `default_capabilities` on the provider's shim, to enable it. "
        "See #1908.",
        details,
    )
    return tuple(names)


def parse_model_route(
    name: str,
    value: Any,
    raw_providers: dict[str, dict[str, str]],
    *,
    known_providers: dict[str, dict[str, str]] | None = None,
) -> ModelRoute | None:
    """Resolve a single model config entry to a :class:`ModelRoute`.

    Returns ``None`` if the model should be skipped.
    """
    if isinstance(value, str):
        if value not in raw_providers:
            _note_skipped_provider(name, value, known_providers)
            return None
        return ModelRoute([ProviderEntry(value)], name)
    if not isinstance(value, dict):
        raise ValueError(f"config: invalid model entry for '{name}'")
    if value.get("enabled") is False:
        return None
    single_key, list_key = MODEL_PROVIDER_KEYS
    if single_key in value and list_key in value:
        raise ValueError(
            f"config: model '{name}' has both {single_key!r} and "
            f"{list_key!r} — use one or the other"
        )
    if list_key in value:
        return parse_multi_provider(
            name, value, raw_providers, known_providers=known_providers
        )
    provider_name = value[single_key]
    if provider_name not in raw_providers:
        _note_skipped_provider(name, provider_name, known_providers)
        return None
    # A single-provider entry carries a routing block like any other: without
    # this the panel would write a block the runtime never reads.
    routing = _model_routing(name, value, {provider_name})
    return ModelRoute(
        [ProviderEntry(provider_name)], name, strategy_for(routing), routing=routing
    )


def declared_provider_names(value: Any) -> list[str]:
    """The providers a model entry names, in declared order.

    The unified schema accepts ``provider`` (singular) or ``providers``
    (a failover list of names or ``{"name": ...}`` entries); a legacy
    entry may be the bare provider name.  Typed-endpoint resolution uses
    this so an embedding/rerank/decision model declared with the list
    form is routed instead of being read as ``provider: ''``.

    A lane turned off is still a declaration — the entry keeps it for the
    operator to switch back on — so it stays in this list.  The typed
    candidate pool drops it separately.
    """
    if isinstance(value, str):
        return [value] if value else []
    if not isinstance(value, dict):
        return []
    single_key, list_key = MODEL_PROVIDER_KEYS
    single = value.get(single_key)
    if isinstance(single, str) and single:
        return [single]
    raw_list = value.get(list_key)
    if not isinstance(raw_list, list):
        return []
    names: list[str] = []
    for item in raw_list:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])
    return [name for name in names if name]


def _declared_lane_pairs(value: Any) -> list[tuple[str, str | None]]:
    """The ``(provider, upstream_model)`` pairs a model entry names, in order.

    One provider may appear several times, each lane asking for its own
    upstream model; the pair is what tells them apart.
    """
    if isinstance(value, str):
        return [(value, None)] if value else []
    if not isinstance(value, dict):
        return []
    single_key, list_key = MODEL_PROVIDER_KEYS
    single = value.get(single_key)
    if isinstance(single, str) and single:
        return [(single, value.get("upstream_model") or None)]
    raw_list = value.get(list_key)
    if not isinstance(raw_list, list):
        return []
    pairs: list[tuple[str, str | None]] = []
    for item in raw_list:
        if isinstance(item, str):
            pairs.append((item, None))
        elif isinstance(item, dict) and isinstance(item.get("name"), str):
            pairs.append((item["name"], item.get("upstream_model") or None))
    return [(name, upstream) for name, upstream in pairs if name]


def declared_model_lanes(
    models_raw: Any, providers: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    """Every provider each model names, with its weight, in declared order.

    ``parse_models`` drops a lane whose provider the operator switched off —
    the proxy must not route it.  The admin panel needs the other view: the
    lanes the document declares, including the ones that cannot serve, so a
    provider the gateway took out does not vanish from the Routing board.

    Args:
        models_raw: The config document's ``models`` section, unparsed.
        providers: Every declared provider, disabled ones included.

    Returns:
        One list per model; one item per **lane** — ``{"name",
        "upstream_model", "weight", "enabled"}``.  A provider listed twice
        with different upstream models yields two items, each with its own
        weight and switch.
    """
    lanes: dict[str, list[dict[str, Any]]] = {}
    if not isinstance(models_raw, dict):
        return lanes
    for model, value in models_raw.items():
        weights: dict[tuple[str, str | None], Any] = {}
        enabled: dict[tuple[str, str | None], bool] = {}
        raw_list = (
            value.get(MODEL_PROVIDER_KEYS[1]) if isinstance(value, dict) else None
        )
        # A single-provider entry has no lane list: its entry-level `enabled`
        # is the only switch the lane has, so it is reported as the lane's own.
        shorthand = not isinstance(raw_list, list)
        model_off = isinstance(value, dict) and value.get("enabled") is False
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, dict) and isinstance(item.get("name"), str):
                    key = (item["name"], item.get("upstream_model") or None)
                    weights.setdefault(key, item.get("weight", 1))
                    # The lane's own switch is not the provider's: a lane the
                    # model entry turns off is a different state from a
                    # provider that is off everywhere.
                    enabled.setdefault(key, item.get("enabled", True) is not False)
        for name, upstream in _declared_lane_pairs(value):
            if name not in providers:
                continue
            row: dict[str, Any] = {
                "name": name,
                "upstream_model": upstream,
                "weight": _lane_weight(weights.get((name, upstream), 1)),
                "enabled": enabled.get((name, upstream), True)
                and not (model_off and shorthand),
            }
            if model_off and not shorthand:
                # The model-wide switch is a different switch from the lane's;
                # the board shows it as the reason instead of flipping the
                # lane switch, matching the Models page.
                row["model_enabled"] = False
            lanes.setdefault(str(model), []).append(row)
        if str(model) not in lanes:
            lanes[str(model)] = []
    return lanes


def _reject_duplicate_lanes(entries: list[Any], label: str) -> None:
    """Refuse a route that names one candidate twice.

    A candidate is identified by ``(provider, upstream model)`` — see
    :attr:`~.routing.strategy.ProviderEntry.key`.  Two lanes of one provider
    are two candidates; the same pair written twice is one candidate written
    twice, which would double its share of the traffic and make "which lane
    served" arbitrary.  This is the load-time half of the rule the admin's
    merge predicate applies on write.

    Raises:
        ValueError: If two entries share a key.
    """
    seen: set[tuple[str, str | None]] = set()
    for entry in entries:
        if entry.key in seen:
            upstream = entry.upstream_model
            suffix = f" with upstream_model {upstream!r}" if upstream else ""
            raise ValueError(
                f"config: {label} lists provider {entry.name!r}{suffix} more "
                "than once; one provider may serve several upstream models, "
                "but the same one only once"
            )
        seen.add(entry.key)


def _lane_weight(value: Any) -> int:
    """A declared weight, or the default when it is not a usable one."""
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1
        else 1
    )


def extract_model_metadata(value: Any) -> tuple[list[str] | None, str | None]:
    """Extract capabilities and upstream_model from a model entry.

    Returns ``None`` for capabilities when the entry declares none — #1908:
    "undeclared" must stay undeclared here rather than becoming a hardcoded
    guess, so the one place that resolves a missing declaration
    (``resolve_capabilities()``, read through ``config/resolve.py``) is the
    only place that decides what it defaults to.
    """
    if isinstance(value, str):
        return None, None
    caps = value.get("capabilities")
    return (list(caps) if caps is not None else None), value.get("upstream_model")


def _provider_is_declared(
    name: str,
    raw_providers: dict[str, dict[str, str]],
    known_providers: dict[str, dict[str, str]] | None,
) -> bool:
    """Whether the document defines *name*, including a disabled provider."""
    return name in raw_providers or (
        known_providers is not None and name in known_providers
    )


def parse_multi_provider(
    model_name: str,
    value: dict[str, Any],
    raw_providers: dict[str, dict[str, str]],
    *,
    known_providers: dict[str, dict[str, str]] | None = None,
) -> ModelRoute | None:
    """Parse a multi-provider model entry.

    Returns ``None`` if no valid providers remain after filtering.
    """
    raw_list = value[MODEL_PROVIDER_KEYS[1]]
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(
            f"config: model '{model_name}' has empty or invalid 'providers' list"
        )

    entries: list[ProviderEntry] = []
    # Every provider the model names and the document still defines, including
    # the ones a lane or the provider itself switched off.  A routing rule may
    # name a member that is temporarily off: the rule then promotes or pauses
    # nothing until it comes back, which is what the operator asked for by
    # keeping the lane in the entry.  A rule naming a provider the document
    # does not define at all is still an error.
    declared: set[str] = set()
    for item in raw_list:
        if isinstance(item, str):
            pname, weight = item, 1
        elif isinstance(item, dict):
            pname = item.get("name", "")
            weight = int(item.get("weight", 1))
            if not pname:
                raise ValueError(
                    f"config: model '{model_name}' has a provider entry "
                    f"without a 'name' field"
                )
        else:
            raise ValueError(
                f"config: model '{model_name}' has invalid provider entry: {item}"
            )
        if weight < 1:
            raise ValueError(
                f"config: model '{model_name}' provider '{pname}' "
                f"has invalid weight {weight} (must be >= 1)"
            )
        # `failover_on_error` is a property of the model entry, and the engine
        # reads it there.  A lane that carries one would be dropped silently by
        # ProviderEntry, and the admin's collapse would then promote it to the
        # entry the first time a lane was removed — the same key meaning two
        # things.  Refusing it keeps the scope single.
        if isinstance(item, dict) and "failover_on_error" in item:
            raise ValueError(
                f"config: model '{model_name}' provider '{pname}' sets "
                "'failover_on_error' on a lane; set it on the model entry"
            )
        if _provider_is_declared(pname, raw_providers, known_providers):
            declared.add(pname)
        # A provider the operator turned off keeps its place in the list but
        # takes no traffic, so the model can be narrowed without editing the
        # list by hand.
        if isinstance(item, dict) and item.get("enabled") is False:
            continue
        if pname not in raw_providers:
            _note_skipped_provider(model_name, pname, known_providers)
            continue
        upstream = item.get("upstream_model") if isinstance(item, dict) else None
        caps = item.get("capabilities") if isinstance(item, dict) else None
        if caps is not None:
            caps = parse_entry_capabilities(
                caps, label=f"model '{model_name}' provider '{pname}'"
            )
        entries.append(
            ProviderEntry(pname, weight, upstream_model=upstream, capabilities=caps)
        )

    if not entries:
        return None

    _reject_duplicate_lanes(entries, f"model '{model_name}'")
    routing = _model_routing(model_name, value, declared)
    return ModelRoute(entries, model_name, strategy_for(routing), routing=routing)


def _model_routing(model_name: str, value: Any, members: set[str]):
    """Read a model entry's routing block, absorbing the old ``strategy`` key.

    The block is the only place routing is configured.  The pre-block
    ``strategy`` key is still read so an existing config keeps its behaviour,
    but naming both is a mistake the load refuses rather than a silent
    precedence rule.

    A rule may only promote or drop a provider the model declares; naming
    anyone else is a config error here, not a rule that quietly never matches.
    A declared provider that is switched off (as a lane or as a provider) is
    still a valid target: the rule is inert until it is switched back on.
    """
    raw_routing = value.get("routing") if isinstance(value, dict) else None
    legacy = value.get("strategy") if isinstance(value, dict) else None
    if raw_routing is not None and legacy is not None:
        raise ValueError(
            f"config: model '{model_name}' sets both 'strategy' and 'routing'; "
            "move the strategy into routing.strategy"
        )
    if legacy is not None:
        return routing_from_legacy(legacy, label=f"models.{model_name}.strategy")
    routing = parse_model_routing(raw_routing, label=f"models.{model_name}.routing")
    for index, rule in enumerate(routing.rules):
        target = rule.use or rule.pause
        if target not in members:
            raise ValueError(
                f"config: models.{model_name}.routing.rules[{index}] names "
                f"{target!r}, which is not a provider of this model; a rule "
                "may promote or drop a member, never introduce one"
            )
    return routing


def _apply_model_override_entry(
    model_name: str,
    value: dict[str, Any],
    url_templates: dict[str, str],
    stream_url_templates: dict[str, str],
    reasoning_overrides: dict[str, dict[str, Any]],
    flatten_system: dict[str, bool],
    timeouts: dict[str, float],
    max_tool_desc_lengths: dict[str, int],
    supports_custom_tools: dict[str, bool],
    hoist_system_messages: dict[str, bool],
    preflight_token_count: dict[str, bool],
) -> None:
    """Fold one model's override keys into the accumulator dicts."""
    if "url_template" in value:
        url_templates[model_name] = value["url_template"]
    if "stream_url_template" in value:
        stream_url_templates[model_name] = value["stream_url_template"]
    if value.get("reasoning_override"):
        reasoning_overrides[model_name] = value["reasoning_override"]
    if "flatten_system" in value:
        flatten_system[model_name] = bool(value["flatten_system"])
    if "timeout" in value:
        timeouts[model_name] = float(value["timeout"])
    mtdl = value.get("max_tool_description_length")
    if mtdl is not None:
        max_tool_desc_lengths[model_name] = int(mtdl)
    for key, target in (
        ("supports_custom_tools", supports_custom_tools),
        ("hoist_system_messages", hoist_system_messages),
        ("preflight_token_count", preflight_token_count),
    ):
        if key in value and value[key] is not None:
            target[model_name] = bool(value[key])


def parse_model_overrides(
    raw_models: dict[str, Any],
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, dict[str, Any]],
    dict[str, bool],
    dict[str, float],
    dict[str, int],
    dict[str, bool],
    dict[str, bool],
    dict[str, bool],
]:
    """Extract per-model transform overrides and limits.

    The provider-level switches (supports_custom_tools, hoist_system_messages,
    preflight_token_count) are model-overridable too; an entry that omits one
    inherits the provider's value, so it only appears here when written.
    """
    url_templates: dict[str, str] = {}
    stream_url_templates: dict[str, str] = {}
    reasoning_overrides: dict[str, dict[str, Any]] = {}
    flatten_system: dict[str, bool] = {}
    timeouts: dict[str, float] = {}
    max_tool_desc_lengths: dict[str, int] = {}
    supports_custom_tools: dict[str, bool] = {}
    hoist_system_messages: dict[str, bool] = {}
    preflight_token_count: dict[str, bool] = {}
    for model_name, value in raw_models.items():
        if isinstance(value, dict):
            _apply_model_override_entry(
                model_name,
                value,
                url_templates,
                stream_url_templates,
                reasoning_overrides,
                flatten_system,
                timeouts,
                max_tool_desc_lengths,
                supports_custom_tools,
                hoist_system_messages,
                preflight_token_count,
            )
        if model_name not in flatten_system and re.search(
            r"gemini", model_name, re.IGNORECASE
        ):
            flatten_system[model_name] = True
    return (
        url_templates,
        stream_url_templates,
        reasoning_overrides,
        flatten_system,
        timeouts,
        max_tool_desc_lengths,
        supports_custom_tools,
        hoist_system_messages,
        preflight_token_count,
    )


def parse_model_failover(raw_models: dict[str, Any]) -> dict[str, bool]:
    """Read the per-model cross-provider failover flags.

    Failover is **on** unless a model turns it off.  A refusal it reacts to is
    one the client would otherwise receive as an error, and a model with one
    provider has no second attempt to make, so the default asks nothing of the
    ordinary case.

    ``failover_on_error`` is the canonical key and covers quota refusals
    (``402``/``429``), transient upstream failures (``408``, ``500``-``504``,
    ``520``-``524``, ``529``) and capacity refusals.  ``failover_on_quota`` is
    the older spelling; either key set to ``false`` opts the model out.

    A non-boolean value, or both keys present with different values, is a
    config error.  Resolving either silently would switch the feature on or
    off without telling the operator — a quoted ``"false"`` would enable it,
    and a leftover ``failover_on_quota: false`` would override the new key.

    Args:
        raw_models: The ``models`` mapping as it appears in the config.

    Returns:
        ``{model: True}`` for models that have not opted out.
    """
    result: dict[str, bool] = {}
    for name, value in raw_models.items():
        if not isinstance(value, dict):
            result[name] = True
            continue
        on_error = value.get("failover_on_error")
        on_quota = value.get("failover_on_quota")
        for key, flag in (
            ("failover_on_error", on_error),
            ("failover_on_quota", on_quota),
        ):
            if flag is not None and not isinstance(flag, bool):
                raise ValueError(
                    f"config: model '{name}' has a non-boolean {key}: {flag!r}"
                )
        if on_error is not None and on_quota is not None and on_error != on_quota:
            raise ValueError(
                f"config: model '{name}' sets failover_on_error={on_error} and "
                f"failover_on_quota={on_quota} — remove one"
            )
        if on_error is False or on_quota is False:
            continue
        result[name] = True
    return result


def declared_provider_entries(value: Any, *, label: str = "model") -> list[Any]:
    """The providers a model entry names, with the weight each one carries.

    The same shapes :func:`declared_provider_names` reads, kept as entries so
    a typed model's candidate pool carries its weights into the selector.  A
    typed model has no ``upstream_model`` per entry — the model's rename map
    covers that — so only the name and the weight survive.

    A lane turned off (``enabled: false``) is left out, as the LLM parser
    does: the Models page's lane switch is one control for every model type,
    and a typed route that ignored it would keep serving traffic the operator
    just closed.

    Args:
        value: A model entry: a provider name, or an object with ``provider``
            or ``providers``.

    Returns:
        ``ProviderEntry`` values in declared order.
    """
    from ..routing import ProviderEntry

    if isinstance(value, str):
        return [ProviderEntry(name=value)] if value else []
    if not isinstance(value, dict):
        return []
    single_key, list_key = MODEL_PROVIDER_KEYS
    if isinstance(value.get(single_key), str) and value[single_key]:
        return [ProviderEntry(name=value[single_key])]
    raw_list = value.get(list_key)
    if not isinstance(raw_list, list):
        return []
    entries: list[Any] = []
    for item in raw_list:
        if isinstance(item, str):
            entries.append(ProviderEntry(name=item))
        elif isinstance(item, dict) and isinstance(item.get("name"), str):
            if item.get("enabled") is False:
                continue
            weight = item.get("weight", 1)
            try:
                weight = float(weight)
            except (TypeError, ValueError):
                weight = 1.0
            caps = item.get("capabilities")
            entries.append(
                ProviderEntry(
                    name=item["name"],
                    weight=weight,
                    capabilities=parse_entry_capabilities(
                        caps, label=f"provider entry '{item['name']}'"
                    ),
                )
            )
    kept = [entry for entry in entries if entry.name]
    _reject_duplicate_lanes(kept, label)
    return kept


def _check_model_type(name: Any, where: str | None) -> None:
    """Raise :class:`RetiredConfigName` when *name* is a retired model type."""
    from llm_rosetta.api import retired_names

    try:
        retired_names.check_not_retired(name, retired_names.MODEL_TYPE)
    except ValueError as exc:
        raise RetiredConfigName(str(exc), where=where) from None


def declared_model_type(value: Any, where: str | None = None) -> str:
    """The model type a ``models`` entry declares.

    An explicit ``type`` is authoritative and is not validated against the
    registry: an entry that spells a type the registry does not know keeps
    that spelling, and the pools treat it as an unknown non-chat type.  A
    retired spelling (``embedding``, ``decision``) is the exception: it raises
    with its replacement.

    An entry written before the model editor sent that field names its type
    only as a capability — ``capabilities: ["embedding"]``.  Several typed
    capabilities may be present, so the one with the highest priority wins in
    a fixed order — the registry order, with ``llm`` excluded — never the
    order the entry happens to list them in.  That is what keeps the answer
    stable when a hand edit reorders the array.

    A model that also declares ``text`` is a chat model: the typed capability
    is an extra it serves, not its identity, so it stays in the LLM pool.

    Args:
        value: One entry of the ``models`` section.
        where: Its JSON path (``models.<name>``), named in the error for a
            retired spelling.

    Returns:
        A model type name; ``"llm"`` when the entry declares none.

    Raises:
        RetiredConfigName: If the entry spells its type with a retired name.
    """
    from ..model_types import registered_type_names

    if not isinstance(value, dict):
        return "llm"
    declared = value.get("type")
    if declared:
        _check_model_type(declared, f"{where}.type" if where else None)
        return declared

    caps = value.get("capabilities")
    if not isinstance(caps, list) or "text" in caps:
        return "llm"
    for index, cap in enumerate(caps):
        _check_model_type(cap, f"{where}.capabilities[{index}]" if where else None)
    declared_types = {cap for cap in caps if isinstance(cap, str)}
    for name in registered_type_names():
        if name != "llm" and name in declared_types:
            return name
    return "llm"


def distribute_typed_models(config: GatewayConfig, raw_models: dict[str, Any]) -> None:
    """Move models of a non-LLM type from the main models pool
    into the corresponding specialized models dicts.

    The type comes from :func:`declared_model_type`, so an entry that names it
    only as a legacy capability is distributed too.  Uses the model type
    registry to determine which types are valid non-LLM types.  Models whose
    provider lacks the corresponding endpoint config are silently skipped.
    """
    from ..model_types import registered_type_names

    # Build a mapping from type name -> (providers dict, models dict)
    # so the distribution loop is data-driven.
    type_pools: dict[str, tuple[dict[str, Any], dict[str, str]]] = {}
    for tname in registered_type_names():
        if tname == "llm":
            continue
        providers_attr = f"{tname}_providers"
        models_attr = f"{tname}_models"
        if hasattr(config, providers_attr) and hasattr(config, models_attr):
            type_pools[tname] = (
                getattr(config, providers_attr),
                getattr(config, models_attr),
            )

    to_remove: list[str] = []
    for name, value in raw_models.items():
        if not isinstance(value, dict):
            continue
        # An explicit ``type`` or the legacy capability-only spelling; the
        # pools are keyed by the canonical name.
        model_type = declared_model_type(value, f"models.{name}")
        if model_type == "llm" or value.get("enabled") is False:
            continue

        pool = type_pools.get(model_type)
        if pool is None:
            warn_unpooled_type(name, model_type)
            continue

        type_providers, type_models = pool
        # The typed pool reads the lanes this model still has on, and it reads
        # them once: the primary provider and the candidate list must not
        # disagree, or a model whose first lane is off would resolve to it.
        candidates = [
            entry
            for entry in declared_provider_entries(value, label=f"model '{name}'")
            if entry.name in type_providers
        ]
        if candidates:
            # The panel builds its model list and its provider column from
            # `<type>_models`, and the selector from the candidate list; the two
            # have to name the same lane.
            type_models.setdefault(name, candidates[0].name)
            # The whole candidate list, so the selector can score and fail
            # over across a typed model's providers rather than reading the
            # first one only.
            config.typed_model_candidates.setdefault(model_type, {})[name] = candidates
            to_remove.append(name)
        elif any(name_ in type_providers for name_ in declared_provider_names(value)):
            # Every lane this model declares for the type is switched off —
            # `declared_provider_names` keeps the closed ones.  That is a route
            # with no candidate, not a provider missing the endpoint, and the
            # operator needs to be told which one it is.
            logger.warning(
                "Model %r has type=%s but every lane that serves %s is "
                "switched off; the model has no route",
                name,
                model_type,
                model_type,
            )
        else:
            warn_skipped_typed_model(name, model_type, value)

    # Remove from main LLM pool (they belong in the specialized pool).
    # declared_capability_models was computed earlier in __init__, from the
    # model_capabilities this loop is about to shrink: a name popped above
    # but left in that set is exactly #1954's orphan again, reopened on this
    # second path (a model with an explicit `capabilities:` list and a
    # non-llm `type:`), so it is dropped from both together.
    for name in to_remove:
        config.models.pop(name, None)
        config.model_capabilities.pop(name, None)
    if to_remove:
        config.declared_capability_models -= frozenset(to_remove)


def first_pool_provider(value: Any, type_providers: dict[str, Any]) -> str:
    """The first provider a model names that serves the typed endpoint."""
    return next(
        (
            provider
            for provider in declared_provider_names(value)
            if provider in type_providers
        ),
        "",
    )


def warn_unpooled_type(name: str, model_type: str) -> None:
    """Log a typed model whose type has no providers/models pool."""
    from ..model_types import get_model_type

    if get_model_type(model_type) is not None:
        # Type is registered but no providers/models attributes exist yet
        # (e.g. a new type without config integration).
        logger.debug(
            "Model %r has type=%s which is registered but has no config pool — skipped",
            name,
            model_type,
        )


def warn_skipped_typed_model(name: str, model_type: str, value: dict[str, Any]) -> None:
    """Log a typed model none of whose providers serve the endpoint."""
    from ..model_types import get_model_type

    desc = get_model_type(model_type)
    fmt_key = desc.config_format_key if desc else f"{model_type}_format"
    provider_names = declared_provider_names(value)
    declared = provider_names[0] if len(provider_names) == 1 else provider_names
    logger.warning(
        "Model %r has type=%s but provider %r lacks %s — skipped",
        name,
        model_type,
        declared,
        fmt_key,
    )
