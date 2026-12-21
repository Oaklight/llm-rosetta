"""Model type registry for streamlined new-type onboarding.

Provides a declarative ``ModelTypeDescriptor`` registry where adding a new
model type (e.g. "decisions") requires defining one descriptor plus a
pipeline function — no changes needed in ``app.py``, ``config.py``, or
admin routes.

Built-in types registered at import time: ``llm``, ``embeddings``, ``rerank``.

LLM is special: it uses the full converter pipeline via ``_proxy_handler``
in ``app.py``, so its ``pipeline`` is ``None``.  Its routes are still the
descriptor's: ``app.py`` walks :attr:`ModelTypeDescriptor.routes` and picks a
handler by ``source_format``, so the chat path list exists only here.
Non-LLM types (embeddings, rerank, decisions) have their handler in
``app/routes_typed.py`` (``BUILTIN_HANDLERS``): this module sits below the
pipelines and names none of them.  A type registered from outside points its
descriptor's ``pipeline`` at its own handler.

Every descriptor takes its format list from the format catalog
(:mod:`llm_rosetta.formats`), the LLM route list from each format's
``route_path``, and a typed type's ``default_format`` / ``default_path`` from
the catalog's own helpers, rather than restating them — so one catalog record
offers a new format everywhere: config validation, the admin payload, the
provider card, the chat routes and the typed endpoints.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RouteSpec:
    """Describes a single HTTP route for a model type.

    Attributes:
        path: URL path (e.g. ``"/v1/embeddings"``).
        methods: HTTP methods (e.g. ``["POST"]``).
        source_format: Optional source format identifier for LLM routes
            (e.g. ``"chat_completions"``).  ``None`` for non-LLM types whose
            descriptor carries a ``detect_source_format`` callable.
    """

    path: str
    methods: list[str] = field(default_factory=lambda: ["POST"])
    source_format: str | None = None


@dataclass(frozen=True)
class ModelTypeDescriptor:
    """Declarative description of a model type.

    Attributes:
        name: Canonical type name (``"llm"``, ``"embeddings"``, ``"rerank"``).
        routes: HTTP routes this type responds on.
        formats: Provider API format strings this type supports.  For the
            non-LLM types this is the converter registry's own key set.
        pipeline: A zero-argument callable that returns the async handler
            ``(request, config) -> Response``, for a non-LLM type registered
            from outside.  ``None`` for LLM, which uses the full converter
            pipeline via ``_proxy_handler``, and for the built-in typed types,
            whose handler is in ``app/routes_typed.py``.
        supports_streaming: Whether streaming is relevant for this type.
        badge_class: CSS class for the admin UI badge.
        config_format_key: Provider config key for the type's format
            (e.g. ``"embeddings_format"``).  Used by config resolution.
        config_path_key: Provider config key for the type's endpoint path
            (e.g. ``"embeddings_path"``).  Used by config resolution.
        config_shim_key: Provider config key naming a shim of this type
            (e.g. ``"embeddings_shim"``), whose connection defaults and
            format fill what the entry leaves out.  ``None`` for LLM, whose
            identity is the ``shim``/``type`` key itself.
        default_format: Source format used when detection cannot decide.
        default_path: Default upstream path for this type's endpoint
            (e.g. ``"/v1/embeddings"``).
        default_paths: Per-format overrides of :attr:`default_path`, for a
            format whose endpoint is not shaped like the type's usual one
            (Google embeddings take the model in the path).
        detect_source_format: Inferred source format for a request, for
            types whose one route serves several dialects.  ``None`` for
            LLM (the route names it) and for decision (its own track).
        icon_svg: Inline SVG string for the capability icon.  Consumed
            by the admin UI for badges and filters.
        color: CSS color string (e.g. ``"var(--pos)"``) for badges
            and status dots in the admin UI.
        is_llm: ``True`` only for the ``"llm"`` type, indicating that
            LLM-specific UI elements (shim type, URL templates, tool
            toggles) should be shown.
    """

    name: str
    routes: list[RouteSpec] = field(default_factory=list)
    formats: list[str] = field(default_factory=list)
    pipeline: Callable[[], Callable[..., Any]] | None = None
    supports_streaming: bool = False
    badge_class: str = ""
    config_format_key: str | None = None
    config_path_key: str | None = None
    config_shim_key: str | None = None
    default_format: str = ""
    default_path: str | None = None
    default_paths: dict[str, str] = field(default_factory=dict)
    detect_source_format: Callable[[Any, dict[str, Any], Any], str] | None = None
    icon_svg: str = ""
    color: str = ""
    is_llm: bool = False

    def path_for(self, format_name: str) -> str | None:
        """Return the default upstream path for *format_name*.

        Falls back to :attr:`default_path` (and then ``None``) when the type
        declares no override for that format.
        """
        return self.default_paths.get(format_name, self.default_path)


# ---------------------------------------------------------------------------
# Global registry
# ---------------------------------------------------------------------------

MODEL_TYPE_REGISTRY: dict[str, ModelTypeDescriptor] = {}


def register_model_type(descriptor: ModelTypeDescriptor) -> None:
    """Register a model type descriptor.

    Args:
        descriptor: The type descriptor to register.

    Raises:
        ValueError: If a type with the same name is already registered.
    """
    if descriptor.name in MODEL_TYPE_REGISTRY:
        raise ValueError(f"Model type '{descriptor.name}' is already registered")
    MODEL_TYPE_REGISTRY[descriptor.name] = descriptor


def get_model_type(name: str) -> ModelTypeDescriptor | None:
    """Return the descriptor for *name*, or ``None`` if not registered.

    A retired spelling (``embedding``, ``decision``) is not registered either;
    use :func:`retired_type_message` where one must be answered with its
    replacement.
    """
    return MODEL_TYPE_REGISTRY.get(name)


def retired_type_message(name: object) -> str | None:
    """Return the retired-names message when *name* is a retired model type.

    For a boundary that reads a model type from a request or a config and
    answers with an error rather than raising.

    Args:
        name: The model type as supplied; a non-string is not retired.

    Returns:
        The message naming the replacement and the migrate command, or ``None``.
    """
    from llm_rosetta.api import retired_names

    if not isinstance(name, str):
        return None
    return retired_names.retired_name_message(name, retired_names.MODEL_TYPE)


def all_model_types() -> list[ModelTypeDescriptor]:
    """Return all registered type descriptors in registration order."""
    return list(MODEL_TYPE_REGISTRY.values())


def registered_type_names() -> list[str]:
    """Return the names of all registered model types."""
    return list(MODEL_TYPE_REGISTRY.keys())


def _reset_registry() -> None:
    """Reset the registry to built-in types only.

    Intended for tests that register custom types and need a clean slate
    without leaking state into other tests.  Both built-in registrations run
    again — ``decision`` is registered from its own function, so restoring only
    the first batch left every later test in the process without it.
    """
    MODEL_TYPE_REGISTRY.clear()
    _register_builtins()
    _register_decision()


# ---------------------------------------------------------------------------
# Built-in type registrations
# ---------------------------------------------------------------------------


def _default_paths(model_type: str) -> dict[str, str]:
    """Per-format upstream path *overrides*, derived from the format catalog.

    A format whose path equals the type's own ``default_path`` is not an
    override and is left out, so the admin payload lists only the differences.
    """
    from llm_rosetta.api import FORMAT_SPECS, default_path

    base = default_path(model_type)
    return {
        spec.format: spec.default_path
        for spec in FORMAT_SPECS
        if spec.model_type == model_type
        and spec.default_path
        and spec.default_path != base
    }


def _catalog_default_path(model_type: str, format_name: str | None = None) -> str:
    """The catalog's own upstream path for *model_type*, as a route needs it.

    With *format_name*, that format's path; without it, the path of the type's
    default format.  A typed type also serves the path of a format it declares
    (decisions answers ``/v1/decisions`` for the OpenAI format), and every one
    of these is a catalog fact, so the descriptor derives it rather than
    restating it.

    Raises:
        KeyError: The catalog declares no path for the pair, so there is no
            route to serve.
    """
    from llm_rosetta.api import default_format, spec_for

    name = format_name or default_format(model_type)
    spec = spec_for(model_type, name)
    if spec is None or not spec.default_path:
        raise KeyError(
            f"the format catalog declares no default path for {model_type}/{name}"
        )
    return spec.default_path


def _register_builtins() -> None:
    """Register the built-in model types: llm, embedding, rerank."""

    # The format catalog is the single source of truth for formats and their
    # routes; the converter registry supplies the class each one binds to.
    from llm_rosetta.api import FORMAT_SPECS, default_format

    from .source_formats import detect_embedding_source, detect_rerank_source

    def formats_of(model_type: str) -> list[str]:
        return [spec.format for spec in FORMAT_SPECS if spec.model_type == model_type]

    # --- LLM ---
    # LLM uses the full converter pipeline via _proxy_handler in app.py, so
    # pipeline=None.  These routes are the one chat route table: app.py walks
    # them and selects a handler by source_format.
    register_model_type(
        ModelTypeDescriptor(
            name="llm",
            routes=[
                RouteSpec(spec.route_path, source_format=spec.format)
                for spec in FORMAT_SPECS
                if spec.model_type == "llm" and spec.route_path
            ]
            + [
                RouteSpec("/chat/completions", source_format="chat_completions"),
                RouteSpec("/responses", source_format="open_responses"),
            ],
            formats=formats_of("llm"),
            pipeline=None,
            supports_streaming=True,
            badge_class="cap-badge-llm",
            icon_svg=(
                '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor"'
                ' stroke-width="1.5" stroke-linecap="round"'
                ' stroke-linejoin="round"><path d="M2 4c0-1.1.9-2 2-2h8a2'
                ' 2 0 012 2v5a2 2 0 01-2 2H5l-3 3V4z"/></svg>'
            ),
            color="var(--pos)",
            is_llm=True,
        )
    )

    # --- Embedding ---
    register_model_type(
        ModelTypeDescriptor(
            name="embeddings",
            routes=[
                RouteSpec(_catalog_default_path("embeddings")),
                RouteSpec("/embeddings"),
            ],
            formats=formats_of("embeddings"),
            supports_streaming=False,
            badge_class="cap-badge-embedding",
            config_format_key="embeddings_format",
            config_path_key="embeddings_path",
            config_shim_key="embeddings_shim",
            default_format=default_format("embeddings"),
            default_path=_catalog_default_path("embeddings"),
            default_paths=_default_paths("embeddings"),
            detect_source_format=detect_embedding_source,
            icon_svg=(
                '<svg viewBox="0 0 16 16" fill="currentColor">'
                '<circle cx="4" cy="5" r="1.3"/>'
                '<circle cx="10" cy="3" r="1.3"/>'
                '<circle cx="12" cy="9" r="1.3"/>'
                '<circle cx="6" cy="11" r="1.3"/>'
                '<circle cx="3" cy="9" r="1"/>'
                '<circle cx="9" cy="7" r="1"/>'
                '<circle cx="13" cy="13" r="1"/></svg>'
            ),
            color="var(--info)",
        )
    )

    # --- Rerank ---
    register_model_type(
        ModelTypeDescriptor(
            name="rerank",
            routes=[
                # The type's own path, then the client-only alias some
                # rerank callers post to.
                RouteSpec(_catalog_default_path("rerank")),
                RouteSpec("/v2/rerank"),
            ],
            formats=formats_of("rerank"),
            supports_streaming=False,
            badge_class="cap-badge-rerank",
            config_format_key="rerank_format",
            config_path_key="rerank_path",
            config_shim_key="rerank_shim",
            default_format=default_format("rerank"),
            default_path=_catalog_default_path("rerank"),
            default_paths=_default_paths("rerank"),
            detect_source_format=detect_rerank_source,
            icon_svg=(
                '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor"'
                ' stroke-width="1.5" stroke-linecap="round">'
                '<path d="M4 3h8M4 7h6M4 11h10"/>'
                '<path d="M13 1.5l1.5 1.5-1.5 1.5" stroke-linejoin="round"/>'
                '<path d="M3 9.5L1.5 11 3 12.5"'
                ' stroke-linejoin="round"/></svg>'
            ),
            color="var(--warn)",
        )
    )


def _register_decision() -> None:
    """Register the decision model type.

    Native decision APIs: TypeSafe System One (Jev) and OpenAI's Decisions
    API, exposed through the ``systemone`` and ``openai_decisions`` formats.
    LLM-backed decision (via structured output) uses the chat pipeline, not
    this route.
    """
    from llm_rosetta.api import FORMAT_SPECS, default_format

    from .source_formats import detect_decision_source

    def formats_of(model_type: str) -> list[str]:
        return [spec.format for spec in FORMAT_SPECS if spec.model_type == model_type]

    register_model_type(
        ModelTypeDescriptor(
            name="decisions",
            routes=[
                # Client-only aliases first, then the OpenAI format's own
                # upstream path and the type's default.
                RouteSpec("/v1/decision"),
                RouteSpec(_catalog_default_path("decisions", "openai_decisions")),
                RouteSpec(_catalog_default_path("decisions")),
            ],
            formats=formats_of("decisions"),
            supports_streaming=False,
            badge_class="cap-badge-decision",
            config_format_key="decisions_format",
            config_path_key="decisions_path",
            config_shim_key="decisions_shim",
            default_format=default_format("decisions"),
            default_path=_catalog_default_path("decisions"),
            default_paths=_default_paths("decisions"),
            detect_source_format=detect_decision_source,
            icon_svg=(
                '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor"'
                ' stroke-width="1.5" stroke-linecap="round"'
                ' stroke-linejoin="round">'
                '<path d="M8 2v4M8 6l-4 4M8 6l4 4"/>'
                '<circle cx="8" cy="2" r="1"/>'
                '<circle cx="4" cy="11" r="1"/>'
                '<circle cx="12" cy="11" r="1"/>'
                '<path d="M4 12v2M12 12v2"/></svg>'
            ),
            color="var(--purple)",
        )
    )


_register_builtins()
_register_decision()
