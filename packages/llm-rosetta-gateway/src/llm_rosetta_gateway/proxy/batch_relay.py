"""Same-dialect batch relay: provider resolution and URL building (#1509 B3).

The gateway forwards a batch request to an upstream that speaks the client's
own dialect unchanged — no codec, no job table.  That makes "which provider"
the one real decision this module owns, since a batch request carries no
model name until the client's second call (``POST /v1/batches``, after the
file was already uploaded to a specific upstream with no model in sight).

Decision (recorded on #1862's design-note pattern, posted to #1509): resolve
the provider fresh on every call, from the set of configured providers whose
format is one of the surface's (``openai`` covers both ``chat_completions``
and ``open_responses`` — they share the Files/Batches API, the ``openai_file``
dialect, and differ only in which chat endpoint a batch line names) and whose
shim declares a *native* batch dialect (``shim.batch.dialect != "emulated"``
— B3 is native relay only, emulation is B5).  Exactly one candidate is used
implicitly; zero is ``"unsupported"`` (the wire-family error envelope, never a
bare 404); more than one needs the ``?provider=`` query parameter to pick
one, or is ``"ambiguous"``.  This is why no per-batch-id mapping table is
needed even though every call after the first names only an id: looking the
id's provider up again costs nothing when there is at most one candidate.
Gemini's create call additionally carries a real model path segment, so it is
resolved through the existing ``config.models`` table first, the same way the
chat route would, and only falls back to the one-candidate rule when the
model is not configured.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from llm_rosetta.api import BatchSpec, ProviderType, batch_spec_for, resolve_shim
from llm_rosetta.contracts.shim import BatchDeclaration, ProviderShim

from ..transport.provider_info import ProviderInfo
from ..transport.resolver import provider_lane_key

if TYPE_CHECKING:
    from ..config import GatewayConfig

#: The three same-dialect surfaces B3 serves, and the chat formats whose
#: provider pool answers for each (``openai`` spans two: see the module
#: docstring).
Surface = Literal["openai", "anthropic", "google"]
_SURFACE_FORMATS: dict[Surface, tuple[str, ...]] = {
    "openai": ("chat_completions", "open_responses"),
    "anthropic": ("messages",),
    "google": ("google_generate",),
}

#: One representative format per surface, for building the client-facing
#: error envelope (the three formats of one surface share a ``wire_family``,
#: so any one of them picks the same envelope).
_ERROR_FORMAT: dict[Surface, ProviderType] = {
    "openai": "chat_completions",
    "anthropic": "messages",
    "google": "google_generate",
}

#: Why a request could not be resolved to one provider; matching this to a
#: status code and message is ``routes_batch.py``'s job.
ResolutionFailure = Literal["unsupported", "ambiguous", "unknown_provider"]


@dataclass(frozen=True, slots=True)
class ResolvedBatchProvider:
    """The upstream a batch call relays to, and the facts needed to build it.

    Attributes:
        name: The configured provider's name.
        info: Its runtime resolution (base URL, key ring, transport).
        spec: The format's batch record.
        batch: The shim's own batch declaration.
        upstream_model: The model name the upstream knows this model by,
            when the resolution came from ``config.models`` and that entry
            renames it.  Only Gemini's create path carries a model, so this
            is ``None`` on every other surface.
    """

    name: str
    info: ProviderInfo
    spec: BatchSpec
    batch: BatchDeclaration
    upstream_model: str | None = None


def batch_declaration(
    config: GatewayConfig, name: str, fmt: str | None = None
) -> tuple[str, BatchDeclaration] | None:
    """*name*'s batch declaration, native or emulated.

    *fmt* defaults to the format the provider is configured for; pass one to
    ask about a format the provider is not.
    """
    if fmt is None:
        fmt = config.provider_types.get(name)
    if not fmt or config.provider_types.get(name) != fmt:
        return None
    shim_name = config.provider_shim_names.get(name)
    if not shim_name:
        return None
    shim: ProviderShim | None = resolve_shim(shim_name)
    if shim is None or shim.batch is None:
        return None
    return fmt, shim.batch


def _native_batch_declaration(
    config: GatewayConfig, name: str, fmt: str
) -> BatchDeclaration | None:
    """*name*'s batch declaration, when it is configured for *fmt* and native."""
    found = batch_declaration(config, name, fmt)
    if found is None or found[1].dialect == "emulated":
        return None
    return found[1]


def native_batch_declaration(
    config: GatewayConfig, name: str
) -> tuple[str, BatchDeclaration] | None:
    """The format and native batch declaration one configured provider offers.

    B3 resolves a provider by surface; a cross-dialect create resolves it by
    the model the client's items name, which may be any format, so it asks
    this question directly instead of going through
    :func:`resolve_batch_provider`.
    """
    fmt = config.provider_types.get(name)
    if not fmt:
        return None
    declaration = _native_batch_declaration(config, name, fmt)
    if declaration is None:
        return None
    return fmt, declaration


def _resolved_for_format(
    config: GatewayConfig, name: str, fmt: str
) -> ResolvedBatchProvider | None:
    batch = _native_batch_declaration(config, name, fmt)
    if batch is None:
        return None
    # Native batch relay is an HTTP surface: the process lanes have no
    # vendor batch endpoint to dial, and dialing their placeholder host would
    # report a misleading connection failure.  Such a provider is simply not
    # a native-batch candidate.
    if provider_lane_key(config.providers[name]) != "http":
        return None
    spec = batch_spec_for("llm", fmt)
    if spec is None:
        return None
    return ResolvedBatchProvider(name, config.providers[name], spec, batch)


def _native_candidates(
    config: GatewayConfig, surface: Surface
) -> list[ResolvedBatchProvider]:
    found: list[ResolvedBatchProvider] = []
    for name in config.providers:
        for fmt in _SURFACE_FORMATS[surface]:
            resolved = _resolved_for_format(config, name, fmt)
            if resolved is not None:
                found.append(resolved)
                break  # one provider has one format; no second match to find
    return found


def _resolved_by_name(
    config: GatewayConfig, surface: Surface, name: str
) -> ResolvedBatchProvider | None:
    for fmt in _SURFACE_FORMATS[surface]:
        resolved = _resolved_for_format(config, name, fmt)
        if resolved is not None:
            return resolved
    return None


def _model_route(config: GatewayConfig, model: str) -> tuple[str, str | None] | None:
    """The ``(provider, upstream_model)`` a configured model routes to.

    Mirrors ``config/parse.py``'s own rule for a model with several
    candidates: "the route's first provider decides."  The upstream model
    resolves the same way ``config/resolve.py`` resolves it for a chat call:
    the provider entry's own rename first, then the model's rename map.
    """
    route = config.models.get(model)
    if route is None or not route.providers:
        return None
    entry = route.providers[0]
    upstream = entry.upstream_model or config.model_upstream_names.get(model)
    return entry.name, upstream


def resolve_batch_provider(
    config: GatewayConfig,
    surface: Surface,
    *,
    explicit_provider: str | None = None,
    model: str | None = None,
) -> ResolvedBatchProvider | ResolutionFailure:
    """Resolve the one provider a batch call on *surface* relays to.

    Args:
        config: The served gateway config.
        surface: Which vendor-shaped batch API the client is calling.
        explicit_provider: The ``?provider=`` query override, when the
            client named one.  Checked before the implicit rule, so it also
            breaks a tie among several candidates.
        model: The model path segment, for Gemini's create call only.  Tried
            against ``config.models`` before the implicit rule; absent or
            unconfigured falls through to it rather than failing.

    Returns:
        The resolved provider, or one of ``"unsupported"`` (no candidate),
        ``"ambiguous"`` (more than one, and *explicit_provider* did not pick
        one), ``"unknown_provider"`` (*explicit_provider* names no configured
        provider, or one of the wrong format / with no native batch dialect).
    """
    if model:
        route = _model_route(config, model)
        if route is not None:
            provider_name, upstream_model = route
            resolved = _resolved_by_name(config, surface, provider_name)
            if resolved is not None:
                if upstream_model is None:
                    return resolved
                return ResolvedBatchProvider(
                    resolved.name,
                    resolved.info,
                    resolved.spec,
                    resolved.batch,
                    upstream_model=upstream_model,
                )

    if explicit_provider is not None:
        if explicit_provider not in config.providers:
            return "unknown_provider"
        resolved = _resolved_by_name(config, surface, explicit_provider)
        if resolved is None:
            return "unknown_provider"
        return resolved

    candidates = _native_candidates(config, surface)
    if not candidates:
        return "unsupported"
    if len(candidates) > 1:
        return "ambiguous"
    return candidates[0]


def batch_url(
    resolved: ResolvedBatchProvider,
    which: str,
    **substitutions: str,
) -> str:
    """Build the upstream URL for one of *resolved*'s batch path templates.

    A format's own chat ``url_template`` already decides whether its
    ``base_url`` includes the path prefix a batch path template repeats
    (``chat_completions``/``open_responses``: ``base_url`` ends in ``/v1``
    already, so ``{base_url}/chat/completions`` has none of its own;
    ``messages`` and ``google_generate``: ``base_url`` carries no prefix, so
    their chat templates write ``/v1/messages`` and ``/v1beta/models/...``
    themselves).  A :class:`BatchSpec` path template is always written in the
    second style (its own leading ``/v1``-or-equivalent), so the
    ``openai_file`` dialect's templates have that one segment stripped before
    joining — anything else would double it.

    Args:
        resolved: The resolved provider.
        which: ``"create"``, ``"retrieve"``, ``"cancel"`` or ``"results"`` —
            the shim's own override wins over the spec's template.
        substitutions: Placeholder values (``model``, ``batch_id``, ``file_id``).

    Returns:
        The full upstream URL.
    """
    template = _declared_path(resolved, which)
    path = template.format(**substitutions)
    if resolved.spec.dialect == "openai_file" and path.startswith("/v1/"):
        path = path[len("/v1") :]
    return resolved.info.base_url.rstrip("/") + path


def _declared_path(resolved: ResolvedBatchProvider, which: str) -> str:
    """One of the four path templates, the shim's own override if it set one."""
    overrides = {
        "create": resolved.batch.create_path,
        "retrieve": resolved.batch.retrieve_path,
        "cancel": resolved.batch.cancel_path,
        "results": resolved.batch.results_path,
    }
    override = overrides.get(which)
    if override:
        return override
    spec_paths = {
        "create": resolved.spec.create_path,
        "retrieve": resolved.spec.retrieve_path,
        "cancel": resolved.spec.cancel_path,
        "results": resolved.spec.results_path,
    }
    path = spec_paths.get(which)
    if path is None:
        raise ValueError(f"{resolved.spec.format!r} batch spec has no {which!r} path")
    return path


#: The upstream Files API base path, for the openai_file dialect's upload and
#: metadata routes.  Not part of ``BatchSpec`` (the Files API is shared by
#: every OpenAI purpose — batch, assistants, fine-tune — not batch-specific),
#: gated instead on ``BatchDeclaration.supports_files``.
OPENAI_FILES_PATH = "/files"


def files_url(resolved: ResolvedBatchProvider, suffix: str = "") -> str:
    """Build an OpenAI Files API URL (``/v1/files`` stripped the same way)."""
    return resolved.info.base_url.rstrip("/") + OPENAI_FILES_PATH + suffix


def batch_collection_url(resolved: ResolvedBatchProvider) -> str:
    """The upstream URL of a job *collection* (for a list call).

    The openai/anthropic dialects create into the collection itself, so their
    ``create`` template is it.  Gemini creates into a model-scoped endpoint
    and lists from the ``batches`` collection its ``retrieve`` template hangs
    under, so that segment is cut off the retrieve path instead.
    """
    if resolved.spec.dialect.startswith("gemini"):
        prefix = resolved.spec.retrieve_path.split("{batch_id}")[0].rstrip("/")
        return resolved.info.base_url.rstrip("/") + prefix
    return batch_url(resolved, "create")


def error_format(surface: Surface) -> ProviderType:
    """The chat format whose error envelope answers for *surface*."""
    return _ERROR_FORMAT[surface]


__all__ = [
    "OPENAI_FILES_PATH",
    "ResolutionFailure",
    "ResolvedBatchProvider",
    "Surface",
    "batch_collection_url",
    "batch_url",
    "error_format",
    "files_url",
    "native_batch_declaration",
    "resolve_batch_provider",
]
