"""A source request read into IR before the pipeline exists, and when it may be reused.

The gateway needs the request in IR form to route it (images, tools, reasoning,
token estimate), before it knows the target.  The pipeline then reads the same
body again with the target's options.  :func:`preread_request` does the first
read with a recording context; :meth:`PreReadRequest.fits` says whether the
pipeline's own read would have produced the same IR, so the pipeline can adopt
it instead of reading again.

The rule is fail-closed: the IR is a function of the body and of whatever the
converter consulted in its context, so the pre-read records every option the
converter looked at and the pipeline reuses the IR only when each of those has
the value the pipeline would have given it.  Anything it cannot see (a context
option iterated or written, a warning raised, an unrecognised body change)
disables reuse; the pipeline then reads as it always did.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_rosetta.conversion_warnings import recording_to
from llm_rosetta.contracts.resolver import resolve_format
from llm_rosetta.ir.context import ConversionContext

_MISSING: Any = object()


class _TrackedOptions(dict):
    """``ctx.options`` that records which keys a converter looked at.

    A read of one key is recorded with the value it saw.  Anything that exposes
    the whole mapping (iteration, ``items``, ``copy``, a write) marks the
    record ``opaque``: the pipeline cannot tell what was consulted, so the IR
    is not reused.
    """

    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, Any] = {}
        self.opaque = False

    def get(self, key: Any, default: Any = None) -> Any:
        value = super().get(key, _MISSING)
        self.seen[str(key)] = value
        return default if value is _MISSING else value

    def __getitem__(self, key: Any) -> Any:
        value = super().get(key, _MISSING)
        self.seen[str(key)] = value
        if value is _MISSING:
            raise KeyError(key)
        return value

    def __contains__(self, key: object) -> bool:
        value = super().get(key, _MISSING)
        self.seen[str(key)] = value
        return value is not _MISSING

    def _opaque(self, *args: Any, **kwargs: Any) -> Any:
        self.opaque = True
        return None

    def __iter__(self):  # type: ignore[override]
        self.opaque = True
        return iter(())

    def keys(self):  # type: ignore[override]
        self.opaque = True
        return {}.keys()

    def values(self):  # type: ignore[override]
        self.opaque = True
        return {}.values()

    def items(self):  # type: ignore[override]
        self.opaque = True
        return {}.items()

    def copy(self):  # type: ignore[override]
        self.opaque = True
        return {}

    __setitem__ = __delitem__ = _opaque  # type: ignore[assignment]
    setdefault = pop = popitem = update = clear = _opaque  # type: ignore[assignment]


def _shape(body: dict[str, Any]) -> tuple[tuple[Any, int], ...]:
    """The body's top level by key and value identity."""
    return tuple((key, id(value)) for key, value in body.items())


@dataclass(eq=False)
class PreReadRequest:
    """A request read into IR ahead of its pipeline.

    Attributes:
        ir: The IR.  After :meth:`take` it belongs to the pipeline.
        reusable: Whether the read was clean enough to ever be adopted.
    """

    source_format: str
    body: dict[str, Any]
    ir: dict[str, Any]
    session_key: str | None
    reusable: bool
    _model: Any = None
    _shape: tuple[tuple[Any, int], ...] = ()
    _seen: dict[str, Any] = field(default_factory=dict)
    _metadata: dict[str, Any] = field(default_factory=dict)
    _taken: bool = False

    def fits(
        self,
        body: dict[str, Any],
        *,
        source_provider: str,
        options: dict[str, Any],
        metadata: dict[str, Any],
        session_key: str | None,
    ) -> bool:
        """Whether the pipeline's own read would return this IR.

        Args:
            body: The body the pipeline is about to read.
            source_provider: The pipeline's source provider.
            options: The pipeline context's options as set before the read.
            metadata: The pipeline context's metadata before the read.
            session_key: The pipeline's session key.
        """
        if not self.reusable or self._taken:
            return False
        if (
            body is not self.body
            or resolve_format(source_provider) != self.source_format
        ):
            return False
        if session_key != self.session_key or metadata:
            return False
        # The body must be what was read: the same top-level values, the same
        # model.  (The gateway rewrites ``model`` to the upstream name after
        # routing; a changed model reads differently, so it is a fresh read.)
        if _shape(body) != self._shape or body.get("model") != self._model:
            return False
        for key, seen in self._seen.items():
            if options.get(key, _MISSING) != seen:
                return False
        return True

    def take(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Hand the IR over to the pipeline once, with what the read stored."""
        self._taken = True
        metadata.update(self._metadata)
        return self.ir


def preread_request(
    source_provider: str,
    body: dict[str, Any],
    *,
    session_key: str | None = None,
) -> PreReadRequest | None:
    """Read *body* into IR the way a pipeline would, without a pipeline.

    Args:
        source_provider: The client's dialect.
        body: The source-format request body (not copied, not changed).
        session_key: The conversation the client declared, if any; the per-session
            validation cursor keys on it, as in the pipeline.

    Returns:
        The pre-read, or ``None`` when the body does not convert (the engine
        reports that on its own read).
    """
    ctx = ConversionContext(session_key=session_key)
    tracked = _TrackedOptions()
    ctx.options = tracked
    from llm_rosetta import get_converter_for_provider

    converter = get_converter_for_provider(source_provider)
    try:
        with recording_to(ctx.warnings):
            ir = converter.request_from_provider(body, context=ctx)
    except Exception:  # noqa: BLE001 - the pipeline's read reports it
        return None
    clean = not tracked.opaque and not ctx.warnings
    return PreReadRequest(
        source_format=resolve_format(source_provider),
        body=body,
        ir=ir,
        session_key=session_key,
        reusable=clean,
        _model=body.get("model"),
        _shape=_shape(body),
        _seen=dict(tracked.seen),
        _metadata=ctx.metadata,
    )
