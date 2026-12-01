"""Batch codecs: a dialect's request and result containers, converted to and
from the IR — offline, stateless, network-free.

Batch adds a serialization layer on top of the existing chat converters, not
a sixth converter: per-item conversion is the ordinary
``request_from_provider`` / ``request_to_provider`` /
``response_from_provider`` / ``response_to_provider`` of the format's own
converter (:func:`~llm_rosetta.get_converter_for_provider`), unchanged. What
is new here is only how a *list* of items is packed into or read out of one
dialect's container — a JSONL file, an inline array, or Gemini's own nesting.

Four entry points, one per direction:

* :func:`batch_to_ir` — a format's request container → ``BatchItem`` s.
* :func:`ir_to_batch` — ``BatchItem`` s → a format's request container.
* :func:`batch_results_to_ir` — a format's result container → ``BatchResultItem`` s.
* :func:`ir_to_batch_results` — ``BatchResultItem`` s → a format's result container.

Two renderers cover the job envelope itself: :func:`render_job_state` and
:func:`render_job_counts` put a job's normalized state and counters into the
client dialect's own words.  They never invent a state word a dialect does
not publish — a partial completion renders as that dialect's terminal word,
with the partiality carried by the counts and the per-item results.

Every read function is a generator: a line that cannot become an item is
reported as a :class:`BatchReadError` instead of raising out of the middle of
a 200 MB file, and the caller decides what a bad line is worth. Ordering is
never the join key except for ``gemini_inline``, whose own result container
carries none — see :mod:`llm_rosetta.batch.codecs.gemini_inline`.

``google_interactions`` has no batch surface (generateContent-only; recorded
by its absence in :mod:`llm_rosetta.formats.batch`), so every entry point
raises :class:`~llm_rosetta.batch.errors.UnsupportedBatchFormat` for it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from types import ModuleType
from typing import Any

from llm_rosetta.converters.registry import get_converter_for_provider
from llm_rosetta.formats.batch import BatchSpec, batch_spec_for
from llm_rosetta.ir.model import BatchItem, BatchJob, BatchResultItem

from ._read_error import BatchReadError
from .codecs import CODECS
from .errors import UnsupportedBatchFormat
from .job import render_counts as _render_counts
from .job import render_state as _render_state

__all__ = [
    "BatchReadError",
    "UnsupportedBatchFormat",
    "batch_results_to_ir",
    "batch_spec_and_codec",
    "batch_to_ir",
    "ir_to_batch",
    "ir_to_batch_results",
    "job_from_provider",
    "render_job_counts",
    "render_job_state",
]


def batch_spec_and_codec(
    format: str, *, dialect: str | None = None
) -> tuple[BatchSpec, ModuleType]:
    """The batch record and codec module for *format*, resolving a variant.

    Args:
        format: A wire format from the chat catalog (``chat_completions``,
            ``open_responses``, ``messages``, ``google_generate``).
        dialect: Which of the format's containers to use, when it has more
            than one (``google_generate``: ``"gemini_inline"`` — the
            default — or ``"gemini_file"``).  Naming any other dialect for a
            format that does not own it is refused.

    Returns:
        ``(spec, codec_module)``.

    Raises:
        UnsupportedBatchFormat: *format* has no batch surface at all.
        ValueError: *dialect* names a codec this format does not own.
    """
    spec = batch_spec_for("llm", format)
    if spec is None:
        raise UnsupportedBatchFormat(format)
    record: BatchSpec = spec
    if dialect is not None and dialect != spec.dialect:
        variant = spec.file_variant
        if variant is not None and dialect == variant.dialect:
            record = variant
        else:
            raise ValueError(
                f"{format!r} has no {dialect!r} batch container; it owns "
                f"{spec.dialect!r}" + (f" and {variant.dialect!r}" if variant else "")
            )
    return record, CODECS[record.dialect]


def batch_to_ir(
    format: str,
    container: Any,
    *,
    dialect: str | None = None,
    model: str = "",
) -> Iterator[BatchItem | BatchReadError]:
    """A request container of *format*, read as IR batch items.

    Args:
        format: The dialect's wire format.
        container: The request container, shaped as that dialect's own codec
            module documents (a line iterable for a file dialect, a parsed
            JSON object for an inline one).
        dialect: See :func:`batch_spec_and_codec`.
        model: The model every item's request gets, for a dialect whose item
            body carries none of its own (``google_generate``: the model is
            named once for the whole job, not per item).  Ignored by every
            other dialect, whose own body already names one.

    Yields:
        A :class:`~llm_rosetta.ir.model.batch.BatchItem` for a line that
        read cleanly, or a :class:`BatchReadError` for one that did not.
    """
    _spec, codec = batch_spec_and_codec(format, dialect=dialect)
    converter = get_converter_for_provider(format)
    yield from codec.read_requests(container, converter=converter, model=model)


def ir_to_batch(
    format: str,
    items: Iterable[BatchItem],
    *,
    dialect: str | None = None,
    endpoint: str | None = None,
) -> Any:
    """IR batch items, written as *format*'s request container.

    Args:
        format: The dialect's wire format.
        items: The items, in order — the order that matters for a dialect
            whose join key is position (``gemini_inline``) and is otherwise
            just the order the container lists them in.
        dialect: See :func:`batch_spec_and_codec`.
        endpoint: The endpoint a line-based dialect names on every line
            (``openai_file``'s ``url``).  Defaults to the resolved record's
            one supported endpoint; naming any other value is the caller's
            own choice to make, not validated here.

    Returns:
        The container: a generator of JSONL line text for a file dialect, or
        the whole parsed container for an inline one — see the dialect's own
        codec module.

    Raises:
        ValueError: an item's ``client_ref`` cannot be written in this
            dialect (``messages``: Anthropic's ``custom_id`` pattern).
    """
    spec, codec = batch_spec_and_codec(format, dialect=dialect)
    converter = get_converter_for_provider(format)
    resolved_endpoint = endpoint or spec.supported_endpoints[0]
    return codec.write_requests(items, converter=converter, endpoint=resolved_endpoint)


def batch_results_to_ir(
    format: str,
    container: Any,
    *,
    dialect: str | None = None,
) -> Iterator[BatchResultItem | BatchReadError]:
    """A result container of *format*, read as IR batch results.

    Args:
        format: The dialect's wire format.
        container: The result container — see the dialect's own codec module
            for its shape.
        dialect: See :func:`batch_spec_and_codec`.

    Yields:
        A :class:`~llm_rosetta.ir.model.batch.BatchResultItem` for a line
        that read cleanly (carrying a response or a
        :class:`~llm_rosetta.ir.model.batch.BatchItemError`, never both), or
        a :class:`BatchReadError` for a line that did not even get that far.
    """
    _spec, codec = batch_spec_and_codec(format, dialect=dialect)
    converter = get_converter_for_provider(format)
    yield from codec.read_results(container, converter=converter)


def ir_to_batch_results(
    format: str,
    results: Iterable[BatchResultItem],
    *,
    dialect: str | None = None,
    endpoint: str | None = None,
) -> Any:
    """IR batch results, written as *format*'s result container.

    Args:
        format: The dialect's wire format.
        results: The results, in order — see :func:`ir_to_batch` on when
            order is the join key.
        dialect: See :func:`batch_spec_and_codec`.
        endpoint: Unused by every result container today; accepted for
            symmetry with :func:`ir_to_batch` and forward compatibility.

    Returns:
        The container, shaped like :func:`ir_to_batch`'s.
    """
    spec, codec = batch_spec_and_codec(format, dialect=dialect)
    converter = get_converter_for_provider(format)
    resolved_endpoint = endpoint or spec.supported_endpoints[0]
    return codec.write_results(results, converter=converter, endpoint=resolved_endpoint)


def job_from_provider(
    format: str,
    body: Any,
    *,
    dialect: str | None = None,
) -> BatchJob:
    """An upstream batch job object of *format*, read as the IR envelope.

    The mirror of :func:`render_job_state` / :func:`render_job_counts` for a
    cross-dialect proxy: it turns the dialect's own job body into the
    normalized one, so the proxy renders the client's dialect from it rather
    than forwarding a vocabulary the client never speaks.

    Args:
        format: The upstream dialect's wire format.
        body: The parsed job object, shaped as the dialect's own codec
            module documents.
        dialect: See :func:`batch_spec_and_codec`.

    Returns:
        The normalized job: identity, state, counts (where the dialect
        reports them) and timestamps.  Results are never on the envelope —
        every dialect serves them separately, through a file, a results URL
        or the job's own ``dest``.

    Raises:
        UnsupportedBatchFormat: *format* has no batch surface at all.
        ValueError: the object is missing a field the envelope needs, or
            carries a state word its dialect does not publish.
    """
    spec, codec = batch_spec_and_codec(format, dialect=dialect)
    return codec.read_job(body, spec=spec)


def render_job_state(format: str, state: str, *, dialect: str | None = None) -> str:
    """A normalized job state, in *format*'s own words.

    Args:
        format: The client dialect's wire format.
        state: A normalized :data:`~llm_rosetta.ir.model.batch.BatchJobState`.
        dialect: See :func:`batch_spec_and_codec`.

    Returns:
        The word the dialect publishes for the state.  A state the dialect
        has no word for renders as its terminal word — ``partially_completed``
        becomes ``completed`` (OpenAI), ``ended`` (Anthropic) or
        ``JOB_STATE_SUCCEEDED`` (Gemini) — because the partiality belongs in
        the counts and the per-item results, not in an invented state.

    Raises:
        UnsupportedBatchFormat: *format* has no batch surface at all.
        ValueError: *state* is not a normalized state, or *dialect* names a
            container this format does not own.
    """
    spec, _codec = batch_spec_and_codec(format, dialect=dialect)
    return _render_state(spec.dialect, state)


def render_job_counts(
    format: str,
    counts: Mapping[str, int],
    *,
    dialect: str | None = None,
) -> dict[str, int]:
    """A job's normalized counts, in *format*'s own counter keys.

    Args:
        format: The client dialect's wire format.
        counts: The job's counts.  A key that is absent means "not reported"
            and is never rendered as zero.
        dialect: See :func:`batch_spec_and_codec`.

    Returns:
        The counter mapping the dialect publishes.  Gemini publishes none, so
        its result is empty; OpenAI's three keys are derived from the
        normalized ones (``completed`` is ``succeeded``, ``failed`` sums
        ``errored``, ``cancelled`` and ``expired``).

    Raises:
        UnsupportedBatchFormat: *format* has no batch surface at all.
        ValueError: *dialect* names a container this format does not own.
    """
    spec, _codec = batch_spec_and_codec(format, dialect=dialect)
    return _render_counts(spec.dialect, counts)
