"""Rendering a batch job's state and counts in a client dialect (#1509 B4).

The normalized vocabulary in :mod:`llm_rosetta.ir.model.batch` is what every
dialect is translated *into*; the upstream maps in
:mod:`llm_rosetta.formats.batch` go exactly that direction and cannot be
inverted.  ``partially_completed`` is never an upstream word for any dialect,
and ``finalizing`` only OpenAI publishes, so a reverse lookup would invent
states a client cannot receive.

The rule this module implements: **a dialect is only ever given a word it
publishes.**  A partial completion renders as that dialect's own terminal
word, and the partiality travels in the counts and the per-item results.
Gemini's inline and file containers are two views of one job resource, so
they share one vocabulary.

Counts follow the same rule: a dialect reports the keys it has, and an absent
key means "not reported", never zero.  Gemini's job resource carries no
per-item counters, so its counts render as an empty mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

from llm_rosetta.formats.batch import BatchSpec
from llm_rosetta.ir.model import BatchJobState

_OPENAI_STATE_WORDS: Mapping[str, str] = MappingProxyType(
    {
        "validating": "validating",
        "queued": "validating",
        "running": "in_progress",
        "finalizing": "finalizing",
        "completed": "completed",
        "partially_completed": "completed",
        "cancelled": "cancelled",
        "expired": "expired",
        "failed": "failed",
    }
)
_ANTHROPIC_STATE_WORDS: Mapping[str, str] = MappingProxyType(
    {
        "validating": "in_progress",
        "queued": "in_progress",
        "running": "in_progress",
        "finalizing": "in_progress",
        "completed": "ended",
        "partially_completed": "ended",
        "cancelled": "ended",
        "expired": "ended",
        "failed": "ended",
    }
)
_GEMINI_STATE_WORDS: Mapping[str, str] = MappingProxyType(
    {
        "validating": "JOB_STATE_PENDING",
        "queued": "JOB_STATE_PENDING",
        "running": "JOB_STATE_RUNNING",
        "finalizing": "JOB_STATE_RUNNING",
        "completed": "JOB_STATE_SUCCEEDED",
        "partially_completed": "JOB_STATE_SUCCEEDED",
        "cancelled": "JOB_STATE_CANCELLED",
        "expired": "JOB_STATE_EXPIRED",
        "failed": "JOB_STATE_FAILED",
    }
)

#: Normalized state → the word the dialect publishes for it.  Every value is
#: a key of that dialect's upstream ``state_map`` in
#: :mod:`llm_rosetta.formats.batch`, which the tests assert: a word this table
#: invented would be a state the vendor never sends.
_STATE_WORDS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "openai_file": _OPENAI_STATE_WORDS,
        "anthropic_inline": _ANTHROPIC_STATE_WORDS,
        "gemini_inline": _GEMINI_STATE_WORDS,
        # Two containers, one job resource.
        "gemini_file": _GEMINI_STATE_WORDS,
    }
)

#: Normalized count key → the word Anthropic publishes.  The two spellings
#: differ (``cancelled`` in the IR, ``canceled`` upstream), which is why this
#: is a rename and not a pass-through.
_ANTHROPIC_COUNT_KEYS: Mapping[str, str] = MappingProxyType(
    {
        "processing": "processing",
        "succeeded": "succeeded",
        "errored": "errored",
        "cancelled": "canceled",
        "expired": "expired",
    }
)

#: Normalized keys that OpenAI bills as failures: an expired or cancelled
#: request never ran, and an errored one failed, so all three land in
#: ``failed``.
_OPENAI_FAILURE_KEYS: tuple[str, ...] = ("errored", "cancelled", "expired")

#: Every normalized count key a job can carry, for summing a total when the
#: upstream did not report one.
_COUNT_KEYS: tuple[str, ...] = (
    "processing",
    "succeeded",
    "errored",
    "cancelled",
    "expired",
)


def read_state(spec: BatchSpec, word: str) -> BatchJobState:
    """The normalized state for the word *spec*'s dialect sent.

    Reading uses the dialect's own published map (the record's ``state_map``),
    not the reverse of the rendering table: the map is the record of what the
    vendor actually sends, and two normalized states may share one word
    (``validating`` and ``queued``), which only the vendor's own map resolves.

    Args:
        spec: The dialect's batch record.
        word: The state word from the upstream job object.

    Returns:
        The normalized state.

    Raises:
        ValueError: *word* is not one the dialect publishes.
    """
    normalized = spec.state_map.get(word)
    if normalized is None:
        raise ValueError(
            f"unknown batch state {word!r} for dialect {spec.dialect!r}; "
            f"known words are {', '.join(spec.state_map)}"
        )
    return cast(BatchJobState, normalized)


def render_state(dialect: str, state: str) -> str:
    """The word *dialect* publishes for the normalized *state*.

    Args:
        dialect: A batch codec id (``openai_file``, ``anthropic_inline``,
            ``gemini_inline``, ``gemini_file``).
        state: A normalized :data:`~llm_rosetta.ir.model.batch.BatchJobState`.

    Returns:
        The dialect's own word for the state.  It is always one the vendor
        itself sends, never a word this module invented.

    Raises:
        ValueError: *dialect* has no job vocabulary, or *state* is not a
            normalized state.
    """
    table = _STATE_WORDS.get(dialect)
    if table is None:
        raise ValueError(
            f"no batch job vocabulary for dialect {dialect!r}; known dialects "
            f"are {', '.join(sorted(_STATE_WORDS))}"
        )
    try:
        return table[state]
    except KeyError:
        raise ValueError(
            f"{dialect!r} has no batch job state for {state!r}; known states "
            f"are {', '.join(table)}"
        ) from None


def render_counts(dialect: str, counts: Mapping[str, int]) -> dict[str, int]:
    """The dialect's own per-item counters for the normalized *counts*.

    Args:
        dialect: A batch codec id.
        counts: The job's counts in the normalized vocabulary.  A key that is
            absent was not reported by the upstream; it is never rendered as
            zero.

    Returns:
        The counter mapping the dialect publishes, with only the keys that
        can be derived from what is present.  Gemini publishes no counters,
        so its result is empty.

    Raises:
        ValueError: *dialect* has no batch job vocabulary.
    """
    if dialect == "openai_file":
        return _openai_counts(counts)
    if dialect == "anthropic_inline":
        return {
            wire: counts[key]
            for key, wire in _ANTHROPIC_COUNT_KEYS.items()
            if key in counts
        }
    if dialect in ("gemini_inline", "gemini_file"):
        return {}
    raise ValueError(
        f"no batch job vocabulary for dialect {dialect!r}; known dialects "
        f"are {', '.join(sorted(_STATE_WORDS))}"
    )


def _openai_counts(counts: Mapping[str, int]) -> dict[str, int]:
    """OpenAI's ``request_counts``: ``total`` / ``completed`` / ``failed``."""
    rendered: dict[str, int] = {}
    total = counts.get("total")
    if total is None:
        known = [counts[key] for key in _COUNT_KEYS if key in counts]
        total = sum(known) if known else None
    if total is not None:
        rendered["total"] = total
    if "succeeded" in counts:
        rendered["completed"] = counts["succeeded"]
    failures = [counts[key] for key in _OPENAI_FAILURE_KEYS if key in counts]
    if failures:
        rendered["failed"] = sum(failures)
    return rendered


__all__ = ["render_counts", "render_state"]
