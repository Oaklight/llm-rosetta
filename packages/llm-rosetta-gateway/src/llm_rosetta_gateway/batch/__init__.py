"""The client-batch mapping (#1509 B4).

A cross-dialect batch cannot be found again the way B3's same-dialect relay
does it: the client names an id the upstream has never seen, in a dialect the
upstream does not speak.  This package owns that mapping — client batch id →
(provider, upstream id, both dialects) — written **before** the upstream
submit, so a restart can never forget a job that may already exist.

Three lifecycle states:

``submitting``
    The row exists; the upstream create may or may not have happened.
``submitted``
    The upstream id is recorded; every later call can read the job.
``finished``
    The client's job is over.  ``retry_safe`` says whether the finish is a
    fact (the submit never started, or the upstream was read) or an unknown
    outcome (a restart between the submit call and its answer).
"""

from __future__ import annotations

from .store import (
    STATE_FINISHED,
    STATE_SUBMITTED,
    STATE_SUBMITTING,
    UNKNOWN_OUTCOME,
    BatchClientJob,
    BatchClientJobStore,
)

__all__ = [
    "STATE_FINISHED",
    "STATE_SUBMITTED",
    "STATE_SUBMITTING",
    "UNKNOWN_OUTCOME",
    "BatchClientJob",
    "BatchClientJobStore",
]
