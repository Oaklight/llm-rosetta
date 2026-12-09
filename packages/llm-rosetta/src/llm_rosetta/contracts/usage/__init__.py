"""Usage metering — the ledger's columns, totals, semantics and report.

This package owns what "how many tokens did we move, and for whom" means, and it
deliberately owns nothing else: no HTTP, no configuration, no credentials, no
gateway.  A library user records usage and reads a report without any of that;
the gateway is one consumer, supplying credential subjects and SQLite storage.

Four pieces, in the order a figure travels:

- :mod:`~llm_rosetta.contracts.usage.semantics` — what each provider's usage
  payload means: where its counters sit, and whether its cache counters add to
  the input or sit inside it.  Declared once, read by both the streaming
  extractor and the repair.
- :mod:`~llm_rosetta.contracts.usage.normalize` — the ledger columns, the
  per-model-type field map that fills them, and
  :func:`~llm_rosetta.contracts.usage.normalize.token_total`, the canonical
  total every view sums.
- :mod:`~llm_rosetta.contracts.usage.reader` — one reader per dialect:
  :func:`~llm_rosetta.contracts.usage.read_usage` reads a usage payload for a
  named shape, and :func:`~llm_rosetta.contracts.usage.read_body_usage` finds
  the payload in a whole response body first.  Every layer that used to test
  token-field names itself calls one of them.
- :mod:`~llm_rosetta.contracts.usage.report` —
  :class:`~llm_rosetta.contracts.usage.report.UsageReport`: windowed totals
  per subject and per model type, plus the traffic that no subject owns, kept
  so the parts add up to the whole.
- :mod:`~llm_rosetta.contracts.usage.ledger` —
  :class:`~llm_rosetta.contracts.usage.ledger.UsageLedger`: the same ledger
  with no store behind it, for a process that has no database.

A library user, with no gateway and no database::

    from llm_rosetta.contracts.usage import UsageLedger

    ledger = UsageLedger()
    ledger.record(response["usage"], model="gpt-5-nano", subject="batch-7")
    ledger.report().total("24h")

Building the report over rows someone else stored is the same call::

    from llm_rosetta.contracts.usage import UsageReport

    report = UsageReport.build(groups=rows)      # subjects=() -> all unattributed
    report.total("24h")

The gateway adds the two things a library user has none of — which subjects may
be attributed, and where the rows are stored::

    from llm_rosetta.contracts.usage import UsageReport

    report = UsageReport.build(
        groups=await persistence.query_usage_groups(),
        subjects=[(bucket, label) for ...],       # live credentials
        internal_subject=INTERNAL_SUBJECT,
        internal_label=INTERNAL_LABEL,
    )
    report.to_payload({bucket: key_id for ...})

The shell entry point that reads one store and prints the same report —
``llm-rosetta gateway usage`` — ships with the gateway distribution, because only the
gateway writes that store: :mod:`llm_rosetta_gateway.observability.usage.cli`.
"""

from __future__ import annotations

from .ledger import UsageLedger, UsageRecord
from .normalize import (
    DEFAULT_MODEL_TYPE,
    IR_FIELDS,
    LEDGER_COLUMNS,
    token_total,
    usage_columns,
)
from .reader import read_body_usage, read_usage, usage_object
from .report import (
    INTERNAL_LABEL,
    INTERNAL_SUBJECT,
    NO_SUBJECT_LABEL,
    USAGE_WINDOW_LABELS,
    USAGE_WINDOWS,
    SubjectUsage,
    UsageReport,
    add_windows,
    zero_windows,
)
from .semantics import (
    ADDITIVE_CACHE_STANDARDS,
    GOOGLE_METADATA,
    MESSAGES_FIELDS,
    OPENAI_DETAILS,
    STANDARD_SHAPES,
    USAGE_SHAPES,
    UsageShape,
    cache_is_additive,
    shape_for,
)

__all__ = [
    "ADDITIVE_CACHE_STANDARDS",
    "DEFAULT_MODEL_TYPE",
    "GOOGLE_METADATA",
    "INTERNAL_LABEL",
    "INTERNAL_SUBJECT",
    "IR_FIELDS",
    "LEDGER_COLUMNS",
    "MESSAGES_FIELDS",
    "NO_SUBJECT_LABEL",
    "OPENAI_DETAILS",
    "STANDARD_SHAPES",
    "USAGE_SHAPES",
    "USAGE_WINDOW_LABELS",
    "USAGE_WINDOWS",
    "SubjectUsage",
    "UsageLedger",
    "UsageRecord",
    "UsageReport",
    "UsageShape",
    "add_windows",
    "cache_is_additive",
    "read_body_usage",
    "read_usage",
    "shape_for",
    "token_total",
    "usage_columns",
    "usage_object",
    "zero_windows",
]
