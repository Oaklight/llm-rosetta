"""What ``gemini_inline`` and ``gemini_file`` share.

A Gemini batch item's own body is a bare ``GenerateContentRequest`` — no
``model`` field, because the model is named once for the whole job
(``:batchGenerateContent`` on ``models/{model}``), not per item.  The chat
converter always writes one (every sync call needs it on the wire), so it is
popped going out and a caller-supplied one is injected coming back; a caller
that names no model for the read leg gets the same ``""`` default the sync
converter falls back to on a body with none.

The wire shape is camelCase (``generationConfig``, not ``generation_config``)
— the REST profile the format catalog's own writer documents using for a
caller that puts the body on the wire directly, which a batch file literally
is.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from llm_rosetta.formats.batch import BatchSpec
from llm_rosetta.ir.model import BatchJob

from .._time import epoch_seconds
from ..job import read_state

#: The writer profile a batch line is wire-ready in.
OUTPUT_FORMAT = "rest"


def _job_fields(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The job resource, unwrapped from a long-running Operation.

    A live Gemini create and retrieve answer an Operation —
    ``{"name", "metadata", "done", "response"}`` — with the batch job's own
    fields (``state``, ``createTime``, ``batchStats``) under ``metadata``.
    The bare job resource (what this repository's fake upstream writes, and
    what the inline codec accepts) has them at the top level, so both are
    read here.
    """
    metadata = body.get("metadata")
    if isinstance(metadata, Mapping) and isinstance(metadata.get("state"), str):
        return metadata
    return body


def read_job(body: Mapping[str, Any], *, spec: BatchSpec) -> BatchJob:
    """Read a Gemini batch job as the IR job envelope.

    The job resource carries no per-item counters, so ``counts`` is never set.
    Its ``name`` is the fully qualified ``batches/<id>``; the IR id is the
    bare segment, which is what the retrieve and cancel templates take.

    Args:
        body: The parsed batch job or the Operation that wraps it.
        spec: The Gemini batch record, for the state vocabulary.

    Returns:
        The normalized job.

    Raises:
        ValueError: the job has no ``name`` or ``state``, or the state is not
            one Gemini publishes.
    """
    fields = _job_fields(body)
    name = fields.get("name") or body.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("the batch job has no name")
    job_id = name[len("batches/") :] if name.startswith("batches/") else name
    state_word = fields.get("state")
    if not isinstance(state_word, str) or not state_word:
        raise ValueError(f"batch {job_id!r} has no state")
    job: BatchJob = {
        "id": job_id,
        "state": read_state(spec, state_word),
        "mode": "native",
    }
    if (created := epoch_seconds(fields.get("createTime"))) is not None:
        job["created_at"] = created
    return job


def request_body(converter: Any, ir_request: Mapping[str, Any]) -> dict[str, Any]:
    """The bare ``GenerateContentRequest`` a batch line carries — no ``model``."""
    body, _warnings = converter.request_to_provider(
        dict(ir_request), output_format=OUTPUT_FORMAT
    )
    body.pop("model", None)
    return body


def read_request_body(converter: Any, body: Mapping[str, Any], *, model: str) -> Any:
    """Read a bare ``GenerateContentRequest`` with *model* injected."""
    return converter.request_from_provider({**dict(body), "model": model})
