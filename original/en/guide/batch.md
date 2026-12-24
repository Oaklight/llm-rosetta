---
title: Batch API
---

# Batch API

Batch submits a list of requests as one job and collects their results later.
It is a job paradigm, not a chat variant: nothing about it streams, and the
per-item conversion is the ordinary chat conversion. The gateway accepts the
three vendor batch surfaces in the client's own format and serves them three
ways — relay, cross-dialect proxy, or emulation — depending on what the
resolved provider declares.

## The library

The codecs belong to the core distribution and are offline, stateless and
network-free. Per-item conversion is the format's ordinary converter; these
functions only pack and unpack containers:

```python
from llm_rosetta.batch import (
    batch_results_to_ir, batch_to_ir, ir_to_batch, ir_to_batch_results,
)

items = list(batch_to_ir("messages", container))          # request container → IR
lines = ir_to_batch("open_responses", items)              # IR → JSONL lines
results = list(batch_results_to_ir("google_generate", body))  # results → IR
body = ir_to_batch_results("chat_completions", results)   # IR → result lines
```

| Name | Direction |
| --- | --- |
| `batch_to_ir(format, container, *, dialect=None, model="")` | request container → `BatchItem`s |
| `ir_to_batch(format, items, *, dialect=None, endpoint=None)` | `BatchItem`s → request container |
| `batch_results_to_ir(format, container, *, dialect=None)` | result container → `BatchResultItem`s |
| `ir_to_batch_results(format, results, *, dialect=None)` | `BatchResultItem`s → result container |
| `job_from_provider(format, body)` | a dialect's job object → the IR `BatchJob` |
| `render_job_state(format, state)` / `render_job_counts(format, counts)` | normalized envelope → the dialect's words |
| `batch_spec_and_codec(format, *, dialect=None)` | the batch record and codec module for a format |

Reads are generators of `BatchItem`s / `BatchResultItem`s and yield a
`BatchReadError` for a line that cannot become an item, so one bad line in a
large file does not abort the read. `dialect` selects Gemini's file variant
(`gemini_file`); naming any other format's dialect is refused.
`google_interactions` raises `UnsupportedBatchFormat` from every entry point,
because absence is its record. The job types (`BatchJob`, `BatchItem`,
`BatchResultItem`, `BatchItemError`, `BatchItemCounts`, `BatchJobState`,
`BatchMode`) live in the IR (`llm_rosetta.ir.model`).


## Dialects and formats

Each format has at most one native batch dialect, recorded on its batch
record. A format with no record has no batch surface.

| Format | Dialect | Request container | Result join |
| --- | --- | --- | --- |
| `chat_completions`, `open_responses` | `openai_file` | JSONL file uploaded through the Files API | `custom_id` |
| `messages` | `anthropic_inline` | one inline `requests` array | `custom_id` |
| `google_generate` | `gemini_inline` (default) or `gemini_file` | inline `batch.input_config.requests`, or an uploaded JSONL file | position |
| `google_interactions` | none | — | — |

`openai_file` is parameterized by endpoint: a batch line names
`/v1/chat/completions` or `/v1/responses`. Gemini is the one dialect whose
result container carries no key, so its join is the ordinal — every other
dialect joins on the client's `custom_id` and never on line order.

## Client surfaces

The gateway exposes the vendor surfaces unchanged; a client SDK talks to it as
it would to the vendor.

| Surface | Routes |
| --- | --- |
| OpenAI | `POST /v1/files` (`purpose=batch`), `GET /v1/files`, `GET /v1/files/{id}`, `GET /v1/files/{id}/content`, `DELETE /v1/files/{id}`; `POST /v1/batches`, `GET /v1/batches`, `GET /v1/batches/{id}`, `POST /v1/batches/{id}/cancel` |
| Anthropic | `POST /v1/messages/batches`, `GET /v1/messages/batches`, `GET /v1/messages/batches/{id}`, `POST /v1/messages/batches/{id}/cancel`, `GET /v1/messages/batches/{id}/results` |
| Google | `POST /v1beta/models/{model}:batchGenerateContent`; `GET /v1beta/batches/{id}`, `POST /v1beta/batches/{id}:cancel`, `GET /v1beta/batches` (a `/v1` twin where the Google client uses it) |

Provider choice is per surface, not per batch id. The OpenAI surface pools
every configured `chat_completions` and `open_responses` provider whose shim
declares a native batch dialect; the Anthropic surface pools `messages` ones,
the Google surface `google_generate` ones. Exactly one candidate is used
implicitly, and a call is looked up again on every request rather than
remembered. Zero candidates answers `400` in the surface's own error envelope
("no configured provider declares a native batch surface"); more than one
answers `400` too and asks for `?provider=<name>`. Gemini's create call also
carries a model path segment, so it resolves through `models` first, like the
chat route. An emulated lane is never a relay candidate.

## The three ways a batch runs

### Same dialect: relay

When the resolved provider speaks the client's own dialect, the gateway
relays the call byte for byte. No conversion and no job table: the upstream
job id **is** the client job id. Auth, key rotation, retries on connect,
request logging, metrics and usage behave exactly as on the chat path, and
the request log's profile records `batch_mode: relay` with the upstream job
id.

### Across dialects: the proxy

When the batch's models route to a provider of a different dialect, the
gateway keeps a mapping — client batch id → provider, upstream batch id,
client and upstream formats, endpoint, expiry — and converts in both
directions:

- create: the client container is read into IR items, written as the
  upstream dialect's container, and submitted;
- poll: the upstream state vocabulary is mapped onto the normalized one and
  rendered in the client's words;
- results: every upstream item is converted back to IR and then to the
  client's dialect, with the client's own `custom_id` preserved.

A batch whose items name models that route to different providers is refused
with `400` rather than split: mixing them would make counts, expiry and
billing unexplainable. The mapping survives a gateway restart, and a
duplicate create from the same client key and body does not submit a second
upstream job. An expired upstream job surfaces as the client dialect's own
expired lines.

### Without a batch API: emulation

A provider that declares `batch: {dialect: emulated}` has no batch API; the
gateway runs the batch itself by sending every item through the ordinary chat
pipeline. Items may be cross-format: each one is converted like a normal
request. The job is a row set in the jobs store, so it appears on the
**Jobs** board under *Requests* (the `batch.*` namespace), resumes after a
restart from its per-item rows instead of restarting, retries an item on
`429`/`5xx` with backoff without stalling the rest, and marks the unfinished
items expired when its window closes. Cancellation drains the queue and marks
the remainder cancelled.

## What the client sees

Everything a client reads stays in its own dialect: the job object, the state
words, the counts, the output and error containers, the per-item error lines
and the expiry. A partial completion keeps the dialect's terminal word; the
partiality is carried by the counts and the per-item results, because not
every dialect publishes a partial state.

An emulated job says so, because it is a billing fact: an OpenAI-shaped job
carries `metadata: {"mode": "emulated"}`, and a Messages or Gemini-shaped job
carries a top-level `mode` field. A native job (relay or cross-dialect) has
no such marker.

## Declaring a batch surface in a shim

Batch capability is a provider fact and is never inferred from the wire
family: an OpenAI-shaped vendor is not automatically a batch vendor. Declare
it in the shim's `provider.yaml`:

```yaml
batch:
  dialect: openai_file      # anthropic_inline, gemini_inline, gemini_file, or emulated
  supports_files: true      # the upstream's Files API is usable for uploads
  # create_path / retrieve_path / cancel_path / results_path override the
  # dialect's documented paths when the vendor serves them elsewhere
```

Rules the loader enforces:

- the dialect must be one the shim's own `(model_type, format)` batch record
  offers, so a lane cannot name another format's container by mistake;
- `emulated` is accepted only as this declaration — it is not a codec;
- a shim that declares nothing has **none**: its batch calls answer the
  wire family's `400` envelope and are never silently downgraded to
  emulation. The declaration is read from the shim; there is no per-provider
  config override.

See [Provider Shims](shims.md#batch-declaration).

## Emulated batch settings

Emulation is opt-in per provider and spends the interactive pool — every item
is an ordinary request — so the defaults are deliberately low:

```jsonc
{
  "emulated_batch": {
    "max_items": 500,        // most items one emulated batch may carry
    "max_bytes": 5000000,    // most request bytes one emulated batch may carry
    "window_seconds": 86400, // after this, unfinished items are marked expired
    "attempts": 3,           // tries per item before its failure line
    "concurrency": 4,        // in-flight requests per provider
    "workers": 2             // emulated batches running at once
  }
}
```

!!! warning "Emulation has a different cost model"
    An emulated batch earns **no batch discount** and gets **no separate
    batch rate-limit pool**. Every item consumes normal quota and the normal
    interactive pool. The job's `mode` marker is what tells a client that it
    paid full price. Set the caps above for a 50,000-item batch only
    deliberately.

See [Batch settings](../gateway/configuration.md#batch) for the section
reference.

## Limits

Vendor limits apply to a relayed or proxied batch, and the gateway checks
what it can before forwarding:

| Dialect | Items | Container | Window | Results kept |
| --- | --- | --- | --- | --- |
| `openai_file` | 50,000 | 200 MiB | 24 h | 30 days (1 h – 30 d selectable) |
| `anthropic_inline` | 100,000 | 256 MiB | 24 h | 29 days |
| `gemini_inline` | — | 20 MiB inline | 24 h target | on the job (`dest.inlinedResponses`) |
| `gemini_file` | — | vendor file ceiling | 24 h target | file named on the job |

Two gateway settings bound an upload before a vendor sees it:
`server.max_body_size` (default 50 MB) runs on every route, and the batch
Files upload carries its own 256 MiB cap. The upload is spooled — in memory
up to 4 MiB, then a temporary file — and handed to the upstream from that
spool, so the gateway's memory does not follow the file's size: to accept a
file past the 50 MB default, raise `server.max_body_size` above it. The
inline create routes (`/v1/messages/batches` and Gemini's
`:batchGenerateContent`) still read their body whole, because a
cross-dialect create parses and converts its container, and keep their
64 MiB cap. A batch larger than either limit gets `413`, not a half-relayed
upload. The **download** direction streams too.

## What batch is not

- **Not streaming.** No dialect accepts `stream: true` inside a batch, and the
  SSE layer is untouched.
- **Not Vertex AI `batchPredictionJobs`.** BigQuery/GCS sources and
  destinations are a different product with a different resource model.
- **Not an automatic fallback.** A provider that declares nothing answers
  `unsupported`; emulation is a declaration, not a downgrade.
- **Not mixed.** One job never mixes native and emulated items.
- **Not a place for routing.** The gateway never encodes routing or
  conversion metadata in `custom_id`.
