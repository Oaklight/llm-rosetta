# prodmix: production-shaped gateway DB benchmark (Phase 2)

Open-loop, mock-upstream, synthetic-only harness. No provider, credential or production data. The shape parameters are
**aggregates** measured read-only on a real deployment (no content): ~181k `request_log` rows over a 15-day retention, 2.6k
`dump_bodies` (61% of the file, stored p50 112 KB, p99 ~2 MB, max 5.4 MB), 76% streaming, stream TTFT ≈ 95% of duration
(p50 1.9 s, 3% tail 10-40 s), prompt bodies lognormal (median ~300 KB, p99 ~3.5 MB), ~2% upstream errors (→ error dumps with
large bodies), peak ~44 req/s with ~100 in flight. Production runs one process on 3 vCPU / 3.8 GiB.

| File | Role |
|---|---|
| `make_db.py` | Template data dir (`gateway.db` + `keys.db`); `--scale N` multiplies request_log rows (retention what-ifs) |
| `upstream.py` | Mock Chat Completions upstream; behaviour (ok/err, TTFT, duration, status, tokens) comes from a `bench:<kind>:<ttft>:<total>:<status>:<ptok>:<otok>\|` prefix of the user message (the gateway drops unknown top-level fields such as `user`, but forwards content) |
| `loadgen.py` | Open-loop generator: seeded schedule (identical for every variant), profiles `prod` (120 s cycle, peak 44 req/s), `calm`, `steady --rate`, `overload`; `--rate-mult` for 5x/10x; per-class latency, TTFT, scheduling lag (open-loop honesty), p99 per 5 s window |
| `server.py` | `bench_server.py` plus per-commit wall time, WAL size sampled every 100 ms, process IO counters |
| `run.py` | One cell: copies the template (`sync`), pins CPUs (`--gw-cpus/--aux-cpus`), optional systemd scope (`--limit`: CPUQuota = gateway cores, 4 GiB, no swap), measured window after warm-up, graceful SIGTERM timed, then an **accounting check** on the DB |
| `ab.py` | Interleaved A/B driver over source trees (`PYTHONPATH` is the only difference) |

Server config mirrors the deployment's retention (`server.request_log` success_max 1M / error_max 5000 / max_age_days 15); the
library default `success_max=50000` would instead prune the 181k-row template on every insert.

## Accounting (correctness gate in every result line)
`rows_new` (rows with timestamp ≥ load start, warm-up included) vs `responded_total`; `rows_missing = max(0, responded_total - rows_new)`
must be 0 for a lossless write path. `stream_ok_null_tokens` / `stream_ok_null_ttft` count streamed 2xx rows whose write-backs did
not land; `dumps_new` vs `rows_err_new` relate error dumps to error rows. `shutdown_s` is the graceful drain time.

## Run
```bash
export PYTHONNOUSERSITE=1 PYTHONPATH=TREE/packages/llm-rosetta/src:TREE/packages/llm-rosetta-gateway/src:LIB
python make_db.py TPL --scale 1
python run.py --template TPL --gw-cpus 0-2 --aux-cpus 3 --limit --label base --out out.jsonl --profile prod --duration 240
PRODMIX_LIB=LIB python ab.py --variants base=TREE_A cand=TREE_B --reps 5 --out out.jsonl -- --template TPL --gw-cpus 0-2 --aux-cpus 3 --limit
```
Never compare results across hosts (Python / SQLite / CPU differ). Reps interleave variants and alternate order; report medians with the spread.

## Semantic check (persisted timing and usage vs the mock spec)

`run.py --semantic-check [--semantic-tol-ms 250] [--semantic-rows rows.jsonl]` makes the load generator write the per-request spec (`--spec-out`) and tag each request `User-Agent: pm-<seq>`, then joins `request_log` rows to that spec after the run (`semantic.py`) and puts a `semantic` block in the result row: per class (`stream_ok`, `nonstream_ok`, `err`) the persisted-minus-spec deltas of `ttft_ms`, `duration_ms`, `profile.stream_ttfb_ms`, `profile.stream_duration_ms`, `profile.ttfb_ms`, the derived generation rate (output tokens over stream duration minus TTFT), token-column exactness and the `profile` key sets. Without the flag the request bytes and results are unchanged.
`semantic_diff.py BASE_rows.jsonl CAND_rows.jsonl` compares two `--semantic-rows` dumps of the same seeded schedule by `seq`: token and status equality, `profile` key-set equality, and candidate-minus-base timing deltas. Run the check on the base tree first: its deltas are the tolerance a candidate is held to. Mock chunk spacing makes the derived rate noisy, so compare it between base and candidate, not to the spec.
