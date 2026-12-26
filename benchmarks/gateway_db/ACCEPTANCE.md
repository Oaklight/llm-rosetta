# Phase-2 acceptance criteria (reconstructed)

No single written "phase-2 acceptance criteria" document was found in this repository, the candidate tags, the
issues/PRs, or the preserved lambda10 work directories (checked by the 2026-12-26 acceptance audit; see
`reports/db-phase2-acceptance-audit-2026-12-26.md` outside git). The original x1 session transcripts are unavailable
(LocalMCP has no peers). The criteria below were reconstructed from the harness method, published verdicts and
recovered cells, and are recorded here so later evidence can be judged against an explicit baseline. They are
**inferred**, not an original owner-signed specification.

| ID | Inferred acceptance criterion | Durable source |
|---|---|---|
| AC1 | Same-host matched 3 vCPU / 4 GiB envelope (production is 3 vCPU / 3.8 GiB), gateway and aux separated; CPU affinity and cgroup memory limits enforced and verified; never compare across hosts | `prodmix/README.md` (Method); `README.md` (prod envelope); CPU-pinning finding in `results/phase2-c-README.md` |
| AC2 | Same-host interleaved A/B, alternating order, >=3 reps, same Python/SQLite/harness/template/config, prodmix open-loop `prod` profile at x1 (production peak ~44 rps, ~100 in flight); extra levels as stated coverage; matched duration/warm-up; medians with spread | `prodmix/README.md` (Run); `README.md` (Method); `EVIDENCE.md` final matrix method |
| AC3 | Correctness/accounting gate: `rows_missing = max(0, responded_total - rows_new) = 0`; `stream_ok_null_tokens = 0`; `stream_ok_null_ttft = 0`; `dumps_new == rows_err_new`; final DB/WAL checks; semantic check when relevant (`unmatched_rows = 0`, token exactness, stream TTFT deltas within base-set tolerance) | `prodmix/README.md` (Accounting; Semantic check); `prodmix/run.py`; `results/phase2-h-lambda10-sem-base-*` |
| AC4 | Open-file limits recorded/matched; x5/overload acceptance requires raised FD (65536); default 1024-descriptor cells are a known artifact, not acceptance evidence | `results/phase2-a-master-diag-503.md`; `group_commit/AUDIT.md` §3; `README.md` / `prodmix/README.md` `nofile` recording |
| AC5 | Outcome: repeatable end-to-end latency/TTFT/throughput gain at production peak without p99 regression; WAL footprint, commit count and commit tail measured; no low-load penalty; "no latency gain" is a rejection unless the change is justified otherwise | `group_commit/RESULTS.md`; `EVIDENCE.md`; `multiproc/REPORT.md`; `results/phase2-c-README.md` |
| AC6 | Durability: no acknowledged row lost on SIGKILL (with a negative control); write-behind ack-before-commit is not acceptable; WAL + `synchronous=NORMAL` unchanged; power-loss fsync durability not claimed | `group_commit/AUDIT.md` §1; kill test; #2176 |
| AC7 | Candidate validity/code safety: candidate actually active in the measured path; no broken invariants/tests; schema changes scrutinized; inert prototypes not merged without justification; custody/no production change | `EVIDENCE.md`; `multiproc/REPORT.md` invariants; `dumpsplit/README.md` |
| AC8 | Claim support: raw JSONL matches the written verdict; VALID/DIAG labels reflect confounds; missing arms recorded as gaps, not invented | `EVIDENCE.md` labels; `results/phase2-c-README.md` "Not run"; D/E limitations |

## Evidence labels

- **VALID**: matched cells whose accounting/semantic gate passed and whose scope/FD/limits were recorded.
- **DIAG** / **DIAGNOSTIC**: diagnostic only (known confound, partial run, single rep or overload/memory limit); not
  used for an acceptance comparison.
- **FAILED** / **DISCARDED**: kept only where a report cites the failure.

## Status of the durable group commit (#2176)

#2176 (merged `14c3df2e`, 2026-12-24) was the only phase-2 candidate merged. Its build02 matrix was measured on
another host with a pre-review-fix tree and a harness without semantic check, FD-limit verification or CPU-affinity
verification ("not re-run on the merged head", `EVIDENCE.md`; PR #2176 "Not re-run on the final commit"). The
lambda10 merged-head re-validation archived in `results/phase3-durable-gc-merged-lambda10-matrix1-VALID.jsonl`, `results/phase3-durable-gc-merged-lambda10-x5-DIAG.jsonl` and `results/phase3-durable-gc-merged-lambda10-README.md` measures the
merged head `84ae4ed8` against the same head with the group-commit source reverted, in the AC1/AC2/AC3/AC4 envelope,
and also brackets the x1-x5 write-lock latency onset left open by `group_commit/RESULTS.md`.
