# Merged-head durable group-commit re-validation and x1-x5 onset (2026-12-26)

Question: the only phase-2 candidate merged (#2176, durable acknowledged group commit `14c3df2e`, merged
2026-12-24) was measured only on anl-build02 against base `e53ddf6f` (v0.14.2), using a tree from before the final
review fixes and a prodmix harness without semantic check, FD-limit verification or CPU-affinity verification; it
was never re-run on the merged head (`../EVIDENCE.md`; PR #2176 "Not re-run on the final commit"; audit
`#2226`). `../group_commit/RESULTS.md` also left one open measurement: "where between x1 and x5 the latency effect
of the DB write-lock stalls begins; it was not run." This re-run closes both on lambda10 in an isolated 3 CPU /
4 GiB scope, against a matched base (the same merged head with the group-commit source reverted) and with the
reconstructed acceptance criteria in `../ACCEPTANCE.md`.

Inert benchmark evidence only; no runtime, schema, test or docs change. No production changes or raw production
data: synthetic mock upstream, synthetic keys and the generated `make_db.py` template only.

## Reconstruction and environment

- Host lambda10: 48 CPU, 251 GiB RAM, Ubuntu 22.04.5, kernel 5.15.0-177, Python 3.10.12, SQLite 3.37.2, systemd
  249, git 2.34.1. The host is shared; `loadavg` and IO PSI were recorded per cell (loadavg 1-min 0.76-18.65
  across cells, IO PSI `avg10` 0.00-5.36).
- Trees (scratch only, `../phase3_scripts/merged-gc/reconstruct_trees.sh`):
  - `gc` = `git archive 84ae4ed8` (merged head, includes #2176); source sha256
    `4887f56347bf9dc784558eddc1ac3538537fd93ba9690b13f4add9b69271a42f` (790 files); persistence files
    `_common.py` `5823f712...`, `_state.py` `eb418478...`, `manager.py` `0ea2b5ba...`, `request_log.py`
    `84f2c666...`, `group_commit.py` `3ea75e64...`.
  - `base` = same archive with the 4 source files edited by `14c3df2e` restored to their `14c3df2e^` versions
    and `group_commit.py` removed; source sha256
    `741e2169c7203632f808b8c8255fc9896df161a73fbe065f7e58acb7fb4d3462` (789 files); `_common.py`
    `ed5264c4...`, `_state.py` `a0932241...`, `manager.py` `3d59099a...`, `request_log.py` `b24ff167...`,
    `group_commit.py` ABSENT. `diff -rq` confirms only those 5 files differ. `persistence/` has not changed
    since `14c3df2e` on master (`git log 14c3df2e..HEAD -- .../persistence/` is empty).
- Harness: master `prodmix/` + `bench_server.py`; local scratch-only patch
  `../phase3_scripts/merged-gc/harness-run-local.diff` (also archived for candidate D): `taskset -c 30-32` inside
  the systemd memory scope because lambda10's user manager does not delegate cpu/cpuset, 30 s `stats.json` wait,
  per-cell scope/body-store accounting. Patched `run.py` sha256 `bc67eea8...`.
- Template `make_db.py tpl_base --scale 1 --seed 7`: 181341 `request_log`, 2400 `error_dumps`, 2631 `dump_bodies`,
  11000 `ops_log`; `gateway.db` 861,597,696 B sha256 `97ff8f18...`; `keys.db` sha256 `dd725858...`.
- Per cell: `systemd-run --user --scope --quiet -p MemoryMax=4G -p MemorySwapMax=0 -- taskset -c 30-32 python3
  server.py ...`, upstream/loadgen `taskset -c 33-35`, launcher `ulimit -n 65536`, `PYTHONNOUSERSITE=1`.
  `scope_watch.py` sampled the scope every ~2 s: **2310 samples**, all with `Cpus_allowed_list=30-32`,
  `memory.max=4294967296`, `memory.swap.max=0`, `nofile 65536/65536`. Every completed cell's `scope` block
  records the same limits; `nofile` is `[65536, 65536]` for gateway and loadgen.

## Cells and labels

- **VALID** (`phase3-durable-gc-merged-lambda10-matrix1-VALID.jsonl`, 22 cells):
  - x1 production peak (production peak ~44 rps, ~100 in flight): 3 alternating reps
    (`base-r1, gc-r1, gc-r2, base-r2, base-r3, gc-r3`), prod profile, 240 s + 20 s warm-up, semantic check +
    semantic rows.
  - calm: 2 alternating reps, 120 s + 10 s, semantic check.
  - onset x2/x3/x4: 2 alternating reps per level, prod profile `--rate-mult 2/3/4`, 120 s + 20 s (one full
    120 s prod cycle), semantic check.
- **DIAG** (`phase3-durable-gc-merged-lambda10-x5-DIAG.jsonl`, 3 rows + 1 failed cell): x5 (prod `--rate-mult 5`,
  120 s + 20 s), 2 reps planned. `base-x5-r1`, `gc-x5-r1` (SIGKILL at the 4 GiB memory limit), `gc-x5-r2`,
  `base-x5-r2`. Overload memory is tracked separately below; x5 is not used for an acceptance comparison.
- A 4-row smoke pair (30 s + 10 s, `smoke-DIAG.jsonl`) verified both trees start and the scope mapping; kept in
  the durable raw archive only.

## Verification

- Accounting/semantic gate clean in all 25 completed cells: `rows_missing = 0`, `stream_ok_null_tokens = 0`,
  `stream_ok_null_ttft = 0`, `dumps_new == rows_err_new` (2/2 calm, 32/32 x1, 33/33 x2, 54/54 x3, 76/76 x4,
  94/94 x5), timeouts 0, new error-dump bodies 100% present (32/32 x1, etc.), semantic `unmatched_rows = 0`,
  token mismatches 0, status counts identical between base and gc at every level.
- x1 `semantic_diff.py` base-vs-gc per rep (`phase3-durable-gc-merged-lambda10-semdiff-x1.json`): compared 1708
  rows, only-base/only-cand 0, token/status/profile-keyset diffs 0, paired timing p50 deltas <1 ms (ttft
  0.48/0.17/0.40 ms; duration 0.09/-0.34/0.05 ms; stream TTFB 0.48/0.17/0.40; stream duration 0.35/-0.21/0.15;
  profile TTFT 0.88/0.26/0.51); outside-250ms counts non-directional (ttft 65/93/47, duration 9/9/4 of 1708).
- Candidate active: `commits/req` falls from 2.098 to 1.609 at x1, 2.080 to 1.168 at x2, 2.075 to 0.762 at x3,
  2.076 to 0.544 at x4 (and 2.073 to 0.408 at x5).

## Results (medians of reps; full records in the JSONL)

| level | variant | all p50/p95/p99 ms | ns p50/p95/p99 ms | stream p50/p99 ms | TTFT p50/p99 ms | commits/req (total) | commit p99/max ms | commit >50/>200 ms (sum) | WAL max MB | gw CPU s | RSS MB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| calm (n=2) | base | 1392.89/11149.11/22458.84 | 273.03/674.61/674.61 | 2173.32/22458.84 | 2048.01/21365.36 | 3.410 (266) | 11.94/28.82 | 0/0 | 4.12 | 5.18 | 90.1 |
| calm (n=2) | gc | 1390.62/11148.75/22460.03 | 272.25/675.16/675.16 | 2170.86/22460.03 | 2045.14/21365.30 | 3.397 (265) | 12.23/28.93 | 0/0 | 4.14 | 5.07 | 90.0 |
| x1 (n=3) | base | 1790.07/7417.90/25257.33 | 428.54/3434.34/22277.98 | 2225.49/27580.80 | 2048.79/26253.97 | 2.098 (10506) | 46.21/180.67 | 86/0 | 4.31 | 79.06 | 306.8 |
| x1 (n=3) | gc | 1834.68/7468.43/25255.68 | 435.07/4128.92/22761.26 | 2256.85/27575.94 | 2086.35/26249.35 | 1.609 (8082) | 30.52/113.75 | 28/0 | 4.94 | 76.41 | 306.9 |
| x2 (n=2) | base | 2526.62/12415.82/27719.31 | 565.40/9145.39/23551.07 | 3050.84/29735.23 | 2791.12/28329.18 | 2.080 (6971) | 63.09/343.40 | 84/4 | 4.56 | 62.16 | 664.5 |
| x2 (n=2) | gc | 2514.28/12387.19/27659.21 | 564.33/9649.32/23701.00 | 3054.46/29798.98 | 2810.31/28394.44 | 1.168 (3917) | 29.72/204.06 | 11/1 | 5.15 | 59.59 | 681.2 |
| x3 (n=2) | base | 13951.93/29202.50/34410.01 | 7083.87/21933.66/28128.70 | 16610.87/35865.22 | 9577.93/32987.30 | 2.075 (10437) | 83.61/337.36 | 184/19 | 5.19 | 79.04 | 1351 |
| x3 (n=2) | gc | 14334.19/30234.77/35300.63 | 9310.04/23886.73/28106.33 | 17003.57/37270.07 | 10485.06/33418.34 | 0.762 (3832) | 36.71/141.78 | 19/0 | 4.84 | 77.96 | 1406 |
| x4 (n=2) | base | 36152.09/54049.88/56903.89 | 32374.35/43228.83/49440.54 | 37444.75/57333.52 | 32823.96/50770.42 | 2.076 (14177) | 90.27/713.16 | 239/62 | 5.30 | 104.03 | 2462 |
| x4 (n=2) | gc | 35480.62/54692.49/57462.21 | 30761.53/42175.37/48177.47 | 36768.88/58211.45 | 31769.66/50271.70 | 0.544 (3713) | 44.81/277.12 | 24/2 | 5.34 | 104.70 | 2395 |

Paired per-rep deltas (gc minus base) are in the raw analysis (`reports/db-phase2-remaining-2026-12-26/` raw;
`analyze_remaining.py` regenerates them). Key readings:

- **Merged-head confirms #2176 at production peak (x1):** commits/request 2.098 -> 1.609, commit p99 median
  46.21 -> 30.52 ms, commit max 180.67 -> 113.75 ms, commits >50 ms 86 -> 28, >200 ms 0 -> 0; gateway CPU
  79.06 -> 76.41 s; RSS unchanged; WAL max 4.31 -> 4.94 MB. **No latency gain:** all p50 +2.5% (per-rep +10/+60/+13
  ms), all p99 unchanged; non-stream p50 +1.5%, p95 +20.2% (3/3 reps higher by 469-695 ms; build02 x1 also had
  ns p95 +4.7%), p99 +2.2%; stream p50 +1.4%, p99 unchanged; TTFT p50 +1.8%, p99 unchanged.
- **No low-load penalty (calm):** all/TTFT/commit medians identical within <1% and commit counts 266 vs 265.
- **Onset sweep:** base median all p50 rises 1790 ms (x1, 240 s) -> 2527 ms (x2) -> 13952 ms (x3) -> 36152 ms
  (x4) -> 54032 ms (x5, DIAG); TTFT p50 2049 -> 2791 -> 9578 -> 32824 -> 49308 ms. The latency effect of the DB
  write-lock/commit tail is already visible by x3 (all p50 5.5x x2; base commit >200 ms 0 -> 4 -> 19 -> 62 -> 86
  per 3/2/2/2/2 reps; commit p99 median 46 -> 63 -> 84 -> 90 -> 94 ms). gc cuts commits/req to 0.54-0.41 by
  x4/x5 and commit over200 to 0-2 (x5 0 vs 86), but does not lower request latency at any level (x3 +2.7%,
  x4 -1.9% mixed per rep, x5 1 rep -6.4%; consistent with "no latency gain" on build02).
- Note: x1 uses 240 s + 20 s (two full cycles, matching the accepted x1 cells); onset x2-x5 and calm use
  120 s + 10/20 s (one full production cycle). Base and gc are matched within each level; x1 is the acceptance
  arm.

## Overload memory (tracked separately)

- Production peak is x1 (cgroup memory.current max 0.31-0.36 GB). x2 0.57-0.81 GB, x3 1.26-1.77 GB, x4
  2.26-3.09 GB (all with `memory.events` max/oom/oom_kill 0; RSS 2.38-2.47 GB at x4).
- x5 is at the 4 GiB envelope boundary: scope `memory.current` peaked at 4.12-4.28 GB against `memory.max`
  4294967296 B; `gc-x5-r2` recorded `memory.events max=37` and still completed; `base-x5-r1/r2` peaked
  4.14/4.22 GB without `max` events; **`gc-x5-r1` was SIGKILLed (`gw poll=-9`) when `memory.current` reached
  4,277,243,904 B with `memory.events max=127`** in the last sample before the kill (its 30 s stats wait then
  failed, `FAILED gc-x5-r1 rc=1`). The 3 completed x5 rows pass accounting/semantic/scope gates (rows 4432,
  dumps 94/94, semantic unmatched 0), but x5 is archived as DIAG and excluded from the acceptance comparison.
  Valid x10 remains infeasible under 4 GiB + FD 65536 (candidate C, `phase2-c-README.md`).

## Limitations

- lambda10 is shared: host loadavg moved 0.76-18.65 between cells (IO PSI avg10 <= 5.36); reps were
  interleaved/alternating and per-cell load/PSI is in the raw JSONL and `cells.log`. Median deltas below ~2% and
  p95 differences on 2-3 reps are not statistically resolved.
- Onset levels are characterization (2 reps instead of 3; 120 s vs x1's 240 s; x5 only 1 matched pair).
- The original pre-merge build02 matrix used Python 3.12.3 / SQLite 3.45.1 on anl-build02; this rerun is on
  lambda10 (Python 3.10.12 / SQLite 3.37.2), so absolute numbers are not comparable across hosts; only the
  matched base-vs-gc pairs and the within-host onset are reported.
- `dumps.db`-style candidate D and candidate C were not retested here; see `../dumpsplit/README.md` and
  `../results/phase2-c-README.md`.
