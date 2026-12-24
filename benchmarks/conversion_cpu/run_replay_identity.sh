#!/bin/bash
# usage: run_replay_identity.sh <private sample.jsonl> <venv> [extra loadgen args, e.g. --mutate]
# Sequential replay of the messages -> chat_completions bodies through the gateway
# with server.prefix_cache off and on, a fake upstream keeping the sha1 of every body
# it receives.  Prints only counts and whether the two digest lists are equal.
# Needs PYTHONPATH (core and gateway sources), ROOT (private, mode 700), WT (this tree).
set -u
SAMPLE=$1; VENV=$2; shift 2
ROOT=${ROOT:?private working directory}; WT=${WT:?tree holding benchmarks/}
mkdir -p "$ROOT" && chmod 700 "$ROOT"
for MODE in off prefix; do
  rm -f "$ROOT/digests-$MODE.txt"
  UPSTREAM_ARGS="--ttft 0.0 --chunks 2 --gap 0" DIGESTS="$ROOT/digests-$MODE.txt" ROOT="$ROOT" WT="$WT" PORT=${PORT:-18900} UPPORT=${UPPORT:-18901} \
    "$WT/benchmarks/conversion_cpu/run_e2e_s3.sh" "identity_$MODE" "$VENV" $MODE \
    --replay "$SAMPLE" --sequential --rate 1 "$@" > "$ROOT/identity_$MODE.out" 2>&1
done
python3 - "$ROOT" <<'PY'
import json, sys
root = sys.argv[1]
a = open(f"{root}/digests-off.txt").read().split()
b = open(f"{root}/digests-prefix.txt").read().split()
summ = {}
for m in ("off", "prefix"):
    for line in open(f"{root}/identity_{m}.out"):
        if line.startswith("{"):
            summ[m] = json.loads(line)
print(json.dumps({
    "upstream_bodies_off": len(a), "upstream_bodies_prefix": len(b),
    "equal": a == b, "differing": sum(x != y for x, y in zip(a, b)),
    "ok_off": summ["off"]["ok"], "ok_prefix": summ["prefix"]["ok"],
    "status_off": summ["off"]["status_counts"], "status_prefix": summ["prefix"]["status_counts"],
    "prefix_cache": summ["prefix"].get("prefix_cache"),
    "cpu_ms_per_req": [summ["off"]["gateway_cpu_ms_per_req"], summ["prefix"]["gateway_cpu_ms_per_req"]],
}))
PY
