#!/usr/bin/env bash
# Interleaved A/B: baseline path (flush 0) vs queue, alternating order per rep.
# usage: ab.sh <mode: constrained|open> <rps> <reps> <flush_ms> <out.jsonl>
# Env: CORES (e.g. 18-23), TREE.  Run the measured batch under disk.lock.
set -euo pipefail
mode=$1 rps=$2 reps=$3 fms=$4 out=$5
cores=${CORES:?}; gw=${GW_CORES:-${cores%-*}-$(( ${cores%-*} + 2 ))}
run() { # flush_ms rep
  local d; d=$(mktemp -d "$TMPDIR/gc-XXXXXX")
  local cmd=(python3 "$TREE/benchmarks/gateway_db/group_commit/bench.py" --dir "$d" --flush-ms "$1" --rps "$rps" --secs "${SECS:-20}" --seed "$2")
  local j
  if [ "$mode" = constrained ]; then
    j=$(systemd-run --user --scope -q -p AllowedCPUs=$gw -p CPUQuota=300% -p MemoryMax=4G -p MemorySwapMax=0 "${cmd[@]}")
  else
    j=$(taskset -c "$cores" "${cmd[@]}")
  fi
  echo "$j" | python3 -c "import sys,json;d=json.loads(sys.stdin.read());d.update(mode='$mode',rep=$2,host='$(hostname)',cores='$cores');print(json.dumps(d))" >> "$out"
  rm -rf "$d"
}
for r in $(seq 1 "$reps"); do
  if (( r % 2 )); then run 0 "$r"; run "$fms" "$r"; else run "$fms" "$r"; run 0 "$r"; fi
done
