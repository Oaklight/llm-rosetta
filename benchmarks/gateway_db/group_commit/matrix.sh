#!/usr/bin/env bash
# Matched A/B matrix on one host: for each rep, for each load level, base and gc run
# back to back (order alternates per rep).  FD limit 65536 comes from cell.sh.
# usage: matrix.sh <out.jsonl> <reps> "<levels>"   e.g. "1 2 3 5"
set -uo pipefail
R=$HOME/rosetta-gc
out=$1; reps=$2; levels=$3
for rep in $(seq 1 "$reps"); do
  for lv in $levels; do
    if (( rep % 2 )); then order="base gc"; else order="gc base"; fi
    for v in $order; do
      echo "== rep $rep x$lv $v $(date -u +%T)"
      if [ "$lv" = calm ]; then
        $R/cell.sh $R/$v "$v-calm-r$rep" "$out" --profile calm --duration 120 --warmup 10 --seed $rep | tail -c 300
      else
        $R/cell.sh $R/$v "$v-x$lv-r$rep" "$out" --profile prod --rate-mult "$lv" --duration 240 --warmup 20 --seed $rep | tail -c 300
      fi
      echo
    done
  done
done
echo "== matrix done $(date -u +%T)"
