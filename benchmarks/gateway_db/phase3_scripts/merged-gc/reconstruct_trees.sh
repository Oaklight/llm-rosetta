#!/bin/bash
# Reconstruct the matched merged-head trees used by the 2026-12-26 lambda10 rerun.
#
#   gc   = git archive 84ae4ed8 (merged head, with durable group commit #2176)
#   base = same tree with the 5 source files of 14c3df2e reverted to 14c3df2e^
#          and group_commit.py removed (merged head minus the group commit)
#
# Scratch only; never applied to a working tree.
set -euo pipefail
STAGE=${1:?usage: reconstruct_trees.sh STAGE_DIR}
mkdir -p "$STAGE/gc" "$STAGE/base"
git archive 84ae4ed8 | tar -x -C "$STAGE/gc"
cp -a "$STAGE/gc/." "$STAGE/base/"
P=packages/llm-rosetta-gateway/src/llm_rosetta_gateway/observability/persistence
for f in _common.py _state.py manager.py request_log.py; do
  git show "14c3df2e^:$P/$f" > "$STAGE/base/$P/$f"
done
rm "$STAGE/base/$P/group_commit.py"
diff -rq --exclude=__pycache__ "$STAGE/base/packages" "$STAGE/gc/packages" || true
