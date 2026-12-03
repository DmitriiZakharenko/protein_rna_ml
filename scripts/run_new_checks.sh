#!/bin/bash
# 2026-12-03. VM runner for the new checks (scripts 87, 87b, 92) with the v3b V2 and V4 seed-42 checkpoints. Skips finished outputs.
# Usage: PYTHON=python nohup bash scripts/run_new_checks.sh > results/new_checks_runner.log 2>&1 &
# Needs: data/sanitized/new_assays/mavedb/*.tsv (script 91, copied or rebuilt on the VM), models/saved/v{2,4}_v3b_seed42/best_model.pt
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
mkdir -p results/dms_response
for kind in v2 v4; do
  ckpt=models/saved/${kind}_v3b_seed42/best_model.pt
  [ -f "$ckpt" ] || { echo "missing $ckpt"; continue; }
  for u in 00000010-a-1 00000012-a-3 00000665-a-1; do
    out=results/dms_response/${u}_${kind}_s42.json
    [ -f "$out" ] && continue
    echo "=== $kind $u $(date +%H:%M)"
    SCORER_KIND=$kind SCORER_CKPT=$ckpt $PYTHON -u scripts/92_dms_response_check.py run \
      --dms data/sanitized/new_assays/mavedb/urn_mavedb_${u}.tsv --scorer scripts/87b_checkpoint_scorer.py:make \
      --rna AAAAAAAAAAAAAAAAAAAA --n_random 20 --max_variants 2000 --out "$out" > results/dms_response/${u}_${kind}_s42.log 2>&1
    tail -n 12 results/dms_response/${u}_${kind}_s42.log
  done
done
echo done
