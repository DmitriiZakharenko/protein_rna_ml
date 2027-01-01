#!/bin/bash
# Runner of the hypothesis tests on the GPU VM (docs/HYPOTHESIS_TESTS.md, docs/VM_COMMANDS_2026-12-31.md).
# Usage:  bash scripts/run_hypothesis_vm.sh check            read-only inspection, writes nothing
#         bash scripts/run_hypothesis_vm.sh A|C|D|E|F|H|I  one stage, log in results/hypothesis_vm/<stage>.log
# Every stage checks its inputs first, skips outputs that already exist (resume by rerunning), never overwrites and never deletes.
# Variables: PYTHON (default python3, the venv is activated by hand), SEEDS (default "42 0 1"), CKPT_V2, CKPT_V4 (checkpoint paths for stage F).
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
SEEDS=${SEEDS:-"42 0 1"}
CKPT_V2=${CKPT_V2:-models/saved/v2_v3b_seed42/best_model.pt}
CKPT_V4=${CKPT_V4:-models/saved/v4_v3b_seed42/best_model.pt}
P2=data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv
OUT=results/hypothesis_vm
mkdir -p "$OUT"

need() { for f in "$@"; do [ -e "$f" ] || { echo "MISSING: $f"; return 1; }; done; }
once() { local out="$1"; shift; if [ -e "$out" ]; then echo "skip (exists): $out"; else echo "run: $*"; "$@" || echo "FAILED: $*"; fi; }
stage() { echo "=== stage $1 $(date '+%F %T') ==="; }

check() {
  echo "--- git"; git status -sb | head -3; git log --oneline -3
  echo "--- python"; which "$PYTHON"; "$PYTHON" -c "import torch,esm,scipy,sklearn,pandas;print('torch',torch.__version__,'cuda',torch.cuda.is_available())" 2>&1 | tail -1
  "$PYTHON" -c "import multimolecule;print('multimolecule ok')" 2>&1 | tail -1
  echo "--- gpu / disk"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>&1 | head -2; df -h /vol/space | tail -1
  echo "--- running jobs"; pgrep -fa "run_v3b|66_embed|67_frozen|80_esm|81_rnafm|06_train|21_train|51_eclip|run_hypothesis" | cut -c1-150 || true
  echo "--- data (size or MISSING)"
  for f in data/generalized_v3b/train.tsv data/generalized_v3b/val.tsv data/generalized_v3b/test.tsv data/embeddings_v3b/prot_esm2.npz data/embeddings_v3b/rna_rnafm.npz \
           data/benchmarks/v3b_cross_neg/cross_neg_probe/test.tsv results/v3b/protein_split_map.tsv results/homology_audit/v3b_test_protein_identity.tsv \
           results/esm_layer_profile/domains.tsv data/benchmarks/skipper_eclip/fixlen_151_all.tsv share_affinity/literature/literature_affinity_kd_numeric.tsv; do
    [ -e "$f" ] && ls -lh "$f" | awk '{print $5, $9}' || echo "MISSING $f"; done
  echo "--- checkpoints"; ls -la models/saved 2>&1 | head -30
  echo "--- v3b embeddings of the probe v2 proteins and RNAs (script 66 covers the old probe only)"
  "$PYTHON" - <<'PY'
import numpy as np, os
p = "data/embeddings_v3b/rna_rnafm.npz"
if os.path.exists(p):
    z = np.load(p, allow_pickle=True)
    print("rna embeddings", len(z["seqs"]), "x", z["emb"].shape[1])
PY
  echo "--- tools"; which mmseqs foldseek 2>&1 | head -2
}

stage_A() {  # probe v2, nearest-protein baseline, anchor strata, cluster bootstrap (CPU)
  stage A
  need data/generalized_v3b/test.tsv data/generalized_v3b/train.tsv results/v3b/protein_split_map.tsv results/homology_audit/v3b_test_protein_identity.tsv || return 1
  "$PYTHON" -I scripts/110_build_probe_v2.py selftest
  once data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/build_summary.json "$PYTHON" -I scripts/110_build_probe_v2.py --data_dir data/generalized_v3b --out_dir data/benchmarks/v3b_cross_neg_v2 --allow_absent
  cat data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/build_summary.json | head -12
  if command -v mmseqs >/dev/null 2>&1; then
    once results/knn_baseline/v3b_probe2_probe2_scores.tsv.gz "$PYTHON" scripts/59_knn_protein_baseline.py --data_dir data/generalized_v3b --eval probe2=$P2 --identity_tsv results/homology_audit/v3b_test_protein_identity.tsv --out_name v3b_probe2
  else
    echo "mmseqs not installed on this VM: the nearest-protein baseline (script 59) and the bootstrap tables are made on the local machine from the score files of stage C"
  fi
  md5sum $P2 | tee $OUT/probe_v2_md5.txt    # compared with the local file, the local nearest-protein scores follow its row order
}

stage_C() {  # frozen heads on probe v2, 3 seeds (GPU optional, about 3 minutes per run)
  stage C
  need data/embeddings_v3b/prot_esm2.npz data/embeddings_v3b/rna_rnafm.npz $P2 || return 1
  # script 66 embeds the RNAs of the old probe, probe v2 RNAs are a subset of the v3b test RNAs. Script 67 stops with an error if one is missing.
  for h in rna protein concat bilinear; do for s in $SEEDS; do
    d=results/v3b_frozen_p2/${h}_std_s$s
    once $d/results.json "$PYTHON" scripts/67_frozen_embedding_baselines.py --head $h --train_mode std --seed $s --probe_tsv $P2 --out_dir $d > $OUT/C_${h}_std_s$s.log 2>&1
  done; done
  for s in $SEEDS; do
    d=results/v3b_frozen_p2/bilinear_xneg_s$s
    once $d/results.json "$PYTHON" scripts/67_frozen_embedding_baselines.py --head bilinear --train_mode xneg --seed $s --probe_tsv $P2 --out_dir $d > $OUT/C_bilinear_xneg_s$s.log 2>&1
  done
  echo "paired cluster bootstrap against nn1 and the RNA prior is run locally after rsync (scripts/111 --extra), the local score file of script 59 must follow the same probe rows"
}

stage_D() {  # ablation embeddings (H10, T4)
  stage D
  need data/embeddings_v3b/prot_esm2.npz data/embeddings_v3b/rna_rnafm.npz $P2 || return 1
  "$PYTHON" -I scripts/113_make_ablation_embeddings.py selftest
  once data/embeddings_v3b_rna_kmer/rna_rnafm.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_rna_kmer --rna kmer
  once data/embeddings_v3b_rna_random/rna_rnafm.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_rna_random --rna random
  once data/embeddings_v3b_prot_comp/prot_esm2.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_prot_comp --prot comp --data_dir data/generalized_v3b
  once data/embeddings_v3b_prot_random/prot_esm2.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_prot_random --prot random --data_dir data/generalized_v3b
  for e in rna_kmer rna_random prot_comp prot_random; do for s in $SEEDS; do
    d=results/v3b_ablation/${e}_xneg_s$s
    once $d/results.json "$PYTHON" scripts/67_frozen_embedding_baselines.py --head bilinear --train_mode xneg --seed $s --emb_dir data/embeddings_v3b_$e --probe_tsv $P2 --out_dir $d > $OUT/D_${e}_s$s.log 2>&1
  done; done
}

stage_E() {  # embedding displacement by substitutions (E1), GPU
  stage E
  need results/esm_layer_profile/domains.tsv || return 1
  "$PYTHON" -I scripts/112_embedding_perturbation.py selftest
  once results/embedding_perturbation_smoke/summary.json "$PYTHON" scripts/112_embedding_perturbation.py run --n_prot 5 --out_dir results/embedding_perturbation_smoke
  once results/embedding_perturbation/summary.json "$PYTHON" scripts/112_embedding_perturbation.py run --out_dir results/embedding_perturbation --n_mut 20 --k 3 --layers 0 10 21 33
  head -c 1500 results/embedding_perturbation/summary.json
}

stage_F() {  # affinity ranking with V2 and V4 checkpoints (H9)
  stage F
  need $CKPT_V2 $CKPT_V4 share_affinity/literature/literature_affinity_kd_numeric.tsv || return 1
  once results/affinity_rank_check/v2_s42.json env SCORER_KIND=v2 SCORER_CKPT=$CKPT_V2 "$PYTHON" scripts/116_affinity_rank_check.py run --scorer scripts/87b_checkpoint_scorer.py:make --name v2_s42
  once results/affinity_rank_check/v4_s42.json env SCORER_KIND=v4 SCORER_CKPT=$CKPT_V4 "$PYTHON" scripts/116_affinity_rank_check.py run --scorer scripts/87b_checkpoint_scorer.py:make --name v4_s42
}

stage_H() {  # in vivo track: build and nearest-protein baselines (embedding part is manual, see docs)
  stage H
  need data/benchmarks/skipper_eclip/fixlen_151_all.tsv || return 1
  command -v mmseqs >/dev/null 2>&1 || { echo "mmseqs not installed on this VM: stage H (clusters, nearest protein) runs on the local machine"; return 1; }
  "$PYTHON" -I scripts/118_build_eclip_invivo_track.py selftest
  D=data/benchmarks/eclip_invivo
  once $D/build_summary.json "$PYTHON" -I scripts/118_build_eclip_invivo_track.py --out_dir $D
  once results/knn_baseline/eclip_invivo_summary.json "$PYTHON" scripts/59_knn_protein_baseline.py --data_dir $D/genomic --eval genomic=$D/genomic/test.tsv --eval cross=$D/cross_neg/test.tsv --eval probe=$D/probe/cross_neg_probe/test.tsv --identity_tsv $D/protein_identity.tsv --out_name eclip_invivo --max_eval_rows 200000
  once results/eclip_invivo_baselines/summary.json "$PYTHON" -I scripts/120_eclip_split_gap_baselines.py run
}

stage_I() {  # in vivo frozen heads: embeds the eCLIP track and trains heads on it (needs data/benchmarks/eclip_invivo copied from the local machine)
  stage I
  T=data/benchmarks/eclip_invivo
  need $T/genomic/train.tsv $T/cross_neg/train.tsv $T/probe/cross_neg_probe/test.tsv $T/protein_identity.tsv || { echo "copy the track first (docs/VM_COMMANDS_2026-12-31.md, stage I)"; return 1; }
  E=data/embeddings_eclip_invivo
  "$PYTHON" -I scripts/121_make_eclip_embedding_tables.py selftest
  once $E/rnas_for_embedding.tsv "$PYTHON" -I scripts/121_make_eclip_embedding_tables.py --track $T --out_dir $E
  once $E/prot_esm2.npz "$PYTHON" scripts/66_embed_v3b_frozen.py --stage proteins --tsv $E/proteins_for_embedding.tsv --out_dir $E
  once $E/rna_rnafm.npz "$PYTHON" scripts/66_embed_v3b_frozen.py --stage rna --tsv $E/rnas_for_embedding.tsv --out_dir $E --rna_batch 256
  need $E/prot_esm2.npz $E/rna_rnafm.npz || return 1
  for kind in genomic cross_neg; do
    for h in rna concat bilinear; do for s in $SEEDS; do
      d=results/eclip_invivo_frozen/${kind}_${h}_std_s$s
      once $d/results.json "$PYTHON" scripts/67_frozen_embedding_baselines.py --head $h --train_mode std --seed $s --data_dir $T/$kind --emb_dir $E \
        --probe_tsv $T/probe/cross_neg_probe/test.tsv --identity_tsv $T/protein_identity.tsv --out_dir $d > $OUT/I_${kind}_${h}_std_s$s.log 2>&1
    done; done
    for s in $SEEDS; do
      d=results/eclip_invivo_frozen/${kind}_bilinear_xneg_s$s
      once $d/results.json "$PYTHON" scripts/67_frozen_embedding_baselines.py --head bilinear --train_mode xneg --seed $s --data_dir $T/$kind --emb_dir $E \
        --probe_tsv $T/probe/cross_neg_probe/test.tsv --identity_tsv $T/protein_identity.tsv --out_dir $d > $OUT/I_${kind}_bilinear_xneg_s$s.log 2>&1
    done
  done
}

status() {  # read-only progress of all stages
  echo "--- $(date '+%F %T')"
  echo "--- processes"; pgrep -fa "run_hypothesis_vm|67_frozen|66_embed|112_embedding|116_affinity" | cut -c1-110 || true
  echo "--- GPU"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>&1 | head -1
  n() { ls $1 2>/dev/null | wc -l; }
  echo "--- progress (done / expected)"
  echo "A  probe v2 built:            $(n data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/build_summary.json) / 1"
  echo "C  frozen heads probe v2:     $(n 'results/v3b_frozen_p2/*/results.json') / 15"
  echo "D  ablation embeddings:       $(n 'data/embeddings_v3b_*/rna_rnafm.npz') rna and $(n 'data/embeddings_v3b_*/prot_esm2.npz') protein folders"
  echo "D  ablation heads:            $(n 'results/v3b_ablation/*/results.json') / 12"
  echo "E  embedding displacement:    $(n results/embedding_perturbation/summary.json) / 1"
  echo "F  affinity ranking:          $(n 'results/affinity_rank_check/v*_s42.json') / 2"
  echo "I  eCLIP embeddings:          $(n 'data/embeddings_eclip_invivo/*.npz') / 2"
  echo "I  eCLIP heads:               $(n 'results/eclip_invivo_frozen/*/results.json') / 24"
  echo "J  eCLIP ablation heads:      $(n 'results/eclip_invivo_ablation/*/results.json') / 12"
  echo "K  V2 and V4 on probe v2:     $(n results/v3b_probe2_models/DONE) / 1"
  echo "--- last lines of the newest log of each stage"
  for s in A C D E F H I J K; do f=results/hypothesis_vm/$s.log; [ -e $f ] && { echo "[$s] $(stat -c '%y' $f | cut -c1-16)"; tail -n 2 $f | cut -c1-140; }; done
  echo "--- failures"; grep -l "FAILED\|Traceback" results/hypothesis_vm/*.log 2>/dev/null | head || true
}

stage_J() {  # ablation of the foundation-model embeddings on the in vivo track (H10, T4 for eCLIP), after stage I
  stage J
  T=data/benchmarks/eclip_invivo; E=data/embeddings_eclip_invivo
  need $E/prot_esm2.npz $E/rna_rnafm.npz $T/genomic/train.tsv $T/probe/cross_neg_probe/test.tsv || return 1
  once ${E}_rna_kmer/rna_rnafm.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src $E --dst ${E}_rna_kmer --rna kmer
  once ${E}_rna_random/rna_rnafm.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src $E --dst ${E}_rna_random --rna random
  once ${E}_prot_comp/prot_esm2.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src $E --dst ${E}_prot_comp --prot comp --data_dir $T/genomic
  once ${E}_prot_random/prot_esm2.npz "$PYTHON" -I scripts/113_make_ablation_embeddings.py --src $E --dst ${E}_prot_random --prot random --data_dir $T/genomic
  for e in rna_kmer rna_random prot_comp prot_random; do for s in $SEEDS; do
    d=results/eclip_invivo_ablation/${e}_xneg_s$s
    once $d/results.json "$PYTHON" scripts/67_frozen_embedding_baselines.py --head bilinear --train_mode xneg --seed $s --data_dir $T/genomic --emb_dir ${E}_$e \
      --probe_tsv $T/probe/cross_neg_probe/test.tsv --identity_tsv $T/protein_identity.tsv --out_dir $d > $OUT/J_${e}_s$s.log 2>&1
  done; done
}

stage_K() {  # V2 and V4 checkpoints on probe v2 (script 51)
  stage K
  B=data/benchmarks/v3b_cross_neg_v2
  need $B/cross_neg_probe/test.tsv $B/cross_neg_probe/train.tsv models/saved/v2_v3b_seed42/best_model.pt models/saved/v4_v3b_seed42/best_model.pt || return 1
  M=""
  for spec in "v2_s42,v2,models/saved/v2_v3b_seed42" "v2_s0,v2,models/saved/v2_v3b_seed0" "v4_s42,v4,models/saved/v4_v3b_seed42" "v4x_s42,v4,models/saved/v4x_v3b_seed42"; do
    IFS=, read n k d <<< "$spec"
    [ -e $d/best_model.pt ] && M="$M --model $n,type=$k,path=$d/best_model.pt,rna_max=60,prot_max=700" || echo "skip (no checkpoint): $d"
  done
  once results/v3b_probe2_models/DONE "$PYTHON" scripts/51_eclip_eval_suite.py --bench_dir $B --splits cross_neg_probe --max_train_rows 200000 --n_boot 200 $M --out_dir results/v3b_probe2_models > $OUT/K_51.log 2>&1 && touch results/v3b_probe2_models/DONE
  ls results/v3b_probe2_models | head
}

case "${1:-}" in
  check) check ;;
  status) status ;;
  A) stage_A 2>&1 | tee -a $OUT/A.log ;;
  C) stage_C 2>&1 | tee -a $OUT/C.log ;;
  D) stage_D 2>&1 | tee -a $OUT/D.log ;;
  E) stage_E 2>&1 | tee -a $OUT/E.log ;;
  F) stage_F 2>&1 | tee -a $OUT/F.log ;;
  H) stage_H 2>&1 | tee -a $OUT/H.log ;;
  I) stage_I 2>&1 | tee -a $OUT/I.log ;;
  J) stage_J 2>&1 | tee -a $OUT/J.log ;;
  K) stage_K 2>&1 | tee -a $OUT/K.log ;;
  *) echo "usage: $0 check|status|A|C|D|E|F|H|I|J|K"; exit 2 ;;
esac
