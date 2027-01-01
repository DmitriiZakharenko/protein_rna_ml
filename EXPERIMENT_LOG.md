# Experiment Log

**Project**: Protein-RNA Binding Prediction
**Last updated**: 2026-11-26 (entries up to 2026-11-19)

This file is the canonical record of every training run. Each entry documents what
was run, what the results were, what failed, and what was learned. All Phase 2 results have been retrained with the double class-weighting bug fixed (2026-05-13).
Numbers in this log reflect clean checkpoints unless otherwise noted. Result files of the V4 runs (3 seeds) are in `results/multiseed/v4_concat_bi_v3a/`, and their numbers are recorded in `results/phase3b_summary.json`. Model weights are on the GPU VM only.

---

## Phase 1, Per-Dataset Validation

**Purpose**: Confirm each dataset has a learnable signal before merging.
**Split**: Protein-aware, seed=42, 75/11/14% train/val/test by protein count.
**Encoding**: RNA 4-mer (256 features) + Protein 3-mer (8000 features), normalized.
**Models**: Logistic Regression, Random Forest, XGBoost.

### P1-HTR-25907, HTR-SELEX PRJEB25907

| Model | Val AUROC | Val AUPRC |
|-------|-----------|-----------|
| XGBoost | **0.825** | **0.742** |
| LR | 0.771 | 0.639 |
| RF | 0.759 | 0.644 |
| XGBoost test-set | 0.796 | 0.693 |

**Status**: PASS ✅
**Flagged proteins**: PCBP1 (0.436), LARP6 (0.693), RBM6 (0.683), RBMS2 (0.656)

### P1-RBNS, RNA Bind-n-Seq

| Model | Val AUROC | Val AUPRC |
|-------|-----------|-----------|
| RF | **0.758** | **0.684** |
| LR | 0.746 | 0.636 |
| XGBoost (no early stop) | 0.661 | 0.522 |
| RF test-set | 0.632 | 0.507 |

**Status**: PASS ✅ (with caveats: RBNS test is lower than val due to length-distribution shift)
**Flagged proteins**: RBM4 (0.345), RBM4B (0.323), confirmed paralogs. XRCC6 (0.496), atypical RBP

**Issue discovered**: XGBoost `early_stopping_rounds` must be passed to constructor in v2.x, not to `fit()`.
Without this, XGBoost trained for all 300 rounds with diverging val loss. Bug corrected.

### P1-HTR-47428, HTR-SELEX PRJEB47428

| Model | Val AUROC | Val AUPRC |
|-------|-----------|-----------|
| LR | **0.817** | **0.736** |
| XGBoost | 0.629 | 0.454 |
| LR test-set | 0.590 | n/a |
| XGBoost test-set | 0.628 | 0.436 |

**Status**: PASS ✅ (only 4 test proteins, high variance, interpret with caution)

---

## Phase 2, Generalized Model

**Combined dataset**: 659,004 rows, 169 proteins, 3 SELEX/RBNS datasets + eCLIP (train-only).
**Split**: Global protein-aware, seed=42, ~75/11/14% by protein count.
**Test set**: 24 proteins (98,662 rows).

### EXP-V1, MLP on k-mer features

| Hyperparameter | Value |
|----------------|-------|
| Date | 2026-04 |
| Architecture | MLP [512, 256, 128], input=8262-d k-mer |
| LR | 1e-3 |
| Epochs | 60 (early stop patience=8) |

| Split | AUROC | AUPRC |
|-------|-------|-------|
| Val | 0.716 | 0.636 |
| Test | 0.674 | 0.544 |

**Result**: FAIL, Val AUROC peaked at epoch 1 then degraded monotonically.

**Status of the run**: the result file `results/generalized/v1_mlp_results.json` is dated 2026-04-27. It was produced before the sampler was removed from `scripts/05` (V1 is not in the list of scripts affected in the Known Bugs table). The rerun of V1 after the fix is pending.

**Root cause**: RNA k-mer frequency is length-dependent. RBNS sequences are 20 nt. HTR-SELEX
are 40 nt. A 4-mer count over 20 nt has a different magnitude and distribution than over
40 nt. StandardScaler cannot fix this because the issue is structural (different feature
spaces, not just different scales). The MLP sees cross-dataset examples with incompatible
representations as if they were comparable.

**Lesson**: Any model that uses positional-length-dependent features must address the
RBNS/HTR-SELEX RNA length mismatch explicitly. Global max pooling in CNNs resolves this.

---

### EXP-V2, Dual-branch CNN on one-hot sequences

| Hyperparameter | Value |
|----------------|-------|
| Date | 2026-05 (clean rerun 2026-05-13) |
| Architecture | RNA CNN [128,256,256] kernels [7,5,3] + Prot CNN [128,256,256] kernels [11,7,5] → MLP [256,64] |
| RNA max len | 60 nt |
| Protein max len | 300 aa |
| LR | 5e-4, cosine schedule |
| Batch size | 256 |
| Early stopping | Val AUPRC, patience=8 |
| Device | MPS (Apple Silicon) |
| pos_weight | n_neg / n_pos ≈ 2.0 (WeightedRandomSampler removed) |

| Split | AUROC | AUPRC |
|-------|-------|-------|
| Val | 0.746 | n/a |
| Test | **0.690** | **0.580** |
| Val→Test gap | −0.056 | n/a |

**Best epoch**: 13

**Per-protein test highlights** (24 proteins):
- Median AUROC: 0.714
- Best: ESRP1-construct3 (0.980), PUF60 (0.934), KHDRBS3 (0.901)
- Worst: UNK (0.448), ZC3H18 (0.554), RBM6 (0.537)

**Result**: PASS, current best model. Length-agnostic via global max pooling.
Fails on diffuse/low-complexity binders (UNK) and proteins with complex binding modes.

---

### EXP-V3, Frozen ESM-2 mean-pool + RNA CNN

| Hyperparameter | Value |
|----------------|-------|
| Date | 2026-05 |
| Architecture | ESM-2(1280-d mean-pool) → Linear(256) + GELU + RNA CNN [128,256,256] [7,5,3] → MLP [256,64] |
| ESM-2 model | esm2_t33_650M_UR50D (frozen, no fine-tuning) |
| LR | 5e-4 |
| Batch size | 512 |
| Rerun | 2026-05-13 (double class-weighting bug fixed) |

| Split | AUROC | AUPRC |
|-------|-------|-------|
| Val | 0.715 | 0.675 |
| Test | 0.634 | 0.547 |

**Best epoch**: 17/25

**Training dynamics**: Very noisy (val AUPRC oscillates ±0.05 per epoch). V2 smoothly
peaked at epoch 20. This instability is diagnostic of the ESM-2 projection layer
conflicting with the RNA branch's learned representations.

**Per-protein vs V2**:
- V3 better: UNK +0.245, HNRNPA0 +0.088, PUF60 +0.069, IGF2BP3 +0.095, TAF15 +0.060
- V3 worse: PRR3 −0.408, PUM2 −0.253, LARP7 −0.202, TRA2A −0.150, DAZAP1 −0.144

**Root cause**: Mean-pooling over all 300 residues dilutes the binding domain signal by
6-15×. Proteins with strong localized motifs (Pumilio domain, La-motif, RRM) lose their
discriminative signal. Proteins without clear sequence motifs benefit from the evolutionary
context in ESM-2.

**Result**: FAIL vs V2 (−0.069 AUROC on test). Key learning: V2 CNN and ESM-2 encode
complementary information. Simple replacement fails. Explicit combination is needed.

---

### EXP-V3b, V2 CNN + ESM-2 mean-pool auxiliary

| Hyperparameter | Value |
|----------------|-------|
| Date | 2026-05 |
| Architecture | RNA CNN(256) + Prot CNN(256) + ESM-2(1280→128) auxiliary → concat 640-d → MLP [256,64] |
| LR | 5e-4 |
| Batch size | 256 |
| Rerun | 2026-05-13 (double class-weighting bug fixed) |

| Split | AUROC | AUPRC |
|-------|-------|-------|
| Val | 0.770 | 0.704 |
| Test | 0.666 | 0.568 |

**Result**: FAIL vs V2 (−0.024 AUROC on test). ESM-2 mean-pool is actively harmful
even when the proven V2 CNN branches are present. This rules out architecture
(specifically concat vs replace) as the cause of V3's failure. The failure mode is
the mean-pool operation itself.

---

### EXP-V3c, ESM-2 residue Conv1D

| Hyperparameter | Value |
|----------------|-------|
| Date | 2026-05 |
| Architecture | RNA CNN [128,256,256] [7,5,3] + ESM-2 residue Linear(1280→64) → Conv1D [128,256] [7,5] → max pool(256) → MLP [256,64] |
| ESM-2 embeddings | Per-residue (L×1280), fp16, padded to prot_max=300 |
| LR | 3e-4 |
| Batch size | 128 (reduced for memory) |
| Training time | 149.4 min (MPS) |
| Rerun | 2026-05-13 (double class-weighting bug fixed) |

| Split | AUROC | AUPRC |
|-------|-------|-------|
| Val | 0.745 | 0.683 |
| Test | **0.685** | **0.595** |

**Best epoch**: 18

**Comparison**:
- Δ vs V2: AUROC −0.005, AUPRC +0.015 ← close to V2 but not better
- Δ vs V3b: AUROC +0.019, AUPRC +0.028 ← better than mean-pool variants

**Result**: FAIL vs V2. Residue Conv1D partially addresses the mean-pool dilution
problem (confirming the V3/V3b diagnosis) but does not recover full V2 performance.

**Interpretation**: 169 training proteins provide insufficient signal for the residue
projection layer (1280→64) to learn to suppress non-binding residues and amplify binding
domain residues. The model likely needs either (a) more proteins with diverse binding
modes, (b) supervision on which residues constitute the binding domain (auxiliary task),
or (c) fine-tuning ESM-2 instead of using frozen embeddings.

**Final verdict on frozen ESM-2 variants** (3 experiments, 2 months):
All three approaches (mean-pool, concat, residue CNN) fail to beat one-hot CNN.
The architectural hypothesis that "ESM-2 positional selectivity will recover V2
performance" was falsified by V3c. Do not run further frozen ESM-2 variants without
a fundamentally different design (fine-tuning, cross-attention, binding-domain supervision).

---

## Phase 3A, V2 CNN on `generalized_v3a`

**Date**: 2026-07-11  
**Dataset**: `data/generalized_v3a/`, 2,658,999 pairs, 494 proteins (SELEX + RBNS + RNAcompete Eukarya/RBPZoo + ucRBP 23)  
**Scripts**: `scripts/22a`, `scripts/22`, `scripts/06_train_generalized_v2.py`, `scripts/06_eval_generalized_v2_test.py`  
**Checkpoint**: `models/saved/generalized_v2/best_model.pt` (epoch 24, early stop on val AUPRC)  
**Hardware**: VM CPU, `prot_max=700`, batch 512, ~11 h/epoch

| Split | AUROC | AUPRC |
|-------|-------|-------|
| Val | 0.818 | 0.693 |
| Test | **0.813** | **0.713** |
| Per-protein median test AUROC | **0.817** | (55 test proteins) |

**Status**: PASS vs Phase 3A targets (test AUROC ≥ 0.70). Single seed only.

### External validation (same checkpoint)

| Benchmark | n | AUROC | AUPRC | Notes |
|-----------|---|-------|-------|-------|
| Curated literature | 159 | 0.763 | 0.915 | pos rate 72%. Baseline AUPRC 0.717 |
| Expanded + generated negs | 540 | 0.688 | 0.488 | pos rate 21%. Baseline AUPRC 0.211. Diagnostic |

Built expanded set with `scripts/31_build_external_benchmark.py` (shuffle + cross-pair decoys).

**Figures**: `python scripts/32_visualize_phase3a_results.py` →
`figures/phase3a_v2_scale_comparison.png`, `phase3a_per_protein_auroc.png`,
`phase2_model_comparison.png` (refreshed with v3a row),
`external_eval_comparison.png`, `external_score_distributions.png`.

**Summary JSON**: `results/phase3a_summary.json`

### Not run on the v3a checkpoint

- Multi-seed V2 (`scripts/18`) on v3a: not run. V4 was run with 3 seeds (2026-08-30).
- RNAcompete zero-shot (`scripts/archive/20_evaluate_benchmark.py`): not valid for v3a, because the Eukarya and RBPZoo panels are part of its training data.

---

## Known Bugs Discovered During Phase 2

| Bug | Discovery | Scripts affected | Fix date |
|-----|-----------|-----------------|----------|
| Double class-weighting (WeightedRandomSampler + pos_weight) | 2026-05 audit | 06, 08, 09, 10 | 2026-05-13 |
| Per-protein "dataset" column always "unknown" | 2026-05 audit | 06 | 2026-05-13 |
| Broken script reference in run_pipeline.sh | 2026-05 audit | `scripts/archive/run_pipeline.sh` | 2026-05-13 |
| Missing transformers/sentencepiece/openpyxl in requirements.txt | 2026-05 audit | requirements.txt | 2026-05-13 |
| XGBoost early_stopping_rounds in constructor vs fit() | 2026-04 | 02_train_validation_model.py | 2026-04 |

---

## Experiment status table (2026-11-26)

| ID | Name | Purpose | Status | Result |
|----|------|---------|--------|--------|
| EXP-V2-CLEAN | V2 retrain with corrected weighting | Anchor baseline | **Done** | Test AUROC 0.690, AUPRC 0.580 |
| EXP-RNACOMPETE-V2 | RNAcompete zero-shot on V2 (Phase 2 checkpoint) | Generalization test | **Done** | Median AUROC 0.549 |
| EXP-PHASE3A | V2 on SELEX + RNAcompete data | Scale training | **Done** | Test AUROC 0.813 on v3a |
| EXP-EXT-31 | Literature benchmark + generated negatives | External diagnostic | **Done** | Curated 0.763, expanded 0.688 |
| EXP-V4-BILINEAR | V4 bilinear interaction (`scripts/21`) | Pairwise interaction layer | **Done** | 0.829 +- 0.009 (3 seeds), see 2026-08-30 |
| EXP-V2-MULTISEED-V3A | V2 x 5 seeds on v3a | Variance | Not run | n/a |
| EXP-RNACOMPETE-V3A | RNAcompete zero-shot on v3a checkpoint | Generalization test | Not valid | Panels are in v3a training |

----|------|---------|--------|--------|
| EXP-V2-CLEAN | V2 retrain with corrected weighting | Clean anchor baseline | **Done** | Test AUROC 0.690, AUPRC 0.580 |
| EXP-RNACOMPETE-V2 | RNAcompete zero-shot on V2 | Generalization test | **Done** | Median AUROC 0.549 |
| EXP-PHASE3A | V2 on SELEX+RNAcompete data | Scale training | **Done** | Test AUROC 0.813 on v3a |
| EXP-EXT-31 | Literature benchmark + generated negs | External diagnostic | **Done** | Curated 0.763. Expanded 0.688 |
| EXP-V2-MULTISEED-V3A | V2 ×5 seeds on v3a | Quantify variance | **Next** | n/a |
| EXP-RNACOMPETE-V3A | RNAcompete zero-shot on v3a ckpt | Generalization test | Next | n/a |
| EXP-V4-BILINEAR | V4 bilinear interaction | Pairwise interaction layer | Scripted | `scripts/21` ready |

---

## Infrastructure Update, Reproducibility & Multi-seed Runner (2026-05-28)

**Scripts updated**: `scripts/06_train_generalized_v2.py`, `scripts/18_run_multiseed.py`

### Changes

| Component | Change |
|-----------|--------|
| `06_train_generalized_v2.py` | Added `--seed` (seeds random/numpy/torch + DataLoader Generator) |
| `06_train_generalized_v2.py` | Added `--dry_run` (single batch pass, no disk writes) |
| `06_train_generalized_v2.py` | `num_workers=0` default on macOS (prevents multiprocessing freeze) |
| `18_run_multiseed.py` | Auto-injects `--model_dir seed_N/checkpoints` + `--out_dir seed_N/` per seed |
| `18_run_multiseed.py` | `--live` flag streams epoch logs to terminal while still writing `train.log` |
| `18_run_multiseed.py` | Sets `PYTHONUNBUFFERED=1` in child process environment |

### Multi-seed status

Only `results/multiseed/v2_cnn/seed_0/checkpoints/best_model.pt` exists for V2 on `generalized_v2` (seeds 1-4 not run). The V4 multi-seed run on v3a (seeds 42, 0, 1) is described in the 2026-08-30 entry. Runner command (V2 on `generalized_v2`, not run beyond seed 0):

```bash
python scripts/18_run_multiseed.py \
    --script scripts/06_train_generalized_v2.py \
    --seeds 1 2 3 4 \
    --output_dir results/multiseed/v2_cnn \
    --extra_args "--data_dir data/generalized_v2 --epochs 60" \
    --live
```

---

## RNAcompete Zero-Shot Benchmark, V2 CNN (Clean Checkpoint)

**Date**: 2026-05-13  
**Script**: `scripts/archive/20_evaluate_benchmark.py` (historical)  
**Checkpoint**: `models/saved/generalized_v2/best_model.pt` (clean, bug fixed)  
**Benchmark**: `data/benchmarks/rnacompete/rnacompete_all.tsv` (2M rows subsampled from 13.9M)

### Results

| Metric | Value | Interpretation |
|---|---|---|
| Overall AUROC | **0.571** | Marginally above random (0.5) |
| Overall AUPRC | **0.391** | vs random baseline 0.316 |
| Per-protein median AUROC (all 742) | **0.551** | Near-random |
| Per-protein median, seen in training (27) | **0.629** | Slight memorization benefit |
| Per-protein median, truly unseen (715) | **0.549** | Near-random zero-shot |
| % proteins with AUROC > 0.7 | 17.3% | |
| % proteins with AUROC > 0.5 | 61.9% | |

### Top / Bottom Proteins

**Best** (AUROC > 0.90): TAF15 (0.982), EWSR1 (0.961), RBFOX2 (0.949), ZRANB2 (0.934), ESRP1 (0.916)  
Of these, EWSR1, RBFOX2, ZRANB2, ESRP1 are in the training set, partial memorization.

**Worst** (AUROC < 0.26): ETF1 (0.215), RNF31 (0.215), NUDT6 (0.228), DCN (0.241)  
These are likely non-canonical RBPs (many from ucRBP) with binding specificity
the model has never seen evidence of.

### Per-Organism (selected, after name normalization fix)

| Organism | AUROC | n |
|---|---|---|
| Saccharomyces cerevisiae | 0.830 | 2,277 |
| Puccinia graminis | 0.811 | 5,995 |
| Monodelphis domestica | 0.807 | 10,295 |
| Arabidopsis thaliana | 0.674 | 13,283 |
| Homo sapiens (RBPZoo/Eukarya) | 0.671 | 42,055 |
| Homo sapiens (ucRBP, 613 RBPs) | 0.554 | 1,452,731 |
| Leishmania major | 0.534 | 54,639 |

Human ucRBP (0.554 on 1.45M pairs, 613 proteins) is the most important number:
the model barely generalizes to unseen human RBPs from the same in vitro assay.

### Data Quality Issues Found

- Organism name normalization bug: ucRBP uses underscores (`Homo_sapiens`),
  other sub-datasets use spaces. Fixed in `17_prepare_rnacompete_benchmark.py`.
  Benchmark must be re-generated to get clean per-organism numbers.

### Interpretation

This is a **true zero-shot generalization failure**. The model trained on 169 proteins
from HTR-SELEX + RBNS cannot generalize to 715 unseen proteins across 26 organisms.
The 0.08 gap between seen (0.629) and unseen (0.549) median AUROC shows limited
memorization and limited generalization, the worst possible combination.

This result is from the clean V2 checkpoint with ~170 training proteins.
It establishes the **current baseline** for zero-shot generalization.
The bottleneck is not the model architecture or the bug, it is the number
and diversity of training proteins. Phase 3A (adding RNAcompete to training) is
the highest-leverage next step.

### Action Items

See STRATEGY.md §Next Steps for the full prioritized plan.

---

## 2026-06-16, RNAcompete intensity spectrum samples (scripts 27-28, archived in `scripts/archive/`)

**Request**: 100 probes per protein, evenly sampled across log-intensity percentiles at modal
probe length. Top 3 RBPs by mean positive intensity. Test protein length vs intensity correlation.

**Ran on**: RNAcompete Eukarya (`ml_dataset_eukarya_clean.tsv.gz`, 200 RBPs) and RBPZoo
(`ml_dataset_rbpzoo_clean.tsv.gz`, 174 RBPs).

| Panel | Top 3 sampled | Modal length | Length vs intensity (Pearson) |
|---|---|---|---|
| Eukarya | ARET, SF2, BRU-3 | 38 nt | r = −0.050, p = 0.49 |
| RBPZoo | LmjF.24.1570, RBFOX2, LmjF.34.4560 | 38 nt | r = −0.036, p = 0.63 |

**Outputs**:
- `results/rnacompete_intensity_spectrum/{dataset}/spectrum_samples_{dataset}.tsv`
- `figures/rnacompete_length_vs_intensity.png`, `figures/rnacompete_intensity_spectrum.png`

**Conclusion**: no evidence that longer RBPs yield higher mean positive RNAcompete intensity.
Spectrum TSVs: `results/rnacompete_intensity_spectrum/*/spectrum_samples_*.tsv`.

---

## 2026-08-30, Phase 3B: V4 bilinear on generalized_v3a (GPU P100)

**Script**: `scripts/21_train_generalized_v4_interaction.py`  
**Config**: `concat_bi`, `--use_source_emb`, `prot_max=700`, `batch_size=512`, seed=42  
**Checkpoint**: `models/saved/generalized_v4_phase3a/best_model.pt` (epoch 32, early stop 42)

| Split | V2 v3a | V4 concat_bi | Δ |
|-------|--------|--------------|---|
| Test AUROC | 0.813 | **0.829** | +0.016 |
| Test AUPRC | 0.713 | **0.735** | +0.022 |
| Per-protein median test AUROC | 0.817 | **0.851** | +0.034 |

**External (literature, long RNA, sliding window max)**, `scripts/11` / `scripts/21b`:

| Subset | V2 AUROC | V4 AUROC | V2 AUPRC | V4 AUPRC |
|--------|----------|----------|----------|----------|
| Curated (159) | 0.763 | 0.737 | 0.915 | 0.890 |
| Expanded (540) | 0.688 | 0.666 | 0.488 | 0.341 |

**Learned**: Bilinear + source embedding improves held-out **in vitro** test but does **not**
improve (slightly hurts) OOD literature external. Likely factors: assay-specific source_emb
(zero vector at external inference), bilinear overfit to SELEX/RNAcompete pairing patterns.

**Summary JSON**: `results/phase3b_summary.json`  
**Next**: multi-seed V4 (`scripts/18`). Cross-protocol (`scripts/33-36`). Optional V4 w/o source_emb.

### P3B-V4-MULTISEED, 3 seeds on generalized_v3a

**Script**: `scripts/18_run_multiseed.py` → `scripts/21_train_generalized_v4_interaction.py`  
**Seeds**: 42, 0, 1, all succeeded  
**Output**: `results/multiseed/v4_concat_bi_v3a/summary.json`

| Metric | mean ± std | min | max |
|--------|------------|-----|-----|
| Test AUROC | **0.829 ± 0.009** | 0.819 | 0.837 |
| Test AUPRC | **0.732 ± 0.011** | 0.720 | 0.741 |
| Per-protein median AUROC | 0.854 ± 0.004 | 0.851 | 0.858 |

Best test seed: **0** (AUROC 0.837). Variance is modest. V4 gain over V2 (0.813) is stable across seeds.

---

## 2026-09-01, Phase 3B: Cross-protocol in-vitro (scripts 33-36)

**VM**: gpu-vm (`/vol/space/protein_rna_ml`)  
**Config**: `configs/cross_protocol_invitro.yaml`, HTR-SELEX, RBNS, RNAcompete Eukarya/RBPZoo (no eCLIP)  
**Model**: k=4 logistic regression, representative native exact match (roster from script 33)

**Roster**: 84 proteins (≥2 protocols), 82.1% domain-annotated (Table S1)

### Within-protocol (matched proteins, honest train/val/test)

| Protocol | Proteins evaluated | Median AUROC |
|----------|-------------------|--------------|
| HTR-SELEX | 54 | 0.950 |
| RBNS | 60 | 0.993 |
| RNAcompete Eukarya | 58 | 0.992 |
| RNAcompete RBPZoo | 24 | 0.985 |

**Mean within AUROC**: 0.974 (196 protein×protocol rows)

### Cross-protocol transfer (train A → test B, same protein)

| Direction | Median AUROC | n |
|-----------|--------------|---|
| htr_selex → rbns | 0.804 | 33 |
| htr_selex → rnacompete_eukarya | 0.783 | 34 |
| htr_selex → rnacompete_rbpzoo | 0.734 | 12 |
| rbns → htr_selex | **0.703** | 33 |
| rbns → rnacompete_eukarya | 0.766 | 38 |
| rbns → rnacompete_rbpzoo | 0.771 | 14 |
| rnacompete_eukarya → htr_selex | 0.832 | 34 |
| rnacompete_eukarya → rbns | 0.936 | 38 |
| rnacompete_eukarya → rnacompete_rbpzoo | 0.953 | 11 |
| rnacompete_rbpzoo → htr_selex | 0.872 | 12 |
| rnacompete_rbpzoo → rbns | **0.961** | 14 |
| rnacompete_rbpzoo → rnacompete_eukarya | **0.987** | 11 |

**Mean transfer AUROC**: 0.791 (284 rows). **24/284** below 0.55.  
RNA sequence overlap ≈ 0 for SELEX/RBNS/RNAcompete cross-pairs. ~23% for Eukarya↔RBPZoo.

### Motif concordance (script 35, top/bottom 7-mers from script 24)

- 142 protein×protocol pairs. Median Jaccard (exact 7-mer) = 0.0. Core-5-mer > 0 in 66/142 pairs
- Transfer works without shared top k-mers across assays

**Outputs**: `results/cross_protocol_invitro/`. Figures `figures/cross_protocol_*.png`  
**Summary**: `results/phase3b_summary.json` → `cross_protocol_invitro`

---

## 2026-09-04, Phase 3B: Domain-conditioned V2 (script 38)

**VM**: gpu-vm  
**Data**: `generalized_v3a`, `known_domains_only` (465 variants. CCCH/KH/RRM/multi)  
**Model**: V2 RNABindingCNN + optional `domain_class` embedding in head  
**Seed**: 42, `prot_max=700`

| Mode | Test AUROC | Test AUPRC | pp-median | best_epoch |
|------|------------|------------|-----------|------------|
| baseline | 0.8470 | 0.7473 | 0.8594 | 17 |
| domain_conditioned | 0.8418 | 0.7447 | 0.8468 | 17 |
| domain_shuffle | **0.8549** | **0.7528** | **0.8851** | 13 |

Per-protein median by domain: CCCH and multi improve under shuffle. KH best under conditioned. RRM best under shuffle.

**Conclusion**: Coarse Table S1 `domain_class` is not a useful inductive bias for V2 on protein-disjoint v3a. Shuffle beating baseline indicates extra head parameters, not biological domain information. Phase 3B domain track closed as null.

**Outputs**: `results/domain_aware/v2_domain_cond/{mode}/v2_domain_results.json`  
**Summary**: `results/phase3b_summary.json` → `domain_aware_v2`


---

## 2026-10-28, Skipper eCLIP audit and in vitro interaction probe (scripts 41-53)

**VM**: gpu-vm. **Data**: Skipper eCLIP `fixlen_151` rebuilt with real protein sequences
(earlier local TSVs carried `protein_sequence == "ok"`, build scripts now abort on that).
Evaluation: `scripts/51_eclip_eval_suite.py` (protein-bootstrap CIs, GC-matched subset with caliper,
protein-shuffle control).

### Composition baselines (no protein input), test AUROC

| Split | GC | RNA k-mer LR (k≤4) | k-mer LR, GC-matched |
|---|---|---|---|
| `protein_disjoint` / `protein_and_rna` (genomic negatives) | 0.745 | 0.808 | 0.680 |
| `cross_protein_neg` (other proteins' positives) | 0.544 | 0.435 | 0.441 |

Per-protein k-mer LR with grouped CV (seen proteins, script 52): median 0.833 on genomic negatives,
**0.737** on `cross_protein_neg` → protein-specific RNA signal exists when the protein is known.

### Models on eCLIP (GC-matched AUROC unless stated. `prot_dep` = AUROC drop with shuffled proteins)

| Model | `protein_and_rna` | `cross_protein_neg` |
|---|---|---|
| V2 trained on eCLIP | full 0.858, GC-matched 0.772, prot_dep 0.003 | test 0.485 (loss stuck at ln 2) |
| V2 fine-tuned from v3a | full 0.834, GC-matched 0.711, prot_dep 0.013 | full 0.557, GC-matched 0.527, per-protein median 0.50 |
| V2 v3a zero-shot | 0.56-0.60 (full 0.70-0.72) | 0.528 (CI includes 0.5) |
| V4 v3a zero-shot | 0.52-0.54 (full 0.59-0.64) | 0.50-0.51 |

`cross_protein_neg` diagnostics (V2 same proteins in train/test 0.498. V2 lr 1e-4 0.502. V4 bilinear 0.484)
all failed. Conclusion: with composition-neutral negatives no tested model extracts protein-specific eCLIP
signal. The in vivo benchmark with genomic negatives measures "peak-likeness" (RNA-only 0.81).

### In vitro interaction probe (script 53, v3a test, ~55 proteins, ~80k pairs)

Negatives = the same RNA paired with another test protein of the same assay source (RNA marginals identical.
GC and k-mer LR give 0.500).

| Model | AUROC [95% CI, protein bootstrap] | prot_dep | pp-median |
|---|---|---|---|
| V2 (v3a) | 0.704 [0.66, 0.75] | 0.20 | 0.715 |
| V4 concat_bi (v3a) | 0.763 [0.71, 0.81] | 0.26 | 0.741 |

In the standard v3a test, shuffling proteins drops AUROC by 0.21 (V2) / 0.29 (V4).
**In vitro models learn protein×RNA interaction for unseen proteins. ECLIP transfer does not appear.**
Caveats: single seed, one 60k sample, name-level (not MMseqs) protein novelty on eCLIP.

### Decisions
- eCLIP track closed as an audit/negative-transfer result. Headline benchmark becomes the cross-protein-negative probe.
- Multi-seed probe done (see above): V4 > V2 confirmed.
- MMseqs2 audit done (see below): probe signal is homology-driven.
- Next (planned at the time): cluster-based test split (the threshold used in `scripts/58` is 40% identity at 50% coverage, see 2026-10-29), Phase 3C (affinity).

### Multi-seed in vitro probe (3 seeds each, 2026-10-29)

`scripts/54_aggregate_probe.py` on `results/overnight/probe_final` (same probe set. V2 seeds 42/0/1, V4 seeds 42/0/1).

| Model | AUROC | AUPRC | pp-median AUROC | prot_dep |
|---|---|---|---|---|
| V2 (3 seeds) | 0.686 ± 0.015 | 0.684 ± 0.010 | 0.696 ± 0.019 | 0.184 ± 0.016 |
| V4 concat_bi (3 seeds) | 0.754 ± 0.001 | 0.750 ± 0.001 | 0.759 ± 0.003 | 0.251 ± 0.002 |

Paired V4 − V2 AUROC per seed [0, 1, 42]: +0.061, +0.085, +0.058 (mean +0.068). V4 wins in every seed and is far
more stable. On the standard v3a test the V2/V4 gap is only ~0.016, so the bilinear layer helps specifically in
learning protein×RNA interaction. Caveat: n=3 seeds, one probe sample, no MMseqs audit yet.

### MMseqs2 homology audit of the probe (script 55, 2026-10-29)

Best local identity of each v3a test protein (55) to any v3a train protein (393): no hit 6, 30-50% 15, 50-70% 14,
70-90% 13, ≥90% 7 (median 0.60. 62% ≥50%). Several test proteins are identical to train ones (e.g. ESRP1-construct3 vs
ESRP1, IGF2BP1, MEX3D-construct3), so the name-level split leaks. eCLIP `protein_and_rna` test (24 proteins): no hit 16,
≥90% 5.

Probe AUROC by identity bin (mean of 3 seeds, `__full`):

| Bin (proteins) | V2 | V4 |
|---|---|---|
| no hit (6) | 0.475 | 0.525 |
| 30-50% (15) | 0.613 | 0.699 |
| 50-70% (14) | 0.667 | 0.695 |
| 70-90% (13) | 0.789 | 0.884 |
| ≥90% (7) | 0.850 | 0.874 |
| <50% (21) | 0.561 | 0.639 |
| all (55) | 0.686 | 0.758 |

AUROC rises monotonically with identity. On proteins with no detectable homolog both models are at chance
(V2 0.48, V4 0.52). Partial transfer exists at 30-50% (V4 0.70 vs V2 0.61, V4 > V2 in every bin except noise at ≥90%).
**Conclusion:** the "unseen protein" claim must be restated as homology-based transfer. Headline AUROC 0.75 is inflated
by close homologs. Caveats: only 6 no-hit proteins, no per-bin CI yet. Next: cluster-based split at ≤30% identity.


### Domain annotation coverage for the v3a test proteins (2026-10-29, in progress)

- Curated labels (`data/domains/protein_domains.tsv`, 84 proteins) match only 15 of 55 probe test proteins by name. The
  Skipper InterPro manifest (`encode_eclip_rbp_id_best_acc_seq.added_domain_annot.tsv`, 185 human eCLIP RBPs) adds 5 more
  (20/55 total). Most uncovered test proteins are non-human orthologs (CBG*, LmjF*, Tb_*, Smp_*, PK*).
- A regex heuristic (RNP1/RNP2, KH, CCCH) was tried and rejected: RRM recall 0.4-0.75 with 10-20% false positives against
  curated labels. Domain families are therefore assigned with Pfam-A + `hmmscan` (script 56). Pfam is downloaded to
  `data/external/pfam/` (git-ignored).
- Skipper Figshare enrichment/HOMER data (scripts 46-49, of which 46 and 48 are in `scripts/archive/`): CLIPper signal vs HOMER motif PWM has Spearman median 0.03-0.04
  (only 2.5% of experiments > 0.3), so enrichment is not a clean specificity target. Kept as a secondary in vivo
  within-protein ranking test after k-mer/PWM baselines.

### Pfam family labels for v3a proteins (script 56, 2026-10-29)

`hmmscan` against Pfam-A (`-E 1e-3 --domE 1e-3`: the filter is the sequence E-value and the conditional E-value of each domain, while the stored column `domain_ievalue` is the independent i-Evalue. Sensitivity on the 175 RBPZoo constructs: `docs/METHODS.md` section 10. Not computed for the 448-protein table) on all 448 v3a proteins mapped to RNA-binding families. Agreement with curated
`domain_class` on train proteins: RRM 51/56, KH 9/11, CCCH 3/3, CSD 2/2, PUF 1/1 (misses go to `other`. None are
mislabelled across families). Probe test set (55 proteins): RRM 33, KH 5, multi 5, CCCH 2, CSD 1, La 1, PUF 1, CCHC 1,
other 6. Train (393): RRM 279, other 45, KH 37, CCCH 17, multi 9. The test set is RRM-dominated, so non-RRM families have
very few proteins (n ≤ 5) and per-family AUROCs are indicative only.
Outputs: `results/homology_audit/v3a_pfam_hits.tsv`, `v3a_pfam_family.tsv`, `v3a_test_domain_family.tsv`.

### Probe AUROC by Pfam family (3 seeds, `__full`, 2026-10-29)

| Family (proteins) | V2 | V4 |
|---|---|---|
| RRM (33) | 0.761 | 0.815 |
| KH (5) | 0.731 | 0.813 |
| CSD (1) | 0.754 | 0.838 |
| PUF (1) | 0.778 | 0.842 |
| multi (5) | 0.601 | 0.668 |
| other (6) | 0.482 | 0.536 |
| CCCH (2) | 0.366 | 0.343 |
| CCHC (1) | 0.446 | 0.501 |
| La (1) | 0.638 | 0.546 |
| all (55) | 0.686 | 0.754 |

Families well represented in training (RRM 279 train proteins, KH 37) transfer (V4 0.81). Families with few training
proteins or without a recognised RNA-binding Pfam domain (other, CCCH, CCHC, La) are at or below chance (CCCH < 0.5 with
V2 0.37 and V4 0.34, n = 2 proteins, i.e. anti-predictive, possibly a protein-specific artefact). Confound: every
no-hit protein (6) falls in other/La/CCHC, and no RRM protein is a no-hit (RRM identity bins 30-50%: 9, 50-70%: 11,
70-90%: 8, ≥90%: 5), so "sequence novelty" and "family unseen" are largely the same axis in this test set.
Per-family n is small (non-RRM ≤ 5 proteins). Next: RRM-only by identity bin (script 56 now prints it).

### RRM-only probe AUROC by identity bin (3 seeds, 2026-10-29)

| Bin (RRM proteins) | V2 | V4 |
|---|---|---|
| 30-50% (9) | 0.669 | 0.753 |
| 50-70% (11) | 0.670 | 0.714 |
| 70-90% (8) | 0.848 | 0.905 |
| ≥90% (5) | 0.896 | 0.921 |

Within the best-represented family, identity still matters (≥70% identity: 0.85-0.92. 30-70%: 0.67-0.75), but
remote RRM homologs (30-50%) still transfer (V4 0.75, V2 0.67). Family representation and sequence similarity are both
drivers. No RRM test protein lacks a homolog, so true novelty within RRM cannot be tested with this set.

### Family inventory of candidate extra sources (script 57, 2026-10-29)

Pfam families and MMseqs2 novelty (identity to v3a train < 30%) for protein sequences in `data/sanitized/new_assays`
(unique sequences: PRBAB 133, ProNAB 171, Hughes in vivo 8. HuRPA is proteome-wide gene pairs, UTexas aptamers have no
protein, both skipped).

| Family | PRBAB (novel <30%) | ProNAB (novel) |
|---|---|---|
| RRM | 29 (2) | 32 (2) |
| KH | 6 (1) | 7 (1) |
| PUF | 7 (3) | 9 (4) |
| dsRBD | 6 (6) | 7 (6) |
| DEAD | 3 (3) | 4 (3) |
| PAZ | 4 (4) | 4 (4) |
| YTH | 1 (1) | 4 (4) |
| CCCH / CCHC / C2H2 | 2 / 4 / 2 | 2 / 4 / 2 |
| other (no RBD Pfam) | 70 (65) | 93 (86) |

The two structure-derived sets (one Kd per complex, heavily overlapping) add only a handful of proteins per family. DsRBD,
DEAD, PAZ, YTH are absent from v3a train and would be new families, but with 3-6 proteins each. Most "other" entries are
short peptides/non-RBD constructs. Conclusion: the public sources already on disk do not fix the family imbalance
(v3a train: RRM 279, KH 37, CCCH 17). They are usable as small eval-only families (dsRBD, DEAD, PAZ, YTH) rather than as
training data. Output: `results/homology_audit/new_assays_family_inventory.tsv`.

### v3b cluster split (script 58, 2026-10-29)

Protein clusters from an all-vs-all MMseqs2 search with single linkage: link if identity >= 40% at >= 50% coverage, or
identity >= 70% at >= 10% coverage (close paralogs sharing a short domain, e.g. PABP). Attempts: greedy `easy-cluster`
(30%/50% cov) left PABPC1/pabpc4 (94% identity over 40% of the sequence) and CELF1/CELF1-construct2 on different sides.
single linkage at 30% identity chains all RRM proteins into one cluster of 400+ proteins, so 40% is the strictest usable
threshold. Result: 160 clusters (largest 220, RRM, kept in train), stratified by Pfam family, seed 42:
train 375 proteins / 2.06M rows, val 55 / 0.28M, test 64 / 0.32M (RRM 43, KH 8, CCCH 3, other 10).

Leakage check of the built test set (script 55 vs v3b train):

| Best identity to train | v3a test (55) | v3b test (64) |
|---|---|---|
| no hit / <30% | 6 / 0 | 6 / 3 |
| 30-50% | 15 | 53 |
| 50-70% | 14 | 2 |
| 70-90% | 13 | 0 |
| ≥90% | 7 | 0 |

Share with identity ≥50%: 62% → 3% (the two remaining hits cover only 7-14% of the query). Domain-level similarity at
30-50% remains for most test proteins and is unavoidable inside RRM. v3b = same pairs as v3a, re-split by protein. Map in
`results/v3b/protein_split_map.tsv`, dataset written by `scripts/58 build` to `data/generalized_v3b/` (git-ignored).
Next: train V2/V4 (3 seeds) on v3b, standard test + cross-protein probe.


### Nearest-protein baseline on v3a (script 59, 2026-10-29)

For each training protein an RNA-only model (k-mer LR, or naive-Bayes 4-mer log-odds = PWM) is fitted on its own pairs.
a test pair is scored by the models of the most similar training proteins (MMseqs2 identity weights). No protein signal
other than sequence similarity. Protein-bootstrap 95% CI in brackets. Neural numbers are 3-seed means.

| Scorer | v3a standard test | v3a cross-protein probe | probe pp-median |
|---|---|---|---|
| RNA prior (mean over all train proteins) | 0.606 | 0.500 | 0.547 |
| nearest protein, k-mer LR (nn1) | 0.779 [0.72, 0.83] | 0.724 [0.66, 0.77] | 0.831 |
| top-3 neighbours, k-mer LR (nn3) | 0.788 [0.74, 0.83] | **0.746 [0.70, 0.79]** | 0.831 |
| top-5 neighbours, k-mer LR (nn5) | 0.791 [0.74, 0.84] | 0.740 [0.69, 0.80] | 0.817 |
| nearest protein, PWM (nn1) | 0.772 | 0.714 | 0.820 |
| V2 (3 seeds) | ~0.81 | 0.686 ± 0.015 | 0.696 |
| V4 concat_bi (3 seeds) | ~0.83 | 0.754 ± 0.001 | 0.759 |

By identity bin (v3a probe, nn1 k-mer LR vs V4 from script 55): <30% (incl. no hit) 0.45 vs 0.53. 30-50% 0.71 vs 0.70.
50-70% 0.76 vs 0.70. 70-90% 0.84 vs 0.88. ≥90% 0.85 vs 0.87 (kNN column corrected: an earlier draft of script 59 shifted
the bin labels by one).
**A homology-only baseline with no protein model matches V4 and beats V2 on the
cross-protein probe, and has a much higher per-protein median AUROC (0.83 vs 0.76).** The neural models therefore have
not yet been shown to learn anything beyond homology transfer. Caveat: bin definitions differ slightly (script 59 uses
the best-bits hit, script 55 the best identity), pooled-AUROC CIs overlap. V3b results follow.

### Nearest-protein baseline on v3b (script 59, 2026-10-29)

| Scorer | v3b standard test (64 proteins) | v3b cross-protein probe (63 proteins) | probe pp-median |
|---|---|---|---|
| RNA prior (mean over train proteins) | 0.591 | 0.500 | 0.493 |
| nearest protein, k-mer LR (nn1) | **0.676 [0.61, 0.74]** | **0.627 [0.57, 0.68]** | 0.703 |
| top-3 / top-5, k-mer LR | 0.644 / 0.636 | 0.607 / 0.592 | 0.666 / 0.652 |
| nearest protein, PWM (nn1) | 0.675 | 0.625 | 0.706 |

On the cluster split (most test proteins are 30-50% identical to their nearest training protein, 24 below 30%) the
homology-only baseline drops from 0.79/0.75 (v3a) to 0.68/0.63. These are the numbers the V2/V4 models trained on v3b
must beat (pipeline `scripts/run_v3b_overnight.sh`). The bin columns printed by the first run were mislabelled (shifted
by one). The script was fixed and v3a/v3b were re-run.

### Literature comparison notes (2026-10-29. From the README reference table and the PaRPI full text, PMC12485180)

- Classical RPI predictors (RPISeq, RPI-Pred, IPMiner, RPI-SAN, RPITER, RPI-SE, NPI-GNN, Graph-RPI, SeqMG-RPI, BioLLMNet)
  solve molecule-level lncRNA/ncRNA-protein pairing on small benchmarks (RPI369/488/1807/2241, NPInter) with random or
  network-derived negatives under random-pair CV. Reported AUC 0.92-0.99 are not comparable to our binding-specificity task.
  The only hard-split numbers (unknown RNA and protein, ZHMolGraph 2025 comparison): ZHMolGraph 0.798, RPITER 0.727,
  IPMiner 0.664, NPI-GNN ~0.51 AUROC. None of them reports homology-stratified results or an RNA-only / nearest-protein
  baseline.
- PaRPI (Commun. Biol. 2025. Closest to our setting): 261 eCLIP/CLIP datasets (172 RBPs), ESM-2 protein embeddings +
  BERT/icSHAPE/RNAplfold RNA graph + cross-attention. Negatives are random transcriptome windows (1:2), exactly the
  genomic-background type we showed to be composition-solvable (RNA-only k-mer LR 0.81 on Skipper eCLIP). No RNA-only
  baseline is reported. Headline median AUC 0.90 on a within-protein, 80%-RNA-identity-filtered split. "Unseen RBPs" =
  4 proteins (<30% identity), positives only, accuracy 0.67 (not an AUC). Homology is assessed only in 3 similarity bins.
  Median baselines compared: HDRNet, PrismNet, DeepBind, GraphProt, iDeep.
- Our distinguishing elements: composition-neutral cross-protein negatives, identity/family-stratified and cluster-split
  evaluation, nearest-protein and RNA-only baselines in every bin, and an in vivo vs in vitro transfer test.
- Missing comparisons to add on the probe/v3b: RPISeq-style (k-mer composition + RF), frozen RNA-FM/ESM-2 embeddings +
  MLP (ZHMolGraph/BioLLMNet-style).

### Shortcut audit of the classic RPI benchmarks (script 60, 2026-10-29)

RPISeq-style Random Forest (RNA 4-mer + protein 3-mer in a 7-class alphabet) on the benchmark files in
`data/external/rpi_ggcn`, plus single-molecule controls (AUROC. Unique protein-RNA pairs after de-duplication):

| Dataset (pairs / proteins / RNAs) | Folds | RNA only | Protein only | Both | Per-protein label prior |
|---|---|---|---|---|---|
| RPI369 (447 / 280 / 229) | random 5-fold | 0.854 | **0.964** | 0.974 | 0.937 |
| | protein-disjoint | 0.857 | 0.909 | 0.932 | 0.820 |
| | RNA-disjoint | 0.585 | 0.949 | 0.948 | 0.846 |
| RPI488 (486 / 247 / 25) | random 5-fold | **0.909** | 0.422 | 0.906 | 0.503 |
| | protein-disjoint | 0.902 | 0.580 | 0.904 | 0.902 |
| RPI1446 (2684 / 635 / 99) | random 5-fold | 0.794 | 0.609 | 0.922 | 0.594 |
| | protein-disjoint | 0.794 | 0.507 | 0.844 | 0.792 |
| RPI2241 (2884 / 923 / 416) | random 5-fold | 0.831 | 0.594 | 0.874 | 0.595 |
| | protein-disjoint | 0.832 | 0.556 | 0.847 | 0.820 |
| | RNA-disjoint | 0.753 | 0.599 | 0.830 | 0.568 |

In these benchmarks a single molecule explains most of the signal: protein-only 0.96 vs both 0.97 (RPI369), RNA-only 0.91
vs both 0.91 (RPI488, only 25 distinct RNAs), RNA-only 0.83 vs both 0.87 (RPI2241). Hard-split numbers of 0.7-0.8 reported
by newer methods are therefore compatible with learning molecule-level priors. Caveat: our loader keeps de-duplicated
unique pairs (RPI369: 447 of 738 lines), a single RF without tuning, no PDB-redundancy removal.

### Recent related work found by search (2026-10-29. Abstracts/snippets and the NPBIP full text only, not independently verified)

- **NPBIP (2026, PMC13341135)**: SimBind (Pfam/HMMER nucleic-acid-binding-domain alignment + softmax-weighted mean over the top
  m=14 similar training RBPs' predictions) + NucProNet (ESM-2 mean-pooled protein tower, dilated-conv + transformer
  RNA tower, cosine bilinear head), outputs z-scored and summed. RNAcompete, 88 held-out test experiments (split by RBP,
  no identity filter): NPBIP r = 0.414, NucProNet 0.394, SimBind (similarity only) 0.367, JPLE 0.321, k-mer upper bound
  0.46. Performance vs maximum training similarity: r = 0.63. This independently supports our two findings (similarity-
  only transfer rivals deep models. Performance tracks homology) and our planned hybrid kNN + neural design. It
  evaluates on RNAcompete intensities (Pearson), not cross-protein-negative classification.
- **"Generalizable deep-learning-based mRNA-protein interaction prediction strongly depends on protein diversity"
  (J. Cheminformatics 2026)**: per the search snippet, high reported scores reflect RBP overlap between train and test,
  drop sharply on unseen RBPs, protein-language-model encodings do not fix it. Releases an RBP-aware benchmark. Full text
  not accessible (cookie redirect), read before citing.
- ZeRPI (Methods 2025. GNN, zero-shot RNA-protein interactions, contrastive loss), RBPsuite 2.0 (BMC Biol. 2025), IRIS
  (bioRxiv 2025. Biophysical affinity + motif discovery), RMDNet (2025), RBPSignal (bioRxiv 2025): not yet read.
- PaRPI data/code: Zenodo 10.5281/zenodo.14878562 (dataset.7z 499 MB, BERT_Model.7z 319 MB), GitHub ljquanlab/PaRPI.
  downloaded to `data/external/parpi/` (git-ignored).

### Split integrity audit (script 62, 2026-10-29)

| Check | v3a | v3b |
|---|---|---|
| Test/val protein names in train | 1 test, 2 val | 0 |
| Test/val protein sequences identical to train | 1 test, 5 val | 0 |
| Rows with the exact pair in train | test 0%, val 0.14% | 0% |
| Test rows whose RNA occurs in train | 69.4% | 73.3% |
| Test rows whose RNA is a positive in train (any protein) | 50.3% | 51.8% |
| Duplicate pairs (train) / conflicting labels | 1129 / 0 | 1567 / 0 |
| Positive fraction train/val/test | 0.310 / 0.292 / 0.306 | 0.305 / 0.309 / 0.318 |

The high RNA overlap (~70%) comes from assays reusing the same probe sets across proteins, not from protein leakage. It
is why the standard test is partly solvable from RNA alone (RNA-prior 0.59-0.61) and why the cross-protein probe, where
RNA marginals are identical by construction, is the primary metric. Sequential plan: `NEXT_STEPS.md`.

### Motif recovery and in silico mutagenesis, V2 seed 42 on v3a (script 61, 2026-10-29. First run, code validation)

Model: `models/saved/generalized_v2/best_model.pt` (V2, v3a). 55 test proteins. True motif = 5-mer log-enrichment of the
protein's test positives vs negatives. Predicted motif = mean logit of each 5-mer inserted into 20 random 40-nt
backgrounds.

| Scorer (mean over proteins) | Spearman | top-20 overlap |
|---|---|---|
| V2 predicted motif | 0.209 | 0.11 |
| V2 with shuffled protein sequences (control) | 0.109 | n/a |
| protein-agnostic prior (mean over training proteins) | 0.171 | 0.089 |
| nearest training protein's motif | **0.446** | 0.426 |

By identity bin (V2 / prior / nearest-protein Spearman): <30%: 0.05 / 0.13 / n/a. 30-50%: 0.12 / 0.15 / 0.17. 50-70%:
0.23 / 0.14 / 0.51. 70-90%: 0.36 / 0.28 / 0.63. ≥90%: 0.21 / 0.09 / 0.58.

Alanine mutagenesis (21 proteins with a Pfam RRM/KH/CCCH domain. Mean drop of the logit on positives): whole domain
0.109 vs a same-length outside segment 0.148. F/Y/W/K/R inside the domain 0.056 vs the same number outside the domain
0.188 vs random residues inside the domain 0.092. Domain-contact residues drop the score more than outside controls in
48% of proteins (Wilcoxon p = 0.39), more than random in-domain residues in 52% (p = 0.54).

Reading: V2's recovered motifs are barely better than a protein-agnostic motif and much worse than the nearest
protein's, and the model is not more sensitive to the RNA-binding domain than to the rest of the sequence. This fails the
Phase 2 gate for V2 (single seed, v3a, synthetic random backgrounds, global-pooling CNN. Not yet run for V4 or on v3b).
Next: V2/V4 seeds on v3b via `scripts/run_v3b_mechanistic.sh`.

### PaRPI data: RNA-only controls (script 63, 2026-10-29)

Data: Zenodo 10.5281/zenodo.14878562 (`clip_data/<RBP>_<cell>.tsv`, 261 datasets, 5000 top-peak positives + 10000 random
transcriptome-window negatives, 101 nt). Model: k-mer logistic regression (k = 1..4 frequencies), no protein, per dataset,
80/20 random split exactly as in the PaRPI code. We did **not** run PaRPI itself and did not reproduce its metrics.

| Scenario | median AUROC | mean | n |
|---|---|---|---|
| RNA-only k-mer LR, original random split | **0.739** | 0.751 | 261 |
| RNA-only, held-out transcripts | 0.741 | 0.753 | 261 |
| RNA-only, negatives = other RBPs' positives in the same cell line | 0.674 | 0.680 | 260 |
| GC content alone (AUROC < 0.5: positives are GC-poorer) | 0.397 | 0.402 | 261 |

PaRPI reports median AUC 0.90 (80%-RNA-identity-filtered split) and an average 1.6% gain over HDRNet. A protein-free linear
k-mer model already reaches 0.74 and transcript holdout does not change it, so no transcript-level leakage for this
model class. Composition explains most of the signal above 0.5 under random transcriptome negatives. This is not a
like-for-like control: the proper RNA-only comparator is a per-dataset sequence CNN (DeepBind/iDeep-type, which the PaRPI
paper itself lists as baselines), so the gap between 0.74 and 0.90 is not attributable to the protein. The window-only
cross-RBP task (0.67) shows that RNA sequence alone partly identifies the binder.

### Positive control for script 61 (V2 seed 42, v3a, uniform-random insertion contexts)

Seen (training) proteins: motif Spearman 0.247 (shuffled-protein 0.075) versus 0.209 (0.109) on held-out proteins. I.e.
the test has little sensitivity even for proteins the model was trained on. Uniform-random backgrounds are far from the
training distribution (fixed SELEX/RNAcompete flanks), so the first motif/mutagenesis numbers above should not be read as
evidence about the model. Script 61 now defaults to real-RNA contexts (`--bg real`). Re-run below.

### PaRPI published per-dataset results vs our RNA-only control (2026-10-29)

Source: PaRPI Supplementary Data 1 (Fig. 2a-c, per-dataset AUC for 261 datasets) joined with our protein-free k-mer LR
(script 63) on the same datasets. The PaRPI/HDRNet/PrismNet/… numbers are the authors' published values, not re-run.
PaRPI itself was **not run** (needs dgl + ViennaRNA + ESM-2 + RNA-BERT and ~30 GB of memory-mapped embeddings per cell
line. Local disk 13 GB free, DGL fails to import on this Mac, no conda network on the VM).

| Method (feature class) | median AUC | Spearman with our k-mer LR |
|---|---|---|
| DeepBind (sequence, per dataset) | 0.726 | 0.90 |
| **our k-mer LR (sequence, no protein, linear)** | **0.739** | 1 |
| GraphProt (sequence + structure kernel) | 0.768 | 0.93 |
| iDeep (sequence CNN + DBN) | 0.786 | 0.91 |
| PrismNet (sequence + in vivo icSHAPE, per RBP, no protein) | 0.854 | 0.82 |
| HDRNet (PrismNet + RNA-BERT, no protein) | 0.895 | 0.74 |
| PaRPI (ESM-2 + RNA-BERT + icSHAPE + RNAplfold graph + cross-attention) | 0.915 | 0.64 |

Mean gaps: PaRPI − HDRNet = 0.017. HDRNet − our k-mer LR = 0.137. Reading: (i) sequence-only per-dataset models, including
our linear baseline, sit at 0.73-0.79. (ii) the step to 0.85-0.90 is made by protein-free models that add in vivo icSHAPE
structure (PrismNet, HDRNet). (iii) the protein-aware part (PaRPI over HDRNet) adds about 0.02 AUC. In the PaRPI ablation
(17 HeLa datasets. Full 0.9378) replacing ESM-2 by a one-hot protein encoding (PaRPIPO) gives 0.9182, removing icSHAPE
0.9129, one-hot instead of RNA-BERT 0.9195. No ablation removes protein information completely.

Code reading (utils/train_loop.py, main.py as released. Not executed): (a) the 20% held-out split also serves as the
validation set, the best epoch (up to 199, early stopping) is chosen by test AUC and that AUC is reported, i.e. test-set
model selection. (b) the protein input is one constant ESM-2 vector per dataset, so within a dataset the protein carries
no per-sample information and in the pooled cell-line model acts as a dataset identifier. Neither point was verified by a
run and the paper text (separate validation split) may differ from the released code.

### Our models on the PaRPI HeLa data (script 64, 2026-10-30. 17 datasets, one seed)

Same random stratified 80/20 split per dataset as the PaRPI code, but with a separate validation split (10% of train) for epoch
selection. Median test AUROC over the 17 datasets. Published values (authors' numbers for the same datasets) for reference.

| Model | median AUROC |
|---|---|
| ours: RNA-only CNN per dataset (one-hot, no protein, no structure) | 0.888 |
| ours: RNA + in vivo icSHAPE CNN per dataset (no protein) | 0.898 |
| ours: pooled V2 (RNA one-hot + protein one-hot, all 17 datasets) | 0.881 |
| ours: pooled V2, protein sequences permuted across datasets at test | 0.874 |
| ours: pooled V2, cross-RBP negatives (positives of the other 16 RBPs) | 0.644 |
| published DeepBind / iDeep | 0.842 / 0.878 |
| published PrismNet / HDRNet (sequence + icSHAPE, no protein) | 0.911 / 0.930 |
| published PaRPI | **0.934** |

Reading: a plain protein-free CNN (0.888) already beats the published DeepBind (0.842) and matches iDeep (0.878). IcSHAPE
adds +0.010 in our hands (published PrismNet − DeepBind is +0.07, so the published baselines look under-tuned). The full PaRPI
remains 0.035-0.045 AUROC above our best protein-free model. Our pooled model with protein is not better than the
protein-free CNNs, and shuffling the protein changes it by only 0.007, i.e. it behaves as a dataset identifier rather than a
protein-aware interaction model. It drops to 0.644 once negatives are other RBPs' peaks. Caveats: HeLa only, one seed,
different random split than the authors' (their test-set epoch selection not replicated), PaRPI not re-run.

### Motif recovery / mutagenesis with real-RNA contexts and the seen-protein control (script 61, V2 seed 42, v3a)

| | Spearman, held-out proteins (55) | Spearman, training proteins (55) |
|---|---|---|
| V2 predicted motif (real contexts) | 0.221 | 0.259 |
| V2 with shuffled protein | 0.126 | 0.139 |
| protein-agnostic prior / nearest-protein motif | 0.171 / 0.446 | n/a |

Alanine mutagenesis, training proteins (20 with a domain): domain-contact residues drop the logit more than outside-contact
residues in 35% of proteins (p = 0.17) and more than random in-domain residues in 65% (p = 0.14). Held-out proteins: 48% (p = 0.24)
and 52% (p = 0.84). The positive control (seen proteins) is not clearly better than held-out proteins, so for V2 the in silico
tests are inconclusive-to-negative even in the most favourable case: V2 (global-max-pool CNN, one-hot protein) shows no
domain-specific mechanism. These tests stay as gates for the next models (a model must pass on seen proteins first).

### v3b (cluster split), first neural results, seed 42 (VM, probe after seed 42)

Cross-protein probe AUROC (full / GC-matched / RNA-unseen), v3b test proteins:

| Scorer | full | gc_match | rna_unseen |
|---|---|---|---|
| GC baseline / k-mer LR (RNA only) | 0.500 / 0.500 | 0.500 / 0.507 | 0.500 / 0.500 |
| V2 seed 42 | 0.527 | 0.527 | 0.538 |
| V4 seed 42 | 0.559 | 0.552 | 0.563 |
| nearest-protein k-mer LR (nn1, script 59) | 0.627 [0.57, 0.68] | n/a | n/a |

Same models on the v3a probe (name-level split): V2 0.686, V4 0.754. Moving to the cluster split removes ~0.16 (V2) and
~0.19 (V4) AUROC. On v3b both are far below the nearest-protein baseline gate (0.627) and close to chance. V2 seed 0 training
(epoch 17) shows val AUROC ~0.67 and flat. Reading: the in vitro cross-protein transfer of V2/V4 is homology-driven. With
homologs removed they do not generalise to new families. Caveats: one seed. Seeds 0/1 and the standard v3b test still running.
V4 seed 0 and the mechanistic tests (script 61) pending. CIs by identity bin / family not yet computed.

### RPIEmbeddor 2.0 code release (cloned to data/external/rpiembeddor2, git-ignored), what it is and what it is not

- Architecture: transformer with cross-attention between *token-level* frozen embeddings of RNA (RNA-FM, LAMAR, RNAElectra)
  and protein (ESM-2, ESM-C, LC-PLM). Baselines (logreg / MLP / CNN) on mean-pooled embeddings. ECLIP2 and RNAInterAct
  with random / RNA-disjoint / protein-disjoint splits. One-hot ablations. IG/saliency plots.
- Not included: data, embeddings, checkpoints. Their numbers cannot be reproduced. Only their code can be run on our data.
- Example saliency plot received from the team (one RNA, prob 0.797, four panels: in-silico single-nucleotide mutations,
  sliding-window deletion, integrated gradients). The panels disagree: single mutations raise the score for C/U substitutions
  almost everywhere (effects only ~±0.02), the sliding window rewards G/U-rich stretches and penalises C runs, IG magnitudes are
  ~1e-3 and mostly negative. An earlier reading here ("composition-driven") over-interpreted one example and is withdrawn:
  the plot shows unstable attributions, not a demonstrated mechanism. The KH domain (608-681 of ~870 aa, ~8% of the sequence)
  coinciding with a protein peak needs a quantitative test (attribution mass in annotated domains vs length-matched random
  windows, many proteins, attribution sanity checks with label-randomised model and a known-motif positive control).
- VM check: pip works (rna-fm, fair-esm download). Conda channels still unreachable. Model weights (ESM-2, RNA-FM) not yet tested.

### VM housekeeping (2026-10-30)
- Overnight runner stopped after seed 42 (V2, V4 done. Probe after seed 42 logged above). V2 seed 0 was killed manually after >17
  epochs (val AUROC flat ~0.67. It held 12.5 GB of the P100 and blocked ESM-2 embedding). Its best checkpoint
  (models/saved/v2_v3b_seed0/best_model.pt, epoch-best at kill time) exists but no probe/summary was computed for it. V4 seed 0
  and seed 1 were not run. All v3b neural numbers therefore rest on seed 42 only.
- Script 65 (cross-protein-negative V4) running: epoch 1 val-probe AUROC 0.513, ~381 s/epoch.
- RNA-FM original weights URL returns 403. Switched script 66 to HuggingFace multimolecule/rnafm.

### v3b: V4 with cross-protein-negative training (script 65, seed 42), negative
Per-epoch loss fell from 1.36 to 0.77 while the validation cross-protein probe stayed at 0.49-0.52 (best 0.522 at epoch 2,
early stop at epoch 10): the one-hot V4 memorises training (protein, RNA) pairs instead of learning a transferable
interaction. Composition-neutral negatives alone do not rescue generalisation to new clusters. Gate (nn1 probe 0.627) not met.
Next: frozen ESM-2 / RNA-FM embeddings (scripts 66-67), then hybrid nearest-protein + residual.

### Attribution maps (script 68), tool built, smoke-tested
IG / in-silico mutagenesis / window deletion on RNA, IG on protein over the Pfam domain track, plus quantitative domain
enrichment with length-matched random windows, a residue-shuffled-protein control and an optional known-motif check.
Smoke test on an old checkpoint (generalized_v2, 3 proteins, 5 RNAs): the three RNA methods disagree (zeroing a window is
off-distribution), the domain enrichment is ~1 (0.92-1.05) and not clearly above the shuffled-protein control. No claims from this.
Needs a model that passes the probe gate, then seen-protein positive controls (RBFOX2 GCAUG, HNRNPC U-tracts).

### v3b frozen-embedding heads (script 67, seed 42), RNA-only head
RNA-FM mean-pooled embedding -> MLP, no protein input: standard v3b test AUROC 0.652 (pp-median 0.644. By identity bin
<30% 0.69, 30-50% 0.64, 50-70% 0.67, no hit 0.81). Cross-protein probe 0.500 (pp-median 0.469). Shuffling the protein changes
nothing (by construction). So a protein-blind model already gets 0.65 on the standard v3b test (above the k-mer LR RNA prior 0.591)
and exactly chance on the composition-neutral probe: the probe is the only test that requires the protein. Other heads pending.

### v3b: summary of neural models vs nearest-protein baseline (seed 42, single run)

| model | standard test AUROC | cross-protein probe AUROC |
|---|---|---|
| nearest protein nn1 (k-mer LR) | 0.676 [0.61, 0.74] | 0.627 [0.57, 0.68] |
| V2 one-hot CNN | 0.677 (pp-median 0.669) | 0.527 |
| V4 one-hot bilinear | 0.676 (pp-median 0.678) | 0.559 |
| V4 + cross-protein negatives (script 65) | n/a | val probe 0.522 (memorises) |
| frozen ESM-2 + RNA-FM, protein only | n/a | 0.507 |
| frozen ESM-2 + RNA-FM, RNA only | 0.652 | 0.500 |
| frozen ESM-2 + RNA-FM, concat head | n/a | 0.528 (shuffled protein 0.488) |
| frozen ESM-2 + RNA-FM, bilinear head | n/a | 0.551 (shuffled protein 0.483) |
| frozen bilinear head + cross-protein negatives | n/a | val probe ~0.52-0.53 after 3 epochs (running) |

Reading: on the standard v3b test everything including the protein-blind RNA-only head is at 0.65-0.68 (standard test is
dominated by RNA features). On the composition-neutral probe no neural model reaches the nearest-protein baseline (0.627). The
only gain from the protein in the frozen-embedding bilinear head is ~0.07 (real 0.551 vs shuffled 0.483). Frozen
pretrained embeddings do not change the picture on the cluster split. Single seed. Per-bin patterns are noisy (few proteins/bin).

### v3b: frozen bilinear head with cross-protein negatives. Hybrid pipeline sanity check
- Frozen ESM-2 + RNA-FM bilinear head trained with composition-neutral cross-protein negatives (script 67 `--train_mode xneg`, seed 42):
  probe AUROC 0.570 (pp-median 0.583. Shuffled protein 0.497). By bin <30% 0.75, 30-50% 0.55, 50-70% 0.50, no hit 0.66. Best of all
  neural models so far (vs 0.551 with ordinary labels) but still below the nearest-protein gate 0.627.
- Hybrid pipeline check (script 71 `--mode nn_only`, scores z_nn only, neighbours from script 70): probe 0.6265 (pp-median 0.703),
  standard 0.6755 (pp-median 0.784) - reproduces script 59 (0.627 / 0.676), so tables and row matching are correct.

### v3b: joint hybrid (nearest protein + trained head), negative. Switch to held-out stacking
Script 71 `--mode hybrid` (head trained jointly with z_nn weight, cross-protein negatives, early stop on val probe): probe 0.557
(pp-median 0.586), standard test 0.533. During training the weight of the neighbour score collapsed (a 1.0 -> 0.14, c -> -0.33) while
the head fitted the training proteins: the usual stacking failure (the combiner must be fitted on data the head has not seen).
nn_only on the same pipeline: probe 0.6265, standard 0.6755. Next: `--mode stack` - frozen head (script 67, probe 0.570), weights of
z_nn and head fitted by logistic regression on the val cross-protein probe (held-out clusters), evaluated on test/probe.

### v3b: held-out stacking of nearest protein + frozen head (script 71 --mode stack, seed 42), no gain
Logistic stacker fitted on the val cross-protein probe: weights z_nn 0.137, head 0.012, intercept 0.188.

| scorer | probe AUROC (pp-median) | standard test AUROC (pp-median) |
|---|---|---|
| nn only | 0.6265 (0.703) | 0.6755 (0.784) |
| frozen bilinear head only | 0.5701 (0.583) | 0.5479 (0.526) |
| stack nn + head | 0.6301 (0.706) | 0.6759 (0.769) |

The head adds +0.004 on the probe and nothing on the standard test: nothing learned from frozen ESM-2 / RNA-FM embeddings on top
of homology transfer at the cluster split. Single seed, 55 val proteins for the stacker.

### Affinity-style test on RNAcompete probe intensities (script 72. V3b test proteins, 52 proteins, ~2000 probes each)
Per-protein Spearman between score and probe intensity (replicate experiments averaged), then median/mean over proteins.

| scorer | median | mean [95% CI, protein bootstrap] |
|---|---|---|
| protein-independent RNA prior (mean of training k-mer LRs) | 0.029 | 0.062 [0.006, 0.115] |
| nearest training protein (nn1, k-mer LR trained on binary labels) | 0.340 | 0.287 [0.219, 0.352] |
| own_cv: ridge on the protein's own probes, 5-fold (needs the protein's data) | 0.567 | 0.561 [0.545, 0.576] |

By identity bin the 30-50% bin (46 of 52 proteins) behaves like the whole set (nn1 0.303, own_cv 0.563). Homology transfer alone
reaches Spearman ~0.3 on intensities. For reference NPBIP (2026) reports Pearson 0.32-0.41 (JPLE, similarity-only, neural, hybrid) on
RNAcompete, a different protocol and metric, so this is only an order-of-magnitude comparison. V2/V4/frozen-head scores on the same
probes can be added with `--scores name=path` (protein_name, rna_sequence, score). Not yet run. Caveat: binary-label LR transferred,
intensity-trained transfer models not tried.

### v3b: protein sequence -> RNA motif profile regression (script 73. ESM-2 mean embedding. 375 train / 55 val / 64 test proteins)
Target: per-protein 5-mer log2 enrichment (1024 values). Per-protein Spearman vs the true profile on held-out clusters. Probe
AUROC from scoring RNAs with the predicted profile (mean predicted log-enrichment over the RNA's 5-mers).

| predictor | Spearman median | mean [95% CI] | top-20 overlap | probe AUROC |
|---|---|---|---|---|
| prior (mean training profile) | 0.101 | 0.155 [0.070, 0.236] | 0.048 | 0.500 |
| kNN1 (ESM-2 cosine) | 0.116 | 0.114 [0.037, 0.190] | 0.091 | 0.552 |
| kNN5 (ESM-2 cosine, weighted) | 0.227 | 0.183 [0.107, 0.262] | 0.089 | 0.541 |
| ridge on ESM-2 (alpha 1e4 on val) | 0.185 | 0.179 [0.107, 0.249] | 0.080 | 0.509 |
| oracle: protein's own true profile | n/a | n/a | n/a | 0.902 |

Reading: no predictor is distinguishable from the protein-independent prior in mean Spearman (CIs overlap). ESM-2-embedding
kNN as a nearest-neighbour proxy (probe 0.54-0.55) is clearly weaker than MMseqs2-identity neighbours (0.627 with k-mer LR). The oracle
(0.90) shows the 5-mer profile is a sufficient scorer if the profile were known, so the bottleneck is predicting the profile of a
new protein from sequence alone with 375 training proteins. Ridge on mean-pooled ESM-2 does not do it.
Not tried: RBD-cropped / residue-level pooling, structure-aware embeddings, larger training sets.

### Reverse transfer eCLIP -> in vitro, same protein (script 74. 50 proteins present in PaRPI eCLIP data and v3b in vitro data)
k-mer LR (k=1..4 frequencies) trained only on the eCLIP/CLIP data of a protein (101-nt windows), scoring that protein's in vitro rows
(SELEX/RBNS/RNAcompete. ECLIP rows excluded). Per-protein AUROC.

| scorer | mean [95% CI over proteins] | median | share of proteins > 0.6 |
|---|---|---|---|
| eCLIP model, eCLIP genomic negatives | 0.670 [0.611, 0.723] | 0.695 | 0.72 |
| eCLIP model, negatives = other RBPs' peaks (composition-neutral) | 0.671 [0.613, 0.726] | 0.677 | 0.64 |
| protein-independent in vitro RNA prior | 0.579 [0.517, 0.636] | 0.642 | 0.58 |
| in vitro own data, 5-fold CV (seen-protein ceiling) | 0.947 [0.929, 0.961] | 0.958 | 1.00 |

Paired difference to the prior: +0.091 [0.028, 0.159] (genomic) and +0.092 [0.016, 0.163] (cross-RBP). By assay: RNAcompete Eukarya (24 proteins)
0.73-0.75, SELEX/RBNS (21) 0.58-0.59 (prior 0.57). Best: PTBP1 0.97, ELAVL1 0.96, TRA2A 0.94, HNRNPA1 0.93, TIA1 0.93, PCBP2 0.90 (strong
pyrimidine/U-rich/GA-rich preferences). Lowest five (all < 0.4): TAF15, HNRNPF, SAFB2, SF3B4, PUM1 (0.37. The UGUAHAUA 8-mer is invisible to
1-4-mer frequencies). Reading: in vivo and in vitro specificities of the same protein are partly concordant (a model trained on eCLIP
transfers to in vitro with about +0.09 over the prior) but far from the seen-protein ceiling 0.95, and the agreement depends on the
protein and on the in vitro assay. Caveat: k-mer frequency features only, no neural network. The in vitro -> eCLIP direction (neural, cross-protein)
remains negative (see Skipper audit).

### v3b diagnostics of the frozen ESM-2 / RNA-FM bilinear head (script 67 flags. Partial, VM run in progress)
**Positive control (seen training proteins, 5% held-out RNAs removed from training, cross-protein probe on them):** AUROC 0.827
(cross-protein-negative training) and 0.828 (ordinary labels). The same models give 0.54-0.55 on the v3b probe (unseen clusters).
So the pipeline learns protein-specific RNA preferences well for known proteins. The failure is transfer to unseen homology clusters,
not under-training or an evaluation bug.

**Learning curve over the fraction of training clusters** (bilinear head, cross-protein negatives, probe AUROC):
25% 0.521 (seed 0), 50% 0.541 (seed 0), 75% 0.549 (seed 42) / 0.538 (seed 0), 100% 0.570 (seed 42, earlier run).
Slowly increasing with the number of clusters (+0.05 from 25% to 100%) but noisy (two seeds, differences ~0.01-0.02) and far from the
nearest-protein baseline 0.627. The seed-42 runs for 25% and 50% are in the later learning-curve table below (0.535 and 0.554).

### v3b: three seeds of the frozen-embedding heads, hyper-parameter sweep and cluster learning curve (VM, 2026-10-30. Seeds 42 / 0 / 1)
Mean ± sd over seeds. Probe AUROC (standard-test AUROC in brackets):

| head | probe | standard |
|---|---|---|
| RNA only | 0.500 ± 0.000 | 0.651 ± 0.001 |
| protein only | 0.504 ± 0.004 | 0.507 ± 0.001 |
| concat | 0.528 ± 0.006 | 0.618 ± 0.009 |
| bilinear, ordinary labels | 0.531 ± 0.027 | 0.623 ± 0.032 |
| bilinear, cross-protein negatives | 0.559 ± 0.010 | 0.531 ± 0.015 |

Best epochs are 1-5 (early overfitting). Shuffled-protein probe 0.47-0.51 for all.
Hyper-parameter sweep (bilinear + cross-protein negatives, seed 42, probe AUROC. Default lr 1e-3, hidden 256, dropout 0.3, wd 1e-2 = 0.570):
lr 3e-4 0.544, lr 3e-3 0.557, hidden 128 0.539, hidden 512 0.549, dropout 0.1 0.529, dropout 0.5 0.556 (weight-decay variants pending): no setting beats the
default. Differences are within the seed spread (0.01-0.02).
Learning curve (fraction of training clusters. Probe AUROC, seeds 42 / 0): 25% 0.535 / 0.521, 50% 0.554 / 0.541, 75% 0.549 / 0.537, 100% 0.570 / 0.553 / 0.554 (3 seeds):
means 0.528, 0.548, 0.543, 0.559 - +0.03 over a fourfold increase of clusters, not approaching nn1 (0.627).

### Our protein-free CNNs on all 261 PaRPI datasets (script 64 --skip_pooled. HeLa from the pooled run. One seed, validation-based epoch selection)
Median test AUROC over datasets (published numbers: authors', Supplementary Data 1):

| | our CNN | our CNN + icSHAPE | DeepBind | iDeep | PrismNet | HDRNet | PaRPI |
|---|---|---|---|---|---|---|---|
| all 261 | 0.791 | 0.842 | 0.726 | 0.786 | 0.854 | 0.895 | 0.915 |

Our CNN is better than DeepBind on 98% of the datasets and better than iDeep on 58%. Gap PaRPI minus our CNN + icSHAPE (medians per cell line):
HeLa 0.035, HEK293T 0.027, HEK293 0.076, HepG2 0.082, K562 0.065. All datasets 0.073 (our CNN without icSHAPE: 0.124). Our CNN + icSHAPE reaches or exceeds
PaRPI on 1% of the datasets. Not yet measured: how much of the gap is due to test-based epoch selection in the published code (planned B0).

### Motif logos and saliency maps of V2 for proteins seen in training (script 75. V2 `generalized_v2`, trained on the SELEX/RBNS dataset version 2. Protein sequences cut to 300 residues)
Measured 5-mer enrichment (positives vs negatives) vs the model's mean logit for the 5-mer inserted into real RNA contexts, and one saliency map per protein
(in-silico mutations, sliding-window deletion, integrated gradients on RNA and protein, Pfam domains). Figures in `results/mechanistic/figures/`, included in `reports/results.html`.

| protein | Spearman predicted vs measured 5-mer profile | share of residues in Pfam RNA-binding domain | share of |IG| inside the domain |
|---|---|---|---|
| RBFOX2 | 0.48 | 0.71 | 0.86 |
| HNRNPC | 0.28 | 0.22 | 0.36 |
| PCBP2 | 0.33 | 0.54 | 0.70 |
| TIA1 | 0.10 | 0.78 | 0.85 |

Reading: the model's top 5-mer for RBFOX2 is the measured GCAUG (Spearman 0.48). For HNRNPC the model scores U-rich 5-mers and the saliency map highlights the U-tract
(mutating those U lowers the logit most). TIA1 is poorly recovered (0.10). Domain shares of |IG| are 0.86 vs 0.71 (RBFOX2) and 0.36 vs 0.22 (HNRNPC): above the
residue share, but based on one RNA per protein for the map and without a shuffled-protein control in this script. Illustration only. These proteins were in the training data.
Fix: overlapping Pfam hits were double counted in the first run (TIA1 'coverage 1.90'). The share now uses the union of domain residues.

## Ranking-only supervision of alternatives (script 67 `rank` modes. No result in the log)
Hypothesis: replacing cross-protein negative labels by a pairwise ranking loss (observed pair must outscore the same pair with the protein replaced and with the RNA replaced. Alternatives get no label 0) improves the v3b cross-protein probe over ordinary-label training (0.531 +- 0.027) and over cross-protein negatives (0.559 +- 0.010). Source idea: ReMatch (ICLR 2027 submission), BCE + bidirectional ranking.
Implementation: scripts/67 modes `rank` (protein + RNA replacement) and `rank_prot` (protein replacement only). BCE on ordinary labelled rows plus ranking on positives, `--rank_weight` 1.0.
Difference from `xneg`: xneg labels the alternatives 0 (BCE) and adds a protein-side ranking term.
Run: `SEEDS="42 0 1" CONFIGS="bilinear:rank bilinear:rank_prot" bash scripts/run_v3b_frozen.sh`.
Decision rule: supported if the three-seed mean probe AUROC exceeds 0.559 by more than the seed spread. Nn1 reference 0.627.

## TF ChIP-seq as extra labelled training data (script 76. Design, then result below: hypothesis not supported)
Hypothesis: adding transcription-factor ChIP-seq pairs with an explicit data-type label increases the number of distinct training proteins and improves transfer to new RNA-binding proteins (v3b cross-protein probe, eCLIP protein-disjoint test).
Source: ENCODE TF ChIP-seq, GRCh38, K562 and HepG2, optimal IDR thresholded narrowPeak. Manifest: 310 experiments, 256 TFs (K562 175, HepG2 135. One experiment per TF and cell line, TF-annotated targets only). Files are small (about 0.2 GB).
Rows: 151-nt window around the peak summit, random strand, DNA written with U. Label 1 = peak. Label 0 `xtf` = same window with another TF of the cell line that has no peak there (cross-protein layout). Label 0 `gc` = GC-matched genomic window without peak overlap. Column `data_type` = dna_chip.
Check: synthetic-genome smoke test passed (window length 151, alphabet AUGC, positive and xtf rows share the strand). Real genome not yet used.
Known caveats: only 5 TFs have the same name as v3b test proteins (FUBP1, FUBP3, RBM25, SFPQ, SNRNP70). TF families (zinc finger, bHLH) differ from RNA-binding domains. Learning curve over clusters was flat (0.528 to 0.559), so a large gain is not expected.
Next: build pairs on the VM, train frozen heads with and without TF rows, decision rule: mean over three seeds above the reference by more than the seed spread (references: bilinear 0.531 +- 0.027, with cross-protein negatives 0.559 +- 0.010, nn1 0.627).

TF ChIP-seq table built on the VM (script 76): 857,839 rows, 248 TFs (301 TF/cell experiments with a protein sequence), 297,250 positives, 297,234 cross-TF negatives, 263,355 GC-matched negatives.
Training with the extra rows: script 67 `--extra_tsv` (TF rows appended to train. RNA vector gets a data-type flag column, 0 for in vitro, 1 for ChIP-seq. TF names present in v3b val/test/probe are dropped). Embeddings: script 66 `--tsv` into data/embeddings_tf. Runner: scripts/run_v3b_tf.sh (bilinear std and xneg, seeds 42 0 1). Results: see the next subsection.

### Result: TF ChIP-seq rows added to training (v3b cross-protein probe, test AUROC, frozen bilinear head)
Seeds 0 / 1 / 42 (order of the sorted run directories).
| Training | seed 0 | seed 1 | seed 42 | mean +- sd |
|---|---|---|---|---|
| ordinary labels | 0.5013 | 0.5418 | 0.5514 | 0.531 +- 0.027 |
| ordinary labels + TF rows | 0.5466 | 0.5622 | 0.5306 | 0.547 +- 0.016 |
| cross-protein negatives | 0.5531 | 0.5542 | 0.5701 | 0.559 +- 0.010 |
| cross-protein negatives + TF rows | 0.5401 | 0.5525 | 0.5112 | 0.535 +- 0.021 |
Paired differences (with TF minus without): ordinary labels +0.045, +0.020, -0.021. Cross-protein negatives -0.013, -0.002, -0.059.
Decision rule (mean above the reference by more than the seed spread): not met. Ordinary labels +0.016 against sd 0.027 (mixed sign across seeds). Cross-protein negatives -0.024 (lower in all three seeds). Best configuration stays cross-protein negatives without TF rows (0.559), nn1 0.627.
Verdict: hypothesis not supported. Adding 248 TFs (about 0.86 M ChIP-seq rows, data-type flag in the RNA vector) does not improve transfer to new RNA-binding proteins. Not tested: other ways to use the rows (separate head, pretraining then fine-tuning, a DNA-specific encoder), restriction to the 5 dual-function proteins.

## Protein similarity vs similarity of measured binding preferences (script 77. Design and synthetic check only, no result on real data in the log)
Hypothesis: the correlation (Pearson) of the 5-mer profiles of two proteins rises with their sequence identity and with the cosine of their ESM-2 embeddings. Sequence identity predicts profile similarity better than the embedding.
Inputs: results/v3b_profile/profiles.npz (script 73, 1024-value log2 enrichment per protein), data/embeddings_v3b, pairwise local-alignment identity (Biopython, BLOSUM62. Matches / length of the shorter protein), family labels from results/v3b/protein_split_map.tsv.
Outputs: median profile Pearson per identity bin (all, same family, different family, bootstrap CI), Spearman identity vs Pearson and cosine vs Pearson with permutation p-values, nearest-neighbour table (identity / embedding / random / best possible), three figures.
Check: synthetic data (40 proteins) reproduces the planted ordering. Pairs are not independent (proteins appear in many pairs). CIs are over pairs and optimistic.

## Audit of the published CORAL benchmark folds (script 78. Design, then result for 10 of 25 folds below)
Hypothesis: in the component-wise folds (same positives as in the ReMatch benchmark) scorers that see only one molecule, only sequence composition, or only the training positive rate of an id stay near AUROC 0.5. If they reach 0.6-0.8 the published AUROCs (CORAL 0.69, ReMatch 0.84 on the 50/30 component-wise folds) contain a shortcut component.
Data: Zenodo 10.5281/zenodo.19730809, archive coral-benchmarks.tar.gz (743 MB), 25 folds (5 strategies x 5 folds), columns RNA_id, Protein_id, RNA_seqs, Prot_seqs plus a 0/1 label (label column name to be confirmed on the real files. The script detects it).
Measured per fold: id and sequence overlap with train. Share of validation rows with a training hit at >=30/50/70% (protein) and >=50/80% (RNA) identity (MMseqs2, query coverage >=0.5). AUROC train to validation of RNA-only, protein-only, concatenated (logistic regression and gradient boosting) k-mer scorers and of a per-id positive-rate scorer.
Check: synthetic folds (random and component-wise) give the expected overlap and identity values and AUROC near 0.5. Fold-level numbers on the real data: next subsection.

### Result: CORAL component-wise folds audited (script 78, local run with MMseqs2. 2 strategies x 5 folds = 10 of 25 folds)
Data downloaded from Zenodo record 19730810 (742,791,323 bytes). Label column is `labels`. Other three strategies (redundant, pairwise 30/50, pairwise 60/80) extracted but not audited. All validation sets are balanced (positive fraction 0.500). Train 22.0-24.1 k rows, validation 3.7-4.3 k rows per fold.
Overlap of validation with train (id, sequence, pair): 0.0 in all 10 folds.
Share of validation rows with a training protein at the given identity (mean over 5 folds):
| Strategy | >=30% | >=50% | >=70% | median best identity |
|---|---|---|---|---|
| component-wise 30/50 | 0.157 | 0.075 | 0.029 | 0.000 |
| component-wise 60/80 | 0.460 | 0.199 | 0.010 | 0.269 |
Training RNA with >=50% / >=80% identity: 0.035 / 0.025 (30/50), 0.040 / 0.021 (60/80). Median best RNA identity 0.000.
AUROC train to validation (mean +- sd over 5 folds):
| Scorer | 30/50 | 60/80 |
|---|---|---|
| RNA 3-mer frequencies, logistic regression | 0.569 +- 0.038 | 0.563 +- 0.036 |
| protein composition (1-, 2-mers), logistic regression | 0.480 +- 0.051 | 0.565 +- 0.079 |
| both, logistic regression | 0.505 +- 0.045 | 0.569 +- 0.075 |
| both, gradient boosting | 0.654 +- 0.029 | 0.710 +- 0.015 |
| positive rate of the id in train | 0.500 | 0.500 |
Reading: the degree scorer sits at 0.5, so no id-level shortcut. RNA-only composition reaches 0.51-0.61 per fold. Gradient boosting on concatenated composition features (no learned pair model, 24 k training rows) reaches 0.62-0.73 per fold, i.e. composition of the two molecules carries signal about the re-paired labels. The 60/80 folds contain training homologs for about half of the validation proteins (>=30% identity). The 30/50 folds for about 16%.
Not done: the same audit on the other 15 folds. Comparison of these scorers with CORAL / ReMatch models on identical folds (script 79 writes the folds in the generalized layout for that).

## ESM-2 layers vs RNAcompete binding-profile similarity (script 80. Design, then results for 175 proteins below)
Hypothesis: the Spearman correlation between the cosine similarity of mean-pooled ESM-2 embeddings and the Pearson correlation of 7-mer Z-score vectors differs between layers. The layer with the highest value is the most informative about binding similarity.
Inputs: published RNAcompete 7-mer Z-scores (RBPzoo matrix, one column per experiment, mean over experiments of the same protein sequence), experiment table with protein sequences from the pairs TSV, ESM-2 650M layers 0-33. Proteins longer than 1,022 residues: windows of 1,022 with stride 511, overlapping per-residue representations averaged.
Output: per layer Spearman (raw cosine and cosine of embeddings centred over proteins) with Mantel permutation p-value (500 permutations), figure.
Check: synthetic data with a planted latent structure gives a monotone increase over layers. Window coverage checked for lengths 1022, 1023, 1500, 3000. Real data: next subsections. The local copy of the Z-score file is an iCloud placeholder that cannot be read here, so the run was done on the VM.
Script 79 converts the 10 CORAL folds to the generalized layout (3,318 unique proteins, 7,506 unique RNAs).

### Result: ESM-2 650M layers vs RNAcompete 7-mer Z-score similarity (script 80, VM, 175 proteins, 16,382 7-mers)
Input: RBPzoo Z-score matrix (176 experiments, 175 distinct protein sequences, none longer than 1,022 residues, so no sliding window was needed). Spearman between the upper triangles (15,225 protein pairs) of the cosine matrix and the Pearson matrix of Z-score vectors. Mantel p = 0.002 for every layer (smallest value possible with 500 permutations).
| Layer | cosine, raw | cosine, centred over proteins |
|---|---|---|
| 0 (token embedding) | 0.112 | 0.119 |
| 5 | 0.082 | 0.120 |
| 10 | 0.068 | 0.093 |
| 15 | 0.082 | 0.109 |
| 20 | 0.094 | 0.138 |
| 22 | 0.104 | 0.158 (maximum) |
| 26 | 0.109 | 0.157 |
| 30 | 0.125 | 0.148 |
| 32 | 0.132 (maximum) | 0.124 |
| 33 (last layer, used by the frozen heads) | 0.087 | 0.100 |
Reading: all layers correlate positively with binding-profile similarity (rho 0.07-0.16), the values are small. Layer 0, which is a mean of token embeddings (composition), reaches 0.112 / 0.119, similar to most deep layers. The best layers exceed it by about 0.02-0.04. The last layer is lower than layers 20-32 (0.087 vs 0.132 raw, 0.100 vs 0.158 centred). The Mantel test compares each layer with zero only. No confidence interval over proteins and no test of differences between layers was computed, and protein pairs are not independent.
Not done: protein bootstrap CI per layer. Comparison with sequence identity and with a composition baseline as predictors of profile similarity. Pooling over the RNA-binding domain only. Frozen-head runs with layers 22-26 instead of 33.

### Result: protein bootstrap of the layer correlations (script 80, stage bootstrap, 200 resamples, 95% percentile intervals. Rows seen for layers 29-33)
Layer 33 (last): raw 0.050-0.129, centred 0.054-0.162. Layer 32: raw 0.086-0.180, centred 0.079-0.181.
Difference to layer 33 (interval): layer 32 raw +0.018 to +0.069, centred 0.000 to +0.048. Layer 31 raw +0.011 to +0.070, centred +0.014 to +0.075. Layer 30 raw +0.002 to +0.066, centred +0.014 to +0.084. Layer 29 raw -0.012 to +0.057, centred +0.008 to +0.086.
Difference to layer 0 (composition): all intervals for layers 29-33 include 0 (for example layer 32 raw -0.023 to +0.058, centred -0.039 to +0.051).
Reading: layers 30-32 are above the last layer in most intervals. None of the layers shown is distinguishable from layer 0. Intervals for layers 0-28 not yet seen. No correction for the number of layers compared. Layer 33 as reference chosen after seeing the curve.
Next: frozen bilinear heads with protein embeddings from layers 0, 22, 26, 32 (script 66 `--prot_layer`, runner scripts/run_v3b_layers.sh, modes std and xneg, seeds 42 0 1). References with layer 33: std 0.531 +- 0.027, xneg 0.559 +- 0.010. Decision rule: mean over seeds above the layer-33 value by more than the seed spread.

Full bootstrap table (all 34 layers. Results/esm_layer_profile/layer_bootstrap.tsv, copied from the VM output). Layers whose interval of the difference to layer 33 excludes 0 (layer above 33): raw 30, 31, 32. Centred 22, 24, 25, 26, 28, 29, 30, 31, 32 (lower bounds 0.0001-0.014). No layer is below layer 33.
Difference to layer 0: no layer is above layer 0 with an interval excluding 0 (raw or centred). Raw layers 1, 2, 3, 4, 8, 9, 10 are below layer 0. Centred none.
Layer 22 centred 0.158 [0.097, 0.221], layer 32 raw 0.132 [0.086, 0.180], layer 33 raw 0.087 [0.050, 0.129], centred 0.100 [0.054, 0.162]. Intervals of the individual layers overlap widely. The differences to layer 33 are small (0.02-0.07) and are not corrected for the number of layers.
reports/esm_layer_similarity.html rebuilt with the intervals (bands, differences to layers 33 and 0).

## ESM-2 pooling over RNA-binding domains and outside them (script 80 stages domains/embed/analyze --pool. Domain annotation done, correlations not run)
Hypothesis: pooling ESM-2 residue embeddings over the RNA-binding Pfam domains only follows the RNAcompete binding-profile similarity better than pooling over the whole construct. Pooling over the residues outside the domains is the control (if it follows the profiles as well, the signal is general protein similarity).
Domains: Pfam-A hmmscan (`-E 1e-3 --domE 1e-3`, conditional E-value as filter, i-Evalue stored. With an additional `domain_ievalue < 1e-3` filter 174 proteins keep a domain and median coverage is 54.5% instead of 64.1%, see `docs/METHODS.md` section 10) on the 175 constructs, RNA-binding families only (script 56 list): all 175 have a hit (RRM 145, KH 24, CCCH 6, CCHC 3, DEAD 1. Families counted per protein). Domains cover a median 64% of the construct (quartiles 49-72%). 169 of 175 have at least 10 residues outside the domains. Output: results/esm_layer_profile/domains.tsv (env coordinates).
Comparison: per layer Spearman for domain pooling and for whole-sequence pooling on the same proteins (`layer_correlation_domain.tsv`, `layer_correlation_outside.tsv`). Previous work on domains in this project: domain-class conditioning of V2 (null), Pfam family labels, domain share of mutagenesis and integrated gradients. Pooling restricted to domain residues had not been done.

## RNA-FM layers vs probe binding patterns (script 81. Subset built locally, embeddings not run, no result in the log)
Counterpart of the ESM-2 layer test on the RNA side. 1,000 random RNAcompete probes (30-40 nt, SetA and SetB. Of 241,357 probes 226,313 have complete data in all 176 experiments) with binding vector = normalised intensity in each of the 175 proteins (protein column standardised over probes, mean over experiments of the same sequence). Binding similarity = Pearson between probe vectors. RNA-FM hidden states 0-12 (mean over nucleotides), cosine raw and centred. Spearman per layer with 100 bootstrap resamples over probes. Control = cosine of 3-mer frequency vectors and the difference to it.
Check: synthetic embeddings with planted structure give a monotone increase over layers. 3-mer control on the real binding matrix: Spearman 0.157 (raw cosine of 3-mer frequencies), see the first real run for the layers.
Files: results/rna_layer_profile/probes.tsv, profiles.npz.

## ENCODE TF and RBP protein map in ESM-2 space (script 82, 2026-11-26)
Hypothesis: proteins with similar ESM-2 embeddings (centred cosine) have similar 5-mer enrichment profiles in their ChIP-seq or eCLIP windows, and the embedding separates TFs from RBPs and finds proteins with both assays.
Data: 1,051 human proteins (873 ENCODE TF ChIP-seq targets, 168 ENCODE eCLIP targets, 39 with both in the broad ChIP-seq list), ESM-2 650M all 34 layers, 396 5-mer profiles (248 ChIP-seq, 148 eCLIP, at least 100 positive windows), UniProt and Pfam annotations.
Result: details and caveats in [`docs/ENCODE_MAP.md`](docs/ENCODE_MAP.md). The embedding separates RBPs from TFs at layer 21 with AUROC 0.973 [0.948, 0.990] (composition layer 0: 0.818, UniProt RNA-binding keyword 0.853). Proteins with both assays are not distinguishable from other RBPs beyond composition (0.726 against 0.710). Spearman between centred cosine and 5-mer profile similarity is at most 0.098 (TF-TF) and not above zero for TF-RBP pairs. Profiles pass the known-consensus control (21 of 24 TFs). Ridge prediction of a profile for a held-out domain group: per-protein r 0.066 (ChIP-seq, layer 9) and 0.049 (eCLIP, layer 18).
Decision rule stated before the run: none for the protein map (exploratory). Limits: repeat-driven profile similarity (CA repeats), 4 proteins with both profiles, p-values not corrected for 34 layers.

### Genomic overlap of ENCODE ChIP-seq and eCLIP peaks for the 39 proteins with both assays (script 83, 2026-11-26)
Hypothesis: the ChIP-seq peaks of an RBP overlap its own eCLIP peaks more than the eCLIP peaks of other RBPs, and proteins with similar ESM-2 embeddings have more similar overlap.
Data: ENCODE GRCh38, 89 ChIP-seq IDR-thresholded peak files and 67 eCLIP peak files (CLIPper), cell lines HepG2 and K562. Jaccard of merged intervals, null = Jaccard with the eCLIP sets of the other proteins in the same cell line.
Result: details in [`docs/ENCODE_MAP.md`](docs/ENCODE_MAP.md). Own pair ranks first in 1 of 22 (HepG2) and 0 of 28 (K562) cases, median rank 18 of 33 and 13 of 32 after removing the set-size effect. Spearman with the centred cosine (layer 21) -0.027 (HepG2) and -0.069 (K562) after size adjustment (raw -0.202 in K562, a size artefact). TARDBP in HepG2 has size-adjusted z 3.5 (rank 1 of 33), without correction for 22 tests. The hypothesis is not supported.
Limits: eCLIP peaks not filtered by reproducibility, the preferred or largest file per experiment, 22 and 28 own pairs.

### Genomic overlap of all TF and RBP pairs in K562 and HepG2 (script 83 overlap_all, 2026-11-26)
Hypothesis: TF and RBP pairs with similar ESM-2 embeddings (centred cosine) have more overlapping ENCODE peaks.
Data: 1,413 ENCODE GRCh38 peak files, 352 TF ChIP-seq sets and 139 eCLIP sets in K562 (48,926 pairs), 552 and 105 in HepG2 (57,955 pairs). Jaccard of merged intervals, size-adjusted by centring log Jaccard over rows and columns.
Result: details in [`docs/ENCODE_MAP.md`](docs/ENCODE_MAP.md). Spearman with the centred cosine after the adjustment +0.007 to +0.031 (layers 0, 18, 21, 33, both cell lines), raw values change sign between the cell lines. The hypothesis is not supported in practical terms: the correlations are significant only because of the number of pairs and explain under 0.1% of the rank variance.
Literature check of the flagged proteins: 5 of 10 TF-labelled proteins with a high RBP-likeness score have published RNA-binding evidence of at least medium strength (search snippets only, identifiers not verified).

### Sequence-only baselines on PRA310 and PRA201 (script 84, 2026-11-26)
Hypothesis: a large part of the published correlations for protein-RNA binding free energy on PRA310 and PRA201 is reachable with sequence-only baselines, in particular on folds in which validation proteins have training homologs.
Data: tables and fold assignments of the HARP-RPA authors (310 and 201 complexes), five folds, PCC and SCC mean over folds. Models: nearest training protein by MMseqs2 (k 1 and 3), nearest RNA, ridge on RNA 3-mers and amino-acid composition. Not tracked in git (data licence not stated).
Result: details in [`docs/AFFINITY_PRA310.md`](docs/AFFINITY_PRA310.md). PRA310 benchmark folds: nearest protein PCC 0.306, ridge 0.23 to 0.30 (published frozen-embedding MLP 0.300, HARP-RPA 0.621). Protein identity below 50%: nearest protein 0.345 (HARP-RPA 0.587). Free-energy-stratified folds, where 27% of the validation complexes have an identical training protein: nearest protein 0.562 (F3Affinity 0.559, CoPRA without pretraining 0.575, HARP-RPA 0.661). A gap of about 0.3 PCC to the structure-based methods remains on the benchmark folds.
Limits: five folds of 54 to 72 complexes, sd between folds 0.1 to 0.2, the file PRA310_S.csv identified with the label-stratified split by fold size only.

## Shortcut controls on the cross-protein-negative probe (script 109, 2026-12-30)
Hypothesis: the probe (same RNA, positive protein A against a negative partner protein B of the same source) is neutral to protein-only and RNA-length scores, so that AUROC above 0.5 needs binding information. Reason for the check: a review of `scripts/53` found that positives are drawn per protein in proportion to their count and the partner protein uniformly, and that `selex_rbns` pools assays with RNA of 20 and 40 nt.
Data: `data/benchmarks/{v3a,v3b}_cross_neg/cross_neg_probe/test.tsv` (79,996 and 77,396 rows, 55 and 63 proteins). Scores without a model: in-sample positive rate of the protein, RNA length, in-sample label rate of the RNA, and the match of the RNA length with the most frequent positive length of the protein (`selex_rbns`).
Result: RNA length and RNA rate score 0.500 as intended (the pairs share the RNA). The protein positive rate scores 0.593 (v3a) and 0.597 (v3b), 0.565-0.638 per source. The length match scores 0.689 (v3a) and 0.675 (v3b) on `selex_rbns`: 18% of the positives and 55% (v3a) or 53% (v3b) of the negatives have another length than the mode of the positives of their protein. File: `results/probe_controls/probe_controls.json`.
Limits: the protein rate is an in-sample upper bound, a model reaches it only if it recognises the protein or its assay. The shortcut does not change the ranking of models on the same probe but raises all AUROCs and weakens the statement that probe AUROC above 0.5 reflects the interaction. The probe was not rebuilt and the models were not rescored.

## Probe v2 and cluster-level intervals for the nearest-protein baseline (scripts 110, 111, 114, 2026-12-30)
Hypothesis: with a probe in which the protein positive rate and the match of RNA length and protein carry no information, the nearest-protein baseline still scores above the RNA prior, and an interval that resamples whole clusters keeps that difference away from 0.
Data: v3b test split, probe v2 (12,550 pairs, 63 proteins, 35 clusters, 39 percent measured non-binders, 61 percent absent pairs in SELEX and RBNS). Gate set before the build: protein rate oracle and length match at most 0.53. Result of the gate: 0.507 and 0.500 (passed). The v3a probe v2 (12,154 pairs) gave 0.508 and 0.504.
Result: nn1 0.651 (cluster 95% interval 0.461 to 0.804), nn3 0.629 (0.501 to 0.744), RNA prior 0.500. nn1 minus prior +0.151 (-0.039 to +0.304, no difference claimed), nn3 minus prior +0.129 (+0.001 to +0.244). By anchor stratum nn1 scores 0.654 (30-50%, 10,558 pairs), 0.615 (below 30%, 958 pairs), 0.608 (no hit, 863 pairs), 0.614 (50-70%, 171 pairs) and the prior 0.500 in each. With strata by the protein of each row (script 59 style) the prior scores 0.235 and 0.632 in two strata, so earlier identity-bin tables are not RNA-neutral. On the old v3b probe the paired-free cluster interval of nn1 was 0.532 to 0.711 (difference to the prior -0.006 to +0.228).
Limits: 35 clusters, one seed of the probe draw, the negatives of SELEX and RBNS are absent pairs and not measured non-binders, the nn scorers were chosen in the earlier work with the test sets in view. Files: results/cluster_bootstrap/, results/probe_v2/, results/knn_baseline/v3b_probe2_summary.json. Protocol of further tests: docs/HYPOTHESIS_TESTS.md.



## In vivo (eCLIP only) track with cluster split and paired probe (script 118, 2026-12-30)
Hypothesis: the nearest-protein baseline and RNA-only models behave on a stand-alone eCLIP set as on in vitro data. Reason: the ideas of the RPIembeddor2 notes were tested on in vitro data only, and the thesis behind them reports eCLIP results (protein-disjoint 0.59-0.72, RNA-disjoint 0.82-0.95, RNA-only CNN 0.906 on random negatives).
Data: `fixlen_151_all.tsv` (173 proteins, 101,012 rows). Protein clusters as script 58 (133 train, 16 val, 24 test proteins, 22 test clusters), test and val RNAs removed when they occur in train. Gate set before the build: protein rate oracle of the probe at most 0.53, result 0.502 (7,143 pairs, partner of the same cell line, all negatives absent pairs).
Result (24 test proteins): genomic negatives RNA prior 0.788, nn1 0.783, nn3 0.791. Negatives from other proteins (within split) RNA prior 0.501, nn1 0.527, nn3 0.539. Probe RNA prior 0.500, nn1 0.526 (cluster interval 0.499-0.556), nn3 0.536 (0.501-0.574), difference nn3 minus prior +0.036 (+0.001 to +0.074). Test identity bins: 15 no hit, 1 below 30%, 5 at 30-50%, 3 at 50-70%. By anchor stratum nn1 scores 0.611 at 30-50% (1,954 pairs) and 0.492 without hit (4,028 pairs).
Limits: 24 test proteins, one split seed, the project table has 50,506 positives against 736,347 in the thesis, absent pairs as negatives, the nn scorers were chosen earlier with eCLIP test sets in view. Files: data/benchmarks/eclip_invivo (not tracked), results/knn_baseline/eclip_invivo_*, results/cluster_bootstrap/eclip_invivo_probe_nn.json, results/probe_v2/eclip_invivo_nn_anchor_strata.json. Protocol: docs/HYPOTHESIS_TESTS.md section 2b and 4b.

## Shortcut baselines on the public RNAInterAct set (script 119, 2026-12-30)
Hypothesis: on the RNA-family-disjoint test set of RNAInterAct a model that sees one molecule only stays near 0.5, so the pair carries the label. Pre-stated reading: a single-molecule baseline above 0.65 marks a shortcut.
Data: public archive of the RPIembeddor paper (train 109,475 rows with 35,827 positives, test 12,742 rows with 4,912 positives, 126 test RNA families, no test RNA occurs in train). Features: RNA 1-3-mer frequencies, protein composition with reduced dipeptide classes, logistic regression.
Result: RNA only 0.543 (95% interval over RNA families 0.502 to 0.629), protein composition only 0.502 (0.500 to 0.504), both 0.545 (0.503 to 0.630). The positive rate of the protein in the training set as score gives 0.733 (0.670 to 0.799), and 99.98 percent of the test rows have a protein sequence that is in train.
Reading: composition features carry no label, but protein identity does. A model that memorises proteins reaches about 0.73, which is above the 0.65 threshold. The thesis reports MLP 0.912 and RPIembeddor values on its regenerated copy, those need the same control.
Limits: one split of the public archive, the thesis copy has another split, the protein rate uses all train rows of a protein. File: results/rnainteract_baselines/summary.json.

## Split gap with composition features on the in vivo track (script 120, 2026-12-30)
Hypothesis (T2): the thesis gap between an RNA-disjoint eCLIP split (0.82 to 0.95) and a protein-disjoint split (0.59 to 0.72) needs foundation-model embeddings or interaction modelling. Decision rule set before the run: the gap is reproduced by simple features if the MLP on cross-protein negatives scores at least 0.10 higher on the RNA-disjoint split.
Data: eCLIP track of script 118 (protein-cluster split, 24 test proteins) and an RNA-disjoint split of the same table (RNAs hashed 70 / 15 / 15 percent, all 173 proteins in every split). Features: RNA 1-3-mer frequencies, protein composition with reduced dipeptide classes. Logistic regression and an MLP (256, 128), 3 seeds.
Result (test AUROC, MLP seed mean with range, interval of the seed mean by protein bootstrap): RNA-disjoint genomic 0.866 (0.864 to 0.868), cross-protein negatives 0.768 (0.764 to 0.773, interval 0.772 to 0.811). Protein-cluster genomic 0.773 (0.745 to 0.793), cross-protein negatives 0.512 (0.501 to 0.519, interval 0.472 to 0.555). Logistic regression: RNA-disjoint cross-protein 0.503, protein-cluster 0.500. Gap on cross-protein negatives 0.256, decision: gap reproduced.
Reading: a model without any foundation-model embedding recognises the 173 proteins by their composition and learns protein-specific RNA preferences for seen proteins (0.768), and has nothing to transfer to unseen clusters (0.512). The large RNA-disjoint values of the thesis therefore measure seen-protein learning, not generalisation. On genomic negatives the RNA-only logistic regression already reaches 0.77 to 0.79 on both splits.
Limits: one split seed, the project table has 50,506 positives against 736,347, composition features only. File: results/eclip_invivo_baselines/summary.json.

## Full comparison tables of script 69 from the VM (copied 2026-12-31)
The tracked `results/v3b_report/v3b_{probe,standard}.{json,txt}` were a partial local run (nn1 and prior only). The VM files hold ten scorers and replace them. Protein bootstrap, 300 resamples, seed-42 single runs of V2, V4 and the frozen heads.
Old v3b probe (63 proteins), AUROC [95% interval]: nn1 0.627 [0.566, 0.689], RNA prior 0.500 [0.457, 0.538], V2 0.527 [0.498, 0.557], V4 0.559 [0.527, 0.587], frozen RNA head 0.500, protein head 0.507, concat 0.528 [0.485, 0.571], bilinear std 0.551 [0.508, 0.593], bilinear xneg 0.570 [0.522, 0.622], hybrid joint 0.557 [0.511, 0.604], stack 0.630 [0.567, 0.691]. Differences to nn1: V2 -0.100 [-0.176, -0.029], V4 -0.068 [-0.147, 0.000], bilinear xneg -0.057 [-0.117, -0.001], hybrid -0.070 [-0.127, -0.022]. No single model exceeds nn1 on the probe.
v3b standard test (64 proteins): nn1 0.676 [0.610, 0.754], prior 0.591, frozen RNA head 0.652, protein head 0.506, concat 0.610, bilinear std 0.659 [0.618, 0.709], bilinear xneg 0.548, hybrid 0.533, stack 0.676. The RNA head (0.652) is within 0.024 of nn1 on the standard test, so the standard test measures RNA composition plus protein prior, not interaction.
Limits: one seed per neural scorer, protein (not cluster) bootstrap, old probe with shortcuts (`scripts/109`). The same scorers on probe v2 are in stage C of `docs/VM_COMMANDS_2026-12-31.md`.

## Frozen heads on probe v2 (stage C of the hypothesis tests, VM run 2027-01-01, analysis 2027-01-01)
Hypothesis: frozen ESM-2 (layer 33) and RNA-FM heads exceed the RNA prior and the nearest-protein baseline on a probe without the protein-rate and length shortcuts. Decision rule (docs/HYPOTHESIS_TESTS.md section 2): a head beats nn1 only if the paired cluster interval of the difference excludes 0.
Data: probe v2 of the v3b test split (12,550 pairs, 63 proteins, 35 anchor clusters, MD5 equal on the VM and locally). Heads `rna`, `protein`, `concat`, `bilinear` (ordinary labels) and `bilinear` with cross-protein-negative training (xneg), seeds 42, 0, 1, script 67 with default settings, 15 runs. Scores are the mean probability over the three seeds, intervals resample anchor clusters (script 111, 1,000 resamples).
Result, AUROC of single seeds (42, 0, 1) and of the seed-mean score: RNA head 0.500, 0.500, 0.500. Protein head 0.500, 0.501, 0.499. Concat 0.526, 0.552, 0.523 (mean score 0.536, cluster 0.510-0.576). Bilinear ordinary labels 0.497, 0.478, 0.523 (0.496, 0.440-0.591). Bilinear xneg 0.550, 0.526, 0.517 (0.539, 0.503-0.605). Nearest-protein on the same rows: nn1 0.651 (0.471-0.815), nn3 0.629 (0.509-0.750), RNA prior 0.500.
Differences (cluster interval): bilinear xneg minus prior +0.039 (+0.003 to +0.105), concat minus prior +0.036 (+0.010 to +0.076), bilinear ordinary minus prior -0.004 (-0.060 to +0.091). Against nn1: xneg -0.112 (-0.277 to +0.056), concat -0.115 (-0.267 to +0.049), bilinear ordinary -0.155 (-0.306 to -0.008). Decision: no frozen head beats nn1, xneg and concat exceed the RNA prior by 0.04 at the edge of the interval, the ordinary bilinear head does not.
By anchor stratum (bilinear xneg mean score): 0.530 at 30-50% identity (10,558 pairs), 0.542 at 50-70% (171 pairs), 0.464 below 30% (958 pairs), 0.712 without hit (863 pairs from 5 proteins, not reliable).
Reading: on the old probe the same heads reached 0.551 to 0.570 (seed 42, `results/v3b_report/v3b_probe.json`), so 0.02 to 0.03 of it came from the shortcuts of script 109. The RNA head and the protein head sit at 0.500 on both probes. With the shortcuts removed, the frozen ESM-2 plus RNA-FM heads carry at most a weak protein x RNA signal for new protein clusters, and nearest-protein transfer (0.651) remains the strongest score.
Limits: one split, 35 clusters, xneg heads trained with default settings (no tuning, H5), absent pairs in SELEX and RBNS negatives, seeds not independent of the split. Files: results/v3b_frozen_p2/ (results.json, scores_probe, _mean), results/cluster_bootstrap/v3b_probe2_*_mean3.json, results/probe_v2/v3b_frozen_xneg_mean3_anchor_strata.json.

## Are the foundation-model embeddings needed? Ablation on probe v2 (stage D, H10, T4, run 2027-01-01)
Hypothesis: replacing RNA-FM or ESM-2 vectors by composition features, or by random vectors, does not change the AUROC on probe v2. Decision rule written in the header of `scripts/113`: an embedding is judged needed if the mean AUROC of the original exceeds that of the replacement by more than the larger of the seed standard deviation and the cluster half width of the difference. The random-vector runs must score about 0.5.
Data: probe v2 of v3b (12,550 pairs, 63 proteins), script 67 head `bilinear` with cross-protein-negative training, 3 seeds (42, 0, 1), same settings as the reference run `bilinear_xneg` of stage C (0.539, cluster 0.503-0.605). Replacements: RNA 1-3-mer frequencies (84 dims), fixed random RNA vectors (640), protein composition plus reduced dipeptide classes (29), fixed random protein vectors (1280). Seed-mean scores, 1,000 cluster resamples (script 111).
Result, AUROC of the seed-mean score (cluster interval), single seeds in brackets: RNA 1-3-mers 0.560 (0.534-0.603) [0.569, 0.521, 0.573]. Random RNA vectors 0.501 (0.330-0.711) [0.501, 0.500, 0.499]. Protein composition 0.458 (0.353-0.582) [0.470, 0.464, 0.449]. Random protein vectors 0.543 (0.492-0.573) [0.551, 0.543, 0.523].
Differences to the full model (0.539): RNA 1-3-mers +0.022 (-0.014 to +0.048), random RNA -0.038 (-0.205 to +0.178), protein composition -0.080 (-0.190 to +0.038), random protein +0.004 (-0.089 to +0.051). Differences to the RNA prior: RNA 1-3-mers +0.060 (+0.034 to +0.103), random protein +0.043 (-0.008 to +0.073), full model +0.039 (+0.003 to +0.105).
Decision: RNA-FM is not needed, 1-3-mer frequencies are not worse (+0.022) and exceed the RNA prior. The ESM-2 vectors are not shown to be needed: composition is not distinguishable from the full model, random vectors reach the same AUROC (+0.004), so the weak +0.04 of the full model over the RNA prior is within what fixed random protein vectors give. The random RNA control passes (0.501), the random protein control gives 0.543, whose interval (0.492-0.573) contains 0.5.
Limits: random vectors are one fixed draw (hash of the sequence), so their AUROC has the protein-level noise of 63 proteins (about 0.04), seeds share that draw, one split, default head settings. Files: results/v3b_ablation/ (results.json, scores_probe, _mean), results/cluster_bootstrap/v3b_probe2_ablation_*_mean3.json.

## Do substitutions inside RNA-binding domains move the ESM-2 embedding more than substitutions outside? (stage E, script 112, E1, run 2027-01-01)
Hypothesis: k substitutions inside the RNA-binding Pfam domain displace the mean-pooled embedding more than k substitutions outside it, in proteins with an RNA-binding domain. Decision rule written in the header of `scripts/112` before the run: supported if at layers 21 and 33 the median per-protein delta (domain minus outside) is above 0 with Holm p < 0.01, the delta exceeds the layer-0 delta (bootstrap interval of the difference excludes 0), and the random-segment control (shuffled minus outside) has an interval that contains 0.
Data: 169 of the 175 RBPZoo constructs with a domain table (6 dropped: longer than 1,022 residues or too few residues outside the domain), 20 mutants per condition and protein, 3 substitutions each, outside positions matched to the residue classes of the domain positions, ESM-2 650M layers 0, 10, 21, 33, displacement = 1 minus cosine of the mutant and wild-type mean embedding.
Result (median delta, 95% protein-bootstrap interval, share of proteins with delta > 0, median domain/outside ratio): layer 0 -5e-6 (-1.4e-5 to 3e-6), 47%, 0.99. Layer 10 +2.4e-5 (1.6e-5 to 3.2e-5), 80%, 1.30, Holm p below 1e-3, above layer 0 (1.9e-5 to 4.2e-5). Layer 21 -2.0e-5 (-2.4e-5 to -1.5e-5), 24%, 0.70, Holm p below 1e-3, below layer 0. Layer 33 +1.2e-5 (2e-6 to 4e-5), 58%, 1.05, Holm p 5.4e-4, above layer 0 (4e-6 to 4.9e-5). The random-segment control is centred on 0 at all layers (layer 10: 3e-6, layer 21: 4e-6, layer 33: -5e-6).
Decision: not supported, because at layer 21 the displacement is smaller inside the domain than outside (ratio 0.70), the opposite of the hypothesis. Layer 0 behaves as the composition control should (no difference), layer 10 shows 30 percent larger displacement inside domains in 80 percent of the proteins, layer 33 only 5 percent. The layer-10 effect was not part of the decision rule and is reported as an observation, not as support.
Limits: displacements are of the order 1e-5 (mean pooling over the whole construct), domain envelopes are conditional E-value calls, 20 mutants per protein and condition, one random draw of positions per protein, RBPZoo constructs are domain-sized so the outside region is short, a displacement is not a binding effect. Files: results/embedding_perturbation/ (summary.json, per_protein.tsv).

## Frozen heads on the in vivo (eCLIP) track (stage I, run 2027-01-01)
Hypothesis: frozen ESM-2 and RNA-FM heads separate positive from negative partner proteins on the eCLIP paired probe better than the RNA prior and the nearest-protein baseline. Decision rule as in stage C: a head beats a baseline only if the paired cluster interval (anchor clusters of the eCLIP track) excludes 0.
Data: eCLIP track of script 118 (133 training proteins, 24 test proteins in 22 clusters, 7,143 probe pairs), embeddings of the 173 proteins (ESM-2 layer 33, proteins longer than 1,022 residues cut) and 99,129 RNAs (RNA-FM), script 67 heads rna, concat, bilinear (ordinary labels) and bilinear with cross-protein-negative training (xneg), trained on genomic or cross-protein negatives, seeds 42, 0, 1 (24 runs). The xneg sampler takes partners from all training proteins, cell line not matched. The xneg runs use positives only, so they are the same runs for both negative types.
Probe AUROC of the seed-mean score (single seeds): RNA head 0.500 (0.500 in all seeds). Trained on genomic negatives: concat 0.551 (0.557, 0.546, 0.544), bilinear 0.551, bilinear xneg 0.585 (0.584, 0.573, 0.581). Trained on cross-protein negatives: concat 0.577 (0.560, 0.587, 0.560), bilinear 0.557 (0.543, 0.558, 0.551). Baselines on the same probe: RNA prior 0.500, nn1 0.526, nn3 0.536.
Differences (cluster interval): bilinear xneg minus RNA prior +0.085 (+0.019 to +0.154), minus nn1 +0.060 (0.000 to +0.119), minus nn3 +0.050 (-0.015 to +0.122). Concat (cross-protein training) minus prior +0.077 (+0.029 to +0.131), minus nn1 +0.051 (+0.005 to +0.108), minus nn3 +0.041 (-0.011 to +0.102). Bilinear ordinary labels (cross-protein training) minus prior +0.057 (-0.005 to +0.120), no difference claimed to either baseline.
By anchor stratum (xneg mean score): 0.702 at 30-50% identity to a training protein (1,954 pairs), 0.580 at 50-70% (973 pairs), 0.483 below 30% (188 pairs), 0.541 without hit (4,028 pairs).
Own standard test (24 proteins): trained on genomic negatives the RNA head reaches 0.857 and concat and bilinear 0.858 (RNA composition alone, logistic regression 0.793, MLP 0.773). Trained on cross-protein negatives: RNA head 0.496, concat 0.577, bilinear 0.559, bilinear xneg 0.586.
Decision: on the eCLIP probe the frozen heads exceed the RNA prior by 0.05 to 0.09 (interval excludes 0 for xneg, concat with cross-protein training and concat with genomic training) and nn1 by 0.05 to 0.06 at the edge of the interval. The signal sits in proteins with a 30-50% identity homolog in training (0.702), not in those without hit (0.541) or below 30% (0.483). The genomic-negative standard test is solved by RNA composition (RNA head 0.857) and does not measure interaction.
Limits: 24 test proteins and 22 clusters, one split, default head settings, the project table has 50,506 positives against 736,347 in the thesis, cell line not matched in xneg, proteins longer than 1,022 residues truncated. Files: results/eclip_invivo_frozen/ (results.json, scores_probe, _mean), results/cluster_bootstrap/eclip_invivo_probe_*_mean3.json, results/probe_v2/eclip_invivo_frozen_xneg_anchor_strata.json.

## Affinity ranking with V2 and V4 checkpoints (stage F, H9, run 2027-01-01)
Hypothesis: the score of a V2 or V4 checkpoint orders the RNAs of one protein by measured pKd. Decision rule in the header of `scripts/116`: permutation p below 0.05, at least two thirds of groups with positive rho, and a pooled z above the best control by more than the half width of its null interval.
Data: literature Kd table (6 groups, 52 rows: FASTK MST 25 rows, RBM15 filter dot blot, IGF2BP3 EMSA, ZBP1 KH4 and KH3 ITC, IGF2BP1 EMSA), v2_v3b_seed42 and v4_v3b_seed42 checkpoints, 2,000 permutations.
Result: RNA length pooled z 0.217 (p 0.074), GC 0.155 (p 0.181). V2 z 0.510, p 0.002, 4 of 6 groups with rho > 0 (0.31, 0.50, 0.86, -0.40, 1.00, -0.80), excess over the best control 0.293 against a null half width of 0.346. V4 z 0.279, p 0.054, 5 of 6 groups positive (0.09, 0.26, 0.86, 0.40, -0.40, 0.80), excess 0.062 against 0.337.
Decision: not supported for both. V2 meets p and the group share but its excess over the length control (0.293) is below the null half width (0.346). V4 has p 0.054. FASTK carries 22 of 47 weight units, so the result depends on one group.
Limits: 6 groups and 52 rows, groups with 3 to 8 RNAs give rho of 1.0 or -0.8 by chance, a model trained on binary labels is not calibrated for affinity, one seed of each checkpoint, the test proteins of the literature table may be in the training set of the checkpoints (not checked). Files: results/affinity_rank_check/.

## Ablation of the foundation-model embeddings on the in vivo track (stage J, H10, T4, run 2027-01-01)
Hypothesis and decision rule as in the in vitro ablation (header of `scripts/113`): an embedding is needed if the full model exceeds the replacement by more than the larger of the seed standard deviation and the cluster half width of the difference, and the random-vector runs score about 0.5.
Data: eCLIP paired probe (7,143 pairs, 24 test proteins, 22 clusters), head `bilinear` with cross-protein-negative training, 3 seeds, replacements of script 113 built from the eCLIP embeddings of stage I. Reference: full ESM-2 and RNA-FM model 0.585 (cluster 0.519-0.654).
Result, AUROC of the seed-mean score (cluster interval), seeds in brackets: RNA 1-3-mers 0.574 (0.510-0.651) [0.557, 0.591, 0.553]. Random RNA vectors 0.502 (0.414-0.600) [0.501, 0.504, 0.501]. Protein composition 0.528 (0.451-0.614) [0.522, 0.534, 0.525]. Random protein vectors 0.490 (0.447-0.529) [0.503, 0.505, 0.467].
Differences to the full model: RNA 1-3-mers -0.011 (-0.054 to +0.035), random RNA -0.083 (-0.183 to +0.032), protein composition -0.058 (-0.161 to +0.070), random protein -0.095 (-0.190 to -0.012). Differences to the RNA prior: RNA 1-3-mers +0.074 (+0.010 to +0.151), protein composition +0.028 (-0.049 to +0.114), random protein -0.010 (-0.053 to +0.029).
By anchor stratum: RNA 1-3-mers 0.712 at 30-50% identity (full model 0.702), protein composition 0.585 at 30-50%.
Decision: RNA-FM is not needed in vivo either, 1-3-mer frequencies give the same AUROC and the same stratum profile (0.712 at 30-50%). The ESM-2 vectors are needed relative to random vectors (+0.095, the interval excludes 0, larger than the seed standard deviation 0.022 and about equal to the half width 0.089 of the difference) but not relative to protein composition (+0.057, inside an interval of half width 0.12), so the protein signal is not shown to exceed what composition gives. Both random controls pass (0.502 and 0.490).
Compared with the in vitro probe v2: there the random protein vectors reached the full model (+0.004), here they are 0.095 below it. The in vivo signal depends on the protein vectors carrying similarity between proteins, and the eCLIP probe has 24 proteins of which 8 have a 30-70% identity homolog in training.
Limits: 22 clusters, one split, default head settings, random vectors are one fixed draw, the xneg runs do not match cell lines. Files: results/eclip_invivo_ablation/ (results.json, scores_probe, _mean), results/cluster_bootstrap/eclip_invivo_ablation_*_mean3.json.

## Per-protein CNNs against single models on the eCLIP track (script 122, H2, run 2027-01-01)
Hypothesis: a single model trained on all proteins matches protein-specific one-hot CNNs on held-out RNAs of seen proteins. Decision rule set before the run: the single model is competitive if the upper end of the bootstrap interval of the mean paired difference (CNN minus single model) is below 0.02.
Data: eCLIP table `fixlen_151_all.tsv`, RNA-disjoint split (RNAs hashed 70 / 15 / 15 percent, all 173 proteins in every split), negatives are positives of other proteins within the split (thesis style). 173 CNNs of the thesis architecture (conv blocks 64, 96 and 128, dense 256, Adam 1e-3, patience 10), trained on CPU in 45 minutes. Single model: MLP (256, 128) on RNA 1-3-mer frequencies and protein composition, and a logistic regression on RNA 1-3-mers without protein information.
Result (mean over 173 proteins, median in brackets): per-protein CNN 0.761 (0.772), single MLP 0.742 (0.743), RNA-only single model 0.500 (0.510). Paired difference CNN minus single MLP +0.019, bootstrap interval +0.006 to +0.031. Pooled single MLP 0.768. Spearman correlation of the CNN AUROC with the number of training rows 0.22.
Decision: the single model is not shown to be equal, the upper end of the interval (+0.031) exceeds 0.02. The mean difference (0.019) is just below the margin, and the per-protein models are better by 0.006 to 0.031, with a single composition MLP and no foundation model.
Comparison with the thesis: its 173 per-protein CNNs reach mean 0.873 (median 0.895). Here 0.761. The project table has 50,506 positives (about 290 per protein, 580 rows with negatives) against 736,347 in the thesis (about 4,250 per protein), and the CNN AUROC rises with the number of rows (rho 0.22), so the lower value is consistent with the smaller table and is not a contradiction. It is not verified that the thesis CNN settings (kernel size, pooling, dropout) equal those chosen here.
Limits: one split seed, one seed per CNN, CPU training, kernel size 8 and pooling chosen without tuning, the comparison single model is a composition MLP and not a foundation-model head, per-protein models cannot be applied to unseen proteins (protein-cluster split: not applicable). Files: results/per_protein_cnn/summary.json, per_protein.tsv.

