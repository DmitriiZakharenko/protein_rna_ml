# Results index

Each line gives the number, what it measures, and the file it comes from. Statuses follow `EXPERIMENT_LOG.md`. A result stated without an interval is a point estimate. Corrections of 2026-12-29 and 2026-12-30 are included.

## In vitro generalisation (v3a, v3b)

| Result | Source |
|---|---|
| V2 on v3a test AUROC 0.813, V4 0.829 +- 0.009 (3 seeds). v3a has 62% of test proteins at >= 50% identity to training | `results/phase3b_summary.json`, `README.md` |
| v3b (cluster split): 3% of test proteins at >= 50% identity by best local hit, but 86% have a hit at >= 30% with low coverage | `results/homology_audit/v3b_test_summary.json` |
| Nearest-protein baseline on the old v3b probe 0.627 (protein bootstrap [0.57, 0.68], cluster interval 0.532 to 0.711 without pairing) | `results/knn_baseline/v3b_summary.json`, `results/cluster_bootstrap/v3b_probe_nn1_vs_prior.json` |
| Frozen ESM-2 and RNA-FM bilinear head on v3b probe 0.531 +- 0.027 (ordinary labels), 0.559 +- 0.010 (cross-protein negatives), 3 seeds. Score files are on the VM | `README.md`, `EXPERIMENT_LOG.md` |
| Full comparison on the old v3b probe, seed 42: nn1 0.627 [0.566, 0.689], V2 0.527, V4 0.559, bilinear xneg 0.570 [0.522, 0.622], stack 0.630. Standard test: nn1 0.676, frozen RNA head 0.652 | `results/v3b_report/v3b_probe.json`, `v3b_standard.json` |

## Probe shortcuts (2026-12-30)

| Result | Source |
|---|---|
| Old probe: in-sample protein positive rate scores AUROC 0.593 (v3a) and 0.597 (v3b), RNA length match in `selex_rbns` 0.689 and 0.675 | `results/probe_controls/probe_controls.json` |
| Probe v2: protein rate oracle 0.507, length match 0.500, 12,550 pairs (v3b) | `data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/build_summary.json` |
| Probe v2: nn1 0.651 (cluster interval 0.461 to 0.804), nn3 0.629 (0.501 to 0.744), RNA prior 0.500. nn1 minus prior +0.151 (-0.039 to +0.304) | `results/cluster_bootstrap/v3b_probe2_nn.json` |
| Frozen ESM-2 and RNA-FM heads on probe v2, 3 seeds: bilinear xneg 0.539 (cluster 0.503-0.605), concat 0.536, bilinear ordinary 0.496, RNA head 0.500, protein head 0.500. Against the RNA prior +0.039 (xneg), against nn1 -0.112 (interval contains 0) | `results/v3b_frozen_p2/_mean/per_seed_auroc.json`, `results/cluster_bootstrap/v3b_probe2_*_mean3.json` |
| Ablation on probe v2 (bilinear xneg, 3 seeds): RNA 1-3-mer frequencies 0.560, random RNA vectors 0.501, protein composition 0.458, random protein vectors 0.543, full ESM-2 and RNA-FM model 0.539. RNA-FM not needed, ESM-2 not shown to be needed | `results/v3b_ablation/_mean/per_seed_auroc.json`, `results/cluster_bootstrap/v3b_probe2_ablation_*_mean3.json` |
| Embedding displacement by substitutions in RNA-binding domains against outside (169 proteins): layer 10 ratio 1.30, layer 21 ratio 0.70 (reversed), layer 33 ratio 1.05, layer 0 0.99. Hypothesis not supported by the pre-set rule | `results/embedding_perturbation/summary.json` |
| In vivo (eCLIP) frozen heads, paired probe, 3 seeds: bilinear xneg 0.585 (cluster 0.519-0.654), concat cross-protein training 0.577, RNA head 0.500. Minus RNA prior +0.085 (xneg). Strongest at 30-50% identity (0.702) | `results/eclip_invivo_frozen/_mean/summary.json`, `results/cluster_bootstrap/eclip_invivo_probe_*_mean3.json` |
| Affinity ranking, literature Kd, 6 groups: V2 z 0.510 (p 0.002), V4 z 0.279 (p 0.054), best control 0.217. Not supported by the preset rule | `results/affinity_rank_check/v2_s42.json`, `v4_s42.json` |
| Ablation in vivo (eCLIP probe, bilinear xneg, 3 seeds): RNA 1-3-mers 0.574, random RNA 0.502, protein composition 0.528, random protein 0.490, full model 0.585. ESM-2 above random vectors (+0.095), not above composition | `results/eclip_invivo_ablation/_mean/per_seed_auroc.json`, `results/cluster_bootstrap/eclip_invivo_ablation_*_mean3.json` |
| Per-protein CNNs (173, RNA-disjoint eCLIP, cross-protein negatives): mean 0.761, single composition MLP 0.742, paired difference +0.019 (+0.006 to +0.031), RNA-only 0.500. Thesis reports 0.873 on a 15 times larger table | `results/per_protein_cnn/summary.json` |
| Strata by the protein of each row are not RNA-neutral (prior 0.235 and 0.632). Strata by anchor protein keep the prior at 0.500 | `results/probe_v2/v3b_nn_anchor_strata.json` |

## In vivo (eCLIP only, 2026-12-30)

| Result | Source |
|---|---|
| Cluster split of 173 proteins: 133 / 16 / 24, test proteins 15 without hit, 1 below 30%, 5 at 30-50%, 3 at 50-70% identity | `data/benchmarks/eclip_invivo/build_summary.json` |
| Genomic negatives: RNA prior 0.788, nn1 0.783. Negatives from other proteins: prior 0.501, nn1 0.527. Paired probe: prior 0.500, nn1 0.526 (0.499 to 0.556), nn3 0.536 (0.501 to 0.574) | `results/knn_baseline/eclip_invivo_summary.json`, `results/cluster_bootstrap/eclip_invivo_probe_nn.json` |
| Composition features only (no foundation model), cross-protein negatives: MLP 0.768 on the RNA-disjoint split (all proteins seen), 0.512 on the protein-cluster split. The thesis gap is reproduced without embeddings | `results/eclip_invivo_baselines/summary.json` |
| Older eCLIP benchmark: RNA-only k-mer LR 0.808 on genomic negatives, no tested model above 0.53 on cross-protein negatives | `EXPERIMENT_LOG.md` (2026-10-28) |

| RNAInterAct (public archive) RNA-family-disjoint test: RNA composition 0.543, protein composition 0.502, protein positive rate in train 0.733 (0.670 to 0.799) | `results/rnainteract_baselines/summary.json` |

## Other analyses

| Result | Source |
|---|---|
| ESM-2 layer against RNAcompete profile similarity: Spearman 0.07-0.16, no layer above layer 0 with an interval excluding 0, uncorrected for 34 layers | `results/esm_layer_profile/layer_bootstrap.tsv` |
| ENCODE protein map: RBP against TF AUROC 0.973 [0.948, 0.990] at layer 21, the best of 34 layers | `docs/ENCODE_MAP.md` |
| PRA310 sequence-only baselines: nearest protein PCC 0.306 on benchmark folds (published frozen-embedding MLP 0.300) | `docs/AFFINITY_PRA310.md` |
| Literature affinity ranking controls: RNA length pooled z 0.217 (permutation p 0.059), GC 0.155 (p 0.171), 6 groups and 52 rows | `results/affinity_rank_check/controls.json` |

## Data packages and audits

| Result | Source |
|---|---|
| `share_affinity/`: RBPZoo 176 experiments, Eukarya 244, ucRBP 667 (65 reproducible), 134 literature rows (100 numeric Kd) | `share_affinity/README.md`, `results/share_affinity_summary.json` |
| KDBI-RP audit: 627 of 640 papers read, gold table 4,252 rows, confirmed without usable Kd 486, uncertain 4,605, high-throughput 166,454. Review of 2026-12-29 found 8 unverifiable rows, 110 rows with RNA outside ACGU, duplicates and implausible Kd in the gold table, not yet changed | `docs/KD_AUDIT_STATE.md`, `NEXT_STEPS.md` |
| Phase 1: RBNS has 96 proteins (corrected from 52) | `results/phase1_summary.json` |
