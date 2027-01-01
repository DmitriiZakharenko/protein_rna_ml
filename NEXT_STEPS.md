# Next steps (state of 2026-11-26)

Tests of the ideas of the RPIembeddor2 notes, with the probe v2 and the cluster bootstrap as prerequisites, are specified in [`docs/HYPOTHESIS_TESTS.md`](docs/HYPOTHESIS_TESTS.md). Context: results so far are in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) and summarised in [`README.md`](README.md). The plan below lists the measured starting points, the planned work with a stated gate per phase, and the open checks. Each gate is a result that can fail, and the outcome is recorded in the log either way.

## Measured starting points

- Genomic-negative eCLIP benchmarks are solved from RNA composition: RNA-only k-mer LR reaches AUROC 0.808 (0.680 on the GC-matched subset).
- On the in vitro cross-protein-negative probe (RNA-only baselines 0.500), V4 reaches 0.754 +- 0.001 and V2 0.686 +- 0.015 on v3a (3 seeds). Probe AUROC follows the identity to the nearest training protein (V4: 0.525 without hit, 0.884 at 70-90%).
- The nearest-protein baseline (RNA-only k-mer LR of the most similar training proteins) reaches 0.746 [0.70, 0.79] (top-3 neighbours) on the v3a probe and 0.627 [0.57, 0.68] on the v3b probe (script 59, 200 protein resamples).
- v3b (cluster split, test proteins at >= 50% identity to training: 62% in v3a, 3% in v3b) is the test set for claims about new proteins. On the v3b probe V2 reaches 0.527 and V4 0.559 (seed 42), and the frozen ESM-2 + RNA-FM bilinear head 0.531 +- 0.027 (ordinary labels) and 0.559 +- 0.010 (cross-protein negatives, 3 seeds).
- Adding 248 TFs of ENCODE ChIP-seq (857,839 rows) changed the probe AUROC of the frozen head to 0.547 +- 0.016 (ordinary labels) and 0.535 +- 0.021 (cross-protein negatives).
- The same head on proteins seen in training reaches 0.827-0.828 probe AUROC on held-out RNAs.
- Classic RPI benchmarks: protein-only AUROC 0.964 on RPI369 (both molecules 0.974), RNA-only 0.909 on RPI488 (both 0.906), RNA-only 0.831 against 0.874 with both on RPI2241 (random 5-fold, RPISeq-style RF). CORAL component-wise folds: gradient boosting on composition features 0.654 (30/50) and 0.710 (60/80).
- ESM-2 650M layers against RNAcompete binding-profile similarity (175 proteins): Spearman 0.07-0.16, no layer above layer 0 with an interval that excludes 0 (uncorrected for 34 layers, reference layer chosen after the curve was seen).

## Phase 0: integrity of the finished experiments

| # | Task | Status |
|---|---|---|
| 0.1 | Split integrity audit (`scripts/62`) | Done: v3b has 0 shared protein names and sequences. v3a had 1 test name and 5 val sequences also in train. 69-73% of test rows share an RNA with train (assays reuse probe sets), handled by the probe |
| 0.2 | Bootstrap CIs by identity bin and Pfam family for V2 and V4 (3 seeds) on v3b and the probe | Open: V2 and V4 on v3b rest on seed 42 |
| 0.3 | Nearest-protein and PWM baselines on v3a and v3b (`scripts/59`) | Done |
| 0.4 | V2, V4 and the nearest-protein baseline in the same identity and family bins | Open for V2 and V4 seeds 0 and 1 on v3b |
| 0.5 | PaRPI: RNA-only controls and own CNNs on the 261 datasets (`scripts/63-64`) | Done. PaRPI itself was not run |
| 0.6 | Per-assay breakdown of the probe and the standard test | Done for the nearest-protein baseline (`results/v3b_report/`), open for the neural models |
| 0.7 | eCLIP: remove the 5 of 24 test proteins at >= 90% identity to v3a train (`scripts/55`) and re-report | Open |
| 0.8 | Gate: V2 and V4 on v3b compared with the nearest-protein baseline (probe 0.627, standard test 0.676) | Result for seed 42: below the baseline on the probe |

## Phase 1: comparison with published method families

1. RPISeq-style RF (RNA 4-mer, protein 3-mer in a 7-class alphabet) on the v3b standard, probe and eCLIP splits.
2. Frozen ESM-2 and RNA-FM embeddings with MLP heads on the same splits (done for ESM-2 650M layer 33 and RNA-FM, `scripts/66-67`). ProtTrans embeddings are not done.
3. Hybrid retrieval model after NPBIP: Pfam-domain alignment similarity instead of full-length identity, plus a residual learner.
4. All rows reported next to V2, V4 and the nearest-protein baseline in identity bins and Pfam families.

## Phase 2: mechanistic validation (`scripts/61`, `scripts/68`, `scripts/75`)

- Motif recovery: the measured motif of a held-out protein is the 5-mer enrichment of its positives against negatives in the test split. The predicted motif is the mean model score of every 5-mer inserted into background contexts. Metric: Spearman correlation and top-k overlap per protein, compared with the nearest-protein baseline and an RNA-only prior, by identity bin and family. Measured for V2 seed 42 on v3a: Spearman 0.221 (held-out proteins), 0.259 (training proteins), nearest-protein motif 0.446.
- RNA mutagenesis: mutating each position of the strongest positive RNAs, the importance profile is compared with the known motif positions.
- Protein mutagenesis: alanine substitution of recognition residues (RNP1 and RNP2 of RRM, GXXG loop of KH, Cys and His of CCCH) against an equal number of random residues, with shuffled-residue and disordered-tail controls.
- Gate: a model passes if its scores respond more to recognition-residue mutations than to random ones. V2 on v3a: more than random in-domain residues in 52% of held-out proteins (p = 0.84) and 65% of training proteins (p = 0.14).

## Phase 3: training objectives for the interaction

1. In-batch cross-protein negatives (same RNA, different protein). Done for V4 (`scripts/65`) and the frozen head (`xneg`). Ranking-only supervision (`scripts/67` modes `rank`, `rank_prot`) has no result yet.
2. RNA-binding-domain crop with residue-level cross-attention on ESM-2 residue embeddings.
3. Motif-profile regression: predicting the 5-mer enrichment vector of a protein (`scripts/73`, ESM-2 mean embedding: median Spearman 0.185 for ridge against 0.101 for the mean-profile prior), evaluated by motif recovery.
4. Selective prediction: reliability from identity to training proteins and family, AUROC against coverage.

## Phase 4: biological features

- RNA: RNAplfold unpaired probability per window, local structure motifs, repeat spacing, GC and low complexity. For in vivo data: icSHAPE or DMS, transcript region, splice-site distance, m6A.
- Protein: domain architecture and linker length, recognition-surface residues per family, conservation of specificity-determining residues, groove electrostatics and accessibility (AlphaFold structures), disorder and RGG boxes.
- Interaction: motif databases (ATtRACT, CISBP-RNA, RBPmap) as priors, RBNS concentration series, RBP-motif co-evolution.
- In vivo benchmark with expression-matched (TPM) and region-matched negatives and abundance covariates, evaluated by within-protein ranking on CLIPper or Skipper `enrichment_l2or` with HOMER PWM baselines.

## Phase 5: structure-derived recognition prior (Track C)

- C0 feasibility (1-2 weeks, stop criterion: no signal): PDB table of specific protein-RNA complexes (resolution <= 3.5 A, rRNA and tRNA removed, protein clusters at 30%), residue-base contacts (<= 4 A heavy atoms, stacking, hydrogen bonds), and the correlation of contact-derived base preferences with the composition of the top RBNS and SELEX k-mers for proteins that have both structure and in vitro data.
- C1 residue-base contact model (ESM-2 plus local structure to a base distribution), cluster-wise cross-validation.
- C2 register-aware composition into k-mer scores, fine-tuning on v3b with C1 pre-training, evaluated on v3b, the probe and unseen families (dsRBD, DEAD, PAZ, YTH from PRBAB and ProNAB).
- Risks: apo and holo differences, non-modular recognition in RRM and KH, non-specific PDB complexes, binding-register ambiguity.

## Phase 6: affinity, new families, validation, paper

- Affinity (probe intensity, R_max, Kd): Spearman targets. Measured with `scripts/72` on 52 v3b test proteins: nearest-protein 0.287 mean (median 0.340), protein-independent prior 0.062, own-data ridge 0.561.
- Evaluation-only sets for PRBAB, ProNAB and UTexas families absent from v3a.
- Prospective experimental validation of 3-5 predictions for proteins outside the training families (collaboration).
- Two paper framings: an audit and benchmark (homology and family-stratified evaluation, cross-protein negatives, RNA-only and nearest-protein baselines), and a method if it exceeds the nearest-protein baseline in the identity bins below 50% on v3b and passes the mutagenesis gate.
- Related work to read in full: NPBIP (2026), the protein-diversity mRNA-protein benchmark (J. Cheminformatics 2026), PaRPI (2025), ZeRPI (2025), IRIS (2025), RBPsuite 2.0 (2025).

## Data sources to extend coverage

The training set has about 500 proteins in 160 homology clusters, dominated by RRM and KH (v3a train: RRM 279, KH 37, CCCH 17). Candidates, with availability and sizes still to be verified:

- In vitro: PRBAB and ProNAB (evaluation-only families dsRBD, DEAD, PAZ, YTH, 3-6 proteins each), more RNAcompete, RBNS and HTR-SELEX proteins outside RRM and KH.
- In vivo: ENCODE eCLIP (done), POSTAR3 and CLIPdb (PAR-CLIP, iCLIP, HITS-CLIP) for non-RRM RBPs.
- Motif resources as weak labels or evaluation: ATtRACT, oRNAment, CISBP-RNA (motifs partly inferred by homology, which overlaps with the homology controls of v3b).
- Structure: PDB protein-RNA complexes for Track C, AlphaFold and RoseTTAFoldNA models.
- Affinity: ProNAB, PRA310, RNAcompete intensities, RBNS R-values.

Check of the suggested sources (POP-seq, NPBIP, RBPtool, ProRB, OmniBioTE, ProNAB, dbAMEPNI, DMS of DNA- and RNA-binding proteins) with verdicts, extracted tables and open requests: [`docs/SOURCES_AND_IDEAS_CHECK.md`](docs/SOURCES_AND_IDEAS_CHECK.md).

Rule: a new source is first an evaluation-only set split by cluster, and is used for training afterwards.

## Publication structure

**Part A, audit and benchmark (new proteins).** Evidence in hand: homology-stratified audit, cluster split v3b, nearest-protein and RNA-only baselines, composition-neutral cross-protein probe, seen-protein control (0.827) against unseen clusters (0.53-0.63), frozen-embedding heads, hybrid and stacking, motif-profile regression, shortcut audit of RPI benchmarks and CORAL folds. Remaining: second and third seeds of V2 and V4 on v3b, report assembly, optional Track C pilot.

**Part B, known RBPs: binding prediction, variant effects, disease.** Per-protein in vivo models work without cross-protein transfer (protein-free CNN 0.888 median AUROC on 17 PaRPI HeLa datasets, 0.791 on all 261). Steps with gates:

- B0: recompute the CNN with the epoch selection of the published PaRPI code to measure how much of the 0.035-0.045 gap (HeLa) is protocol.
- B1: label quality (replicate concordance, continuous log2 enrichment target, eCLIP against PAR-CLIP and iCLIP covariate).
- B2: features (RNAplfold, icSHAPE, transcript region with region-matched negatives, positional k-mers, sliding windows). The reverse-transfer test showed that 1-4-mer frequencies miss motifs such as the PUM1 8-mer.
- B3: variant effect as in silico mutagenesis delta score per RBP, compared with k-mer and PWM delta-LLR and published tools on independent sets (allele-specific binding, RBP-QTL, UTR and splicing MPRAs, ClinVar non-coding variants). Gate: exceeds PWM delta-LLR with CI on at least one independent set.
- B4: disease link by enrichment of predicted RBP-disrupting variants in RBP-disease gene sets, with controls and without clinical claims.
- B5: protein-side variants (RBP domain missense) after a model passes the attribution gates of Part A.

Reverse transfer (`scripts/74`): k-mer LR trained on eCLIP of a protein scores the same protein in vitro at mean AUROC 0.670 (RNA prior 0.579, own-data ceiling 0.947, 50 proteins).

## ENCODE map follow-ups (2026-11-26)

Result of the protein map: middle layers of ESM-2 (about 18 to 22) carry more class and domain-family information than the last layer ([`docs/ENCODE_MAP.md`](docs/ENCODE_MAP.md)). Planned checks:

| # | Task | Decision rule |
|---|---|---|
| E1 | Frozen bilinear heads with protein embeddings from ESM-2 layers 18 and 21 (`scripts/run_v3b_layers.sh`, `LAYERS="18 21"`, 3 seeds, modes std and xneg) | Supported if the 3-seed mean probe AUROC exceeds the layer-33 reference by more than the seed spread (std 0.531 +- 0.027, xneg 0.559 +- 0.010) |
| E2 | 5-mer profiles without windows that contain tandem repeats (`kmer --mask_repeats`) and the correlation with the centred cosine again | Supported if the Spearman correlation of the TF-TF pairs stays above 0.05 at some layer after masking |
| E3 | Profiles per cell line and reproducibility of one protein between K562 and HepG2 (`kmer --by_cell`, `reproducibility`) | Upper bound for any profile prediction, no threshold |
| E4 | Verification of the literature claims about the flagged proteins in the primary papers | Only claims with a verified identifier go into texts |

## Open checks

| Item | State | Needed |
|---|---|---|
| RBNS protein count | Closed 2026-12-29. `data/splits/rbns/split_map.tsv` has 96 proteins (72 / 11 / 13) and the three split files hold 284,642 rows, as in the other files. `results/phase1_summary.json` is corrected from 52 to 96 | none |
| Domain criterion | The Pfam filter is the conditional E-value of `--domE 1e-3`, the stored column is the i-Evalue (`docs/METHODS.md` section 10). On the 175 RBPZoo constructs an extra i-Evalue filter keeps 174 proteins and lowers median coverage from 0.641 to 0.545 | Sensitivity of the 448-protein family table (`scripts/56`) and of the v3b stratification to the filter |
| Training copy of the v3a checkpoints | Not recorded whether V2 (0.813) and V4 (0.829) used `data/generalized_v3a/` or `data/sanitized/generalized_v3a/` | Training command or log of the VM runs |
| 168 against 169 proteins in `generalized_v2` | 632,642 rows and 168 proteins (three in vitro datasets) against 659,004 rows and 169 proteins (the 26,362 eCLIP rows add one protein), as stated in `README.md` | Protein list of `data/generalized_v2/` to confirm the one additional eCLIP protein |
| V1 MLP | Result file dated 2026-04-27, before the sampler fix of `scripts/05` | Rerun |
| V2 and V4 on v3b | Seed 42 only, seeds 0 and 1 not completed | VM run |
| Per-layer correlations of script 80 | Point estimates for 24 of 34 layers and `layer_correlation_domain.tsv`, `layer_correlation_outside.tsv` are not in the repository | Files from the VM |
| Scripts 80 and 81 input paths | Defaults are `rnacompete_analysis/data/raw/...` relative to the project root, which matches the present layout (upstream folders inside the project) | After moving the folders one level up, pass `--zscores` and `--scores` explicitly |
| Share of RNAs above 60 nt in the external set | Closed for the expanded set: 275 of 540 (51%), the other documents are corrected. The curated 159-pair file `external_benchmark_curated.tsv` is not in the repository | The curated file, if its own share is needed |
| Bootstrap CI of the nearest-protein baseline on the v3b probe | [0.57, 0.68] (script 59) and [0.581, 0.679] (`results/v3b_report/v3b_probe.json`, script 69) | Closed 2026-12-31: the full run of script 69 from the VM (`results/v3b_report/v3b_probe.json`, ten scorers, 300 resamples, protein bootstrap) gives nn1 0.627 [0.566, 0.689]. The earlier tracked file was a partial local run ([0.581, 0.679]). Protein resampling, the cluster interval is in `results/cluster_bootstrap/` |
| Strata of the cross-protein probe | RNA-only prior scores 0.628 (no homolog), 0.452 (selex_rbns), 0.531 (Eukarya) inside strata defined by the protein, 0.500 overall (`results/v3b_report/nn_probe.txt`). Per-bin tables are not RNA-neutral | Assign each pair to the stratum of the positive protein, or report the RNA prior per stratum next to every model |
| Protein-side shortcut of the probe | `scripts/53` draws the negative protein uniformly, positives are drawn in proportion to their count. Measured with `scripts/109` on 2026-12-30: the in-sample positive rate of the protein as score gives AUROC 0.593 (v3a probe) and 0.597 (v3b probe), 0.56-0.64 per source (`results/probe_controls/probe_controls.json`). This is an upper bound for a protein-only score, because the rate is taken from the test file itself | Rebalance the partner draw so that each protein is positive and negative equally often, rescore the models and report a protein-only baseline |
| Assay and RNA length in `selex_rbns` | HTR-SELEX (40 nt) and RBNS (20 nt) share one source, measured with `scripts/109`: the RNA length (40, 20 or 26 nt) differs from the most frequent positive length of the protein in 18% of the positives and 53-55% of the negatives. The score "length equals the positive length of the protein" gives AUROC 0.689 (v3a) and 0.675 (v3b) on the `selex_rbns` rows. A model that infers the assay of a protein from its sequence can use this without binding information | Draw the partner protein within the same assay and length, rebuild the probe and rescore |
| Definition of probe negatives | Negatives are RNAs that are not known positives of the partner protein. RNAcompete rows were subsampled to 2,000,000 rows (`scripts/22`), so a true positive can be counted as negative. Paralogs inside test add false negatives | Restrict negatives to pairs present in the data with label 0 and rerun |
| Cluster bootstrap | Intervals of scripts 59, 69, 80 and 88 resample proteins. v3b test has 64 proteins in 36 clusters (largest 14) | Cluster bootstrap with `results/v3b/protein_split_map.tsv` |
| Homology claim of v3b | 3% at >= 50% is the best local hit at any coverage. 86% of the test proteins have a hit at >= 30% (median 0.383) with low coverage | Report with coverage-filtered identity (script 55 `--min_cov`) |
| eCLIP rows in the v3b test set | 2,996 eCLIP rows are in the test set (`results/split_integrity/v3b.json`), the data documents state training only for earlier sets | Standard test and probe metrics without eCLIP rows |
| eCLIP `cross_protein_neg` | RNA-only scores 0.435 by construction (a negative RNA of one split can be a positive RNA of a protein in another split), so the conclusion "no model above 0.53" is partly confounded | Rescore with matched controls |
| v3a name overlap | One test and two validation names, one test and five validation sequences also occur in train (`results/split_integrity/v3a.json`), probably case-sensitive name matching in `scripts/22` | Remove the rows and rerun V2 and V4 on v3a, or state the effect |
| `scripts/22` docstring | The header promises a 30% homology filter, the code splits RNAcompete proteins randomly by name (the filter FASTA has SELEX train proteins only) | Correct the docstring, orthologs from other species can lie on both sides |
| V4 against V2 on v3a | +0.016 with one V2 seed, V4 sd 0.009, no paired interval over the 55 test proteins | Seeds 0 and 1 of V2 and a paired bootstrap |
| Selection among layers | AUROC 0.973 (RBP against TF, layer 21) and the best layers of script 80 are chosen after the curve, 34 layers, no correction | Correct the intervals for the number of layers or choose the layer on a separate set |
| PRA310 baseline | k = 3 was selected on the test folds, fold sd 0.09-0.12 over five folds | Interval over folds, report as a tie with the published 0.300 |
| Label definitions and files not in this repository | HTR-SELEX, RBNS and RNAcompete thresholds are built in `htr_selex_analysis`, `rbns_analysis` and `rnacompete_analysis` and were not reviewed | Review of the label scripts and of the RNAcompete cut-off |
| KDBI-RP table 1 (gold) | Review of 2026-12-29, tables not changed: 8 rows with verdict UNVERIFIABLE (rows 490-492, 2473, 2478, 2480, 2490, 4332), 110 rows with RNA outside ACGU (51 trailing whitespace, 51 N, the rest modified bases), 84 rows in exact duplicate groups, Kd values of 2e-12 M or below (rows 287, 288, 1707, 1716, 4191) and 0.022 M (row 272), 1,005 rows with a flag without a matching correction. Tables 2 and 3 have the same RNA defect (16 and 337 rows), table 3 has 15 inhibition constants of 0.1-0.7 M (PMID 15459284) and 88 exact duplicates | Decision of the project owner. Docs say 5,853 rows in the second reading, `verification_gold/` holds 5,823 records, and 509 cells in 488 rows (506 promoted rows are a different count) |
