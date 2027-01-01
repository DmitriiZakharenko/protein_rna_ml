# Hypothesis tests derived from the RPIembeddor2 notes

Date: 2026-12-30. Sources: the working notes `RPIembeddor2.docx` (tasks, next steps and ideas, methods to compare, embedding usability study, model architecture) and the thesis behind them (`data/external/rpiembeddor2/master_thesis_print_version.pdf`, evaluation of foundation-model embeddings on RNAInterAct and eCLIP). Every idea is mapped to what the project already holds, and each open idea has a test with data, controls, metric, decision rule, script and place of execution. Decision rules are written here before the runs. Results are collected by `scripts/117_collect_hypothesis_results.py` into `results/hypothesis_tests_report.md` and are entered in `EXPERIMENT_LOG.md` with their date.

Verified means that the script ran and the numbers come from a result file. Not verified means that the command was read in the code but not executed. Items that need a file or a decision of someone else are listed in section 7.

## 1. Status of all ideas

| ID | Idea of the notes | State in the project | Test and script | Where |
|---|---|---|---|---|
| P1 | (prerequisite) probe free of shortcuts | Shortcuts found and measured | `scripts/109` | local, done |
| P2 | (prerequisite) rebuilt probe | Built for v3a and v3b, gate passed | `scripts/110` | local, done |
| P3 | (prerequisite) intervals that respect clusters | Implemented, applied to the nearest-protein baseline | `scripts/111` | local, done |
| P4 | (prerequisite) strata that keep the RNA prior at 0.5 | Implemented, applied | `scripts/114` | local, done |
| P5 | (prerequisite) stand-alone in vivo track (eCLIP only) with cluster split, thesis-style negatives and a paired probe | Built and gated | `scripts/118`, section 2b | local, done |
| H1 | cap eCLIP at 5000 positives and 5000 negatives per dataset, train on more eCLIP datasets | Not tested | section 4.1 | VM |
| H2 | single model against protein-specific CNN baselines on eCLIP | RNA-only per-protein models exist (`scripts/25`, `52`), CNN per protein does not | section 4.2 | VM |
| H3 | mean-pooled FM embeddings, concatenated, MLP or TabPFN | MLP heads done (`scripts/67`), TabPFN not | section 4.3 | VM |
| H4 | transfer eCLIP to RNAInterAct and back | Public RNAInterAct downloaded, shortcut baselines done (`scripts/119`) | section 4.4 | local controls done, models on VM |
| H5 | more hyper-parameter search | Not done | section 4.5 | VM |
| H6 | fine-tune RNA-FM with frozen protein embeddings | Not done | section 4.6 | VM |
| H7 | length augmentation of eCLIP windows (101, 151, 201 and variable) | Not done | section 4.7 | VM |
| H8 | label that tells the model the data source | `--use_source_emb` exists in V4, no ablation | section 4.8 | VM |
| H9 | how to use affinity data | Ranking check on the literature Kd table prepared | `scripts/116`, section 4.9 | local controls done, model on VM |
| H10 | is the RNA foundation model needed | Prepared, not run | `scripts/113` with `scripts/67`, section 4.10 | VM |
| H11 | LAMAR continued pre-training on CLIP data | Not done | section 4.11 | needs decision |
| H12 | pre-select positives with a strong baseline | Not done | section 4.12 | VM |
| H13 | do not label negatives as negatives | Ranking modes exist in `scripts/67` (`rank`, `rank_prot`), no result | section 4.13 | VM |
| H14 | recognise protein domains in attribution maps | Attribution maps exist (`scripts/68`, `75`), no domain test | section 4.14 | VM |
| H15 | matched-annotation negatives for eCLIP | Negatives are not available yet (Michael) | section 4.15 | needs data |
| E1 | domain against non-domain substitutions displace the embedding | Prepared, selftest passed | `scripts/112` | VM (GPU) |
| E2 | structure similarity against embedding cosine, several layers and models | Sequence part done (`scripts/88`), structure table missing | section 4.16 | VM |
| E3 | separate specificity mutations from destabilising mutations | Not done | section 4.17 | VM |
| A1 | confidence score of predictions | Per-protein confidence evaluation exists (`scripts/90`), no learned head | section 4.18 | VM |
| A2 | cross-attention interaction module trained on contact maps | Not done, needs 3D complexes | section 4.19 | needs data |
| A3 | interpretation of ranking scores | Implemented (`scripts/87`), not run on a checkpoint | section 4.20 | VM |
| A4 | ranking over protein variants and RNAs (RNAcompete) | Not done | section 4.21 | VM |

## 2. Common protocol

1. Evaluation sets are the v3b standard test (cluster split) and the probe v2 of script 110. The old probe of script 53 is kept only for comparison, because the controls of script 109 show shortcuts in it.
2. Strata of the probe are defined by the anchor protein (script 114). Strata by the protein of each row are not used, because they change the composition of the pairs.
3. Intervals come from the cluster bootstrap (script 111) with the anchor cluster as unit, 1,000 resamples for reported numbers. Differences between two models use the same resamples. A difference is claimed only when its interval excludes 0.
4. Seeds 42, 0 and 1 for every trained model. A single seed is reported as such.
5. Every run reports the controls of the same family: the RNA prior (0.5 on the probe by construction), the protein-only head, the nearest-protein baseline of script 59 and, for new data, the controls of script 109.
6. Hyper-parameters are chosen on validation data. The test sets are read once per configuration and every configuration is listed.
7. Each test has a decision rule in this file. A result that does not meet it is recorded as not supported.

## 2b. Two tracks: in vitro and in vivo

The ideas of the notes were so far checked on in vitro data only (RBPZoo, Eukarya, ucRBP, HTR-SELEX, RBNS). Every test below is therefore defined for two tracks that are evaluated separately and never pooled.

| | Track V (in vitro) | Track E (in vivo, eCLIP only) |
|---|---|---|
| Data | v3b (cluster split), probe v2 (`scripts/110`) | `data/benchmarks/skipper_eclip/fixlen_151_all.tsv` (173 proteins, 101,012 rows, K562, HepG2 and adrenal gland), rebuilt by `scripts/118` into `data/benchmarks/eclip_invivo/` |
| Training data | in vitro rows (eCLIP rows only in H1) | eCLIP rows only, no in vitro rows |
| Split | protein clusters (MMseqs2, script 58) | protein clusters (same rule), plus removal of test and validation RNAs that occur in train (exact string), so the test is protein-cluster and RNA disjoint |
| Negatives | measured or absent pairs of the same RNA (probe), labelled negatives in the standard test | genomic flanks (peak-likeness), positives of other proteins (thesis style), and the paired probe with a partner protein of the same cell line |
| Shortcut controls | protein rate oracle, RNA length, length match (`scripts/109`, `110`) | protein rate oracle, RNA length (`scripts/118`), RNA-only k-mer models, GC-matched subset (`scripts/51`) |
| Strata | anchor protein (`scripts/114`) | anchor protein and cell line (`scripts/114` reads `protein_identity.tsv` of the eCLIP track) |

Reference from the thesis (RPIembeddor, 173 proteins, 1,472,694 pairs of 151 nt, negatives are positives of other proteins). Protein-disjoint split (121 / 25 / 27 proteins): CNN 0.589, logistic regression 0.606, MLP 0.703 AUROC, RPIembeddor 0.60 to 0.72 depending on the pair of foundation models (best ESM-2 with LAMAR 0.720 +- 0.020). RNA-disjoint split (all proteins in every split): CNN 0.820, MLP 0.912, RPIembeddor 0.89 to 0.95, one-hot encoding of both molecules 0.833. RNA-only one-hot CNN: 0.906 on randomly generated negatives (first 8 proteins), mean 0.873 over 173 per-protein models with the new negatives. These values are the targets that the eCLIP track reproduces and checks for shortcuts. The project table has 50,506 positives against 736,347 in the thesis, the reason for the factor 15 is not documented here (section 7).

## 2c. Coverage of the two tracks (state of 2027-01-01)

"Done" means run and recorded in `EXPERIMENT_LOG.md`. "Prepared" means script and runner stage exist and were not run on data. "Open" means no script yet.

| Test | Track V (in vitro) | Track E (in vivo, eCLIP) |
|---|---|---|
| Shortcut controls of the probe (P1, P2) | Done (`scripts/109`, `110`) | Done (`scripts/118` gate, protein rate oracle 0.502) |
| Nearest-protein baseline and RNA prior with cluster intervals (P3, P4) | Done (nn1 0.651) | Done (nn1 0.526) |
| Composition features, RNA-disjoint against protein-cluster split (T2) | Open (no RNA-disjoint variant of v3b yet) | Done (`scripts/120`, 0.768 against 0.512) |
| Frozen ESM-2 and RNA-FM heads, 3 seeds (H3, T3) | Done (stage C, 0.50 to 0.54) | Done (stage I, 0.55 to 0.585 on the probe, above the RNA prior) |
| Ablation of foundation-model embeddings (H10, T4) | Done (stage D, RNA-FM not needed, ESM-2 not shown to be needed) | Done (stage J, RNA-FM not needed, ESM-2 above random vectors but not above composition) |
| Embedding displacement by domain substitutions (E1) | Done (stage E, not supported: layer 10 +30 percent, layer 21 reversed, layer 33 +5 percent) | Open (needs a Pfam domain table of the 173 eCLIP proteins) |
| Affinity ranking (H9) | Done (stage F, not supported, V2 z 0.51, V4 z 0.28) | Open (needs Skipper enrichment per peak as readout) |
| Caps and number of eCLIP datasets (H1), cell-line label (H8) | Not applicable | Open (stage I gives the base run) |
| RNAInterAct (H4) | Shortcut baselines done (`scripts/119`) | Transfer open (needs stage I and a RNAInterAct conversion) |
| Confidence (A1), ranking interpretation (A3) | Open | Open |
| Per-protein CNN (H2) | Not applicable (no per-protein models in v3b) | Done (`scripts/122`, per-protein CNN 0.761 against single MLP 0.742, not shown equal) |
| Fine-tuning (H6), variant ranking (A4) | Design written for H6 (4.6), code after approval. A4 open | Open |

## 3. Results obtained so far (verified, local)

**P1, shortcuts in the old probe (script 109, `results/probe_controls/`).** The in-sample positive rate of the protein scores AUROC 0.593 on the v3a probe and 0.597 on the v3b probe without any model. In `selex_rbns` the match of the RNA length with the most frequent positive length of the protein scores 0.689 and 0.675, because HTR-SELEX (40 nt) and RBNS (20 nt) are pooled. RNA length and RNA rate score 0.500.

**P2, probe v2 (script 110).** Partners come from the same source, the same RNA length and the same modal positive length. Measured non-binders are used for RNAcompete, and absent pairs only for sources without shared RNAs (SELEX, RBNS). Pairs are removed until every protein is positive and negative equally often (tolerance 2 percent). The v3b probe has 12,550 pairs, 63 proteins, 39 percent measured negatives, protein rate oracle 0.507, RNA length 0.500, length match 0.500. The v3a probe has 12,154 pairs, 55 proteins, protein rate oracle 0.508 and length match 0.504. The gate was set before the build (protein rate oracle and length match at most 0.53).

**P3 and P4, nearest-protein baseline on probe v2 (scripts 59, 111, 114).** AUROC of nn1 0.651 and of nn3 0.629, RNA prior 0.500. The cluster-bootstrap interval of nn1 is 0.461 to 0.804 (35 clusters), the interval of nn1 minus prior is -0.039 to +0.304, and of nn3 minus prior +0.001 to +0.244. On the old v3b probe the interval of nn1 was 0.532 to 0.711 with the row-protein clusters, and its difference to the prior was -0.006 to +0.228. The old probe has no pair identifiers, so that interval is not paired and is given only for comparison. By anchor stratum nn1 scores 0.654 (30-50% identity, 10,558 pairs), 0.615 (below 30%), 0.608 (no hit) and 0.614 (50-70%, 171 pairs), and the RNA prior scores 0.500 in every stratum. With strata by the protein of each row, the prior scores 0.235 and 0.632 in two strata, which shows that the earlier identity-bin tables are not RNA-neutral.

**P5, in vivo track (script 118, Track E).** The eCLIP table (173 proteins) is split by protein clusters into 133 training, 16 validation and 24 test proteins (22 test clusters). Test and validation RNAs that occur in train were removed (test 15,338 to 14,884 rows, validation 10,506 to 10,227). Best identity of the 24 test proteins to the training proteins: 15 without hit, 1 below 30%, 5 at 30-50%, 3 at 50-70%, none above 70% (the name-based split of the older eCLIP benchmark had 5 of 24 at 90% or more). The paired probe has 7,143 pairs, 24 proteins, protein rate oracle 0.502 and RNA length 0.500, gate passed. All probe negatives are absent pairs, because eCLIP has no measured non-binder for the same RNA.

Baselines of script 59 on the eCLIP track (24 test proteins, protein bootstrap 95% intervals in brackets):

| negatives | RNA prior | nn1 | nn3 |
|---|---|---|---|
| genomic flanks (14,884 rows) | 0.788 [0.747, 0.828] | 0.783 [0.739, 0.818] | 0.791 [0.745, 0.834] |
| positives of other proteins, within split (14,966 rows) | 0.501 [0.432, 0.565] | 0.527 [0.467, 0.592] | 0.539 [0.467, 0.625] |
| paired probe (14,286 rows) | 0.500 | 0.526 [0.451, 0.591] | 0.536 [0.438, 0.603] |

On the probe the cluster-bootstrap interval (anchor clusters, 500 resamples) is 0.499 to 0.556 for nn1 and 0.501 to 0.574 for nn3. The difference of nn1 to the prior is +0.026 (-0.001 to +0.056) and of nn3 +0.036 (+0.001 to +0.074). By anchor stratum nn1 scores 0.611 (30-50%, 1,954 pairs), 0.510 (50-70%, 973 pairs), 0.556 (below 30%, 188 pairs) and 0.492 (no hit, 4,028 pairs).

Consequences. With genomic negatives an RNA-only model reaches 0.79 and the nearest protein adds nothing (0.78 to 0.79), so this benchmark measures peak-likeness, in line with the earlier result (0.808) and with the 0.906 of the thesis on random negatives. With negatives that are positives of other proteins, built inside one split, the RNA prior is 0.501 and not 0.435 as in the older `cross_protein_neg` split (negatives drawn across splits). Nearest-protein transfer in vivo is close to chance on both protein-paired tests, in contrast to the in vitro probe (0.651). The thesis result of 0.59 to 0.72 on its protein-disjoint split is therefore not reproduced by a model without protein-specific information, which is the expected control level.

Consequences for the in vitro track. The claim that the nearest-protein baseline separates from the RNA prior on the probe is supported only for nn3 and only at the edge of the interval (+0.001). The earlier per-bin statements (for example V4 at 0.525 without a hit) use strata by the protein of each row, where the RNA prior is not 0.5, so they are to be re-measured with anchor strata on probe v2 (section 5, block C).

## 4. Test specifications

### 4.1 H1, cap and number of eCLIP datasets
Hypothesis: limiting every eCLIP dataset to 5,000 positives and 5,000 negatives, and adding more eCLIP datasets, does not lower, and may raise, the generalisation to new proteins, and the protein embedding map changes little.
Data: Skipper eCLIP tables of `data/benchmarks/skipper_eclip` (not verified which file is the training table), v3b protein split.
Design: frozen bilinear head (script 67) with the eCLIP rows as `--extra_tsv`, caps of 1,000, 5,000 and all positives per dataset, 5, 15 and all eCLIP datasets, 3 seeds.
Controls: the same head without eCLIP rows, RNA-only head, shuffled-protein evaluation (`--shuffle_protein_eval`).
Metric: AUROC on probe v2 and on the v3b standard test, plus the eCLIP cross-protein benchmark of script 51.
Decision: more eCLIP data is useful if the mean over seeds rises by more than the cluster-bootstrap half width of the difference on probe v2. A cap is accepted if the AUROC loses less than the seed standard deviation.
Limits: script 67 takes extra rows with an embedding folder (`--extra_emb_dir`), the eCLIP embeddings must exist (script 66 on the VM).

### 4.2 H2, single model against per-protein models
Hypothesis: a single cross-protein model reaches the AUROC of per-protein models on eCLIP test data for proteins seen in training, and the gap on unseen proteins is the cost of generalisation.
Design: per-protein k-mer logistic regression (script 52) and a per-protein one-hot CNN (new, same architecture as the RNA branch of V2) on 5,000 plus 5,000 rows, against the single model, evaluated per protein on the same held-out RNAs.
Decision: report the per-protein AUROC difference with a protein-cluster bootstrap. The single model is judged competitive when the mean difference to the per-protein CNN is within 0.02 for seen proteins.
Limits: the CNN per protein is not implemented.

### 4.3 H3, pooled embeddings with MLP or TabPFN
Hypothesis: a head on mean-pooled frozen embeddings is a strong baseline for the full models, and TabPFN on a low-dimensional projection matches the MLP.
Status: MLP heads `rna`, `protein`, `concat`, `bilinear` exist and gave 0.531 +- 0.027 (ordinary labels) and 0.559 +- 0.010 (cross-protein negatives) on the old probe.
Design: rerun the heads on probe v2, add TabPFN on PCA(64) of the protein embedding, PCA(64) of the RNA embedding and their elementwise product (192 features, at most 10,000 training rows).
Decision: TabPFN matches the MLP if the cluster-bootstrap interval of the difference contains 0.
Limits: `tabpfn` is not installed on this machine and has not been checked on the VM. It is not installed without approval.

### 4.4 H4, transfer between eCLIP and RNAInterAct
Hypothesis: a model trained on eCLIP loses AUROC on RNAInterAct and the reverse, and the loss exceeds the loss between in vitro assays.
Status: the RNAInterAct archive of the original RPIembeddor paper is public (https://ml.informatik.uni-freiburg.de/research-artifacts/RNAInterAct/RNAInterAct.tar.gz) and is stored in `data/external/rnainteract/`, see `wiki/sources-thesis-data.md`. Script 119 converts it and measures shortcuts on its RNA-family-disjoint test set (12,742 rows, 126 RNA families): RNA composition scores 0.543 (family bootstrap 0.502 to 0.629), protein composition 0.502, both 0.545, but the positive rate of the protein in the training set scores 0.733 (0.670 to 0.799), because 99.98 percent of the test proteins occur in the training set. A pair model on RNAInterAct can therefore reach 0.73 by memorising proteins, and a transfer test has to report this control. Script 74 gives the project's own reverse transfer (eCLIP-trained k-mer model on in vitro data, mean AUROC 0.670 [0.611, 0.723]). The thesis regenerated its own copy of the dataset (122,199 rows), the public archive has 122,217 rows and no validation split.
Needed for the test itself: the eCLIP track in the same format and the VM runs (blocks C and H).
Decision: transfer loss is reported per direction with a cluster bootstrap. A loss larger than that between SELEX and RBNS is taken as assay shift.

### 4.5 H5, hyper-parameter search
Design: random search of 30 configurations for the frozen bilinear head (hidden 128 to 1024, dropout 0.1 to 0.5, weight decay 1e-4 to 1e-1, learning rate 1e-4 to 3e-3) on the validation probe, seed 42, then the best 3 with 3 seeds.
Decision: the tuned head is reported only if its mean over seeds exceeds the default by more than the seed standard deviation on the validation set and on probe v2. The default is kept otherwise.

### 4.6 H6, fine-tuning RNA-FM with frozen protein embeddings
Hypothesis: fine-tuning the RNA encoder with frozen ESM-2 protein vectors raises AUROC on probe v2 over the frozen head.
Design: RNA-FM last 2 layers unfrozen, learning rate 1e-5, protein vectors from script 66, cross-protein negative training (script 65 sampling), 3 seeds.
Controls: the frozen head, the RNA-only fine-tuned head (a rise there would only reflect RNA composition and is invisible on the probe), shuffled-protein evaluation.
Decision: supported if the difference to the frozen head on probe v2 is positive with a cluster-bootstrap interval that excludes 0.
Design review of 2027-01-01 (owner asked for the design first): RNA-FM has about 100 million parameters, training the last two transformer layers with mixed precision, 151-nt inputs and batches of 32 RNAs should fit the 16 GB of the P100, a full fine-tune may not (not verified, memory is measured first with a 50-step smoke run). Protein vectors stay frozen (script 66 files), so the model is script 67's head on top of a trainable RNA encoder. Training uses the cross-protein-negative sampler of script 65. Evaluation on probe v2 and the eCLIP probe, 3 seeds, paired cluster interval against the frozen `bilinear xneg` run (0.539 in vitro, 0.585 in vivo). A further control is needed because the frozen-head ablation showed that RNA 1-3-mer features match RNA-FM (0.560 against 0.539 and 0.574 against 0.585): a fine-tuned RNA-FM that only reaches the k-mer head is not a result, the comparison set is frozen RNA-FM, k-mer head and fine-tuned RNA-FM. Limits: new training code (not written, it starts after this design is approved), memory not measured.

### 4.7 H7, length augmentation
Design: eCLIP windows of fixed length 101, 151 and 201 and a variable-length variant as training sets of the same head, evaluation on all four lengths.
Decision: augmentation helps if training on the union beats training on the matching length on at least 3 of 4 evaluation lengths.
Limits: needs the four window sets of the eCLIP benchmark (`fixlen_151` exists, the others not verified).

### 4.8 H8, source label
Design: V4 (script 21) trained with and without `--use_source_emb`, 3 seeds, evaluation by source on probe v2.
Decision: the source label is judged to carry information if the AUROC with the label exceeds the one without by more than the cluster half width in at least one source, and not to lower the others.
Limits: the flag is used in the logged V4 runs, the training command was not verified on the VM for this test.

### 4.9 H9, affinity
Hypothesis: the model score of one protein orders its RNAs by measured pKd.
Script 116 uses the numeric literature table (100 Kd rows). Only groups of one construct and one method with at least 4 rows and 3 distinct pKd values qualify. This gives 6 groups and 52 rows, FASTK (MST) being 25 of them.
Controls evaluated (verified, `results/affinity_rank_check/controls.json`): RNA length gives pooled z 0.217 with a one-sided permutation p of 0.059, RNA GC content 0.155 with p 0.171. A model has to exceed both.
Decision: pooled Fisher z with permutation p below 0.05, at least two thirds of the groups with positive rho, and a pooled z above the best control by more than the half width of the null interval. With 6 groups a negative result is not evidence of absence.
Next data: the gold table of the KDBI-RP audit (4,252 rows, not changed in this work) offers more groups and is the proper set once its open points are decided.

### 4.10 H10, is the foundation model needed
Hypothesis: replacing RNA-FM or ESM-2 vectors by composition features does not change the AUROC on probe v2.
Design: script 113 writes drop-in embedding folders (RNA 1 to 3-mer frequencies, random vectors per sequence, protein composition, random vectors). The head of script 67 runs unchanged on each folder, 3 seeds, probe v2 and standard test.
Decision rule is in the header of script 113. The random-vector runs must score about 0.5 on the probe.

### 4.11 H11, LAMAR continued pre-training
Needs the LAMAR checkpoint, a pre-training corpus of eCLIP sequences and several GPU days. Proposed gate before any pre-training: frozen LAMAR embeddings, taken as they are, against RNA-FM in the head of script 67. Continue only if frozen LAMAR is not below RNA-FM on probe v2 (cluster interval of the difference containing 0 or above).

### 4.12 H12, pre-selection of positives
Design: keep only eCLIP positives whose score of the per-protein k-mer model (script 52) is in the top 50 percent, then train the head. Evaluate on all positives and on the kept positives separately.
Control: a random 50 percent of the positives.
Decision: pre-selection helps if it beats the random half on the full test, with a cluster interval that excludes 0. A rise only on the kept positives is circular and is not counted.

### 4.13 H13, no negative labels
Design: heads with `--train_mode rank` and `rank_prot` (script 67) against `std` and `xneg`, 3 seeds, probe v2.
Decision: ranking-only supervision is acceptable if it is within 0.01 AUROC of `xneg` with an interval containing 0, since it uses no label 0.

### 4.14 H14, domains in attribution maps
Design: attribution of the protein side (script 68) on RBPZoo constructs with an RNA-binding Pfam domain. Statistic per protein: share of attribution mass inside the domain envelope against the share of a random segment of the same length outside it (the control of script 112).
Decision: attribution recognises domains if the median difference over proteins is positive with a Wilcoxon p below 0.01 and the random-segment control is centred on 0.

### 4.15 H15, matched-annotation negatives
Needed from Michael: the negative sets drawn from annotation background matched to positives. Evaluation: probe v2 and the eCLIP cross-protein benchmark, with the RNA-only k-mer model as control. Matched negatives are accepted if the RNA-only AUROC falls toward 0.5 (the genomic-negative sets give 0.808 for it).

### 4.16 E2, structure similarity against cosine
Design: Foldseek (or LoL-align) similarity of the 1,051 ENCODE proteins from AlphaFold models, then `scripts/88 compare --sim_tsv` per layer for ESM-2 650M and for at least one other model (ESMC or ProtT5-XL-U50).
Controls: composition layer 0, sequence identity, and partial Spearman correlation controlling for identity.
Decision: structure similarity is followed better than sequence identity if the partial correlation is positive with a protein-bootstrap interval that excludes 0 in at least one layer of two models.
Needs: AlphaFold models, Foldseek on the VM (not installed here).

### 4.17 E3, specificity against stability
Design: for the MaveDB tables of script 91, regress the DMS score on the model score change and on a stability proxy (ESM-1v or ESM-2 pseudo-log-likelihood change of the variant). Report the partial correlation of the model score change with the DMS score given the stability proxy.
Decision: the model response is not explained by stability if the partial correlation stays above 0 with a permutation p below 0.05 and loses less than half of the raw correlation.
Limits: the readouts of the four sets are cell-based and mix binding with expression.

### 4.18 A1, learned confidence
Design: a head predicting the per-protein AUROC from nearest identity, family, embedding distance to the training set and the disagreement of two scorers, trained on validation proteins, evaluated by AUROC against coverage (script 90) on test proteins.
Decision: useful if the coverage curve rises above the permutation band of script 90 at 50 percent coverage. On v3b the identity alone did not (probe 0.605 at 50 percent coverage).

### 4.19 A2, cross-attention contact maps
Requires PDB protein-RNA complexes (Track C of `NEXT_STEPS.md`) and a contact-map loss. Gate stated in `NEXT_STEPS.md` (feasibility of contact-derived preferences against the top RBNS and SELEX k-mers). Not started.

### 4.20 A3, ranking interpretation
Run `scripts/87` stages on a V4 checkpoint (section 5, block F). Checks: the percentile against shuffles is uniform for random RNAs, the k-mer scan of RBFOX2 ranks GCAUG near the top (known motif), and the variant stage gives a profile correlation below 1 for a mutation in the RRM and near 1 for a distant one.

### 4.21 A4, ranking over protein variants
Design: for RNAcompete experiments with the same RNA probes, a pairwise loss in which the same RNA is scored for two proteins of one family and the observed order of the Z-scores must be kept (protein-variant ranking), together with the RNA ranking loss.
Decision: the model learns protein-dependent preferences if the Spearman correlation of score differences with Z-score differences between proteins of one family exceeds that of the nearest-protein baseline on held-out clusters.
Limits: new loss and sampling code, not written.

### 4b. In vivo variants (Track E) of every test

Each line states what changes in the eCLIP track. Everything not named is the same as in section 4. The thesis claim that the protein-disjoint eCLIP split "does not work well" is tested here as a hypothesis (T2).

| ID | Track E design | Extra control or decision |
|---|---|---|
| T1 | RNA-only models on the three negative types of the eCLIP track: joint k-mer logistic regression, protein-independent prior of script 59, per-protein one-hot CNN | Shortcut present if the RNA-only AUROC on genomic negatives exceeds 0.7 (earlier work: 0.808, thesis: 0.906 on random negatives). Cross-protein negatives must give at most 0.5 (earlier 0.435, built in), the paired probe exactly 0.5 |
| T2 | Protein-cluster against RNA-disjoint split with the same models: nearest-protein baseline, frozen bilinear head, MLP on pooled embeddings | The thesis gap (0.82 to 0.95 RNA-disjoint against 0.59 to 0.72 protein-disjoint) is reproduced if the RNA-disjoint minus protein-cluster difference of the same model exceeds 0.1 with a cluster-bootstrap interval that excludes 0 |
| T3 | RNA encoder choice (RNA-FM, LAMAR, one-hot, 1 to 3-mer) and protein encoder choice (ESM-2, ESM-C, composition) in the frozen head on the eCLIP probe | Thesis: ESM-2 best protein encoder, LAMAR best RNA encoder on eCLIP. Supported only if the paired difference to RNA-FM on the probe excludes 0. Needs LAMAR and ESM-C embeddings (not in the project) |
| T4 | One-hot ablation of both molecules (thesis 0.833 against 0.92 to 0.94 on the RNA-disjoint split) repeated on the paired probe with the random-vector and composition controls of script 113 | If composition features reach the foundation-model AUROC on the RNA-disjoint split but not on the probe, the thesis gap comes from RNA or protein identity and not from interaction |
| T5 | Unsupervised quality metrics of the thesis (IsoScore, RankMe, NESum, StableRank) of the embedding files against the AUROC of the same encoders on the probe | Spearman over encoders, n is small, reported as descriptive only |
| H1 | In vivo track is the training set. Caps of 1,000, 5,000 and all positives per eCLIP dataset, cell-line-specific and pooled training | Cap accepted if the probe AUROC loses less than the seed standard deviation |
| H2 | Native: per-protein models (script 52, one-hot CNN) against a single model on the protein-cluster test, seen proteins only for the per-protein models (RNA-disjoint) | Thesis per-protein CNN mean 0.873 (new negatives), project per-protein k-mer LR median 0.737 on cross-protein negatives |
| H3 | Pooled-embedding MLP and TabPFN on the eCLIP track, thesis MLP baseline 0.703 (protein-disjoint) and 0.912 (RNA-disjoint) | Same rule as section 4.3 |
| H4 | The thesis RNAInterAct table as second in vivo-like source and eCLIP as the first, both directions | Public archive in `data/external/rnainteract/`, shortcut control in section 4.4 |
| H5 | NePS Hyperband (as in the thesis) or random search on the eCLIP validation split, thesis did HPO only on RNAInterAct | Same rule as section 4.5 |
| H6 | Fine-tuning RNA-FM on eCLIP windows with frozen ESM-2 | Control: RNA-only fine-tuned model (expected to rise on genomic negatives, invisible on the probe) |
| H7 | Window lengths 101, 151 and 201 and variable length windows come from the Skipper peaks (`data/raw/eclip_skipper`) | Same rule as section 4.7 |
| H8 | Label = cell line (K562, HepG2) instead of data source | Cell-line label useful if the probe AUROC rises within a cell line and not across cell lines |
| H9 | Skipper `enrichment_l2or` of a peak as semi-quantitative readout: within one protein and cell line, Spearman of model score with enrichment on held-out RNAs | Controls: GC content, RNA length, RNA-only per-protein model. Only proteins with at least 200 peaks. The enrichment depends on expression, so ranks across proteins are not compared |
| H10 | Script 113 embeddings on the eCLIP track | Same rule as section 4.10 |
| H11 | Frozen LAMAR against RNA-FM on the eCLIP probe | Same gate as section 4.11, this is where the thesis found LAMAR best |
| H12 | Pre-selection of eCLIP positives by the per-protein model (top 50 percent) | Same rule as section 4.12 |
| H13 | `rank` and `rank_prot` heads trained on eCLIP positives only | Same rule as section 4.13 |
| H14 | Attribution mass inside domains for the 173 eCLIP RBPs (domain table of Pfam hits to be built, script 80 stage `domains`) | Same rule as section 4.14 |
| H15 | Matched-annotation negatives of Michael as fourth negative type | RNA-only AUROC should fall toward 0.5 while the per-protein model stays above 0.5 |
| E1 | Add the 173 eCLIP proteins with RNA-binding domains to the table of script 112 | Run separately for the in vitro and the eCLIP proteins and report both, since constructs differ (full length in eCLIP, domain constructs in RBPZoo) |
| E2, E3 | Protein-side tests, independent of the assay. The eCLIP proteins are added to the 1,051 ENCODE proteins already covered by script 88 | No new design |
| A1 | Confidence evaluation (script 90) on the eCLIP probe, confidence from identity bin and cell line | Same rule as section 4.18 |
| A3 | Ranking interpretation on eCLIP peaks: percentile against dinucleotide-shuffled windows and the sliding-window stage on a long transcript with known CLIP peaks (for example RBFOX2 targets) | Peaks should rank above their shuffles for the protein and not for an unrelated one |
| A2, A4 | Not defined for eCLIP, A2 needs 3D complexes, A4 needs several proteins on the same RNA probes (RNAcompete) | |

## 5. Commands for the VM

Variables as in `docs/VM_RUNBOOK.md` (`$SSH`, `$HOST`, `$VMDIR`). All commands run in `$VMDIR`, write only into new folders under `results/` and `data/benchmarks/`, and do not overwrite existing results. Not verified on the VM unless stated. The scripts passed `preflight_lint.py` with 0 errors.

**Block A, code and probe v2 (CPU, minutes)**
```bash
cd /vol/space/protein_rna_ml && git pull && git log --oneline -3
source /vol/space/venv_emb/bin/activate      # environment of the VM, see wiki/vm.md
python3 -I scripts/110_build_probe_v2.py selftest
python3 -I scripts/110_build_probe_v2.py --data_dir data/generalized_v3b --out_dir data/benchmarks/v3b_cross_neg_v2 --allow_absent
cat data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/build_summary.json | head -20
```
Expected: gate_passed true, protein_rate_oracle about 0.507 (the local run gave 0.507 with 12,550 pairs).

**Block B, nearest-protein baseline and shortcut controls on probe v2 (CPU, about 10 minutes)**
```bash
python3 scripts/59_knn_protein_baseline.py --data_dir data/generalized_v3b \
  --eval probe2=data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv \
  --identity_tsv results/homology_audit/v3b_test_protein_identity.tsv --out_name v3b_probe2
python3 -I scripts/114_anchor_strata.py run --name v3b_nn --probe data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv \
  --scores results/knn_baseline/v3b_probe2_probe2_scores.tsv.gz --score nn1=nn1_lr --score nn3=nn3_lr --score prior=mean_lr
python3 -I scripts/111_cluster_bootstrap.py run --name v3b_probe2_nn --probe data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv \
  --scores results/knn_baseline/v3b_probe2_probe2_scores.tsv.gz --score nn1=nn1_lr --score nn3=nn3_lr --score prior=mean_lr --n_boot 1000
```

**Block C, V2 and V4 checkpoints and frozen heads on probe v2 (GPU)**
```bash
# frozen heads, 3 seeds, probe v2 (output in a new folder)
for h in rna protein concat bilinear; do for s in 42 0 1; do
  python3 scripts/67_frozen_embedding_baselines.py --head $h --train_mode std --seed $s \
    --probe_tsv data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv --out_dir results/v3b_frozen_p2/${h}_std_s$s
done; done
for s in 42 0 1; do
  python3 scripts/67_frozen_embedding_baselines.py --head bilinear --train_mode xneg --seed $s \
    --probe_tsv data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv --out_dir results/v3b_frozen_p2/bilinear_xneg_s$s
done
# V2 and V4 checkpoints on probe v2 (checkpoint names as in docs/VM_RUNBOOK.md, to be checked with ls models/saved)
python3 scripts/51_eclip_eval_suite.py --bench_dir data/benchmarks/v3b_cross_neg_v2 --splits cross_neg_probe --model <see runbook section on script 51>
```
Then the paired cluster bootstrap of every score file against nn1 and the RNA prior with script 111 (`--extra FILE:NAME=COLUMN` merges a second score table by protein, RNA and pair identifier) and the anchor strata with script 114.

**Block D, ablations H10 (GPU optional)**
```bash
python3 scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_rna_kmer --rna kmer
python3 scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_rna_random --rna random
python3 scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_prot_comp --prot comp --data_dir data/generalized_v3b
python3 scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_prot_random --prot random --data_dir data/generalized_v3b
for e in rna_kmer rna_random prot_comp prot_random; do for s in 42 0 1; do
  python3 scripts/67_frozen_embedding_baselines.py --head bilinear --train_mode xneg --seed $s --emb_dir data/embeddings_v3b_$e \
    --probe_tsv data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv --out_dir results/v3b_ablation/${e}_xneg_s$s
done; done
```

**Block E, E1 embedding perturbation (GPU, about 30 to 60 minutes)**
```bash
python3 -I scripts/112_embedding_perturbation.py selftest
python3 scripts/112_embedding_perturbation.py run --n_prot 5 --out_dir results/embedding_perturbation_smoke     # smoke test, 5 proteins
python3 scripts/112_embedding_perturbation.py run --out_dir results/embedding_perturbation --n_mut 20 --k 3 --layers 0 10 21 33
cat results/embedding_perturbation/summary.json | head -60
```
Paste into the chat: the last command and `results/embedding_perturbation/summary.json`.

**Block F, ranking interpretation and affinity ranking with a checkpoint (GPU or CPU)**
```bash
SCORER_KIND=v4 SCORER_CKPT=models/saved/v4_v3b_seed42/best_model.pt python3 scripts/116_affinity_rank_check.py run \
  --scorer scripts/87b_checkpoint_scorer.py:make --name v4_s42
SCORER_KIND=v2 SCORER_CKPT=models/saved/v2_v3b_seed42/best_model.pt python3 scripts/116_affinity_rank_check.py run \
  --scorer scripts/87b_checkpoint_scorer.py:make --name v2_s42
python3 scripts/87_interpret_ranking_scores.py selftest
```
The checkpoint names are those printed in `scripts/92` and `docs/VM_RUNBOOK.md` (section 245). `ls models/saved` shows the names present.

**Block G, E2 structure similarity (CPU, needs Foldseek and AlphaFold models)**
```bash
which foldseek || echo "foldseek missing"
python3 scripts/88_embedding_vs_similarity.py selftest
# the Foldseek command and the table format are in the header of scripts/88 (--sim_tsv with columns a, b, score)
```

**Block H, Track E (in vivo, eCLIP only)**
```bash
cd /vol/space/protein_rna_ml && git pull
python3 -I scripts/118_build_eclip_invivo_track.py selftest
python3 -I scripts/118_build_eclip_invivo_track.py --out_dir data/benchmarks/eclip_invivo     # needs data/benchmarks/skipper_eclip/fixlen_151_all.tsv on the VM
python3 scripts/59_knn_protein_baseline.py --data_dir data/benchmarks/eclip_invivo/genomic \
  --eval genomic=data/benchmarks/eclip_invivo/genomic/test.tsv --eval cross=data/benchmarks/eclip_invivo/cross_neg/test.tsv \
  --eval probe=data/benchmarks/eclip_invivo/probe/cross_neg_probe/test.tsv \
  --identity_tsv data/benchmarks/eclip_invivo/protein_identity.tsv --out_name eclip_invivo
# embeddings of the eCLIP proteins and RNAs (script 66 reads the v3b tables, adapt --tsv and --out_dir, see its header), then frozen heads on the eCLIP track
for s in 42 0 1; do
  python3 scripts/67_frozen_embedding_baselines.py --head bilinear --train_mode xneg --seed $s \
    --data_dir data/benchmarks/eclip_invivo/genomic --emb_dir data/embeddings_eclip_invivo \
    --probe_tsv data/benchmarks/eclip_invivo/probe/cross_neg_probe/test.tsv \
    --split_map data/benchmarks/eclip_invivo/protein_split_map.tsv \
    --identity_tsv data/benchmarks/eclip_invivo/protein_identity.tsv --out_dir results/eclip_invivo_frozen/bilinear_xneg_s$s
done
```
The call of script 67 on the eCLIP track was read in the code and not executed: its `--split_map` expects the column names of `results/v3b/protein_split_map.tsv` (`protein_name`, `cluster_id`, `split`, which `scripts/118` writes) and `--emb_dir` the files of script 66 for the eCLIP proteins and RNAs. Run `--help` first and check the first lines of the log.

**Collect and report (local)**
```bash
rsync -av $HOST:$VMDIR/results/{v3b_frozen_p2,v3b_ablation,embedding_perturbation,affinity_rank_check,cluster_bootstrap,probe_v2} results/ -e "$SSH"   # reads from the VM, writes into local results/
python3 -I scripts/117_collect_hypothesis_results.py
```

## 6. How each result is reported

Each finished test gets an entry in `EXPERIMENT_LOG.md` with the heading of the test, hypothesis, data, result with intervals, limits, and the file names. The decision field uses the words supported or not supported as defined above. `results/hypothesis_tests_report.md` is regenerated from the result files and is the source of the numbers. A claim in `README.md` changes only after its entry exists.

## 7. Open items and what is needed

| Item | Needed, from whom |
|---|---|
| RNAInteract table and split of the RPIembeddor2 thesis (H4) | Max, or the repository `github.com/josgiort/RPIEmbeddor2.0`, target folder `data/external/rnainteract/` |
| Full eCLIP table of the thesis (736,347 positives, 173 proteins, RNA-disjoint and protein-disjoint splits) and the reason why the project table has 50,506 positives | Max or Michael, the table with the columns `protein_name`, `protein_sequence`, `rna_sequence`, `binding_label`, `cell_line`, `eclip_id`, `dataset_source` (the input of `scripts/118`) and the build log of the thesis dataset |
| Matched-annotation negatives (H15) | Michael, as a table with the columns of the eCLIP benchmark (`protein_name`, `rna_sequence`, `binding_label`) |
| Checkpoint names and the command of script 51 for probe v2 | `ls models/saved` on the VM and the call in `docs/VM_RUNBOOK.md` |
| eCLIP training table with embeddings (H1) | `ls data/benchmarks/skipper_eclip` on the VM and the embeddings of script 66 for those proteins |
| TabPFN (H3) | Permission to install `tabpfn` on the VM, command `pip install tabpfn` |
| Foldseek and AlphaFold models (E2) | Installation on the VM, `conda install -c conda-forge -c bioconda foldseek`, and the AlphaFold files for the accessions of `results/encode_map/proteins.tsv` |
| LAMAR checkpoint (H11) | Source and licence of the checkpoint |
| Per-protein CNN, RNA-FM fine-tuning and protein-variant ranking code (H2, H6, A4) | Written after the decision which of these to start, each needs a short design review |
