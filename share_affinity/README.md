# Affinity data

Created by `scripts/93_prepare_affinity_share.py`. The large KDBI-RP export is not part of this folder.

## rnacompete/

RBPZoo RNAcompete 2025 (Kazan et al., Nat Biotechnol 2025, doi 10.1038/s41587-025-02733-6). The values are the published 7-mer Z-scores: 16,382 7-mers x 176 experiments (175 distinct protein sequences, no missing values, range -3.99 to 59.96).

| File | Content |
|---|---|
| `rnacompete_zscores_wide.tsv.gz` | one row per 7-mer (RNA alphabet), one column per experiment |
| `rnacompete_zscores_long.tsv.gz` | the same values as rows: experiment_id, protein_name, construct_id, kmer_rna, z_score, value_type |
| `rnacompete_experiments.tsv` | experiment_id, protein_name, construct_id, systematic_gene_id, species, protein_length, domains_in_construct, iupac_motif, protein_sequence |

A Z-score shows how strongly a protein binds a 7-mer compared with the other 7-mers of the same experiment. It is not a Kd and cannot be converted into one. The 7-mers are given in RNA alphabet. Only 14 of the 176 experiments are of human proteins.

Notes for modelling.
- Each experiment is standardised over its 16,382 7-mers (mean 0 and standard deviation 1 per column), so the values of different experiments are on the same scale.
- Two of the 16,384 possible 7-mers (GAAGAGC and GCUCUUC) are absent from the published data.
- Two experiments share one protein sequence, and `protein_name` is not unique (174 names for 176 experiments). Splits by protein are best made on `protein_sequence`.

## rnacompete_eukarya/

RNAcompete of Ray et al., Nature 2013, doi 10.1038/nature12311: 16,382 7-mers x 244 experiments (219 distinct protein sequences, 24 organisms, 102 experiments of human proteins). Each experiment has three Z-scores: `z_setA`, `z_setB` (the two probe sets) and `z_setAB` (both sets combined).

| File | Content |
|---|---|
| `eukarya_zscores_setAB_wide.tsv.gz` | 7-mer x experiment matrix of `z_setAB` |
| `eukarya_zscores_long.tsv.gz` | experiment_id, protein_name, organism, kmer_rna, z_setA, z_setB, z_setAB, value_type |
| `eukarya_experiments.tsv` | experiment_id, protein_name, organism, protein_length, protein_sequence |

The two RNAcompete sets share 2 protein sequences. A Z-score is not a Kd here either.

Notes for modelling.
- Each Z-score column is standardised over the 16,382 7-mers (mean 0 and standard deviation 1), the same two 7-mers as in the first set (GAAGAGC and GCUCUUC) are absent.
- 39 of the 244 experiments share a protein sequence with another experiment (219 distinct sequences) and `protein_name` is not unique (200 names). Splits by protein are best made on `protein_sequence`.
- `z_setA` and `z_setB` correlate with r = 0.89 over all values.

## rnacompete_ucrbp/

RNAcompete of the unconventional RNA-binding proteins (ucRBP, Hughes Lab, Ray and Laverty et al., Sci Rep 13:5238, 2023, https://datah.ccbr.utoronto.ca/ucRBP/): 16,382 7-mers x 667 experiments (568 protein names, 591 distinct protein sequences, 656 experiments of human proteins). Each Z-score column is standardised over the 16,382 7-mers (mean 0 and standard deviation 1).

| File | Content |
|---|---|
| `ucrbp_zscores_setAB_wide.tsv.gz` | 7-mer x experiment matrix of `z_setAB` for all 667 experiments |
| `ucrbp_reproducible_zscores_long.tsv.gz` | long format with `z_setA`, `z_setB` and `z_setAB` for the 65 reproducible experiments only |
| `ucrbp_experiments.tsv` | experiment_id, protein_name, organism, protein_length, reproducible, protein_sequence |

Reproducibility. This set was not replicated as a whole. The column `reproducible` is `yes` for the 65 experiments (23 proteins) of the proteins that Ray and Laverty et al. report as reproducible sequence-specific binders (Fig. 2 of the paper), and `no` for the other 602 experiments. The flag is set by protein name. The 65 experiments include repeated measurements and domain or truncation constructs of the same 23 proteins, so their protein sequences differ. The 602 experiments with `reproducible` = `no` failed this reproducibility filter, which does not prove that the protein does not bind RNA. Their Z-scores are suited as additional or noisy data and should be used together with the flag. The 65 reproducible experiments are the part to use for tests.

Notes for modelling.
- 150 of the 667 experiments share a protein sequence with another experiment (591 distinct sequences). Splits by protein are best made on `protein_sequence`.
- The sequence of RNCMPT00969 (IFIT2) contains one unknown residue X (position 8) as in the source table. A trailing "-" of RNCMPT01137 was removed.
- The two missing 7-mers (GAAGAGC and GCUCUUC) are the same as in the other sets.
- No protein sequence of this set occurs in the RBPZoo or Eukarya set.

## literature/

Hand-curated protein-RNA affinities from 13 papers (134 rows), with protein and RNA sequences.

| File | Content |
|---|---|
| `literature_affinity.tsv` | all 134 rows |
| `literature_affinity_kd_numeric.tsv` | 100 rows with a numeric Kd (`value_type` Kd, `qualifier` `=` or `~`) |

Columns: `source_row` (row in the source sheet), `protein`, `rna`, `organism`, `uniprot_id`, `protein_length` (length of `protein_sequence_used`), `rna_length` (length of `rna_sequence_chain1`), `interaction` (yes, no, uncertain), `value_type` (Kd, IC50, relative Kd mutated/WT), `qualifier` (`=`, `~`, `>`, `<`, `range`), `value`, `sd`, `unit`, `value_M` (value in M), `range_low_M`, `range_high_M`, `pKd` (-log10 of `value_M`, only for Kd with `=` or `~`), `experiment` (method), `condition`, `pubmed_id`, `doi`, `rna_sequence_chain1`, `rna_sequence_chain2`, `protein_sequence_used` (the construct used in the experiment, the full-length sequence when the whole protein was used, never empty), `protein_sequence_full` (empty for the 2 engineered L7Ae mutants of source rows 26 and 27).

Notes.
- The values come from different methods (MST, ITC, EMSA, filter dot blot, gel shift, NMR) and conditions, so `experiment` names the method of each row.
- The 9 rows of `value_type` relative Kd hold the ratio mutated/WT in `value`.
- `>`, `<` and range values have no point value and are not in the numeric file.
- `rna_sequence_chain2` is filled for the 2 duplex rows (source rows 30 and 32), all other RNAs are single-stranded.
- `organism` uses Latin names, `doi` is the plain DOI, all sequences are in the standard alphabet (20 amino acids, ACGU).
- `protein_sequence_used` was compared with UniProt for every row with a `uniprot_id`. Each construct is an exact fragment of the UniProt sequence or differs from it by the point mutations or deletion of the construct. The SRSF1 constructs (source rows 20 to 25) are residues 1-196 (RRM1+2) or 1-97 (RRM1) of UniProt Q07955 with Y37S and Y72S. The human PUMHD of source rows 83 and 86 is the region of PUM1 aligned to the mouse PUM2 construct, no sequence is given in the paper.
- Empty cells are intended: ranges have no `value`, `unit` or `sd`, relative values have no `value_M`, `pKd` exists only for Kd with `=` or `~`, `pubmed_id` is empty for papers without one.
