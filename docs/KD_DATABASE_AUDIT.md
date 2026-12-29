# Audit of the protein-RNA binding affinity table (KDBI-RP export)

Script `scripts/85_audit_kd_database.py`. Date: 2026-11-27. The table (`Database.xlsx`, Sheet1 with 175,797 rows and Sheet2 with 194 rows) is not tracked in git. Outputs of the audit are in `data/external/kd_audit/` (not tracked): `row_flags.tsv.gz` (every row, one column per check), `flagged_rows.tsv` (2,348 rows with at least one flag), `review_protein_names.tsv` (1,417 rows for manual review), `summary.json`, `uniprot.tsv`, `pubmed.tsv`.

## Source

The table matches the database KDBI-RP (Kinetic Data of RNA-Protein Interactions Database, He et al., J Mol Biol 2025, 437(21):169357, PubMed 40716733, site kdbirp.aiddlab.com), which reports 175,932 Kd, 3,657 kon and 3,761 koff entries. The identification rests on a web search (title, identifiers and counts were not read in the original article, the site and the article pages could not be opened from the analysis environment). The original export was not available, so the table could not be compared with it. The stage `compare` of the script does this when the original file is given.

Sheet1 and Sheet2 together hold the `Num` values 1 to 175,991 without gaps: the 194 rows of Sheet2 are exactly the numbers missing on Sheet1. Sheet2 has no header and its columns are shifted (the UniProt ID is in the column of the gene ID).

## Composition

- 175,797 rows on Sheet1, 640 PubMed IDs, 514 UniProt accessions (494 found in UniProt, 20 not found), 131,814 distinct RNA names.
- Four high-throughput papers give 166,454 rows (94.7%): RNA-MaP of the MS2 coat protein (PMID 24727714, 129,248 rows), human Pumilio proteins (31078383, 18,521), HiTS-RAP (24809628, 11,716) and yeast Pumilio proteins (35927243, 6,969). About 636 papers give the other 9,343 rows, which were curated by hand.
- All rows have Interaction = yes (no negatives). The column Value type is filled in 1 row, the unit of Affinity is not stated (the values behave as molar Kd). The columns of gene IDs, interaction region on the RNA and known RNA-binding domains are empty. The column Paper DOI is filled in 5 rows.

## Row-level checks (every row)

| Check | Rows checked | Rows flagged |
|---|---|---|
| stored full length against the length of the raw protein sequence | 175,797 | 85 |
| mutated sequence length against the raw sequence | 175,797 | 16 |
| stored cropped length against the cropped sequence | 175,797 | 0 |
| stored RNA length against the RNA sequence | 175,797 | 71 |
| cropped sequence against the region cut from the mutated sequence | 175,010 | 7 |
| row marked wild whose mutated sequence differs from the raw sequence | 175,797 | 14 |
| mutation notation: wild-type residue at the position, mutated residue at the position, further differences, mutation in the cropped sequence | 175,797 | 7, 51, 50, 43 |
| deletion notation (Del, delta): end residues, sequence without the segment | 30 | 2, 30 |
| raw protein sequence with tab, bar or X characters | 175,797 | 108 |
| UniProt ID missing or not found in UniProt | 175,797 | 420 |
| sequence or length differs from UniProt | 175,377 | 183 |
| organism of the protein differs from the UniProt organism | 175,377 | 157 |
| RNA with characters other than A, C, G, U (N 249 rows, X 137, modified base in brackets) | 175,797 | 391 |
| RNA name of the form U20 differs from the sequence | 175,797 | 44 |
| RNA mutation differs from the wild-type RNA of the same paper and name (rows with a wild-type reference) | 12,595 | 889 |
| affinity empty | 175,797 | 76 |
| affinity outside 1e-14 to 1e-1 | 175,797 | 0 |
| exactly repeated rows | 175,797 | 150 |
| same construct and RNA with affinities that differ by more than 3-fold | 175,797 | 9,543 (7,154 in the human Pumilio paper) |
| protein name of the table shares no word with the UniProt names (review list, aliases give false positives) | 175,377 | 21,808 (1,417 outside the four large papers) |

By layer: the four high-throughput papers have 0 flags in the sequence checks and 10 in the description checks. The 9,343 hand-curated rows have 647 rows (6.9%) with a flag in the sequence checks (lengths, region, mutations, RNA alphabet, tab characters) and 1,821 rows (19.5%) with a flag in the description checks (UniProt, organism, RNA name or mutation, missing affinity, duplicates). 7,005 of the 9,343 hand-curated rows (75%) carry none of the flags of the two lists.

Deletions are not applied to the sequence columns: for all 30 rows with a deletion notation whose position could be parsed the mutated sequence equals the raw sequence.

## Affinity values at the limit of the assay

In the RNA-MaP set 28,722 rows (22.2% of the set, 16.3% of the table) have exactly the same Kd of 3.27e-3 M (the median Kd of the set is 1.0e-4 M). Other sets also have a most frequent maximum: HiTS-RAP 7.9% of the rows at 1.25e-7 M, yeast Pumilio 2.6% at 2.71e-5 M, human Pumilio 0.9% at 8.03e-6 M. A value repeated this often looks like a limit of the method and not a measurement, but every row has Interaction = yes. What the value means has to be confirmed in the original papers (for the first set Buenrostro et al. 2014). For a regression of Kd these rows are censored values.

Values shared by several papers are not more frequent than after shuffling the values (701 values shared by two or more papers against 762 expected), so there is no sign of copying of Kd between papers.

## Check against the original papers (sample)

24 hand-curated rows, one per paper (random, seed 7, papers of 2008 to 2023 with a figure or table named in the column Location), were compared with the paper, where its text could be read (Europe PMC full text, PMC and supplements). Verdicts:

| Num | PMID | Verdict |
|---|---|---|
| 161 | 29362417 | value matches (6.91e-10 M, Table 1), RNA A24 not confirmed (caption says poly(A)) |
| 5075 | 27482653 | value 12 nM matches but belongs to the ternary complex of Nanos, Pumilio and RNA, the row names only Nanos, the stored 19-nt RNA is not in the list of oligonucleotides (17 nt) |
| 6281 | 35447119 | value only in a figure, the RNA in the paper is the 30-nt tDR-GlyGCC-30, the stored sequence has 23 nt |
| 5217 | 28143925 | the ligand is ADP-ribose, stored with the RNA sequence AAA: the row does not describe a protein-RNA interaction |
| 132 | 35524551 | construct and method match, value only in a figure |
| 3352 | 20081868 | value matches (500 nM, ITC), the RNA in the paper is an 8 bp duplex, the stored sequence has 18 nt with an N |
| 4200 | 22965117 | value matches (109 nM), stored sequence 24 A, the RNA in the paper is A27 |
| 4820 | 25670676 | value consistent with 113 nM times 27, the method in the paper is fluorescence polarization (stored: EMSA), the construct 1 to 65 is not confirmed |
| 8628 | 32611767 | matches (283 nM, fluorescence anisotropy) |
| 7437 | 23195953 | the value and the RNA do not occur in the paper (the paper is about STAU-1), the row looks attributed to the wrong paper |
| 45 | 23376934 | matches (11.9 uM, SPR, sequence and region) |
| 7730 | 30951406 | stored 2.4e-9 M, the paper gives 24 nM (2.4e-8 M): a factor of 10 |
| 6409 | 18096186 | the stored 19 nM belongs to the deletion mutant lacking residues 569 to 664, the wild-type value in the paper is about 2.2 nM, the row is stored as wild with the region 569 to 664 |
| 124 | 32343311 | value matches (3160 nM), the paper gives the U2AF2 region 85 to 471, stored 1 to 471 |
| 6638 | 22965130 | the stored 107 nM belongs to the mouse construct (residues 1 to 786), the stored human construct (1 to 652) gives 1077 nM in the paper, the RNA is U15, stored A9 |
| 7597 | 34219162 | matches (958 nM, SPR, RNA sequence) |
| 7440 | 26364903 | matches (28.4 nM, EMSA, construct 201 to 600, RNA) |
| 8857 | 19052082 | value matches (9.81 uM), the table is Table 1, stored Table 2 |
| 259, 7401, 3458, 5762, 9080, 6319 | 21768112, 24014033, 20430857, 31914396, 34263725, 32422160 | not verified (full text not readable or value only in a figure) |

Summary of the 24 rows: 6 could not be verified, 18 were checked at least in part. Of these 18, 10 contain at least one substantive error in the value, the construct or complex, the RNA or the method (rows 5075, 3352, 4200, 4820, 6409, 6638, 5217, 7437, 7730, 6281 probable), 2 have only a minor label or region deviation (124, 8857) and 6 had none (161, 132, 8628, 45, 7597, 7440). The stored value itself is wrong for the described entity in 4 rows (7437 not in the paper, 7730 factor of 10, 6409 value of the deletion mutant, 6638 value of the mouse construct). With 18 checked rows the share of rows with an error (56%) has a 95% Wilson interval of about 34% to 75%, so it is a rough estimate. The sample was drawn from the hand-curated rows only (5.3% of the table). The row 6319 was listed as not verified, and the remark about a different paper title in the agent report came from a title that was extended by mistake in the request, not from the table.

## What follows for the use of the table as a source of affinity data

1. Rows from the four high-throughput papers (94.7%) pass all sequence checks, but a fifth to a quarter of their Kd values are limits of the assay and no row is a negative.
2. The hand-curated rows need a filter. Rows with a flag of the sequence layer (647) and with missing affinity or UniProt (76 and 420) should not be used without correction. A paper-level check of values and entities (RNA, construct, method, complex or single protein) is required before training, because description errors in the sample are frequent.
3. Whether the errors come from the original database or from later editing cannot be decided without the original export. Signs of editing in the file: Sheet2 with shifted columns, 26,461 rows with the placeholder RNA name "RNA", tab characters and padded spaces in sequences, the text of a column header in a data cell. The mutated and cropped sequence columns are probably derived, because they do not apply deletions and the check against the stored notation fails for 51 rows.

## Open checks

Original KDBI-RP export for the comparison (`python scripts/85_audit_kd_database.py compare --original <file>`), meaning of the repeated maximum values in the first four papers, full-text access for the six papers marked as not verified (PMIDs 21768112, 24014033, 20430857, 31914396, 34263725, 32422160) and a larger sample for the error rate.

## Second stage: paper-by-paper check (December 2026)

Scripts 94 to 98 and the outputs in `data/external/kd_audit/`. The original workbook and `sheet1.pkl` are not changed. The corrected copy is `Database_corrected.pkl` and `.tsv.gz`, the project table is `kd_project_table.tsv.gz` (see `kd_project_table_README.md`).

### Method

Each hand-curated row was compared with the original paper by a reader that located the number in the text, a table or a figure, converted it to mol/l and compared the construct, residue range, mutation, RNA and method. The verdicts are MATCH, UNIT_OR_MAGNITUDE_ERROR, VALUE_MISMATCH, VALUE_OF_OTHER_CONSTRUCT, CONSTRUCT_MISMATCH, RNA_MISMATCH, METHOD_MISMATCH, COMPLEX_NOT_SINGLE_PROTEIN, NOT_PROTEIN_RNA, NOT_IN_PAPER and UNVERIFIABLE. A correction was written only where the paper states the correct value or entity. Values that only appear on a plot or in a file that could not be obtained are UNVERIFIABLE. Sources were the open full texts and supplements (Europe PMC, the public PMC open-data bucket, OpenAlex links to repository copies) and the figure and table images of the articles. No captcha, proof-of-work page or login was bypassed. Five papers were read a second time by an independent reader who did not see the first result (26758068, 35648701, 16407334, 28306504, 19939970), and the main findings agreed. A first sample of 60 rows for a manual check by the project is in `manual_check_sample.xlsx`.

### Coverage

| Group | Rows |
|---|---|
| Table rows (Sheet1) | 175,797 |
| Four high-throughput papers (not checked row by row, see below) | 166,454 |
| Hand-curated rows | 9,343 |
| Hand-curated rows checked against a paper (627 papers) | 9,261 |
| of which a value could be located | 8,607 |
| of which UNVERIFIABLE | 599 |
| of which no Affinity stored in the table | 55 |
| Hand-curated rows not checked (9 papers without an available full text, and the rest) | about 100 |

The papers were taken in the order of the number of rows, so the shares below describe the checked rows and not a random sample.

### Results for the 8,607 rows with a located value

4,195 rows (48.7%) have no problem and 4,412 rows (51.3%, 95 percent interval about 50.2 to 52.3 percent) have at least one. 462 of the 627 papers contain at least one such row and 165 papers have none. A row can have several problems.

| Problem | Rows | Share |
|---|---|---|
| Construct, residue range or mutation | 1,561 | 18.1% |
| Kd value (power of ten, value of another construct, rows exchanged) | 930 | 10.8% |
| RNA (sequence, length or name) | 1,280 | 14.9% |
| The measured species is a complex, not one protein | 623 | 7.2% |
| Protein identity (UniProt entry or organism) | 783 | 9.1% |
| Method | 497 | 5.8% |
| Limit (">" or "<") stored as an exact value | 530 | 6.2% |
| Not a protein-RNA affinity, or the value is not in the paper | 340 | 4.0% |

250 rows have a value that is wrong by a power of ten or by a unit, which includes constants stored in the wrong unit (association constants stored as dissociation constants, mM read as uM). Examples are 42 rows of PMID 26758068 (a table in uM read as nM), 15 rows of PMID 35648701 (10 times too small), 20 rows of PMID 18646867 (1,000 times too small), 32 rows of PMID 15459284 (inhibition constants in mM read as uM) and 31 rows of PMID 10090750 (association constants in 1/uM stored as dissociation constants). Six rows (Num 416 to 421, human HuR) carry the PubMed IDs 30718403 to 30718408 although they belong to Ripin et al. 2019 (PMID 30718402), where all six values were found, so the PubMed ID is corrected in the copy. Several other rows (for example PMIDs 28143925, 20479275 and 14752045) describe a small molecule, a protein-protein pair or DNA, not protein-RNA binding.

### Corrections

1,745 field corrections were applied to the copy from statements of the paper, and 40 more from a manual list (method 405, residue range 444, Kd 407, mutation of the protein 147, protein name 75, RNA sequence or label 255, other 12). The protein was replaced in 248 rows (UniProt ID, organism and sequence, for example human PRC2 as a complex of its subunits, T7 RNA polymerase instead of SP6, human instead of mouse proteins). Each correction is in `kd_fixes_log.tsv` or `protein_fixes_log.tsv` with the old value, the new value and the quote. Not corrected were limits, values for which the paper gives no number, and 274 protein corrections that rest on a reader's inference.

### Four high-throughput papers

- RNA-MaP, MS2 coat protein (PMID 24727714, 129,248 rows). All rows equal Supplementary Table 2 of the paper within 0.5 percent. The paper floors the binding energy for Kd of 2,000 nM and above, so 123,868 rows (95.8 percent) are floored estimates and only 5,380 rows are measured. The repeated value 3.27e-3 M (28,722 rows) is the upper end of the fitted scale, which corrects the earlier reading in this document that it may be a limit of the method. The stored protein is "wild" while the paper used the MS2-dlFG mutant with FLAG, SNAP and His tags.
- HiTS-RAP (PMID 24809628, 11,716 rows). Matched to the supplementary tables (11,703 rows within 5 percent). The value 1.25e-7 M (928 rows) means "Kd above 125 nM". Nine EMSA rows are labelled with the protein Tus, while the protein was GST-EGFP.
- Yeast PUF4 (PMID 35927243, 6,969 rows). The paper covers only PUF4 (residues 537 to 888). The earlier description "yeast Pumilio proteins" is therefore corrected. 6,967 rows were matched to the Source Data within 5 percent. Affinities of 2.3 uM and weaker are not distinguishable from background in the paper (787 rows, 11.3 percent).
- Human PUM1 and PUM2 (PMID 31078383, 18,521 rows, Mol Cell 2019). The per-variant table could not be obtained, so only magnitudes and the structure of the repeats were checked. The 3,577 pairs of PUM2 rows with the same RNA differ by a median factor of 28.8, and the likely cause is the temperature (25 and 37 degrees C), which is inferred.

The source table has no column for censoring. `Value type` is empty and `Interaction` is "yes" in every row. In the project table 125,766 values are therefore marked `assay_limit`.

### Open points

- 9 papers (78 rows) have no full text available to the project and were not checked. 599 checked rows are UNVERIFIABLE because the value is on a plot or in a supplement that could not be obtained, and 55 rows of checked papers have no Affinity stored. Papers were added in December 2026 from PDFs that the project owner downloaded through an institutional licence (Springer Nature, ACS and Oxford University Press).
- The comparison of the human Pumilio paper with its Table S5 is not done.
- The verdicts were written by readers. 24 papers (394 rows, 12 of the 48 papers read from the owner's PDFs and 12 drawn at random from the earlier ones, seed 20261216) were read again by independent readers who did not see the first result. The two passes gave the same verdict for 88.6 percent of the rows, agreed on MATCH versus a problem for 93.0 percent (387 rows with a verdict in both) and on whether the Kd value is correct for 96.4 percent. Of the 27 rows where the passes differed on MATCH versus a problem, 14 (PMID 24240615, the RNA of the mutants) were checked in the paper and the first pass was right. 6 rows (PMID 19187762) differ in whether the annealing of a target strand to a guide loaded on a protein counts as protein-RNA binding, and the other 7 were not adjudicated. The remaining verdicts were confirmed only by one reader. The first manual sample is in `manual_check_sample.xlsx` and its result is still to be filled in.
- Whether the errors come from the original database or from later editing cannot be decided without the original export.
