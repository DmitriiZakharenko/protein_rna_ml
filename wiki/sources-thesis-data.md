# Data of the RPIembeddor2 thesis: what is public

Question asked on 2026-12-30: can the data used in the thesis be found from its sources. Answer from the sources that were read. Items not verified are marked.

## Documents

- Thesis, "Evaluating foundation model embeddings in RNA-Protein Interaction classification with RPIembeddor": `data/external/rpiembeddor2/master_thesis_print_version.pdf`. The reference numbers used in the project are in `docs/HYPOTHESIS_TESTS.md` section 2b.
- Thesis repository (code, no data): https://github.com/josgiort/RPIEmbeddor2.0, cloned in `data/external/rpiembeddor2/`. Its README and `data/README.md` state that datasets, embeddings, checkpoints and logs are not included. The README describes the eCLIP set as 1.47M balanced pairs, 151-nt RNAs, 173 proteins. No link to the data was found in it.
- Original RPIembeddor paper (Matus, Runge, Franke, Gerne, Uhl, Hutter, Backofen): https://www.biorxiv.org/content/10.1101/2024.11.08.622607v1 and the ICLR 2024 workshop version https://ml.informatik.uni-freiburg.de/wp-content/uploads/2024/03/2024_ICLR_GEM_RPI-1.pdf.

## RNAInterAct (first dataset of the thesis): public

- Download named in the paper: https://ml.informatik.uni-freiburg.de/research-artifacts/RNAInterAct/RNAInterAct.tar.gz (HTTP 200, 7.6 MB, SHA-256 `922b0f08...fcf`). Stored locally as `data/external/rnainteract/RNAInterAct.tar.gz`, extracted into `data/external/rnainteract/raw/RNAInterAct/`.
- Content (verified with duckdb): `train_set.parquet` 109,475 rows (35,827 positives), `test_set.parquet` 12,742 rows (4,912 positives), `train_val_set.parquet` identical in size to the train set, `validation_set.parquet` empty (0 rows). Train plus test is 122,217 rows, as the paper states. Columns include `Sequence_1` (RNA), `Sequence_2` (protein), `Sequence_1_family` (Rfam), `Sequence_2_clan` (Pfam), `interaction`, `Sequence_1_len`, `Sequence_2_len`.
- The thesis regenerated its own copy (122,199 rows, 4,166 unique RNAs, 1,306 proteins, 152 clans, family-disjoint split 83,160 / 22,640 / 16,399) from the private code of the paper, so the public archive differs slightly and has no separate validation split.
- Sources of the construction (paper, verbatim for versions): RNAInter v4.0, Pfam 36.0, Rfam 14 scanned with Infernal, length cutoff 1024, at most 150 interactions per interactor, mRNAs excluded, negatives from RNA family and protein clan. The paper text itself gives two different totals (109,214 in the introduction, 122,217 in Section 3). Negative-generation details of Appendix B.5 were read only from a summary (not verified).
- RNAInter download page (https://www.rnainter.org/download/) could not be opened from this machine (timeout), file list and licence not verified.

## eCLIP dataset of the thesis (second dataset): not public

- No source of the eCLIP table is named in the thesis text (no ENCODE accession, no peak caller, no Skipper reference in the dataset section) and the repository does not contain it. The path names in its scripts (`data/interactions/eCLIP2/eCLIP2_ALLrbps_fixlen151_*.parquet`, `data/annotations/eCLIP2/`, `data/embeddings/eCLIP_2/`) show how it was organised on the authors' cluster.
- The working notes assign "Skipper pipeline to obtain better quality eCLIP data" to this project and "domain annotations" and "different negatives" to Michael. The eCLIP table of the thesis was most likely provided by the supervisors. Not verified.
- The project table `fixlen_151_all.tsv` has 173 proteins like the thesis, but 50,506 positives against 736,347. The cause is unknown.
- Needed: the table itself (columns protein, protein sequence, RNA sequence, label, cell line), the build log and the peak-calling description, from Max or Michael, see [`people-and-requests.md`](people-and-requests.md).

## What was done from this

- RNAInterAct is available for hypothesis H4 (transfer between eCLIP and RNAInterAct). Its use needs a conversion script and a split decision (family-disjoint as in the paper).
- The eCLIP part is covered by the project's own Skipper table until the thesis table arrives (`docs/HYPOTHESIS_TESTS.md` section 2b).
