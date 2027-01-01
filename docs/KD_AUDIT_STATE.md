# KDBI-RP audit, state and how to resume

State as of 2026-12-29. The action log is `docs/KD_AUDIT_LOG.md`. The technical description of the method and the results is `docs/KD_DATABASE_AUDIT.md`. The draft report with charts is `reports/KD_AUDIT_REPORT_DRAFT.html`.

## Goal

Check the large KDBI-RP affinity table (Sheet1 of `Database.xlsx`, 175,797 rows, 640 papers) against the original papers for Kd value, protein, RNA, region, mutation and method. Corrections go into a copy. The original `data/external/kd_audit/sheet1.pkl` is never changed. The aim is a clean table of confirmed rows, a table of confirmed binders without a usable Kd, a table of uncertain rows and a separate table of the high-throughput data.

## Where we stopped

- 627 of 640 papers read, 9,261 hand-curated rows checked. Four high-throughput papers (166,454 rows) kept apart. Nine papers (78 rows) have no full text: PMIDs 21642970, 28002734, 21822283, 20581823, 31844059, 25365493, 26347403, 19264640, 29063288.
- First reading found at least one problem in 51.3% of the 8,607 rows with a located value (construct and mutation 18.1%, RNA 14.9%, value 10.8%, protein 9.1%, complex 7.2%, limit stored as exact value 6.2%, method 5.8%, not protein-RNA 4.0%). 599 rows are UNVERIFIABLE (mostly the value is only in a supplement we do not have).
- Second independent reading of 5,853 rows (tiers A and B and plot-only rows): 3,746 confirmed, 1,674 error, 403 not confirmable. Explicit corrections of the second reading were applied (509 cells).
- Four output tables in `data/external/kd_audit/tables/`: table 1 gold 1,592 rows (190 papers, confirmed by three to six independent readings, RNA only A, C, G, U, sequence printed), table 1b silver 1,374 (173, value and method confirmed, RNA sequence or protein construct not printed), table 2 confirmed protein and RNA without usable Kd 576 (121), table 3 uncertain 5,801 (532), table 4 high-throughput 166,454 (4 papers). Definitions in `tables/tables_README.md`.
- Nothing is committed. Untracked: scripts 85 to 108, `docs/KD_DATABASE_AUDIT.md`, this file and the log, `share_affinity/`, `reports/SOURCES_AND_CHECKS_2026-12.html`, `reports/KD_AUDIT_REPORT_DRAFT.html`, `results/share_affinity_summary.json`. Modified and not part of this work: `reports/esm_layer_similarity.html`, `scripts/82_encode_protein_map.py`.

## Pipeline, in this order

All scripts are in `scripts/` and read and write under `data/external/kd_audit/`. Rerun the chain after any new verification file.

| Step | Script | What it does |
|---|---|---|
| 1 | `94_apply_kd_fixes.py` | builds `Database_corrected.pkl` from `sheet1.pkl` and the fixes in `verification/`, `verification_supp/`, `verification_recheck/`, plus the manual list. Writes `kd_fixes_log.tsv` |
| 2 | `95_apply_protein_fixes.py` | replaces wrong proteins by the right UniProt entry, rebuilds sequences. Writes `protein_fixes_log.tsv` |
| 3 | `108_apply_gold_corrections.py` | applies explicit corrections of readings 2, 3, 5, 6 and 7 (`verification_gold*/`). Writes `gold_fixes_log.tsv`, `gold_promoted.tsv`, `gold3_corrected.tsv` |
| 4 | `105_rebuild_sequence_columns.py` | makes mutated sequence, cropped sequence and lengths consistent with labels, regions and UniProt. Run with `python3 -I`. Writes `sequence_rebuild_log.tsv`, `sequence_rebuild_skipped.tsv` |
| 5 | `96_audit_statistics.py` | statistics of the first reading (`audit_statistics.tsv`, `audit_statistics_by_paper.tsv`) |
| 6 | `98_build_project_table.py` | writes `kd_project_table.tsv.gz` with Kd in M, pKd, `kd_use`, tier and flags |
| 7 | `107_split_tables.py` | splits the project table into the four files in `tables/`. Run with `python3 -I` |
| 8 | `100_recheck_agreement.py`, `103_update_docs_numbers.py`, `106_build_report_and_check_pages.py` | recheck table, numbers in the documents, report, manual check page and list of files still needed |
| any | `104_consistency_checks.py` | checks the sequence columns (RNA characters and length, region against cropped length, mutation applied). Run with `python3 -I`. At present it flags 34 papers, mostly synthetic Fab without UniProt and modified bases in RNA |

Paper collection: `99_collect_pdfs.py ingest` matches PDFs from `inbox_pdf/` to PubMed IDs and copies them to `pdf/<PMID>.pdf` (log `inbox_ingest_log.tsv`). `102_pdf_open_page.py <publisher>` builds the link pages. `101_pdf_downloader.py` is marked DO NOT RUN. New log entry: `python3 scripts/log_entry.py "text"`.

## Directory map (`data/external/kd_audit/`)

| Path | Content |
|---|---|
| `sheet1.pkl` | original table, read only |
| `Database_corrected.pkl`, `.tsv.gz` | corrected copy with `audit_*` columns |
| `verification/`, `verification_supp/`, `verification_recheck/`, `verification_ht/`, `verification_gold/`, `verification_gold3/`, `verification_gold4/`, `verification_gold5/`, `verification_gold6/`, `verification_gold7/`, `verification_gold8/` | first reading, supplement re-reads, blind recheck, high-throughput reports, second, third (strict) and fourth (rows corrected after the third) independent readings. One JSON per paper |
| `pdf/<PMID>.pdf`, `fulltext/`, `supp/<PMID>/`, `inbox_pdf/` | papers, full texts, supplements, staging for downloads |
| `kd_project_table.tsv.gz` and `_README.md` | project table |
| `tables/` | the four tables and their README |
| `manual_check.html`, `manual_check_sample.tsv` | manual check page, 56 rows with links to the PDF page |
| `supplements_needed.html`, `pdf_remaining_all.html` | files and papers still needed, with links |
| `HANDOFF.md` | brief for verification agents |

## Open points, in the order they matter

1. **Download the files in `supplements_needed.html`** (part A has 35 exact requests, part B the papers with rows that depend on a supplement) and the 9 papers without a PDF (`pdf_remaining_all.html`). Save supplements under `supp/<PMID>/` and missing papers as `pdf/<PMID>.pdf` or in the Downloads folder for script 99. About 600 rows are UNVERIFIABLE, 79% of them wait for a supplement. After the files arrive, run a verification agent for the affected PMIDs, then the pipeline.
2. **Manual check:** open `manual_check.html`, mark 56 rows correct, wrong or cannot see, save the TSV. If a noticeable share is wrong, repeat the check of RNA and construct columns for all papers.
3. **Rows of table 3 with a clear cause:** 598 rows with an RNA error where the paper does not print the sequence, 280 protein errors, 305 not confirmable. Some can be resolved with the files in point 1.
4. **Mutant rows that store the wild-type RNA sequence** (mutation only in `RNA_mutation`) are flagged but not rewritten.
5. **Protein replacements without a confirmed accession** are not done (zebrafish Ybx1 31399345, MthL1 16330048, pig thrombin 11735341, SmAP of archaea 32422160, LS4 and LS12 variants 34219162).
6. **Report:** fill the draft with the results of the manual check, then decide on a final form. The same numbers go into `docs/KD_DATABASE_AUDIT.md` through script 103.

## Decisions pending with the project owner

- Delete `data/external/kd_audit/.browser_profile` (Playwright profile with login cookies from one test)? Not approved so far.
- Contact Elsevier support if the ScienceDirect block of the owner's IP persists? The Cell Press links now go to `cell.com`.
- Commit the new scripts and documents? Nothing is committed until requested.
- The data package for Max and Michael (`share_affinity/`, `affinity.zip`) is on the owner's side.

## Rules that apply to this work

- Documents in English, chat in Russian. No dashes as pauses and no semicolons joining clauses in documents.
- No commit, push, deletion or move without an explicit request. The original table and PMCN are never edited.
- Nothing is sent to external services except public lookups by accession, PMID or DOI. The owner's e-mail is never sent.
- Papers are obtained only from open sources and from the owner's own downloads. No bypass of captchas, logins or bot checks.

## How to resume

1. Read this file and the last lines of `docs/KD_AUDIT_LOG.md`.
2. Check that the tables are current: compare `tables/tables_summary.tsv` with the numbers above.
3. If new papers or supplements arrived: copy them as described in open point 1, run `python3 scripts/99_collect_pdfs.py ingest`, start verification agents with the brief in `HANDOFF.md`, then the pipeline above and `python3 scripts/log_entry.py "..."`.
4. If nothing new arrived: continue with the manual check (point 2) or with the next project task. The tables in `tables/` can be sent as they are.
