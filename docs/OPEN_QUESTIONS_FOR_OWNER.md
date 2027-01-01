# Open questions for the project owner

Answers given in chat on 2027-01-01: A4 yes (probe v2 is the headline benchmark, done in README), A1 per-protein CNN (H2) and V2 and V4 on probe v2 and H6 design ("nothing new yet" was also ticked, taken as no constraint), C1 to C5 not to be touched yet, B1 the owner asks for the thesis eCLIP table personally. Unanswered items below stay open.

Date: 2026-12-31. How to answer: mark an option with `[x]` and, where useful, write in the line `Answer:`. Anything left empty is treated as "not decided" and nothing is changed for it. After editing, the file can be handed back with "read the answers", and the answers are applied and moved to `wiki/decisions.md`. A recommendation is given where one exists, it is not applied without your mark.

## A. Tests and models

**A1. Which new training code to write next** (each needs a design review first, see `docs/HYPOTHESIS_TESTS.md` section 4)
- [ ] H2, per-protein one-hot CNN baseline on eCLIP (compares single model and protein-specific models)
- [ ] H6, fine-tuning RNA-FM with frozen protein embeddings (GPU, at least 24 GB, the VM has a 16 GB P100, so this needs smaller layers or another machine)
- [ ] A4, ranking over protein variants of RNAcompete
- [ ] none for now
Recommendation: H2 first (runs on the P100, answers the thesis comparison of single and per-protein models). Answer:

**A2. TabPFN baseline (H3).** Needs `pip install tabpfn` on the VM.
- [ ] allowed, install on the VM
- [ ] not allowed, use scikit-learn gradient boosting instead
Recommendation: gradient boosting (no installation, the question of H3 is whether a tabular model matches the MLP). Answer:

**A3. LAMAR and ESM-C embeddings (T3, H11).** Do you have access to the checkpoints, and are they allowed on the VM?
- [ ] yes, checkpoint source: ______
- [ ] no, skip T3 and H11
Answer:

**A4. Probe v2 as the headline benchmark.** The README and `NEXT_STEPS.md` still call the old cross-protein probe the headline benchmark.
- [ ] yes, probe v2 with cluster intervals becomes the headline, the old probe stays as a comparison
- [ ] no, keep the old probe as headline
Recommendation: yes, the old probe carries shortcuts (protein rate 0.593 to 0.597, length match 0.675 to 0.689). Answer:

**A5. Rerun V2 and V4 on v3a without the overlapping names and sequences** (1 test and 2 validation names, 1 test and 5 validation sequences also occur in train). Needs the VM.
- [ ] yes
- [ ] no, state the overlap only (already done in README and METHODS)
Answer:

**A6. Regenerate every reported interval with the cluster bootstrap** (README, `docs/METHODS.md`, scripts 59, 69, 80, 88).
- [ ] yes, all tables
- [ ] only the headline numbers (nearest-protein baseline, frozen heads, V2, V4)
- [ ] no
Recommendation: headline numbers first. Answer:

## B. Data and people

**B1. The thesis eCLIP table (736,347 positives, 173 proteins).** The public repository has no data (see `wiki/sources-thesis-data.md`).
- [ ] I ask Max
- [ ] I ask Michael
- [ ] I do not know who has it, please draft a request text for both
Answer (and what you know about its origin and why our table has 50,506 positives):

**B2. Matched-annotation negatives (H15).** Michael creates them according to the notes.
- [ ] status known: ______
- [ ] not started, ask Michael
Answer:

**B3. The affinity package `share_affinity.zip`.** The old archive was deleted.
- [ ] it was already sent, no rebuild needed
- [ ] not sent yet, rebuild the archive and use the current message text
- [ ] send a leaner variant without the `*_long.tsv.gz` files (about 150 MB)
Answer:

**B4. FASTK rows 28 to 33 of `literature_affinity.tsv`** are group ranges without a per-RNA value (the table would have 128 rows without them).
- [ ] keep
- [ ] remove
Answer:

**B5. Chao et al. 2010 (rows 11 to 15 and 114).** The paper (https://doi.org/10.1101/gad.1862910, Fig 5B and 6C) was never compared.
- [ ] the PDF is placed in `~/Downloads`, please compare
- [ ] leave unverified, keep the note in the README
Answer:

## C. KDBI-RP audit (tables are not changed until you decide)

Findings of the review of 2026-12-29 are in `NEXT_STEPS.md`.

**C1. Rows of table 1 (gold) whose reading says UNVERIFIABLE (8 rows).**
- [ ] move to table 2 or 3
- [ ] keep and state the exception in the README of the tables
Recommendation: move. Answer:

**C2. 110 gold rows with RNA outside ACGU (51 trailing spaces, 51 with N, the rest modified bases).**
- [ ] strip whitespace and add a column `rna_nonstandard`, keep all rows
- [ ] strip whitespace and drop rows with N or modified bases from table 1
Recommendation: first option. Answer:

**C3. 84 exact duplicate rows in table 1 (88 in table 3).**
- [ ] add a column `duplicate_of`, keep rows
- [ ] drop duplicates
Recommendation: column, then drop only for modelling. Answer:

**C4. Kd values of 2e-12 M or below (rows 287, 288, 1707, 1716, 4191) and 0.022 M (row 272), and 15 inhibition constants of 0.1 to 0.7 M in table 3.**
- [ ] check the papers for these rows first
- [ ] flag them as `kd_suspect` and keep
Answer:

**C5. Nine papers without full text** (`data/external/kd_audit/pdf_remaining_all.html`).
- [ ] I will download them, expected place: `data/external/kd_audit/inbox_pdf/`
- [ ] skip
Answer:

## D. VM and work organisation

**D1. VM details unknown to the wiki.** After step 1 of `docs/VM_COMMANDS_2026-12-31.md`, which folders exist and how much disk is free will be filled into `wiki/vm.md`.
- [ ] I run step 1 and paste the output
Answer:

**D2. Push of new commits.** Local commits not pushed after your last confirmation exist when this file is created.
- [ ] push after each batch of work without asking again this week
- [ ] ask every time
Answer:

**D3. Remaining style cleanup** (long dashes and semicolons remain in `docs/archive/`, `docs/DATA_QUALITY_DATASETS.md` en dashes in headings, `reports/*.html`).
- [ ] clean `docs/` and the HTML reports too
- [ ] leave the archive as it is
Answer:

**D4. Priority order of the hypothesis tests** (default: C, D, E, F, H as in `docs/VM_COMMANDS_2026-12-31.md`).
- [ ] default order
- [ ] different order: ______
Answer:

**D5. Anything else you want to record in the wiki** (contacts, deadlines, paper plans):
Answer:
