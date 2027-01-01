# Tasks

State of 2026-12-30. Owner "owner" is the project owner. Sources of every item: `NEXT_STEPS.md` (open checks), `docs/HYPOTHESIS_TESTS.md` (tests), `docs/KD_AUDIT_STATE.md` (KDBI-RP audit).

## Running now or next on this machine

| Task | State | Next action |
|---|---|---|
| Hypothesis tests, in vitro track (probe v2, cluster bootstrap, anchor strata) | Stages A, C, D and E done (nearest-protein, frozen heads, ablation, embedding displacement) | Stage F (affinity, V2 and V4 checkpoints) failed: `openpyxl` is missing in the VM environment, see `wiki/vm.md` |
| In vivo track (script 118) | Built, nearest-protein baselines done | Models on the track need the VM (block H) |
| RNAInterAct for H4 | Archive downloaded, converted, shortcut baselines done (script 119) | Transfer tests need the eCLIP track in the same format and the VM |
| Documentation | Updated on 2026-12-29 and 2026-12-30 | Keep wiki and `log.md` current |
| Commands for the VM | Runner and step list written, not run | `docs/VM_COMMANDS_2026-12-31.md`, step 1 first |
| Answers of the owner | Form written | `docs/OPEN_QUESTIONS_FOR_OWNER.md` |

## Needs the GPU VM

| Task | Where specified |
|---|---|
| Frozen heads and V2, V4 on probe v2, 3 seeds, then cluster bootstrap against nn1 and the RNA prior | `docs/HYPOTHESIS_TESTS.md` section 5, blocks A to C |
| Ablation of foundation-model embeddings (H10, T4) | block D |
| Embedding displacement by domain substitutions (E1) | block E |
| Affinity ranking with a checkpoint (H9) | block F |
| Structure similarity against cosine (E2) | block G, needs Foldseek and AlphaFold models |
| In vivo track: frozen heads | Stage I of `scripts/run_hypothesis_vm.sh`, needs the track copied to the VM (`docs/VM_COMMANDS_2026-12-31.md`) |
| Coverage of both tracks | Table in `docs/HYPOTHESIS_TESTS.md` section 2c, update it after every run |

## Needs something from someone

| Task | Blocked by |
|---|---|
| Thesis eCLIP table (736,347 positives) | Max or Michael, see `people-and-requests.md` |
| Matched-annotation negatives (H15) | Michael |
| TabPFN baseline (H3) | Permission to install `tabpfn` on the VM |
| LAMAR and ESM-C embeddings (T3, H11) | Checkpoints and licences |
| Per-protein CNN, RNA-FM fine-tuning, protein-variant ranking (H2, H6, A4) | Decision which to start, then code |

## Documentation and data cleanup (from the reviews of 2026-12-29)

| Task | State |
|---|---|
| KDBI-RP gold table: 8 unverifiable rows, 110 rows with RNA outside ACGU, 84 duplicate rows, implausible Kd, flags without correction | Recorded in `NEXT_STEPS.md`, tables not changed by owner decision |
| Cluster bootstrap for all reported intervals (scripts 59, 69, 80, 88 resample proteins) | Script 111 exists, tables not yet regenerated |
| v3a name overlap (1 test, 2 val names, 1 test and 5 val sequences also in train) | Documented, V2 and V4 on v3a not rerun |
| Chao et al. 2010 rows of the literature table not compared with the paper | Needs the PDF: https://doi.org/10.1101/gad.1862910 (Fig 5B and 6C) |
| Nine KDBI-RP papers without full text | `data/external/kd_audit/pdf_remaining_all.html` |
| Label definitions of HTR-SELEX, RBNS and RNAcompete in the upstream repositories were not reviewed | Needs a review session with those repositories |
