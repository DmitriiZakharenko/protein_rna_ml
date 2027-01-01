# Wiki log

Newest entries at the bottom. One line per change, with the date.

- 2026-12-30: Wiki created (index, vm, data-map, sources-thesis-data, results-index, decisions, people-and-requests, tasks) from the documents of the repository and the work of 2026-12-29 and 2026-12-30.
- 2026-12-30: Public RNAInterAct archive found through the bioRxiv paper, downloaded and read. The thesis eCLIP table is not public.
- 2026-12-30: Script 119 run on the public RNAInterAct archive, protein-memorisation shortcut 0.733 recorded in the log, results index and tasks.
- 2026-12-31: Script 120 (split gap with composition features, 0.768 against 0.512), VM runner `scripts/run_hypothesis_vm.sh` and `docs/VM_COMMANDS_2026-12-31.md`, owner question form `docs/OPEN_QUESTIONS_FOR_OWNER.md`.
- 2026-12-31: Project rules written to `CLAUDE.md` (log and wiki with every task, git workflow, method). VM `git pull` failed with divergent branches: the VM has one local commit (750fb3d, `results/esm_layer_profile/layer_bootstrap.tsv` and `layer_correlation.tsv`) and uncommitted regenerated result files.
- 2026-12-31: Output of `check` on the VM read: all data and the V2 and V4 checkpoints present, `mmseqs` missing, `share_affinity/literature` missing (now tracked in git), `results/v3b_report/v3b_probe.json` differs between the VM copy and the repository. Runner stages A, C and H adapted.
- 2026-12-31: Stage A run on the VM. Probe v2 built there has MD5 `dd11c69e490b14b31158e65aa2ee5f0d`, identical to the local file, so the local nearest-protein scores follow the same rows. `results/v3b_report/v3b_probe.json` of the VM holds more scorers (V2 and V4 seed 42, frozen heads) and a different nn1 interval [0.5658, 0.6890] than the tracked file [0.5815, 0.6794] (a partial local run), the VM versions are to be copied into the repository.
- 2027-01-01: Full script 69 tables copied from the VM into `results/v3b_report/` (replace the partial local run), interval check of NEXT_STEPS closed. Frozen-head runs of stage C not yet on the local machine.
- 2027-01-01: Stage C results (15 frozen-head runs on probe v2) copied from the VM and analysed with the cluster bootstrap. Frozen heads 0.50 to 0.54 on probe v2, nn1 0.651. Record in EXPERIMENT_LOG.md and results-index.
- 2027-01-01: Coverage table of in vitro and in vivo tests added (`docs/HYPOTHESIS_TESTS.md` 2c). Stage I (frozen heads on the eCLIP track) and script 121 written, not run.
- 2027-01-01: `status` command added to `scripts/run_hypothesis_vm.sh` (progress of all stages, read-only).
- 2027-01-01: Stage D results (12 ablation runs) copied and analysed: RNA 1-3-mers 0.560 against 0.539 for the full model, random protein vectors 0.543, so RNA-FM and ESM-2 are not shown to be needed on probe v2.
- 2027-01-01: Stage E results analysed (decision: not supported, layer 21 reversed, layer 10 +30 percent). Stage F failed on the VM: `openpyxl` missing in `venv_emb`.
- 2027-01-01: Stage I (24 frozen heads on the eCLIP track) and stage F (affinity ranking) analysed. Frozen heads 0.55 to 0.585 on the eCLIP probe against 0.500 for the RNA prior. Affinity ranking not supported. Stage J (ablation on eCLIP) added to the runner.
- 2027-01-01: Stage J (12 ablation runs on the eCLIP track) analysed: RNA 1-3-mers match RNA-FM, ESM-2 beats random protein vectors by 0.095 but not composition.
- 2027-01-01: Owner answers recorded (probe v2 headline in README, next code H2 per-protein CNN, V2 and V4 on probe v2, H6 design). Script 122 (H2) written and started locally, stage K (V2 and V4 on probe v2) added to the runner, H6 design review added to `docs/HYPOTHESIS_TESTS.md` 4.6.
- 2027-01-01: H2 run locally (173 per-protein CNNs): mean 0.761 against single MLP 0.742, paired difference +0.019 (+0.006 to +0.031), not shown equal. Recorded in EXPERIMENT_LOG.md.
