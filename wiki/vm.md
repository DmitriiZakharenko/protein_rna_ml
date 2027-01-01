# GPU VM

Source: `docs/VM_RUNBOOK.md` (checked against the scripts on 2026-11-26). Items marked not verified were read in the code or the logs and not executed.

## Access and layout

| Item | Value |
|---|---|
| Login, key | filled in locally, not stored in the repository |
| SSH port | 30021 (the earlier port 30047 is obsolete) |
| Project directory | `/vol/space/protein_rna_ml` (a git clone, code arrives by `git pull`) |
| Environment | `/vol/space/venv_emb` (Python 3.11, torch 2.6 with CUDA, transformers, multimolecule, fair-esm, scipy, matplotlib). The conda environment `prna` is older and cannot import multimolecule |
| GPU | Tesla P100, 16 GB. Embedding and training jobs compete for it |
| Activate | `source /vol/space/venv_emb/bin/activate` |

## What lives only on the VM (not in git)

- Embeddings: `data/embeddings_v3b/` (`prot_esm2.npz` 1280 values per protein, `rna_rnafm.npz` 640 per RNA), `data/embeddings_tf/`
- Checkpoints: `models/saved/` (names printed in the runbook: `generalized_v2`, `generalized_v4_phase3a`, `v2_v3b_seed42`, `v4_v3b_seed42`)
- Score tables `scores_*.tsv.gz`, per-run logs and most result folders before they are copied back
- Large data tables (`data/generalized_v3b/`, probes, eCLIP tables). Their presence on the VM is not verified for each file

## Sync

- Code, local to VM: commit and push locally on request, then `git pull` on the VM. A single file can go by `scp`, which timed out once.
- Results, VM to local: `rsync -avPn` first (dry run), then without `-n`. Embeddings, checkpoints and score tables stay on the VM.
- `results/esm_layer_profile/*.npz` is not git-ignored, so a copied folder must not be added with `git add`.

## Before a run (read-only checks)

`git status -sb`, `nvidia-smi`, `pgrep -fa "run_v3b|66_embed|67_frozen|80_esm|81_rnafm|06_train|21_train|51_eclip"`, `df -h /vol/space`, and the file list of section 8 of the runbook (`ls -la data/generalized_v3b/ data/embeddings_v3b/ data/benchmarks/v3b_cross_neg/cross_neg_probe/ results/v3b/protein_split_map.tsv`).

## Known pitfalls

- `analyze` before `embed` has finished fails with FileNotFoundError.
- Rerunning script 80 `embed` replaces `esm2_layers.npz`, so the file is copied first.
- Runners with `set -u` and without `set -e` continue after a failed step, per-run logs are read.
- `run_v3b_mechanistic.sh` defaults to the `prna` interpreter, `PYTHON=python` is passed with the venv active.
- RNA-FM needs `venv_emb`, script 66 uses `--rna_backend hf`.
- `fair-esm` is imported as `esm`. Installing a package needs approval.
- conda channels were unreachable from the VM, pip worked (2026-10-30).
- The host key changed once, the section 8 checks are repeated after a reconnect.
- `scripts/58 split` refuses to overwrite the split map without `--force`.
- One seed is not a basis for a layer decision.

## Runners (`scripts/run_*.sh`)

`run_v3b_frozen.sh`, `run_v3b_layers.sh`, `run_v3b_tf.sh`, `run_v3b_diagnostics.sh`, `run_v3b_overnight.sh`, `run_v3b_mechanistic.sh`, `run_v3b_report.sh`, `run_eclip_step1.sh`, `run_eclip_finetune.sh`, `run_cross_neg_diag.sh`, `run_invitro_cross_probe.sh`, `run_new_checks.sh`. Inputs, variables and outputs of each are in section 4 of the runbook.

## Commands for the new tests

Blocks A to H of `docs/HYPOTHESIS_TESTS.md` section 5 (probe v2, nearest-protein baselines, frozen heads, ablations, embedding perturbation, affinity ranking, in vivo track). They are not verified on the VM. Each block starts with `cd /vol/space/protein_rna_ml && git pull && source /vol/space/venv_emb/bin/activate`.

## State read on 2026-12-31 (`scripts/run_hypothesis_vm.sh check`, verified)

| Item | Value |
|---|---|
| Git | `main` is the merge of the VM commit `750fb3d` (per-layer ESM-2 correlation tables) with `origin/main`, ahead of origin by 2 commits. The VM keeps stashes: `vm-regenerated-results` (tracked result files that were regenerated) and `vm-untracked-conflicts` (VM copies of files that origin tracks) |
| Python | `/vol/space/venv_emb/bin/python3`, torch 2.6.0+cu124, CUDA available, multimolecule imports |
| GPU, disk | Tesla P100 16 GB idle, `/vol/space` 3.9 TB with 3.4 TB free |
| Data present | `data/generalized_v3b/{train 725 MB, val 105 MB, test 106 MB}`, `data/embeddings_v3b/prot_esm2.npz` (1.3 MB), `rna_rnafm.npz` (1.3 GB, 867,522 RNAs x 640), old probe `test.tsv` (27 MB), `results/v3b/protein_split_map.tsv`, `results/homology_audit/v3b_test_protein_identity.tsv`, `results/esm_layer_profile/domains.tsv`, `data/benchmarks/skipper_eclip/fixlen_151_all.tsv` (93 MB). Untracked: `data/embeddings_tf/`, `data/embeddings_v3b_L0/`, `data/embeddings_v3b_L18/` |
| Checkpoints in `models/saved/` | `generalized_v2`, `generalized_v3a`, `generalized_v4_phase3a`, `v2_v3a_seed0`, `v2_v3a_seed1`, `v2_v3b_seed0`, `v2_v3b_seed42`, `v4_v3b_seed42`, `v4x_v3b_seed42`, the `domain_v2_*` runs and ten `skipper_eclip_*` runs |
| Not installed | `mmseqs` and `foldseek` (the nearest-protein baseline of script 59, the cluster split of script 118 and the structure similarity need them, so they run on the local machine) |
| Missing | `share_affinity/literature/*.tsv` (ignored by git until 2026-12-31, tracked now, arrives with `git pull`) |
| Difference VM against repository | `results/v3b_report/v3b_probe.json` differs between the VM copy (in stash) and the tracked file. `v4x_results.json` and `v4_concat_bi_results.json` are identical |

- `openpyxl` is missing in `venv_emb`. Script 87b imports script 51, which imports script 11, which needs it. Stage F fails with an ImportError until `pip install openpyxl` is run (listed in `requirements.txt`, installation needs approval).

## Open points about the VM

- Cause of the difference in `results/v3b_report/v3b_probe.json` (command: `git show "stash@{0}^3:results/v3b_report/v3b_probe.json" | diff - results/v3b_report/v3b_probe.json | head -40` on the VM).
- Installation of `mmseqs` (needs approval) if the baselines are to run on the VM.
