# Commands for the GPU VM, 2026-12-31

All commands are copied into the chat and nothing is run from this machine. Step 0 only reads. Every later step writes only into new folders (`results/hypothesis_vm/`, `results/v3b_frozen_p2/`, `results/v3b_ablation/`, `results/embedding_perturbation*/`, `data/benchmarks/*_v2/`, `data/embeddings_v3b_*/`) and skips outputs that exist, so a step can be started again after an interruption. VM layout and pitfalls: `wiki/vm.md`. Test protocol and decision rules: `docs/HYPOTHESIS_TESTS.md`.

The runner is `scripts/run_hypothesis_vm.sh`. It passed `bash -n` and `preflight_lint.py` (one warning, no `set -e`, intended so that one failed run does not stop the others). The stages were not executed on the VM and are marked not verified.

## Step 0, local: push the code (needs your confirmation) and connect

```bash
# local shell, variables as in docs/VM_RUNBOOK.md section 1
cd "$LOCAL" && git status -sb | head -3 && git log --oneline -3     # the commit with scripts/run_hypothesis_vm.sh must be pushed first
$SSH $HOST
```

## Step 1, on the VM: read-only inspection (about 1 minute)

```bash
cd /vol/space/protein_rna_ml && git pull && source /vol/space/venv_emb/bin/activate
bash scripts/run_hypothesis_vm.sh check 2>&1 | tee /tmp/hypothesis_check.txt
```
Paste the whole output into the chat. It lists git state, Python and GPU, free disk, which data, embedding and checkpoint files exist and their sizes. Items that print `MISSING` tell which later stage cannot run. This also answers the open questions of `wiki/vm.md`.

## Step 2, stage A, CPU, about 2 minutes: probe v2

`mmseqs` is not installed on the VM (step 1 of 2026-12-31). Stage A therefore builds probe v2 and prints its checksum, the nearest-protein baseline and the bootstrap tables are made locally.

```bash
nohup bash scripts/run_hypothesis_vm.sh A > results/hypothesis_vm_A.out 2>&1 &
tail -f results/hypothesis_vm/A.log        # Ctrl-C ends tail only
```
Paste: the last 30 lines of `results/hypothesis_vm/A.log` and `cat results/hypothesis_vm/probe_v2_md5.txt`. Expected from the local run: 12,550 pairs, protein rate oracle about 0.507, length match 0.500. The checksum is compared with the local file. If the two differ the local score tables do not follow the VM probe rows, and script 111 stops with a message.

## Step 3, stage C, GPU optional, about 1 hour: frozen heads on probe v2

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader     # nothing else should use the GPU
nohup bash scripts/run_hypothesis_vm.sh C > results/hypothesis_vm_C.out 2>&1 &
tail -n 5 results/hypothesis_vm/C.log
```
15 runs (4 heads in mode std and the bilinear head in mode xneg, 3 seeds). The runbook records about 3 minutes per run. The cluster bootstrap against nn1 and the RNA prior runs at the end.
Paste: `cat results/v3b_frozen_p2/*/results.json | head -80` and the last lines of the log.

## Step 4, stage D, GPU optional, about 1 hour: is the foundation model needed

```bash
nohup bash scripts/run_hypothesis_vm.sh D > results/hypothesis_vm_D.out 2>&1 &
```
Builds four replacement embedding folders (RNA 1 to 3-mer frequencies, RNA random vectors, protein composition, protein random vectors) and runs the bilinear xneg head on each, 3 seeds. Paste: the last 30 lines of `results/hypothesis_vm/D.log`.

## Step 5, stage E, GPU, 30 to 60 minutes: embedding displacement by domain substitutions

```bash
nohup bash scripts/run_hypothesis_vm.sh E > results/hypothesis_vm_E.out 2>&1 &
```
Starts with a 5-protein smoke test. Paste: `cat results/embedding_perturbation_smoke/summary.json | head -40` first, then `head -c 3000 results/embedding_perturbation/summary.json`.

## Step 6, stage F, about 5 minutes: affinity ranking with V2 and V4 checkpoints

Needs the checkpoint names from step 1 (the `ls models/saved` part). If they differ from the defaults:
```bash
export CKPT_V2=models/saved/<v2 folder>/best_model.pt CKPT_V4=models/saved/<v4 folder>/best_model.pt
bash scripts/run_hypothesis_vm.sh F 2>&1 | tail -20
```
Paste: `cat results/affinity_rank_check/v4_s42.json | head -60`.

## Step 7, stage H: in vivo track (needs `mmseqs`, not available on the VM)

```bash
nohup bash scripts/run_hypothesis_vm.sh H > results/hypothesis_vm_H.out 2>&1 &
```
Rebuilds the eCLIP cluster track, the nearest-protein baselines and the composition baselines of script 120 on the VM. It reproduces what was run locally and is optional. Frozen heads on the eCLIP track need embeddings of its proteins and RNAs and are not part of the runner (see `docs/HYPOTHESIS_TESTS.md` block H).

## Stage I (added 2027-01-01): frozen heads on the in vivo track

The track was built locally (it needs `mmseqs`). Copy it to the VM first, 171 MB, from the local machine. The command writes one new folder on the VM:
```bash
rsync -avP -e "ssh -i <key> -p <port>" /Users/zahalae/Desktop/protein_rna_ml/data/benchmarks/eclip_invivo <login>@<host>:/vol/space/protein_rna_ml/data/benchmarks/
```
Then on the VM:
```bash
cd /vol/space/protein_rna_ml && git pull --no-edit && source /vol/space/venv_emb/bin/activate
nohup bash scripts/run_hypothesis_vm.sh I > results/hypothesis_vm_I.out 2>&1 &
sleep 20; tail -n 8 results/hypothesis_vm/I.log
```
It embeds the 173 proteins (ESM-2) and 99,129 RNAs (RNA-FM, about 5 minutes), then trains 24 heads (genomic and cross-protein negatives, heads rna, concat, bilinear with ordinary labels and bilinear with cross-protein negatives, 3 seeds). Proteins longer than 1,022 residues are cut by script 66. The xneg sampler draws partner proteins from all training proteins (one data source), so the cell line is not matched there. Results go to `results/eclip_invivo_frozen/`.

## Watching several stages at once

`bash scripts/run_hypothesis_vm.sh status` (read-only) prints the running processes, the GPU, the number of finished runs per stage against the expected number, the last two lines of the log of each stage, and logs that contain `FAILED` or a traceback. Stages that use the GPU should run one after another. Repeat with `watch -n 60 'bash scripts/run_hypothesis_vm.sh status'` (Ctrl-C ends it).

## Step 8, local: bring the results back

```bash
rsync -avPn -e "$SSH" $HOST:$VMDIR/results/{hypothesis_vm,v3b_frozen_p2,v3b_ablation,embedding_perturbation,embedding_perturbation_smoke,affinity_rank_check,cluster_bootstrap,probe_v2} "$LOCAL/results/"    # dry run first
rsync -avP  -e "$SSH" $HOST:$VMDIR/results/{hypothesis_vm,v3b_frozen_p2,v3b_ablation,embedding_perturbation,embedding_perturbation_smoke,affinity_rank_check,cluster_bootstrap,probe_v2} "$LOCAL/results/"
cd "$LOCAL" && python3 -I scripts/117_collect_hypothesis_results.py
```
The score tables `scores_*.tsv.gz` of the frozen runs stay in the result folders (small). Embeddings and checkpoints are not copied.

## What each result decides

| Stage | Decision it informs | Rule |
|---|---|---|
| C | Do frozen heads exceed the nearest-protein baseline on a probe without shortcuts | Paired cluster interval of head minus nn1 excludes 0 |
| D | Are ESM-2 and RNA-FM embeddings needed (H10, T4) | `scripts/113` header |
| E | Does the embedding carry domain information (E1) | `scripts/112` header |
| F | Does a model rank RNAs by affinity (H9) | `scripts/116` header, 6 groups only |
| H | In vivo reference numbers on the VM | Must equal the local numbers of `wiki/results-index.md` |

## Not verified

The stages on the VM, the presence of `data/embeddings_v3b/` and of the checkpoints, whether script 67 accepts the extra columns of the probe v2 file, and the run time of stages C and D. Step 1 answers the first two, the first lines of the logs of stages A and C answer the third.
