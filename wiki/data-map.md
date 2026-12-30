# Data map

Paths are relative to the repository root. "Tracked" means in git. Sizes were read on 2026-12-29 and 2026-12-30 and iCloud placeholders can show smaller sizes on disk. Detail on provenance: `docs/DATA.md`, `docs/DATA_SOURCES_AND_DOWNLOADS.md`.

## Local machine

| Path | Content | Tracked | Rebuilt by |
|---|---|---|---|
| `data/generalized_v3a/`, `data/sanitized/generalized_v3a/` | in vitro pairs, protein-name split (494 proteins, 2,658,999 pairs) | no | scripts 22, 40 |
| `data/generalized_v3b/` | same pairs, protein-cluster split (375 / 55 / 64 proteins) | no | script 58 `build` |
| `data/benchmarks/v3b_cross_neg/`, `v3a_cross_neg/` | old probe of script 53 (shortcuts, see `scripts/109`) | no | script 53 |
| `data/benchmarks/v3b_cross_neg_v2/`, `v3a_cross_neg_v2/` | probe v2 | no | script 110 |
| `data/benchmarks/skipper_eclip/` | eCLIP benchmark tables, `fixlen_151_all.tsv` (173 proteins, 101,012 rows) | no | scripts 41, 42 |
| `data/benchmarks/eclip_invivo/` | stand-alone in vivo track (cluster split, probe) | no | script 118 |
| `data/splits/{rbns,htr_selex,htr_selex_prjeb47428}/` | phase 1 splits with `split_map.tsv` | no | script 01 |
| `data/external/kd_audit/` (3.0 GB) | KDBI-RP audit, original `sheet1.pkl`, corrected copy, four tables in `tables/` | no | scripts 94 to 108, see `docs/KD_AUDIT_STATE.md` |
| `data/external/Database.xlsx`, `dataset with affinities.xlsx` | KDBI-RP export and the hand-curated affinity sheet | no | source files |
| `data/external/rpiembeddor2/` | clone of the thesis repository with `master_thesis_print_version.pdf` | no (own `.git`) | `git clone` |
| `data/external/rnainteract/` | public RNAInterAct archive and its extraction (`raw/RNAInterAct/*.parquet`) | no | download, see `sources-thesis-data.md` |
| `data/external/external_benchmark_expanded.tsv` | 540 literature pairs | yes | script 31 |
| `share_affinity/` | package for collaborators (README tracked, data not) | README only | script 93 |
| `rnacompete_analysis/`, `htr_selex_analysis/`, `rbns_analysis/`, `htr_selex_prjeb47428/` | upstream data-processing repositories | no (own `.git`) | see `docs/DATA_SOURCES_AND_DOWNLOADS.md` |
| `results/` | metrics, small tables, summaries | mostly | scripts, see `results-index.md` |

## Properties that cause trouble

- iCloud evicts files. A file with size but zero blocks (`ls -ls`) hangs `cat` and `scp`. `brctl download <path>` fetches it, long reads are run in the background.
- Parquet files need `pyarrow`, which is not installed. `duckdb` is available and reads them (`duckdb.sql("select ... from 'file.parquet'")`).
- `mmseqs` is installed locally (`/opt/homebrew/bin/mmseqs`). Foldseek is not.

## On the VM

See [`vm.md`](vm.md): embeddings, checkpoints, score tables and the large tables.
