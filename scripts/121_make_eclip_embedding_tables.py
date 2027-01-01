#!/usr/bin/env python3
"""Script 121: two small tables that let script 66 embed every protein and every RNA of the in vivo track (script 118) with `--tsv`.

Script 66 reads one table (protein_name, rna_sequence, protein_sequence) and embeds its unique proteins (stage proteins) or unique RNAs (stage rna). The track has 173 proteins and
99,129 RNAs spread over many files, so the proteins go into one table (one dummy RNA) and the RNAs into another (one short dummy protein).
Input   <track>/{genomic,cross_neg}/{train,val,test}.tsv and <track>/probe/cross_neg_probe/test.tsv
Output  <out_dir>/proteins_for_embedding.tsv and <out_dir>/rnas_for_embedding.tsv, a summary line with the counts. Proteins longer than 1,022 residues are counted, script 66 cuts them.
Usage   python3 -I scripts/121_make_eclip_embedding_tables.py --track data/benchmarks/eclip_invivo --out_dir data/embeddings_eclip_invivo
        python3 -I scripts/121_make_eclip_embedding_tables.py selftest
"""
import argparse, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["protein_name", "protein_sequence", "rna_sequence"]


def make(frames):
    allp = pd.concat([f[COLS] for f in frames], ignore_index=True)
    prot = allp.drop_duplicates("protein_name")[["protein_name", "protein_sequence"]].reset_index(drop=True)
    assert prot.protein_name.is_unique and prot.protein_sequence.notna().all()
    prot = prot.assign(rna_sequence="ACGU" * 5)
    rna = allp.drop_duplicates("rna_sequence")[["rna_sequence"]].reset_index(drop=True).assign(protein_name="dummy", protein_sequence="M")
    return prot[COLS], rna[COLS]


def selftest():
    a = pd.DataFrame({"protein_name": ["A", "A", "B"], "protein_sequence": ["MKV", "MKV", "MLL"], "rna_sequence": ["AC", "GU", "AC"]})
    p, r = make([a, a])
    assert list(p.protein_name) == ["A", "B"] and len(r) == 2 and set(r.rna_sequence) == {"AC", "GU"}
    print("selftest ok")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    t = ROOT / a.track
    frames = [pd.read_csv(t / k / f"{s}.tsv", sep="\t", usecols=COLS) for k in ("genomic", "cross_neg") for s in ("train", "val", "test")]
    frames.append(pd.read_csv(t / "probe/cross_neg_probe/test.tsv", sep="\t", usecols=COLS))
    p, r = make(frames)
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    p.to_csv(out / "proteins_for_embedding.tsv", sep="\t", index=False)
    r.to_csv(out / "rnas_for_embedding.tsv", sep="\t", index=False)
    print(f"{len(p)} proteins ({int((p.protein_sequence.str.len() > 1022).sum())} longer than 1022 residues), {len(r)} RNAs")


if __name__ == "__main__":
    main()
