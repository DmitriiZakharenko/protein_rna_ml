#!/usr/bin/env python3
"""Script 105: make the sequence columns of the corrected COPY consistent with their labels (run after scripts 94 and 95).

Scope: rows of papers listed in verification/done_pmids.txt.
Protein: for a row with one UniProt accession whose stored raw sequence equals the UniProt sequence, mutated_sequence is rebuilt by applying every
point mutation of protein_mutation (wild-type residue checked, labels such as R7E/K60E/R70E or R7E, K60E), mutated_cropped_sequence is the region slice
and both length columns follow. A row is left unchanged (and listed in sequence_rebuild_skipped.tsv) when a mutation does not fit the sequence
(for example a paper numbering that differs from UniProt) or the region cannot be parsed.
RNA: tabs, spaces and apostrophes are removed from RNA_sequence_chain1/2 and 'RNA length (chain_1)' is set to the sequence length.
Output: Database_corrected.pkl/.tsv.gz (in place), sequence_rebuild_log.tsv, sequence_rebuild_skipped.tsv
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"


def s(x):
    return "" if pd.isna(x) else str(x).strip()


def main():
    df = pd.read_pickle(D / "Database_corrected.pkl")
    done = set((D / "verification/done_pmids.txt").read_text().split())
    log, skipped = [], []

    def setv(i, col, new):
        old = df.at[i, col]
        if str(old) != str(new):
            log.append(dict(Num=df.at[i, "Num"], column=col, old=s(old)[:50], new=s(new)[:50]))
            df.at[i, col] = new

    for i in df.index[df["PubMed ID"].astype(str).isin(done)]:
        for c in ("RNA_sequence_chain1", "RNA_sequence_chain2"):
            v = "" if pd.isna(df.at[i, c]) else str(df.at[i, c])
            if v and re.search(r"[\s']", v):
                setv(i, c, re.sub(r"[\s']", "", v))
        r1 = s(df.at[i, "RNA_sequence_chain1"])
        if r1:
            try:
                if float(df.at[i, "RNA length (chain_1)"]) != len(r1):
                    setv(i, "RNA length (chain_1)", len(r1))
            except (TypeError, ValueError):
                pass
        raw, acc = s(df.at[i, "Protein sequences raw"]), s(df.at[i, "Uniprot ID"])
        if not raw or ";" in acc:
            continue
        mut = s(df.at[i, "protein_mutation"])
        seq = list(raw)
        err = ""
        if mut.lower() not in ("wild", "wt", "wild type", "", "nan"):
            toks = re.findall(r"\b([A-Z])(\d+)([A-Z])\b", mut)
            if not toks and not re.search(r"del|ins|\+|trunc", mut, re.I):
                err = f"label not parsed: {mut}"
            for a, p, b in toks:
                p = int(p)
                if p > len(seq) or seq[p - 1] != a:
                    err = f"{a}{p}{b} does not fit the sequence"
                    break
                seq[p - 1] = b
        if err:
            skipped.append(dict(Num=df.at[i, "Num"], pmid=df.at[i, "PubMed ID"], protein_mutation=mut, reason=err))
            continue
        mutated = "".join(seq)
        reg = s(df.at[i, "region"])
        m = re.fullmatch(r"(\d+)\s*[-\u2013]\s*(\d+)", reg)
        if m:
            a, b = int(m[1]), int(m[2])
            if b > len(mutated):
                skipped.append(dict(Num=df.at[i, "Num"], pmid=df.at[i, "PubMed ID"], protein_mutation=mut, reason=f"region {reg} beyond sequence"))
                continue
            crop = mutated[a - 1:b]
        elif reg.lower() in ("full-length", "unstated", "", "nan", "full length"):
            crop = mutated
        else:
            skipped.append(dict(Num=df.at[i, "Num"], pmid=df.at[i, "PubMed ID"], protein_mutation=mut, reason=f"region {reg} not parsed"))
            continue
        setv(i, "mutated_sequence", mutated)
        setv(i, "mutated_cropped_sequence", crop)
        setv(i, "Protein length (full)", len(mutated))
        setv(i, "Protein length (cropped)", len(crop))
    pd.DataFrame(log).to_csv(D / "sequence_rebuild_log.tsv", sep="\t", index=False)
    pd.DataFrame(skipped).to_csv(D / "sequence_rebuild_skipped.tsv", sep="\t", index=False)
    df.to_pickle(D / "Database_corrected.pkl")
    df.to_csv(D / "Database_corrected.tsv.gz", sep="\t", index=False)
    lg = pd.DataFrame(log)
    print("changed cells", len(log), "rows skipped", len(skipped))
    if len(lg):
        print(lg.column.value_counts().to_string())


if __name__ == "__main__":
    main()
