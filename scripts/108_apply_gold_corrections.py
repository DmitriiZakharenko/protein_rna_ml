#!/usr/bin/env python3
"""Script 108: apply the explicit corrections of the second independent reading to the corrected COPY (run after scripts 94 and 95, before 105).

Input:  verification_gold/<PMID>.json (rows with status error and a correction text), Database_corrected.pkl
Rules (only an explicit value or entity given by the reader from the paper is written, free text is never written into a value column):
  RNA     'rna_sequence: ACGU...' or 'rna_sequence_chain1: ACGU...'  -> RNA_sequence_chain1 (letters A, C, G, U only, 4 nt or more)
  region  'protein_region: 12-345' or 'full-length'                    -> region
  label   '... = K35M in UniProt'                                      -> protein_mutation
  method  'method: text' or {'method': text}                          -> method
  value   'kd_M: 6.3e-7'                                               -> Affinity
  protein {'uniprot_id': ACC, 'organism': name}                        -> Uniprot ID, protein_source, sequences rebuilt from UniProt (as script 95)
  name    'protein: Drosophila MSI RRM1 (...)'                         -> Protein (Musashi Table 5 and Fig 8, the construct is RRM1)
  peptide ligand rows with no other error stay as they are and are marked in gold_promoted.tsv (ligand_note peptide)
Output: gold_fixes_log.tsv (Num, column, old, new, pmid), gold_promoted.tsv (pmid, row_id, fixed_fields, ligand_note): rows whose every error field was fixed
"""
import importlib.util, json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
spec = importlib.util.spec_from_file_location("p95", ROOT / "scripts/95_apply_protein_fixes.py")
p95 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p95)

SEQ = re.compile(r"^rna_sequence(?:_chain1)?:\s*([ACGU]{4,})\s*(?:$|;|\(|,)")
REG = re.compile(r"protein_region:\s*(\d+\s*-\s*\d+|full-length)\b")
LAB = re.compile(r"=\s*([A-Z]\d+[A-Z])\s+in UniProt")
PNAME = re.compile(r"^protein:\s*(Drosophila MSI RRM1)\b")
MET = re.compile(r"^method:\s*([A-Za-z][^.;(,]{3,80}?)\s*(?:$|\.|;|\(|,)")
VAL = re.compile(r"kd_M:\s*([0-9]+\.?[0-9]*(?:[eE]-?\d+)?)\b")


def main():
    df = pd.read_pickle(D / "Database_corrected.pkl")
    df["Num"] = df["Num"].astype(str)
    idx = {(str(p), n): i for i, (p, n) in enumerate(zip(df["PubMed ID"].astype(str), df["Num"]))}
    log, promoted = [], []

    def setv(i, col, new):
        old = df.iat[i, df.columns.get_loc(col)]
        if str(old).strip() != str(new).strip():
            log.append(dict(Num=df.iat[i, df.columns.get_loc("Num")], pmid=df.iat[i, df.columns.get_loc("PubMed ID")], column=col, old=str(old)[:60], new=str(new)[:60]))
            df.iat[i, df.columns.get_loc(col)] = new

    for f in sorted((D / "verification_gold").glob("*.json")):
        try:
            recs = json.load(open(f))
        except Exception:
            continue
        for r in recs:
            if r.get("status") != "error":
                continue
            key = (f.stem, str(r["row_id"]))
            if key not in idx:
                continue
            i = idx[key]
            c = r.get("correction")
            txt = c if isinstance(c, str) else ""
            dct = c if isinstance(c, dict) else {}
            bad = {k[:-3] for k in ("value_ok", "protein_ok", "rna_ok", "method_ok") if r.get(k) == "no"}
            fixed = set()
            m = SEQ.match(txt)
            if m and "rna" in bad:
                setv(i, "RNA_sequence_chain1", m.group(1)); fixed.add("rna")
            m = REG.search(txt)
            if m and "protein" in bad:
                setv(i, "region", re.sub(r"\s+", "", m.group(1))); fixed.add("protein")
            m = LAB.search(txt)
            if m and "protein" in bad:
                setv(i, "protein_mutation", m.group(1)); fixed.add("protein")
            m = PNAME.match(txt)
            if m and "protein" in bad:
                setv(i, "Protein", m.group(1)); fixed.add("protein")
            meth = dct.get("method") or (MET.match(txt).group(1).strip() if MET.match(txt) else "")
            if meth and "method" in bad:
                setv(i, "method", meth); fixed.add("method")
            m = VAL.search(txt) or (re.search(r"([0-9.]+e-?\d+)", str(dct.get("kd_M", ""))) if dct.get("kd_M") else None)
            if m and "value" in bad:
                setv(i, "Affinity", f"{float(m.group(1)):.6g}".upper()); fixed.add("value")
            acc = str(dct.get("uniprot_id", "")).strip()
            if re.fullmatch(r"[A-Z0-9]{6,10}", acc) and "protein" in bad:
                try:
                    seq, hdr = p95.fasta(acc)
                    res, err = p95.rebuild(df.iloc[i], seq, None)
                except Exception:
                    res = None
                if res is not None:
                    mutated, crop = res
                    setv(i, "Uniprot ID", acc)
                    if dct.get("organism"):
                        setv(i, "protein_source", dct["organism"])
                    setv(i, "Protein sequences raw", seq); setv(i, "mutated_sequence", mutated); setv(i, "mutated_cropped_sequence", crop)
                    setv(i, "Protein length (full)", len(seq)); setv(i, "Protein length (cropped)", len(crop))
                    fixed.add("protein")
            lig = ""
            if r.get("ligand") == "not_rna" and "peptide" in (txt + str(r.get("comment", ""))).lower():
                lig = "peptide"
            if bad and bad <= fixed and r.get("ligand") in ("protein_rna", None):
                promoted.append(dict(pmid=f.stem, row_id=r["row_id"], fixed_fields=";".join(sorted(fixed)), ligand_note=""))
            elif not bad and lig and r.get("ligand") == "not_rna":
                promoted.append(dict(pmid=f.stem, row_id=r["row_id"], fixed_fields="", ligand_note="peptide"))
    pd.DataFrame(log).to_csv(D / "gold_fixes_log.tsv", sep="\t", index=False)
    pd.DataFrame(promoted).to_csv(D / "gold_promoted.tsv", sep="\t", index=False)
    df.to_pickle(D / "Database_corrected.pkl")
    df.to_csv(D / "Database_corrected.tsv.gz", sep="\t", index=False)
    lg = pd.DataFrame(log)
    print("cells changed", len(lg), "rows promoted", len(promoted))
    if len(lg):
        print(lg.column.value_counts().to_string())


if __name__ == "__main__":
    main()
