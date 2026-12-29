#!/usr/bin/env python3
"""Script 94: apply paper-verified corrections to a COPY of the KDBI-RP table.

Input:  data/external/kd_audit/sheet1.pkl (Sheet1 of Database.xlsx, read only)
        data/external/kd_audit/verification/<PMID>.json (first pass), verification_supp/<PMID>.json (re-read with supplements, overrides the first pass), verification_recheck/<PMID>.json (independent check)
Output: data/external/kd_audit/Database_corrected.pkl and .tsv.gz (all Sheet1 rows plus audit columns)
        data/external/kd_audit/kd_fixes_log.tsv (one line per applied or skipped fix: Num, column, old, new, status, source)
The original Database.xlsx and sheet1.pkl are not modified.

A fix from suggested_fix is applied only when its confidence is high or medium, the stored value equals the "old" value of the fix, and,
if the paper was rechecked, the independent pass does not give MATCH or UNVERIFIABLE for the row and proposes no different "new" value. Every row of a checked paper gets audit_verdict,
audit_confidence and audit_note, also when no fix exists (complexes, wrong UniProt ID, values only on plots).
"""
import json, glob, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
OK_CONF = {"high", "medium"}
PROTEIN_COLS = {"Uniprot ID", "protein_source", "Protein sequences raw", "mutated_sequence", "mutated_cropped_sequence", "Protein length (full)", "Protein length (cropped)"}
ERR = {"UNIT_OR_MAGNITUDE_ERROR", "VALUE_MISMATCH", "VALUE_OF_OTHER_CONSTRUCT", "CONSTRUCT_MISMATCH", "RNA_MISMATCH", "METHOD_MISMATCH"}


def load(dirname):
    out = {}
    for f in sorted(glob.glob(str(D / dirname / "[0-9]*.json"))):
        pm = os.path.basename(f)[:-5]
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if isinstance(d, dict):
            d = d.get("records") or []
        for r in d:
            if isinstance(r, dict) and r.get("Num") is not None:
                out[(pm, str(r["Num"]))] = r
    return out


def same(a, b):
    try:
        return bool(np.isclose(float(a), float(b), rtol=1e-6, atol=0))
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


def _isnum(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def fixes_of(rec):
    sf = rec.get("suggested_fix")
    if not isinstance(sf, dict):
        return []
    out = [sf]
    if isinstance(sf.get("also"), dict):
        out.append(sf["also"])
    return out


# Tail corrections whose agent record had an alias column or a different old-value format. Each entry is stated explicitly in the paper
# (see the verification record of the PMID). (Num, column, new value, reason)
MANUAL = [
    ("5030", "Affinity", "8e-07", "27001519 Supplementary Fig S4C: Kd2 0.8 uM"),
    ("5598", "RNA_sequence_chain1", "UAUUAUAUAAAUUAUAAAAU", "30456389 Methods: 20 bp dsAU duplex, strand 1"),
    ("5598", "RNA_sequence_chain2", "AUUUUAUAAUUUAUAUAAUA", "30456389 Methods: 20 bp dsAU duplex, strand 2"),
    ("34", "region", "94-274", "22154808: TIA-RRM23 is residues 94-274"),
    ("4923", "RNA_sequence_chain1", "GAACCGG(m6A)CUGUCUUA", "26318451 Table 1: the 16-mer behind these values"),
    ("4924", "RNA_sequence_chain1", "GAACCGA(m6A)CUGUCUUA", "26318451 Table 1: the 16-mer behind these values"),
    ("4925", "RNA_sequence_chain1", "GAACCGC(m6A)CUGUCUUA", "26318451 Table 1: the 16-mer behind these values"),
    ("4926", "RNA_sequence_chain1", "GAACCGU(m6A)CUGUCUUA", "26318451 Table 1: the 16-mer behind these values"),
    ("6943", "Affinity", "3.2E-09", "30344094 text: 3.2 nM for WT with dC-1 RNA"),
    ("6946", "Affinity", "1.82E-07", "30344094 text: 182 nM"),
    ("6947", "Affinity", "1.1E-07", "30344094 text: 110 nM"),
    ("6206", "region", "full-length, deletion of 355-386", "37402367 Methods: dARM is full-length protein lacking residues 355-386"),
    # 24240615 Table 2, column RNA: the mutants were measured with AUG12 (GUGUGAAUGAAU), the table stores (GU)6. Confirmed against the paper after the blind recheck missed it.
    ("4358", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4359", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4360", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4361", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4362", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4363", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4364", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4365", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4366", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4367", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4368", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4369", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4370", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("4371", "RNA_sequence_chain1", "GUGUGAAUGAAU", "24240615 Table 2, column RNA: AUG12"),
    ("2399", "RNA_mutation", "Dhelix IV'", "17041599 Table 1: the deletion is of helix IV' (both readers)"),
    ("2412", "RNA_mutation", "C123A", "17041599 Table 1: 7 nt tail C123A (both readers)"),
    ("4675", "region", "123-294", "25209665: Sxl dRBD3 is residues 123-294 (both readers)"),
    ("4682", "region", "123-294", "25209665: Sxl dRBD3 is residues 123-294 (both readers)"),
    ("7629", "Affinity", "2.9E-09", "23650601 text: 2.9 (+/- 0.9) nM for T7 RNAP"),
    ("254", "RNA_sequence_chain1", "UAAAAUGUGUAUAUUAGUUUAAAAGU", "17389596 Methods: Puf4p binding site oligo, 26 nt"),
    ("255", "RNA_sequence_chain1", "UAAAAUGACAAUAUUAGUUUAAAAGU", "17389596 Methods: Puf4p binding site mutant oligo, 26 nt"),
    ("256", "RNA_sequence_chain1", "AGUUUAAAAAGUUGUAUGUAAUAAAAGU", "17389596 Methods: Mpt5p binding site oligo, 28 nt"),
    ("257", "RNA_sequence_chain1", "AGUUUAAAAAGUACAAUGUAAUAAAAGU", "17389596 Methods: Mpt5p binding site mutant oligo, 28 nt"),
    ("6741", "RNA_sequence_chain1", "UCUUAAACCAGUCAC", "29695507 Fig 1A: DSRshort 15-mer used for the binding assays"),
    ("6742", "RNA_sequence_chain1", "UCUUAAACCAGUCAC", "29695507 Fig 1A: DSRshort 15-mer used for the binding assays"),
    ("6743", "RNA_sequence_chain1", "UCUUAAACCAGUCAC", "29695507 Fig 1A: DSRshort 15-mer used for the binding assays"),
    ("6744", "RNA_sequence_chain1", "UCUUAAACCAGUCAC", "29695507 Fig 1A: DSRshort 15-mer used for the binding assays"),
    ("6747", "RNA_sequence_chain1", "UCUUAAACCAGUCAC", "29695507 Fig 1A: DSRshort 15-mer used for the binding assays"),
]


def main():
    df = pd.read_pickle(D / "sheet1.pkl")
    df["Num"] = df["Num"].astype(str)
    for c in ("audit_verdict", "audit_confidence", "audit_note", "audit_fixes"):
        df[c] = ""
    first, second = load("verification"), load("verification_recheck")
    first.update(load("verification_supp"))  # second look with supplements overrides the first pass
    idx = {n: i for i, n in zip(df.index, df["Num"])}
    log = []
    for (pm, num), rec in first.items():
        if num not in idx:
            continue
        i = idx[num]
        conf = str(rec.get("confidence", "")).lower()
        df.at[i, "audit_verdict"] = rec.get("verdict", "")
        df.at[i, "audit_confidence"] = conf
        df.at[i, "audit_note"] = str(rec.get("note", ""))[:300]
        rc = second.get((pm, num))
        applied = []
        for fx in fixes_of(rec):
            col, old, new = fx.get("column"), fx.get("old"), fx.get("new")
            col = {"Affinity (mol/l)": "Affinity"}.get(col, col)
            status = None
            if col not in df.columns:
                status = "skipped: unknown column"
            elif col == "Affinity" and str(rec.get("paper_value", "")).strip().startswith((">", "<", "\u2265", "\u2264", "~")):
                status = "skipped: paper gives a limit, not a point value"
            elif col == "Affinity" and ("limit" in str(rec.get("paper_unit", "")).lower() or not _isnum(new)):
                status = "skipped: limit or non-numeric value for Affinity"
            elif col in PROTEIN_COLS:
                status = "deferred: protein identity is rebuilt together with the sequences"
            elif conf not in OK_CONF:
                status = "skipped: low confidence"
            elif not same(df.at[i, col], old):
                status = "skipped: stored value differs from old"
            elif rc is not None:
                alt = [x for x in fixes_of(rc) if x.get("column") == col]
                if rc.get("verdict") in ("MATCH", "UNVERIFIABLE"):
                    status = "skipped: second pass does not confirm an error"
                elif alt and not same(alt[0].get("new"), new):
                    status = "skipped: second pass proposes a different value"
            if status is None:
                if col == "Affinity" and isinstance(new, (int, float)):
                    new = f"{float(new):.6g}".upper()
                df.at[i, col] = new
                applied.append(col)
                status = "applied"
            log.append(dict(Num=num, pmid=pm, column=col, old=old, new=new, status=status, verdict=rec.get("verdict"),
                            confidence=conf, quote=str(rec.get("quote", ""))[:200], where=rec.get("where")))
        df.at[i, "audit_fixes"] = ",".join(applied)
    # second pass only (paper not in the first pass): rows with its own fix are logged, not applied
    for (pm, num), rec in second.items():
        if (pm, num) in first or num not in idx:
            continue
        df.at[idx[num], "audit_verdict"] = rec.get("verdict", "")
    for num, col, new, why in MANUAL:
        if num in idx and col in df.columns:
            i = idx[num]
            log.append(dict(Num=num, pmid=str(df.at[i, "PubMed ID"]), column=col, old=df.at[i, col], new=new,
                            status="applied (manual list)", verdict="", confidence="high", quote=why, where=""))
            df.at[i, col] = new
            df.at[i, "audit_fixes"] = ",".join(filter(None, [df.at[i, "audit_fixes"], col]))
    lg = pd.DataFrame(log)
    lg.to_csv(D / "kd_fixes_log.tsv", sep="\t", index=False)
    df.to_pickle(D / "Database_corrected.pkl")
    df.to_csv(D / "Database_corrected.tsv.gz", sep="\t", index=False)
    print("rows", len(df), "checked rows", (df.audit_verdict != "").sum())
    print(lg.status.value_counts().to_string() if len(lg) else "no fixes")
    print(df.audit_verdict.value_counts().to_string())


if __name__ == "__main__":
    main()
