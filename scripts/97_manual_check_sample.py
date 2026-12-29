#!/usr/bin/env python3
"""Script 97: random sample of the corrections and of MATCH verdicts for a manual check.

Input:  data/external/kd_audit/kd_fixes_log.tsv, protein_fixes_log.tsv, verification/, verification_supp/ (records with quote and where)
Output: data/external/kd_audit/manual_check_sample.xlsx and .tsv (columns check and comment are left empty for the reviewer)
Sample (seed 11): 20 value corrections, 8 method, 8 region or mutation, 6 RNA, 8 protein replacements, and 10 control rows with verdict MATCH and
confidence high (to estimate how often a MATCH verdict is wrong). One row per paper where possible.
"""
import json, glob, os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
rng = 11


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


def pick(df, n):
    df = df.sample(frac=1, random_state=rng).drop_duplicates("pmid")
    return df.head(n)


def main():
    recs = load("verification")
    recs.update(load("verification_supp"))
    fx = pd.read_csv(D / "kd_fixes_log.tsv", sep="\t", dtype=str)
    fx = fx[fx.status == "applied"].copy()
    fx["group"] = fx.column.map(lambda c: "value" if c == "Affinity" else "method" if c == "method" else
                                "region_or_mutation" if c in ("region", "protein_mutation") else
                                "rna" if c.startswith("RNA") else "other")
    parts = []
    for g, n in (("value", 20), ("method", 8), ("region_or_mutation", 8), ("rna", 6)):
        parts.append(pick(fx[fx.group == g], n))
    rows = []
    for p in parts:
        for _, r in p.iterrows():
            rec = recs.get((r.pmid, r.Num), {})
            rows.append(dict(kind="correction: " + r.group, Num=r.Num, pmid=r.pmid, column=r.column, stored_value=r.old,
                             corrected_value=r.new, verdict=r.verdict, confidence=r.confidence, where=rec.get("where", ""),
                             quote=str(rec.get("quote", ""))[:300], note=str(rec.get("note", ""))[:200]))
    pf = pd.read_csv(D / "protein_fixes_log.tsv", sep="\t", dtype=str)
    pf = pf[pf.column == "Uniprot ID"].copy()
    sheet = pd.read_pickle(D / "sheet1.pkl")
    pm_of = dict(zip(sheet.Num.astype(str), sheet["PubMed ID"].astype(str)))
    pf["pmid"] = pf.Num.map(pm_of)
    for _, r in pick(pf, 8).iterrows():
        rec = recs.get((r.pmid, r.Num), {})
        rows.append(dict(kind="correction: protein", Num=r.Num, pmid=r.pmid, column="Uniprot ID", stored_value=r.old,
                         corrected_value=r.new, verdict=rec.get("verdict", ""), confidence=rec.get("confidence", ""),
                         where=rec.get("where", ""), quote=str(rec.get("quote", ""))[:300], note=str(rec.get("note", ""))[:200]))
    ctrl = pd.DataFrame([dict(pmid=k[0], Num=k[1], **{"v": v}) for k, v in recs.items()
                         if v.get("verdict") == "MATCH" and str(v.get("confidence", "")).lower() == "high"])
    for _, r in pick(ctrl, 10).iterrows():
        rec = recs[(r.pmid, r.Num)]
        rows.append(dict(kind="control: MATCH", Num=r.Num, pmid=r.pmid, column="Affinity", stored_value=rec.get("paper_value_M", ""),
                         corrected_value="", verdict="MATCH", confidence="high", where=rec.get("where", ""),
                         quote=str(rec.get("quote", ""))[:300], note=str(rec.get("note", ""))[:200]))
    out = pd.DataFrame(rows)
    out.insert(0, "id", range(1, len(out) + 1))
    out["paper_link"] = "https://pubmed.ncbi.nlm.nih.gov/" + out.pmid + "/"
    out["check"] = ""
    out["comment"] = ""
    out.to_csv(D / "manual_check_sample.tsv", sep="\t", index=False)
    try:
        out.to_excel(D / "manual_check_sample.xlsx", index=False)
    except Exception as e:
        print("xlsx not written:", e)
    print(out.kind.value_counts().to_string(), len(out))


if __name__ == "__main__":
    main()
