#!/usr/bin/env python3
"""Script 96: statistics of the paper-by-paper check of the KDBI-RP table.

Input:  data/external/kd_audit/verification/<PMID>.json (first pass), verification_supp/<PMID>.json (re-read with supplements, overrides the first pass),
        data/external/kd_audit/sheet1.pkl (all rows, for the denominators), kd_fixes_log.tsv, protein_fixes_log.tsv
Output: data/external/kd_audit/audit_statistics.tsv (one line per parameter) and audit_statistics_by_paper.tsv (one line per paper)
Parameters per checked row: value (UNIT_OR_MAGNITUDE_ERROR, VALUE_MISMATCH, VALUE_OF_OTHER_CONSTRUCT), method (METHOD_MISMATCH), construct or mutation
(CONSTRUCT_MISMATCH or a failed construct_region / mutation_ok), RNA (RNA_MISMATCH or a failed rna_ok), protein identity (protein_identity wrong_*),
not a single protein (COMPLEX_NOT_SINGLE_PROTEIN), not protein-RNA (NOT_PROTEIN_RNA, NOT_IN_PAPER). A row can have several parameters.
The checked papers were chosen by the number of hand-curated rows, so the shares describe the checked rows and are not a random sample of the table.
"""
import json, glob, os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
BIG = {"24727714", "31078383", "24809628", "35927243"}
BAD_WORDS = ("wrong", "mismatch", "no", "false", "differs", "incorrect")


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


def bad(x):
    if x is False:
        return True
    if isinstance(x, str):
        s = x.strip().lower()
        return s.startswith(BAD_WORDS) and not s.startswith("not stated") and s not in ("no fix", "none")
    return False


def censored(r):
    pv = str(r.get("paper_value", "")).strip()
    txt = " ".join(str(r.get(k, "")) for k in ("paper_unit", "note")).lower()
    if pv.startswith((">", "<", "\u2265", "\u2264")):
        return True
    return ("lower limit" in txt or "upper limit" in txt or "censored" in txt or "a limit" in txt) and r.get("verdict") != "UNVERIFIABLE"


def flags(r):
    v = r.get("verdict", "")
    f = {
        "value": v in ("UNIT_OR_MAGNITUDE_ERROR", "VALUE_MISMATCH", "VALUE_OF_OTHER_CONSTRUCT"),
        "method": v == "METHOD_MISMATCH",
        "construct_or_mutation": v == "CONSTRUCT_MISMATCH" or bad(r.get("construct_region")) or bad(r.get("mutation_ok")),
        "rna": v == "RNA_MISMATCH" or bad(r.get("rna_ok")),
        "protein_identity": str(r.get("protein_identity", "")).lower().startswith("wrong"),
        "not_single_protein": v == "COMPLEX_NOT_SINGLE_PROTEIN",
        "not_protein_rna_or_not_in_paper": v in ("NOT_PROTEIN_RNA", "NOT_IN_PAPER"),
        "limit_stored_as_point_value": censored(r),
    }
    return f


def main():
    recs = load("verification")
    recs.update(load("verification_supp"))
    sheet = pd.read_pickle(D / "sheet1.pkl")
    total = len(sheet)
    big_rows = int(sheet["PubMed ID"].astype(str).isin(BIG).sum())
    stored = dict(zip(sheet["Num"].astype(str), sheet["Affinity"]))
    rows = []
    for (pm, num), r in recs.items():
        if r.get("verdict") == "UNVERIFIABLE" and pd.isna(stored.get(num)):
            r = dict(r, verdict="NO_VALUE_STORED")  # the table row has no Affinity, there is nothing to verify
        f = flags(r)
        rows.append(dict(pmid=pm, Num=num, verdict=r.get("verdict", ""), **f))
    df = pd.DataFrame(rows)
    chk = df[df.verdict != ""]
    novalue = chk[chk.verdict == "NO_VALUE_STORED"]
    chk = chk[chk.verdict != "NO_VALUE_STORED"]
    verifiable = chk[chk.verdict != "UNVERIFIABLE"]
    params = ["value", "method", "construct_or_mutation", "rna", "protein_identity", "not_single_protein", "not_protein_rna_or_not_in_paper", "limit_stored_as_point_value"]
    any_err = verifiable[params].any(axis=1)
    out = [dict(parameter="rows in the table (Sheet1)", rows=total, share_of_checked="")]
    out.append(dict(parameter=f"rows of the four high-throughput papers (not checked row by row)", rows=big_rows, share_of_checked=""))
    out.append(dict(parameter="rows checked against a paper", rows=len(chk), share_of_checked=""))
    out.append(dict(parameter="rows of checked papers with no Affinity stored (not counted above)", rows=len(novalue), share_of_checked=""))
    out.append(dict(parameter="  of which verifiable", rows=len(verifiable), share_of_checked=f"{len(verifiable)/len(chk):.1%}"))
    out.append(dict(parameter="  of which UNVERIFIABLE (plot only or file not available)", rows=len(chk) - len(verifiable), share_of_checked=f"{(len(chk)-len(verifiable))/len(chk):.1%}"))
    out.append(dict(parameter="verifiable rows with no problem (MATCH, no flag)", rows=int((~any_err).sum()), share_of_checked=f"{(~any_err).mean():.1%} of verifiable"))
    out.append(dict(parameter="verifiable rows with at least one problem", rows=int(any_err.sum()), share_of_checked=f"{any_err.mean():.1%} of verifiable"))
    for p in params:
        out.append(dict(parameter=f"  problem: {p}", rows=int(verifiable[p].sum()), share_of_checked=f"{verifiable[p].mean():.1%} of verifiable"))
    for v, n in chk.verdict.value_counts().items():
        out.append(dict(parameter=f"verdict {v}", rows=int(n), share_of_checked=f"{n/len(chk):.1%} of checked"))
    st = pd.DataFrame(out)
    st.to_csv(D / "audit_statistics.tsv", sep="\t", index=False)
    bp = chk.assign(any_problem=chk[params].any(axis=1) & (chk.verdict != "UNVERIFIABLE")).groupby("pmid").agg(
        rows=("Num", "size"), problem_rows=("any_problem", "sum"), **{p: (p, "sum") for p in params})
    bp["share_problem"] = (bp.problem_rows / bp.rows).round(2)
    bp.to_csv(D / "audit_statistics_by_paper.tsv", sep="\t")
    print(st.to_string(index=False))
    print("papers checked", len(bp), "papers with at least one problem row", int((bp.problem_rows > 0).sum()),
          "papers with every verifiable row clean", int((bp.problem_rows == 0).sum()))
    fl = D / "kd_fixes_log.tsv"
    if fl.exists():
        l = pd.read_csv(fl, sep="\t", dtype=str)
        print("fixes applied by column:", l[l.status == "applied"].column.value_counts().to_dict())


if __name__ == "__main__":
    main()
