#!/usr/bin/env python3
"""Script 100: agreement between the first pass and the blind independent recheck.

Input:  data/external/kd_audit/verification/<PMID>.json (first pass), verification_supp/ (override), verification_recheck/<PMID>.json (blind second pass),
        verification_recheck/_sample_*.json (which papers were drawn at random, new batch and earlier batch)
Output: data/external/kd_audit/recheck_agreement.tsv (one row per compared table row) and a printed summary.
Measures per row: exact (same verdict), binary (both MATCH or both a problem verdict), value (the two passes agree on whether the Kd value is correct).
UNVERIFIABLE rows are left out of the binary and value measures.
"""
import json, glob, os
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
VALUE_ERR = {"UNIT_OR_MAGNITUDE_ERROR", "VALUE_MISMATCH", "VALUE_OF_OTHER_CONSTRUCT"}


def load(dirname, pmids):
    out = {}
    for pm in pmids:
        f = D / dirname / f"{pm}.json"
        if not f.exists():
            continue
        d = json.load(open(f))
        if isinstance(d, dict):
            d = d.get("records") or []
        for r in d:
            if isinstance(r, dict) and r.get("Num") is not None:
                out[(pm, str(r["Num"]))] = r
    return out


def main():
    samples = json.load(open(next(glob.glob(str(D / "verification_recheck/_sample_*.json")).__iter__())))
    grp = {pm: g for g, l in samples.items() for pm in l}
    first = load("verification", grp)
    first.update(load("verification_supp", grp))
    second = load("verification_recheck", grp)
    rows = []
    for k, b in second.items():
        a = first.get(k)
        if a is None:
            continue
        va, vb = a.get("verdict"), b.get("verdict")
        rows.append(dict(pmid=k[0], Num=k[1], batch=grp[k[0]], first=va, blind=vb, exact=va == vb,
                         binary=None if "UNVERIFIABLE" in (va, vb) else ((va == "MATCH") == (vb == "MATCH")),
                         value=None if "UNVERIFIABLE" in (va, vb) else ((va in VALUE_ERR) == (vb in VALUE_ERR))))
    df = pd.DataFrame(rows)
    df.to_csv(D / "recheck_agreement.tsv", sep="\t", index=False)
    for name, g in [("all", df)] + list(df.groupby("batch")):
        b = g[g.binary.notna()]
        print(f"{name}: papers {g.pmid.nunique()}, rows {len(g)}, exact {g.exact.mean():.1%}, "
              f"MATCH versus problem {b.binary.astype(bool).mean():.1%} (n={len(b)}), value correct or not {b.value.astype(bool).mean():.1%}")
    print(df[df.binary == False].groupby("pmid").size().to_string())
    print(df[df.value == False][["pmid", "Num", "first", "blind"]].to_string(index=False))


if __name__ == "__main__":
    main()
