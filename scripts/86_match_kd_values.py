#!/usr/bin/env python3
"""Script 86: match stored Kd values of hand-curated rows against the numbers in the full text of the paper.

For each row with a PubMed ID whose text is available (Europe PMC XML in fulltext/, pdftotext output in pdftxt/), every number followed by a
concentration unit (pM, nM, uM, mM, M) is converted to molar. A row is "match" if a text value lies within 3% of the stored Affinity,
"magnitude" if a text value lies within 3% of the stored value times 10^k (k = -3..3, k != 0) and no value matches, else "none".
Output: data/external/kd_audit/value_match.tsv (one row per table row) and a printed summary.
"""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
BIG = {"24727714", "31078383", "24809628", "35927243"}
UNIT = {"pm": 1e-12, "nm": 1e-9, "um": 1e-6, "µm": 1e-6, "μm": 1e-6, "mm": 1e-3, "m": 1.0}
PAT = re.compile(r"(\d+(?:[.,]\d+)?(?:\s*[x×]\s*10\s*[-−–]?\s*\d+)?)\s*(pM|nM|[uµμ]M|mM|M)\b")


def text_of(pm: str):
    x, t = D / "fulltext" / f"{pm}.xml", D / "pdftxt" / f"{pm}.txt"
    if t.exists():
        return t.read_text(errors="ignore"), "pdf"
    if x.exists():
        s = re.sub(r"<[^>]+>", " ", x.read_text(errors="ignore"))
        return re.sub(r"&[a-z#0-9]+;", " ", s), "xml"
    return None, None


def values(txt: str) -> np.ndarray:
    out = []
    for n, u in PAT.findall(txt):
        n = n.replace(",", ".").replace("−", "-").replace("–", "-")
        m = re.match(r"([\d.]+)\s*[x×]\s*10\s*(-?\d+)", n)
        try:
            v = float(m.group(1)) * 10 ** int(m.group(2)) if m else float(n)
        except ValueError:
            continue
        out.append(v * UNIT[u.lower().replace("μ", "µ")] if u.lower() in UNIT else v * UNIT[u.lower()])
    return np.array(sorted(set(out)))


def classify(a: float, vals: np.ndarray):
    if len(vals) == 0:
        return "no_values", None
    close = lambda t: vals[np.abs(vals / t - 1) < 0.03]
    h = close(a)
    if len(h):
        return "match", h[0]
    for k in (-3, -2, -1, 1, 2, 3):
        h = close(a * 10.0 ** k)
        if len(h):
            return f"magnitude_x1e{k}", h[0]
    return "none", None


def main():
    df = pd.read_pickle(D / "sheet1.pkl")
    df["pm"] = df["PubMed ID"].astype(str).str.replace(r"\.0$", "", regex=True)
    df["aff"] = pd.to_numeric(df["Affinity"], errors="coerce")
    df = df[~df.pm.isin(BIG) & df.aff.notna()]
    rows, cache = [], {}
    for r in df.itertuples():
        if r.pm not in cache:
            t, src = text_of(r.pm)
            cache[r.pm] = (values(t), src) if t else (None, None)
        v, src = cache[r.pm]
        if v is None:
            continue
        st, hit = classify(r.aff, v)
        rows.append(dict(Num=r.Num, pmid=r.pm, source=src, affinity=r.aff, status=st, text_value=hit, n_text_values=len(v)))
    res = pd.DataFrame(rows)
    res.to_csv(D / "value_match.tsv", sep="\t", index=False)
    print("rows with text:", len(res), "papers:", res.pmid.nunique())
    print(res.status.value_counts().to_string())
    print(res.groupby("source").status.value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
