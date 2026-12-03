#!/usr/bin/env python3
"""Script 90: selective prediction. Does a per-protein confidence score tell which proteins are predicted well?

For a score table with one row per (protein, RNA) and the columns protein_name, binding_label and a model score, a confidence value is
attached to every protein. Proteins are ranked by confidence, the least confident are dropped step by step, and the pooled AUROC of the
kept rows is reported against the share of proteins kept (coverage). A confidence that carries information raises the AUROC as coverage
falls. A random order of the proteins is the null (mean and 95% interval over --n_perm permutations).

Confidence definitions (--conf)
  column:NAME      a per-row column that is constant within a protein, for example best_identity (identity to the nearest training protein)
  disagree:A,B     minus the absolute difference of the per-protein mean-centred scores of two score columns A and B (agreement of two predictors)
  A column that depends on the label would leak it. Both definitions use only the protein and the scores, not the labels.

Usage (project root)
  python scripts/90_selective_prediction.py run --scores results/knn_baseline/v3b_probe_scores.tsv.gz --score nn3_lr --conf column:best_identity
  python scripts/90_selective_prediction.py selftest
Output: results/selective_prediction/<table>__<score>__<conf>.tsv and a printed table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
COVERAGES = (1.0, 0.9, 0.75, 0.5, 0.25, 0.1)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def protein_confidence(df: pd.DataFrame, spec: str) -> pd.Series:
    kind, arg = spec.split(":", 1)
    g = df.groupby("protein_name")
    if kind == "column":
        sd = g[arg].std().fillna(0)
        if (sd > 1e-9).any():
            raise SystemExit(f"column {arg} is not constant within every protein")
        return g[arg].first()
    if kind == "disagree":
        a, b = arg.split(",")
        z = lambda c: df[c] - g[c].transform("mean")
        return -(z(a) - z(b)).abs().groupby(df.protein_name).mean()
    raise SystemExit("--conf must be column:NAME or disagree:A,B")


def curve(df: pd.DataFrame, score: str, conf: pd.Series, coverages=COVERAGES, n_perm: int = 200, seed: int = 0) -> pd.DataFrame:
    prot = conf.index.to_numpy()
    order = prot[np.argsort(-conf.to_numpy(), kind="stable")]
    rows_of = {p: np.where(df.protein_name.to_numpy() == p)[0] for p in prot}
    y, s = df.binding_label.to_numpy(), df[score].to_numpy()

    def at(plist):
        idx = np.concatenate([rows_of[p] for p in plist])
        return auroc(y[idx], s[idx])
    rng = np.random.default_rng(seed)
    out = []
    for c in coverages:
        k = max(1, int(round(c * len(prot))))
        null = [at(rng.permutation(prot)[:k]) for _ in range(n_perm)] if c < 1 else [at(prot)]
        out.append(dict(coverage=c, proteins=k, auroc=at(order[:k]), null_mean=float(np.nanmean(null)),
                        null_lo=float(np.nanpercentile(null, 2.5)), null_hi=float(np.nanpercentile(null, 97.5))))
    return pd.DataFrame(out)


def selftest() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(80):
        quality = rng.uniform(0, 1)  # known quality: signal strength of the protein
        for _ in range(60):
            lab = int(rng.random() < 0.5)
            rows.append(dict(protein_name=f"P{i}", binding_label=lab, score=lab * 2.0 * quality + rng.normal(), q=quality,
                             other=lab * 2.0 * quality + rng.normal()))
    df = pd.DataFrame(rows)
    cur = curve(df, "score", protein_confidence(df, "column:q"), n_perm=50)
    assert cur.auroc.iloc[-1] > cur.auroc.iloc[0] + 0.05 and cur.auroc.iloc[-1] > cur.null_hi.iloc[-1], cur
    cur0 = curve(df.assign(q=rng.random(len(df))).assign(q=lambda d: d.groupby("protein_name").q.transform("first")),
                 "score", protein_confidence(df.assign(q=df.protein_name.map(dict(zip(df.protein_name.unique(), rng.random(80))))), "column:q"),
                 n_perm=50)
    assert abs(cur0.auroc.iloc[-1] - cur0.auroc.iloc[0]) < 0.08, cur0
    try:
        protein_confidence(df.assign(q=df.binding_label), "column:q")
        raise AssertionError("a row-level column must be refused")
    except SystemExit:
        pass
    print("selftest OK: a confidence tied to the planted quality raises AUROC as coverage falls, a random one does not, row-level columns are refused")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "selftest"])
    ap.add_argument("--scores")
    ap.add_argument("--score")
    ap.add_argument("--conf")
    ap.add_argument("--n_perm", type=int, default=200)
    a = ap.parse_args()
    if a.stage == "selftest":
        return selftest()
    df = pd.read_csv(a.scores, sep="\t")
    cur = curve(df, a.score, protein_confidence(df, a.conf), n_perm=a.n_perm)
    out = ROOT / "results" / "selective_prediction"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{Path(a.scores).name.split('.')[0]}__{a.score}__{a.conf.replace(':', '-').replace(',', '_')}.tsv"
    cur.to_csv(out / name, sep="\t", index=False)
    print(f"{a.scores}, score {a.score}, confidence {a.conf}")
    print(cur.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
