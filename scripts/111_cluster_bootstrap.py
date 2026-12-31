#!/usr/bin/env python3
"""Script 111: cluster bootstrap of pooled AUROC and of AUROC differences between scorers.

Scripts 59, 69, 80 and 88 resample proteins. Proteins of one MMseqs2 cluster are related, so the resampling unit here is the cluster
(results/v3b/protein_split_map.tsv, column cluster_id, or any table with protein_name and a cluster column). Rows of the drawn clusters are
taken whole, the statistic is the pooled AUROC of the rows. For two or more scorers on the same rows the same draw is used for all of them,
so the interval of a difference is paired. The protein bootstrap is reported next to it for comparison (width ratio = cluster / protein).

Input  --scores  TSV(.gz) with protein_name, binding_label and one column per scorer (--score NAME=COLUMN, repeatable). A scorer file of another
                 table can be merged with --extra FILE:NAME=COLUMN when it has the same rows in the same order (checked by
                 protein_name and binding_label, the run stops otherwise).
       --probe   probe v2 test.tsv (script 110) for a paired probe: the resampling unit is then the cluster (or protein) of the ANCHOR protein and both
                 rows of a pair are always drawn together (resampling by the protein of each row splits the pairs and widens the interval of an RNA-only score)
       --map     table with protein_name and the cluster column (default results/v3b/protein_split_map.tsv, column cluster_id)
Output results/cluster_bootstrap/<name>.json with, per scorer, AUROC, cluster interval, protein interval, and per pair of scorers the paired difference
interval and P(difference <= 0). Decision text: an interval of the difference that contains 0 under cluster resampling means no difference is claimed.

Usage
  python3 scripts/111_cluster_bootstrap.py run --name v3b_probe_nn --scores results/knn_baseline/v3b_probe_scores.tsv.gz \
      --score nn1=nn1_lr --score prior=mean_lr --n_boot 1000
  python3 scripts/111_cluster_bootstrap.py selftest
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def fast_auc(y, s):
    """AUROC by ranks (ties averaged), y in {0,1}."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank(method="average").values
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(df, scorers, unit, n_boot, seed):
    """Return dict name -> array of AUROCs over resamples, resampling groups of `unit`."""
    rng = np.random.default_rng(seed)
    groups = {k: g.index.values for k, g in df.groupby(unit)}
    keys = list(groups)
    y = df.binding_label.values.astype(int)
    S = {n: df[c].values for n, c in scorers.items()}
    out = {n: [] for n in scorers}
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([groups[keys[i]] for i in pick])
        for n in scorers:
            out[n].append(fast_auc(y[idx], S[n][idx]))
    return {n: np.array(v) for n, v in out.items()}


def summarize(df, scorers, unit_cols, n_boot, seed):
    res = {"n_rows": int(len(df)), "n_proteins": int(df.protein_name.nunique()), "n_clusters": int(df.cluster_id.nunique()), "scorers": {}, "pairs": {}}
    y = df.binding_label.values.astype(int)
    draws = {u: boot(df, scorers, c, n_boot, seed) for u, c in unit_cols.items()}
    for n, c in scorers.items():
        e = {"auroc": float(fast_auc(y, df[c].values))}
        for u in unit_cols:
            lo, hi = np.nanpercentile(draws[u][n], [2.5, 97.5])
            e[f"{u}_ci"] = [float(lo), float(hi)]
        e["width_ratio_cluster_over_protein"] = float((e["cluster_ci"][1] - e["cluster_ci"][0]) / max(e["protein_ci"][1] - e["protein_ci"][0], 1e-12)) if "protein_ci" in e else None
        res["scorers"][n] = e
    names = list(scorers)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            r = {"difference": res["scorers"][a]["auroc"] - res["scorers"][b]["auroc"]}
            for u in unit_cols:
                d = draws[u][a] - draws[u][b]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                r[f"{u}_ci"] = [float(lo), float(hi)]
                r[f"{u}_p_le_0"] = float(np.nanmean(d <= 0))
            r["decision"] = "no difference claimed" if r["cluster_ci"][0] <= 0 <= r["cluster_ci"][1] else ("A above B" if r["difference"] > 0 else "B above A")
            res["pairs"][f"{a}_minus_{b}"] = r
    return res


def selftest():
    rng = np.random.default_rng(0)
    rows = []
    for c in range(30):                       # 30 clusters of 3 proteins, shared cluster effect
        eff = rng.normal(0, 0.6)
        for p in range(3):
            n = 200
            y = rng.integers(0, 2, n)
            rows.append(pd.DataFrame({"protein_name": f"c{c}p{p}", "cluster_id": c, "binding_label": y,
                                      "a": y * (0.5 + eff) + rng.normal(0, 1, n), "b": rng.normal(0, 1, n)}))
    df = pd.concat(rows, ignore_index=True)
    res = summarize(df, {"a": "a", "b": "b"}, {"cluster": "cluster_id", "protein": "protein_name"}, 200, 1)
    assert res["scorers"]["a"]["width_ratio_cluster_over_protein"] > 1.2, res["scorers"]["a"]
    assert res["scorers"]["b"]["cluster_ci"][0] < 0.5 < res["scorers"]["b"]["cluster_ci"][1]
    assert abs(fast_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) - 0.75) < 1e-12
    print("selftest ok: cluster interval wider than protein interval for a cluster-structured scorer,",
          round(res["scorers"]["a"]["width_ratio_cluster_over_protein"], 2), "times; pair", res["pairs"]["a_minus_b"]["decision"])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--score", action="append", required=True, help="NAME=COLUMN")
    ap.add_argument("--extra", action="append", default=[], help="FILE:NAME=COLUMN (same rows in the same order, checked)")
    ap.add_argument("--probe", default="")
    ap.add_argument("--map", default="results/v3b/protein_split_map.tsv")
    ap.add_argument("--cluster_col", default="cluster_id")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / a.scores if not Path(a.scores).is_absolute() else a.scores, sep="\t", low_memory=False)
    scorers = dict(s.split("=", 1) for s in a.score)
    for e in a.extra:
        f, ns = e.rsplit(":", 1)
        n, c = ns.split("=", 1)
        x = pd.read_csv(f if Path(f).is_absolute() else ROOT / f, sep="\t", low_memory=False)
        assert len(x) == len(df) and (x.protein_name.values == df.protein_name.values).all() and (x.binding_label.values == df.binding_label.values).all(), \
            f"{f} does not follow the rows of {a.scores} (same length, protein_name and binding_label in the same order are required)"
        df[f"extra_{n}"] = x[c].values
        scorers[n] = f"extra_{n}"
    m = pd.read_csv(ROOT / a.map, sep="\t")[["protein_name", a.cluster_col]].rename(columns={a.cluster_col: "cluster_id"})
    unit_protein = "protein_name"
    if a.probe:
        pr = pd.read_csv(ROOT / a.probe, sep="\t", low_memory=False, usecols=["protein_name", "binding_label", "pair_id", "anchor_protein"])
        assert len(pr) == len(df) and (pr.protein_name.values == df.protein_name.values).all() and (pr.binding_label.values == df.binding_label.values).all(), "scores do not follow the probe rows"
        df["pair_id"], df["anchor_protein"] = pr.pair_id.values, pr.anchor_protein.values
        df = df.merge(m.rename(columns={"protein_name": "anchor_protein"}), on="anchor_protein", how="left")
        unit_protein = "anchor_protein"
    else:
        df = df.merge(m, on="protein_name", how="left")
    miss = df.cluster_id.isna().sum()
    if miss:
        print(f"warning: {miss} rows without cluster, dropped", file=sys.stderr)
        df = df.dropna(subset=["cluster_id"])
    df = df.reset_index(drop=True)
    res = summarize(df, scorers, {"cluster": "cluster_id", "protein": unit_protein}, a.n_boot, a.seed)
    res.update({"name": a.name, "n_boot": a.n_boot, "seed": a.seed, "scores": a.scores, "map": a.map})
    out = ROOT / "results/cluster_bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    for n, e in res["scorers"].items():
        print(f"{n}: AUROC {e['auroc']:.3f} cluster {e['cluster_ci'][0]:.3f}-{e['cluster_ci'][1]:.3f} protein {e['protein_ci'][0]:.3f}-{e['protein_ci'][1]:.3f} width ratio {e['width_ratio_cluster_over_protein']:.2f}")
    for k, r in res["pairs"].items():
        print(f"{k}: {r['difference']:+.3f} cluster CI {r['cluster_ci'][0]:+.3f}..{r['cluster_ci'][1]:+.3f} -> {r['decision']}")


if __name__ == "__main__":
    main()
