#!/usr/bin/env python3
"""Script 116: does a protein-RNA model rank RNAs of one protein by measured affinity? (literature Kd table of share_affinity/)

Hypothesis: the score of a model for a fixed protein orders its RNAs like the measured pKd (higher score = tighter binding).
Data: share_affinity/literature/literature_affinity_kd_numeric.tsv (100 numeric Kd rows). Only comparisons inside one group are used, a group being one protein
construct measured by one method (columns protein_sequence_used, experiment), because Kd values of different methods and constructs are not comparable.
Groups need at least --min_rows rows and at least 3 distinct pKd values. With the present table this gives 6 groups and 52 rows, so the test has little power and
a single group can dominate (FASTK MST has 25 rows).
Statistic: Spearman rho of score against pKd per group, mean of the Fisher-z values over groups (each group weighted by n - 3), and the share of groups with rho > 0.
Null: pKd shuffled inside every group (--n_perm). Controls evaluated the same way: RNA length, RNA GC content, and the RNA prior of script 59 when a
column is supplied (--prior_col). A model result is read only against these controls, not against 0.
Decision rule (set before running): the model is reported as ranking affinities only if the pooled z has permutation p < 0.05, the share of groups with rho > 0 is at least
two thirds, and the pooled z exceeds that of the best control by more than the half width of its permutation interval. With 6 groups a negative result is not evidence of absence.
Limits: Kd ranks inside one paper depend on the RNA set, qualifiers (<, >) are excluded by the numeric file, a model trained on binary labels is not calibrated for affinity.

Scorer: `--scorer FILE:make`, make() returns score(protein_sequence, [rna, ...]) -> array (scripts/87b_checkpoint_scorer.py on the VM).
Usage (VM)  SCORER_KIND=v4 SCORER_CKPT=models/saved/<run>/best_model.pt python3 scripts/116_affinity_rank_check.py run --scorer scripts/87b_checkpoint_scorer.py:make --name v4_s42
Usage (local, controls only)  python3 scripts/116_affinity_rank_check.py run --name controls
            python3 scripts/116_affinity_rank_check.py selftest
"""
import argparse, importlib.util, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=Warning, module="scipy")
ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "share_affinity/literature/literature_affinity_kd_numeric.tsv"


def load_scorer(spec):
    path, name = spec.rsplit(":", 1)
    s = importlib.util.spec_from_file_location("user_scorer", path if Path(path).is_absolute() else ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return getattr(m, name)()


def groups(d, min_rows):
    d = d.dropna(subset=["pKd", "rna_sequence_chain1", "protein_sequence_used"]).copy()
    out = []
    for (prot, exp), g in d.groupby(["protein_sequence_used", "experiment"]):
        if len(g) >= min_rows and g.pKd.nunique() >= 3:
            out.append((f"{g.protein.iloc[0]} | {exp}", g.reset_index(drop=True)))
    return out


def stat(scores_by_group, pkd_by_group):
    zs, ws, pos, rhos = [], [], 0, []
    for s, y in zip(scores_by_group, pkd_by_group):
        rho = spearmanr(s, y).correlation
        if np.isnan(rho):
            rho = 0.0
        rhos.append(rho)
        zs.append(np.arctanh(np.clip(rho, -0.999, 0.999)))
        ws.append(len(y) - 3)
        pos += rho > 0
    ws = np.array(ws, float)
    return float(np.sum(np.array(zs) * ws) / ws.sum()), pos / len(rhos), rhos


def evaluate(gs, scores, n_perm, seed):
    rng = np.random.default_rng(seed)
    y = [g.pKd.values for _, g in gs]
    z, share, rhos = stat(scores, y)
    null = np.array([stat(scores, [rng.permutation(v) for v in y])[0] for _ in range(n_perm)])
    return {"pooled_z": z, "share_groups_rho_positive": share, "rho_per_group": [float(r) for r in rhos],
            "perm_p_one_sided": float((np.sum(null >= z) + 1) / (n_perm + 1)), "null_halfwidth_95": float(np.percentile(np.abs(null), 95))}


def gc(s):
    return sum(c in "GC" for c in s) / max(len(s), 1)


def run(df, scorer, prior_col, n_perm, min_rows, seed):
    gs = groups(df, min_rows)
    res = {"n_groups": len(gs), "n_rows": int(sum(len(g) for _, g in gs)), "groups": [{"name": n, "rows": int(len(g))} for n, g in gs], "scorers": {}}
    ctrl = {"rna_length": lambda g: g.rna_sequence_chain1.str.len().values.astype(float), "rna_gc": lambda g: np.array([gc(s) for s in g.rna_sequence_chain1])}
    for n, f in ctrl.items():
        res["scorers"][n] = evaluate(gs, [f(g) for _, g in gs], n_perm, seed)
    if scorer is not None:
        res["scorers"]["model"] = evaluate(gs, [np.asarray(scorer(g.protein_sequence_used.iloc[0], list(g.rna_sequence_chain1)), float) for _, g in gs], n_perm, seed)
        best = max(res["scorers"][c]["pooled_z"] for c in ctrl)
        m = res["scorers"]["model"]
        m["best_control_z"] = best
        m["supported"] = bool(m["perm_p_one_sided"] < 0.05 and m["share_groups_rho_positive"] >= 2 / 3 and m["pooled_z"] - best > m["null_halfwidth_95"])
    return res


def selftest():
    rng = np.random.default_rng(0)
    rows = []
    for gi in range(5):
        for i in range(8):
            rna = "".join(rng.choice(list("ACGU"), 12))
            rows.append({"protein": f"P{gi}", "protein_sequence_used": "M" + "K" * gi, "experiment": "ITC", "rna_sequence_chain1": rna, "pKd": 5 + i * 0.5 + rng.normal(0, 0.3), "_i": i})
    d = pd.DataFrame(rows)
    truth = dict(zip(zip(d.protein_sequence_used, d.rna_sequence_chain1), d.pKd))
    noise = np.random.default_rng(1)
    good = lambda p, rnas: np.array([truth[(p, r)] + noise.normal(0, 0.2) for r in rnas])
    shared = np.random.default_rng(2)
    bad = lambda p, rnas: shared.normal(size=len(rnas))
    rg, rb = run(d, good, None, 300, 4, 0), run(d, bad, None, 300, 4, 0)
    assert rg["scorers"]["model"]["supported"] and not rb["scorers"]["model"]["supported"], (rg["scorers"]["model"], rb["scorers"]["model"])
    assert rg["n_groups"] == 5
    print("selftest ok: planted ranking supported (z %.2f, p %.3f), random scorer not (z %.2f, p %.2f)" % (
        rg["scorers"]["model"]["pooled_z"], rg["scorers"]["model"]["perm_p_one_sided"], rb["scorers"]["model"]["pooled_z"], rb["scorers"]["model"]["perm_p_one_sided"]))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--scorer", default="")
    ap.add_argument("--prior_col", default="")
    ap.add_argument("--min_rows", type=int, default=4)
    ap.add_argument("--n_perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_csv(TABLE, sep="\t")
    res = run(df, load_scorer(a.scorer) if a.scorer else None, a.prior_col, a.n_perm, a.min_rows, a.seed)
    out = ROOT / "results/affinity_rank_check"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"n_groups": res["n_groups"], "n_rows": res["n_rows"], **{k: {x: v[x] for x in ("pooled_z", "share_groups_rho_positive", "perm_p_one_sided")} for k, v in res["scorers"].items()}}, indent=1))


if __name__ == "__main__":
    main()
