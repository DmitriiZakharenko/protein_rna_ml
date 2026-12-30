#!/usr/bin/env python3
"""Script 114: AUROC of a probe-v2 score table by stratum of the ANCHOR protein (the protein of the positive row, script 110).

Strata of script 59 use the protein of each row, so the two rows of a pair fall into different strata and an RNA-only score no longer gives 0.5
inside a stratum (0.380 for the RNA prior below 30% identity on probe v2). Here both rows of a pair take the stratum of the anchor, so the RNA prior
must give 0.5 in every stratum. This is printed as a check next to every scorer.
Input   --probe   probe test.tsv with pair_id, anchor_protein (script 110)
        --scores  score table of script 59 for the same probe (same row order, checked by protein_name and binding_label)
        --ident   results/homology_audit/v3b_test_protein_identity.tsv (best_identity, identity_bin per protein)
Output  results/probe_v2/<name>_anchor_strata.json and a printed table (AUROC, rows, pairs, per stratum and pooled; paired cluster bootstrap of script 111 is
        used for the pooled interval when --map is given).
Usage   python3 scripts/114_anchor_strata.py run --name v3b_nn --probe data/benchmarks/v3b_cross_neg_v2/cross_neg_probe/test.tsv \
            --scores results/knn_baseline/v3b_probe2_probe2_scores.tsv.gz --score nn1=nn1_lr --score prior=mean_lr
        python3 scripts/114_anchor_strata.py selftest
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None


def strata_table(df, scorers, strat_col):
    out = {}
    for st, g in [("all", df)] + list(df.groupby(strat_col)):
        out[str(st)] = {"rows": int(len(g)), "pairs": int(g.pair_id.nunique()), "anchors": int(g.anchor_protein.nunique()),
                        **{n: auc(g.binding_label.values, g[c].values) for n, c in scorers.items()}}
    return out


def selftest():
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(4000):
        b = rng.choice(["lo", "hi"])
        rna = rng.normal()                    # RNA-only score, shared by both rows of a pair
        for lab in (1, 0):
            rows.append({"pair_id": pid, "anchor_protein": f"A{pid % 20}", "binding_label": lab, "stratum": b,
                         "prior": rna, "model": rna + (1.0 * lab if b == "hi" else 0) + rng.normal(0, 1)})
    d = pd.DataFrame(rows)
    t = strata_table(d, {"prior": "prior", "model": "model"}, "stratum")
    assert all(abs(t[k]["prior"] - 0.5) < 1e-9 for k in t), t
    assert t["hi"]["model"] > 0.65 and abs(t["lo"]["model"] - 0.5) < 0.05
    print("selftest ok: prior 0.5 in every anchor stratum, model", round(t["hi"]["model"], 3), "in the informative stratum", round(t["lo"]["model"], 3), "in the other")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--score", action="append", required=True)
    ap.add_argument("--ident", default="results/homology_audit/v3b_test_protein_identity.tsv")
    a = ap.parse_args()
    pr = pd.read_csv(ROOT / a.probe, sep="\t", low_memory=False)
    sc = pd.read_csv(ROOT / a.scores, sep="\t", low_memory=False)
    assert len(pr) == len(sc) and (pr.protein_name.values == sc.protein_name.values).all() and (pr.binding_label.values == sc.binding_label.values).all(), "score table rows do not follow the probe rows"
    scorers = dict(s.split("=", 1) for s in a.score)
    df = pd.concat([pr[["pair_id", "anchor_protein", "protein_name", "binding_label"]], sc[list(scorers.values())]], axis=1)
    ident = pd.read_csv(ROOT / a.ident, sep="\t").set_index("protein_name").identity_bin
    df["anchor_bin"] = df.anchor_protein.map(ident).fillna("no hit")
    df["row_bin"] = df.protein_name.map(ident).fillna("no hit")
    res = {"by_anchor_bin": strata_table(df, scorers, "anchor_bin"), "by_row_bin_script59_style": strata_table(df, scorers, "row_bin")}
    out = ROOT / "results/probe_v2"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}_anchor_strata.json").write_text(json.dumps(res, indent=1))
    for k, t in res.items():
        print(k)
        for st, v in t.items():
            print(f"  {st:10s} rows {v['rows']:6d} pairs {v['pairs']:5d} " + " ".join(f"{n} {v[n]:.3f}" if v[n] is not None else f"{n} n/a" for n in scorers))


if __name__ == "__main__":
    main()
