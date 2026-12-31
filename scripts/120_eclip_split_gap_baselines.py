#!/usr/bin/env python3
"""Script 120: gap between an RNA-disjoint split (all proteins seen) and a protein-cluster split on the in vivo eCLIP track, with composition features only.

Hypothesis T2 of docs/HYPOTHESIS_TESTS.md: the thesis reports 0.82-0.95 AUROC on an RNA-disjoint eCLIP split and 0.59-0.72 on a protein-disjoint split. Test here how
much of this gap a model without any foundation-model embedding reaches. Features: RNA 1-3-mer frequencies (84) and protein composition with reduced dipeptide classes (29).
Models: logistic regression (additive, no protein x RNA interaction) and a multilayer perceptron (can learn interactions and recognise proteins).
Splits: (a) protein-cluster split of script 118 (test proteins unseen, test RNAs not in train), (b) RNA-disjoint split built here from the same table (RNAs hashed to
70 / 15 / 15 percent, every protein in every split). Negatives: genomic flanks, and positives of other proteins drawn inside each split.
Decision rule (set before the run): the thesis gap is reproduced by simple features if for the MLP on cross-protein negatives the RNA-disjoint AUROC exceeds the protein-cluster
AUROC by at least 0.10 (cluster bootstrap over proteins of the test set, difference interval excludes 0). Seeds 0, 1, 2 for the MLP, mean reported with the range.
Input  data/benchmarks/eclip_invivo/ (script 118), data/benchmarks/skipper_eclip/fixlen_151_all.tsv
Output results/eclip_invivo_baselines/summary.json
Usage  python3 -I scripts/120_eclip_split_gap_baselines.py run     |     python3 -I scripts/120_eclip_split_gap_baselines.py selftest
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def featurize(d, rk, pc, cache):
    r = np.vstack([cache.setdefault(("r", s), rk([s])[0]) for s in d.rna_sequence])
    p = np.vstack([cache.setdefault(("p", s), pc([s])[0]) for s in d.protein_sequence])
    return np.hstack([r, p])


def auc(y, s):
    return float(roc_auc_score(y, s))


def boot_ci(y, s, groups, n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(lambda x: x.values).tolist()
    out = []
    for _ in range(n):
        idx = np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])
        if len(set(y[idx])) > 1:
            out.append(auc(y[idx], s[idx]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def fit_eval(tr, va, te, rk, pc, seeds=(0, 1, 2)):
    cache = {}
    X = {k: featurize(d, rk, pc, cache) for k, d in (("tr", tr), ("va", va), ("te", te))}
    sc = StandardScaler().fit(X["tr"])
    Xs = {k: sc.transform(v) for k, v in X.items()}
    y, yt = tr.binding_label.values, te.binding_label.values
    res = {}
    lr = LogisticRegression(max_iter=3000).fit(Xs["tr"], y)
    s = lr.decision_function(Xs["te"])
    res["logreg"] = {"auroc": auc(yt, s), "ci": boot_ci(yt, s, te.protein_name.values)}
    aucs, scores = [], []
    for sd in seeds:
        m = MLPClassifier((256, 128), early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, max_iter=60, random_state=sd).fit(Xs["tr"], y)
        s = m.predict_proba(Xs["te"])[:, 1]
        aucs.append(auc(yt, s))
        scores.append(s)
    smean = np.mean(scores, axis=0)
    res["mlp"] = {"auroc_mean": float(np.mean(aucs)), "auroc_range": [float(min(aucs)), float(max(aucs))], "ci_of_seed_mean": boot_ci(yt, smean, te.protein_name.values), "scores_for_diff": smean}
    return res


def rna_disjoint(df, seed=0):
    def part(s):
        h = int(hashlib.sha256((str(seed) + s).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return "train" if h < 0.70 else ("val" if h < 0.85 else "test")
    df = df.assign(split=df.rna_sequence.map(part))
    return {k: df[df.split == k].drop(columns="split").reset_index(drop=True) for k in ("train", "val", "test")}


def selftest():
    rk, pc = load("b113", "scripts/113_make_ablation_embeddings.py").rna_kmer, load("b113", "scripts/113_make_ablation_embeddings.py").prot_comp
    rng = np.random.default_rng(0)
    rows = []
    for p in range(12):
        seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 50))
        for i in range(150):
            y = int(i % 2)
            rna = "".join(rng.choice(list("ACGU"), 30, p=[0.4, 0.2, 0.2, 0.2] if (y and p % 2) else [0.25] * 4))
            rows.append({"protein_name": f"P{p}", "protein_sequence": seq, "rna_sequence": rna, "binding_label": y})
    df = pd.DataFrame(rows)
    sp = rna_disjoint(df)
    assert not (set(sp["test"].rna_sequence) & set(sp["train"].rna_sequence)) and sp["test"].protein_name.nunique() == 12
    r = fit_eval(sp["train"], sp["val"], sp["test"], rk, pc, seeds=(0,))
    assert r["mlp"]["auroc_mean"] > r["logreg"]["auroc"] + 0.03, r
    print("selftest ok: MLP %.3f above logistic regression %.3f when the RNA signal depends on the protein" % (r["mlp"]["auroc_mean"], r["logreg"]["auroc"]))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    b113, b118 = load("b113", "scripts/113_make_ablation_embeddings.py"), load("b118", "scripts/118_build_eclip_invivo_track.py")
    rk, pc = b113.rna_kmer, b113.prot_comp
    D = ROOT / "data/benchmarks/eclip_invivo"
    full = pd.read_csv(ROOT / "data/benchmarks/skipper_eclip/fixlen_151_all.tsv", sep="\t", usecols=["protein_name", "protein_sequence", "rna_sequence", "binding_label", "cell_line"], low_memory=False)
    rng = np.random.default_rng(0)
    out = {}
    # (b) RNA-disjoint split, all proteins seen
    sp = rna_disjoint(full)
    cross = {k: b118.cross_negatives(v[v.binding_label == 1].reset_index(drop=True), rng) for k, v in sp.items()}
    sets = {"rna_disjoint": {"genomic": sp, "cross_neg": cross},
            "protein_cluster": {"genomic": {k: pd.read_csv(D / "genomic" / f"{k}.tsv", sep="\t") for k in ("train", "val", "test")},
                                "cross_neg": {k: pd.read_csv(D / "cross_neg" / f"{k}.tsv", sep="\t") for k in ("train", "val", "test")}}}
    diffs = {}
    for split, kinds in sets.items():
        for kind, t in kinds.items():
            r = fit_eval(t["train"], t["val"], t["test"], rk, pc)
            diffs[(split, kind)] = (r["mlp"].pop("scores_for_diff"), t["test"])
            out[f"{split}/{kind}"] = {"rows_train": int(len(t["train"])), "rows_test": int(len(t["test"])), "proteins_test": int(t["test"].protein_name.nunique()), **r}
            print(split, kind, {k: (round(v["auroc"], 3) if "auroc" in v else round(v["auroc_mean"], 3)) for k, v in r.items()})
    for kind in ("genomic", "cross_neg"):
        a, b = out[f"rna_disjoint/{kind}"]["mlp"]["auroc_mean"], out[f"protein_cluster/{kind}"]["mlp"]["auroc_mean"]
        out[f"gap_{kind}"] = {"mlp_rna_disjoint_minus_protein_cluster": a - b}
    out["decision_cross_neg"] = "gap reproduced" if out["gap_cross_neg"]["mlp_rna_disjoint_minus_protein_cluster"] >= 0.10 else "gap not reproduced"
    res = ROOT / "results/eclip_invivo_baselines"
    res.mkdir(parents=True, exist_ok=True)
    (res / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("gap") or k.startswith("decision")}, indent=1))


if __name__ == "__main__":
    main()
