#!/usr/bin/env python3
"""Script 119: public RNAInterAct archive converted to TSV, and RNA-only, protein-only and joint k-mer baselines on its RNA-family-disjoint test set.

Why: hypothesis H4 (transfer between eCLIP and RNAInterAct) and the thesis note that simple baselines are strong on RNAInterAct need to know which
side of a pair carries the label. Negatives of RNAInterAct are built from RNA families and protein clans, so a score that sees one molecule only can reach AUROC above 0.5.
Pre-stated reading: a single-molecule baseline above 0.65 AUROC marks a shortcut that a pair model must beat to show interaction learning.
Input   data/external/rnainteract/raw/RNAInterAct/{train_set,test_set}.parquet (https://ml.informatik.uni-freiburg.de/research-artifacts/RNAInterAct/RNAInterAct.tar.gz, read with duckdb)
Output  data/external/rnainteract/tsv/{train,test}.tsv (protein_name, rna_name, protein_sequence, rna_sequence, binding_label, rna_family, protein_clan)
        results/rnainteract_baselines/summary.json
Models  logistic regression on RNA 1-3-mer frequencies (84), protein composition plus reduced dipeptide classes (29), their concatenation, and a protein-seen control
        (positive rate of the protein in train as the score, NaN replaced by the train mean). 95% intervals resample RNA families of the test set.
Usage   python3 -I scripts/119_rnainteract_shortcut_baselines.py run     |     python3 -I scripts/119_rnainteract_shortcut_baselines.py selftest
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/external/rnainteract/raw/RNAInterAct"


def feats():
    s = importlib.util.spec_from_file_location("b113", ROOT / "scripts/113_make_ablation_embeddings.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m.rna_kmer, m.prot_comp


def convert():
    import duckdb
    out = ROOT / "data/external/rnainteract/tsv"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        q = f"""select "Interactor2.Symbol" as protein_name, "Interactor1.Symbol" as rna_name, Sequence_2 as protein_sequence, Sequence_1 as rna_sequence,
                cast(interaction as int) as binding_label, Sequence_1_family as rna_family, Sequence_2_clan as protein_clan
                from '{RAW}/{name}_set.parquet'"""
        duckdb.sql(q).df().to_csv(out / f"{name}.tsv", sep="\t", index=False)


def fast_auc(y, s):
    return float(roc_auc_score(y, s))


def family_bootstrap(y, s, fam, n_boot, seed):
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(y))).groupby(np.asarray(fam)).apply(lambda x: x.values).tolist()
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(set(y[idx])) > 1:
            out.append(fast_auc(y[idx], s[idx]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def evaluate(tr, te, rna_kmer, prot_comp, n_boot=300, seed=0):
    Xr = {k: rna_kmer(d.rna_sequence.tolist()) for k, d in (("tr", tr), ("te", te))}
    Xp = {k: prot_comp(d.protein_sequence.tolist()) for k, d in (("tr", tr), ("te", te))}
    y, yt = tr.binding_label.values, te.binding_label.values
    res = {}
    for name, (a, b) in {"rna_only": (Xr["tr"], Xr["te"]), "protein_only": (Xp["tr"], Xp["te"]),
                         "joint_concat": (np.hstack([Xr["tr"], Xp["tr"]]), np.hstack([Xr["te"], Xp["te"]]))}.items():
        sc = StandardScaler().fit(a)
        m = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(a), y)
        s = m.decision_function(sc.transform(b))
        res[name] = {"auroc": fast_auc(yt, s), "ci_family_bootstrap": family_bootstrap(yt, s, te.rna_family.fillna("na").values, n_boot, seed)}
    rate = tr.groupby("protein_sequence").binding_label.mean()
    s = te.protein_sequence.map(rate).fillna(y.mean()).values
    res["protein_rate_in_train"] = {"auroc": fast_auc(yt, s), "ci_family_bootstrap": family_bootstrap(yt, s, te.rna_family.fillna("na").values, n_boot, seed),
                                    "share_test_proteins_seen_in_train": float(te.protein_sequence.isin(set(tr.protein_sequence)).mean())}
    return res


def selftest():
    rk, pc = feats()
    rng = np.random.default_rng(0)
    aa = list("ACDEFGHIKLMNPQRSTVWY")

    def mk(n, fam0):
        rows = []
        for i in range(n):
            y = int(rng.random() < 0.4)
            rna = "".join(rng.choice(list("ACGU"), 30, p=[0.4, 0.2, 0.2, 0.2] if y else [0.25] * 4))
            rows.append({"rna_sequence": rna, "protein_sequence": "".join(rng.choice(aa, 60)), "binding_label": y, "rna_family": f"f{fam0 + i % 20}"})
        return pd.DataFrame(rows)
    res = evaluate(mk(3000, 0), mk(1500, 100), rk, pc, n_boot=50)
    assert res["rna_only"]["auroc"] > 0.6 and abs(res["protein_only"]["auroc"] - 0.5) < 0.06, res
    print("selftest ok: planted RNA-side signal found (%.3f), protein-only %.3f" % (res["rna_only"]["auroc"], res["protein_only"]["auroc"]))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    convert()
    t = ROOT / "data/external/rnainteract/tsv"
    tr, te = pd.read_csv(t / "train.tsv", sep="\t"), pd.read_csv(t / "test.tsv", sep="\t")
    rk, pc = feats()
    res = evaluate(tr, te, rk, pc)
    res["data"] = {"train_rows": int(len(tr)), "test_rows": int(len(te)), "train_pos_rate": float(tr.binding_label.mean()), "test_pos_rate": float(te.binding_label.mean()),
                   "test_rna_families": int(te.rna_family.nunique()), "test_rows_with_rna_seen_in_train": float(te.rna_sequence.isin(set(tr.rna_sequence)).mean())}
    out = ROOT / "results/rnainteract_baselines"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if "auroc" in v:
            print(f"{k}: AUROC {v['auroc']:.3f} family-bootstrap {v['ci_family_bootstrap'][0]:.3f} to {v['ci_family_bootstrap'][1]:.3f}")
    print(res["data"], res["protein_rate_in_train"]["share_test_proteins_seen_in_train"])


if __name__ == "__main__":
    main()
