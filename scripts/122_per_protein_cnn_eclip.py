#!/usr/bin/env python3
"""Script 122: per-protein one-hot CNNs against single models on the eCLIP track (H2, thesis comparison).

Hypothesis (H2 of docs/HYPOTHESIS_TESTS.md): a single model trained on all proteins matches protein-specific one-hot CNNs on held-out RNAs of proteins it has seen.
The thesis reports, for 173 per-protein CNNs on cross-protein negatives, mean AUROC 0.873 (median 0.895, range 0.596 to 0.997), and notes that the spread follows the number of RNAs per protein.
Data: data/benchmarks/skipper_eclip/fixlen_151_all.tsv (173 proteins, 151 nt). RNA-disjoint split (RNAs hashed to 70 / 15 / 15 percent, every protein in every split, as in script 120).
Negatives: for each positive (A, r) the RNA r' of a positive of another protein of the same split, as in the thesis (script 118 `cross_negatives`).
Models
  per_protein_cnn   one CNN per protein on its own positives and negatives (thesis architecture: conv blocks 64, 96, 128 with batch norm, ReLU, max pooling, dropout,
                    dense 256, Adam 1e-3, early stopping on validation AUROC, patience 10, at most 90 epochs, batch 256)
  single_mlp        one MLP on RNA 1-3-mer frequencies and protein composition of all proteins (script 120 features), the single model of the comparison
  rna_only_single   logistic regression on RNA 1-3-mer frequencies of all proteins (no protein information, must be near 0.5 on cross-protein negatives)
Statistic per protein: test AUROC on its own held-out rows. Comparison: mean and median over proteins, and the paired difference per protein (per_protein_cnn minus single_mlp) with a
bootstrap over proteins. Decision rule (set before the run): the single model is judged competitive if the mean paired difference (CNN minus single) is below 0.02 with an interval
that contains values below 0.02 at its upper end, otherwise the per-protein models are better. Also reported: the Spearman correlation of per-protein AUROC with the number of
training RNAs (thesis attributes the spread to dataset size).
Limits: one split seed, proteins with fewer than --min_rows training rows are skipped and counted, the single MLP uses composition features, not a foundation model.
Usage  python3 -I scripts/122_per_protein_cnn_eclip.py run [--limit N]   |   python3 -I scripts/122_per_protein_cnn_eclip.py selftest
Output results/per_protein_cnn/summary.json and per_protein.tsv
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BASE = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}


def load(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def onehot(seqs, L=151):
    X = np.zeros((len(seqs), 4, L), np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s[:L]):
            k = BASE.get(c)
            if k is not None:
                X[i, k, j] = 1.0
    return X


def make_cnn():
    import torch.nn as nn
    def block(i, o):
        return nn.Sequential(nn.Conv1d(i, o, 8, padding=4), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2), nn.Dropout(0.2))
    return nn.Sequential(block(4, 64), block(64, 96), block(96, 128), nn.AdaptiveMaxPool1d(1), nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 1))


def fit_cnn(Xtr, ytr, Xva, yva, Xte, seed, max_epochs=90, patience=10, batch=256, device="cpu"):
    import torch
    torch.manual_seed(seed)
    m = make_cnn().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xt, yt = torch.tensor(Xtr, device=device), torch.tensor(ytr, dtype=torch.float32, device=device)
    Xv, Xe = torch.tensor(Xva, device=device), torch.tensor(Xte, device=device)
    best, best_state, bad = -1, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(max_epochs):
        m.train()
        idx = rng.permutation(len(Xt))
        for b in range(0, len(idx), batch):
            j = torch.tensor(idx[b:b + batch], device=device)
            opt.zero_grad()
            lossf(m(Xt[j]).squeeze(1), yt[j]).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            sv = m(Xv).squeeze(1).cpu().numpy()
        a = roc_auc_score(yva, sv) if len(set(yva)) > 1 else 0.5
        if a > best:
            best, bad = a, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        return m(Xe).squeeze(1).cpu().numpy(), best, ep + 1


def split_rna_disjoint(df, b118, seed=0):
    import hashlib
    def part(s):
        h = int(hashlib.sha256((str(seed) + s).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return "train" if h < 0.70 else ("val" if h < 0.85 else "test")
    d = df.assign(split=df.rna_sequence.map(part))
    rng = np.random.default_rng(seed)
    return {k: b118.cross_negatives(d[(d.split == k) & (d.binding_label == 1)].drop(columns="split").reset_index(drop=True), rng) for k in ("train", "val", "test")}


def per_protein_auc(df, score):
    out = {}
    for p, g in df.assign(s=score).groupby("protein_name"):
        if g.binding_label.nunique() == 2:
            out[p] = roc_auc_score(g.binding_label, g.s)
    return pd.Series(out)


def run(df, sets, min_rows=40, limit=0, device="cpu", seed=0, rk=None, pc=None):
    tr, va, te = sets["train"], sets["val"], sets["test"]
    prots = sorted(set(tr.protein_name) & set(va.protein_name) & set(te.protein_name))
    prots = [p for p in prots if len(tr[tr.protein_name == p]) >= min_rows]
    if limit:
        prots = prots[:limit]
    res, t0 = {}, time.time()
    for i, p in enumerate(prots, 1):
        a, b, c = (x[x.protein_name == p] for x in (tr, va, te))
        sc, best, ep = fit_cnn(onehot(a.rna_sequence), a.binding_label.values, onehot(b.rna_sequence), b.binding_label.values, onehot(c.rna_sequence), seed, device=device)
        res[p] = {"auroc": roc_auc_score(c.binding_label, sc) if c.binding_label.nunique() == 2 else np.nan, "train_rows": len(a), "epochs": ep}
        if i % 20 == 0:
            print(f"  {i}/{len(prots)} proteins {time.time() - t0:.0f}s", flush=True)
    cnn = pd.DataFrame(res).T
    te_s = te[te.protein_name.isin(prots)].reset_index(drop=True)
    tr_s = tr[tr.protein_name.isin(prots)].reset_index(drop=True)
    cache = {}
    def feat(d):
        r = np.vstack([cache.setdefault(("r", s), rk([s])[0]) for s in d.rna_sequence])
        p = np.vstack([cache.setdefault(("p", s), pc([s])[0]) for s in d.protein_sequence])
        return r, p
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    rt, pt = feat(tr_s)
    re, pe = feat(te_s)
    sc = StandardScaler().fit(np.hstack([rt, pt]))
    mlp = MLPClassifier((256, 128), early_stopping=True, n_iter_no_change=6, max_iter=60, random_state=seed).fit(sc.transform(np.hstack([rt, pt])), tr_s.binding_label.values)
    s_mlp = mlp.predict_proba(sc.transform(np.hstack([re, pe])))[:, 1]
    sr = StandardScaler().fit(rt)
    s_rna = LogisticRegression(max_iter=3000).fit(sr.transform(rt), tr_s.binding_label.values).decision_function(sr.transform(re))
    tab = pd.DataFrame({"per_protein_cnn": cnn.auroc, "single_mlp": per_protein_auc(te_s, s_mlp), "rna_only_single": per_protein_auc(te_s, s_rna), "train_rows": cnn.train_rows}).dropna()
    return tab, {"pooled_single_mlp": float(roc_auc_score(te_s.binding_label, s_mlp)), "pooled_rna_only": float(roc_auc_score(te_s.binding_label, s_rna))}


def summarize(tab, pooled, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = (tab.per_protein_cnn - tab.single_mlp).values
    bm = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    s = {"n_proteins": int(len(tab)), **{f"{c}_mean": float(tab[c].mean()) for c in ("per_protein_cnn", "single_mlp", "rna_only_single")},
         **{f"{c}_median": float(tab[c].median()) for c in ("per_protein_cnn", "single_mlp", "rna_only_single")},
         "paired_diff_cnn_minus_single_mean": float(d.mean()), "paired_diff_ci": [float(x) for x in np.percentile(bm, [2.5, 97.5])],
         "spearman_cnn_auroc_vs_train_rows": float(spearmanr(tab.per_protein_cnn, tab.train_rows).correlation), **pooled}
    s["decision"] = "single model competitive" if s["paired_diff_ci"][1] < 0.02 else "per-protein models better or not shown equal"
    return s


def selftest():
    rng = np.random.default_rng(0)
    b118, b113 = load("b118", "scripts/118_build_eclip_invivo_track.py"), load("b113", "scripts/113_make_ablation_embeddings.py")
    rows = []
    for p in range(6):
        seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 60))
        motif = "".join(rng.choice(list("ACGU"), 6))
        for i in range(400):
            rna = list("".join(rng.choice(list("ACGU"), 151)))
            rna[20:26] = list(motif)
            rows.append({"protein_name": f"P{p}", "protein_sequence": seq, "rna_sequence": "".join(rna), "binding_label": 1})
    df = pd.DataFrame(rows)
    sets = split_rna_disjoint(df, b118)
    tab, pooled = run(df, sets, min_rows=30, rk=b113.rna_kmer, pc=b113.prot_comp)
    s = summarize(tab, pooled, n_boot=200)
    assert s["per_protein_cnn_mean"] > 0.9, s
    assert abs(s["rna_only_single_mean"] - 0.5) < 0.1, s
    print("selftest ok: per-protein CNN %.3f on planted protein-specific motifs, RNA-only single model %.3f" % (s["per_protein_cnn_mean"], s["rna_only_single_mean"]))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    b118, b113 = load("b118", "scripts/118_build_eclip_invivo_track.py"), load("b113", "scripts/113_make_ablation_embeddings.py")
    df = pd.read_csv(ROOT / "data/benchmarks/skipper_eclip/fixlen_151_all.tsv", sep="\t", usecols=["protein_name", "protein_sequence", "rna_sequence", "binding_label"], low_memory=False)
    sets = split_rna_disjoint(df, b118)
    tab, pooled = run(df, sets, limit=limit, device=device, rk=b113.rna_kmer, pc=b113.prot_comp)
    s = summarize(tab, pooled)
    out = ROOT / "results/per_protein_cnn"
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "per_protein.tsv", sep="\t")
    s["device"] = device
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
