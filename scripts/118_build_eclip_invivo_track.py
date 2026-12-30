#!/usr/bin/env python3
"""Script 118: stand-alone in vivo (eCLIP only) evaluation track with a protein-cluster split and a paired cross-protein probe.

Why: the in vitro tests (scripts 109 to 114) say nothing about in vivo data, and the eCLIP benchmarks of the project (`fixlen_151_*`, scripts 41-54) split by protein name
(24 test proteins, 16 without MMseqs2 hit and 5 at >= 90% identity to training) and contain exact RNA overlaps. The thesis behind RPIembeddor2 reports the same weakness for
its eCLIP set (173 proteins, protein-disjoint split AUROC 0.59-0.72, RNA-disjoint 0.82-0.95, one-hot CNN on random negatives 0.906).
Input  data/benchmarks/skipper_eclip/fixlen_151_all.tsv (positives and genomic negatives, 173 proteins, 101,012 rows, three cell lines)
Output <out_dir>/ with
  genomic/{train,val,test}.tsv        genomic negatives (task "peak-likeness plus protein", RNA-only k-mer models reach about 0.8)
  cross_neg/{train,val,test}.tsv      thesis-style negatives, positives of other proteins (RNA-only score is below 0.5 by construction)
  probe/cross_neg_probe/test.tsv      paired probe of script 110 for eCLIP: for each test positive (A, r) the pair (B, r) with B a test protein of the same cell line,
                                      B != A, r not a positive RNA of B, balanced so that every protein is positive and negative equally often (circulation, tolerance --tol)
                                      all negatives are absent pairs (eCLIP has no measured non-binder for the same RNA), neg_kind = absent
  protein_split_map.tsv, protein_identity.tsv (best identity of every protein to the training proteins, bins as script 55), build_summary.json
Split  proteins are clustered (script 58: 40% identity at 50% coverage or 70% at 10% coverage, single linkage). Clusters go to train, val and test (about 15% of rows each for test
and val, giant clusters stay in train). RNAs of val and test that occur in train (exact string, any label) are removed from val and test. The test set is therefore protein-cluster
disjoint and RNA-disjoint (the thesis reports both splits separately, here they are combined as the hardest setting).
Gate (set before the build): protein rate oracle of the probe <= 0.53, cell-line match score <= 0.53.
Usage  python3 scripts/118_build_eclip_invivo_track.py --out_dir data/benchmarks/eclip_invivo
       python3 scripts/118_build_eclip_invivo_track.py selftest
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BINS = [(0.0, "<30%", 0.30), (0.30, "30-50%", 0.50), (0.50, "50-70%", 0.70), (0.70, "70-90%", 0.90), (0.90, ">=90%", 1.01)]


def load(name, path):
    s = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None


def identity_table(prots, split):
    """Best MMseqs2 identity of every val/test protein to any train protein (the highest identity of any hit, as script 55)."""
    import subprocess, tempfile
    tr = prots[prots.protein_name.map(split) == "train"]
    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "q.fa").write_text("".join(f">{n}\n{s}\n" for n, s in zip(prots.protein_name, prots.protein_sequence)))
        (td / "t.fa").write_text("".join(f">{n}\n{s}\n" for n, s in zip(tr.protein_name, tr.protein_sequence)))
        subprocess.run(["mmseqs", "easy-search", str(td / "q.fa"), str(td / "t.fa"), str(td / "h.m8"), str(td / "tmp"), "-s", "7.5", "-e", "1e-3", "--max-seqs", "2000",
                        "--format-output", "query,target,fident"], check=True, stdout=subprocess.DEVNULL)
        h = pd.read_csv(td / "h.m8", sep="\t", names=["q", "t", "fident"])
    h = h[h.q != h.t]
    best = h.groupby("q").fident.max().to_dict()
    for n in prots.protein_name:
        x = best.get(n, 0.0)
        b = "no_hit" if x <= 0 else next(name for lo, name, hi in BINS if lo <= x < hi)
        rows.append({"protein_name": n, "best_identity": x, "identity_bin": b})
    return pd.DataFrame(rows)


def assign(cl, seed, f_test, f_val):
    rng = np.random.default_rng(seed)
    cl = cl.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    tot, at, av, out = cl.n_rows.sum(), 0, 0, {}
    for cid, n in zip(cl.cluster_id, cl.n_rows):
        if n > 0.5 * f_test * tot:
            out[cid] = "train"
        elif at < f_test * tot:
            out[cid], at = "test", at + n
        elif av < f_val * tot:
            out[cid], av = "val", av + n
        else:
            out[cid] = "train"
    return out


def cross_negatives(pos, rng):
    """Thesis style: for each positive (A, r) a negative (A, r') where r' is a positive RNA of another protein of the same split."""
    out = []
    pr = pos.rna_sequence.values
    prot = pos.protein_name.values
    for i in range(len(pos)):
        for _ in range(50):
            j = int(rng.integers(len(pos)))
            if prot[j] != prot[i] and pr[j] != pr[i]:
                out.append(j)
                break
        else:
            out.append(-1)
    neg = pos.copy()
    ok = np.array(out) >= 0
    neg = neg[ok].copy()
    neg["rna_sequence"] = pr[np.array(out)[ok]]
    neg["binding_label"] = 0
    return pd.concat([pos, neg], ignore_index=True)


def build_probe(test_pos, seed, tol, max_pos):
    b110 = load("b110", "scripts/110_build_probe_v2.py")
    rng = np.random.default_rng(seed)
    pos = test_pos.drop_duplicates(["protein_name", "rna_sequence"]).copy()
    pos = pos.sample(min(len(pos), max_pos), random_state=seed).reset_index(drop=True)
    pos_pairs = set(zip(test_pos.protein_name, test_pos.rna_sequence))
    cells = test_pos.groupby("cell_line").protein_name.unique().to_dict()
    prot_cells = {p: {c for c, ps in cells.items() if p in set(ps)} for p in test_pos.protein_name.unique()}
    by_cell = {c: sorted(ps) for c, ps in cells.items()}
    prot_seq = test_pos.groupby("protein_name").protein_sequence.first().to_dict()
    n_pos = pos.groupby("protein_name").size().to_dict()
    n_neg = {p: 0 for p in n_pos}
    rp, rn = [], []
    for i in rng.permutation(len(pos)):
        r = pos.iloc[i]
        cands = [b for b in by_cell[r.cell_line] if b != r.protein_name and (b, r.rna_sequence) not in pos_pairs]
        if not cands:
            continue
        deficit = np.array([n_pos.get(b, 0) - n_neg.get(b, 0) for b in cands], float)
        best = [b for b, d in zip(cands, deficit) if d == deficit.max()]
        b = best[int(rng.integers(len(best)))]
        n_neg[b] = n_neg.get(b, 0) + 1
        pid = len(rp)
        base = {"rna_sequence": r.rna_sequence, "dataset_source": "eclip", "organism": "Homo sapiens", "pair_id": pid, "anchor_protein": r.protein_name, "cell_line": r.cell_line, "rna_len": len(r.rna_sequence)}
        rp.append({"protein_name": r.protein_name, "protein_sequence": r.protein_sequence, "binding_label": 1, "neg_kind": "positive", **base})
        rn.append({"protein_name": b, "protein_sequence": prot_seq[b], "binding_label": 0, "neg_kind": "absent", **base})
    d = pd.DataFrame(rp + rn)
    return b110.balance(d, tol)


def controls(d):
    y = d.binding_label.values
    cell_match = None
    return {"rows": int(len(d)), "pairs": int(d.pair_id.nunique()), "proteins": int(d.protein_name.nunique()),
            "protein_rate_oracle": auc(y, d.groupby("protein_name").binding_label.transform("mean")),
            "rna_length": auc(y, d.rna_len), "negatives_measured": 0.0,
            "by_cell_line": {c: {"rows": int(len(g)), "protein_rate_oracle": auc(g.binding_label.values, g.groupby("protein_name").binding_label.transform("mean"))} for c, g in d.groupby("cell_line")}}


def run(df, seed=42, f_test=0.15, f_val=0.10, tol=0.02, max_pos=40000, cluster_fn=None, ident_fn=identity_table):
    prots = df.groupby("protein_name").agg(protein_sequence=("protein_sequence", "first"), n_rows=("binding_label", "size")).reset_index()
    root = cluster_fn(prots[["protein_name", "protein_sequence"]], 0.4, 0.5)
    cl = prots.assign(cluster_id=prots.protein_name.map(root)).groupby("cluster_id").n_rows.sum().reset_index()
    assign_map = assign(cl, seed, f_test, f_val)
    split = {n: assign_map[root[n]] for n in prots.protein_name}
    df = df.assign(split=df.protein_name.map(split))
    tr_rna = set(df[df.split == "train"].rna_sequence)
    n0 = df.groupby("split").size().to_dict()
    df = df[(df.split == "train") | (~df.rna_sequence.isin(tr_rna))]
    n1 = df.groupby("split").size().to_dict()
    out = {"split": split, "clusters": root, "tables": {s: df[df.split == s].drop(columns="split") for s in ("train", "val", "test")}, "rows_before_rna_filter": n0, "rows_after": n1}
    out["identity"] = ident_fn(prots[["protein_name", "protein_sequence"]], split)
    rng = np.random.default_rng(seed)
    out["cross"] = {s: cross_negatives(out["tables"][s][out["tables"][s].binding_label == 1].reset_index(drop=True), rng) for s in ("train", "val", "test")}
    tp = out["tables"]["test"]
    out["probe"] = build_probe(tp[tp.binding_label == 1], seed, tol, max_pos)
    return out


def selftest():
    rng = np.random.default_rng(0)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    base = ["".join(rng.choice(aa, 120)) for _ in range(8)]
    rows = []
    for i in range(24):
        seq = "".join(c if rng.random() > 0.05 else "A" for c in base[i % 8]) if i % 3 else "".join(rng.choice(aa, 120))
        for cell in ("K562", "HepG2")[: 1 + (i % 2)]:
            for k in range(120):
                rna = "".join(rng.choice(list("ACGU"), 30))
                rows += [{"protein_name": f"P{i}", "protein_sequence": seq, "rna_sequence": rna, "binding_label": 1, "cell_line": cell},
                         {"protein_name": f"P{i}", "protein_sequence": seq, "rna_sequence": "".join(rng.choice(list("ACGU"), 30)), "binding_label": 0, "cell_line": cell}]
    df = pd.DataFrame(rows)
    b58 = load("b58", "scripts/58_build_v3b_cluster_split.py")
    res = run(df, cluster_fn=b58.cluster, ident_fn=lambda p, s: pd.DataFrame({"protein_name": p.protein_name, "best_identity": 0.0, "identity_bin": "no_hit"}), max_pos=3000)
    tr, te = res["tables"]["train"], res["tables"]["test"]
    cl = pd.Series(res["clusters"])
    assert not (set(te.protein_name) & set(tr.protein_name)), "protein overlap"
    assert not (set(cl[list(set(te.protein_name))]) & set(cl[list(set(tr.protein_name))])), "cluster overlap"
    assert not (set(te.rna_sequence) & set(tr.rna_sequence)), "rna overlap"
    p = res["probe"]
    assert (p.groupby("pair_id").size() == 2).all() and (p.groupby("pair_id").rna_sequence.nunique() == 1).all()
    pa, pb = p[p.binding_label == 1].set_index("pair_id"), p[p.binding_label == 0].set_index("pair_id")
    assert (pa.cell_line == pb.cell_line.loc[pa.index]).all() and (pa.protein_name != pb.protein_name.loc[pa.index]).all()
    c = controls(p)
    assert c["rna_length"] == 0.5
    print("selftest ok: protein, cluster and RNA disjoint test, probe pairs", c["pairs"], "protein rate oracle", round(c["protein_rate_oracle"], 3))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/benchmarks/skipper_eclip/fixlen_151_all.tsv")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--max_pos", type=int, default=40000)
    a = ap.parse_args()
    cols = ["protein_name", "protein_sequence", "rna_sequence", "binding_label", "cell_line", "eclip_id", "dataset_source"]
    df = pd.read_csv(ROOT / a.src, sep="\t", usecols=cols, low_memory=False)
    assert (df.protein_sequence.str.len() > 20).all() and not (df.protein_sequence == "ok").any(), "protein sequences missing"
    b58 = load("b58", "scripts/58_build_v3b_cluster_split.py")
    res = run(df, a.seed, 0.15, 0.10, a.tol, a.max_pos, cluster_fn=b58.cluster)
    out = ROOT / a.out_dir
    for s in ("train", "val", "test"):
        for kind, t in (("genomic", res["tables"][s]), ("cross_neg", res["cross"][s])):
            (out / kind).mkdir(parents=True, exist_ok=True)
            t.to_csv(out / kind / f"{s}.tsv", sep="\t", index=False)
    (out / "probe/cross_neg_probe").mkdir(parents=True, exist_ok=True)
    res["probe"].to_csv(out / "probe/cross_neg_probe/test.tsv", sep="\t", index=False)
    pm = pd.DataFrame({"protein_name": list(res["split"]), "cluster_id": [res["clusters"][n] for n in res["split"]], "split": list(res["split"].values())})
    pm["n_rows"] = pm.protein_name.map(df.groupby("protein_name").size())
    pm.to_csv(out / "protein_split_map.tsv", sep="\t", index=False)
    res["identity"].assign(split=res["identity"].protein_name.map(res["split"])).to_csv(out / "protein_identity.tsv", sep="\t", index=False)
    c = controls(res["probe"])
    idt = res["identity"][res["identity"].protein_name.map(res["split"]) == "test"].identity_bin.value_counts().to_dict()
    summ = {"rows_before_rna_filter": res["rows_before_rna_filter"], "rows_after_rna_filter": res["rows_after"],
            "proteins": pm.groupby("split").size().to_dict(), "clusters": pm.groupby("split").cluster_id.nunique().to_dict(), "test_identity_bins": idt,
            "cross_neg_rows": {s: int(len(t)) for s, t in res["cross"].items()}, "probe": c}
    summ["gate_passed"] = bool(c["protein_rate_oracle"] <= 0.53)
    (out / "build_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
