#!/usr/bin/env python3
"""Script 110: cross-protein-negative probe v2 without the protein-side and RNA-length shortcuts found in script 53 (see scripts/109).

Hypothesis tested with this probe: a model scores above 0.5 only if it uses the protein x RNA interaction.
Changes against script 53:
  1. The partner protein B of a positive (A, r) comes from the same dataset_source and the same RNA length, and has the same most frequent positive RNA length as A,
     so that the assay of B does not reveal itself by the match of RNA length and protein.
  2. The pair (B, r) must exist in the test split with label 0 (a measured non-binder). Positives of other proteins are never used as negatives. Absent pairs
     are used only with --allow_absent and only for sources in which no RNA is measured for two proteins (SELEX, RBNS, eCLIP), marked neg_kind = absent.
  3. Partners are chosen by the largest deficit (positives of B minus negatives of B so far). Afterwards pairs are removed until every protein has
     |positives - negatives| <= --tol of its rows (a circulation of the pair graph), so that the protein positive rate carries no information.
  4. Every pair has a pair_id and the column anchor_protein (the protein of the positive), so strata can be defined by the anchor and keep both rows.
Output: <out_dir>/cross_neg_probe/test.tsv (columns of the v3 tables plus pair_id, anchor_protein, neg_kind, rna_len), train.tsv symlink, build_summary.json
with the shortcut controls of script 109 (protein rate oracle, RNA length, length match). Gate: protein rate oracle AUROC <= 0.53 and length match <= 0.53.

Usage
  python3 scripts/110_build_probe_v2.py --data_dir data/generalized_v3b --out_dir data/benchmarks/v3b_cross_neg_v2
  python3 scripts/110_build_probe_v2.py selftest
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else None


def build(test, seed=42, max_pos=40000, allow_absent=False, tol=0.02):
    rng = np.random.default_rng(seed)
    test = test.drop_duplicates(["protein_name", "rna_sequence", "binding_label"]).copy()
    test["rna_len"] = test.rna_sequence.str.len()
    pos = test[test.binding_label == 1]
    pos = pos.sample(min(len(pos), max_pos), random_state=seed).reset_index(drop=True)
    neg_pairs = set(zip(test.loc[test.binding_label == 0, "protein_name"], test.loc[test.binding_label == 0, "rna_sequence"]))
    pos_pairs = set(zip(pos.protein_name, pos.rna_sequence)) | set(zip(test.loc[test.binding_label == 1, "protein_name"], test.loc[test.binding_label == 1, "rna_sequence"]))
    group_prots = {k: sorted(g.protein_name.unique()) for k, g in test.groupby(["dataset_source", "rna_len"])}
    pmode = test[test.binding_label == 1].groupby("protein_name").rna_len.agg(lambda x: x.mode().iloc[0]).to_dict()
    shared = test.groupby("rna_sequence").protein_name.nunique()
    fallback = {s for s, g in test.groupby("dataset_source") if (shared.loc[g.rna_sequence.unique()] > 1).mean() < 0.05}
    prot_seq = test.groupby("protein_name").protein_sequence.first().to_dict()
    n_pos = pos.groupby("protein_name").size().to_dict()
    n_neg = {p: 0 for p in n_pos}
    rows_pos, rows_neg = [], []
    for i in rng.permutation(len(pos)):
        r = pos.iloc[i]
        cands = [b for b in group_prots[(r.dataset_source, r.rna_len)] if b != r.protein_name and pmode.get(b) == pmode.get(r.protein_name) and (b, r.rna_sequence) not in pos_pairs]
        known = [b for b in cands if (b, r.rna_sequence) in neg_pairs]
        use, kind = (known, "measured") if known else ((cands, "absent") if allow_absent and r.dataset_source in fallback else ([], ""))
        if not use:
            continue
        deficit = np.array([n_pos.get(b, 0) - n_neg.get(b, 0) for b in use], float)
        best = [b for b, d in zip(use, deficit) if d == deficit.max()]
        b = best[int(rng.integers(len(best)))]
        n_neg[b] = n_neg.get(b, 0) + 1
        pid = len(rows_pos)
        rows_pos.append({**r[["protein_name", "rna_sequence", "protein_sequence", "binding_label", "dataset_source", "organism"]].to_dict(),
                         "pair_id": pid, "anchor_protein": r.protein_name, "neg_kind": "positive", "rna_len": int(r.rna_len)})
        rows_neg.append({"protein_name": b, "rna_sequence": r.rna_sequence, "protein_sequence": prot_seq[b], "binding_label": 0,
                         "dataset_source": r.dataset_source, "organism": r.get("organism"), "pair_id": pid,
                         "anchor_protein": r.protein_name, "neg_kind": kind, "rna_len": int(r.rna_len)})
    return balance(pd.DataFrame(rows_pos + rows_neg), tol)


def balance(d, tol=0.02):
    """Remove pairs until |positives - negatives| <= tol * rows for every protein."""
    pos = d[d.binding_label == 1].set_index("pair_id")
    neg = d[d.binding_label == 0].set_index("pair_id")
    pairs = pd.DataFrame({"a": pos.protein_name, "b": neg.protein_name.loc[pos.index]})
    alive = set(pairs.index)
    by_a = {k: set(v) for k, v in pairs.groupby("a").groups.items()}
    s = pd.concat([pairs.a.value_counts(), -pairs.b.value_counts()]).groupby(level=0).sum().to_dict()
    n = pd.concat([pairs.a.value_counts(), pairs.b.value_counts()]).groupby(level=0).sum().to_dict()
    for _ in range(len(pairs)):
        ex = {p: v for p, v in s.items() if abs(v) > max(1, tol * n[p])}
        if not ex:
            break
        p = max(ex, key=lambda k: abs(ex[k]))
        if s[p] > 0:
            cand = [i for i in by_a.get(p, ()) if i in alive]
            if not cand:
                break
            i = min(cand, key=lambda i: s[pairs.b[i]])
            a, b = p, pairs.b[i]
        else:
            cand = [i for i in alive if pairs.b[i] == p]
            if not cand:
                break
            i = max(cand, key=lambda i: s[pairs.a[i]])
            a, b = pairs.a[i], p
        alive.discard(i)
        s[a] -= 1
        s[b] += 1
        n[a] -= 1
        n[b] -= 1
    return d[d.pair_id.isin(alive)].reset_index(drop=True)


def controls(d):
    y = d.binding_label.values
    out = {"rows": int(len(d)), "pairs": int(d.pair_id.nunique()), "proteins": int(d.protein_name.nunique()),
           "protein_rate_oracle": auc(y, d.groupby("protein_name").binding_label.transform("mean")),
           "rna_length": auc(y, d.rna_len), "negatives_measured": float((d[d.binding_label == 0].neg_kind == "measured").mean())}
    sel = d[d.dataset_source == "selex_rbns"]
    if len(sel):
        mode = sel[sel.binding_label == 1].groupby("protein_name").rna_len.agg(lambda x: x.mode().iloc[0])
        out["selex_rbns_length_match"] = auc(sel.binding_label.values, (sel.rna_len == sel.protein_name.map(mode)).astype(int))
    out["by_source"] = {s: {"rows": int(len(g)), "protein_rate_oracle": auc(g.binding_label.values, g.groupby("protein_name").binding_label.transform("mean"))}
                        for s, g in d.groupby("dataset_source")}
    return out


def selftest():
    rng = np.random.default_rng(0)
    rows = []
    prots = [f"P{i}" for i in range(12)]
    rnas = ["".join(rng.choice(list("ACGU"), L)) for L in (20, 20, 40) for _ in range(150)]
    for src, ps in (("a", prots[:6]), ("b", prots[6:])):
        for p in ps:
            for r in rnas:
                rows.append({"protein_name": p, "rna_sequence": r, "protein_sequence": "M" + p, "binding_label": int(rng.random() < (0.3 + 0.04 * int(p[1:]) % 0.4)),
                             "dataset_source": src, "organism": "x"})
    d = build(pd.DataFrame(rows), seed=1, max_pos=500)
    c = controls(d)
    assert (d.groupby("pair_id").size() == 2).all() and (d.groupby("pair_id").binding_label.sum() == 1).all()
    assert (d.groupby("pair_id").rna_sequence.nunique() == 1).all()
    pa = d[d.binding_label == 1].set_index("pair_id")
    pb = d[d.binding_label == 0].set_index("pair_id")
    assert (pa.dataset_source == pb.dataset_source.loc[pa.index]).all() and (pa.protein_name != pb.protein_name.loc[pa.index]).all()
    assert c["rna_length"] == 0.5 and c["negatives_measured"] == 1.0
    print("selftest ok", {k: v for k, v in c.items() if k != "by_source"})


def main():
    if len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_pos", type=int, default=40000)
    ap.add_argument("--allow_absent", action="store_true")
    ap.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()
    data = Path(a.data_dir)
    test = pd.read_csv(data / "test.tsv", sep="\t", low_memory=False)
    d = build(test, a.seed, a.max_pos, a.allow_absent, a.tol)
    out = Path(a.out_dir) / "cross_neg_probe"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "test.tsv", sep="\t", index=False)
    link = out / "train.tsv"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink((data / "train.tsv").resolve(), link)
    c = controls(d)
    c["tol"] = a.tol
    c["gate_passed"] = bool(c["protein_rate_oracle"] <= 0.53 and (c.get("selex_rbns_length_match") or 0.5) <= 0.53)
    (out / "build_summary.json").write_text(json.dumps(c, indent=1, default=str))
    print(json.dumps(c, indent=1, default=str))


if __name__ == "__main__":
    main()
