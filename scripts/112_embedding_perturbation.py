#!/usr/bin/env python3
"""Script 112: do substitutions inside RNA-binding domains move the protein embedding more than substitutions elsewhere?

Hypothesis (usability study of the protein embedding): if an embedding carries information on RNA recognition, k substitutions in an RNA-binding domain displace
the mean-pooled embedding more than k substitutions at other positions of the same protein.
Data: proteins with an RNA-binding Pfam domain (results/esm_layer_profile/domains.tsv, 175 RBPZoo constructs, columns protein_sequence, env_from, env_to, family).
Design per protein (all draws seeded): n_mut mutants for each condition, each with k substitutions to a random other amino acid.
  domain    positions drawn inside the domain envelope(s)
  outside   positions outside the envelope(s), drawn with the same wild-type residue classes as the domain positions (composition matched)
  shuffled  a contiguous segment of the domain length placed at random outside the domain (when one fits), positions drawn inside it (control for the contiguity of a
            domain, expected like outside)
Displacement = 1 - cosine(embedding of the mutant, embedding of the wild type), mean-pooled over residues, per layer (default 0, 10, 21, 33).
Layer 0 is the mean of token embeddings, so its displacement depends on the substituted residues only. It is the control for composition: an effect that
is as large at layer 0 as at layer 21 is not evidence of domain-specific information.
Statistic per protein: delta = mean displacement(domain) - mean displacement(outside), and the same for shuffled against outside.
Tests across proteins: Wilcoxon signed-rank (two-sided) with Holm correction over layers, median delta with a protein bootstrap interval, share of proteins with delta > 0.
Decision rule (set before running): the hypothesis is supported if at layer 21 and layer 33 the median delta is > 0 with Holm p < 0.01, the median delta is larger than
at layer 0 (bootstrap interval of the difference excludes 0), and the shuffled-minus-outside median delta has an interval that contains 0. Otherwise it is reported as not supported.
Limits: mean pooling dilutes a local change in long proteins (displacement scales with 1/length, the comparison inside one protein is unaffected), the domain envelope is
a conditional E-value call, DNA-binding proteins are not covered, a displacement is not a binding effect.

Usage (GPU VM, fair-esm installed, about 175 x (1 + 3 x 20) forward passes)
  python3 scripts/112_embedding_perturbation.py run --out_dir results/embedding_perturbation --n_mut 20 --k 3 --layers 0 10 21 33
  python3 scripts/112_embedding_perturbation.py selftest     (no model, planted embedder)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AA = "ACDEFGHIKLMNPQRSTVWY"
CLASS = {**{a: "hydrophobic" for a in "AVILMFWC"}, **{a: "polar" for a in "STNQGPYH"}, **{a: "charged" for a in "DEKR"}}


def draw_mutants(seq, dom_mask, n_mut, k, rng, cond):
    n = len(seq)
    if cond == "shuffled":
        L = int(dom_mask.sum())
        starts = [s for s in range(0, n - L + 1) if not dom_mask[s:s + L].any()]
        if starts:
            s = starts[int(rng.integers(len(starts)))]
            pool = np.arange(s, s + L)
        else:
            pool = np.where(~dom_mask)[0]
        classes = None
    elif cond == "domain":
        pool, classes = np.where(dom_mask)[0], None
    else:
        pool, classes = np.where(~dom_mask)[0], True
    dom_idx = np.where(dom_mask)[0]
    muts = []
    for _ in range(n_mut):
        if cond == "outside":
            want = [CLASS.get(seq[i], "polar") for i in rng.choice(dom_idx, k, replace=False)]
            pos = []
            for c in want:
                cand = [i for i in pool if CLASS.get(seq[i], "polar") == c and i not in pos]
                if not cand:
                    cand = [i for i in pool if i not in pos]
                pos.append(int(rng.choice(cand)))
        else:
            pos = [int(i) for i in rng.choice(pool, k, replace=False)]
        m = list(seq)
        for i in pos:
            m[i] = str(rng.choice([a for a in AA if a != seq[i]]))
        muts.append("".join(m))
    return muts


def run(df, embed, layers, n_mut, k, seed, max_len=1022):
    rows = []
    for si, (seq, g) in enumerate(df.groupby("protein_sequence", sort=True)):
        n = len(seq)
        if n > max_len:
            continue
        mask = np.zeros(n, bool)
        for r in g.itertuples():
            mask[r.env_from - 1:r.env_to] = True
        if mask.sum() < k or (~mask).sum() < max(k, 10) or mask.sum() > n - k:
            continue
        rng = np.random.default_rng(seed * 100003 + si)
        wt = embed(seq)
        rec = {"protein_sequence": seq, "length": n, "domain_len": int(mask.sum()), "family": ";".join(sorted(set(g.family)))}
        for cond in ("domain", "outside", "shuffled"):
            d = {L: [] for L in layers}
            for m in draw_mutants(seq, mask, n_mut, k, rng, cond):
                e = embed(m)
                for L in layers:
                    a, b = wt[L], e[L]
                    d[L].append(1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
            for L in layers:
                rec[f"{cond}_L{L}"] = float(np.mean(d[L]))
        rows.append(rec)
    return pd.DataFrame(rows)


def holm(p):
    o = np.argsort(p)
    adj = np.empty(len(p))
    run_max = 0
    for rank, i in enumerate(o):
        run_max = max(run_max, (len(p) - rank) * p[i])
        adj[i] = min(1, run_max)
    return adj


def analyse(res, layers, n_boot=2000, seed=0):
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(seed)
    out = {"n_proteins": int(len(res)), "layers": {}}
    deltas = {L: (res[f"domain_L{L}"] - res[f"outside_L{L}"]).values for L in layers}
    sdel = {L: (res[f"shuffled_L{L}"] - res[f"outside_L{L}"]).values for L in layers}
    ps = [wilcoxon(deltas[L]).pvalue if np.any(deltas[L] != 0) else 1.0 for L in layers]
    ph = holm(np.array(ps))
    idx = rng.integers(0, len(res), (n_boot, len(res)))
    for j, L in enumerate(layers):
        d, s = deltas[L], sdel[L]
        bm = np.median(d[idx], axis=1)
        sm = np.median(s[idx], axis=1)
        e = {"median_delta": float(np.median(d)), "ci": [float(x) for x in np.percentile(bm, [2.5, 97.5])], "share_positive": float((d > 0).mean()),
             "wilcoxon_p": float(ps[j]), "holm_p": float(ph[j]), "median_ratio_domain_over_outside": float(np.median(res[f"domain_L{L}"] / res[f"outside_L{L}"])),
             "shuffled_minus_outside_median": float(np.median(s)), "shuffled_ci": [float(x) for x in np.percentile(sm, [2.5, 97.5])]}
        if 0 in layers and L != 0:
            diff = np.median(d[idx], axis=1) - np.median(deltas[0][idx], axis=1)
            e["delta_minus_layer0_ci"] = [float(x) for x in np.percentile(diff, [2.5, 97.5])]
        out["layers"][str(L)] = e
    deep = [str(L) for L in layers if L >= 21]
    ok = all(out["layers"][l]["median_delta"] > 0 and out["layers"][l]["holm_p"] < 0.01 and out["layers"][l].get("delta_minus_layer0_ci", [0, 0])[0] > 0
             and out["layers"][l]["shuffled_ci"][0] <= 0 <= out["layers"][l]["shuffled_ci"][1] for l in deep) if deep else False
    out["decision"] = "supported" if ok else "not supported"
    return out


def selftest():
    """Planted embedder: layer 21 weights positions in the first third three times, layer 0 is the plain composition."""
    layers = [0, 21]
    rng = np.random.default_rng(3)
    seqs = ["".join(rng.choice(list(AA), 150)) for _ in range(40)]
    rows = [{"protein_sequence": s, "env_from": 1, "env_to": 50, "family": "RRM"} for s in seqs]
    df = pd.DataFrame(rows)
    idx = {a: i for i, a in enumerate(AA)}

    def embed(s):
        v0, v21 = np.zeros(20), np.zeros(20)
        for p, a in enumerate(s):
            v0[idx[a]] += 1
            v21[idx[a]] += 4 if p < 50 else 1
        return {0: v0 + 5, 21: v21 + 5}
    res = run(df, embed, layers, n_mut=25, k=3, seed=1)
    out = analyse(res, layers, n_boot=300)
    l21, l0 = out["layers"]["21"], out["layers"]["0"]
    assert l21["median_delta"] > 0 and l21["holm_p"] < 0.01, l21
    assert l0["wilcoxon_p"] > 0.001, l0
    assert l21["shuffled_ci"][0] <= l21["shuffled_minus_outside_median"] <= l21["shuffled_ci"][1]
    print("selftest ok: planted domain effect found at layer 21 (median delta %.2e, Holm p %.1e), none at layer 0 (p %.2f), decision %s" %
          (l21["median_delta"], l21["holm_p"], l0["wilcoxon_p"], out["decision"]))


def make_embedder(layers, device_name=None):
    import torch, esm
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    conv = alphabet.get_batch_converter()

    def embed(seq):
        _, _, tok = conv([("p", seq)])
        with torch.no_grad():
            rep = model(tok.to(device), repr_layers=layers)["representations"]
        return {L: rep[L][0, 1:len(seq) + 1].float().mean(0).cpu().numpy() for L in layers}
    return embed


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--domains", default="results/esm_layer_profile/domains.tsv")
    ap.add_argument("--out_dir", default="results/embedding_perturbation")
    ap.add_argument("--n_mut", type=int, default=20)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 10, 21, 33])
    ap.add_argument("--n_prot", type=int, default=0, help="first N proteins only (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df = pd.read_csv(ROOT / a.domains, sep="\t")
    if a.n_prot:
        keep = sorted(df.protein_sequence.unique())[:a.n_prot]
        df = df[df.protein_sequence.isin(keep)]
    res = run(df, make_embedder(a.layers), a.layers, a.n_mut, a.k, a.seed)
    out = ROOT / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "per_protein.tsv", sep="\t", index=False)
    summ = analyse(res, a.layers)
    summ["params"] = {k: v for k, v in vars(a).items()}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: (v if k != "layers" else {L: {x: e[x] for x in ("median_delta", "holm_p", "share_positive")} for L, e in v.items()}) for k, v in summ.items() if k != "params"}, indent=1))


if __name__ == "__main__":
    main()
