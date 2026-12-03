#!/usr/bin/env python3
"""Script 87: turn raw ranking scores of a protein-RNA model into interpretable outputs.

A ranking head gives a score that orders RNAs for one protein, so its absolute value has no meaning. This script
calibrates the score against reference sets built from the supplied RNA and reports four views.

Stages (each reads a protein sequence and, where needed, an RNA)
  background   percentile of the RNA score among composition-matched shuffles (dinucleotide or mononucleotide) for the protein.
  windows      score of every window of a long RNA (sliding window), each with its percentile against shuffles of the window.
  kmerscan     mean score of every k-mer inserted into random or supplied flanking contexts (one value per k-mer, with the
               standard deviation over contexts), written as a k-mer table.
  variant      the k-mer table of a wild-type protein against that of a mutant (--mut A123G, 1-based): Spearman correlation of the
               two profiles, the k-mers with the largest change and the change of the top-k set.
  selftest     checks of the shuffles and of all stages on a planted toy scorer (no model, no data).

Scorer
  The scorer is a function score(protein_sequence, [rna, ...]) -> array of floats (higher = stronger preference).
  --kmer_weights FILE   TSV with columns kmer, weight: score = sum of weights of the k-mers of the RNA (protein ignored).
                        Used for tests and for the k-mer baselines of the project.
  --scorer PATH.py:NAME python file with a factory NAME() that returns such a function (a V2, V4 or frozen head wrapper
                        written on the machine where the checkpoint is).
  Ranking scores of heads trained with in-batch cross-protein negatives are comparable across RNAs for one protein only.
  Percentiles against shuffles state how the RNA ranks among sequences of the same composition, not a binding probability.

Usage (project root)
  python scripts/87_interpret_ranking_scores.py background --protein_fasta p.fa --rna AUGGCAUGCC... --kmer_weights w.tsv
  python scripts/87_interpret_ranking_scores.py windows --protein_fasta p.fa --rna_fasta long.fa --win 40 --step 10 --scorer my.py:make
  python scripts/87_interpret_ranking_scores.py kmerscan --protein_fasta p.fa --k 5 --scorer my.py:make
  python scripts/87_interpret_ranking_scores.py variant --protein_fasta p.fa --mut K120A --k 5 --scorer my.py:make
  python scripts/87_interpret_ranking_scores.py selftest
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RNA = "ACGU"
Scorer = Callable[[str, list], np.ndarray]


# ----------------------------------------------------------------------------- shuffles
def mono_shuffle(seq: str, rng: random.Random) -> str:
    s = list(seq)
    rng.shuffle(s)
    return "".join(s)


def dinuc_shuffle(seq: str, rng: random.Random) -> str:
    """Dinucleotide-preserving shuffle (Altschul and Erickson 1985): random Eulerian path over the dinucleotide graph.

    The first and the last nucleotide stay in place, and every ordered pair of neighbours keeps its count.
    """
    if len(seq) < 4:
        return seq
    edges = defaultdict(list)
    for a, b in zip(seq, seq[1:]):
        edges[a].append(b)
    last = seq[-1]
    while True:
        # random last-exit edge for every node except the last nucleotide, which must form a tree towards it
        nxt = {}
        for v, outs in edges.items():
            if v != last:
                nxt[v] = rng.choice(outs)
        # the chosen last edges must reach `last` from every node with edges (no cycle)
        ok = True
        for v in nxt:
            seen, u = set(), v
            while u != last:
                if u in seen or u not in nxt:
                    ok = False
                    break
                seen.add(u)
                u = nxt[u]
            if not ok:
                break
        if ok:
            break
    order = {}
    for v, outs in edges.items():
        outs = list(outs)
        if v != last:
            outs.remove(nxt[v])  # one copy of the chosen last edge goes to the end
        rng.shuffle(outs)
        if v != last:
            outs.append(nxt[v])
        order[v] = outs
    path, v = [seq[0]], seq[0]
    for _ in range(len(seq) - 1):
        v = order[v].pop(0)
        path.append(v)
    return "".join(path)


def shuffles(seq: str, n: int, mode: str, rng: random.Random) -> list:
    f = dinuc_shuffle if mode == "dinuc" else mono_shuffle
    return [f(seq, rng) for _ in range(n)]


# ----------------------------------------------------------------------------- scorers
def kmer_weight_scorer(path: str) -> Scorer:
    w = pd.read_csv(path, sep="\t")
    table = dict(zip(w["kmer"].str.upper().str.replace("T", "U"), w["weight"].astype(float)))
    k = len(next(iter(table)))

    def score(_prot: str, rnas: list) -> np.ndarray:
        return np.array([sum(table.get(r[i:i + k], 0.0) for i in range(len(r) - k + 1)) for r in rnas])
    return score


def load_scorer(args) -> Scorer:
    if args.kmer_weights:
        return kmer_weight_scorer(args.kmer_weights)
    if args.scorer:
        path, name = args.scorer.rsplit(":", 1)
        spec = importlib.util.spec_from_file_location("user_scorer", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, name)()
    raise SystemExit("give --kmer_weights or --scorer")


# ----------------------------------------------------------------------------- analyses
def percentile_against_shuffles(score: Scorer, prot: str, rna: str, n: int = 200, mode: str = "dinuc", seed: int = 0) -> dict:
    """Share of shuffled RNAs with a score below the RNA (ties count half), the mean and sd of the shuffle scores."""
    rng = random.Random(seed)
    bg = np.asarray(score(prot, shuffles(rna, n, mode, rng)), dtype=float)
    s = float(np.asarray(score(prot, [rna]))[0])
    pct = 100.0 * (np.sum(bg < s) + 0.5 * np.sum(bg == s)) / len(bg)
    sd = float(bg.std(ddof=1)) if len(bg) > 1 else float("nan")
    return dict(score=s, percentile=pct, bg_mean=float(bg.mean()), bg_sd=sd, z=(s - bg.mean()) / sd if sd > 0 else float("nan"),
                n_shuffles=len(bg), mode=mode)


def sliding_windows(score: Scorer, prot: str, rna: str, win: int, step: int, n: int = 100, mode: str = "dinuc", seed: int = 0) -> pd.DataFrame:
    rows = []
    for st in range(0, max(1, len(rna) - win + 1), step):
        w = rna[st:st + win]
        d = percentile_against_shuffles(score, prot, w, n, mode, seed + st)
        rows.append(dict(start=st + 1, end=st + len(w), window=w, **d))
    return pd.DataFrame(rows)


def random_context(length: int, rng: random.Random) -> str:
    return "".join(rng.choice(RNA) for _ in range(length))


def kmer_scan(score: Scorer, prot: str, k: int, flank: int = 15, n_ctx: int = 20, seed: int = 0, contexts=None) -> pd.DataFrame:
    """Mean score of each k-mer inserted in the centre of n_ctx contexts (same contexts for all k-mers)."""
    rng = random.Random(seed)
    ctx = contexts or [(random_context(flank, rng), random_context(flank, rng)) for _ in range(n_ctx)]
    kmers = ["".join(p) for p in itertools.product(RNA, repeat=k)]
    rnas = [l + km + r for km in kmers for (l, r) in ctx]
    sc = np.asarray(score(prot, rnas), dtype=float).reshape(len(kmers), len(ctx))
    return pd.DataFrame(dict(kmer=kmers, mean=sc.mean(1), sd=sc.std(1, ddof=1) if len(ctx) > 1 else 0.0))


def apply_mutation(prot: str, mut: str) -> str:
    wt, pos, new = mut[0], int(mut[1:-1]), mut[-1]
    if prot[pos - 1] != wt:
        raise ValueError(f"residue {pos} is {prot[pos - 1]}, not {wt}")
    return prot[:pos - 1] + new + prot[pos:]


def variant_effect(score: Scorer, prot: str, mut: str, k: int, top: int = 20, **kw) -> dict:
    """Compare the k-mer profile of the wild type with that of the mutant (same contexts)."""
    wt = kmer_scan(score, prot, k, **kw)
    mu = kmer_scan(score, apply_mutation(prot, mut), k, **kw)
    d = mu["mean"].to_numpy() - wt["mean"].to_numpy()
    rho = float(spearmanr(wt["mean"], mu["mean"])[0])
    tw = set(wt.nlargest(top, "mean").kmer)
    tm = set(mu.nlargest(top, "mean").kmer)
    tab = pd.DataFrame(dict(kmer=wt.kmer, wt=wt["mean"], mut=mu["mean"], delta=d)).sort_values("delta", key=np.abs, ascending=False)
    return dict(spearman=rho, top_overlap=len(tw & tm) / top, mean_abs_delta=float(np.abs(d).mean()), table=tab)


# ----------------------------------------------------------------------------- io
def read_fasta(path: str) -> dict:
    out, name = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            out[name] = ""
        elif name:
            out[name] += line.strip()
    return out


def rna_clean(s: str) -> str:
    return s.upper().replace("T", "U")


def first_protein(args) -> str:
    return next(iter(read_fasta(args.protein_fasta).values()))


# ----------------------------------------------------------------------------- selftest
def selftest() -> None:
    rng = random.Random(1)
    seq = "".join(rng.choice(RNA) for _ in range(60))
    di = lambda s: sorted(zip(s, s[1:]))
    for i in range(200):
        sh = dinuc_shuffle(seq, random.Random(i))
        assert sh[0] == seq[0] and sh[-1] == seq[-1] and len(sh) == len(seq)
        assert di(sh) == di(seq), "dinucleotide counts changed"
    assert len({dinuc_shuffle(seq, random.Random(i)) for i in range(50)}) > 25, "shuffles are not varied"
    assert sorted(mono_shuffle(seq, rng)) == sorted(seq)
    # planted scorer: GCAUG is the motif
    w = {"GCAUG": 5.0}

    def toy(_p, rnas):
        return np.array([sum(w.get(r[i:i + 5], 0.0) for i in range(len(r) - 4)) for r in rnas])
    bg = "AUAUAAAUUUAUAUUAAUAU"
    hit = bg[:8] + "GCAUG" + bg[8:]
    r_hit = percentile_against_shuffles(toy, "P", hit, 300)
    r_non = percentile_against_shuffles(toy, "P", bg, 300)
    assert r_hit["percentile"] > 90 and abs(r_non["percentile"] - 50) < 1, (r_hit, r_non)
    win = sliding_windows(toy, "P", bg * 3 + hit + bg * 3, 20, 5, 50)
    best = win.sort_values("score", ascending=False).iloc[0]
    assert "GCAUG" in best["window"]
    ks = kmer_scan(toy, "P", 5, n_ctx=5)
    assert ks.sort_values("mean", ascending=False).iloc[0].kmer == "GCAUG"
    # protein-dependent toy: residue 3 = K switches the motif
    def toy_p(p, rnas):
        m = "GCAUG" if p[2] == "K" else "UUUUU"
        return np.array([sum(r[i:i + 5] == m for i in range(len(r) - 4)) for r in rnas], dtype=float)
    ve = variant_effect(toy_p, "AAKAA", "K3A", 5, n_ctx=5)
    assert ve["table"].iloc[0].kmer in ("GCAUG", "UUUUU") and ve["spearman"] < 0.5
    ve0 = variant_effect(toy_p, "AAKAA", "A1G", 5, n_ctx=5)
    assert ve0["mean_abs_delta"] == 0.0
    print("selftest OK: dinucleotide shuffle keeps pair counts and ends, percentile, windows, k-mer scan and variant effect on planted toys")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["background", "windows", "kmerscan", "variant", "selftest"])
    ap.add_argument("--protein_fasta")
    ap.add_argument("--rna")
    ap.add_argument("--rna_fasta")
    ap.add_argument("--kmer_weights")
    ap.add_argument("--scorer")
    ap.add_argument("--mode", choices=["dinuc", "mono"], default="dinuc")
    ap.add_argument("--n_shuffles", type=int, default=200)
    ap.add_argument("--win", type=int, default=40)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--flank", type=int, default=15)
    ap.add_argument("--n_ctx", type=int, default=20)
    ap.add_argument("--mut", help="substitution such as K120A (1-based)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output TSV")
    a = ap.parse_args()
    if a.stage == "selftest":
        return selftest()
    score, prot = load_scorer(a), first_protein(a)
    if a.stage == "background":
        r = percentile_against_shuffles(score, prot, rna_clean(a.rna), a.n_shuffles, a.mode, a.seed)
        print(f"score {r['score']:.4f}: higher than {r['percentile']:.1f}% of {r['n_shuffles']} {a.mode}-shuffled RNAs "
              f"(background mean {r['bg_mean']:.4f}, sd {r['bg_sd']:.4f}, z {r['z']:.2f})")
        df = pd.DataFrame([r])
    elif a.stage == "windows":
        rna = rna_clean(next(iter(read_fasta(a.rna_fasta).values())) if a.rna_fasta else a.rna)
        df = sliding_windows(score, prot, rna, a.win, a.step, a.n_shuffles, a.mode, a.seed)
        print(df.sort_values("percentile", ascending=False).head(10).to_string(index=False))
    elif a.stage == "kmerscan":
        df = kmer_scan(score, prot, a.k, a.flank, a.n_ctx, a.seed)
        print(df.nlargest(15, "mean").to_string(index=False))
    else:
        r = variant_effect(score, prot, a.mut, a.k, flank=a.flank, n_ctx=a.n_ctx, seed=a.seed)
        print(f"{a.mut}: Spearman of the {a.k}-mer profiles {r['spearman']:.3f}, top-20 overlap {r['top_overlap']:.2f}, "
              f"mean |delta| {r['mean_abs_delta']:.4f}")
        df = r["table"]
        print(df.head(15).to_string(index=False))
    if a.out:
        df.to_csv(a.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
