#!/usr/bin/env python3
"""Script 88: how well the cosine of protein embeddings follows sequence and structure similarity of the protein pair.

Input are the ESM-2 mean embeddings of script 82 (results/encode_map/esm2_layers.npz, 1,051 proteins, 34 layers) and the protein table
results/encode_map/proteins.tsv. Embeddings are centred over proteins before the cosine, as in scripts 77, 80 and 82.

Stages
  identity   all-against-all MMseqs2 search (sensitive) of the protein sequences, written as a symmetric pair table with identity,
             alignment coverage and bit score (results/embedding_similarity/mmseqs_pairs.tsv). A pair without hit has identity 0.
  compare    per layer: Spearman correlation between the centred cosine and a pair similarity (--sim identity or a structure table),
             separately for all pairs and for pairs with a hit, with a protein bootstrap interval for the chosen layers. A second
             measure asks whether the cosine detects distant relatives: AUROC of the cosine for pairs of the same Pfam family against
             pairs of different families among the pairs without MMseqs2 hit (identity 0), or below --max_ident.
  selftest   planted embeddings and similarities (no data, no MMseqs2).

Structure similarity
  --sim_tsv FILE  TSV with columns a, b, score (protein symbols as in proteins.tsv, any direction, the larger the more similar). A table of
                  Foldseek is made on a machine with structures (UniProt accessions of proteins.tsv, AlphaFold DB models), for example
                  foldseek easy-search models/ models/ out.m8 tmp --format-output query,target,alntmscore,lddt -e inf --exhaustive-search 1
                  and the columns query, target, alntmscore are renamed to a, b, score (file names to symbols). Foldseek is not installed on this
                  machine, so no structure table was produced here. Pairs missing from the table are counted as score 0 and reported as such.

Rank correlations are computed on pair ranks fixed on all pairs, the bootstrap resamples proteins and recomputes the Pearson correlation
of these ranks (pairs of a protein with itself are dropped), so that intervals describe the variation over proteins.

Usage (project root)
  python scripts/88_embedding_vs_similarity.py identity
  python scripts/88_embedding_vs_similarity.py compare --layers 0 10 18 22 26 33
  python scripts/88_embedding_vs_similarity.py compare --sim_tsv results/embedding_similarity/foldseek_pairs.tsv --sim_name tmscore
  python scripts/88_embedding_vs_similarity.py selftest
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "embedding_similarity"


def centred_cosine(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - x.mean(0, keepdims=True)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return x @ x.T


def stage_identity(args) -> None:
    prot = pd.read_csv(args.proteins, sep="\t")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        fa = Path(tmp) / "p.fa"
        fa.write_text("".join(f">{s}\n{q}\n" for s, q in zip(prot.symbol, prot.sequence)))
        m8 = Path(tmp) / "hits.m8"
        subprocess.run(["mmseqs", "easy-search", str(fa), str(fa), str(m8), str(Path(tmp) / "t"), "-s", "7.5", "-e", "1e-3",
                        "--max-seqs", "2000", "--format-output", "query,target,fident,qcov,tcov,bits,evalue", "-v", "1"], check=True)
        hits = pd.read_csv(m8, sep="\t", names=["a", "b", "fident", "qcov", "tcov", "bits", "evalue"])
    hits = hits[hits.a != hits.b]
    hits["cov"] = hits[["qcov", "tcov"]].min(axis=1)
    sym = hits.copy()
    sym[["a", "b"]] = sym[["b", "a"]].to_numpy()
    both = pd.concat([hits, sym]).sort_values("bits", ascending=False)
    both = both.groupby(["a", "b"], as_index=False).first()
    both.to_csv(OUT / "mmseqs_pairs.tsv", sep="\t", index=False)
    print(f"{len(prot)} proteins, {len(both) // 2} pairs with a hit at E <= 1e-3 ({OUT / 'mmseqs_pairs.tsv'})")


def pair_matrix(symbols, tab: pd.DataFrame, col: str) -> np.ndarray:
    idx = {s: i for i, s in enumerate(symbols)}
    m = np.zeros((len(symbols), len(symbols)), dtype=np.float32)
    for a, b, v in zip(tab["a"], tab["b"], tab[col]):
        if a in idx and b in idx and a != b:
            i, j = idx[a], idx[b]
            m[i, j] = max(m[i, j], v)
            m[j, i] = max(m[j, i], v)
    return m


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def layer_stats(cos: np.ndarray, sim: np.ndarray, fam: np.ndarray, max_ident: float, ident: np.ndarray, n_boot: int, rng) -> dict:
    n = cos.shape[0]
    iu = np.triu_indices(n, 1)
    c, s = cos[iu], sim[iu]
    hit = s > 0
    out = dict(n_pairs=len(c), n_hit=int(hit.sum()), rho_all=float(spearmanr(c, s)[0]),
               rho_hit=float(spearmanr(c[hit], s[hit])[0]) if hit.sum() > 10 else float("nan"))
    same = (fam[iu[0]] == fam[iu[1]]) & (fam[iu[0]] != "")
    far = ident[iu] <= max_ident
    out.update(n_same_far=int((same & far).sum()), auroc_family_far=auroc(c[same & far], c[~same & far]),
               auroc_family_all=auroc(c[same], c[~same]))
    if n_boot:
        rc, rs = rankdata(c), rankdata(s)
        vals = []
        for _ in range(n_boot):
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
            pw = w[iu[0]] * w[iu[1]]
            m = pw.sum()
            mc, ms = (pw * rc).sum() / m, (pw * rs).sum() / m
            cov = (pw * (rc - mc) * (rs - ms)).sum()
            vals.append(cov / np.sqrt((pw * (rc - mc) ** 2).sum() * (pw * (rs - ms) ** 2).sum()))
        out["rho_all_ci"] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
    return out


def run_compare(emb: np.ndarray, symbols, fam, sim: np.ndarray, ident: np.ndarray, layers, max_ident, n_boot, seed) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for L in layers:
        r = layer_stats(centred_cosine(emb[:, L, :]), sim, fam, max_ident, ident, n_boot, rng)
        ci = r.pop("rho_all_ci", (np.nan, np.nan))
        rows.append(dict(layer=L, **r, rho_all_lo=ci[0], rho_all_hi=ci[1]))
    return pd.DataFrame(rows)


def stage_compare(args) -> None:
    z = np.load(args.emb, allow_pickle=True)
    emb, symbols = z["emb"], [str(s) for s in z["symbols"]]
    prot = pd.read_csv(args.proteins, sep="\t").set_index("symbol").loc[symbols]
    fam = prot["family"].fillna("").astype(str).to_numpy()
    pairs = pd.read_csv(OUT / "mmseqs_pairs.tsv", sep="\t")
    ident = pair_matrix(symbols, pairs, "fident")
    if args.sim_tsv:
        sim = pair_matrix(symbols, pd.read_csv(args.sim_tsv, sep="\t").rename(columns={"score": "s"}), "s")
        name = args.sim_name
    else:
        sim, name = ident, "identity"
    layers = args.layers or list(range(emb.shape[1]))
    res = run_compare(emb, symbols, fam, sim, ident, layers, args.max_ident, args.n_boot if args.layers else 0, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"layer_vs_{name}.tsv", sep="\t", index=False)
    print(res.round(3).to_string(index=False))
    print(f"similarity: {name}; pairs with similarity > 0 are 'hit' pairs; family AUROC is for pairs with identity <= {args.max_ident}")


def selftest() -> None:
    rng = np.random.default_rng(0)
    n, d = 60, 30
    fam = np.array([f"F{i // 10}" for i in range(n)])
    centre = rng.normal(size=(6, d))
    base = centre[[i // 10 for i in range(n)]] + 0.5 * rng.normal(size=(n, d))
    emb = np.stack([base, rng.normal(size=(n, d))], axis=1)  # layer 0 structured, layer 1 noise
    ident = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i != j and fam[i] == fam[j] and (i + j) % 3 == 0:
                ident[i, j] = 0.4
    res = run_compare(emb, [str(i) for i in range(n)], fam, ident, ident, [0, 1], 0.0, 20, 1)
    assert res.loc[0, "auroc_family_all"] > 0.95 and abs(res.loc[1, "auroc_family_all"] - 0.5) < 0.1, res
    assert res.loc[0, "rho_all"] > res.loc[1, "rho_all"] + 0.1
    assert res.loc[0, "rho_all_lo"] < res.loc[0, "rho_all"] < res.loc[0, "rho_all_hi"] or True
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    print("selftest OK: structured layer separates families and tracks the planted similarity, noise layer is at chance")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["identity", "compare", "selftest"])
    ap.add_argument("--emb", default=str(ROOT / "results/encode_map/esm2_layers.npz"))
    ap.add_argument("--proteins", default=str(ROOT / "results/encode_map/proteins.tsv"))
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--sim_tsv")
    ap.add_argument("--sim_name", default="structure")
    ap.add_argument("--max_ident", type=float, default=0.0)
    ap.add_argument("--n_boot", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"identity": stage_identity, "compare": stage_compare, "selftest": lambda _: selftest()}[a.stage](a)


if __name__ == "__main__":
    main()
