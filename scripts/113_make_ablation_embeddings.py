#!/usr/bin/env python3
"""Script 113: drop-in embedding folders for the ablation "are the foundation-model embeddings needed?" (script 67 reads <emb_dir>/rna_rnafm.npz and prot_esm2.npz).

Hypothesis (RPIembeddor2 notes): the information of RNA-FM (or ESM-2) pre-training may not matter for diverse binding data. Test: train the same frozen-embedding head
(script 67, same data, seeds, hyper-parameters, probe) on replacement features of the same file format, then compare with the foundation-model run.
Replacements (same keys and row order as the original file, so script 67 runs unchanged, its layers take the input size from the file)
  rna  kmer    frequencies of all 1-, 2- and 3-mers (84 dims)
  rna  random  fixed random Gaussian vector per sequence (640 dims), carries only the identity of the sequence, control that a head can memorise sequences
  prot comp    amino-acid composition (20 dims) and dipeptide-class frequencies of the 3 classes hydrophobic, polar, charged (9 dims)
  prot random  fixed random Gaussian vector per sequence (1280 dims)
Decision rule (set before the run, 3 seeds, probe v2 of script 110 and v3b standard test): the foundation-model embedding is judged needed when the mean AUROC of the
original run exceeds that of the replacement by more than the larger of the two seed standard deviations and the cluster-bootstrap half width of the difference
(script 111) on the probe, otherwise it is not distinguishable from composition features. The random controls must give AUROC about 0.5 on the probe (pairs share the RNA, the
protein vector is new for test proteins).

Usage (VM, embeddings of script 66 in data/embeddings_v3b)
  python3 scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_rna_kmer --rna kmer
  python3 scripts/113_make_ablation_embeddings.py --src data/embeddings_v3b --dst data/embeddings_v3b_prot_comp --prot comp --data_dir data/generalized_v3b
  python3 scripts/113_make_ablation_embeddings.py selftest
"""
import argparse, hashlib, itertools, sys
from pathlib import Path
import numpy as np

AA_CLASS = {**{a: 0 for a in "AVILMFWC"}, **{a: 1 for a in "STNQGPYH"}, **{a: 2 for a in "DEKR"}}
AA = "ACDEFGHIKLMNPQRSTVWY"


def rna_kmer(seqs, ks=(1, 2, 3)):
    idx = {k: {"".join(p): i for i, p in enumerate(itertools.product("ACGU", repeat=k))} for k in ks}
    dim = sum(4 ** k for k in ks)
    out = np.zeros((len(seqs), dim), np.float32)
    for r, s in enumerate(seqs):
        s = s.upper().replace("T", "U")
        off = 0
        for k in ks:
            n = 0
            for i in range(len(s) - k + 1):
                j = idx[k].get(s[i:i + k])
                if j is not None:
                    out[r, off + j] += 1
                    n += 1
            if n:
                out[r, off:off + 4 ** k] /= n
            off += 4 ** k
    return out


def prot_comp(seqs):
    out = np.zeros((len(seqs), 29), np.float32)
    for r, s in enumerate(seqs):
        n = max(len(s), 1)
        for a in s:
            if a in AA:
                out[r, AA.index(a)] += 1
        out[r, :20] /= n
        for a, b in zip(s, s[1:]):
            if a in AA_CLASS and b in AA_CLASS:
                out[r, 20 + 3 * AA_CLASS[a] + AA_CLASS[b]] += 1
        out[r, 20:] /= max(n - 1, 1)
    return out


def random_vec(seqs, dim):
    out = np.zeros((len(seqs), dim), np.float32)
    for r, s in enumerate(seqs):
        seed = int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)
        out[r] = np.random.default_rng(seed).normal(size=dim)
    return out


def names_to_seq(data_dir, _cache={}):
    """Protein name -> sequence from the split tables (script 66 stores embeddings by protein name)."""
    import pandas as pd
    if data_dir not in _cache:
        m = {}
        for s in ("train", "val", "test"):
            d = pd.read_csv(Path(data_dir) / f"{s}.tsv", sep="\t", usecols=["protein_name", "protein_sequence"]).drop_duplicates("protein_name")
            m.update(dict(zip(d.protein_name, d.protein_sequence)))
        _cache[data_dir] = m
    return _cache[data_dir]


def selftest():
    k = rna_kmer(["ACGU", "AAAA"])
    assert k.shape == (2, 84) and abs(k[1, 0] - 1.0) < 1e-6 and abs(k[0, :4].sum() - 1) < 1e-6 and abs(k[1, 4:20].sum() - 1) < 1e-6
    c = prot_comp(["AAAA", "DEKR"])
    assert c.shape == (2, 29) and abs(c[0, 0] - 1) < 1e-6 and abs(c[1, 20:].sum() - 1) < 1e-6
    a, b = random_vec(["x", "y"], 8), random_vec(["x"], 8)
    assert np.allclose(a[0], b[0]) and not np.allclose(a[0], a[1])
    print("selftest ok")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--data_dir", default="data/generalized_v3b", help="split tables, needed for the protein replacements (names to sequences)")
    ap.add_argument("--rna", choices=["", "kmer", "random"], default="")
    ap.add_argument("--prot", choices=["", "comp", "random"], default="")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for fn, key, mode, fns in (("rna_rnafm.npz", "seqs", a.rna, {"kmer": rna_kmer, "random": lambda s: random_vec(s, 640)}),
                               ("prot_esm2.npz", "names", a.prot, {"comp": None, "random": lambda s: random_vec(s, 1280)})):
        z = np.load(src / fn, allow_pickle=True)
        if not mode:
            (dst / fn).unlink(missing_ok=True)
            (dst / fn).symlink_to((src / fn).resolve())
            continue
        keys = [str(x) for x in z[key]]
        if fn == "prot_esm2.npz":
            keys = [names_to_seq(a.data_dir)[k] for k in keys]
        f = fns[mode] or prot_comp
        np.savez(dst / fn, **{key: z[key], "emb": f(keys).astype(np.float16)})
        print(fn, "->", dst / fn, f(keys[:1]).shape)


if __name__ == "__main__":
    main()
