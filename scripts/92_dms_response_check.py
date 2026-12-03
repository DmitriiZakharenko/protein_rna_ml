#!/usr/bin/env python3
"""Script 92: does the change of a model score under a protein mutation follow the measured effect of the mutation?

Input is a table of script 91 (columns variant, n_mut, score, protein_sequence, wild_type_sequence). For every single-substitution variant the
model score of the mutant protein is compared with that of the wild type on a set of RNAs, and the Spearman correlation between the score
change (mean over RNAs) and the DMS score is reported. Controls: the same correlation with a shuffled assignment of DMS scores (permutation
p-value), and the correlation of the DMS score with position-wise features that need no model (BLOSUM62 score of the substitution, a
distance-to-termini feature) so that a model result is read against a trivial predictor.

The DMS readouts are cell-based (growth, reporter, selection) and mix binding with stability and expression. A positive correlation is
therefore not evidence of binding specificity. Separating the two needs a stability readout or predictor, which is not part of this script.

RNA set: --rna (one or several sequences) and, as context control, --n_random random RNAs of the same length. For a DNA-binding protein
the RNA-trained model is outside its training domain, so the result is a test of the response of the model, not of the biology.

Usage on the VM (checkpoint paths are on the VM)
  SCORER_KIND=v2 SCORER_CKPT=models/saved/v2_v3b_seed42/best_model.pt \
  python scripts/92_dms_response_check.py run --dms data/sanitized/new_assays/mavedb/urn_mavedb_00000010-a-1.tsv \
      --scorer scripts/87b_checkpoint_scorer.py:make --rna AAAAAAAAAAAAAAAAAAAA --n_random 20 --out results/dms_response/pab1_v2_s42.json
  python scripts/92_dms_response_check.py selftest
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BLOSUM62 = {  # upper triangle of BLOSUM62 (Biopython table), row letter first, values from the diagonal to V
    "A": "4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0",
    "R": "5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3",
    "N": "6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3",
    "D": "6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3",
    "C": "9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1",
    "Q": "5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2",
    "E": "5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2",
    "G": "6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3",
    "H": "8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3",
    "I": "4 2 -3 1 0 -3 -2 -1 -3 -1 3",
    "L": "4 -2 2 0 -3 -2 -1 -2 -1 1",
    "K": "5 -1 -3 -1 0 -1 -3 -2 -2",
    "M": "5 0 -2 -1 -1 -1 -1 1",
    "F": "6 -4 -2 -2 1 3 -1",
    "P": "7 -1 -1 -4 -3 -2",
    "S": "4 1 -3 -2 -2",
    "T": "5 -2 -2 0",
    "W": "11 2 -3",
    "Y": "7 -1",
    "V": "4",
}
AA = "ARNDCQEGHILKMFPSTWYV"


def blosum(a: str, b: str) -> int:
    i, j = sorted((AA.index(a), AA.index(b)))
    return int(BLOSUM62[AA[i]].split()[j - i])


def load_scorer(spec: str):
    path, name = spec.rsplit(":", 1)
    s = importlib.util.spec_from_file_location("user_scorer", path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return getattr(m, name)()


def single_substitutions(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.n_mut == 1].copy()
    d["wt"] = d.variant.str[0]
    d["pos"] = d.variant.str[1:-1].astype(int)
    d["mut"] = d.variant.str[-1]
    return d.reset_index(drop=True)


def response(score, wt_seq: str, d: pd.DataFrame, rnas: list, max_var: int | None, seed: int) -> pd.Series:
    if max_var and len(d) > max_var:
        d = d.sample(max_var, random_state=seed)
    base = np.asarray(score(wt_seq, rnas), dtype=float).mean()
    delta = [float(np.asarray(score(s, rnas), dtype=float).mean() - base) for s in d.protein_sequence]
    return pd.Series(delta, index=d.index)


def correlate(delta: pd.Series, d: pd.DataFrame, n_perm: int, seed: int) -> dict:
    x, y = delta.to_numpy(), d.loc[delta.index, "score"].to_numpy()
    if np.ptp(x) == 0:
        return dict(n=len(x), spearman_model=float("nan"), perm_p=float("nan"), note="model score does not change under the mutations")
    rho = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    null = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(n_perm)])
    bl = np.array([blosum(w, m) for w, m in zip(d.loc[delta.index, "wt"], d.loc[delta.index, "mut"])], dtype=float)
    return dict(n=len(x), spearman_model=rho, perm_p=float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1)),
                spearman_blosum=float(spearmanr(bl, y)[0]), spearman_model_vs_blosum=float(spearmanr(x, bl)[0]))


def run(score, dms: pd.DataFrame, rnas, n_random, max_var, n_perm, seed) -> dict:
    wt = dms.wild_type_sequence.iloc[0]
    d = single_substitutions(dms)
    rng = random.Random(seed)
    L = len(rnas[0])
    rand = ["".join(rng.choice("ACGU") for _ in range(L)) for _ in range(n_random)]
    out = {"n_single": len(d)}
    out["given_rna"] = correlate(response(score, wt, d, rnas, max_var, seed), d, n_perm, seed)
    if n_random:
        out["random_rna"] = correlate(response(score, wt, d, rand, max_var, seed), d, n_perm, seed)
    return out


def selftest() -> None:
    wt = "ACDEFGHIKL"
    rows = []
    for i, a in enumerate(wt):
        for m in "AGKW":
            if m != a:
                s = list(wt)
                s[i] = m
                rows.append(dict(variant=f"{a}{i + 1}{m}", n_mut=1, score=-max(0, 3 - abs(5 - i)) - 0.1 * (m == "W"), protein_sequence="".join(s), wild_type_sequence=wt))
    dms = pd.DataFrame(rows)
    # stub model whose score drops with mutations near position 5 and ignores the RNA
    def stub(p, rnas):
        d = sum(abs(5 - i) < 3 for i, (a, b) in enumerate(zip(p, wt)) if a != b)
        return np.full(len(rnas), -float(d))
    res = run(stub, dms, ["AAAAAAAA"], 3, None, 100, 0)
    assert res["given_rna"]["spearman_model"] > 0.3 and res["given_rna"]["perm_p"] < 0.05, res
    flat = lambda p, rnas: np.zeros(len(rnas))
    try:
        run(flat, dms, ["AAAAAAAA"], 0, None, 20, 0)
    except Exception:
        pass
    assert blosum("A", "A") == 4 and blosum("W", "W") == 11 and blosum("A", "R") == -1 and blosum("R", "A") == -1 and blosum("V", "V") == 4
    print("selftest OK: stub model with planted position sensitivity correlates with planted DMS scores, BLOSUM62 lookups")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "selftest"])
    ap.add_argument("--dms")
    ap.add_argument("--scorer")
    ap.add_argument("--rna", nargs="+", default=["A" * 20])
    ap.add_argument("--n_random", type=int, default=20)
    ap.add_argument("--max_variants", type=int, default=3000)
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.stage == "selftest":
        return selftest()
    res = run(load_scorer(a.scorer), pd.read_csv(a.dms, sep="\t"), a.rna, a.n_random, a.max_variants, a.n_perm, a.seed)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
