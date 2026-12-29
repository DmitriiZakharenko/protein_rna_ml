#!/usr/bin/env python3
"""Script 82: map of ENCODE TF ChIP-seq and eCLIP proteins in ESM-2 space.

Stages
  proteins  table of TF (ChIP-seq) and RBP (eCLIP) proteins with class flags, v3b split and family.
  embed     ESM-2 650M mean embedding of every protein for all 34 layers (GPU VM, sliding window above 1,022 residues).
  kmer      5-mer enrichment profile (log2 positives against GC-matched negatives, 1,024 values) per protein and assay from
            the TF ChIP-seq window table and the Skipper eCLIP window table (run where these tables are, the GPU VM).
  annot     facts per protein: UniProt keywords, Pfam domains and function, sequence features (length, composition, charge,
            C2H2 zinc-finger motifs, RGG motifs), number of ENCODE ChIP-seq and eCLIP experiments and cell lines.
  stats     per layer: nearest-neighbour agreement with the class label, cohesion of the proteins that have both
            assays, silhouette, each against a label-permutation null.
  kmerstats per layer: Spearman correlation between the centred cosine of two proteins and the similarity of their 5-mer
            profiles (Pearson r and Jaccard of the 50 most enriched 5-mers), by pair group, with a permutation p-value.
  map       2D PNG per layer and one self-contained interactive 3D page: rotation, zoom, search, click on a protein
            lists its nearest and farthest proteins with centred cosine, 5-mer profile r and Jaccard.
  patterns  comparisons: how well the embedding finds proteins with both assays, agreement with UniProt keywords, 5-mer
            profile similarity inside and between domain groups, pairs with similar profiles but distant embeddings.
  predict   ridge prediction of the centred 5-mer profile from the embedding, random 5-fold and leave-one-domain-group-out,
            against a permutation null, and the known-consensus control of the profiles.
  selftest  planted synthetic embeddings and profiles through all analysis stages and the page (no ESM, no data).

Class (from the chosen ChIP definition): tf = ChIP-seq only, rbp = eCLIP only, both = ChIP-seq and eCLIP.
ChIP definition: tf = ENCODE TF-annotated targets (list of the TF FASTA), broad = any target of the ENCODE TF ChIP-seq assay (GRCh38, released).
eCLIP = ENCODE eCLIP targets (GRCh38, released). Both lists are the tables results/encode_map/encode_{chip,eclip}_grch38.tsv (ENCODE API, 2026-11-26).
Centred cosine: embeddings are centred over proteins before the cosine, as in scripts/77 and 80. 5-mer profiles are centred over
proteins within each assay before r5 and the top-50 Jaccard, so that the shared promoter signature of ChIP-seq peaks is not counted.

Usage (project root)
  python scripts/82_encode_protein_map.py proteins
  python scripts/82_encode_protein_map.py embed          # GPU VM
  python scripts/82_encode_protein_map.py stats
  python scripts/82_encode_protein_map.py map --layers 0 18 22 26 33
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = "results/encode_map"
NL = 34
KM = 5
NK = 4 ** KM
NGC = 20
TOPK = 50


def resolve(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def read_fasta(path: Path) -> dict[str, tuple[str, str]]:
    out, name, acc, buf = {}, None, "", []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name:
                out[name] = (acc, "".join(buf))
            head = line[1:].split("|")
            name, acc, buf = head[0].upper(), (head[1] if len(head) > 1 else ""), []
        else:
            buf.append(line.strip())
    if name:
        out[name] = (acc, "".join(buf))
    return out


def stage_proteins(args) -> None:
    out = resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tf = read_fasta(resolve(args.tf_fasta))
    rbp = pd.read_csv(resolve(args.rbp_tsv), sep="\t")
    rbp["symbol"] = rbp.symbol.str.upper()
    rbp_seq = dict(zip(rbp.symbol, rbp.protein_sequence))
    rbp_acc = dict(zip(rbp.symbol, rbp.best_uniprot_accession))
    eclip = set(pd.read_csv(resolve(args.eclip_tsv), sep="\t").target.str.upper())
    chip_broad = set(pd.read_csv(resolve(args.chip_tsv), sep="\t").target.str.upper())
    split = pd.read_csv(resolve(args.split_map), sep="\t")
    exact = split.drop_duplicates("protein_name").set_index("protein_name")
    split["key"] = split.protein_name.str.upper()
    sp = split.drop_duplicates("key").set_index("key")

    def lookup(s: str, col: str) -> str:
        if s in exact.index:
            return exact.loc[s, col]
        return sp.loc[s, col] if s in sp.index else ""
    rows = []
    for s in sorted(set(tf) | set(rbp_seq)):
        seq = rbp_seq.get(s) or tf[s][1]
        acc = rbp_acc.get(s) or tf[s][0]
        differs = bool(s in tf and s in rbp_seq and tf[s][1] != rbp_seq[s])
        rows.append(dict(symbol=s, accession=acc, length=len(seq), sequence=seq, chip_tf=s in tf, chip_broad=s in chip_broad,
                         eclip=s in eclip, seq_differs=differs,
                         v3_split=lookup(s, "split"), family=lookup(s, "family")))
    df = pd.DataFrame(rows)
    for d, col in (("tf", "chip_tf"), ("broad", "chip_broad")):
        df["class_" + d] = np.where(df[col] & df.eclip, "both", np.where(df[col], "tf", "rbp"))
    df.to_csv(out / "proteins.tsv", sep="\t", index=False)
    print(f"{len(df)} proteins: TF-annotated ChIP {int(df.chip_tf.sum())}, eCLIP {int(df.eclip.sum())}, "
          f"both (TF-annotated) {int((df.class_tf == 'both').sum())}, both (broad ChIP) {int((df.class_broad == 'both').sum())}, "
          f"sequence differs between sources {int(df.seq_differs.sum())}")


WINDOW, STRIDE = 1022, 511


def embed_mean(model, converter, seq: str, device, layers: list[int]) -> np.ndarray:
    """Mean over residues of the per-residue average over overlapping windows (same rule as scripts/80), shape (layers, 1280)."""
    import torch
    n = len(seq)
    starts = list(range(0, max(1, n - WINDOW) + 1, STRIDE))
    if starts[-1] + WINDOW < n:
        starts.append(n - WINDOW)
    cnt = np.zeros(n, dtype=np.float32)
    for s in starts:
        cnt[s:s + min(WINDOW, n - s)] += 1
    total = np.zeros((len(layers), 1280), dtype=np.float64)
    for s in starts:
        w = seq[s:s + WINDOW]
        _, _, tok = converter([("p", w)])
        with torch.no_grad():
            rep = model(tok.to(device), repr_layers=layers)["representations"]
        c = cnt[s:s + len(w), None]
        for k, L in enumerate(layers):
            total[k] += (rep[L][0, 1:len(w) + 1].float().cpu().numpy() / c).sum(axis=0)
    return (total / n).astype(np.float32)


def stage_embed(args) -> None:
    import torch
    import esm
    out = resolve(args.out_dir)
    df = pd.read_csv(out / "proteins.tsv", sep="\t")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    conv = alphabet.get_batch_converter()
    layers = list(range(NL))
    emb = np.full((len(df), NL, 1280), np.nan, dtype=np.float32)
    skipped, t0 = [], time.time()
    for i, r in enumerate(df.itertuples()):
        if r.length > args.max_len:
            skipped.append(r.symbol)
            continue
        emb[i] = embed_mean(model, conv, r.sequence, device, layers)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(df)}  {time.time() - t0:.0f}s", flush=True)
    np.savez(out / "esm2_layers.npz", emb=emb.astype(np.float16), symbols=df.symbol.to_numpy(dtype=object))
    print(f"saved {len(df) - len(skipped)} proteins x {NL} layers, skipped above {args.max_len} residues: {skipped}")


def centred_cosine(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(0, keepdims=True)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return x @ x.T


def nn_agreement(c: np.ndarray, lab: np.ndarray) -> float:
    c = c.copy()
    np.fill_diagonal(c, -np.inf)
    nn = c.argmax(1)
    return float((lab[nn] == lab).mean())


def cohesion(c: np.ndarray, idx: np.ndarray) -> float:
    sub = c[np.ix_(idx, idx)]
    return float(sub[np.triu_indices(len(idx), k=1)].mean())


def layer_stats(emb: np.ndarray, lab: np.ndarray, known: np.ndarray, n_perm: int, rng, fam: np.ndarray | None) -> dict:
    from sklearn.metrics import silhouette_score
    c = centred_cosine(emb)
    both = np.where(lab == "both")[0]
    res = {}
    obs = nn_agreement(c, lab)
    null = [nn_agreement(c, rng.permutation(lab)) for _ in range(n_perm)]
    res.update(nn_class=obs, nn_class_null=float(np.mean(null)), nn_class_p=(1 + sum(x >= obs for x in null)) / (n_perm + 1))
    if len(set(lab)) > 1:
        d = np.clip(1 - c, 0, None)
        np.fill_diagonal(d, 0)
        res["silhouette_class"] = float(silhouette_score(d, lab, metric="precomputed"))
    if len(both) >= 3:
        o = cohesion(c, both)
        nl = [cohesion(c, rng.choice(len(lab), len(both), replace=False)) for _ in range(n_perm)]
        res.update(both_cohesion=o, both_cohesion_null=float(np.mean(nl)), both_cohesion_z=(o - np.mean(nl)) / max(np.std(nl), 1e-9),
                   both_cohesion_p=(1 + sum(x >= o for x in nl)) / (n_perm + 1))
    if fam is not None and known.sum() > 20:
        k = np.where(known)[0]
        ck = c[np.ix_(k, k)]
        f = fam[k]
        o = nn_agreement(ck, f)
        nl = [nn_agreement(ck, rng.permutation(f)) for _ in range(n_perm)]
        res.update(nn_family=o, nn_family_null=float(np.mean(nl)), nn_family_p=(1 + sum(x >= o for x in nl)) / (n_perm + 1))
    return res


def load_for_stats(out: Path, chip_def: str):
    f = out / "proteins_annot.tsv" if (out / "proteins_annot.tsv").exists() else out / "proteins.tsv"
    df = pd.read_csv(f, sep="\t").fillna("")
    z = np.load(out / "esm2_layers.npz", allow_pickle=True)
    emb = z["emb"].astype(np.float32)
    assert list(z["symbols"]) == list(df.symbol), "proteins.tsv and esm2_layers.npz differ, rerun the embed stage"
    ok = ~np.isnan(emb[:, 0, 0])
    return df[ok].reset_index(drop=True), emb[ok]


def run_stats(df: pd.DataFrame, emb: np.ndarray, chip_def: str, n_perm: int, seed: int, layers: list[int]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lab = df["class_" + chip_def].to_numpy()
    fam = df.family.to_numpy()
    known = (fam != "") & (fam != "other")
    rows = []
    for L in layers:
        r = layer_stats(emb[:, L], lab, known, n_perm, rng, fam)
        r["layer"] = L
        rows.append(r)
        print(f"  layer {L:2d}: nn_class {r['nn_class']:.3f} (null {r['nn_class_null']:.3f}, p {r['nn_class_p']:.3f})"
              + (f", both_cohesion z {r['both_cohesion_z']:.2f}" if "both_cohesion_z" in r else ""), flush=True)
    return pd.DataFrame(rows).set_index("layer").reset_index()


def stage_stats(args) -> None:
    out = resolve(args.out_dir)
    df, emb = load_for_stats(out, args.chip_def)
    print(f"{len(df)} proteins, class counts {df['class_' + args.chip_def].value_counts().to_dict()}")
    res = run_stats(df, emb, args.chip_def, args.n_perm, args.seed, list(range(NL)))
    res.to_csv(out / f"layer_stats_{args.chip_def}.tsv", sep="\t", index=False)
    plot_stats(res, out / f"layer_stats_{args.chip_def}.png")
    print("saved", out / f"layer_stats_{args.chip_def}.tsv")


def plot_stats(res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(res.layer, res.nn_class, label="observed")
    ax[0].plot(res.layer, res.nn_class_null, "--", label="label permutation")
    ax[0].set_xlabel("ESM-2 layer")
    ax[0].set_ylabel("nearest neighbour has the same class")
    ax[0].legend()
    if "both_cohesion_z" in res:
        ax[1].plot(res.layer, res.both_cohesion_z)
        ax[1].axhline(0, color="grey", lw=0.8)
        ax[1].set_ylabel("cohesion of proteins with ChIP-seq and eCLIP (z)")
        ax[1].set_xlabel("ESM-2 layer")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


LUT = np.full(256, -1, dtype=np.int16)
for _i, _ch in enumerate("ACGU"):
    LUT[ord(_ch)] = _i
LUT[ord("T")] = 3


def kmer_counts(seq: str):
    a = LUT[np.frombuffer(seq.upper().encode(), dtype=np.uint8)].astype(np.int32)
    n = len(a)
    if n < KM:
        return None, 0.0
    m = n - KM + 1
    idx = np.zeros(m, dtype=np.int32)
    bad = np.zeros(m, dtype=bool)
    for j in range(KM):
        seg = a[j:j + m]
        idx = idx * 4 + seg
        bad |= seg < 0
    gc = float(((a == 1) | (a == 2)).sum()) / n
    return np.bincount(idx[~bad], minlength=NK).astype(np.float32), gc


def profile_from_counts(cnt, nseq, min_pos: int):
    pos_b, neg_b = nseq[1], nseq[0]
    keep = (pos_b > 0) & (neg_b > 0)
    npos = float(pos_b.sum())
    if npos < min_pos or pos_b[keep].sum() < 0.9 * npos:
        return None
    pos = cnt[1][keep].sum(0)
    w = pos_b[keep] / neg_b[keep]
    neg = (cnt[0][keep] * w[:, None]).sum(0)
    p = (pos + 0.5) / (pos.sum() + 0.5 * NK)
    q = (neg + 0.5) / (neg.sum() + 0.5 * NK)
    return np.log2(p / q).astype(np.float32), int(npos), float(pos_b[keep].sum() / npos)


import re

REPEAT_RES = [re.compile(r"(.{%d})\1{%d,}" % (p, -(-16 // p) - 1)) for p in range(1, 7)]


def has_repeat(seq: str) -> bool:
    """Tandem repeat of a 1 to 6 nt unit that covers at least 16 nt (microsatellite, poly-A, satellite units such as GGAAU)."""
    return any(r.search(seq) for r in REPEAT_RES)


def accumulate(acc: dict, df: pd.DataFrame, assay: str, mask: bool = False, cells=None, stats=None) -> None:
    cells = cells if cells is not None else [None] * len(df)
    for name, seq, lab, cell in zip(df.protein_name.to_numpy(), df.rna_sequence.to_numpy(), df.binding_label.to_numpy(), cells):
        if mask:
            rep_ = has_repeat(seq.upper())
            if stats is not None:
                stats[0] += 1
                stats[1] += int(rep_)
            if rep_:
                continue
        c, gc = kmer_counts(seq)
        if c is None:
            continue
        key = (str(name).upper(), assay if cell is None else f"{assay}|{cell}")
        if key not in acc:
            acc[key] = (np.zeros((2, NGC, NK), np.float32), np.zeros((2, NGC), np.float64))
        b = min(int(gc * NGC), NGC - 1)
        y = 1 if lab else 0
        acc[key][0][y, b] += c
        acc[key][1][y, b] += 1


def stage_kmer(args) -> None:
    out = resolve(args.out_dir)
    acc: dict = {}
    t0 = time.time()
    stats = [0, 0]
    for chunk in pd.read_csv(resolve(args.tf_pairs), sep="\t", usecols=["protein_name", "rna_sequence", "binding_label", "neg_type", "dataset_source"], chunksize=200000):
        chunk = chunk[(chunk.binding_label == 1) | (chunk.neg_type == "gc")]
        accumulate(acc, chunk, "chip", args.mask_repeats, chunk.dataset_source.str.replace("chip_", "", regex=False).to_numpy() if args.by_cell else None, stats)
        print(f"  chip rows so far, {len(acc)} keys, {time.time() - t0:.0f}s", flush=True)
    for chunk in pd.read_csv(resolve(args.eclip_pairs), sep="\t", usecols=["protein_name", "rna_sequence", "binding_label", "cell_line"], chunksize=100000):
        accumulate(acc, chunk, "eclip", args.mask_repeats, chunk.cell_line.to_numpy() if args.by_cell else None, stats)
        print(f"  eclip rows so far, {len(acc)} keys, {time.time() - t0:.0f}s", flush=True)
    keys, prof, npos, cover = [], [], [], []
    for (name, assay), (cnt, ns) in sorted(acc.items()):
        r = profile_from_counts(cnt, ns, args.min_pos)
        if r is None:
            continue
        keys.append(f"{name}|{assay}")
        prof.append(r[0])
        npos.append(r[1])
        cover.append(r[2])
    out.mkdir(parents=True, exist_ok=True)
    if args.mask_repeats:
        print(f"windows with a tandem repeat removed: {stats[1]} of {stats[0]} ({100 * stats[1] / max(stats[0], 1):.1f}%)")
    np.savez(out / args.out_name, keys=np.array(keys, dtype=object), profiles=np.stack(prof), npos=np.array(npos), coverage=np.array(cover))
    n_chip = sum(k.split("|")[1] == "chip" for k in keys)
    print(f"saved {out / args.out_name}: {len(keys)} profiles, chip {n_chip}, eclip {len(keys) - n_chip}, min positives {args.min_pos}")


def kmer_similarity(prof: np.ndarray):
    z = prof - prof.mean(1, keepdims=True)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    r = z @ z.T
    b = np.zeros(prof.shape, dtype=np.float32)
    np.put_along_axis(b, np.argsort(-prof, axis=1)[:, :TOPK], 1.0, axis=1)
    inter = b @ b.T
    return r, inter / (2 * TOPK - inter)


def kmer_str(i: int) -> str:
    return "".join("ACGU"[(int(i) >> (2 * (KM - 1 - p))) & 3] for p in range(KM))


def load_kmer(out: Path, centre: bool = True, name: str = "kmer_profiles.npz"):
    f = out / name
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    keys, prof = [str(k) for k in z["keys"]], z["profiles"].astype(np.float32)
    return keys, centre_by_assay(keys, prof) if centre else prof


def centre_by_assay(keys: list[str], prof: np.ndarray) -> np.ndarray:
    """Subtract the mean profile of the assay (ChIP-seq or eCLIP) so that the signature shared by all proteins of an assay,
    for example the CpG-rich promoter context of ChIP-seq peaks, does not count as similarity."""
    prof = prof.copy()
    assay = np.array(["|".join(k.split("|")[1:]) for k in keys])
    for a in set(assay):
        prof[assay == a] -= prof[assay == a].mean(0, keepdims=True)
    return prof


def rank_rho(a: np.ndarray, rb: np.ndarray) -> float:
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(a), rb)[0, 1])


def mantel(A: np.ndarray, B: np.ndarray, mask: np.ndarray, square: bool, n_perm: int, rng):
    from scipy.stats import rankdata
    rb = rankdata(B[mask])
    rho = rank_rho(A[mask], rb)
    ge = 0
    for _ in range(n_perm):
        p = rng.permutation(A.shape[0])
        Ap = A[np.ix_(p, p)] if square else A[p, :]
        ge += abs(rank_rho(Ap[mask], rb)) >= abs(rho)
    return rho, (ge + 1) / (n_perm + 1)


def kmer_stats(df: pd.DataFrame, emb: np.ndarray, kmer, layers: list[int], n_perm: int, seed: int) -> pd.DataFrame:
    keys, prof = kmer
    R, J = kmer_similarity(prof)
    sym = {s: i for i, s in enumerate(df.symbol)}
    item = [(k.split("|")[0], k.split("|")[1], t) for t, k in enumerate(keys) if k.split("|")[0] in sym]
    ts = np.array([x[2] for x in item])
    pi = np.array([sym[x[0]] for x in item])
    assay = np.array([x[1] for x in item])
    rng = np.random.default_rng(seed)
    rows = []
    for L in layers:
        C = centred_cosine(emb[:, L])[np.ix_(pi, pi)]
        for g, (a1, a2) in {"chip-chip": ("chip", "chip"), "eclip-eclip": ("eclip", "eclip"), "chip-eclip": ("chip", "eclip")}.items():
            i1, i2 = np.where(assay == a1)[0], np.where(assay == a2)[0]
            if len(i1) < 8 or len(i2) < 8:
                continue
            square = a1 == a2
            A = C[np.ix_(i1, i2)]
            same = pi[i1][:, None] == pi[i2][None, :]
            mask = (np.triu(np.ones(A.shape, bool), 1) if square else np.ones(A.shape, bool)) & ~same
            for tname, S in (("pearson_5mer", R), ("jaccard_top50", J)):
                B = S[np.ix_(ts[i1], ts[i2])]
                rho, p = mantel(A, B, mask, square, n_perm, rng)
                rows.append(dict(layer=L, group=g, target=tname, rho=rho, p=p, n_pairs=int(mask.sum())))
        print(f"  layer {L:2d} done", flush=True)
    return pd.DataFrame(rows)


def dual_test(keys, kmer_r, n_perm: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    chip = {k.split("|")[0]: t for t, k in enumerate(keys) if k.endswith("|chip")}
    ecl = {k.split("|")[0]: t for t, k in enumerate(keys) if k.endswith("|eclip")}
    both = sorted(set(chip) & set(ecl))
    if len(both) < 3:
        return {}
    obs = float(np.mean([kmer_r[chip[s], ecl[s]] for s in both]))
    cs, es = list(chip), list(ecl)
    null = []
    for _ in range(n_perm):
        a = rng.choice(len(cs), len(both), replace=False)
        b = rng.choice(len(es), len(both), replace=False)
        null.append(np.mean([kmer_r[chip[cs[x]], ecl[es[y]]] for x, y in zip(a, b) if cs[x] != es[y]]))
    return dict(n_both=len(both), mean_r_same_protein=obs, null_mean=float(np.mean(null)), z=(obs - np.mean(null)) / max(np.std(null), 1e-9),
                p=(1 + sum(x >= obs for x in null)) / (n_perm + 1))


def stage_kmerstats(args) -> None:
    out = resolve(args.out_dir)
    df, emb = load_for_stats(out, args.chip_def)
    kmer = load_kmer(out, name=args.kmer_file)
    if kmer is None:
        raise SystemExit(f"{args.kmer_file} not found, run the kmer stage first")
    res = kmer_stats(df, emb, kmer, list(range(NL)), args.n_perm, args.seed)
    res.to_csv(out / f"kmer_layer_stats{args.suffix}.tsv", sep="\t", index=False)
    R, _ = kmer_similarity(kmer[1])
    d = dual_test(kmer[0], R, 1000, args.seed)
    (out / f"kmer_dual_test{args.suffix}.json").write_text(json.dumps(d, indent=1))
    print("dual test (same protein, ChIP profile against eCLIP profile):", d)
    plot_kmer_stats(res, out / f"kmer_layer_stats{args.suffix}.png")
    print("saved", out / f"kmer_layer_stats{args.suffix}.tsv")


def plot_kmer_stats(res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = sorted(res.target.unique())
    fig, ax = plt.subplots(1, len(tg), figsize=(5 * len(tg), 3.6), squeeze=False)
    for k, tname in enumerate(tg):
        for g, d in res[res.target == tname].groupby("group"):
            ax[0][k].plot(d.layer, d.rho, label=g)
        ax[0][k].axhline(0, color="grey", lw=0.8)
        ax[0][k].set_title(tname)
        ax[0][k].set_xlabel("ESM-2 layer")
        ax[0][k].set_ylabel("Spearman: centred cosine vs profile similarity")
        ax[0][k].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



PFAM_GROUPS = {
    "RRM": {"PF00076", "PF14259", "PF13893"},
    "KH": {"PF00013", "PF07650"},
    "C2H2 zinc finger": {"PF00096", "PF13912", "PF13465"},
    "Homeobox": {"PF00046"},
    "bHLH": {"PF00010"},
    "bZIP": {"PF00170", "PF07716"},
    "Forkhead": {"PF00250"},
    "ETS": {"PF00178"},
    "HMG box": {"PF00505", "PF09011"},
    "Nuclear receptor": {"PF00104", "PF00105"},
    "GATA": {"PF00320"},
}
GROUP_ORDER = list(PFAM_GROUPS)


def domain_group(pfam: str) -> str:
    ids = set(x for x in str(pfam).split(";") if x)
    if not ids:
        return "no Pfam entry"
    for g in GROUP_ORDER:
        if ids & PFAM_GROUPS[g]:
            return g
    return "other Pfam"


def seq_features(seq: str) -> dict:
    import re
    n = len(seq)
    c = {a: seq.count(a) for a in "GSYQNKRDE"}
    return dict(zf_c2h2=len(re.findall(r"C.{2,4}C.{12}H.{3,5}H", seq)), rgg=seq.count("RGG"),
                frac_gsyqn=round(sum(c[a] for a in "GSYQN") / n, 4), frac_kr=round((c["K"] + c["R"]) / n, 4),
                frac_de=round((c["D"] + c["E"]) / n, 4), net_charge=round((c["K"] + c["R"] - c["D"] - c["E"]) / n, 4))


def fetch_uniprot(accs: list[str], batch: int = 50) -> pd.DataFrame:
    import urllib.parse
    import urllib.request
    rows = []
    for i in range(0, len(accs), batch):
        part = accs[i:i + batch]
        url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
            {"format": "tsv", "fields": "accession,gene_primary,protein_name,keyword,xref_pfam,go_f,length",
             "query": "accession:(" + " OR ".join(part) + ")"})
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"})
                txt = urllib.request.urlopen(req, timeout=90).read().decode()
                break
            except Exception as e:
                wait = 20 * (attempt + 1)
                print(f"  batch {i // batch} failed ({e}), retry in {wait}s", flush=True)
                time.sleep(wait)
        else:
            raise SystemExit("UniProt batch failed repeatedly")
        lines = txt.strip().split("\n")
        rows += [l.split("\t") for l in lines[1:]]
        print(f"  UniProt {min(i + batch, len(accs))}/{len(accs)}", flush=True)
        time.sleep(0.5)
    return pd.DataFrame(rows, columns=["accession", "gene_primary", "up_protein_name", "up_keywords", "up_pfam", "up_go_f", "up_length"])


def stage_annot(args) -> None:
    out = resolve(args.out_dir)
    df = pd.read_csv(out / "proteins.tsv", sep="\t").fillna({"family": "", "v3_split": ""})
    cache = out / "uniprot_annotations.tsv"
    if cache.exists() and not args.refresh:
        up = pd.read_csv(cache, sep="\t", dtype=str).fillna("")
    else:
        up = fetch_uniprot(sorted(set(df.accession.dropna())))
        up.to_csv(cache, sep="\t", index=False)
    up = up.drop_duplicates("accession")
    m = df.merge(up, on="accession", how="left").fillna({c: "" for c in up.columns if c != "accession"})
    m["annot_missing"] = m.up_protein_name == ""
    kw = m.up_keywords.str.split(";")
    m["kw_rna"] = kw.apply(lambda k: "RNA-binding" in k)
    m["kw_dna"] = kw.apply(lambda k: "DNA-binding" in k)
    m["kw_tfreg"] = kw.apply(lambda k: "Transcription regulation" in k)
    m["kw_zinc_finger"] = kw.apply(lambda k: "Zinc-finger" in k)
    m["domain_group"] = m.up_pfam.apply(domain_group)
    feats = pd.DataFrame([seq_features(s) for s in m.sequence])
    m = pd.concat([m.drop(columns=["sequence"]), feats], axis=1)
    for name, f, col in (("chip", args.chip_tsv, "chip"), ("eclip", args.eclip_tsv, "eclip")):
        e = pd.read_csv(resolve(f), sep="\t")
        e["target"] = e.target.str.upper()
        g = e.groupby("target")
        m[f"n_{col}_exp"] = m.symbol.map(g.size()).fillna(0).astype(int)
        m[f"{col}_cells"] = m.symbol.map(g.cell.agg(lambda c: ";".join(sorted(set(c))))).fillna("")
    m.to_csv(out / "proteins_annot.tsv", sep="\t", index=False)
    print(f"{len(m)} proteins, UniProt entries missing for {int(m.annot_missing.sum())}; domain groups: {m.domain_group.value_counts().to_dict()}")


def auroc_ci(y: np.ndarray, s: np.ndarray, rng, n_boot: int = 200):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, s)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    bs = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        bs.append(roc_auc_score(y[i], s[i]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rbp_likeness(C: np.ndarray, is_rbp: np.ndarray, is_tf: np.ndarray) -> np.ndarray:
    n = len(C)
    C = C.copy()
    np.fill_diagonal(C, 0)
    nr = is_rbp.sum() - is_rbp.astype(int)
    nt = is_tf.sum() - is_tf.astype(int)
    return (C[:, is_rbp].sum(1) / np.maximum(nr, 1)) - (C[:, is_tf].sum(1) / np.maximum(nt, 1))


def run_patterns(df: pd.DataFrame, emb: np.ndarray, kmer, layers: list[int], seed: int, n_perm: int):
    from scipy.stats import fisher_exact
    rng = np.random.default_rng(seed)
    res = {}
    cls = df.class_broad.to_numpy()
    is_rbp, is_tf = cls == "rbp", cls == "tf"
    eval_mask = (cls == "both") | is_tf
    y = (cls[eval_mask] == "both").astype(int)
    rows = []
    for L in layers:
        s = rbp_likeness(centred_cosine(emb[:, L]), is_rbp, is_tf)[eval_mask]
        a, lo, hi = auroc_ci(y, s, rng)
        rows.append(dict(layer=L, auroc=a, ci_lo=lo, ci_hi=hi))
    res["rbp_likeness_auroc"] = pd.DataFrame(rows)
    base = {}
    for name, s in (("UniProt RNA-binding keyword", df.kw_rna.astype(float).to_numpy()), ("length", df.length.to_numpy().astype(float)),
                    ("fraction G,S,Y,Q,N", df.frac_gsyqn.to_numpy()), ("fraction K,R", df.frac_kr.to_numpy())):
        a, lo, hi = auroc_ci(y, s[eval_mask], rng)
        base[name] = dict(auroc=a, ci_lo=lo, ci_hi=hi)
    res["baselines_auroc"] = base
    # dual-function test inside the RBPs: proteins with ChIP-seq (both) against RBPs without it
    m2 = (cls == "both") | is_rbp
    y2 = (cls[m2] == "both").astype(int)
    rows2 = []
    for L in layers:
        s = (-rbp_likeness(centred_cosine(emb[:, L]), is_rbp, is_tf))[m2]
        a, lo, hi = auroc_ci(y2, s, rng)
        rows2.append(dict(layer=L, auroc=a, ci_lo=lo, ci_hi=hi))
    res["tf_likeness_in_rbps_auroc"] = pd.DataFrame(rows2)
    base2 = {}
    for name, s in (("UniProt DNA-binding keyword", df.kw_dna.astype(float).to_numpy()), ("UniProt transcription regulation keyword", df.kw_tfreg.astype(float).to_numpy()),
                    ("length", df.length.to_numpy().astype(float)), ("fraction G,S,Y,Q,N", df.frac_gsyqn.to_numpy())):
        a, lo, hi = auroc_ci(y2, s[m2], rng)
        base2[name] = dict(auroc=a, ci_lo=lo, ci_hi=hi)
    res["baselines_in_rbps_auroc"] = base2
    best = int(res["rbp_likeness_auroc"].sort_values("auroc").iloc[-1].layer)
    sc = rbp_likeness(centred_cosine(emb[:, best]), is_rbp, is_tf)
    cand = df[is_tf].assign(score=sc[is_tf]).sort_values("score", ascending=False).head(25)
    res["candidates_layer"] = best
    res["candidates"] = cand[["symbol", "score", "domain_group", "kw_rna", "kw_dna", "n_chip_exp", "n_eclip_exp", "up_protein_name"]]
    ct = [[int(((cls == "both") & df.kw_rna).sum()), int(((cls == "both") & ~df.kw_rna).sum())],
          [int((is_tf & df.kw_rna).sum()), int((is_tf & ~df.kw_rna).sum())]]
    res["keyword_contingency"] = dict(both_rna=ct[0], tf_only_rna=ct[1], fisher_p=float(fisher_exact(ct)[1]), odds_ratio=float(fisher_exact(ct)[0]))
    if kmer is not None:
        keys, prof = kmer
        R, J = kmer_similarity(prof)
        sym = {s: i for i, s in enumerate(df.symbol)}
        it = [(k.split("|")[0], k.split("|")[1], t) for t, k in enumerate(keys) if k.split("|")[0] in sym]
        ts = np.array([x[2] for x in it])
        pi = np.array([sym[x[0]] for x in it])
        asy = np.array([x[1] for x in it])
        grp = df.domain_group.to_numpy()[pi]
        known = ~np.isin(grp, ["no Pfam entry", "other Pfam"])
        rows = []
        for L in (0, best):
            C = centred_cosine(emb[:, L])[np.ix_(pi, pi)]
            Rm = R[np.ix_(ts, ts)]
            iu = np.triu_indices(len(it), 1)
            diff = pi[iu[0]] != pi[iu[1]]
            same_g = (grp[iu[0]] == grp[iu[1]]) & known[iu[0]] & known[iu[1]]
            c, r = C[iu], Rm[iu]
            from scipy.stats import spearmanr
            for name, m in (("same domain group", diff & same_g), ("different domain group", diff & ~same_g & known[iu[0]] & known[iu[1]])):
                rows.append(dict(layer=L, pairs=name, n=int(m.sum()), mean_r5=float(r[m].mean()), spearman_cos_vs_r5=float(spearmanr(c[m], r[m])[0])))
        res["family_profile"] = pd.DataFrame(rows)
        # permutation of group labels over proteins for the mean-r5 gap (layer independent)
        gap = lambda gl: float(Rm[iu][(diff & (gl[iu[0]] == gl[iu[1]]) & known[iu[0]] & known[iu[1]])].mean()
                              - Rm[iu][(diff & (gl[iu[0]] != gl[iu[1]]) & known[iu[0]] & known[iu[1]])].mean())
        og = gap(grp)
        nl = []
        for _ in range(n_perm):
            pg = grp.copy()
            kk = np.where(known)[0]
            pg[kk] = pg[rng.permutation(kk)]
            nl.append(gap(pg))
        res["family_gap"] = dict(observed=og, null_mean=float(np.mean(nl)), p=(1 + sum(abs(x) >= abs(og) for x in nl)) / (n_perm + 1))
        C = centred_cosine(emb[:, best])[np.ix_(pi, pi)]
        Rm = R[np.ix_(ts, ts)]
        iu = np.triu_indices(len(it), 1)
        ok = pi[iu[0]] != pi[iu[1]]
        c, r = C[iu][ok], Rm[iu][ok]
        a0, a1 = iu[0][ok], iu[1][ok]
        lo_cos = np.percentile(c, 25)
        idx = np.where(c < lo_cos)[0]
        top = idx[np.argsort(-r[idx])[:15]]
        conv = pd.DataFrame(dict(a=[f"{it[a0[k]][0]} ({it[a0[k]][1]})" for k in top], b=[f"{it[a1[k]][0]} ({it[a1[k]][1]})" for k in top],
                                 cos=c[top].round(3), r5=r[top].round(3), group_a=grp[a0[top]], group_b=grp[a1[top]]))
        res["convergent_pairs"] = conv
        res["convergent_layer"] = best
    return res



MOTIF_CONTROLS = {
    "GATA1": ["TGATAA", "AGATAA", "TGATAG", "AGATAG"], "MAX": ["CACGTG"], "MYC": ["CACGTG"], "USF1": ["CACGTG"], "USF2": ["CACGTG"],
    "JUN": ["TGACTCA"], "JUNB": ["TGACTCA"], "JUND": ["TGACTCA"], "FOS": ["TGACTCA"], "FOSL1": ["TGACTCA"],
    "CEBPB": ["TTGCGCAA", "ATTGCGCAAT"], "CEBPA": ["TTGCGCAA"], "NFYA": ["CCAAT"], "NFYB": ["CCAAT"], "ELK1": ["CCGGAA"], "GABPA": ["CCGGAAGT"],
    "ETS1": ["CCGGAAGT"], "SPI1": ["GAGGAAGTG"], "SP1": ["GGGGCGGGG"], "YY1": ["GCCATCTT", "GCCATGTT"], "NRF1": ["GCGCATGCGC"],
    "ATF3": ["TGACGTCA"], "CREB1": ["TGACGTCA"], "TCF7L2": ["CTTTGAA"], "ZBTB33": ["CTGCGCGC"], "RFX5": ["GTTGCC"], "IRF1": ["AAGTGA"],
}


def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGU", "UGCA"))[::-1]


def motif_controls(keys: list[str], ctr: np.ndarray, topn: int = 20) -> pd.DataFrame:
    rows = []
    for sym, cons in MOTIF_CONTROLS.items():
        k = f"{sym}|chip"
        if k not in keys:
            continue
        kms = set()
        for c in cons:
            c = c.replace("T", "U")
            for s in (c, revcomp(c)):
                kms |= {s[i:i + KM] for i in range(len(s) - KM + 1)}
        order = np.argsort(-ctr[keys.index(k)])
        ranks = {kmer_str(j): r + 1 for r, j in enumerate(order)}
        best = min(ranks[x] for x in kms)
        rows.append(dict(tf=sym, consensus=cons[0], best_rank_of_consensus_5mer=best, in_top20=best <= topn, top5=" ".join(kmer_str(j) for j in order[:5])))
    return pd.DataFrame(rows)


def predict_profiles(emb: np.ndarray, df: pd.DataFrame, keys, prof: np.ndarray, assay: str, layers: list[int], seed: int, n_perm: int = 100, alpha: float = 1000.0):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, LeaveOneGroupOut
    sym = {s: i for i, s in enumerate(df.symbol)}
    it = [(k.split("|")[0], t) for t, k in enumerate(keys) if k.endswith("|" + assay) and k.split("|")[0] in sym]
    pi = np.array([sym[s] for s, _ in it])
    Y = prof[[t for _, t in it]]
    grp = df.domain_group.to_numpy()[pi]
    cnt = pd.Series(grp).value_counts()
    keep_groups = set(cnt[cnt >= 5].index) - {"no Pfam entry"}
    rng = np.random.default_rng(seed)

    def per_protein_r(P, Yt):
        a = P - P.mean(1, keepdims=True)
        b = Yt - Yt.mean(1, keepdims=True)
        return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)

    def cv(X, Yt, splits):
        pred = np.zeros_like(Yt)
        got = np.zeros(len(Yt), dtype=bool)
        for tr, te in splits:
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            m = Ridge(alpha=alpha).fit((X[tr] - mu) / sd, Yt[tr])
            pred[te] = m.predict((X[te] - mu) / sd)
            got[te] = True
        return per_protein_r(pred[got], Yt[got]).mean(), got.sum()

    rows = []
    for L in layers:
        X = emb[pi, L]
        rnd = list(KFold(5, shuffle=True, random_state=seed).split(X))
        logo = [(tr, te) for tr, te in LeaveOneGroupOut().split(X, groups=grp) if grp[te[0]] in keep_groups]
        r_rnd, n_rnd = cv(X, Y, rnd)
        r_grp, n_grp = cv(X, Y, logo)
        null = [cv(X, Y[rng.permutation(len(Y))], logo)[0] for _ in range(n_perm)]
        rows.append(dict(assay=assay, layer=L, mean_r_random_5fold=r_rnd, mean_r_leave_domain_group_out=r_grp, n_heldout_groups=len(keep_groups),
                         null_mean=float(np.mean(null)), null_p95=float(np.percentile(null, 95)), p=(1 + sum(x >= r_grp for x in null)) / (n_perm + 1)))
    return pd.DataFrame(rows)


def stage_predict(args) -> None:
    out = resolve(args.out_dir)
    ann = pd.read_csv(out / "proteins_annot.tsv", sep="\t").fillna("")
    z = np.load(out / "esm2_layers.npz", allow_pickle=True)
    assert list(z["symbols"]) == list(ann.symbol)
    emb = z["emb"].astype(np.float32)
    keys, prof = load_kmer(out, name=args.kmer_file)
    res = pd.concat([predict_profiles(emb, ann, keys, prof, a, list(range(0, NL, args.layer_step)), args.seed, args.n_perm) for a in ("chip", "eclip")])
    res.to_csv(out / "predict_profiles.tsv", sep="\t", index=False)
    for a, d in res.groupby("assay"):
        b = d.loc[d.mean_r_leave_domain_group_out.idxmax()]
        l0 = d[d.layer == 0].iloc[0]
        print(f"{a}: random 5-fold r layer 0 {l0.mean_r_random_5fold:.3f}, best {d.mean_r_random_5fold.max():.3f} | leave-domain-group-out r layer 0 {l0.mean_r_leave_domain_group_out:.3f}, best layer {int(b.layer)} {b.mean_r_leave_domain_group_out:.3f} (null {b.null_mean:.3f}, 95th pct {b.null_p95:.3f}, p {b.p:.3f})")
    ctr = prof
    mc = motif_controls(keys, ctr)
    mc.to_csv(out / "motif_controls.tsv", sep="\t", index=False)
    print(f"motif controls: {len(mc)} TFs with a known consensus, consensus 5-mer in top 20: {int(mc.in_top20.sum())}")
    print(mc.to_string(index=False))


def reproducibility(keys: list[str], prof: np.ndarray, cells=("K562", "HepG2")) -> pd.DataFrame:
    """Profile of a protein in one cell line against its profile in the other cell line, with the other proteins as null."""
    rows = []
    for assay in ("chip", "eclip"):
        idx = {c: {k.split("|")[0]: i for i, k in enumerate(keys) if k.split("|")[1:] == [assay, c]} for c in cells}
        both = sorted(set(idx[cells[0]]) & set(idx[cells[1]]))
        if len(both) < 5:
            continue
        a = prof[[idx[cells[0]][p] for p in both]]
        b = prof[[idx[cells[1]][p] for p in both]]
        a = (a - a.mean(1, keepdims=True)) / np.maximum(np.linalg.norm(a - a.mean(1, keepdims=True), axis=1, keepdims=True), 1e-9)
        b = (b - b.mean(1, keepdims=True)) / np.maximum(np.linalg.norm(b - b.mean(1, keepdims=True), axis=1, keepdims=True), 1e-9)
        R = a @ b.T
        own = np.diag(R)
        off = R[~np.eye(len(both), dtype=bool)]
        rank = 1 + (R > own[:, None]).sum(1)
        rows.append(dict(assay=assay, n_proteins=len(both), median_r_same_protein=float(np.median(own)), median_r_other_proteins=float(np.median(off)),
                         top1=int((rank == 1).sum()), median_rank=float(np.median(rank)), top5_fraction=float((rank <= 5).mean())))
    return pd.DataFrame(rows)


def stage_reproducibility(args) -> None:
    out = resolve(args.out_dir)
    kmer = load_kmer(out, name=args.kmer_file)
    if kmer is None:
        raise SystemExit(f"{args.kmer_file} not found, run the kmer stage with --by_cell first")
    res = reproducibility(*kmer)
    res.to_csv(out / f"reproducibility{args.suffix}.tsv", sep="\t", index=False)
    print(res.to_string(index=False))


def stage_patterns(args) -> None:
    out = resolve(args.out_dir)
    if not (out / "proteins_annot.tsv").exists():
        raise SystemExit("proteins_annot.tsv not found, run the annot stage first")
    ann = pd.read_csv(out / "proteins_annot.tsv", sep="\t").fillna({"family": "", "v3_split": "", "up_pfam": "", "up_keywords": "", "up_protein_name": ""})
    z = np.load(out / "esm2_layers.npz", allow_pickle=True)
    assert list(z["symbols"]) == list(ann.symbol), "annotation and embedding tables differ"
    emb = z["emb"].astype(np.float32)
    kmer = load_kmer(out, name=args.kmer_file)
    res = run_patterns(ann, emb, kmer, list(range(NL)), args.seed, args.n_perm)
    res["rbp_likeness_auroc"].to_csv(out / "patterns_rbp_likeness_auroc.tsv", sep="\t", index=False)
    res["tf_likeness_in_rbps_auroc"].to_csv(out / "patterns_tf_likeness_in_rbps_auroc.tsv", sep="\t", index=False)
    res["candidates"].to_csv(out / "patterns_tf_candidates.tsv", sep="\t", index=False)
    if "family_profile" in res:
        res["family_profile"].to_csv(out / "patterns_family_profile.tsv", sep="\t", index=False)
        res["convergent_pairs"].to_csv(out / "patterns_convergent_pairs.tsv", sep="\t", index=False)
    summary = {k: v for k, v in res.items() if isinstance(v, (dict, int, float))}
    (out / "patterns_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    a = res["rbp_likeness_auroc"]
    b = a.loc[a.auroc.idxmax()]
    print(f"RBP-likeness AUROC (both vs TF-only): layer 0 {a[a.layer == 0].auroc.iloc[0]:.3f}, best layer {int(b.layer)} {b.auroc:.3f} [{b.ci_lo:.3f}, {b.ci_hi:.3f}], layer 33 {a[a.layer == 33].auroc.iloc[0]:.3f}")
    print("baselines:", {k: round(v["auroc"], 3) for k, v in res["baselines_auroc"].items()})
    a2 = res["tf_likeness_in_rbps_auroc"]
    b2 = a2.loc[a2.auroc.idxmax()]
    print(f"TF-likeness AUROC (both vs RBP-only): layer 0 {a2[a2.layer == 0].auroc.iloc[0]:.3f}, best layer {int(b2.layer)} {b2.auroc:.3f} [{b2.ci_lo:.3f}, {b2.ci_hi:.3f}], layer 33 {a2[a2.layer == 33].auroc.iloc[0]:.3f}")
    print("baselines in RBPs:", {k: round(v["auroc"], 3) for k, v in res["baselines_in_rbps_auroc"].items()})
    print("keyword contingency:", res["keyword_contingency"])
    if "family_gap" in res:
        print("domain group gap in mean r5:", res["family_gap"])
    print("saved patterns_*.tsv and patterns_summary.json")


def coords(emb_l: np.ndarray, seed: int, dim: int = 3) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    x = emb_l - emb_l.mean(0, keepdims=True)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    x = PCA(n_components=min(50, x.shape[0] - 1, x.shape[1]), random_state=seed).fit_transform(x)
    perp = max(5, min(20, (len(x) - 1) // 3))
    return TSNE(n_components=dim, perplexity=perp, init="pca", random_state=seed, learning_rate="auto", early_exaggeration=24.0).fit_transform(x)


def build_neighbors(df: pd.DataFrame, emb: np.ndarray, layers: list[int], kmer, k_near: int = 20, k_far: int = 8):
    sym = list(df.symbol)
    pmap, R, J, prof = {}, None, None, None
    if kmer is not None:
        keys, prof = kmer
        R, J = kmer_similarity(prof)
        for t, k in enumerate(keys):
            s, a = k.split("|")
            pmap.setdefault(s, {})[a] = t

    def pk(a: int, b: int):
        pa, pb = pmap.get(sym[a]), pmap.get(sym[b])
        if not pa or not pb:
            return None, None, None
        for assay in ("chip", "eclip"):
            if assay in pa and assay in pb:
                return round(float(R[pa[assay], pb[assay]]), 3), round(float(J[pa[assay], pb[assay]]), 3), f"{assay}-{assay}"
        x, y = next(iter(pa)), next(iter(pb))
        return round(float(R[pa[x], pb[y]]), 3), round(float(J[pa[x], pb[y]]), 3), f"{x}-{y}"

    nbr = {}
    for L in layers:
        C = centred_cosine(emb[:, L])
        near, far = [], []
        for i in range(len(sym)):
            o = np.argsort(-C[i])
            nn = [int(j) for j in o if j != i][:k_near]
            ff = [int(j) for j in o[::-1] if j != i][:k_far]
            near.append([[j, round(float(C[i, j]), 3), *pk(i, j)] for j in nn])
            far.append([[j, round(float(C[i, j]), 3), *pk(i, j)] for j in ff])
        nbr[str(L)] = dict(near=near, far=far)
    top = {}
    if prof is not None:
        for s, d in pmap.items():
            top[s] = {a: [kmer_str(x) for x in np.argsort(-prof[t])[:8]] for a, t in d.items()}
    return nbr, top


HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ENCODE protein map</title><style>
:root{--bg:#f7f7f4;--card:#fff;--ink:#1c2230;--mute:#5d6678;--line:#dcdfe6}
@media (prefers-color-scheme:dark){:root{--bg:#12151c;--card:#1a1f2a;--ink:#e8ebf2;--mute:#9aa3b5;--line:#2c3342}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{padding:8px 14px;display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0}select,input,button{font:inherit;padding:3px 8px;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:6px}
input[type=range]{padding:0;width:90px}label{white-space:nowrap}
.banner{background:#b4531c;color:#fff;padding:6px 16px;font-weight:600}
main{display:grid;grid-template-columns:1fr 430px}
canvas{width:100%;height:calc(100vh - 118px);background:var(--card);cursor:grab;display:block}
aside{padding:10px 14px;border-left:1px solid var(--line);font-size:13.5px;overflow:auto;height:calc(100vh - 118px)}
.k{display:flex;align-items:center;gap:8px;margin:5px 0}.sh{width:13px;height:13px;display:inline-block}
.c{border-radius:50%}.d{transform:rotate(45deg) scale(.85)}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{padding:3px 5px;text-align:left;border-bottom:1px solid var(--line)}th{color:var(--mute);font-weight:600}
tr.r{cursor:pointer}tr.r:hover{background:var(--bg)}
#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--line);padding:4px 8px;border-radius:6px;display:none;font-size:13px}
.m{color:var(--mute);font-size:12.5px}h3{margin:10px 0 4px;font-size:14px}code{background:var(--bg);padding:0 4px;border-radius:4px}
.tour{border:1px solid var(--line);border-radius:8px;padding:8px;margin-bottom:10px;background:var(--bg)}.tb{display:block;width:100%;text-align:left;margin:3px 0;cursor:pointer}.tb.on{background:#1f6fd1;color:#fff;border-color:#1f6fd1}.tx{margin-top:8px;font-size:13px}
.only3{display:none}
@media (max-width:900px){main{grid-template-columns:1fr}aside{height:auto;border-left:0}}
</style></head><body>
__BANNER__
<header><h1>ENCODE proteins in ESM-2 space</h1>
<label>View <select id="mode"><option value="2d">2D map</option><option value="3d">3D (rotate)</option></select></label>
<label>Layer <select id="layer"></select></label>
<label>Colour by <select id="by"><option value="cls">class (TF / RBP / both)</option><option value="grp">domain group (Pfam)</option><option value="kw">UniProt keywords (DNA / RNA-binding)</option><option value="len">length</option><option value="zf">C2H2 zinc-finger motifs</option><option value="rl">RBP-likeness (continuous)</option><option value="gs">fraction G,S,Y,Q,N (continuous)</option><option value="split">v3b split</option><option value="family">v3b family</option><option value="tier">proposed TF negatives (tiers)</option></select></label>
<label>size <input type="range" id="psz" min="0.6" max="3" step="0.1" value="1.3"></label>
<label>opacity <input type="range" id="pop" min="0.2" max="1" step="0.05" value="0.85"></label>
<label title="pushes apart points that overlap, the layout stays the same">declutter <input type="range" id="dcl" min="0" max="0.05" step="0.005" value="0.02"></label>
<label><input type="checkbox" id="ftf" checked>TF</label><label><input type="checkbox" id="frbp" checked>RBP</label><label><input type="checkbox" id="fboth" checked>both</label>
<label>domain <select id="fgrp"><option value="">all</option></select></label>
<label><input type="checkbox" id="glab" checked> group labels</label><label><input type="checkbox" id="blab" checked> label proteins with both assays</label>
<span class="only3"><label><input type="checkbox" id="auto"> auto-rotate</label> <button id="vxy">XY</button><button id="vxz">XZ</button><button id="vyz">YZ</button></span>
<button id="reset">reset view</button><button id="clear">clear selection</button>
<input id="q" placeholder="symbol, e.g. SFPQ"><span id="info" class="m"></span></header>
<main><canvas id="cv"></canvas><aside id="side"></aside></main><div id="tip"></div>
<script>
var D=__DATA__,P=D.proteins,IDX={};P.forEach(function(p,i){IDX[p.symbol]=i});
var CLS={tf:{c:"#2458a6",n:"TF only (ChIP-seq)",s:"c",g:"●"},rbp:{c:"#c0562a",n:"RBP only (eCLIP)",s:"q",g:"■"},both:{c:"#1f9d55",n:"Both assays",s:"d",g:"◆"}};
var pal=["#2458a6","#c0562a","#1f9d55","#8a4fa3","#c9a227","#2a9d9f","#a33a54","#6b7a8f","#7d5a3c","#4c8f3a"];
var $=function(id){return document.getElementById(id)};
var cv=$("cv"),ctx=cv.getContext("2d"),tip=$("tip"),ls=$("layer"),side=$("side");
D.layers.forEach(function(L){var o=document.createElement("option");o.value=L;o.textContent=L;ls.appendChild(o)});
var yaw=0.6,pitch=0.35,zoom=1,drag=false,lx=0,ly=0,proj=[],dpr=window.devicePixelRatio||1,moved=false,sel=-1,curL=null,N3=null,N2=null,POS2=null,dirty=true;
var V2={cx:0,cy:0,k:1};
function val(p,by){if(by=="cls")return p.cls;if(by=="tier")return tier(p);if(by=="split")return p.split||"none";if(by=="family")return p.family||"unknown";if(by=="grp")return p.grp||"none";if(by=="kw")return p.kw||"none";
 if(by=="len")return p.len==null?"no annotation":p.len<300?"<300 aa":(p.len<600?"300-599 aa":(p.len<1000?"600-999 aa":">=1000 aa"));if(by=="zf")return p.zf==null?"no annotation":p.zf==0?"0 motifs":(p.zf<5?"1-4 motifs":(p.zf<10?"5-9 motifs":">=10 motifs"));return ""}
var NUM={rl:"RBP-likeness at layer "+D.rl_layer+" (mean cosine to RBP-only proteins minus mean cosine to TF-only proteins)",gs:"fraction of G, S, Y, Q, N"};
function numv(p,by){var v=by=="rl"?p.rl:p.gs;return v==null?0:v}
function numRange(by){var a=1e9,b=-1e9;P.forEach(function(p){var v=numv(p,by);if(v<a)a=v;if(v>b)b=v});return[a,b]}
function colorOf(p,by,vals,rg){if(by=="cls")return CLS[p.cls].c;if(NUM[by]){var f=(numv(p,by)-rg[0])/((rg[1]-rg[0])||1);return "hsl("+Math.round(220-210*f)+",70%,48%)"}return catc(by,val(p,by),vals)}
function med(a){var b=a.slice().sort(function(x,y){return x-y});return b[Math.floor(b.length/2)]}
function robust(C,dim,lim){var m=[],k;for(k=0;k<dim;k++)m.push(med(C.map(function(c){return c[k]})));
 var ds=C.map(function(c){var s=0;for(var k=0;k<dim;k++)s+=(c[k]-m[k])*(c[k]-m[k]);return Math.sqrt(s)}).sort(function(x,y){return x-y});var r=ds[Math.floor(ds.length*0.95)]||1;
 return C.map(function(c){var v=[],d=0,k;for(k=0;k<dim;k++){v.push((c[k]-m[k])/r);d+=v[k]*v[k]}d=Math.sqrt(d);v=v.map(function(x){return Math.max(-lim,Math.min(lim,x*0.9))});return v})}
function relax(pts,dmin){var out=pts.map(function(p){return[p[0],p[1]]});if(dmin<=0)return out;var it,i,j,n=out.length;
 for(it=0;it<60;it++){var g={},moved2=0;for(i=0;i<n;i++){var key=Math.floor(out[i][0]/dmin)+","+Math.floor(out[i][1]/dmin);(g[key]||(g[key]=[])).push(i)}
  var dx=new Array(n).fill(0),dy=new Array(n).fill(0);
  for(i=0;i<n;i++){var cx=Math.floor(out[i][0]/dmin),cy=Math.floor(out[i][1]/dmin);for(var a=-1;a<=1;a++)for(var b=-1;b<=1;b++){var cell=g[(cx+a)+","+(cy+b)];if(!cell)continue;
    for(var q=0;q<cell.length;q++){j=cell[q];if(j<=i)continue;var x=out[j][0]-out[i][0],y=out[j][1]-out[i][1],d=Math.sqrt(x*x+y*y);
     if(d<dmin){if(d<1e-9){x=((i*7919)%13-6)/60;y=((j*104729)%11-5)/60;d=Math.sqrt(x*x+y*y)||1e-3}var f=(dmin-d)/2/d;dx[i]-=x*f;dy[i]-=y*f;dx[j]+=x*f;dy[j]+=y*f;moved2++}}}}
  for(i=0;i<n;i++){out[i][0]+=dx[i]*0.8;out[i][1]+=dy[i]*0.8}if(!moved2)break}
 return out}
function prepare(){var L=ls.value;N3=robust(D.coords[L],3,1);N2=robust(D.coords2[L],2,1);POS2=relax(N2,+$("dcl").value);curL=L;dirty=false}
function nb(){return D.nbr[ls.value]}
function shape(x,y,r,s){ctx.beginPath();if(s=="c")ctx.arc(x,y,r,0,6.2832);else if(s=="q")ctx.rect(x-r,y-r,2*r,2*r);else{ctx.moveTo(x,y-r*1.35);ctx.lineTo(x+r*1.35,y);ctx.lineTo(x,y+r*1.35);ctx.lineTo(x-r*1.35,y);ctx.closePath()}}
function ink(){return getComputedStyle(document.body).color}
function cardc(){return (getComputedStyle(document.documentElement).getPropertyValue("--card")||"#fff").trim()||"#fff"}
function halo(txt,x,y,font,col,bold){ctx.font=(bold?"bold ":"")+font;ctx.lineJoin="round";ctx.lineWidth=4;ctx.strokeStyle=cardc();ctx.globalAlpha=0.9;ctx.strokeText(txt,x,y);ctx.globalAlpha=1;ctx.fillStyle=col;ctx.fillText(txt,x,y)}
var placed=[];
function free(x,y,w,h){for(var i=0;i<placed.length;i++){var r=placed[i];if(x<r[0]+r[2]&&x+w>r[0]&&y<r[1]+r[3]&&y+h>r[1])return false}return true}
function putLabel(txt,x,y,font,col,bold,must){ctx.font=(bold?"bold ":"")+font;var w=ctx.measureText(txt).width,h=14,spots=[[10,-6],[-w-10,-6],[-w/2,-14],[-w/2,18],[10,12],[-w-10,12]];
 for(var i=0;i<spots.length;i++){var X=x+spots[i][0],Y=y+spots[i][1];if(must||free(X,Y-h+3,w,h)){placed.push([X,Y-h+3,w,h]);halo(txt,X,Y,font,col,bold);return true}}return false}
function visible(p,show,fg){return show[p.cls]&&(!fg||p.grp==fg)}
function groupLabels2(sx,sy,show,fg){var g={};P.forEach(function(p,i){if(!p.grp||p.grp=="other Pfam"||p.grp=="no Pfam entry"||!visible(p,show,fg))return;(g[p.grp]||(g[p.grp]=[])).push(i)});
 var names=Object.keys(g).sort(function(a,b){return g[b].length-g[a].length});
 names.forEach(function(k){var ids=g[k];if(ids.length<8)return;var mx=med(ids.map(function(i){return POS2[i][0]})),my=med(ids.map(function(i){return POS2[i][1]}));
  var near=ids.filter(function(i){return Math.hypot(POS2[i][0]-mx,POS2[i][1]-my)<0.45}).length/ids.length;if(near<0.5)return;
  var x=sx(mx),y=sy(my);ctx.globalAlpha=0.9;ctx.fillStyle="#8a4fa3";ctx.beginPath();ctx.arc(x,y,3.5,0,6.2832);ctx.fill();ctx.strokeStyle=cardc();ctx.lineWidth=1.5;ctx.stroke();ctx.globalAlpha=1;
  putLabel(k+" ("+ids.length+")",x,y,"13px system-ui","#6d2f87",true,false)})}
function niceStep(){return V2.k<1.6?0.5:(V2.k<3.2?0.25:(V2.k<7?0.1:0.05))}
function axes2(W,H,S,sx,sy){var st=niceStep(),x0=V2.cx-W/2/(V2.k*S),x1=V2.cx+W/2/(V2.k*S),y0=V2.cy-H/2/(V2.k*S),y1=V2.cy+H/2/(V2.k*S),v;
 ctx.font="11px system-ui";ctx.fillStyle=ink();ctx.strokeStyle=ink();ctx.lineWidth=1;
 for(v=Math.ceil(x0/st)*st;v<=x1;v+=st){var X=sx(v);ctx.globalAlpha=Math.abs(v)<1e-9?0.35:0.1;ctx.beginPath();ctx.moveTo(X,0);ctx.lineTo(X,H);ctx.stroke();ctx.globalAlpha=0.7;ctx.fillText(v.toFixed(2).replace(/\.?0+$/,"")||"0",X+3,H-5)}
 for(v=Math.ceil(y0/st)*st;v<=y1;v+=st){var Y=sy(v);ctx.globalAlpha=Math.abs(v)<1e-9?0.35:0.1;ctx.beginPath();ctx.moveTo(0,Y);ctx.lineTo(W,Y);ctx.stroke();ctx.globalAlpha=0.7;ctx.fillText(v.toFixed(2).replace(/\.?0+$/,"")||"0",4,Y-3)}
 ctx.globalAlpha=0.9;ctx.font="bold 12px system-ui";ctx.fillText("dim 1 (t-SNE, scaled)",W-150,H-18);ctx.save();ctx.translate(14,90);ctx.rotate(-1.5708);ctx.fillText("dim 2 (t-SNE, scaled)",0,0);ctx.restore();ctx.globalAlpha=1}
function draw2(W,H,by,q,psz,pop,fg,glab,blab,show,vals,rg){var S=Math.min(W,H)*0.40;
 function sx(x){return W/2+(x-V2.cx)*V2.k*S}function sy(y){return H/2-(y-V2.cy)*V2.k*S}
 axes2(W,H,S,sx,sy);ctx.globalAlpha=0.8;ctx.strokeStyle=ink();ctx.lineWidth=1.5;ctx.strokeRect(sx(-1),sy(1),sx(1)-sx(-1),sy(-1)-sy(1));ctx.globalAlpha=1;proj=[];var byI={};
 POS2.forEach(function(c,i){var o={i:i,x:sx(c[0]),y:sy(c[1]),z:0,f:1};proj.push(o);byI[i]=o});
 var nset={};if(sel>=0){nb().near[sel].slice(0,10).forEach(function(e){nset[e[0]]=e[1]});ctx.lineWidth=1.3;ctx.strokeStyle="#c9a227";nb().near[sel].slice(0,10).forEach(function(e){var a=byI[sel],b=byI[e[0]];ctx.globalAlpha=0.35+0.65*Math.max(0,e[1]);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()})}
 var order=proj.slice().sort(function(a,b){return (P[a.i].cls=="both"?2:(P[a.i].cls=="rbp"?1:0))-(P[b.i].cls=="both"?2:(P[b.i].cls=="rbp"?1:0))});
 var zs=Math.min(1.8,0.7+0.3*V2.k);
 order.forEach(function(o){var p=P[o.i];if(!visible(p,show,fg))return;var hit=isHit(p,q),isSel=o.i==sel,isN=nset.hasOwnProperty(o.i),dim=((q||HL)&&!hit)||(sel>=0&&!isSel&&!isN);
  var base=(p.cls=="both"?6.5:(p.cls=="rbp"?4.6:3.8))*psz*zs,r=(hit||isSel)?base*1.8:(isN?base*1.4:base);ctx.globalAlpha=dim?0.1:pop;
  ctx.fillStyle=colorOf(p,by,vals,rg);shape(o.x,o.y,r,CLS[p.cls].s);ctx.fill();
  if(p.cls=="both"||hit||isSel||isN){ctx.globalAlpha=dim?0.1:1;ctx.lineWidth=isSel?2.4:1.2;ctx.strokeStyle=isSel?"#c9a227":"#111";ctx.stroke()}});
 ctx.globalAlpha=1;placed=[];
 if(glab)groupLabels2(sx,sy,show,fg);
 if(sel>=0)putLabel(P[sel].symbol,byI[sel].x,byI[sel].y,"13px system-ui",ink(),true,true);
 Object.keys(nset).forEach(function(k){var o=byI[k];putLabel(P[k].symbol,o.x,o.y,"12px system-ui",ink(),false,false)});
 order.forEach(function(o){var p=P[o.i];if(!visible(p,show,fg))return;var hit=isHit(p,q);if(hit)putLabel(p.symbol,o.x,o.y,"13px system-ui",ink(),true,true);else if(blab&&p.cls=="both"&&sel<0&&!q&&!HL)putLabel(p.symbol,o.x,o.y,"11px system-ui",ink(),false,false)})}
var AX=[{n:"dim 1",c:"#c0392b",a:[1,0,0]},{n:"dim 2",c:"#1e8449",a:[0,1,0]},{n:"dim 3",c:"#2471a3",a:[0,0,1]}];
function line(a,b,col,w,al){ctx.globalAlpha=al;ctx.strokeStyle=col;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()}
function scene3(pr){var col=ink(),e=[-1,1],i,j,k,a,b;
 for(i=0;i<2;i++)for(j=0;j<2;j++){line(pr(-1,e[i],e[j]),pr(1,e[i],e[j]),col,1,0.25);line(pr(e[i],-1,e[j]),pr(e[i],1,e[j]),col,1,0.25);line(pr(e[i],e[j],-1),pr(e[i],e[j],1),col,1,0.25)}
 for(k=-0.5;k<1;k+=0.5){line(pr(-1,-1,k),pr(1,-1,k),col,1,0.1);line(pr(k,-1,-1),pr(k,-1,1),col,1,0.1)}
 ctx.textBaseline="middle";
 AX.forEach(function(x){a=pr(-1*(1-x.a[0]),-1*(1-x.a[1]),-1*(1-x.a[2]));b=pr(-1*(1-x.a[0])+2*x.a[0],-1*(1-x.a[1])+2*x.a[1],-1*(1-x.a[2])+2*x.a[2]);
  line(a,b,x.c,2.4,0.95);ctx.globalAlpha=1;ctx.fillStyle=x.c;ctx.font="bold 13px system-ui";ctx.fillText(x.n+" (+)",b.x+6,b.y);
  [-1,-0.5,0,0.5,1].forEach(function(v){var q=pr(-1*(1-x.a[0])+(v+1)*x.a[0],-1*(1-x.a[1])+(v+1)*x.a[1],-1*(1-x.a[2])+(v+1)*x.a[2]);
   ctx.globalAlpha=0.9;ctx.beginPath();ctx.arc(q.x,q.y,2.2,0,6.2832);ctx.fillStyle=x.c;ctx.fill();if(v==-1||v==0||v==1){ctx.font="11px system-ui";ctx.fillStyle=ink();ctx.globalAlpha=0.75;ctx.fillText(v,q.x+5,q.y+9)}})});
 ctx.globalAlpha=1;ctx.textBaseline="alphabetic"}
function draw3(W,H,by,q,psz,pop,fg,glab,blab,show,vals,rg){var spr=1,cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),S=Math.min(W,H)*0.34*zoom;proj=[];var byI={};
 function pr(x,y,z){var x1=x*cy+z*sy,z1=-x*sy+z*cy,y2=y*cp-z1*sp,z2=y*sp+z1*cp,f=3/(3-z2);return{x:W/2+x1*f*S,y:H/2-y2*f*S,z:z2,f:f}}
 scene3(pr);N3.forEach(function(c,i){var o=pr(c[0]*spr,c[1]*spr,c[2]*spr);o.i=i;proj.push(o);byI[i]=o});
 var nset={};if(sel>=0){nb().near[sel].slice(0,10).forEach(function(e){nset[e[0]]=e[1]});ctx.lineWidth=1.2;nb().near[sel].slice(0,10).forEach(function(e){var a=byI[sel],b=byI[e[0]];ctx.globalAlpha=0.35+0.65*Math.max(0,e[1]);ctx.strokeStyle="#c9a227";ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke()})}
 proj.sort(function(a,b){return a.z-b.z});placed=[];
 proj.forEach(function(o){var p=P[o.i];if(!visible(p,show,fg))return;var hit=isHit(p,q),isSel=o.i==sel,isN=nset.hasOwnProperty(o.i),dim=((q||HL)&&!hit)||(sel>=0&&!isSel&&!isN),base=(p.cls=="both"?6.5:(p.cls=="rbp"?4.6:3.8))*psz;
  var r=((hit||isSel)?10:(isN?7:base))*o.f*Math.min(1.4,zoom+0.3);ctx.globalAlpha=dim?0.1:Math.min(1,pop*(0.7+o.z*0.3));ctx.fillStyle=colorOf(p,by,vals,rg);shape(o.x,o.y,r,CLS[p.cls].s);ctx.fill();
  if(p.cls=="both"||hit||isSel||isN){ctx.globalAlpha=dim?0.1:1;ctx.lineWidth=isSel?2.2:1.2;ctx.strokeStyle=isSel?"#c9a227":"#111";ctx.stroke()}
  if(hit||isSel||isN||(blab&&p.cls=="both"&&!dim&&sel<0)){ctx.globalAlpha=1;putLabel(p.symbol,o.x,o.y,(isSel?"bold ":"")+"12px system-ui",ink(),isSel,hit||isSel)}});
 ctx.globalAlpha=1}
function draw(){if(dirty||ls.value!==curL){prepare();panel()}
 var by=$("by").value,q=$("q").value.trim().toUpperCase(),mode=$("mode").value,psz=+$("psz").value,pop=+$("pop").value,fg=$("fgrp").value,glab=$("glab").checked,blab=$("blab").checked,show={tf:$("ftf").checked,rbp:$("frbp").checked,both:$("fboth").checked};
 var W=cv.clientWidth,H=cv.clientHeight;if(cv.width!==W*dpr||cv.height!==H*dpr){cv.width=W*dpr;cv.height=H*dpr}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
 var vals=[];P.forEach(function(p){var v=val(p,by);if(vals.indexOf(v)<0)vals.push(v)});vals.sort();var rg=NUM[by]?numRange(by):null;
 if(mode=="2d")draw2(W,H,by,q,psz,pop,fg,glab,blab,show,vals,rg);else draw3(W,H,by,q,psz,pop,fg,glab,blab,show,vals,rg);
 $("info").textContent=P.length+" proteins, layer "+ls.value}
function f3(x){return x==null?"-":x.toFixed(2)}
function row(e){var p=P[e[0]];return '<tr class="r" data-i="'+e[0]+'"><td>'+CLS[p.cls].g+" "+p.symbol+"</td><td>"+f3(e[1])+"</td><td>"+f3(e[2])+"</td><td>"+f3(e[3])+"</td><td class='m'>"+(e[4]||"")+"</td></tr>"}
function legend(){var by=$("by").value,cnt={tf:0,rbp:0,both:0};P.forEach(function(p){cnt[p.cls]++});
 var h="<b>Class (shape)</b>"+Object.keys(CLS).map(function(k){var d=CLS[k];return '<div class="k"><span class="sh '+d.s+'" style="background:'+d.c+';'+(k=="both"?"outline:1px solid #000":"")+'"></span>'+d.n+" ("+cnt[k]+")</div>"}).join("");
 if(NUM[by]){var rr=numRange(by);h+="<b>Colour: "+NUM[by]+"</b><div class='m'>blue = low ("+rr[0].toFixed(2)+"), red = high ("+rr[1].toFixed(2)+")</div>"}
 else if(by!="cls"){var vals=[];P.forEach(function(p){var v=val(p,by);if(vals.indexOf(v)<0)vals.push(v)});vals.sort();h+="<b>Colour: "+by+"</b>"+vals.map(function(v){return '<div class="k"><span class="sh c" style="background:'+catc(by,v,vals)+'"></span>'+v+" ("+P.filter(function(p){return val(p,by)==v}).length+")</div>"}).join("")}return h}
function panel(){var h=(HASTOUR?tourHTML():"")+legend();
 if(sel<0){h+='<p class="m">Click a protein to list its nearest and farthest proteins. <b>cos</b>: centred cosine of ESM-2 mean embeddings at the chosen layer. <b>r5</b>: Pearson correlation of the 5-mer enrichment profiles (centred over proteins within the assay). <b>J</b>: Jaccard index of the 50 most enriched 5-mers. r5 and J exist only where both proteins have a ChIP-seq or eCLIP window table.</p><p class="m"><b>Map</b>: 2D view with pan (drag) and zoom (wheel, towards the cursor). Axes are t-SNE dimensions without physical unit, scaled so that all points lie inside the frame [-1, 1]. <b>declutter</b> pushes apart points that overlap and keeps the layout. A group label is drawn only where at least half of the group lies within one compact cluster, at the median of the group.</p>'}
 else{var p=P[sel],b=nb();h+="<h3>"+p.symbol+" <span class='m'>"+CLS[p.cls].n+"</span></h3>";
  if(p.len!=null)h+="<div class='m'><b>"+(p.nm||"")+"</b></div><div class='m'>length "+p.len+" aa | domain group: "+(p.grp||"none")+" | Pfam: "+(p.pf||"none")+"</div><div class='m'>UniProt keywords: "+(p.kw||"none")+" | C2H2 zinc-finger motifs: "+p.zf+" | RGG: "+p.rgg+" | G,S,Y,Q,N: "+(100*p.gs).toFixed(0)+"% | net charge/res: "+p.ch.toFixed(2)+"</div><div class='m'>ENCODE ChIP-seq: "+p.nc+" exp. ("+(p.cc||"none")+") | eCLIP: "+p.ne+" exp. ("+(p.ec||"none")+")</div>";
  var tp=D.top[p.symbol];if(tp)h+="<div class='m'>top 5-mers: "+Object.keys(tp).map(function(a){return a+" <code>"+tp[a].slice(0,5).join(" ")+"</code>"}).join(" ; ")+"</div>";else h+="<div class='m'>no 5-mer profile for this protein</div>";
  h+="<h3>Nearest (layer "+ls.value+")</h3><table><tr><th>protein</th><th>cos</th><th>r5</th><th>J</th><th>data</th></tr>"+b.near[sel].map(row).join("")+"</table>";
  h+="<h3>Farthest</h3><table><tr><th>protein</th><th>cos</th><th>r5</th><th>J</th><th>data</th></tr>"+b.far[sel].map(row).join("")+"</table>"}
 side.innerHTML=h;[].forEach.call(side.querySelectorAll(".tb"),function(b){b.addEventListener("click",function(){applyStep(+b.getAttribute("data-s"))})});[].forEach.call(side.querySelectorAll("tr.r"),function(tr){tr.addEventListener("click",function(){sel=+tr.getAttribute("data-i");panel()})})}
function pick(mx,my){var best=null,bd=12;for(var k=proj.length-1;k>=0;k--){var p=P[proj[k].i];if(!$("f"+(p.cls=="rbp"?"rbp":p.cls)).checked)continue;var d=Math.hypot(proj[k].x-mx,proj[k].y-my);if(d<bd){bd=d;best=proj[k]}}return best}
function loop(){if($("mode").value=="3d"&&$("auto").checked&&!drag)yaw+=0.004;draw();requestAnimationFrame(loop)}
function setMode(){var m3=$("mode").value=="3d";[].forEach.call(document.querySelectorAll(".only3"),function(e){e.style.display=m3?"inline":"none"});cv.style.cursor="grab"}
cv.addEventListener("mousedown",function(e){drag=true;moved=false;lx=e.clientX;ly=e.clientY;cv.style.cursor="grabbing"});
window.addEventListener("mouseup",function(e){if(drag&&!moved&&e.target===cv){var r=cv.getBoundingClientRect(),b=pick(e.clientX-r.left,e.clientY-r.top);if(b){sel=b.i;panel()}}drag=false;cv.style.cursor="grab"});
window.addEventListener("mousemove",function(e){if(drag){var dx=e.clientX-lx,dy=e.clientY-ly;if(Math.abs(dx)+Math.abs(dy)>2)moved=true;
  if($("mode").value=="2d"){var S=Math.min(cv.clientWidth,cv.clientHeight)*0.40;V2.cx-=dx/(V2.k*S);V2.cy+=dy/(V2.k*S)}else{yaw+=dx*0.008;pitch=Math.max(-1.5,Math.min(1.5,pitch+dy*0.008))}
  lx=e.clientX;ly=e.clientY;tip.style.display="none";return}
 if(e.target!==cv){tip.style.display="none";return}var r=cv.getBoundingClientRect(),best=pick(e.clientX-r.left,e.clientY-r.top);
 if(best){var p=P[best.i];tip.style.display="block";tip.style.left=e.clientX+12+"px";tip.style.top=e.clientY+12+"px";tip.textContent=p.symbol+" | "+CLS[p.cls].n+" | "+(p.grp||"no domain group")+" | click for neighbours"}else tip.style.display="none"});
cv.addEventListener("wheel",function(e){e.preventDefault();var f=e.deltaY<0?1.15:1/1.15;
 if($("mode").value=="2d"){var r=cv.getBoundingClientRect(),W=cv.clientWidth,H=cv.clientHeight,S=Math.min(W,H)*0.40,mx=e.clientX-r.left,my=e.clientY-r.top;
  var wx=V2.cx+(mx-W/2)/(V2.k*S),wy=V2.cy-(my-H/2)/(V2.k*S);V2.k=Math.max(0.6,Math.min(14,V2.k*f));V2.cx=wx-(mx-W/2)/(V2.k*S);V2.cy=wy+(my-H/2)/(V2.k*S)}
 else zoom=Math.max(0.4,Math.min(4,zoom*f))},{passive:false});
function setView(y,p){yaw=y;pitch=p;$("auto").checked=false}
$("reset").addEventListener("click",function(){yaw=0.6;pitch=0.35;zoom=1;V2.cx=0;V2.cy=0;V2.k=1});
$("clear").addEventListener("click",function(){sel=-1;HL=null;curStep=-1;panel()});
$("vxy").addEventListener("click",function(){setView(0,0)});$("vxz").addEventListener("click",function(){setView(0,1.5707)});$("vyz").addEventListener("click",function(){setView(1.5707,0)});
$("by").addEventListener("change",panel);$("mode").addEventListener("change",setMode);
var dt=null;$("dcl").addEventListener("input",function(){clearTimeout(dt);dt=setTimeout(function(){dirty=true},120)});
$("q").addEventListener("keydown",function(e){if(e.key=="Enter"){var s=this.value.trim().toUpperCase();if(IDX.hasOwnProperty(s)){sel=IDX[s];panel()}}});
ls.addEventListener("change",function(){dirty=true});
var fgs=$("fgrp");Object.keys(P.reduce(function(a,p){if(p.grp)a[p.grp]=1;return a},{})).sort().forEach(function(k){var o=document.createElement("option");o.value=k;o.textContent=k;fgs.appendChild(o)});

var HASTOUR=P.length>0&&P[0].rl!==undefined,HL=null,curStep=-1;
var TIERC={"safe TF negative (DNA keyword only, RBP-likeness below median)":"#1f9d55","uncertain: TF among the 25 highest RBP-likeness":"#c0562a","other TF":"#b8bec9","RBP or dual-assay protein":"#2458a6"},TK=Object.keys(TIERC);
var TFS=P.filter(function(p){return p.cls=="tf"&&p.rl!=null}).sort(function(a,b){return b.rl-a.rl}),RLTOP={},RLMED=0;
if(HASTOUR&&TFS.length){TFS.slice(0,25).forEach(function(p){RLTOP[p.symbol]=1});RLMED=TFS[Math.floor(TFS.length/2)].rl}
function tier(p){if(p.cls!="tf")return TK[3];if(RLTOP[p.symbol])return TK[1];if(p.kw=="DNA-binding"&&p.rl<RLMED)return TK[0];return TK[2]}
function catc(by,v,vals){return by=="tier"?(TIERC[v]||"#999"):pal[vals.indexOf(v)%pal.length]}
function isHit(p,q){return (q&&p.symbol.indexOf(q)>=0)||(HL&&HL.s[p.symbol])}
function nl(L){var b=D.layers[0];D.layers.forEach(function(x){if(Math.abs(x-L)<Math.abs(b-L))b=x});return b}
function hlSet(a){var s={};a.forEach(function(x){if(IDX.hasOwnProperty(x))s[x]=1});return{s:s}}
function cnt(f){return P.filter(f).length}
var TOUR=[
{t:"Composition only (layer 0)",L:0,by:"cls",x:"At layer 0 the embedding encodes amino-acid composition only. TFs and RBPs overlap. The RBP-likeness score separates eCLIP proteins from TF-only proteins with AUROC 0.818, and the nearest neighbour of an RBP is an RBP in 55% of cases (chance 14%)."},
{t:"Context layers separate TFs from RBPs",L:D.rl_layer,by:"cls",x:"At layer "+D.rl_layer+" the same score reaches AUROC 0.973 [0.948, 0.990] and at the last layer 0.882. The nearest neighbour of an RBP is an RBP in 74% of cases at layer 18. Move the layer selector to compare."},
{t:"RBP-likeness beats the UniProt keyword",L:D.rl_layer,by:"rl",x:"Colour is the RBP-likeness score (blue low, red high). AUROC 0.973 against 0.853 for the UniProt RNA-binding keyword, 0.647 for the fraction of G,S,Y,Q,N and 0.504 for length. The classes are the ENCODE target lists."},
{t:"TFs that sit among RBPs",L:D.rl_layer,by:"cls",hl:function(){return["ZGPAT","CEBPZ","PREB","CC2D1A","EED","FUBP1","CDC5L","YBX1","AGO2"]},x:"Labelled: TF-only proteins with the highest RBP-likeness. YBX1, FUBP1, AGO2, CDC5L and CEBPZ have published RNA-binding evidence of at least medium strength. ZGPAT, PREB, CC2D1A and EED have none or weak evidence (search snippets, not verified in primary papers). Such proteins are poor negatives."},
{t:"Proteins with both assays",L:D.rl_layer,by:"cls",hl:function(){return P.filter(function(p){return p.cls=="both"}).map(function(p){return p.symbol})},x:function(){return cnt(function(p){return p.cls=="both"})+" proteins have ChIP-seq and eCLIP (labelled). 28 of 39 carry the UniProt RNA-binding keyword against 10 of 869 TF-only proteins (Fisher p 5e-36). The embedding does not recognise them among RBPs beyond composition: AUROC 0.726 at best, 0.710 at layer 0, 0.745 for the fraction of G,S,Y,Q,N."}},
{t:"Domain families at middle layers",L:nl(18),by:"grp",x:"Colour is the Pfam domain group. The nearest neighbour has the same domain family in 80% of proteins at layer 18, 67% at layer 33 and 60% at layer 0 (chance 37%)."},
{t:"Close in space is not the same binding",L:D.rl_layer,by:"cls",hl:function(){return["ARNT","ZNF282","SOX6","IKZF1","PHB2","TRIM22","YBX1"]},x:"Spearman between embedding cosine and 5-mer profile similarity is at most 0.10, peak overlap of TF-RBP pairs +0.007 to +0.031. The labelled proteins have almost identical 5-mer profiles (r 0.75-0.86) but distant embeddings (cosine -0.31 to -0.10) because their peaks share CACAC and GUGUG repeats. Click one to list r5 with its neighbours."},
{t:"Proposed negative tiers for TFs",L:D.rl_layer,by:"tier",x:function(){return "Green: safe TF negatives ("+cnt(function(p){return tier(p)==TK[0]})+" proteins, DNA keyword only, no RNA keyword, RBP-likeness below the TF median). Orange: "+cnt(function(p){return tier(p)==TK[1]})+" TFs with the highest RBP-likeness, excluded from training and used to test possible dual binders. Grey: other TFs. Blue: positives. Safe TFs lie far from RBPs, so they are easy negatives. Not yet tested in training."}}
];
function tourHTML(){var h='<div class="tour"><b>Discoveries (click a step)</b>';TOUR.forEach(function(s,i){h+='<button class="tb'+(i==curStep?' on':'')+'" data-s="'+i+'">'+(i+1)+'. '+s.t+'</button>'});
 if(curStep>=0){var s=TOUR[curStep];h+='<div class="tx">'+(typeof s.x=="function"?s.x():s.x)+'</div>'}return h+'</div>'}
function applyStep(i){var s=TOUR[i];curStep=i;ls.value=String(nl(s.L));dirty=true;$("by").value=s.by;$("mode").value="2d";setMode();["ftf","frbp","fboth"].forEach(function(id){$(id).checked=true});$("fgrp").value="";sel=-1;$("q").value="";HL=s.hl?hlSet(s.hl()):null;V2.cx=0;V2.cy=0;V2.k=1;panel()}
ls.value=D.layers[D.layers.length-1];setMode();loop();
</script></body></html>"""


def build_html(df: pd.DataFrame, emb: np.ndarray, layers: list[int], chip_def: str, seed: int, path: Path, demo: bool, kmer=None, rl_layer: int = 21) -> None:
    cl = {str(L): np.round(coords(emb[:, L], seed), 3).tolist() for L in layers}
    cl2 = {str(L): np.round(coords(emb[:, L], seed, dim=2), 3).tolist() for L in layers}
    nbr, top = build_neighbors(df, emb, layers, kmer)
    ann = "domain_group" in df.columns
    rl = rbp_likeness(centred_cosine(emb[:, rl_layer]), (df["class_" + chip_def] == "rbp").to_numpy(), (df["class_" + chip_def] == "tf").to_numpy()) if ann else None
    prot = []
    for i, r in enumerate(df.itertuples()):
        d = dict(symbol=r.symbol, cls=getattr(r, "class_" + chip_def), split=r.v3_split or "", family=r.family or "")
        if ann:
            kw = "RNA + DNA-binding" if (r.kw_rna and r.kw_dna) else "RNA-binding" if r.kw_rna else "DNA-binding" if r.kw_dna else "neither keyword"
            d.update(len=int(r.length), grp=r.domain_group, kw=kw, nm=str(r.up_protein_name)[:90], pf=str(r.up_pfam).strip(";").replace(";", ", "), zf=int(r.zf_c2h2),
                     rgg=int(r.rgg), gs=float(r.frac_gsyqn), ch=float(r.net_charge), nc=int(r.n_chip_exp), cc=str(r.chip_cells).replace(";", ", "),
                     ne=int(r.n_eclip_exp), ec=str(r.eclip_cells).replace(";", ", "), rl=round(float(rl[i]), 3))
        prot.append(d)
    banner = '<div class="banner">SYNTHETIC DEMO DATA: the classes are separated by construction to test the code. These are not ESM-2 embeddings or 5-mer profiles of real proteins, and the separation says nothing about real TFs and RBPs</div>' if demo else ""
    html = HTML.replace("__BANNER__", banner).replace("__DATA__", json.dumps(dict(layers=layers, coords=cl, coords2=cl2, proteins=prot, nbr=nbr, top=top, rl_layer=rl_layer), separators=(",", ":")))
    path.write_text(html)


def stage_map(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = resolve(args.out_dir)
    df, emb = load_for_stats(out, args.chip_def)
    lab = df["class_" + args.chip_def].to_numpy()
    colors = {"tf": "#2458a6", "rbp": "#b4531c", "both": "#2d7a4f"}
    for L in args.layers:
        xy = coords(emb[:, L], args.seed, dim=2)
        fig, ax = plt.subplots(figsize=(6, 5.4))
        for k in ("tf", "rbp", "both"):
            m = lab == k
            ax.scatter(xy[m, 0], xy[m, 1], s=40 if k == "both" else 8, c=colors[k], label=f"{k} ({m.sum()})",
                       edgecolors="k" if k == "both" else "none", linewidths=0.6, alpha=0.85)
        ax.set_title(f"ESM-2 layer {L}, centred cosine geometry")
        ax.legend(markerscale=1.4, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(out / f"map_layer{L}.png", dpi=160)
        plt.close(fig)
    kmer = load_kmer(out, name=args.kmer_file)
    if kmer is None:
        print("kmer profile file not found: the page has cosine neighbours only (run the kmer stage for r5 and Jaccard)")
    rl_layer = 18
    f = out / "patterns_rbp_likeness_auroc.tsv"
    if f.exists():
        a = pd.read_csv(f, sep="\t")
        rl_layer = int(a.loc[a.auroc.idxmax(), "layer"])
        if rl_layer not in args.layers:
            args.layers = sorted(args.layers + [rl_layer])
    build_html(df, emb, args.layers, args.chip_def, args.seed, out / "encode_protein_map.html", demo=False, kmer=kmer, rl_layer=rl_layer)
    print("saved maps and", out / "encode_protein_map.html")


def stage_selftest(args) -> None:
    rng = np.random.default_rng(0)
    n = 260
    cls = np.array(["tf"] * 120 + ["rbp"] * 120 + ["both"] * 20)
    grp = {"tf": rng.normal(size=1280), "rbp": rng.normal(size=1280), "both": rng.normal(size=1280)}
    emb = np.zeros((n, NL, 1280), dtype=np.float32)
    for L in range(NL):
        sig = L / (NL - 1) * 1.2
        for i, c in enumerate(cls):
            emb[i, L] = rng.normal(size=1280) + sig * grp[c]
    fam = np.array(rng.choice(["RRM", "KH", "C2H2", ""], size=n))
    zfseq = "AAC" + "AA" + "C" + "A" * 12 + "H" + "AAAA" + "H" + "AAA"
    f = seq_features("M" + "RGG" * 2 + zfseq + "GGSYQN")
    assert f["zf_c2h2"] == 1 and f["rgg"] == 2, "sequence features wrong"
    assert domain_group("PF00096;PF00076;") == "RRM" and domain_group("") == "no Pfam entry" and domain_group("PF99999;") == "other Pfam"
    cb = centre_by_assay(["A|chip", "B|chip", "C|eclip"], np.array([[1.0, 3.0], [3.0, 5.0], [7.0, 9.0]]))
    assert np.allclose(cb[0], [-1, -1]) and np.allclose(cb[2], [0, 0]), "assay centring wrong"
    nm = [f"DEMO_{c.upper()}_{i}" for i, c in enumerate(cls)]
    df = pd.DataFrame(dict(symbol=nm, class_tf=cls, class_broad=cls, v3_split="", family=fam))
    import torch

    class FakeModel:
        def __call__(self, tok, repr_layers):
            base = tok[0].float()[None, :, None] * torch.ones(1, 1, 1280)
            pos = torch.arange(tok.shape[1]).float()[None, :, None]
            return {"representations": {L: base * (L + 1) + pos for L in repr_layers}}

    def fake_conv(batch):
        w = batch[0][1]
        tok = torch.tensor([[0] + [ord(c) for c in w] + [0]])
        return None, None, tok

    seq = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=2600))
    got = embed_mean(FakeModel(), fake_conv, seq, "cpu", [0, 3])
    starts = list(range(0, max(1, len(seq) - WINDOW) + 1, STRIDE))
    if starts[-1] + WINDOW < len(seq):
        starts.append(len(seq) - WINDOW)
    acc = np.zeros((2, len(seq)))
    cn = np.zeros(len(seq))
    for s in starts:
        w = seq[s:s + WINDOW]
        for k, L in enumerate([0, 3]):
            acc[k, s:s + len(w)] += np.array([ord(c) * (L + 1) + 1 + j for j, c in enumerate(w)])
        cn[s:s + len(w)] += 1
    ref = (acc / cn).mean(axis=1)
    assert np.allclose(got[:, 0], ref, rtol=1e-4), "sliding-window mean differs from the reference"
    res = run_stats(df, emb, "tf", 100, 0, [0, 17, 33])
    assert res.nn_class.iloc[-1] > res.nn_class.iloc[0] + 0.2 and res.nn_class_p.iloc[-1] < 0.05, "planted class structure not recovered"
    assert res.both_cohesion_z.iloc[-1] > 3, "planted cohesion not recovered"
    def rand_seq(k, motif=None):
        s = list(rng.choice(list("ACGU"), size=k))
        if motif:
            pos = int(rng.integers(0, k - len(motif)))
            s[pos:pos + len(motif)] = list(motif)
        return "".join(s)

    rows = [dict(protein_name="PX", rna_sequence=rand_seq(151, "GCAUG"), binding_label=1) for _ in range(400)]
    rows += [dict(protein_name="PX", rna_sequence=rand_seq(151), binding_label=0) for _ in range(1200)]
    acc: dict = {}
    accumulate(acc, pd.DataFrame(rows), "eclip")
    cnt, ns = acc[("PX", "eclip")]
    pr = profile_from_counts(cnt, ns, 100)
    assert pr is not None and kmer_str(int(np.argmax(pr[0]))) == "GCAUG", "planted 5-mer motif not recovered"
    assert profile_from_counts(cnt, ns, 5000) is None, "minimum positives not enforced"
    assert has_repeat("ACGT" + "CA" * 9 + "GGTT") and has_repeat("A" * 17) and has_repeat("GGAAU" * 4) and not has_repeat("ACGTTGCAAGCTTCGAGGCATCCAGT"), "repeat detector wrong"
    kk = [f"{n}|chip|{c}" for n in ("A", "B", "C", "D", "E", "F") for c in ("K562", "HepG2")]
    pf = np.stack([np.random.default_rng(i // 2).normal(size=NK) + 0.3 * np.random.default_rng(100 + i).normal(size=NK) for i in range(len(kk))])
    rp = reproducibility(kk, pf)
    assert rp.top1.iloc[0] == 6 and rp.median_r_same_protein.iloc[0] > 0.8, "reproducibility statistic wrong"
    base = {c: rng.normal(size=NK) for c in grp}
    keys, prof = [], []
    for i in list(range(0, 90)) + list(range(240, 260)):
        keys.append(f"{nm[i]}|chip")
        prof.append(base[cls[i]] + rng.normal(size=NK) * 1.5)
    for i in list(range(120, 200)) + list(range(240, 260)):
        keys.append(f"{nm[i]}|eclip")
        prof.append(base[cls[i]] + rng.normal(size=NK) * 1.5)
    kmer = (keys, np.stack(prof).astype(np.float32))
    ks = kmer_stats(df, emb, kmer, [0, 33], 100, 0)
    r0 = ks[(ks.layer == 0) & (ks.group == "chip-chip") & (ks.target == "pearson_5mer")].rho.iloc[0]
    r33 = ks[(ks.layer == 33) & (ks.group == "chip-chip") & (ks.target == "pearson_5mer")].rho.iloc[0]
    assert r33 > r0 + 0.05 and ks[(ks.layer == 33)].p.min() < 0.05, "planted profile similarity not recovered"
    d = dual_test(keys, kmer_similarity(kmer[1])[0], 200, 0)
    assert d["n_both"] == 20 and d["z"] > 3, "planted dual-protein similarity not recovered"
    dfp = df.assign(domain_group=cls)
    pr_ = predict_profiles(emb, dfp, keys, kmer[1], "chip", [33], 0, n_perm=5)
    assert pr_.mean_r_random_5fold.iloc[0] > 0.15, "ridge prediction of the planted profile failed"
    pk = np.zeros((1, NK), dtype=np.float32)
    pk[0, [int(np.where(np.array([kmer_str(j) for j in range(NK)]) == "GAUAA")[0][0])]] = 5.0
    mc = motif_controls(["GATA1|chip"], pk)
    assert len(mc) == 1 and bool(mc.in_top20.iloc[0]), "known-consensus control failed"
    with tempfile.TemporaryDirectory() as td:
        build_html(df, emb, [0, 33], "tf", 0, Path(td) / "m.html", demo=True, kmer=kmer)
        assert (Path(td) / "m.html").stat().st_size > 20000
        plot_stats(res, Path(td) / "s.png")
        plot_kmer_stats(ks, Path(td) / "k.png")
        assert (Path(td) / "s.png").exists() and (Path(td) / "k.png").exists()
    if args.demo_html:
        build_html(df, emb, [0, 18, 33], "tf", 0, resolve(args.demo_html), demo=True, kmer=kmer)
        print("demo page written to", resolve(args.demo_html))
    print("selftest passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["proteins", "embed", "kmer", "annot", "stats", "kmerstats", "patterns", "predict", "reproducibility", "map", "selftest"])
    ap.add_argument("--out_dir", default=OUT_DEFAULT)
    ap.add_argument("--tf_fasta", default="share_tf/final/encode_tf_chipseq_proteins.fasta")
    ap.add_argument("--rbp_tsv", default="data/raw/eclip_skipper/manifests/encode_eclip_rbp_id_best_acc_seq.tsv")
    ap.add_argument("--eclip_tsv", default="results/encode_map/encode_eclip_grch38.tsv")
    ap.add_argument("--chip_tsv", default="results/encode_map/encode_chip_grch38.tsv")
    ap.add_argument("--split_map", default="results/v3b/protein_split_map.tsv")
    ap.add_argument("--tf_pairs", default="data/benchmarks/tf_chipseq/pairs.tsv")
    ap.add_argument("--eclip_pairs", default="data/benchmarks/skipper_eclip/fixlen_151_all.tsv")
    ap.add_argument("--min_pos", type=int, default=100)
    ap.add_argument("--mask_repeats", action="store_true", help="kmer: drop windows with a tandem repeat of a 1-6 nt unit covering 16 nt or more")
    ap.add_argument("--by_cell", action="store_true", help="kmer: one profile per protein, assay and cell line")
    ap.add_argument("--out_name", default="kmer_profiles.npz", help="kmer: output file in out_dir")
    ap.add_argument("--kmer_file", default="kmer_profiles.npz", help="profile file in out_dir used by kmerstats, patterns, predict, map, reproducibility")
    ap.add_argument("--suffix", default="", help="suffix of the result file names of kmerstats and reproducibility")
    ap.add_argument("--chip_def", choices=["tf", "broad"], default="broad")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 18, 22, 26, 33])
    ap.add_argument("--max_len", type=int, default=6000)
    ap.add_argument("--n_perm", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--demo_html", default="")
    ap.add_argument("--layer_step", type=int, default=3, help="predict: evaluate every n-th layer")
    ap.add_argument("--refresh", action="store_true", help="annot: fetch UniProt again")
    args = ap.parse_args()
    {"proteins": stage_proteins, "embed": stage_embed, "kmer": stage_kmer, "annot": stage_annot, "stats": stage_stats, "kmerstats": stage_kmerstats,
     "patterns": stage_patterns, "predict": stage_predict, "reproducibility": stage_reproducibility, "map": stage_map, "selftest": stage_selftest}[args.stage](args)


if __name__ == "__main__":
    main()
