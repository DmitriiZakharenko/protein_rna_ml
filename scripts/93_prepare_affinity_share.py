#!/usr/bin/env python3
"""Script 93: prepare the RNAcompete Z-score table and the literature affinity table for sharing.

Outputs go to share_affinity/ (one folder per source, see share_affinity/README.md).

  rnacompete/   RBPZoo RNAcompete 2025 7-mer Z-scores (16,382 7-mers x 176 experiments, 175 distinct protein sequences)
  literature/   hand-curated protein-RNA affinity table ("dataset with affinities.xlsx", 140 rows) with parsed values

The large KDBI-RP export (Database.xlsx) is not touched.

Usage: python scripts/93_prepare_affinity_share.py
"""
from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "share_affinity"
ZFILE = ROOT / "rnacompete_analysis/data/raw/Zscores_RNAcompete2025.txt.gz"
EXPS = ROOT / "results/esm_layer_profile/experiments.tsv"
META = ROOT / "rnacompete_analysis/data/raw/RBPzoo.Experiment_Metadata.Jul_2025.xlsx"
TS1 = ROOT / "rnacompete_analysis/data/raw/TableS1.xlsx"
LIT = ROOT / "data/external/dataset with affinities.xlsx"


def xlsx_df(path: Path, sheet: int = 0) -> pd.DataFrame:
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[sheet]
    rows = list(ws.iter_rows(values_only=True))
    return pd.DataFrame(rows[1:], columns=rows[0])


# ----------------------------------------------------------------------------------------------------------------- RNAcompete
def rnacompete() -> dict:
    d = OUT / "rnacompete"
    d.mkdir(parents=True, exist_ok=True)
    ex = pd.read_csv(EXPS, sep="\t", dtype=str)
    meta = xlsx_df(META).rename(columns={"Sample ID": "experiment_id", "RBP Gene Name": "rbp_gene_name_meta", "Raw Data Filename": "raw_data_filename",
                                         "RNA Source": "rna_source", "Label": "label", "Channel": "channel"})
    meta["rna_source"] = meta["rna_source"].str.strip()
    t1 = xlsx_df(TS1)
    t1 = t1.rename(columns={c: "Average Z-score of top 10" for c in t1.columns if str(c).startswith("Average Z-score of top 10")})
    t1["experiment_id"] = t1["RNAcompete ID(s)"].astype(str).str.split(r"[;,]\s*")
    t1 = t1.explode("experiment_id")
    t1["experiment_id"] = t1["experiment_id"].str.strip()
    t1 = t1.rename(columns={"Construct ID": "construct_id", "Systematic Gene ID": "systematic_gene_id", "Species": "species", "Kingdom": "kingdom",
                            "Domains in construct": "domains_in_construct", "Construct AA seq": "construct_aa_seq",
                            "RNAcompete IUPAC motif(s)": "iupac_motif", "Average Z-score of top 10": "mean_z_top10_7mers"})
    t1 = t1[["experiment_id", "construct_id", "systematic_gene_id", "species", "kingdom", "domains_in_construct", "iupac_motif", "mean_z_top10_7mers",
             "construct_aa_seq"]].drop_duplicates("experiment_id")
    e = ex.merge(meta, on="experiment_id", how="left").merge(t1, on="experiment_id", how="left")
    e["protein_length"] = e["protein_sequence"].str.len()
    e["same_sequence_as_experiments"] = [(a == b) if isinstance(b, str) else None for a, b in zip(e["protein_sequence"], e["construct_aa_seq"])]
    n_diff = int((e["same_sequence_as_experiments"] == False).sum())  # noqa: E712
    e = e.drop(columns=["construct_aa_seq", "same_sequence_as_experiments"])
    e = e[["experiment_id", "protein_name", "construct_id", "systematic_gene_id", "species", "kingdom", "protein_length", "domains_in_construct",
           "iupac_motif", "mean_z_top10_7mers", "rna_source", "label", "channel", "raw_data_filename", "protein_sequence"]]
    e[["experiment_id", "protein_name", "construct_id", "systematic_gene_id", "species", "protein_length", "domains_in_construct", "iupac_motif",
       "protein_sequence"]].to_csv(d / "rnacompete_experiments.tsv", sep="\t", index=False)

    name = dict(zip(e.experiment_id, e.protein_name))
    cons = dict(zip(e.experiment_id, e.construct_id.fillna("")))
    n_cells = n_nan = 0
    zmin, zmax = math.inf, -math.inf
    with gzip.open(ZFILE, "rt") as f, gzip.open(d / "rnacompete_zscores_wide.tsv.gz", "wt", compresslevel=6) as w, \
            gzip.open(d / "rnacompete_zscores_long.tsv.gz", "wt", compresslevel=6) as lg:
        header = f.readline().rstrip("\n").split("\t")
        ids = header[1:]
        assert set(ids) == set(name), "experiment ids of the matrix and of experiments.tsv differ"
        w.write("\t".join(["kmer_rna"] + ids) + "\n")
        lg.write("experiment_id\tprotein_name\tconstruct_id\tkmer_rna\tz_score\tvalue_type\n")
        n_kmers = 0
        for line in f:
            p = line.rstrip("\n").split("\t")
            k = p[0].upper().replace("T", "U")
            n_kmers += 1
            w.write("\t".join([k] + p[1:]) + "\n")
            for i, v in zip(ids, p[1:]):
                n_cells += 1
                if v in ("", "NA", "nan", "NaN"):
                    n_nan += 1
                    continue
                z = float(v)
                zmin, zmax = min(zmin, z), max(zmax, z)
                lg.write(f"{i}\t{name[i]}\t{cons[i]}\t{k}\t{v}\tRNAcompete 7-mer Z-score\n")
    return dict(n_experiments=len(ids), n_proteins_distinct_sequences=int(ex.protein_sequence.nunique()), n_kmers=n_kmers, n_cells=n_cells, n_missing=n_nan,
                z_min=zmin, z_max=zmax, experiments_with_tableS1_match=int(e.construct_id.notna().sum()),
                sequence_differs_from_tableS1=n_diff)


# ----------------------------------------------------------------------------------------------------------------- Eukarya
def eukarya() -> dict:
    d = OUT / "rnacompete_eukarya"
    d.mkdir(parents=True, exist_ok=True)
    base = ROOT / "rnacompete_analysis/eukarya/data"
    ex = pd.read_csv(base / "metadata/experiments.tsv", sep="\t", dtype=str).rename(columns={"hyb_id": "experiment_id", "gene_name": "protein_name"})
    ex["organism"] = ex["organism"].str.replace("_", " ")
    raw_seq = ex["protein_sequence"]
    ex["protein_sequence"] = raw_seq.str.replace(r"\d", "", regex=True)
    ex["sequence_note"] = ["digits removed (numbering artifact in the source table, result equals the Table S1 construct of 2025)" if a != b else "" for a, b in zip(raw_seq, ex["protein_sequence"])]
    ex["protein_length"] = ex["protein_sequence"].str.len()
    ex[["experiment_id", "protein_name", "organism", "protein_length", "protein_sequence"]].to_csv(d / "eukarya_experiments.tsv", sep="\t", index=False)
    ids, mats, kmers = [], {"z_setA": [], "z_setB": [], "z_setAB": []}, None
    for e in ex.experiment_id:
        t = pd.read_csv(base / "kmers" / f"{e}_zscores.tsv", sep="\t", dtype=str)
        if kmers is None:
            kmers = t["kmer"].tolist()
        assert t["kmer"].tolist() == kmers, e
        ids.append(e)
        for k in mats:
            mats[k].append(t[k].tolist())
    name = dict(zip(ex.experiment_id, ex.protein_name))
    org = dict(zip(ex.experiment_id, ex.organism))
    nmiss = 0
    with gzip.open(d / "eukarya_zscores_setAB_wide.tsv.gz", "wt", compresslevel=6) as w, gzip.open(d / "eukarya_zscores_long.tsv.gz", "wt", compresslevel=6) as lg:
        w.write("\t".join(["kmer_rna"] + ids) + "\n")
        lg.write("experiment_id\tprotein_name\torganism\tkmer_rna\tz_setA\tz_setB\tz_setAB\tvalue_type\n")
        for j, k in enumerate(kmers):
            kr = k.upper().replace("T", "U")
            w.write("\t".join([kr] + [mats["z_setAB"][i][j] for i in range(len(ids))]) + "\n")
            for i, e in enumerate(ids):
                a, b, c = mats["z_setA"][i][j], mats["z_setB"][i][j], mats["z_setAB"][i][j]
                nmiss += sum(x in ("", "NA", "nan") for x in (a, b, c))
                lg.write(f"{e}\t{name[e]}\t{org[e]}\t{kr}\t{a}\t{b}\t{c}\tRNAcompete 7-mer Z-score\n")
    return dict(n_experiments=len(ids), n_kmers=len(kmers), n_distinct_sequences=int(ex.protein_sequence.nunique()), n_organisms=int(ex.organism.nunique()),
                missing_values=nmiss)


# ----------------------------------------------------------------------------------------------------------------- ucRBP
def ucrbp() -> dict:
    d = OUT / "rnacompete_ucrbp"
    d.mkdir(parents=True, exist_ok=True)
    base = ROOT / "rnacompete_analysis/ucrbp/data"
    wl = {x.strip() for x in open(ROOT / "configs/ucrbp_23_reproducible.txt") if x.strip() and not x.startswith("#")}
    ex = pd.read_csv(base / "metadata/experiments.tsv", sep="\t", dtype=str).rename(columns={"hyb_id": "experiment_id", "gene_name": "protein_name"})
    ex = ex.sort_values("experiment_id").reset_index(drop=True)
    assert ex.protein_name.isin(wl).any() and set(ex.protein_name) >= wl and len(wl) == 23
    ex["organism"] = ex["organism"].str.replace("_", " ")
    ex["protein_sequence"] = ex["protein_sequence"].str.replace(r"[\s*]", "", regex=True).str.rstrip("-")
    assert ex.protein_sequence.str.fullmatch("[ACDEFGHIKLMNPQRSTVWYX]+").all()
    ex["protein_length"] = ex["protein_sequence"].str.len()
    ex["reproducible"] = ["yes" if g in wl else "no" for g in ex.protein_name]
    ex[["experiment_id", "protein_name", "organism", "protein_length", "reproducible", "protein_sequence"]].to_csv(d / "ucrbp_experiments.tsv", sep="\t", index=False)
    ids = ex.experiment_id.tolist()
    rep = set(ex.experiment_id[ex.reproducible == "yes"])
    kmers = None
    ab = []
    ab_rep = {}
    for e in ids:
        t = pd.read_csv(base / "kmers" / f"{e}_zscores.tsv", sep="\t", dtype={"kmer": str})
        if kmers is None:
            kmers = t["kmer"].tolist()
        assert t["kmer"].tolist() == kmers, e
        ab.append(t["z_setAB"].to_numpy(dtype=float))
        if e in rep:
            ab_rep[e] = (t["z_setA"].to_numpy(dtype=float), t["z_setB"].to_numpy(dtype=float), ab[-1])
    mat = np.vstack(ab)
    n_nan = int(np.isnan(mat).sum())
    name = dict(zip(ex.experiment_id, ex.protein_name))
    org = dict(zip(ex.experiment_id, ex.organism))
    with gzip.open(d / "ucrbp_zscores_setAB_wide.tsv.gz", "wt", compresslevel=6) as w:
        w.write("\t".join(["kmer_rna"] + ids) + "\n")
        for j, k in enumerate(kmers):
            w.write("\t".join([k.upper().replace("T", "U")] + [str(x) for x in mat[:, j].tolist()]) + "\n")
    with gzip.open(d / "ucrbp_reproducible_zscores_long.tsv.gz", "wt", compresslevel=6) as lg:
        lg.write("experiment_id\tprotein_name\torganism\tkmer_rna\tz_setA\tz_setB\tz_setAB\tvalue_type\n")
        for e in ids:
            if e not in rep:
                continue
            za, zb, zc = ab_rep[e]
            for j, k in enumerate(kmers):
                lg.write(f"{e}\t{name[e]}\t{org[e]}\t{k.upper().replace('T', 'U')}\t{za[j]}\t{zb[j]}\t{zc[j]}\tRNAcompete 7-mer Z-score\n")
    return dict(n_experiments=len(ids), n_reproducible_experiments=len(rep), n_reproducible_proteins=len(wl), n_proteins=int(ex.protein_name.nunique()),
                n_kmers=len(kmers), n_distinct_sequences=int(ex.protein_sequence.nunique()), missing_values=n_nan, zmin=float(np.nanmin(mat)), zmax=float(np.nanmax(mat)))


# ----------------------------------------------------------------------------------------------------------------- literature
UNIT = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12}
NUM = r"\d+(?:[.,]\d+)?"


def tonum(s: str) -> float:
    return float(s.replace(",", "."))


def parse_affinity(raw, vtype: str) -> dict:
    """Parse an affinity string into qualifier, value, spread, unit and a flag. Nothing is guessed: a missing unit stays missing."""
    r = dict(qualifier="", value="", sd="", low="", high="", unit="", flag="")
    if raw is None or str(raw).strip() == "":
        r["flag"] = "empty"
        return r
    if not isinstance(raw, (str, int, float)):
        r["flag"] = "not text: Excel converted the cell to a time value, original text lost"
        return r
    s = str(raw).strip().replace(" ", " ").replace("µ", "u").replace("μ", "u").replace("–", "-").replace("−", "-")
    s = re.sub(r"\s+", " ", s)
    m = re.fullmatch(rf"(≈|~|>=|>|<)?\s?({NUM})\s?(?:(?:±|\+-)\s?({NUM}))?\s?(M|mM|uM|nM|pM|nm)?", s, flags=re.I if False else 0)
    if m:
        q, v, sd, u = m.groups()
        u = "nM" if u == "nm" else u
        r.update(qualifier={"≈": "~", "~": "~", ">": ">", ">=": ">=", "<": "<", None: "="}[q], value=tonum(v), sd=tonum(sd) if sd else "", unit=u or "")
    else:
        m = re.fullmatch(rf"({NUM})\s?-\s?({NUM})\s?(M|mM|uM|nM|pM|nm)?", s)
        if m:
            a, b, u = m.groups()
            u = "nM" if u == "nm" else u
            r.update(qualifier="range", low=tonum(a), high=tonum(b), unit=u or "")
        else:
            r["flag"] = "text value, not parsed"
            return r
    if vtype in ("Kd", "IC50") and not r["unit"]:
        r["flag"] = "unit not stated in the table"
    return r


def literature() -> dict:
    d = OUT / "literature"
    d.mkdir(parents=True, exist_ok=True)
    df = xlsx_df(LIT)
    df = df.loc[:, [c for c in df.columns if c is not None]]
    df.insert(0, "source_row", range(2, len(df) + 2))
    c = list(df.columns)
    g = lambda *keys: next(k for k in c if k and all(x in k.lower() for x in keys))
    vt_raw = df[g("value type")]
    vt = []
    for v in vt_raw:
        s = (v or "").lower().replace("\n", " ")
        vt.append("relative Kd (mutated/WT)" if "rel" in s else "Kd" if s == "kd" else "IC50" if s == "ic50" else "unknown")
    out = pd.DataFrame({
        "source_row": df.source_row,
        "protein": df["Protein"].astype(str).str.replace("\n", " "),
        "rna": df["RNA"],
        "interaction_raw": df[g("interaction")],
        "interaction": df[g("interaction")].astype(str).str.strip().str.lower().map(lambda x: "yes" if x == "yes" else "no" if x == "no" else "uncertain"),
        "organism": df["Organism"], "condition": df[g("condition")],
        "uniprot_id": df[g("uniprot")], "protein_length": df[g("protein length")], "rna_length": df[g("rna length")],
    })
    parsed = [parse_affinity(a, v) for a, v in zip(df[g("affinity")], vt)]
    out["affinity_raw"] = [("" if a is None else str(a)) for a in df[g("affinity")]]
    out["value_type_raw"] = vt_raw.astype(str).str.replace("\n", " ").replace("None", "")
    out["value_type"] = vt
    out["qualifier"] = [p["qualifier"] for p in parsed]
    out["value"] = [p["value"] for p in parsed]
    out["sd"] = [p["sd"] for p in parsed]
    out["range_low"] = [p["low"] for p in parsed]
    out["range_high"] = [p["high"] for p in parsed]
    out["unit"] = [p["unit"] for p in parsed]
    for col, src in (("value_M", "value"), ("range_low_M", "range_low"), ("range_high_M", "range_high")):
        out[col] = [float(f"{x * UNIT[u]:.4g}") if (x != "" and u in UNIT and t in ("Kd", "IC50")) else "" for x, u, t in zip(out[src], out["unit"], out["value_type"])]
    out["pKd"] = [(-math.log10(x)) if x != "" and q in ("=", "~") and t == "Kd" else "" for x, q, t in zip(out["value_M"], out["qualifier"], out["value_type"])]
    flags = [p["flag"] for p in parsed]
    for i, (v, t) in enumerate(zip(df[g("affinity")], vt)):
        if t in ("relative Kd (mutated/WT)", "unknown") and not flags[i]:
            flags[i] = "not an absolute Kd" if t != "unknown" else "value type missing or unclear in the table"
        if t == "unknown" and "SELEX" in str(df[g("experiment")].iloc[i]):
            flags[i] = "SELEX fold change or relative binding, not a Kd"
    out["flag"] = flags
    out["correction"] = ""
    # values checked against the papers (see README)
    fix = {
        14: dict(unit="nM", note="unit set to nM: the paper (PMID 20080952, Chao et al. 2010) reports all Kd of this EMSA series in nM, the value itself is only in Fig. 5B (text: deletion of 8 nt abolished binding), not verified"),
        15: dict(unit="nM", note="unit set to nM: the paper (PMID 20080952) gives Kd,app ~500 nM for a KH3-L12-KH4 construct on zipcode[1-54] (read from a page summary, not verified verbatim), same RNA as source row 114"),
        26: dict(qualifier="~", value=7.0, unit="pM", note="source cell was a time value (19:00:00). Replaced by K_D = 7 pM stated for the CS1-LS4 and CS2-LS12 pairs (PMID 40119732, Introduction, citing the PD-SELEX paper). kon/koff of the paper give 6.8 pM (CS1-LS4)"),
        27: dict(qualifier="~", value=7.0, unit="pM", note="source cell was a time value (19:00:00). Replaced by K_D = 7 pM stated for the CS1-LS4 and CS2-LS12 pairs (PMID 40119732). kon/koff of the paper give 6.6 pM (CS2-LS12)"),
        16: dict(qualifier="<", value=0.06, unit="nM", note="qualifier set to <: Table 2 of Wang et al. 2002 (PMID 12202039) reports Kd of NRE34 as an upper bound (text: < 0.06 nM, EMSA limit, true Kd at least 2-fold lower). Source value 0.06 +- 0.02 nM kept"),
    }
    for i, r in enumerate(out.source_row):
        if r in fix:
            f = fix[r]
            out.loc[i, "correction"] = f["note"]
            for k in ("qualifier", "value", "unit"):
                if k in f:
                    out.loc[i, k] = f[k]
            out.loc[i, "flag"] = "corrected from the paper"
            out.loc[i, "value_M"] = float(f"{float(out.loc[i, 'value']) * UNIT[out.loc[i, 'unit']]:.4g}")
            if out.loc[i, "qualifier"] in ("=", "~") and out.loc[i, "value_type"] == "Kd":
                out.loc[i, "pKd"] = -math.log10(out.loc[i, "value_M"])
            else:
                out.loc[i, "pKd"] = ""
    # paper check (2026-12-05): status and note per row, see README
    chk = {}
    def setc(rows, status, note=""):
        for r in rows:
            chk[r] = (status, note)
    setc(range(2, 9), "matches figure", "IGF2BP3 (Nat Commun 2019, doi 10.1038/s41467-019-09769-8), Fig. 3a read from the PDF: fold reductions 19.9, 17.3, 9.9, 6.7, 4.4 and 1.6 (ns) against the wild-type 101-mer (Kd 3.5 nM) match rows 3 to 8, the RNA of each row is not named in the table. Row 2 (0) is presumably the wild-type reference. The paper also lists the Kd of the RNAs (70.5, 61.1, 34.9, 23.8, 15.4 and 5.6 nM), which are not in this table. Not a Kd in the table")
    setc([9, 10, 111, 112, 113], "matches text", "PMID 20080952: 7.3 nM (ZBP1, [1-54]), 4.7 nM (KH34, [1-54]), 3.6 nM (KH34, [1-28]). Rows 9, 10 repeat rows 112, 113 under another protein label")
    setc([11, 12, 13, 14], "not verified", "PMID 20080952: text only says deletion of 2 and 4 nt had no appreciable effect, 6 nt ~10-fold weaker, 8 nt abolished binding. Numbers are in Fig. 5B")
    setc([15, 114], "not verified", "~500 nM probably belongs to a KH3-L12-KH4 linker construct on zipcode[1-54] (PMID 20080952). Row 15 likely repeats row 114")
    setc([16, 17], "matches table", "Wang et al. Cell 2002 (PMID 12202039), Table 2: NRE34 0.06 +- 0.02 nM, NRE-UGG 1.8 +- 0.6 nM (Krel 30). The paper states that the Kd of NRE34 is an upper bound (text: < 0.06 nM, EMSA limit, true Kd at least 2-fold lower)")
    setc([18, 19], "matches table", "Wang et al. Cell 2002 (PMID 12202039), Table 2, mutant protein N1043S/Y1044N/Q1047E: Krel 40 for NRE34 and 1 for NRE-UGG (absolute Kd of the mutant not determined)")
    setc([20, 22], "corrected", "SRSF1 (Nat Commun 2021, PMC7813835): ITC of SRSF1 RRM1 YS gives 11 uM for polyC (row 20) and 21 uM for AACAAA (row 22). The method of both rows was NMR in the source and is now ITC (column correction)")
    setc([24], "value matches text", "SRSF1 (PMC7813835): RRM12 YS on UCAUUGGAU 58 nM (ITC)")
    setc([21], "corrected", "SRSF1 (PMC7813835): the paper has no Kd for SMN1 ESE1 (UUCAGA), only NMR shifts. The 21 uM belongs to AACAAA (row 22). The value was removed (column correction, source value kept in affinity_raw)")
    setc([23], "corrected", "SRSF1 (PMC7813835): the 25 uM of the ITC belongs to AACGAA, the RNA sequence was changed from AACAAA to AACGAA (column correction)")
    setc([25], "corrected", "SRSF1 (PMC7813835): RRM12 YS on UGGAUUUUUCAU, 55 nM. The RNA sequence (source UGGAUUUUCAU, 11 nt) was changed to the 12-nt sequence of the paper (column correction)")
    setc([26, 27], "corrected", "see correction")
    setc([28, 29, 30, 31, 32, 33], "range of a group", "FASTK (FEBS J 2026, doi 10.1111/febs.70155): the paper gives 2.7-10.3 nM over the two single-stranded oligos and 155.8-237.6 nM over double-stranded and loop oligos. Rows 28 to 33 are ssRNA1, ssRNA2, dsRNA, stem loop, internal loop (duplex) and internal loop strand 1, the sequences and lengths equal Supplementary Table 1. The Fig. 2B,C bars have no labels (about 170 nM dsRNA, 5 and 10 nM ssRNA1 and 2, about 155 nM stem loop, 170 nM internal loop and 237 nM strand 1), the exact value of each RNA is not in the paper or supplement")
    setc([34, 35, 36, 37, 38, 39, 40, 45, 50], "matches text", "FASTK (FEBS J 2026): value in the text, the RNA sequence equals Supplementary Table 1 or 2")
    setc([41, 42, 43, 44, 46, 47, 48, 49, 51, 52, 53, 54, 55, 56, 57, 58], "figure only, consistent", "FASTK (FEBS J 2026): value is not in the text. The bars of Fig. 3C (ND6 oligos 1-10), 3D and 4A (ND1, ND2, ND6, COX2, COX3, ncL2, about 7.5, 9, 14, 4, 13 and 8.5 nM) agree with the table by eye, the figures have no numeric labels. RNA sequences of rows 41-52 equal Supplementary Table 2, rows 53-58 equal the transcripts of Supplementary Table 3 by length and order")
    setc([59], "matches figure", "FASTK (FEBS J 2026), Fig. S8B: mutant 2 (R128A, R130A) on ND6 oligo 5, Kd mutant / wild type 33.13 / 26.47 nM, the ratio equals the table value (assignment by value and order)")
    setc([60], "matches figure", "FASTK (FEBS J 2026), Fig. S8B: mutant 3 (R214A, F215A, R217A) on ND6 oligo 5, Kd mutant / wild type 47.84 / 26.47 nM, the ratio equals the table value (assignment by value and order)")
    setc([61], "matches figure", "FASTK (FEBS J 2026), Fig. S8B; Fig. 5C gives 102.5 / 17.0 nM = 6.0 and the text says 5-fold: mutant 4a (R249A, R251A) on ND6 oligo 5, Kd mutant / wild type 71.45 / 26.47 nM, the ratio equals the table value (assignment by value and order)")
    setc([62], "matches figure", "FASTK (FEBS J 2026), Fig. S8B: mutant 4b (K275M, K279M, R286A) on ND6 oligo 5, Kd mutant / wild type 74.68 / 26.47 nM, the ratio equals the table value (assignment by value and order)")
    setc([63], "matches figure", "FASTK (FEBS J 2026), Fig. S8B: mutant 5 (R394A, R396A, K398M, K402M) on ND6 oligo 5, Kd mutant / wild type 39.48 / 26.47 nM, the ratio equals the table value (assignment by value and order)")
    setc([64], "matches figure", "FASTK (FEBS J 2026), Fig. S8C: mutant 6 (R476H) on ND6 oligo 5, Kd mutant / wild type 532.1 / 402.5 nM, the ratio equals the table value (assignment by value and order)")
    setc([65], "matches figure", "FASTK (FEBS J 2026), Fig. S8C: mutant 7 (R492H) on ND6 oligo 5, Kd mutant / wild type 620.5 / 402.5 nM, the ratio equals the table value (assignment by value and order)")
    setc([66], "matches figure", "FASTK (FEBS J 2026), Fig. S8C: mutant 8 (R501H, R503H) on ND6 oligo 5, Kd mutant / wild type 351.9 / 402.5 nM, the ratio equals the table value (assignment by value and order)")
    setc([67], "matches figure", "FASTK (FEBS J 2026), Fig. S8C: mutant 9 (R534H, K536M) on ND6 oligo 5, Kd mutant / wild type 1927.5 / 402.5 nM, the ratio equals the table value (assignment by value and order)")
    setc([68], "matches text", "Cell Rep 2017 (PMC5300891): Kd 20 nM for KH3-KH4 on the 28-nt zipcode. Fig. S4 (WT titration) shows two events, Kd1 0.013 +- 0.001 uM and Kd2 0.41 +- 0.05 uM, and its legend gives about 13 nM for the specific high-affinity binding")
    setc([69], "matches figure", "Cell Rep 2017, Fig. S4 (supplement PDF): KH3 on CACAC 2.0 +- 0.4 uM. Construct is KH3-KH4 with a mutated KH4, not an isolated KH3")
    setc([70], "matches figure", "Cell Rep 2017, Fig. S4: KH4 on UCGGACU 1.1 +- 0.13 uM. An earlier read of the main text, not rechecked, gave about 1.5 uM")
    setc([71, 72, 73, 74, 75, 76, 77, 78, 79, 80], "matches figure", "Cell Rep 2017, Fig. S4 (ITC, read from the PDF): KH3 CAAAC 8.2 +- 1, CAGAC 13.1 +- 2.6, CAUAC 7.3 +- 1.4, CACCC 3.8 +- 0.4, CACGC and CACUC >>20 uM. KH4 UCGAACU 23.0 +- 2.6, UCGUACU 20.3 +- 2.8, UCGGCCU 21.7 +- 2.6, UCGGUCU 4.9 +- 0.59 uM. The figure labels show 5-mers (KH3) and 7-mers (KH4), the table adds flanks to the KH3 sequences. Row 73 is 3.7-fold weaker than WT by the figure values (table comment 3.5-fold)")
    setc(range(81, 87), "matches text", "PUM2 (White et al., RNA 2001, PMID 11780640), Results: Kd of PUM2HD 6.5 nM (C8-30) and 8.5 nM (NRE), of human PUMHD 19 and 54 nM, of PUM2HD-delta repeat 5 10 and 36 nM. The Discussion of the paper assigns 6.5 and 8.5 nM to murine PUM2HD and human PUM-HD for C8-30, which disagrees with its Results. The table follows the Results")
    setc(range(87, 93), "matches figure", "PUM2 (White et al., RNA 2001), Fig. 7B (read from the PDF): IC50 of C0-1 > 1.5 uM, C10-5 75-150 nM, C8-22 and C8-39 and C8-30 < 75 nM, NRE 75-150 nM, sequences agree with the table")
    setc([83, 86], "matches text, organism corrected", "PUM2 (White et al., RNA 2001, PMID 11780640): the protein is the human PUMHD (HsPUMHD, GST fusion), the source organism column said mouse")
    setc(range(93, 100), "matches text", "RBM39 (Nat Commun 2023, PMC10477243), Table 1. The 28-nt SL3 sequence of rows 94-96 equals the transcript of the SL3 template (T7 promoter then GGGATTTCCCCAAATGTGGGAAACTCCC) in Supplementary Data 1 (oligo sc9). Values of >100 uM are lower bounds")
    setc(range(100, 111), "matches text", "RBM5 (PMC10349855), Table 3 (mean of two ITC titrations) and Table 2 (RNA sequences)")
    setc([115, 116, 117], "matches text", "L7Ae (PMC149196): apparent Kd 100, 75 and 28 nM by band shift. Full sequences not in the paper text")
    setc([118, 119, 120], "matches text", "FMRP (Menon et al., J Biol Chem 2005, PMID 16006558): Kd,app ~200 nM (full-length FMRP and BC1), ~260 nM (N-terminus and BC1), ~300 nM (N-terminus and BC200). The paper notes that the true Kd of full-length FMRP is probably lower because the protein aggregates")
    setc([121, 123, 128, 129, 131, 132, 133, 134, 136, 137, 138, 139, 140, 141], "matches text", "RBM15 (J Struct Biol 2026, doi 10.1016/j.jsb.2025.108264): value in the main text. Standard deviations and the dot-blot fits are in Fig. S12 to S14 (supplement not checked). Rows 140 and 141: the text says no detectable binding, the table gives > 1000 nM")
    setc([122, 124, 125, 130, 135], "matches text (rounded)", "RBM15 (J Struct Biol 2026): the text gives a rounded value (~50 nM for FIRRE RRM123, ~100 nM for XIST mutants 2 and 3 and for RRM3), the table has the figure value. Standard deviations are in Fig. S12 to S14 (supplement not checked)")
    setc([126], "text differs", "RBM15 (J Struct Biol 2026): the text says no binding detected for FIRRE mutant 1, the value >453 nM is not in the text (figure or supplement)")
    setc([127], "text differs", "RBM15 (J Struct Biol 2026): the text gives 115 nM for FIRRE mutant 2, the table 114 nM")
    out["paper_check"] = [chk.get(r, ("", ""))[0] for r in out.source_row]
    out["paper_check_note"] = [chk.get(r, ("", ""))[1] for r in out.source_row]
    out.loc[out.source_row.isin([16, 17, 18, 19]), "pubmed_id"] = "12202039"
    for r in (83, 86):
        m = out.source_row == r
        out.loc[m, "organism"] = "Human"
        out.loc[m, "correction"] = "organism set to Human: the protein is the human PUMHD (HsPUMHD, GST fusion) of White et al. 2001 (PMID 11780640), the source column said Mouse (Mus musculus)"
        out.loc[m, "flag"] = "corrected from the paper"
    out.loc[out.source_row == 27, "rna_length"] = 33
    out.loc[out.source_row == 27, "correction"] += ". RNA length set to 33 nt: the CS2 sequence in the paper has 33 nt (source stated 36)"
    out["experiment"] = df[g("experiment")]
    out["doi"] = df[g("paper doi")]
    out["pubmed_id"] = [("" if pd.isna(v) or v == "" else str(int(float(v)))) for v in df[g("pubmed")]]
    out["comments"] = df[g("comments")]
    out["protein_sequence_full"] = df[g("protein sequence full")]
    out["protein_sequence_used"] = df[g("domain/mutations")]
    out["rna_sequence_chain1"] = df[g("chain 1")]
    out["rna_sequence_chain2"] = df[g("chain 2")]
    def _corr(r, text, flag="corrected from the paper"):
        m = out.source_row == r
        out.loc[m, "correction"] = (out.loc[m, "correction"].astype(str) + ("; " if (out.loc[m, "correction"].astype(str) != "").any() else "") + text)
        out.loc[m, "flag"] = flag
    for r in (20, 22):
        out.loc[out.source_row == r, "experiment"] = "ITC"
        _corr(r, "method set to ITC: the paper (PMC7813835, Nat Commun 2021) measured SRSF1 RRM1 YS by ITC, the source said NMR")
    out.loc[out.source_row == 23, "rna_sequence_chain1"] = "AACGAA"
    _corr(23, "RNA sequence set to AACGAA: the 25 uM of the paper (PMC7813835, ITC, RRM1 YS) belongs to AACGAA, the source had AACAAA")
    out.loc[out.source_row == 25, "rna_sequence_chain1"] = "UGGAUUUUUCAU"
    out.loc[out.source_row == 25, "rna_length"] = 12
    _corr(25, "RNA sequence set to UGGAUUUUUCAU (12 nt): the RNA of the paper (PMC7813835), the source had UGGAUUUUCAU (11 nt). Value 55 nM unchanged")
    m21 = out.source_row == 21
    for c in ("qualifier", "value", "sd", "range_low", "range_high", "unit", "value_M", "range_low_M", "range_high_M", "pKd"):
        out.loc[m21, c] = ""
    out.loc[m21, "value_type"] = "unknown"
    _corr(21, "value removed: the paper (PMC7813835) has no Kd for SMN1 ESE1 (UUCAGA), only NMR shifts. The 21 uM belongs to AACAAA (row 22). Source value kept in affinity_raw", "value not supported by the paper")
    # IGF2BP3 (Nat Commun 2019, Fig. 3a): Kd of the 101-mer RNAs in nM, value +- sd (EMSA); the source gave fold changes
    selex = {2: (3.5, 0.7), 3: (70.5, 3.2), 4: (61.1, 3.6), 5: (34.9, 0.7), 6: (23.8, 0.7), 7: (15.4, 0.6), 8: (5.6, 0.8)}
    for r, (v, sd) in selex.items():
        m = out.source_row == r
        out.loc[m, ["value_type", "qualifier", "unit", "experiment"]] = ["Kd", "=", "nM", "EMSA"]
        out.loc[m, "value"] = v
        out.loc[m, "sd"] = sd
        out.loc[m, "value_M"] = float(f"{v * 1e-9:.4g}")
        out.loc[m, "pKd"] = -math.log10(float(f"{v * 1e-9:.4g}"))
        out.loc[m, "interaction"] = "yes"
    out["rna_seq_alphabet_ok"] = [(bool(re.fullmatch("[ACGU]+", s)) if isinstance(s, str) else "") for s in out["rna_sequence_chain1"]]
    out["rna_len_matches_stated"] = [(len(s) == int(l)) if isinstance(s, str) and str(l).isdigit() else "" for s, l in zip(out["rna_sequence_chain1"], out["rna_length"])]
    out["protein_seq_present"] = [isinstance(s, str) and len(s) > 0 for s in out["protein_sequence_used"].where(out["protein_sequence_used"].notna(), out["protein_sequence_full"])]
    out = out.replace({None: ""}).fillna("")
    # rows 9, 10 and 15 repeat rows 112, 113 and 114 (same RNA, same KH3-KH4 construct, same value), rows 18, 19 and 21 have no usable affinity
    out = out[~out.source_row.isin([9, 10, 15, 18, 19, 21])].reset_index(drop=True)
    for c in ("protein_sequence_used", "protein_sequence_full", "rna_sequence_chain1", "rna_sequence_chain2"):
        out[c] = out[c].astype(str).str.replace(r"\s+", "", regex=True)
    out["protein_sequence_used"] = [u if u else f for u, f in zip(out.protein_sequence_used, out.protein_sequence_full)]
    # SRSF1 (Q07955): the source sequences were not SRSF1. Rebuilt from UniProt, RRM1+2 YS = residues 1-196 with Y37S and Y72S (Nat Commun 2021, Methods),
    # RRM1 YS = residues 1-97 (length stated in the source table) with the same two mutations. ITC of this paper used the YS proteins, row 20 included
    srsf1 = "MSGGGVIRGPAGNNDCRIYVGNLPPDIRTKDIEDVFYKYGAIRDIDLKNRRGGPPFAFVEFEDPRDAEDAVYGRDGYDYDGYRLRVEFPRSGRGTGRGGGGGGGGGAPRGRYGPPSRRSENRVVVSGLPPSGSWQDLKDHMREAGDVCYADVYRDGTGVVEFVRKEDMTYAVRKLDNTKFRSHEGETAYIRVKVDGPRSPSYGRSRSRSRSRSRSRSRSNSRSRSYSPRRSRGSPRYSPRHSRSRSRT"
    ys = lambda n: srsf1[:n][:36] + "S" + srsf1[:n][37:71] + "S" + srsf1[:n][72:]
    for r, n in ((20, 97), (22, 97), (23, 97), (24, 196), (25, 196)):
        m = out.source_row == r
        out.loc[m, "protein_sequence_used"] = ys(n)
        out.loc[m, "protein_sequence_full"] = srsf1
    out.loc[out.source_row == 20, "protein"] = "SRSF1 RRM1 YS"
    # ZBP1 (O42254): full-length sequence for all rows of this protein (rows 11 to 14 carried the 158-aa construct in this column)
    out["uniprot_id"] = out.uniprot_id.str.replace(r"\s*\(part\)", "", regex=True)
    out.loc[out.uniprot_id == "O42254", "protein_sequence_full"] = out.loc[out.source_row == 111, "protein_sequence_full"].iloc[0]
    out["protein_length"] = out.protein_sequence_used.str.len()
    out["rna_length"] = out.rna_sequence_chain1.str.len()
    org = {"Human": "Homo sapiens", "Gallus gallus (Chicken)": "Gallus gallus", "Chicken": "Gallus gallus", "Chicken (Gallus gallus)": "Gallus gallus",
           "Mouse (Mus musculus)": "Mus musculus", "Archaeoglobus fulgidus (Archaeon)": "Archaeoglobus fulgidus"}
    out["organism"] = out.organism.map(lambda x: org.get(x, x))

    def _doi(x):
        from urllib.parse import unquote
        x = unquote(str(x)).strip()
        if "PMC1370223" in x:
            return "10.1017/S1355838201010470"
        if "genesdev.cshlp.org/content/24/2/148" in x:
            return "10.1101/gad.1862910"
        x = re.sub(r"^(https?://doi.org/|doi:\s*)", "", x, flags=re.I)
        return x.replace("10.1017.S1355838201010470", "10.1017/S1355838201010470")
    out["doi"] = out.doi.map(_doi)
    out["condition"] = out.condition.str.replace(r"^In vitro", "in vitro", regex=True)
    out.loc[out.experiment == "EMSA ..", "experiment"] = "EMSA"
    keep = ["source_row", "protein", "rna", "organism", "uniprot_id", "protein_length", "rna_length", "interaction", "value_type", "qualifier", "value", "sd", "unit",
            "value_M", "range_low_M", "range_high_M", "pKd", "experiment", "condition", "pubmed_id", "doi", "rna_sequence_chain1", "rna_sequence_chain2",
            "protein_sequence_used", "protein_sequence_full"]
    out[keep].to_csv(d / "literature_affinity.tsv", sep="\t", index=False)
    usable = out[(out.value_M != "") & (out.value_type == "Kd") & (out.qualifier.isin(["=", "~"]))]
    usable[keep].to_csv(d / "literature_affinity_kd_numeric.tsv", sep="\t", index=False)
    return dict(n_rows=len(out), by_value_type=out.value_type.value_counts().to_dict(), by_interaction=out.interaction.value_counts().to_dict(),
                n_kd_numeric_point_or_approx=len(usable), by_qualifier=out.qualifier.value_counts().to_dict(), flags=out.flag.value_counts().to_dict(),
                n_pubmed=int(pd.Series([x for x in out.pubmed_id if x != ""]).nunique()), n_rna_alphabet_not_ok=int((out.rna_seq_alphabet_ok == False).sum()),  # noqa: E712
                n_rna_len_mismatch=int((out.rna_len_matches_stated == False).sum()), n_rows_without_rna_sequence=int((out.rna_sequence_chain1 == "").sum()))  # noqa: E712


def main() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT.parent / "results").mkdir(exist_ok=True)
    s = {"rnacompete": rnacompete(), "rnacompete_eukarya": eukarya(), "rnacompete_ucrbp": ucrbp(), "literature": literature()}
    (OUT.parent / "results" / "share_affinity_summary.json").write_text(json.dumps(s, indent=1, default=str, ensure_ascii=False))
    print(json.dumps(s, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
