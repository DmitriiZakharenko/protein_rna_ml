#!/usr/bin/env python3
"""Script 91: deep mutational scans of nucleic-acid-binding proteins from MaveDB, normalised to protein-variant tables.

MaveDB (api.mavedb.org, public) stores score sets with the target sequence and one score per protein variant. For each score set this script
writes one table with the full mutated protein sequence, so that the rows have the form (protein sequence, variant, score) of the
other tables in data/sanitized/new_assays/. Readouts are cell-based (growth, reporter, selection), not direct binding measurements,
and the nucleic acid is the one implicit in the assay. The column `readout` is a short fixed description written for each default
score set after reading its MaveDB record, see DEFAULT_SETS.

Stages
  fetch    metadata and score table of every score set (cached in data/raw/mavedb/), MaveDB release not stated by the API.
  build    parse hgvs_pro, check the wild-type residue of every substitution against the translated target sequence, write
           data/sanitized/new_assays/mavedb/<urn>.tsv and data/sanitized/new_assays/mavedb/summary.json.
  selftest parsing and translation on constructed rows (no network).

Variant handling: single and multiple substitutions (p.Gln69Cys, p.[Ile58Val;Gln69Ala]) are applied. Synonymous (=), nonsense (Ter),
insertions, deletions and missing scores are counted and dropped. Numbering is taken from hgvs_pro against the translated target; a score set
whose wild-type residues do not match for more than 1% of its substitutions is written to the summary as `numbering_mismatch` and no
table is produced for it.

Usage (project root)
  python scripts/91_fetch_mavedb_nabp_dms.py fetch
  python scripts/91_fetch_mavedb_nabp_dms.py build
  python scripts/91_fetch_mavedb_nabp_dms.py fetch --urns urn:mavedb:00000010-a-1
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mavedb"
OUT = ROOT / "data" / "sanitized" / "new_assays" / "mavedb"
API = "https://api.mavedb.org/api/v1/score-sets/"

# urn -> (protein, nucleic acid, readout); fields read from the MaveDB record and the report of 2026-12-03, licences are in the record
DEFAULT_SETS = {
    "urn:mavedb:00000010-a-1": ("Pab1 RRM (yeast)", "RNA (cellular poly(A))", "growth complementation"),
    "urn:mavedb:00000012-a-3": ("Gal4 DNA-binding domain", "DNA (Gal4 UAS)", "yeast growth selection SEL_A, 40 h (a-1 is the non-selective control)"),
    "urn:mavedb:00000665-a-1": ("PAX6 paired domain", "DNA (LE9 element, Y1H)", "yeast one-hybrid enrichment, strain LE9 with geneticin"),
    "urn:mavedb:00000071-a-1": ("SpCas9", "DNA (NGG PAM) and guide RNA", "E. coli positive selection"),
}

THREE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
         "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
_B = "TCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {a + b + c: _AA[16 * i + 4 * j + k] for i, a in enumerate(_B) for j, b in enumerate(_B) for k, c in enumerate(_B)}


def translate(dna: str) -> str:
    dna = dna.upper().replace("U", "T")
    return "".join(CODON.get(dna[i:i + 3], "X") for i in range(0, len(dna) - 2, 3)).rstrip("*")


SUB = re.compile(r"^([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")


def parse_hgvs(h: str):
    """List of (wt, pos, mut) or None when the variant is not a pure set of missense substitutions."""
    if not isinstance(h, str) or not h.startswith("p."):
        return None
    body = h[2:]
    parts = body[1:-1].split(";") if body.startswith("[") and body.endswith("]") else [body]
    out = []
    for p in parts:
        m = SUB.match(p)
        if not m or m.group(1) not in THREE or m.group(3) not in THREE:
            return None
        out.append((THREE[m.group(1)], int(m.group(2)), THREE[m.group(3)]))
    return out


def apply(seq: str, subs):
    s = list(seq)
    for wt, pos, mut in subs:
        if pos < 1 or pos > len(s) or s[pos - 1] != wt:
            return None
        s[pos - 1] = mut
    return "".join(s)


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def fname(urn: str) -> str:
    return urn.replace(":", "_")


def stage_fetch(args) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for urn in args.urns:
        (RAW / f"{fname(urn)}.json").write_bytes(get(API + urn))
        (RAW / f"{fname(urn)}.csv").write_bytes(get(API + urn + "/scores"))
        print("fetched", urn)


def stage_build(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for urn in args.urns:
        meta = json.load(open(RAW / f"{fname(urn)}.json"))
        sc = pd.read_csv(RAW / f"{fname(urn)}.csv")
        tg = meta["targetGenes"][0]["targetSequence"]
        seq = translate(tg["sequence"]) if tg["sequenceType"] == "dna" else tg["sequence"]
        prot, na, readout = DEFAULT_SETS.get(urn, ("", "", ""))
        rows, drop = [], dict(not_missense=0, no_score=0, wt_mismatch=0)
        for h, s in zip(sc.hgvs_pro, sc.score):
            subs = parse_hgvs(h)
            if subs is None:
                drop["not_missense"] += 1
                continue
            if pd.isna(s):
                drop["no_score"] += 1
                continue
            mut = apply(seq, subs)
            if mut is None:
                drop["wt_mismatch"] += 1
                continue
            rows.append(dict(variant=";".join(f"{a}{p}{b}" for a, p, b in subs), n_mut=len(subs), score=float(s), protein_sequence=mut))
        n_sub = len(rows) + drop["wt_mismatch"]
        info = dict(title=meta["title"], license=(meta.get("license") or {}).get("shortName"), protein=prot, nucleic_acid=na,
                    readout=readout, target_length=len(seq), rows_in_score_table=len(sc), kept=len(rows), **drop,
                    wt_mismatch_share=drop["wt_mismatch"] / n_sub if n_sub else None)
        if n_sub and drop["wt_mismatch"] / n_sub > 0.01:
            info["status"] = "numbering_mismatch"
        else:
            info["status"] = "ok"
            df = pd.DataFrame(rows)
            df.insert(0, "urn", urn)
            df.insert(1, "wild_type_sequence", seq)
            df.to_csv(OUT / f"{fname(urn)}.tsv", sep="\t", index=False)
        summary[urn] = info
        print(urn, info["status"], f"kept {len(rows)} of {len(sc)}", drop)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def selftest() -> None:
    assert translate("ATGGGTTAA") == "MG" and translate("GGTAAC") == "GN"
    assert parse_hgvs("p.Gln69Cys") == [("Q", 69, "C")]
    assert parse_hgvs("p.[Ile58Val;Gln69Ala]") == [("I", 58, "V"), ("Q", 69, "A")]
    assert parse_hgvs("p.Gln69Ter") is None and parse_hgvs("p.=") is None and parse_hgvs("NA") is None and parse_hgvs(float("nan")) is None
    assert apply("MKQ", [("K", 2, "A")]) == "MAQ" and apply("MKQ", [("R", 2, "A")]) is None and apply("MKQ", [("K", 9, "A")]) is None
    print("selftest OK: translation, hgvs_pro parsing (single, multiple, nonsense, synonymous, missing) and wild-type check")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["fetch", "build", "selftest"])
    ap.add_argument("--urns", nargs="*", default=list(DEFAULT_SETS))
    a = ap.parse_args()
    {"fetch": stage_fetch, "build": stage_build, "selftest": lambda _: selftest()}[a.stage](a)


if __name__ == "__main__":
    main()
