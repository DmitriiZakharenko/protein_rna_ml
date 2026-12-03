#!/usr/bin/env python3
"""Script 89: reviewed human proteins labelled as RNA-binding, DNA-binding, both, or without nucleic-acid annotation.

The sets serve as supervision or controls for how a protein embedding or a binding model separates nucleic-acid-binding proteins
from proteins that are not annotated as such. A label comes from annotation only. A protein without annotation is "not annotated",
not shown to be non-binding, so the negative set is a set of likely non-binders and its false-negative rate is unknown.

UniProt query (human, reviewed, length 50-1022 so that ESM-2 takes the full sequence)
  rbp   GO:0003723 (RNA binding, with descendants) or keyword KW-0694
  dbp   GO:0003677 (DNA binding, with descendants) or keyword KW-0238
  both  member of rbp and of dbp
  neg   not GO:0003676 (nucleic acid binding, with descendants), not KW-0694, not KW-0238, annotation score 5 (--neg_score)
  The classes rbp_only, dbp_only, both, neg are exclusive. Columns also hold the UniProt keywords and subcellular location, so that
  stricter negative sets (secreted or membrane proteins) can be cut afterwards.

Stages
  fetch    download the four queries with the UniProt REST API (public queries, no project data sent), write
           data/na_binding_sets/uniprot_raw_<class>.tsv and a manifest with the UniProt release and counts.
  build    merge, drop sequences with non-standard residues, add MMseqs2 clusters (30% identity, 50% coverage) in column cluster30,
           write data/na_binding_sets/na_binding_sets.tsv and a summary of class sizes.
  selftest label logic on constructed rows (no network, no MMseqs2).

Usage (project root)
  python scripts/89_build_na_binding_protein_sets.py fetch
  python scripts/89_build_na_binding_protein_sets.py build
  python scripts/89_build_na_binding_protein_sets.py selftest
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "na_binding_sets"
BASE = "(organism_id:9606) AND (reviewed:true) AND (length:[50 TO 1022])"
FIELDS = "accession,gene_primary,protein_name,length,sequence,keyword,cc_subcellular_location,annotation_score"
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")


def queries(neg_score: int) -> dict:
    rna = "((go:0003723) OR (keyword:KW-0694))"
    dna = "((go:0003677) OR (keyword:KW-0238))"
    return {
        "rbp": f"{BASE} AND {rna}",
        "dbp": f"{BASE} AND {dna}",
        "neg": f"{BASE} AND NOT (go:0003676) AND NOT (keyword:KW-0694) AND NOT (keyword:KW-0238) AND (annotation_score:{neg_score})",
    }


def stream(query: str) -> tuple[str, str]:
    url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode({"query": query, "format": "tsv", "fields": FIELDS})
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read().decode(), r.headers.get("X-UniProt-Release", "")


def stage_fetch(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, q in queries(args.neg_score).items():
        text, rel = stream(q)
        (OUT / f"uniprot_raw_{name}.tsv").write_text(text)
        n = max(0, text.count("\n") - 1)
        manifest[name] = dict(query=q, rows=n, uniprot_release=rel)
        print(f"{name}: {n} rows (UniProt release {rel})")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))


def label(is_rbp: bool, is_dbp: bool, is_neg: bool) -> str:
    if is_neg:
        return "neg"
    return "both" if is_rbp and is_dbp else "rbp_only" if is_rbp else "dbp_only" if is_dbp else ""


def merge(raw: dict) -> pd.DataFrame:
    rbp, dbp, neg = set(raw["rbp"].Entry), set(raw["dbp"].Entry), set(raw["neg"].Entry)
    allr = pd.concat(raw.values()).drop_duplicates("Entry").copy()
    allr["class"] = [label(e in rbp, e in dbp, e in neg and e not in rbp and e not in dbp) for e in allr.Entry]
    allr = allr[allr["class"] != ""]
    return allr[allr.Sequence.map(lambda s: set(s) <= STANDARD)].reset_index(drop=True)


def cluster(df: pd.DataFrame) -> pd.Series:
    with tempfile.TemporaryDirectory() as tmp:
        fa = Path(tmp) / "p.fa"
        fa.write_text("".join(f">{e}\n{s}\n" for e, s in zip(df.Entry, df.Sequence)))
        subprocess.run(["mmseqs", "easy-cluster", str(fa), str(Path(tmp) / "c"), str(Path(tmp) / "t"), "--min-seq-id", "0.3", "-c", "0.5",
                        "--cov-mode", "0", "-v", "1"], check=True)
        pairs = pd.read_csv(Path(tmp) / "c_cluster.tsv", sep="\t", names=["rep", "member"])
    return df.Entry.map(dict(zip(pairs.member, pairs.rep)))


def stage_build(args) -> None:
    raw = {n: pd.read_csv(OUT / f"uniprot_raw_{n}.tsv", sep="\t") for n in ("rbp", "dbp", "neg")}
    df = merge(raw)
    df["cluster30"] = cluster(df)
    df.to_csv(OUT / "na_binding_sets.tsv", sep="\t", index=False)
    summ = df.groupby("class").agg(proteins=("Entry", "size"), clusters=("cluster30", "nunique")).to_dict("index")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def selftest() -> None:
    assert label(True, False, False) == "rbp_only" and label(False, True, False) == "dbp_only"
    assert label(True, True, False) == "both" and label(False, False, True) == "neg" and label(False, False, False) == ""
    mk = lambda ids: pd.DataFrame(dict(Entry=ids, Sequence=["ACDEFG"] * len(ids)))
    raw = dict(rbp=mk(["A", "B"]), dbp=mk(["B", "C"]), neg=mk(["D", "A"]))
    out = merge(raw).set_index("Entry")["class"].to_dict()
    assert out == {"A": "rbp_only", "B": "both", "C": "dbp_only", "D": "neg"}, out
    bad = dict(rbp=pd.DataFrame(dict(Entry=["X"], Sequence=["ACDXU"])), dbp=mk([]), neg=mk([]))
    assert merge(bad).empty
    print("selftest OK: class logic (a protein in a binding query is never negative) and residue filter")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["fetch", "build", "selftest"])
    ap.add_argument("--neg_score", type=int, default=5)
    a = ap.parse_args()
    {"fetch": stage_fetch, "build": stage_build, "selftest": lambda _: selftest()}[a.stage](a)


if __name__ == "__main__":
    main()
