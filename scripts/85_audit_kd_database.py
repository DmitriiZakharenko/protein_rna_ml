#!/usr/bin/env python3
"""Script 85: row-by-row audit of a protein-RNA binding affinity table (Database.xlsx, 175,797 rows on Sheet1).

Expected columns: Num, Protein, protein_mutation, RNA, RNA_mutation, Uniprot ID, protein_source, Protein length (full), Protein length (cropped),
RNA length (chain_1), region, Affinity, Value type, method, PubMed ID, Protein sequences raw, mutated_sequence, mutated_cropped_sequence,
RNA_sequence_chain1, RNA_sequence_chain2.

Stages
  uniprot   fetch the UniProt entry (sequence, length, organism) of every accession of the table (cached).
  pubmed    fetch title, year and journal of every PubMed ID of the table from Europe PMC (cached).
  rows      check every row, write one flag table (data/external/kd_audit/row_flags.tsv.gz) and a summary (summary.json).
  compare   differences between this table and the original KDBI-RP export (file given with --original): rows present in one table only and, per column,
            cells that differ, so that errors can be assigned to the original database or to later editing.
  selftest  checks on constructed rows.

Checks per row (flag names)
  len_full, len_mut, len_crop, len_rna   stored length against the length of the sequence
  region_crop                            the cropped sequence against the region (1-based, inclusive) cut from the mutated full sequence
  mut_syntax, mut_wt, mut_apply, mut_extra, mut_crop   protein mutation notation: parsed, wild-type residue at the position, mutated residue at the
                                         position, further differences between raw and mutated sequence, mutation visible in the cropped sequence
  wild_not_equal                         row marked wild whose mutated sequence differs from the raw sequence
  up_missing, up_len, up_seq             UniProt accession absent in the table or in UniProt, length and sequence against UniProt
  organism                               protein_source against the UniProt organism
  rna_alpha, rna_name, rna_mut           RNA alphabet (ACGU), RNA name such as U20 against the sequence, RNA mutation against the wild-type RNA of the same paper and name
  aff_range, aff_ceiling, value_type     affinity outside 1e-14 to 1e-1, equal to the most frequent maximum value, value type missing
  dup_conflict, dup_exact                same construct and RNA with affinities that differ by more than 3-fold, exactly repeated rows
  del_wt, del_apply                      deletion notation such as 'Del K149-N179': end residues in the raw sequence, mutated sequence equals raw sequence without the segment
  raw_chars                              raw protein sequence with characters outside the 20 amino acids (tab, bar, X)
  rna_name_collision                     one RNA name with several different wild-type sequences in the same paper
  up_name                                protein name of the table shares no word with the UniProt names of the accession (review list, aliases give false positives)
  aff_missing                            affinity empty

Usage (project root)
  python scripts/85_audit_kd_database.py uniprot --xlsx "/path/Database.xlsx"
  python scripts/85_audit_kd_database.py pubmed --xlsx "/path/Database.xlsx"
  python scripts/85_audit_kd_database.py rows --xlsx "/path/Database.xlsx"
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = "data/external/kd_audit"
AA = set("ACDEFGHIKLMNPQRSTVWY")
MUT = re.compile(r"([A-Za-z])\s*(\d+)\s*([A-Za-z])")
REG = re.compile(r"^\s*(\d+)\s*[-–]\s*(\d+)\s*$")
RNA_NAME = re.compile(r"^([ACGU])(\d+)$")
DEL = re.compile(r"(?:del|\u0394)\s*([A-Za-z]?)\s*(\d+)\s*[-\u2013]\s*([A-Za-z]?)\s*(\d+)", re.I)
STOP = {"protein", "wild", "type", "wt", "mutant", "domain", "full", "length", "rrm", "the", "and", "subunit", "isoform", "fragment", "complex", "chain", "cterminal", "nterminal"}


def words(x: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", x.lower()) if len(w) >= 2 and w not in STOP}


def resolve(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_table(xlsx: str) -> pd.DataFrame:
    cache = resolve(OUT) / "sheet1.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    d = pd.read_excel(xlsx, sheet_name="Sheet1", dtype=str, engine="openpyxl")
    resolve(OUT).mkdir(parents=True, exist_ok=True)
    d.to_pickle(cache)
    return d


def http_get(url: str, tries: int = 6) -> str:
    for a in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"}), timeout=90).read().decode()
        except Exception as e:
            print(f"  retry {a + 1}: {e}", flush=True)
            time.sleep(15 * (a + 1))
    raise SystemExit(f"request failed: {url}")


def stage_uniprot(args) -> None:
    d = load_table(args.xlsx)
    accs = sorted({a.strip() for a in d["Uniprot ID"].dropna() if re.match(r"^[A-Z0-9]{6,10}$", a.strip())})
    rows = []
    for i in range(0, len(accs), 80):
        part = accs[i:i + 80]
        txt = http_get("https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode(
            {"format": "tsv", "fields": "accession,length,organism_name,sequence,reviewed,protein_name,gene_names", "query": "accession:(" + " OR ".join(part) + ")"}))
        rows += [l.split("\t") for l in txt.strip().split("\n")[1:]]
        print(f"  UniProt {min(i + 80, len(accs))}/{len(accs)}", flush=True)
        time.sleep(0.5)
    out = pd.DataFrame(rows, columns=["accession", "length", "organism", "sequence", "reviewed", "pname", "genes"])
    out.to_csv(resolve(OUT) / "uniprot.tsv", sep="\t", index=False)
    print(f"{len(accs)} accessions requested, {len(out)} entries returned, not returned {len(set(accs) - set(out.accession))}")


def stage_pubmed(args) -> None:
    d = load_table(args.xlsx)
    ids = sorted({p.strip() for p in d["PubMed ID"].dropna() if p.strip().isdigit()}, key=int)
    rows = []
    for i in range(0, len(ids), 50):
        part = ids[i:i + 50]
        q = "(" + " OR ".join(f"EXT_ID:{p}" for p in part) + ") AND SRC:MED"
        txt = http_get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({"query": q, "format": "json", "pageSize": 100, "resultType": "lite"}))
        for r in json.loads(txt)["resultList"]["result"]:
            rows.append(dict(pmid=r.get("pmid", r.get("id")), title=r.get("title", ""), year=r.get("pubYear", ""), journal=r.get("journalTitle", ""), doi=r.get("doi", ""), authors=r.get("authorString", "")[:80]))
        print(f"  Europe PMC {min(i + 50, len(ids))}/{len(ids)}", flush=True)
        time.sleep(0.4)
    out = pd.DataFrame(rows)
    out.to_csv(resolve(OUT) / "pubmed.tsv", sep="\t", index=False)
    print(f"{len(ids)} PubMed IDs requested, {len(out)} records returned, not returned {len(set(ids) - set(out.pmid.astype(str)))}")


def parse_prot_mut(s: str):
    s = (s or "").strip()
    if s.lower() == "wild":
        return "wild", []
    muts = [(a.upper(), int(n), b.upper()) for a, n, b in MUT.findall(s)]
    if re.search(r"del|Δ|ins|trunc|sub|\+|fus", s, re.I) and not muts:
        return "indel", []
    if re.search(r"del|Δ|ins|trunc|fus", s, re.I):
        return "mixed", muts
    return ("point" if muts else "unparsed"), muts


def expected_crop(mut_seq: str, region: str):
    r = (region or "").strip()
    if r.lower() == "full-length":
        return mut_seq
    m = REG.match(r)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return mut_seq[a - 1:b] if 1 <= a <= b <= len(mut_seq) else None
    segs = re.findall(r"(\d+)\s*[-–]\s*(\d+)", r)
    if segs and re.fullmatch(r"[\d\s,/\-–;]+", r):
        out = ""
        for a, b in segs:
            a, b = int(a), int(b)
            if not (1 <= a <= b <= len(mut_seq)):
                return None
            out += mut_seq[a - 1:b]
        return out
    return None


def check_row(row: dict, up: dict | None, wild_rna: dict) -> dict:
    f = {}
    raw, mut, crop = row["raw"], row["mut"], row["crop"]
    f["len_full"] = row["L_full"] is not None and len(raw) != row["L_full"]
    f["len_mut"] = len(mut) != len(raw)
    f["len_crop"] = row["L_crop"] is not None and len(crop) != row["L_crop"]
    f["len_rna"] = row["L_rna"] is not None and len(row["rna"]) != row["L_rna"]
    exp = expected_crop(mut, row["region"])
    f["region_crop"] = None if exp is None else exp != crop
    kind, muts = parse_prot_mut(row["pmut"])
    f["mut_syntax"] = kind in ("unparsed", "indel", "mixed")
    f["wild_not_equal"] = kind == "wild" and mut != raw
    f["mut_wt"] = f["mut_apply"] = f["mut_extra"] = f["mut_crop"] = False
    if kind in ("point", "mixed") and len(mut) == len(raw):
        diff = {i + 1 for i, (x, y) in enumerate(zip(raw, mut)) if x != y}
        pos = set()
        for wt, p, mt in muts:
            pos.add(p)
            if not (1 <= p <= len(raw)) or raw[p - 1] != wt:
                f["mut_wt"] = True
            if not (1 <= p <= len(mut)) or mut[p - 1] != mt:
                f["mut_apply"] = True
        f["mut_extra"] = diff != pos
        m = REG.match(row["region"] or "")
        a = int(m.group(1)) if m else 1
        if exp is not None and (row["region"].strip().lower() == "full-length" or m):
            for wt, p, mt in muts:
                if a <= p <= a + len(crop) - 1 and 0 <= p - a < len(crop) and crop[p - a] != mt:
                    f["mut_crop"] = True
    f["del_wt"] = f["del_apply"] = None
    md = DEL.search(row["pmut"] or "")
    if md:
        a, s0, b, e0 = md.group(1).upper(), int(md.group(2)), md.group(3).upper(), int(md.group(4))
        f["del_wt"] = not (1 <= s0 <= e0 <= len(raw)) or (a != "" and raw[s0 - 1] != a) or (b != "" and raw[e0 - 1] != b)
        f["del_apply"] = not (1 <= s0 <= e0 <= len(raw)) or mut != raw[:s0 - 1] + raw[e0:]
    f["raw_chars"] = bool(set(row["raw_unstripped"]) - AA)
    f["up_missing"] = up is None
    f["up_len"] = f["up_seq"] = f["organism"] = None
    if up is not None:
        f["up_len"] = up["length"] != len(raw)
        f["up_seq"] = up["sequence"] != raw
        f["organism"] = bool(row["psource"]) and row["psource"].split()[0].lower() not in up["organism"].lower()
    seq = row["rna"]
    f["rna_alpha"] = bool(set(seq.upper()) - set("ACGU")) or seq != seq.upper()
    m = RNA_NAME.match((row["rna_name"] or "").strip())
    f["rna_name"] = bool(m) and (seq != m.group(1) * int(m.group(2)))
    f["rna_mut"] = None
    rm = (row["rmut"] or "").strip()
    if rm and rm.lower() != "wild":
        ref = wild_rna.get((row["pmid"], row["rna_name"]))
        if ref and len(ref) == len(seq):
            toks = [(a.upper(), int(n), b.upper()) for a, n, b in MUT.findall(rm)]
            if toks:
                diff = {i + 1 for i, (x, y) in enumerate(zip(ref, seq)) if x != y}
                ok = all(1 <= p <= len(ref) and ref[p - 1] == a and seq[p - 1] == b for a, p, b in toks)
                f["rna_mut"] = (not ok) or diff != {p for _, p, _ in toks}
    return f


def stage_rows(args) -> None:
    out = resolve(OUT)
    d = load_table(args.xlsx)
    up = pd.read_csv(out / "uniprot.tsv", sep="\t", dtype=str).fillna("") if (out / "uniprot.tsv").exists() else pd.DataFrame(columns=["accession", "length", "organism", "sequence"])
    upd = {r.accession: dict(length=int(r.length), organism=r.organism, sequence=r.sequence, pname=getattr(r, "pname", "") or "", genes=getattr(r, "genes", "") or "") for r in up.itertuples()}
    toint = lambda x: int(x) if isinstance(x, str) and x.strip().isdigit() else None
    wild_rna: dict = {}
    for pm, nm, rm, sq in zip(d["PubMed ID"], d["RNA"], d["RNA_mutation"], d["RNA_sequence_chain1"]):
        if isinstance(rm, str) and rm.strip().lower() == "wild" and isinstance(sq, str):
            wild_rna.setdefault((pm, nm), sq)
    aff = pd.to_numeric(d["Affinity"], errors="coerce")
    ceiling = aff.value_counts().idxmax() if aff.notna().any() else None
    top = aff.max()
    flags = []
    s = lambda x: x if isinstance(x, str) else ""
    for i, r in enumerate(d.itertuples(index=False)):
        row = dict(raw_unstripped=s(r[26]).strip("\n"), raw=s(r[26]).strip(), mut=s(r[27]).strip(), crop=s(r[28]).strip(), rna=s(r[29]).strip(), L_full=toint(r[12]), L_crop=toint(r[13]), L_rna=toint(r[14]),
                   region=s(r[16]), pname=s(r[1]), pmut=s(r[2]), rmut=s(r[6]), rna_name=s(r[3]), psource=s(r[8]), pmid=r[23])
        acc = s(r[9]).strip()
        f = check_row(row, upd.get(acc), wild_rna)
        u = upd.get(acc)
        f["up_name"] = None if u is None else not (words(row["pname"]) & words(u["pname"] + " " + u["genes"]))
        a = aff.iloc[i]
        f["aff_missing"] = bool(np.isnan(a))
        f["aff_range"] = (not np.isnan(a)) and (a < 1e-14 or a > 1e-1)
        f["aff_ceiling"] = bool(a == top)
        f["value_type"] = not isinstance(r[19], str)
        f["Num"], f["pmid"], f["affinity"] = r[0], r[23], a
        flags.append(f)
        if i % 40000 == 0:
            print(f"  row {i}", flush=True)
    F = pd.DataFrame(flags)
    # duplicates
    key = d["PubMed ID"].astype(str) + "|" + d["protein_mutation"].astype(str) + "|" + d["mutated_cropped_sequence"].astype(str).str.slice(0, 60) + "|" + d["RNA_sequence_chain1"].astype(str) + "|" + d["RNA_mutation"].astype(str) + "|" + d["method"].astype(str)
    g = pd.DataFrame(dict(k=key, a=aff))
    stats = g.groupby("k").a.agg(["min", "max", "size"])
    ratio = (stats["max"] / stats["min"]).where(stats["size"] > 1)
    wild = d[d["RNA_mutation"].astype(str).str.lower() == "wild"]
    nseq = wild.groupby(["PubMed ID", "RNA"]).RNA_sequence_chain1.nunique()
    F["rna_name_collision"] = pd.MultiIndex.from_arrays([d["PubMed ID"], d["RNA"]]).map(lambda k: nseq.get(k, 1) > 1).values
    F["dup_conflict"] = key.map(ratio).fillna(0).values > 3
    F["dup_exact"] = d.duplicated(subset=[c for c in d.columns if c != "Num"], keep="first").values
    F.to_csv(out / "row_flags.tsv.gz", sep="\t", index=False, compression="gzip")
    names = [c for c in F.columns if c not in ("Num", "pmid", "affinity")]
    summ = {c: dict(checked=int(F[c].notna().sum()), flagged=int(F[c].fillna(False).astype(bool).sum())) for c in names}
    summ["rows"] = len(F)
    summ["affinity_ceiling_value"] = float(top)
    summ["affinity_most_frequent_value"] = None if ceiling is None else float(ceiling)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    for c in names:
        print(f"{c:15s} checked {summ[c]['checked']:7d} flagged {summ[c]['flagged']:7d}")



def norm_col(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(c).lower())


def compare_tables(mine: pd.DataFrame, orig: pd.DataFrame, key: str = "Num"):
    """Rows of both tables are matched on the key column (default Num); columns are matched on the lower-case alphanumeric name."""
    mc = {norm_col(c): c for c in mine.columns}
    oc = {norm_col(c): c for c in orig.columns}
    common = [k for k in mc if k in oc and k != norm_col(key)]
    a = mine.set_index(mine[mc[norm_col(key)]].astype(str).str.strip())
    b = orig.set_index(orig[oc[norm_col(key)]].astype(str).str.strip())
    ids = a.index.intersection(b.index)
    res = {"rows_mine": len(a), "rows_original": len(b), "rows_both": len(ids), "only_mine": len(a.index.difference(b.index)), "only_original": len(b.index.difference(a.index)), "columns": {}}
    for k in common:
        x = a.loc[ids, mc[k]].astype(str).str.strip().replace({"nan": ""})
        y = b.loc[ids, oc[k]].astype(str).str.strip().replace({"nan": ""})
        diff = x != y
        res["columns"][mc[k]] = dict(differ=int(diff.sum()), examples=[(i, x[i][:40], y[i][:40]) for i in list(diff[diff].index[:3])])
    res["columns_only_mine"] = [mc[k] for k in mc if k not in oc]
    res["columns_only_original"] = [oc[k] for k in oc if k not in mc]
    return res


def stage_compare(args) -> None:
    if not args.original:
        raise SystemExit("give the original export with --original")
    o = args.original
    orig = pd.read_excel(o, dtype=str) if str(o).lower().endswith((".xlsx", ".xls")) else pd.read_csv(o, dtype=str, sep=None, engine="python")
    res = compare_tables(load_table(args.xlsx), orig)
    (resolve(OUT) / "compare_original.json").write_text(json.dumps(res, indent=1, default=str))
    print({k: v for k, v in res.items() if k != "columns"})
    for c, v in res["columns"].items():
        print(f"{c:35s} differs in {v['differ']:7d} rows", v["examples"][:1])


def stage_selftest(args) -> None:
    assert parse_prot_mut("wild") == ("wild", [])
    assert parse_prot_mut("E109A/D110A/ K112A")[1] == [("E", 109, "A"), ("D", 110, "A"), ("K", 112, "A")]
    assert parse_prot_mut("Del 12-34")[0] == "indel"
    assert expected_crop("ABCDEFGHIJ", "3-5") == "CDE" and expected_crop("ABCDEFGHIJ", "full-length") == "ABCDEFGHIJ"
    assert expected_crop("ABCDEFGHIJ", "1-2, 8-9") == "ABHI" and expected_crop("ABCDE", "3-9") is None
    raw = "MKTAYIAKQR"
    mut = "MKTAYIAKAR"
    base = dict(raw=raw, raw_unstripped=raw, pname="", mut=mut, crop=mut[2:8], rna="UUUU", L_full=10, L_crop=6, L_rna=4, region="3-8", pmut="Q9A", rmut="wild", rna_name="U4", psource="Homo sapiens", pmid="1")
    up = dict(length=10, organism="Homo sapiens (Human)", sequence=raw)
    f = check_row(base, up, {})
    assert not any(v for k, v in f.items() if v is not None and k != "mut_crop"), f
    assert check_row(dict(base, mut="MKTAYIAKQA"), up, {})["mut_apply"], "mutation not applied is missed"
    assert check_row(dict(base, pmut="K9A"), up, {})["mut_wt"], "wrong wild-type residue is missed"
    assert check_row(dict(base, mut="MKTAYIAAAR"), up, {})["mut_extra"], "extra change is missed"
    assert check_row(dict(base, crop="KTAYIA"), up, {})["region_crop"], "wrong crop is missed"
    assert check_row(dict(base, L_full=11), up, {})["len_full"], "wrong length is missed"
    assert check_row(dict(base, rna="UUUT"), up, {})["rna_alpha"], "T in RNA is missed"
    assert check_row(dict(base, rna="UUUA", L_rna=4), up, {})["rna_name"], "RNA name mismatch is missed"
    dl = dict(base, raw="MKTAYIAKQR", pmut="Del T3-I6", mut="MKAKQR", crop="MKAKQR", L_full=10, L_crop=6, region="full-length")
    assert check_row(dl, up, {})["del_apply"] is False and check_row(dl, up, {})["del_wt"] is False, "correct deletion flagged"
    assert check_row(dict(dl, mut="MKTAKQR"), up, {})["del_apply"], "wrong deletion missed"
    assert check_row(dict(base, raw_unstripped="MKT\tAY"), up, {})["raw_chars"], "tab in the protein sequence is missed"
    assert check_row(base, None, {})["up_missing"], "missing UniProt is missed"
    assert check_row(dict(base, rmut="U2A", rna="UAUU"), up, {("1", "U4"): "UUUU"})["rna_mut"] is False
    assert check_row(dict(base, rmut="U3A", rna="UAUU"), up, {("1", "U4"): "UUUU"})["rna_mut"] is True
    A = pd.DataFrame({"Num": ["1", "2", "3"], "Protein": ["a", "b", "c"], "Affinity": ["1e-6", "2e-6", "3e-6"], "mutated_sequence": ["x", "y", "z"]})
    B = pd.DataFrame({"num": ["1", "2", "4"], "Protein": ["a", "B", "d"], "affinity": ["1e-6", "9e-6", "4e-6"]})
    r = compare_tables(A, B)
    assert r["rows_both"] == 2 and r["only_mine"] == 1 and r["only_original"] == 1 and r["columns"]["Protein"]["differ"] == 1 and r["columns"]["Affinity"]["differ"] == 1 and r["columns_only_mine"] == ["mutated_sequence"], r
    print("selftest passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["uniprot", "pubmed", "rows", "compare", "selftest"])
    ap.add_argument("--original", default="", help="compare: original KDBI-RP export (csv or xlsx) with a Num column")
    ap.add_argument("--xlsx", default="/Users/zahalae/Desktop/Work/Freiburg Uni/Database.xlsx")
    args = ap.parse_args()
    {"uniprot": stage_uniprot, "pubmed": stage_pubmed, "rows": stage_rows, "compare": stage_compare, "selftest": stage_selftest}[args.stage](args)


if __name__ == "__main__":
    main()
