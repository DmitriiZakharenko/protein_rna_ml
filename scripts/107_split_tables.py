#!/usr/bin/env python3
"""Script 107: split the project table into four files for sharing.

Input:  data/external/kd_audit/kd_project_table.tsv.gz (script 98), verification_gold/<PMID>.json (independent second confirmation of tiers A and B)
Output: data/external/kd_audit/tables/
  kd_table_1_gold.tsv.gz           rows with a point Kd, protein, RNA and method confirmed twice (first reading and independent second reading)
  kd_table_2_confirmed_no_kd.tsv.gz  rows whose protein, RNA and construct are confirmed but that have no usable point Kd (limits, values only in a supplement, value error)
  kd_table_3_uncertain.tsv.gz      everything else of the hand-curated rows (entity problems, not confirmed, not checked)
  kd_table_4_highthroughput.tsv.gz the four high-throughput papers (166,454 rows), own assay flags
  tables_README.md, tables_summary.tsv
Every hand-curated row lands in exactly one of tables 1 to 3. Columns of the project table are kept and extended with: second_check (confirmed, error, cannot_confirm, not_run),
second_check_field (fields the second reader marked), kd_approx_from_figure, table_reason.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
OUT = D / "tables"
OUT.mkdir(exist_ok=True)


def main():
    t = pd.read_csv(D / "kd_project_table.tsv.gz", sep="\t", dtype=str)
    for c in [c for c in t.columns if c.startswith("flag_")]:
        t[c] = t[c].astype(str).str.lower().eq("true")
    gold = {}
    for f in (D / "verification_gold").glob("*.json"):
        try:
            for r in json.load(open(f)):
                gold[(f.stem, str(r["row_id"]))] = r
        except Exception:
            pass
    prom = {}
    pf = D / "gold_promoted.tsv"
    if pf.exists():
        for r in pd.read_csv(pf, sep="\t", dtype=str).fillna("").itertuples():
            prom[(r.pmid, r.row_id)] = r
    keys = list(zip(t.pubmed_id, t.row_id))
    g = [gold.get(k) for k in keys]
    t["second_check"] = [(("confirmed_after_correction" if (k in prom and x["status"] == "error" and prom[k].fixed_fields) else
                           "confirmed" if (k in prom and x["status"] == "error" and prom[k].ligand_note) else x["status"]) if x else "not_run") for k, x in zip(keys, g)]
    t["ligand_note"] = [(prom[k].ligand_note if k in prom else "") for k in keys]
    t["second_check"] = t["second_check"].replace({"confirmed_after_correction": "confirmed"})
    t["second_check_field"] = [("" if not x or x["status"] == "confirmed" or sc == "confirmed" else ";".join(
        k.replace("_ok", "") for k in ("value_ok", "protein_ok", "rna_ok", "method_ok") if str(x.get(k)) == "no") or str(x.get("ligand", ""))) for x, sc in zip(g, t["second_check"])]
    t["kd_approx_from_figure"] = [bool(x and x.get("value_ok") == "approx") for x in g]
    t["second_check_comment"] = [(x.get("comment", "") if x else "") for x in g]
    # RNA sequence class, extreme values, inhibition constants
    rs = t.rna_sequence_chain1.fillna("").str.replace(r"\s", "", regex=True)
    t["rna_seq_class"] = ["" if not x else "ACGU" if set(x) <= set("ACGU") else "unknown_N" if "N" in x else "modified_or_other" for x in rs]
    kdf = pd.to_numeric(t.kd_M, errors="coerce")
    t["kd_extreme"] = (kdf < 1e-11) | (kdf > 1e-3)
    ki = t.method.fillna("").str.contains("inhibition", case=False) | t.second_check_comment.fillna("").str.contains(r"\bKI\b|inhibition constant", regex=True)
    t["value_type"] = ["inhibition constant KI" if k else "Kd" for k in ki]
    t.loc[ki & (t.kd_use == "point"), "kd_use"] = "none"
    hand = t.quality_tier != "H"
    ent = t.flag_construct_or_mutation | t.flag_rna | t.flag_protein_identity | t.flag_not_single_protein | t.flag_not_protein_rna_or_not_in_paper
    ent2 = t.second_check_field.str.contains("protein|rna|method|not_rna|complex", regex=True)
    reason = pd.Series("", index=t.index)
    cat = pd.Series("", index=t.index)
    dupcols = ["pubmed_id", "protein", "protein_mutation", "uniprot_id", "protein_region", "rna", "rna_mutation", "rna_sequence_chain1", "rna_sequence_chain2", "kd_M", "method"]
    t["_rid"] = pd.to_numeric(t.row_id, errors="coerce")
    first = t[hand].sort_values("_rid").groupby(dupcols, dropna=False).row_id.transform("first")
    t["duplicate_of"] = ""
    isdup = first.reindex(t.index).notna() & (first.reindex(t.index) != t.row_id)
    t.loc[isdup, "duplicate_of"] = first.reindex(t.index)[isdup]
    conf = hand & (t.second_check == "confirmed") & (t.kd_use == "point") & (t.rna_seq_class != "unknown_N") & (t.duplicate_of == "")
    cat[conf] = "1"; reason[conf] = "value, protein, RNA and method confirmed by two independent readings"
    corr = conf & t.apply(lambda r: (r.pubmed_id, r.row_id) in prom and bool(prom[(r.pubmed_id, r.row_id)].fixed_fields), axis=1)
    reason[corr] = "confirmed after the correction of the second reading (" + t.apply(lambda r: prom.get((r.pubmed_id, r.row_id)).fixed_fields if (r.pubmed_id, r.row_id) in prom else "", axis=1) + ")"
    reason[conf & (t.ligand_note == "peptide")] = "confirmed, the ligand is a peptide"
    # table 2: entity sure, no usable point Kd
    ok_entity = hand & ~ent & ~ent2 & (t.quality_tier.isin(["A", "B", "C"])) & (cat == "")
    no_kd = ok_entity & ((t.kd_use != "point") | t.flag_value | t.flag_limit_stored_as_point_value | (t.second_check_field.str.contains("value")))
    cat[no_kd] = "2"
    reason[no_kd & (t.kd_use == "censored")] = "the paper gives a limit (Kd above or below a bound), protein and RNA confirmed"
    reason[no_kd & (t.kd_use != "censored") & (t.kd_use != "point")] = "no usable Kd stored, protein and RNA confirmed"
    reason[no_kd & (t.kd_use == "point")] = "protein and RNA confirmed, the stored Kd is not reliable (value flag)"
    # rows that are tier A or B but not confirmed by the second reading keep their first-pass status in table 2 only when the second reader found nothing wrong
    left = hand & (cat == "")
    cat[left] = "3"
    reason[left & (t.second_check == "error")] = "second reader found an error: " + t.second_check_field
    reason[left & (t.second_check == "cannot_confirm")] = "second reader could not confirm"
    reason[left & ent] = "entity problem after the first reading (protein, RNA, construct, complex or not protein-RNA)"
    reason[left & (t.quality_tier == "D")] = "value could not be verified or the paper was not available"
    reason[left & (reason == "")] = "not confirmed"
    reason[left & (t.duplicate_of != "") & (t.second_check == "confirmed")] = "exact duplicate of row " + t.duplicate_of
    reason[left & (t.rna_seq_class == "unknown_N") & (t.second_check == "confirmed")] = "RNA sequence contains N (unknown base)"
    t["table_reason"] = reason
    t["confirmation_level"] = ""
    cl = hand & (cat == "1")
    t.loc[cl, "confirmation_level"] = "two readings"
    t.loc[cl & (t.audit_verdict == "UNVERIFIABLE"), "confirmation_level"] = "second reading only, first reading could not check the value"
    # first reading flags are kept under their own name, the flags of table 1 are cleared because the second reading confirmed or the correction was applied
    for c in [c for c in t.columns if c.startswith("flag_")]:
        t["first_reading_" + c] = t[c]
        t.loc[cl, c] = False
    t.loc[~hand, "table_reason"] = "high-throughput assay, see kd_use"
    t["_cat"] = cat
    t.loc[~hand, "_cat"] = "4"
    names = {"1": "kd_table_1_gold", "2": "kd_table_2_confirmed_no_kd", "3": "kd_table_3_uncertain", "4": "kd_table_4_highthroughput"}
    rows = []
    for k, nme in names.items():
        s = t[t._cat == k].drop(columns="_cat")
        s.to_csv(OUT / f"{nme}.tsv.gz", sep="\t", index=False)
        rows.append((nme, len(s), s.pubmed_id.nunique(), s.quality_tier.value_counts().to_dict()))
        print(nme, len(s), "papers", s.pubmed_id.nunique())
    pd.DataFrame(rows, columns=["table", "rows", "papers", "tiers"]).to_csv(OUT / "tables_summary.tsv", sep="\t", index=False)
    r3 = t[t._cat == "3"].table_reason.str.replace(r":.*", "", regex=True).value_counts()
    print(r3.to_string())
    r1 = t[t._cat == "1"]
    print("approximate from figure in table 1:", int(r1.kd_approx_from_figure.sum()))
    (OUT / "tables_README.md").write_text(README.format(
        n1=len(t[t._cat == "1"]), p1=t[t._cat == "1"].pubmed_id.nunique(), n2=len(t[t._cat == "2"]), p2=t[t._cat == "2"].pubmed_id.nunique(),
        n3=len(t[t._cat == "3"]), p3=t[t._cat == "3"].pubmed_id.nunique(), n4=len(t[t._cat == "4"]), a1=int(r1.kd_approx_from_figure.sum()),
        reasons="\n".join(f"| {k} | {v} |" for k, v in r3.items())))


README = """# Four tables of the KDBI-RP data

The project table (`../kd_project_table.tsv.gz`) is split by how far a row can be trusted. Every hand-curated row is in exactly one of tables 1 to 3, and the high-throughput rows are in table 4. All files have the columns of the project table (see `../kd_project_table_README.md`) and four more: `second_check`, `second_check_field`, `second_check_comment` and `kd_approx_from_figure`, plus `table_reason`.

| File | Rows | Papers | Content |
|---|---|---|---|
| `kd_table_1_gold.tsv.gz` | {n1:,} | {p1} | A point Kd with protein (species, UniProt entry, region, mutation), RNA (sequence), method and value confirmed by the first reading and by a second, independent reading of the paper |
| `kd_table_2_confirmed_no_kd.tsv.gz` | {n2:,} | {p2} | Protein, RNA and construct confirmed, but no usable point Kd (the paper gives a limit, no value is stored, or the stored value is not reliable) |
| `kd_table_3_uncertain.tsv.gz` | {n3:,} | {p3} | An entity problem (complex, not protein-RNA, wrong construct or RNA that could not be corrected), a value or entity the second reading could not confirm, or a paper that was not available |
| `kd_table_4_highthroughput.tsv.gz` | {n4:,} | 4 | The four high-throughput papers (RNA-MaP MS2, HiTS-RAP, yeast PUF4, human PUM1 and PUM2), kept separate. `kd_use` marks values at the limit of the assay (`assay_limit`) |

## Additional columns

- `rna_seq_class`: ACGU (only A, C, G, U), modified_or_other (for example (m6A) or X for an abasic site, kept on purpose) or unknown_N (the sequence contains N, such rows are not in table 1).
- `duplicate_of`: row id of an identical earlier row (same paper, protein, construct, RNA, Kd and method). Only the first copy is in table 1.
- `kd_extreme`: the Kd is below 1e-11 M or above 1e-3 M. In table 1 these are values printed in the paper (extrapolations to 25 C or to high salt), for example 2.1e-12 M and 2.2e-2 M of PMID 35876068.
- `value_type`: Kd or inhibition constant KI. KI rows have `kd_use` none.
- `confirmation_level`: two readings, or second reading only (the first reading could not check the value, 8 rows).
- `first_reading_flag_*`: the problem flags of the first reading. In table 1 the `flag_*` columns are cleared, because the second reading confirmed the row or its correction was applied.

## Definitions

- **Second reading.** An independent reader received only the corrected row and the paper, without the first reading, and decided for value, protein, RNA, method and ligand type whether the row agrees with the paper. Values that are only drawn on a plot were accepted when the reading from the figure was within a factor of 2 of the stored value ({a1} rows of table 1, flag `kd_approx_from_figure`).
- **Corrected rows.** For rows where the second reader named an error and gave the correct value, sequence, region, label or method explicitly, script 108 wrote the correction into the copy and the row counts as confirmed (`table_reason` lists the corrected fields). The corrections are in `../gold_fixes_log.tsv`.
- **Peptide ligands.** Rows whose ligand is a designed peptide instead of a protein (mainly PMID 19199621) are kept in table 1 with `ligand_note` = peptide, because values and RNA were confirmed.
- **RNA not printed.** When a paper does not print the RNA sequence and nothing contradicts the stored one, the row can stay in table 1. The first reading and second reading mark this in `second_check_comment`.
- **Table 2** contains rows with a limit (Kd above or below a bound) as well. A limit says that the interaction is weak or at least bounded, it is not a measured Kd and it is not counted as a confirmed binder.

## Reasons for table 3

| Reason | Rows |
|---|---|
{reasons}

The tables are built by `scripts/107_split_tables.py`. The first and second reading are documented in `docs/KD_DATABASE_AUDIT.md` and in the audit report.
"""

if __name__ == "__main__":
    main()
