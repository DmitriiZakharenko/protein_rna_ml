#!/usr/bin/env python3
"""Script 98: project-ready table from the corrected KDBI-RP copy.

Input:  data/external/kd_audit/Database_corrected.pkl (scripts 94 and 95), verification records (via script 96), verification_ht/ceilings.json (optional)
Output: data/external/kd_audit/kd_project_table.tsv.gz and kd_project_table_README.md
One row per table row with numeric Kd in M, pKd, protein and RNA fields after the corrections, and quality columns:
  quality_tier  A  hand-curated row, checked against the paper, verdict MATCH and no problem flag
                B  hand-curated row, checked, at least one field corrected from the paper and no entity problem left (complex, not protein-RNA)
                C  hand-curated row, checked, a problem flag remains (see the flag columns)
                D  hand-curated row, not checked against a paper, or the value could not be verified (UNVERIFIABLE)
                H  row of the four high-throughput papers (not checked row by row)
                X  not a protein-RNA affinity of one protein (complex, ligand, value not in the paper)
  kd_use        point (a Kd value), censored (the paper gives a limit, the value is a bound), assay_limit (high-throughput value at the maximum of the assay), none
"""
import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
BIG = {"24727714": "RNA-MaP MS2", "31078383": "human Pumilio", "24809628": "HiTS-RAP", "35927243": "yeast Pumilio"}


def load_stats():
    spec = importlib.util.spec_from_file_location("stats96", ROOT / "scripts/96_audit_statistics.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    st = load_stats()
    recs = st.load("verification")
    recs.update(st.load("verification_supp"))
    df = pd.read_pickle(D / "Database_corrected.pkl")
    df["Num"] = df["Num"].astype(str)
    pm = df["PubMed ID"].astype(str)
    fl = {}
    for (p, n), r in recs.items():
        fl[(p, n)] = st.flags(r)
    flag_names = ["value", "method", "construct_or_mutation", "rna", "protein_identity", "not_single_protein",
                  "not_protein_rna_or_not_in_paper", "limit_stored_as_point_value"]
    for k in flag_names:
        df["flag_" + k] = [bool(fl.get((p, n), {}).get(k, False)) for p, n in zip(pm, df.Num)]
    df["checked"] = df["audit_verdict"].astype(str) != ""
    kd = pd.to_numeric(df["Affinity"], errors="coerce")
    ceilings = {}
    cf = D / "verification_ht/ceilings.json"
    if cf.exists():
        ceilings = json.load(open(cf))
    at_limit = pd.Series(False, index=df.index)
    for p, val in ceilings.items():
        at_limit |= (pm == p) & np.isclose(kd, float(val), rtol=1e-3)
    tf = D / "verification_ht/thresholds.json"
    if tf.exists():
        for p, d in json.load(open(tf)).items():
            at_limit |= (pm == p) & (kd >= float(d["min_censored_M"]) * 0.995)
    hand = ~pm.isin(BIG)
    entity_bad = df.flag_not_single_protein | df.flag_not_protein_rna_or_not_in_paper
    corrected = df["audit_fixes"].astype(str) != ""
    tier = np.where(~hand, "H", "D")
    tier = np.where(hand & df.checked & (df.audit_verdict == "UNVERIFIABLE"), "D", tier)
    any_flag = df[["flag_" + k for k in flag_names[:-1]]].any(axis=1)
    tier = np.where(hand & df.checked & (df.audit_verdict == "MATCH") & ~any_flag, "A", tier)
    tier = np.where(hand & df.checked & (df.audit_verdict != "UNVERIFIABLE") & (df.audit_verdict != "MATCH") & corrected & ~entity_bad, "B", tier)
    tier = np.where(hand & df.checked & (df.audit_verdict != "UNVERIFIABLE") & (tier == "D") & ~entity_bad, "C", tier)
    tier = np.where(hand & df.checked & entity_bad, "X", tier)
    df["quality_tier"] = tier
    key = pm + "|" + df["Uniprot ID"].astype(str) + "|" + df["protein_mutation"].astype(str) + "|" + df["RNA_sequence_chain1"].astype(str)
    df["repeat_group_size"] = key.map(key.value_counts())
    kd_use = np.where(kd.notna(), "point", "none")
    kd_use = np.where(df.flag_limit_stored_as_point_value & kd.notna(), "censored", kd_use)
    kd_use = np.where(at_limit & kd.notna(), "assay_limit", kd_use)
    df["kd_use"] = kd_use
    out = pd.DataFrame({
        "row_id": df.Num, "pubmed_id": pm, "paper_doi": df["Paper DOI"], "source_layer": np.where(hand, "hand_curated", "high_throughput"),
        "protein": df["Protein"], "protein_mutation": df["protein_mutation"], "uniprot_id": df["Uniprot ID"],
        "organism": df["protein_source"], "protein_region": df["region"],
        "protein_sequence_cropped": df["mutated_cropped_sequence"], "protein_length_cropped": df["Protein length (cropped)"],
        "rna": df["RNA"], "rna_mutation": df["RNA_mutation"], "rna_sequence_chain1": df["RNA_sequence_chain1"],
        "rna_sequence_chain2": df["RNA_sequence_chain2"], "interaction": df["Interaction (yes/no)"],
        "kd_M": kd, "pKd": -np.log10(kd.where(kd > 0)), "kd_use": df.kd_use, "method": df["method"], "location_in_paper": df["Location"],
        "repeat_group_size": df.repeat_group_size, "quality_tier": df.quality_tier, "audit_verdict": df.audit_verdict, "audit_confidence": df.audit_confidence,
        "corrected_fields": df.audit_fixes, "audit_note": df.audit_note.astype(str).str[:200],
        "audit_protein_note": df.audit_protein_note.astype(str).str[:200],
    })
    for k in flag_names:
        out["flag_" + k] = df["flag_" + k]
    out.to_csv(D / "kd_project_table.tsv.gz", sep="\t", index=False)
    print(out.quality_tier.value_counts().to_string())
    print(out.kd_use.value_counts().to_string())
    print("rows", len(out))


if __name__ == "__main__":
    main()
