#!/usr/bin/env python3
"""Script 95: replace wrong protein entities in the corrected COPY of the KDBI-RP table (run after script 94).

Input:  data/external/kd_audit/Database_corrected.pkl (output of script 94), UniProt sequences (rest.uniprot.org, public, accession only)
Output: Database_corrected.pkl and .tsv.gz (updated in place), data/external/kd_audit/protein_fixes_log.tsv (Num, column, old, new, reason)
Evidence for every replacement: protein_fixes/<PMID>.json (agent reading of the paper) and the UniProt entry name.
For a single protein the columns Uniprot ID, protein_source, Protein sequences raw, mutated_sequence, mutated_cropped_sequence and both lengths
are rebuilt from the UniProt sequence (point mutations applied after checking the wild-type residue, then cut to the stored region).
For a complex (PRC2) the Uniprot ID lists all subunits and the single-sequence columns are emptied.
Not changed (not confirmed): VEGF165 (27566147), NHP2-like protein 1 (21784869), Cas6 (30344094), PRC2 of 24882207, TRAP of 16738132, Brr2 of 27880071, LS4 and LS12 of 34219162.
"""
import re, urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
PROT_COLS = ["Uniprot ID", "protein_source", "Protein sequences raw", "mutated_sequence", "mutated_cropped_sequence",
             "Protein length (full)", "Protein length (cropped)"]
_cache = {}


def fasta(acc):
    if acc not in _cache:
        t = urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{acc}.fasta", timeout=60).read().decode()
        _cache[acc] = "".join(t.split("\n")[1:]), t.split("\n")[0]
    return _cache[acc]


# (pmid, stored uniprot, protein-name filter or None, new accession, organism, protein name or None, region override or None, reason)
SINGLE = [
    ("8609632", "P09234", None, "P09012", "Homo sapiens", None, None, "U1A is SNRPA (P09012), P09234 is SNRPC"),
    ("27903888", "Q9UL19", None, "Q9UKV8", "Homo sapiens", "human Argonaute-2 (hAgo2)", "full-length",
     "Table 1 of the paper is hAgo2, Q9UL19 is PLAAT4. Full-length assumed, construct not stated"),
    ("28781232", "Q9VUQ5", None, "Q9UKV8", "Homo sapiens", None, None, "human Ago2, Q9VUQ5 is Drosophila Ago2"),
    ("23601785", "Q8NFJ6", "PKR", "P19525", "Homo sapiens", None, None, "PKR is EIF2AK2 (P19525), Q8NFJ6 is PROKR2. Full-length assumed"),
    ("37402367", "P14543", "GFP", "P42212", "Aequorea victoria", None, None, "GFP is P42212, P14543 is nidogen-1"),
    ("37402367", "Q86X95", "BamHI", "P23940", "Bacillus amyloliquefaciens", None, None, "BamHI is P23940, Q86X95 is CIRSR"),
    ("34478557", "A8XH48", None, "Q09487", "Caenorhabditis elegans", None, None, "paper uses C. elegans PUF-8 (172-535), A8XH48 is C. briggsae"),
    ("34219162", "P62426", "L7Ae", "O29494", "Archaeoglobus fulgidus", None, None, "paper uses A. fulgidus L7Ae, P62426 is M. maripaludis"),
    ("23650601", "P06221", None, "P00573", "Escherichia phage T7", "T7 RNA polymerase", None, "aptamers bind T7 RNA polymerase (P00573), P06221 is SP6 RNAP"),
    ("36044854", "Q8BHN5", None, "Q8IUH3", "Homo sapiens", None, None, "paper uses full-length human RBM45, Q8BHN5 is mouse"),
    ("36941955", "P61979", None, "P61978", "Homo sapiens", None, None, "paper names human hnRNPK (P61978), P61979 is mouse"),
    ("29674686", "E7FAM5", None, "Q9U489", "Caenorhabditis elegans", None, "691-1147", "Kd measured with C. elegans LIN-41 691-1147"),
    ("28297670", "Q9H9Z2", None, "Q8K3Y3", "Mus musculus", None, None, "paper uses mouse LIN28A (Q8K3Y3), Q9H9Z2 is human"),
    ("14687568", "Q9X6J6", None, "P19466", "Bacillus subtilis", None, None, "paper uses B. subtilis TRAP (P19466), Q9X6J6 is G. stearothermophilus"),
    ("15588817", "Q9X6J6", None, "P19466", "Bacillus subtilis", None, None, "paper uses B. subtilis TRAP (P19466), Q9X6J6 is G. stearothermophilus"),
    ("15907938", "Q77YH0", None, "P03322", "Rous sarcoma virus", None, "489-577", "RSV nucleocapsid NC is residues 489-577 of P03322, Q77YH0 is a merged entry"),
    ("1942050", "P62913", None, "P0A7J7", "Escherichia coli", None, None, "paper uses native E. coli L11 (P0A7J7), P62913 is human RPL11"),
    ("23519609", "Q921F2", None, "Q13148", "Homo sapiens", None, None, "paper uses human TDP-43 (Q13148), Q921F2 is mouse"),
    ("20946981", "Q91ZS8", None, "P51400", "Rattus norvegicus", None, None, "paper uses rat ADAR2 (P51400), Q91ZS8 is mouse"),
]
SKIP_NUMS = {"3784"}  # 21419344: 50 nM not located in the paper, may be a yeast value
HUMAN4 = "Q15910;Q15022;O75530;Q09028"
COMPLEX = [
    ("24077223", "P26017", None, HUMAN4, "Homo sapiens", "PRC2 4m", "human PRC2 4m: EZH2, SUZ12, EED, RBBP4"),
    ("24077223", "P26017", "PRC2 5m", HUMAN4 + ";Q6ZN18", "Homo sapiens", None, "human PRC2 5m: 4m plus AEBP2"),
    ("28306504", "P48634", None, HUMAN4 + ";Q6ZN18", "Homo sapiens", None, "human PRC2-5m complex"),
    ("25601759", "P48634", "PRC2 4m", HUMAN4, "Homo sapiens", None, "human PRC2 4m"),
    ("25601759", "P48634", "PRC2 5m", HUMAN4 + ";Q6ZN18", "Homo sapiens", None, "human PRC2 5m"),
    ("25601759", "Q3TLH4", None, "Q61188;Q80U70;Q921E6;Q60972", "Mus musculus", None, "mouse PRC2 4m: Ezh2, Suz12, Eed, Rbbp4"),
]


def rebuild(row, seq, region_override):
    mut = str(row["protein_mutation"]).strip()
    s = list(seq)
    if mut.lower() not in ("wild", "nan", ""):
        for tok in re.split(r"[/,; ]+", mut):
            m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", tok)
            if not m or int(m.group(2)) > len(s) or s[int(m.group(2)) - 1] != m.group(1):
                return None, f"mutation {tok} not applicable"
            s[int(m.group(2)) - 1] = m.group(3)
    mutated = "".join(s)
    reg = region_override or str(row["region"]).strip()
    m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", reg)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b > len(mutated):
            return None, "region beyond sequence"
        crop = mutated[a - 1:b]
    elif reg in ("full-length", "unstated", "nan", ""):
        crop = mutated
    else:
        return None, f"region {reg} not parsed"
    return (mutated, crop), None


def main():
    df = pd.read_pickle(D / "Database_corrected.pkl")
    df["audit_protein_note"] = ""
    log = []

    def setv(i, col, new):
        old = df.at[i, col]
        if str(old) != str(new):
            log.append(dict(Num=df.at[i, "Num"], column=col, old=str(old)[:60], new=str(new)[:60]))
        df.at[i, col] = new

    for pm, old_up, name, acc, org, newname, reg_over, why in SINGLE:
        seq, hdr = fasta(acc)
        sel = (df["PubMed ID"].astype(str) == pm) & (df["Uniprot ID"] == old_up)
        if name:
            sel &= df["Protein"] == name
        for i in df.index[sel]:
            if str(df.at[i, "Num"]) in SKIP_NUMS:
                continue
            res, err = rebuild(df.loc[i], seq, reg_over)
            if res is None:
                df.at[i, "audit_protein_note"] = f"not rebuilt: {err}"
                continue
            mutated, crop = res
            setv(i, "Uniprot ID", acc); setv(i, "protein_source", org)
            setv(i, "Protein sequences raw", seq); setv(i, "mutated_sequence", mutated)
            setv(i, "mutated_cropped_sequence", crop)
            setv(i, "Protein length (full)", len(seq)); setv(i, "Protein length (cropped)", len(crop))
            if newname:
                setv(i, "Protein", newname)
            if reg_over:
                setv(i, "region", reg_over)
            df.at[i, "audit_protein_note"] = f"{why} ({hdr[:60]})"
    for pm, old_up, name, accs, org, newname, why in COMPLEX:
        sel = (df["PubMed ID"].astype(str) == pm) & (df["Uniprot ID"] == old_up)
        if name:
            sel &= df["Protein"] == name
        elif newname:
            sel &= df["Protein"] == newname
        for i in df.index[sel]:
            setv(i, "Uniprot ID", accs); setv(i, "protein_source", org)
            for c in ("Protein sequences raw", "mutated_sequence", "mutated_cropped_sequence"):
                setv(i, c, "")
            for c in ("Protein length (full)", "Protein length (cropped)"):
                setv(i, c, "")
            df.at[i, "audit_protein_note"] = f"complex, no single sequence: {why}"
    pd.DataFrame(log).to_csv(D / "protein_fixes_log.tsv", sep="\t", index=False)
    df.to_pickle(D / "Database_corrected.pkl")
    df.to_csv(D / "Database_corrected.tsv.gz", sep="\t", index=False)
    print("changed cells", len(log), "rows with note", (df.audit_protein_note != "").sum())
    print(df[df.audit_protein_note != ""].audit_protein_note.str[:50].value_counts().to_string())


if __name__ == "__main__":
    main()
