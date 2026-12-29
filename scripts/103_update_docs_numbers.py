#!/usr/bin/env python3
"""Script 103: rewrites the numeric sections of docs/KD_DATABASE_AUDIT.md (from '### Coverage' to '### Four high-throughput papers', and '### Open points')
and of data/external/kd_audit/kd_project_table_README.md from the current results.

Run after scripts 94, 95, 96 and 98. Input: audit_statistics.tsv, kd_fixes_log.tsv, protein_fixes_log.tsv, kd_project_table.tsv.gz, recheck_agreement.tsv,
verification/tasks.jsonl and done_pmids.txt. The text outside these sections is not changed.
"""
import json, math, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
DOC = ROOT / "docs/KD_DATABASE_AUDIT.md"
RM = D / "kd_project_table_README.md"


def n(x):
    return f"{int(x):,}"


def main():
    st = pd.read_csv(D / "audit_statistics.tsv", sep="\t", dtype=str).set_index("parameter")
    g = lambda k: int(st.loc[k, "rows"])
    checked = g("rows checked against a paper")
    novalue = g("rows of checked papers with no Affinity stored (not counted above)")
    ver = g("  of which verifiable")
    unver = g("  of which UNVERIFIABLE (plot only or file not available)")
    ok = g("verifiable rows with no problem (MATCH, no flag)")
    bad = g("verifiable rows with at least one problem")
    p = bad / ver
    ci = 1.96 * math.sqrt(p * (1 - p) / ver)
    by = pd.read_csv(D / "audit_statistics_by_paper.tsv", sep="\t")
    papers, papers_bad = len(by), int((by.problem_rows > 0).sum())
    param = {k: g("  problem: " + k) for k in ["construct_or_mutation", "value", "rna", "not_single_protein", "protein_identity", "method",
                                               "limit_stored_as_point_value", "not_protein_rna_or_not_in_paper"]}
    power = g("verdict UNIT_OR_MAGNITUDE_ERROR")
    log = pd.read_csv(D / "kd_fixes_log.tsv", sep="\t", dtype=str)
    app = log[log.status == "applied"].column.value_counts()
    manual = int((log.status == "applied (manual list)").sum())
    rna = int(sum(app.get(c, 0) for c in ("RNA", "RNA_mutation", "RNA_sequence_chain1", "RNA_sequence_chain2")))
    other = int(app.sum() - sum(app.get(c, 0) for c in ("method", "region", "Affinity", "protein_mutation", "Protein")) - rna)
    deferred = int((log.status.str.startswith("deferred")).sum())
    prot_rows = pd.read_csv(D / "protein_fixes_log.tsv", sep="\t", dtype=str).Num.nunique()
    tier = pd.read_csv(D / "kd_project_table.tsv.gz", sep="\t", usecols=["quality_tier", "kd_use"], dtype=str)
    tc, kc = tier.quality_tier.value_counts(), tier.kd_use.value_counts()
    done = set((D / "verification/done_pmids.txt").read_text().split())
    _sh = pd.read_pickle(D / "sheet1.pkl")
    _g = _sh.groupby(_sh["PubMed ID"].astype(str)).size()
    left = [int(v) for k, v in _g.items() if k not in done and k not in {"24727714", "24809628", "35927243", "31078383"}]
    hand = 175797 - 166454
    unchecked = hand - checked - novalue
    ra = pd.read_csv(D / "recheck_agreement.tsv", sep="\t") if (D / "recheck_agreement.tsv").exists() else None

    cov = f"""### Coverage

| Group | Rows |
|---|---|
| Table rows (Sheet1) | 175,797 |
| Four high-throughput papers (not checked row by row, see below) | 166,454 |
| Hand-curated rows | {n(hand)} |
| Hand-curated rows checked against a paper ({papers} papers) | {n(checked + novalue)} |
| of which a value could be located | {n(ver)} |
| of which UNVERIFIABLE | {n(unver)} |
| of which no Affinity stored in the table | {n(novalue)} |
| Hand-curated rows not checked ({len(left)} papers without an available full text, and the rest) | about {round(unchecked, -2):,} |

The papers were taken in the order of the number of rows, so the shares below describe the checked rows and not a random sample.

### Results for the {n(ver)} rows with a located value

{n(ok)} rows ({ok / ver:.1%}) have no problem and {n(bad)} rows ({p:.1%}, 95 percent interval about {100 * (p - ci):.1f} to {100 * (p + ci):.1f} percent) have at least one. {papers_bad} of the {papers} papers contain at least one such row and {papers - papers_bad} papers have none. A row can have several problems.

| Problem | Rows | Share |
|---|---|---|
| Construct, residue range or mutation | {n(param['construct_or_mutation'])} | {param['construct_or_mutation'] / ver:.1%} |
| Kd value (power of ten, value of another construct, rows exchanged) | {n(param['value'])} | {param['value'] / ver:.1%} |
| RNA (sequence, length or name) | {n(param['rna'])} | {param['rna'] / ver:.1%} |
| The measured species is a complex, not one protein | {n(param['not_single_protein'])} | {param['not_single_protein'] / ver:.1%} |
| Protein identity (UniProt entry or organism) | {n(param['protein_identity'])} | {param['protein_identity'] / ver:.1%} |
| Method | {n(param['method'])} | {param['method'] / ver:.1%} |
| Limit (">" or "<") stored as an exact value | {n(param['limit_stored_as_point_value'])} | {param['limit_stored_as_point_value'] / ver:.1%} |
| Not a protein-RNA affinity, or the value is not in the paper | {n(param['not_protein_rna_or_not_in_paper'])} | {param['not_protein_rna_or_not_in_paper'] / ver:.1%} |

{power} rows have a value that is wrong by a power of ten or by a unit, which includes constants stored in the wrong unit (association constants stored as dissociation constants, mM read as uM). Examples are 42 rows of PMID 26758068 (a table in uM read as nM), 15 rows of PMID 35648701 (10 times too small), 20 rows of PMID 18646867 (1,000 times too small), 32 rows of PMID 15459284 (inhibition constants in mM read as uM) and 31 rows of PMID 10090750 (association constants in 1/uM stored as dissociation constants). Six rows (Num 416 to 421, human HuR) carry the PubMed IDs 30718403 to 30718408 although they belong to Ripin et al. 2019 (PMID 30718402), where all six values were found, so the PubMed ID is corrected in the copy. Several other rows (for example PMIDs 28143925, 20479275 and 14752045) describe a small molecule, a protein-protein pair or DNA, not protein-RNA binding.

### Corrections

{n(app.sum())} field corrections were applied to the copy from statements of the paper, and {manual} more from a manual list (method {app.get('method', 0)}, residue range {app.get('region', 0)}, Kd {app.get('Affinity', 0)}, mutation of the protein {app.get('protein_mutation', 0)}, protein name {app.get('Protein', 0)}, RNA sequence or label {rna}, other {other}). The protein was replaced in {prot_rows} rows (UniProt ID, organism and sequence, for example human PRC2 as a complex of its subunits, T7 RNA polymerase instead of SP6, human instead of mouse proteins). Each correction is in `kd_fixes_log.tsv` or `protein_fixes_log.tsv` with the old value, the new value and the quote. Not corrected were limits, values for which the paper gives no number, and {deferred} protein corrections that rest on a reader's inference.

"""
    t = DOC.read_text()
    a, b = t.index("### Coverage"), t.index("### Four high-throughput papers")
    t = t[:a] + cov + t[b:]
    a = t.index("### Open points")
    old = t[a:]
    rest = old.split("\n- ", 2)[2] if old.count("\n- ") >= 2 else ""
    op = (f"### Open points\n\n- {len(left)} papers ({n(sum(left))} rows) have no full text available to the project and were not checked. {n(unver)} checked rows are UNVERIFIABLE "
          f"because the value is on a plot or in a supplement that could not be obtained, and {n(novalue)} rows of checked papers have no Affinity stored. Papers were added in December 2026 from PDFs "
          f"that the project owner downloaded through an institutional licence (Springer Nature, ACS and Oxford University Press).\n- " + rest)
    t = t[:a] + op
    DOC.write_text(t)

    r = RM.read_text()
    r = re.sub(r"\d[\d,]* papers with [\d,]+ rows were read \([^)]*\)\. For \d+ papers \([\d,]+ rows of the audit list\)",
               f"{papers} papers with {n(checked + novalue)} rows were read ({n(ver)} rows with a value that could be located, {n(unver)} rows that could not be verified, {n(novalue)} rows that have no Affinity stored). "
               f"For {len(left)} papers ({n(sum(left))} rows)", r, count=1)
    r = re.sub(r"24 of the \d+ papers", f"24 of the {papers} papers", r)
    for k, name in (("A", "A"), ("B", "B"), ("C", "C"), ("D", "D"), ("H", "H"), ("X", "X")):
        r = re.sub(rf"\| {k} \| [\d,]+ \|", f"| {k} | {n(tc.get(k, 0))} |", r)
    RM.write_text(r)
    print("docs updated:", papers, "papers,", n(checked + novalue), "rows,", f"{p:.1%} with a problem,", dict(tc), dict(kc))


if __name__ == "__main__":
    main()
