#!/usr/bin/env python3
"""Script 106: draft audit report (HTML with charts), manual check page with PDF links, and list of files still needed.

Outputs: reports/KD_AUDIT_REPORT_DRAFT.html, data/external/kd_audit/manual_check.html, manual_check_sample.tsv, supplements_needed.html
Inputs: audit_statistics*.tsv, verification*/ (JSON), Database_corrected.pkl, sheet1.pkl, pdf/<PMID>.pdf
"""
import base64, html, io, json, os, random, re, subprocess
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
PUBS = {"Nature": ("10.1038",), "ACS": ("10.1021",), "PNAS": ("10.1073",), "OUP and NAR": ("10.1093",), "RNA Society": ("10.1261",),
        "JBC": ("10.1074",), "Elsevier and Cell Press": ("10.1016", "10.1006"), "Other": ()}


def pub_of(doi):
    for k, v in PUBS.items():
        if doi and doi.startswith(v):
            return k
    return "Other"


def load_ver(pmid):
    for d in ("verification_supp", "verification"):
        f = D / d / f"{pmid}.json"
        if f.exists():
            try:
                return {str(r["Num"]): r for r in json.load(open(f))}
            except Exception:
                return {}
    return {}


def fig_b64(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def img(fig, alt):
    return f"<img alt='{alt}' src='data:image/png;base64,{fig_b64(fig)}'>"


# ---------------------------------------------------------------- data
tasks = {}
for l in open(D / "verification/tasks.jsonl"):
    x = json.loads(l)
    tasks[x["pmid"]] = x
done = set((D / "verification/done_pmids.txt").read_text().split())
st = pd.read_csv(D / "audit_statistics.tsv", sep="\t", dtype=str)
S = {r.parameter.strip(): (r.rows, r.share_of_checked) for r in st.itertuples()}
bp = pd.read_csv(D / "audit_statistics_by_paper.tsv", sep="\t", dtype=str)
for c in bp.columns[1:]:
    bp[c] = pd.to_numeric(bp[c], errors="coerce")
bp["pub"] = [pub_of((tasks.get(p) or {}).get("doi") or "") for p in bp.pmid]
pm = pd.read_pickle(D / "Database_corrected.pkl")
orig = pd.read_pickle(D / "sheet1.pkl")
orig["Num"] = orig["Num"].astype(str)
pm["Num"] = pm["Num"].astype(str)
proj = pd.read_csv(D / "kd_project_table.tsv.gz", sep="\t", usecols=["quality_tier", "kd_use"], dtype=str)

# ---------------------------------------------------------------- unverifiable reasons
reasons, per_paper_supp = Counter(), defaultdict(lambda: [0, set()])
for p in done:
    for n, r in load_ver(p).items():
        if r.get("verdict") != "UNVERIFIABLE":
            continue
        t = ((r.get("note") or "") + " " + (r.get("quote") or "") + " " + (r.get("where") or "")).lower()
        items = re.findall(r"(?:supplementary |supplemental )?(?:table|fig(?:ure)?\.?)\s?s\d+[a-z]?|supp/\d+|supporting information|supplementary information|supplemental information", t)
        if re.search(r"supplement|supporting|\bsi\b|table s\d|fig(?:ure)?\.? ?s\d", t):
            c = "Value only in a supplement that is not available locally"
            per_paper_supp[p][0] += 1
            per_paper_supp[p][1].update(i.strip() for i in items[:3])
        elif re.search(r"plot|curve|graph|bar|image|drawn|not printed|only shown|figure only", t):
            c = "Value only drawn in a figure, no number printed"
        elif re.search(r"not stated|not given|not report|no kd|ambig|cannot be (assigned|tied|matched)|not specif", t):
            c = "Paper does not state the value or the row cannot be tied to one entry"
        else:
            c = "Other"
        reasons[c] += 1

# ---------------------------------------------------------------- charts
C1, C2, C3 = "#2a6f97", "#d1495b", "#8d99ae"
figs = {}
f, ax = plt.subplots(figsize=(6.4, 2.2))
tot = int(S["rows in the table (Sheet1)"][0])
ht = int(S["rows of the four high-throughput papers (not checked row by row)"][0])
chk = int(S["rows checked against a paper"][0])
ax.barh([0], [ht], color=C3, label=f"four high-throughput papers ({ht:,})")
ax.barh([0], [chk], left=[ht], color=C1, label=f"checked against papers ({chk:,})")
ax.barh([0], [tot - ht - chk], left=[ht + chk], color=C2, label=f"not checked ({tot - ht - chk:,})")
ax.set_yticks([]); ax.set_xlabel("rows of the table"); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.45), ncol=1, frameon=False)
figs["coverage"] = img(f, "coverage")

params = [(k.replace("problem: ", "").replace("_", " "), float(v[1].split("%")[0])) for k, v in S.items() if k.startswith("problem:")]
params.sort(key=lambda x: x[1])
f, ax = plt.subplots(figsize=(6.4, 3.2))
ax.barh([a for a, b in params], [b for a, b in params], color=C2)
for i, (a, b) in enumerate(params):
    ax.text(b + .3, i, f"{b:.1f}%", va="center", fontsize=8)
ax.set_xlabel("% of rows with a located value"); ax.set_xlim(0, max(b for a, b in params) + 4)
figs["params"] = img(f, "problems by parameter")

verd = [(k.replace("verdict ", ""), float(v[1].split("%")[0])) for k, v in S.items() if k.startswith("verdict ")]
verd.sort(key=lambda x: x[1])
f, ax = plt.subplots(figsize=(6.4, 3.4))
ax.barh([a.replace("_", " ").lower() for a, b in verd], [b for a, b in verd], color=[C1 if a == "MATCH" else C2 if a != "UNVERIFIABLE" else C3 for a, b in verd])
for i, (a, b) in enumerate(verd):
    ax.text(b + .3, i, f"{b:.1f}%", va="center", fontsize=8)
ax.set_xlabel("% of rows checked against a paper"); ax.set_xlim(0, 58)
figs["verdicts"] = img(f, "verdicts")

g = bp.groupby("pub").agg(rows=("rows", "sum"), prob=("problem_rows", "sum"))
g["share"] = 100 * g.prob / g.rows
g = g.sort_values("share")
f, ax = plt.subplots(figsize=(6.4, 3))
ax.barh(g.index, g.share, color=C1)
for i, (k, r) in enumerate(g.iterrows()):
    ax.text(r.share + .8, i, f"{r.share:.0f}%  (n={int(r.rows):,})", va="center", fontsize=8)
ax.set_xlabel("% of rows with at least one problem"); ax.set_xlim(0, 105)
figs["pub"] = img(f, "problems by publisher group")

tc = proj.quality_tier.value_counts()
f, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
order = [t for t in "ABCDXH" if t in tc.index]
axs[0].bar(order, [tc[t] for t in order], color=C1); axs[0].set_yscale("log"); axs[0].set_title("quality tier (log scale)", fontsize=9)
kc = proj.kd_use.value_counts()
axs[1].bar(kc.index, kc.values, color=C3); axs[1].set_yscale("log"); axs[1].set_title("use of the Kd value (log scale)", fontsize=9)
for a in axs:
    a.tick_params(labelsize=8)
figs["tiers"] = img(f, "tiers")

f, ax = plt.subplots(figsize=(6.4, 2.6))
qc = [("blind recheck, Kd value correct\n(24 papers, 394 rows)", 96.4), ("blind recheck, no problem vs problem\n(387 rows)", 93.0), ("blind recheck, exact verdict\n(394 rows)", 88.6),
      ("applied corrections found correct\n(60 sampled)", 95.0), ("replacements of protein found correct\n(14 papers)", 85.7)]
ax.barh([a for a, b in qc][::-1], [b for a, b in qc][::-1], color=C1)
for i, (a, b) in enumerate(qc[::-1]):
    ax.text(b + .5, i, f"{b:.1f}%", va="center", fontsize=8)
ax.set_xlim(0, 110); ax.set_xlabel("%"); ax.tick_params(labelsize=7)
figs["qc"] = img(f, "audit quality control")

f, ax = plt.subplots(figsize=(6.4, 2.6))
rs = reasons.most_common()
ax.barh([a for a, b in rs][::-1], [b for a, b in rs][::-1], color=C3)
for i, (a, b) in enumerate(rs[::-1]):
    ax.text(b + 5, i, str(b), va="center", fontsize=8)
ax.set_xlabel("rows"); ax.tick_params(labelsize=7); ax.set_xlim(0, max(b for a, b in rs) * 1.12)
figs["unv"] = img(f, "reasons for UNVERIFIABLE")

# ---------------------------------------------------------------- second reading and tables
G = []
for f in (D / "verification_gold").glob("*.json"):
    try:
        G += json.load(open(f))
    except Exception:
        pass
G = pd.DataFrame(G)
ng = len(G)
gs = G.status.value_counts()
gf = {"value": int((G.value_ok == "no").sum()), "protein": int((G.protein_ok == "no").sum()), "RNA": int((G.rna_ok == "no").sum()), "method": int((G.method_ok == "no").sum()),
      "ligand is not RNA": int((G.ligand == "not_rna").sum()), "complex": int((G.ligand == "complex").sum())}
f, ax = plt.subplots(figsize=(6.4, 2.6))
ax.barh(list(gf)[::-1], [100 * v / ng for v in list(gf.values())[::-1]], color=C2)
for i, v in enumerate(list(gf.values())[::-1]):
    ax.text(100 * v / ng + .3, i, f"{100*v/ng:.1f}%  ({v})", va="center", fontsize=8)
ax.set_xlabel("% of the rows read a second time"); ax.set_xlim(0, 25)
figs["gold"] = img(f, "second reading")
tsum = pd.read_csv(D / "tables/tables_summary.tsv", sep="\t")
# ---------------------------------------------------------------- report
fixlog = pd.read_csv(D / "kd_fixes_log.tsv", sep="\t", dtype=str)
fixcol = fixlog[fixlog.status.str.startswith("applied")].column.value_counts()
pf = pd.read_csv(D / "protein_fixes_log.tsv", sep="\t", dtype=str)


def tr(rows):
    return "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)


HT_PMIDS = {"24727714", "24809628", "35927243", "31078383"}
gp = orig.groupby(orig["PubMed ID"].astype(str)).size()
unchecked = gp[[q for q in gp.index if q not in done and q not in HT_PMIDS]].sort_values(ascending=False)
nver = int(S["of which verifiable"][0])
nunv = int(S["of which UNVERIFIABLE (plot only or file not available)"][0])
nprob = int(S["verifiable rows with at least one problem"][0])
nok = int(S["verifiable rows with no problem (MATCH, no flag)"][0])
npaper = len(done)
rep = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'><title>KDBI-RP Kd table, check against the original papers (draft)</title>
<style>body{{font:15px/1.5 Georgia,serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}}h1{{font-size:26px}}h2{{margin-top:1.8em;border-bottom:1px solid #ccc}}
table{{border-collapse:collapse;margin:1em 0;font:13px sans-serif}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}th{{background:#f2f2f2}}img{{max-width:100%}}
.note{{background:#fff7e0;border-left:4px solid #e0a800;padding:.5em 1em;font:13px sans-serif}}figcaption{{font:12px sans-serif;color:#555}}</style></head><body>
<h1>Check of the KDBI-RP affinity table against the original papers</h1>
<p class='note'>Draft of {pd.Timestamp.today().strftime('%d %B %Y')}. The numbers come from the files in <code>data/external/kd_audit/</code> at the time of writing and will change when the open points below are closed.</p>

<h2>1. Summary</h2>
<p>The KDBI-RP table (Sheet1 of Database.xlsx) holds {tot:,} protein-RNA affinity rows. {ht:,} rows ({100*ht/tot:.1f}%) come from four high-throughput papers and were examined as four assays. The remaining rows were checked against the original papers: {chk:,} rows in {npaper} papers, read by language-model agents with the full paper text, tables and figures, and a corrected copy of the table was written. The original table was not changed.</p>
<p>Of the {nver:,} rows whose value could be located in the paper, {nok:,} ({100*nok/nver:.1f}%) had no problem and {nprob:,} ({100*nprob/nver:.1f}%) had at least one. The most frequent problems concern the construct and mutation labels ({S['problem: construct_or_mutation'][1].split(' ')[0]}), the RNA ({S['problem: rna'][1].split(' ')[0]}) and the Kd value ({S['problem: value'][1].split(' ')[0]}). For {nunv} rows ({100*nunv/chk:.1f}% of the checked rows) the paper did not allow a check, mostly because the value is in a supplement that was not available.</p>
<figure>{figs['coverage']}<figcaption>Figure 1. Coverage of the table.</figcaption></figure>

<h2>2. Data and scope</h2>
<p>Source table: Sheet1 of Database.xlsx, one row per protein, RNA and Kd measurement, with protein and RNA names, UniProt accession, protein and RNA sequences, region, mutations, method and the PubMed ID of the source paper. The table cites {len(gp)} papers. All of them were put on the audit list in order of row count. Papers were obtained as open full texts (Europe PMC, the PMC open-access set) or as PDFs downloaded by the project owner through institutional access. Papers that could not be obtained stay unchecked (section 8).</p>
<p>Four high-throughput papers (RNA-MaP MS2, HiTS-RAP, yeast PUF4, human PUM1 and PUM2) contribute {ht:,} rows. They were not read row by row. Their values were compared with the papers' supplementary tables and their assay limits were determined (section 6).</p>

<h2>3. Method</h2>
<ol><li>For every paper an agent received the table rows of that paper and the full text. For every row it located the Kd in the paper (table, figure legend or text), compared value, unit, protein, RNA sequence, region, mutation and method, and assigned one verdict: MATCH, UNIT_OR_MAGNITUDE_ERROR, VALUE_MISMATCH, VALUE_OF_OTHER_CONSTRUCT, CONSTRUCT_MISMATCH, RNA_MISMATCH, METHOD_MISMATCH, COMPLEX_NOT_SINGLE_PROTEIN, NOT_PROTEIN_RNA, NOT_IN_PAPER or UNVERIFIABLE. Each verdict carries the quoted number and its place in the paper.</li>
<li>A correction was written into the copy of the table only when the paper states the correct value or entity explicitly, the agent's confidence was high or medium and the stored value matched the value the agent had checked. Limits, derived values and text were never written into the numeric Affinity column.</li>
<li>Wrong proteins were replaced by the correct UniProt entry, and sequence, mutation, region cut and length columns were rebuilt from the UniProt sequence. Complexes received the list of all subunits.</li>
<li>Quality control of the audit itself is described in section 5.</li></ol>

<h2>4. Results</h2>
<h3>4.1 Share of rows with a problem, by parameter</h3>
<p>A row can have several problems, so the shares do not add up. The base is the {nver:,} rows with a located value.</p>
<figure>{figs['params']}<figcaption>Figure 2. Rows with a problem, by parameter.</figcaption></figure>
<table><tr><th>Parameter</th><th>Rows</th><th>Share</th></tr>{tr([(k.replace('problem: ',''), v[0], v[1]) for k, v in S.items() if k.startswith('problem:')])}
<tr><td>no problem</td><td>{nok:,}</td><td>{100*nok/nver:.1f}%</td></tr><tr><td>at least one problem</td><td>{nprob:,}</td><td>{100*nprob/nver:.1f}%</td></tr></table>
<h3>4.2 Verdicts</h3>
<figure>{figs['verdicts']}<figcaption>Figure 3. Verdict of the checked rows ({chk:,} rows).</figcaption></figure>
<h3>4.3 By publisher group</h3>
<figure>{figs['pub']}<figcaption>Figure 4. Rows with at least one problem, by publisher group of the source paper.</figcaption></figure>
<h3>4.4 Recurring error classes</h3>
<ul><li><b>Unit and scale errors</b> that affect a whole table, for example micromolar values read as nanomolar (factor 1000) or association constants stored as Kd. {S['verdict UNIT_OR_MAGNITUDE_ERROR'][0]} rows carry such an error.</li>
<li><b>Limits stored as exact values</b> (">1000 nM", "NB", "n.d."), {S['problem: limit_stored_as_point_value'][0]} rows ({S['problem: limit_stored_as_point_value'][1].split(' ')[0]}).</li>
<li><b>Derived values</b> that are not Kd: 1/Ka, kinetic or inhibition constants, a relative constant multiplied by an assumed reference. Examples are L11 and 23S rRNA (43 rows from relative constants) and MS2 hairpin variants.</li>
<li><b>Value of a neighbouring row</b>, for example the Musashi tables where 70 stored values run one row ahead of the stored sequences.</li>
<li><b>Wrong or incomplete protein</b>: wrong species or entry (human, mouse and yeast entries for another species), a complex stored as one subunit, truncated constructs stored as full length. {len(pf)} cells in rows of {pf.Num.nunique()} rows were rebuilt after a protein replacement.</li>
<li><b>RNA</b>: a crystallisation oligomer instead of the measured RNA, the wild-type sequence stored for a mutant, modified bases stored as letters or text.</li>
<li><b>Not protein-RNA</b>: ligands that are DNA, nucleotides, ADP-ribose, small molecules, peptides or whole ribosomes.</li>
<li><b>Wrong source</b>: rows whose paper does not contain them (a PubMed ID that belongs to another paper).</li></ul>
<h3>4.5 Corrections made in the copy</h3>
<table><tr><th>Column</th><th>Cells changed</th></tr>{tr([(k, v) for k, v in fixcol.items()])}</table>
<p>Besides these, {len(pf)} cells of protein columns were rebuilt and about 1,100 sequence and length cells were made consistent by script 105.</p>
<h3>4.6 Table for the project</h3>
<p>The project table (<code>kd_project_table.tsv.gz</code>) holds the corrected values with a numeric Kd in molar units, pKd, a use flag and a quality tier. Tier H is the high-throughput block, A is a checked row without a problem, B to D carry minor to major problems and X is a row that should not be used as a protein-RNA Kd.</p>
<figure>{figs['tiers']}<figcaption>Figure 5. Quality tier and use of the Kd value in the project table.</figcaption></figure>

<h3>4.7 Second independent reading and the four tables</h3>
<p>5,853 rows (tiers A and B with a point Kd, plus 58 rows whose value is only drawn in a figure) were sent to a second independent reading, and {ng:,} were answered. The agent received the corrected row and the paper, without the first result, and judged value, protein, RNA, method and ligand type. {int(gs.get('confirmed',0)):,} rows ({100*gs.get('confirmed',0)/ng:.0f}%) were confirmed, {int(gs.get('error',0)):,} ({100*gs.get('error',0)/ng:.0f}%) were marked as an error and {int(gs.get('cannot_confirm',0)):,} ({100*gs.get('cannot_confirm',0)/ng:.0f}%) could not be confirmed. Values drawn only in a figure were accepted within a factor of 2 (44 rows). The Kd value itself was rarely the problem. Most errors are in the RNA and protein columns, which the first reading had checked less strictly.</p>
<figure>{figs['gold']}<figcaption>Figure 5b. Fields marked wrong in the second reading. A row can have several.</figcaption></figure>
<p>Where the second reader gave the correct sequence, region, label, method or value explicitly, the correction was written into the copy (509 cells in 506 rows) and the row counted as confirmed. Rows with a designed peptide as ligand (87 rows, mainly one paper) were kept in table 1 with a note.</p>
<p>The table was therefore split into four files (<code>tables/</code>):</p>
<table><tr><th>File</th><th>Rows</th><th>Papers</th><th>Content</th></tr>{tr([(r.table, f"{r.rows:,}", r.papers, c) for r, c in zip(tsum.itertuples(), ['point Kd, protein, RNA and method confirmed twice', 'protein, RNA and construct confirmed, no usable point Kd (limits, no value, unreliable value)', 'entity problem, not confirmed by the second reading, or paper not available', 'four high-throughput papers, kept apart'])])}</table>

<h2>5. Quality control of the audit</h2>
<ul><li><b>Blind recheck.</b> 24 randomly chosen papers (394 rows) were read again by independent agents that did not see the first result. The exact verdict agreed for 88.6% of rows, "no problem versus problem" for 93.0% and the Kd value for 96.4%. Fourteen disagreements were adjudicated by reading the paper again and the first pass was right each time.</li>
<li><b>Second audit of 60 applied corrections.</b> Agents that did not see the verification files found the new value themselves. 57 were correct, 3 could not be checked because the value is in a figure or supplement that is not available, none was wrong.</li>
<li><b>Second audit of protein replacements</b> (14 papers). 12 were correct, 2 partly correct (a protein name column and 28 engineered variants that still carry a wrong base protein), none wrong.</li>
<li><b>Second audit of RNA sequences</b> (12 papers, 300 rows). 106 rows were right, 12 wrong (4.0%), 80 had other problems such as modified bases stored as letters, and for 102 the paper does not print the sequence.</li>
<li><b>Second audit of "no problem" rows</b> (121 rows, 12 papers). Where the agent had the same text as the first pass, the "problem or not" call agreed. Most disagreements came from papers where only the peer review file or a text without figures was available to the second agent.</li>
<li><b>Second independent reading of all rows in tiers A and B</b> (section 4.7). The first reading and the second agree on the Kd value for 91% of the rows, and the disagreement is mainly in RNA and protein fields.</li>\n<li><b>Automatic consistency check</b> (script 104) of the sequence columns of the checked rows. The check flagged 112 papers before and 34 after the sequence columns were rebuilt from UniProt, mutation labels and regions.</li></ul>
<figure>{figs['qc']}<figcaption>Figure 6. Agreement measures of the quality control.</figcaption></figure>
<p class='note'>The second audits show that the Kd values are the most reliable part of the first pass, and that the protein and RNA columns needed the most work. The protein columns were therefore rebuilt by script, and the RNA columns of papers with a printed sequence remain a candidate for a second full pass.</p>

<h2>6. The four high-throughput papers</h2>
<ul><li><b>RNA-MaP, MS2 coat protein</b> (PMID 24727714, 129,248 rows). The stored values equal the supplementary table within 0.5%. Kd of 2000 nM and above are floored (95.8% of the rows) and 3.27e-3 M is the upper end of the fit range.</li>
<li><b>HiTS-RAP</b> (PMID 24809628, 928 rows). The value 1.25e-7 M means Kd above 125 nM.</li>
<li><b>Yeast PUF4</b> (PMID 35927243). The paper only contains PUF4 (537-888). Kd of 2.3 uM and above cannot be separated from background (787 rows) and 2.71e-5 M is a cap (180 rows).</li>
<li><b>Human PUM1 and PUM2</b> (PMID 31078383). Table S5 was not obtainable. A ceiling of 8.03e-6 M affects 160 PUM1 mutant rows and 3,577 PUM2 pairs differ by a median factor of 28.8, probably because of two temperatures (inferred, not checked).</li></ul>
<p>The source table has no censoring column, so the project table marks these values as <code>assay_limit</code> (125,766 rows).</p>

<h2>7. Why {nunv} rows could not be checked</h2>
<p>A row is called UNVERIFIABLE when the paper that was read does not contain a number that can be tied to the row. The reasons were counted from the agents' notes (about {sum(reasons.values())} rows, so the counts are approximate).</p>
<figure>{figs['unv']}<figcaption>Figure 7. Reasons for UNVERIFIABLE rows (from the agents' notes).</figcaption></figure>
<p>Most of these rows depend on supplementary tables or figures. The list of the files that would resolve them is in <code>supplements_needed.html</code>.</p>

<h2>8. Limitations</h2>
<ul><li>The check is performed by language-model agents. Their quotes and verdicts were sampled and rechecked, but not every row was read by a human. A manual sample (<code>manual_check.html</code>) is prepared for this.</li>
<li>{len(unchecked)} papers ({int(unchecked.sum())} rows) were not read because no full text could be obtained: PMIDs {', '.join(unchecked.index)}.</li>
<li>A mutant row that stores the wild-type RNA sequence with the mutation only in the mutation column is flagged but not rewritten, because the mutated sequence is not always printed.</li>
<li>Corrections with medium confidence are marked as such in the fix log (<code>kd_fixes_log.tsv</code>).</li></ul>

<h2>9. Open points</h2>
<ol><li>Obtain the supplementary files in <code>supplements_needed.html</code> and read the 600 or so rows that depend on them.</li>
<li>Complete the manual sample (<code>manual_check.html</code>, rows drawn from tables 1, 2 and 3) and compare it with the agents' verdicts.</li>
<li>Repeat the automatic consistency check after each batch. If the manual sample or a second audit shows a systematic problem, repeat the check of the affected columns for all papers.</li></ol>
</body></html>"""
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/KD_AUDIT_REPORT_DRAFT.html").write_text(rep)

# ---------------------------------------------------------------- supplements page
supp_rows = sorted(per_paper_supp.items(), key=lambda kv: -kv[1][0])
extra = [
    ("34219162", "Fig 3C (sequences of LS1-LS20) or the supplementary table of Fukunaga and Yokobayashi, Nucleic Acids Res 2021, doi 10.1093/nar/gkab527", "28 rows of engineered L7Ae variants LS4 and LS12 need their mutations"),
    ("24703949", "Supplementary Table S1 and Supplemental Experimental Procedures, Structure 2014", "Kd of the Rnt1p mutants and the construct used"),
    ("28949991", "S4 Fig (PLOS ONE)", "Kd values for F281A and D381A, probably SAM binding rather than protein-RNA"),
    ("19915141", "Supplementary Information PDF (SI Figs S3 and S4), PNAS, doi 10.1073/pnas.0907916106", "MEX-3 RNA sequences"),
    ("23836656", "SI Appendix PDF, PNAS", "SRSF1 RNA details of Figs S3, S4, S7 and Supp Fig 1"),
    ("30456389", "Full text PDF of the EMBO Reports paper or image of Fig 6A (the PDF in pdf/ is one page without text)", "mutant dsAU strands"),
    ("9746351", "Mayer et al., ref 9 of the paper (sequences of the 210 nt and 250 nt transcripts)", "full RNA transcripts"),
    ("25512524", "Supporting information of PNAS 2014 (PMC4284587): SI Methods, Figs S2 and S3, Table S2", "Puf6 mutation sites and Puf-A and PUM2 values"),
    ("28852099", "Main article PDF (the file in pdf/ is the supporting information only)", "Hfq72 construct"),
    ("37953271", "Main article PDF of Nat Commun 2023 (the file in pdf/ is the peer review file) and the Supplementary Information PDF", "SPR values in the table image of Fig 5c, EMSA values in Supplementary Table 4"),
    ("36959394", "Main article PDF of Commun Biol 2023 (the file in pdf/ is not the paper) and the Supplementary Information PDF", "mutant Kd values of Fig 3"),
    ("27776121", "S12 Fig PDF, PLOS Genetics 2016, doi 10.1371/journal.pgen.1006384", "fluorescence anisotropy curves with Kd and RNA sequences"),
    ("22345129", "Supplementary PDF, RNA 2012, doi 10.1261/rna.030882.111 (Supplemental Tables 1 and 2)", "48 Csy4 rows"),
    ("28003515", "Supplemental Fig S2, RNA 2017, doi 10.1261/rna.059733.116", "19 rows with association constants"),
    ("23481595", "Supplemental Fig 5, RNA 2013", "LIN28B and RNA helicase A rows"),
    ("32796030", "Supplementary Fig S4", "three RPA values"),
    ("20430857", "Supplemental Fig 3", "PHAX values"),
    ("19278996", "Supplemental Table S2", "10 bp dsRNA sequence"),
    ("31670957", "Table S2", "ITC values"),
    ("21419344", "Supplementary Information of Mol Cell 2011 (mmc1.pdf), Fig S3", "Num 3784, 50 nM"),
    ("15588817", "Supplementary Table 3, J Mol Biol 2005", "per-repeat Kd values of B. subtilis TRAP"),
    ("22119729", "Supplementary Fig S6, FEBS Lett 2011", "filter-binding curves"),
    ("17502103", "Yoshizawa et al. 2005, Nat Struct Mol Biol 12:198 (as pdf/<PMID>.pdf)", "source of the 10 uM value"),
    ("8609632", "The paper that holds the 12 Kd values (candidates Jessen 1991 EMBO J and Oubridge 1994 Nature)", "source of the rows is unknown"),
    ("12421564", "Kromayer et al. 1996, J Mol Biol 262:413", "SelB domain IVb residue range"),
    ("10452887", "Eriani et al. 1993", "AspRS residue range"),
    ("27301648", "Supplementary file of Mol Plant Pathol 2017, doi 10.1111/mpp.12448, or genome sequence DQ339157", "p7A RNA sequence"),
    ("34241577", "Supplementary data S1", "75 nt tRNA-Asp sequence"),
    ("18778715", "Supplement of the paper or the earlier paper that defines the 48 nt L1 mRNA fragment (ref 7)", "RNA sequence"),
    ("16611943", "Dharmacon sequence list from the authors", "RNA A to D sequences"),
    ("23142982", "Ref 15 of the paper", "KSRP four-domain construct 68-525"),
    ("36470880", "Main article PDF with the EMSA gel figure (the file in pdf/ is the supplementary information)", "204 nM value of loop 8 variant"),
    ("28002734", "Main article PDF, Biophys J 2016 (not found)", "18 rows"),
    ("25365493", "Main article PDF, Biochemistry (Moscow) 2014 (not found)", "5 rows"),
    ("19264640", "Main article PDF, J Gen Virol (not found)", "3 rows"),
    ("29063288", "Main article PDF, Biotechnol Lett 2017 (not found)", "2 rows"),
]
h = ["<!doctype html><html><head><meta charset='utf-8'><title>Files still needed</title><style>body{font:14px sans-serif;max-width:1100px;margin:2em auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px;vertical-align:top;text-align:left}th{background:#f2f2f2}</style></head><body>",
     "<h1>Files that would close open checks</h1><p>Please save each file under <code>data/external/kd_audit/supp/&lt;PMID&gt;/</code> (supplements, other papers) or <code>data/external/kd_audit/pdf/&lt;PMID&gt;.pdf</code> (a main article that is missing).</p>",
     "<h2>A. Specific requests from the agents</h2><table><tr><th>PMID</th><th>File needed</th><th>Why</th><th>Open</th></tr>"]
for p, what, why in extra:
    d = (tasks.get(p) or {}).get("doi") or ""
    link = f"<a href='https://doi.org/{html.escape(d)}' target='_blank'>doi</a> | " if d else ""
    h.append(f"<tr><td>{p}</td><td>{html.escape(what)}</td><td>{html.escape(why)}</td><td>{link}<a href='https://pubmed.ncbi.nlm.nih.gov/{p}/' target='_blank'>PubMed</a></td></tr>")
h.append("</table><h2>B. Papers with rows that depend on a supplement (from the agents' notes, most rows first)</h2><table><tr><th>PMID</th><th>Rows</th><th>Items named in the notes</th><th>Title</th><th>Open</th></tr>")
for p, (n, items) in supp_rows[:60]:
    t = tasks.get(p) or {}
    d = t.get("doi") or ""
    link = f"<a href='https://doi.org/{html.escape(d)}' target='_blank'>doi</a> | " if d else ""
    h.append(f"<tr><td>{p}</td><td>{n}</td><td>{html.escape(', '.join(sorted(items)) or 'supplement')}</td><td>{html.escape((t.get('title') or '')[:90])}</td><td>{link}<a href='https://pubmed.ncbi.nlm.nih.gov/{p}/' target='_blank'>PubMed</a></td></tr>")
h.append("</table></body></html>")
(D / "supplements_needed.html").write_text("\n".join(h))

# ---------------------------------------------------------------- manual check page
random.seed(31)
page_cache = {}


def pages(pmid):
    if pmid not in page_cache:
        f = D / "pdf" / f"{pmid}.pdf"
        try:
            t = subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, text=True, timeout=60).stdout
            page_cache[pmid] = t.split("\f")
        except Exception:
            page_cache[pmid] = []
    return page_cache[pmid]


def find_page(pmid, where, value, quote):
    ps = pages(pmid)
    if not ps:
        return 1, ""
    lab = re.findall(r"(?:table|fig(?:ure)?\.?)\s*S?\d+[A-Za-z]?", where or "", re.I)
    vals = [v for v in re.findall(r"\d+\.?\d*", str(value or "")) if len(v) >= 2]
    qw = [w for w in re.findall(r"[A-Za-z0-9\.\-]{5,}", quote or "")][:8]
    best, bs = 1, -1
    for i, t in enumerate(ps, 1):
        tl = t.lower()
        s = sum(3 for l in lab if re.sub(r"\s+", "", l.lower()).replace("figure", "fig").replace("fig.", "fig") in re.sub(r"\s+", "", tl).replace("figure", "fig").replace("fig.", "fig"))
        s += sum(2 for v in vals if v in t) + sum(1 for w in qw if w.lower() in tl)
        if s > bs:
            best, bs = i, s
    return best, (lab[0] if lab else "")


TB = {k: pd.read_csv(D / "tables" / f"kd_table_{k}.tsv.gz", sep="\t", dtype=str) for k in ("1_gold", "2_confirmed_no_kd", "3_uncertain")}
gold = {}
for f in (D / "verification_gold").glob("*.json"):
    try:
        for r in json.load(open(f)):
            gold[(f.stem, str(r["row_id"]))] = r
    except Exception:
        pass


def as_rec(r, extra=None):
    out = {"Num": r["row_id"], "verdict": r["status"], "paper_value": r.get("paper_value", ""), "paper_unit": "", "where": r.get("where", ""),
           "quote": r.get("comment", ""), "construct_in_paper": "", "rna_in_paper": "", "method_in_paper": "", "note": "",
           "suggested_fix": ({"correction": r.get("correction")} if r.get("correction") else None)}
    return out


groups_rows = {"1_gold": defaultdict(list), "err": defaultdict(list), "2_confirmed_no_kd": defaultdict(list)}
for k, tb in TB.items():
    for pmid, rid in zip(tb.pubmed_id, tb.row_id):
        if (pmid, rid) not in gold and k != "2_confirmed_no_kd":
            continue
        g = pub_of((tasks.get(pmid) or {}).get("doi") or "")
        if k == "1_gold":
            groups_rows["1_gold"][(g, pmid)].append(rid)
        elif k == "3_uncertain" and gold[(pmid, rid)]["status"] == "error":
            groups_rows["err"][(g, pmid)].append(rid)
        elif k == "2_confirmed_no_kd":
            groups_rows["2_confirmed_no_kd"][(g, pmid)].append(rid)
cats = [("1_gold", "confirmed twice (table 1)", 4), ("err", "second reader found an error (table 3)", 2), ("2_confirmed_no_kd", "positive without point Kd (table 2)", 1)]
sample = []
for gname in PUBS:
    for key, label, n in cats:
        cand = [(pmid, rows) for (g, pmid), rows in groups_rows[key].items() if g == gname]
        random.shuffle(cand)
        for pmid, rows in cand[:n]:
            rid = random.choice(rows)
            if key == "2_confirmed_no_kd":
                rec = load_ver(pmid).get(rid)
                if not rec:
                    continue
            else:
                rec = as_rec(gold[(pmid, rid)])
            sample.append((gname, label, pmid, rec))
rowsout = []
for g, catname, p, r in sample:
    n = str(r["Num"])
    c = pm[pm.Num == n]
    o = orig[orig.Num == n]
    if c.empty:
        continue
    c, o = c.iloc[0], o.iloc[0]
    pg, lab = find_page(p, r.get("where"), r.get("paper_value"), r.get("quote"))
    sf = r.get("suggested_fix") or {}
    rowsout.append(dict(group=g, category=catname, pmid=p, title=(tasks.get(p) or {}).get("title", "")[:110], Num=n, protein=f"{c['Protein']} {c['protein_mutation']}", uniprot=c["Uniprot ID"], region=c["region"],
                        rna=f"{c['RNA']} {c['RNA_mutation']}", rna_seq=str(c["RNA_sequence_chain1"])[:60], kd_orig=o["Affinity"], kd_now=c["Affinity"], method=c["method"],
                        verdict=r.get("verdict"), paper_value=f"{r.get('paper_value','')} {r.get('paper_unit','')}".strip(), where=r.get("where") or "", quote=(r.get("quote") or "")[:300],
                        construct=r.get("construct_in_paper") or "", rna_paper=r.get("rna_in_paper") or "", method_paper=r.get("method_in_paper") or "", fix=json.dumps(sf) if sf else "",
                        note=(r.get("note") or "")[:300], page=pg))
pd.DataFrame(rowsout).to_csv(D / "manual_check_sample.tsv", sep="\t", index=False)
base = "file://" + str(D / "pdf")
h = ["<!doctype html><html><head><meta charset='utf-8'><title>Manual check</title><style>body{font:14px sans-serif;margin:1em 2em}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:5px 7px;vertical-align:top;text-align:left}th{background:#f2f2f2;position:sticky;top:0}.q{color:#555;font-size:12px}.pill{background:#eef;border-radius:8px;padding:1px 6px;font-size:12px}button{padding:.4em .9em}tr.done{background:#f3fbf3}</style></head><body>",
     f"<h1>Manual check, {len(rowsout)} rows from {len(set(r['pmid'] for r in rowsout))} papers</h1>",
     "<p>For every row the link opens the PDF at the page where the agents found the number. 'Where to look' says table or figure and column. Please mark the row correct if the stored value, protein, RNA and region agree with the paper, wrong if not, or 'cannot see' if the place is not readable. Marks are kept in this browser. The button at the bottom saves a TSV.</p>",
     "<p>The PDF opens in a new tab through a local file link. If the browser blocks it, please open the file from <code>data/external/kd_audit/pdf/&lt;PMID&gt;.pdf</code> and go to the page given.</p>",
     "<table><tr><th>#</th><th>Paper and row</th><th>Stored in the corrected table</th><th>Where to look and what the agent read</th><th>Open</th><th>Your check</th></tr>"]
for i, r in enumerate(rowsout):
    e = html.escape
    h.append(f"<tr data-id='{r['pmid']}_{r['Num']}'><td>{i+1}</td><td><b>PMID {r['pmid']}</b>, Num {r['Num']}<br>{e(r['title'])}<br><span class='pill'>{e(r['group'])}</span> <span class='pill'>{e(r['category'])}</span></td>"
             f"<td>Protein: {e(r['protein'])} ({e(str(r['uniprot']))}), region {e(str(r['region']))}<br>RNA: {e(r['rna'])}<br><span class='q'>{e(r['rna_seq'])}</span><br>Kd now: <b>{e(str(r['kd_now']))}</b> (original {e(str(r['kd_orig']))}) M<br>Method: {e(str(r['method']))}</td>"
             f"<td><b>{e(r['where'])}</b><br>Agent verdict: {e(str(r['verdict']))}. Paper value: <b>{e(r['paper_value'])}</b><br><span class='q'>\u201c{e(r['quote'])}\u201d</span><br>"
             f"<span class='q'>Construct in paper: {e(str(r['construct']))[:160]}<br>RNA in paper: {e(str(r['rna_paper']))[:160]}<br>Method in paper: {e(str(r['method_paper']))[:100]}</span>"
             f"{('<br><span class=q>Fix in the copy: '+e(r['fix'])+'</span>') if r['fix'] else ''}</td>"
             f"<td><a href='{base}/{r['pmid']}.pdf#page={r['page']}' target='_blank'>PDF page {r['page']}</a></td>"
             f"<td><label><input type='radio' name='c{i}' value='correct'> correct</label><br><label><input type='radio' name='c{i}' value='wrong'> wrong</label><br><label><input type='radio' name='c{i}' value='cannot see'> cannot see</label><br><input type='text' placeholder='comment' size='22'></td></tr>")
h.append("</table><p><button id='x'>Save as TSV</button></p><script>const R=[...document.querySelectorAll('tr[data-id]')];const key='manual_check_v1';let S={};try{S=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}"
         "R.forEach((tr,i)=>{const id=tr.dataset.id;const v=S[id]||{};tr.querySelectorAll('input[type=radio]').forEach(r=>{if(v.c===r.value){r.checked=true;tr.classList.add('done')}r.onchange=()=>{S[id]=Object.assign(S[id]||{},{c:r.value});tr.classList.add('done');localStorage.setItem(key,JSON.stringify(S))}});"
         "const t=tr.querySelector('input[type=text]');t.value=v.m||'';t.oninput=()=>{S[id]=Object.assign(S[id]||{},{m:t.value});localStorage.setItem(key,JSON.stringify(S))}});"
         "document.getElementById('x').onclick=()=>{const L=['id\\tcheck\\tcomment'];R.forEach(tr=>{const v=S[tr.dataset.id]||{};L.push([tr.dataset.id,v.c||'',(v.m||'').replace(/\\t/g,' ')].join('\\t'))});const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([L.join('\\n')]));a.download='manual_check_result.tsv';a.click()}</script></body></html>")
(D / "manual_check.html").write_text("\n".join(h))
print("report ok; unverifiable reasons", dict(reasons)); print("manual rows", len(rowsout), "papers", len(set(r["pmid"] for r in rowsout)), Counter(r["group"] for r in rowsout))
