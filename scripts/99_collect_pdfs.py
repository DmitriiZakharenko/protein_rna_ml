#!/usr/bin/env python3
"""Script 99: helper for collecting the PDFs of the papers that are still unchecked.

  python3 scripts/99_collect_pdfs.py page    writes data/external/kd_audit/pdf_collect.html, a checklist of the unchecked papers grouped by publisher
                                             (DOI links, sorted by the number of table rows), so that one login per publisher is enough
  python3 scripts/99_collect_pdfs.py ingest  reads the PDFs in data/external/kd_audit/inbox_pdf/, finds the paper of each file by the DOI or the title
                                             on its first pages and copies it to data/external/kd_audit/pdf/<PMID>.pdf (the file in inbox_pdf is kept)
Matches are written to inbox_ingest_log.tsv. A file is copied only when the DOI or the title identifies exactly one unchecked paper and pdf/<PMID>.pdf does not exist.
"""
import hashlib, html, json, re, shutil, subprocess, sys, difflib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
PUB = {"10.1021": "ACS", "10.1016": "Elsevier / ScienceDirect", "10.1006": "Elsevier / ScienceDirect", "10.1093": "Oxford University Press",
       "10.1074": "JBC (ASBMB)", "10.1002": "Wiley", "10.1046": "Wiley", "10.1111": "Wiley", "10.1007": "Springer",
       "10.1038": "Nature (Springer Nature)", "10.1073": "PNAS", "10.1261": "RNA Society", "10.1101": "Cold Spring Harbor",
       "10.1128": "ASM", "10.1126": "Science (AAAS)", "10.1017": "Cambridge UP", "10.1080": "Taylor and Francis", "10.1042": "Portland Press"}


def remaining():
    done = set((D / "verification/done_pmids.txt").read_text().split())
    out = []
    for l in open(D / "verification/tasks.jsonl"):
        x = json.loads(l)
        if x["pmid"] not in done:
            out.append(dict(pmid=x["pmid"], doi=(x.get("doi") or "").lower(), title=x.get("title") or "", rows=len(x["rows"]), year=x.get("year", "")))
    return out


def page():
    rem = remaining()
    groups = {}
    for r in rem:
        groups.setdefault(PUB.get(r["doi"].split("/")[0], "other"), []).append(r)
    order = sorted(groups, key=lambda k: -sum(r["rows"] for r in groups[k]))
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>PDF collection</title><style>body{font:15px sans-serif;max-width:980px;margin:2em auto}"
         "h2{margin-top:1.6em;border-bottom:1px solid #aaa}li{margin:.35em 0}.done{opacity:.4;text-decoration:line-through}.n{color:#666}</style></head><body>",
         "<h1>PDFs still needed</h1><p>Per publisher: log in once (Freiburg: myLogin, Basel: SWITCH edu-ID, 'Access through your institution'), then open the links below one after another. "
         "Set the browser to save PDFs to <code>data/external/kd_audit/inbox_pdf/</code>. Tick a box when a PDF is saved (the ticks stay in this browser).</p>"]
    for k in order:
        g = sorted(groups[k], key=lambda r: -r["rows"])
        h.append(f"<h2>{html.escape(k)}: {len(g)} papers, {sum(r['rows'] for r in g)} rows</h2><ol>")
        for r in g:
            link = f"https://doi.org/{r['doi']}" if r["doi"] else f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/"
            h.append(f"<li><input type='checkbox' data-k='{r['pmid']}'> <a href='{link}' target='_blank' rel='noopener'>{html.escape(r['title'][:110])}</a> "
                     f"<span class='n'>PMID {r['pmid']}, {r['rows']} rows</span></li>")
        h.append("</ol>")
    h.append("<script>document.querySelectorAll('input[data-k]').forEach(c=>{try{c.checked=localStorage.getItem('pdf_'+c.dataset.k)==='1'}catch(e){}"
             "const f=()=>{c.parentElement.classList.toggle('done',c.checked)};f();c.onchange=()=>{try{localStorage.setItem('pdf_'+c.dataset.k,c.checked?'1':'0')}catch(e){};f()}})</script></body></html>")
    (D / "pdf_collect.html").write_text("\n".join(h))
    (D / "inbox_pdf").mkdir(exist_ok=True)
    print("pdf_collect.html written:", len(rem), "papers,", sum(r["rows"] for r in rem), "rows")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def ingest():
    rem = remaining()
    by_doi = {r["doi"]: r for r in rem if r["doi"]}
    log = []
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    known = {sha(q) for q in (D / "pdf").glob("*.pdf")}
    for f in sorted((D / "inbox_pdf").glob("*.pdf")):
        if sha(f) in known:
            continue  # the same file is already in pdf/
        try:
            txt = subprocess.run(["pdftotext", "-f", "1", "-l", "3", str(f), "-"], capture_output=True, text=True, timeout=60).stdout
        except Exception as e:
            log.append((f.name, "", "unreadable", str(e)[:60])); continue
        dois = {m.lower().rstrip(".,;)") for m in re.findall(r"10\.\d{4,9}/[^\s\"<>]+", txt)}
        hit = [by_doi[d] for d in dois if d in by_doi]
        how = "doi"
        if len({r["pmid"] for r in hit}) != 1:
            words = set(norm(txt[:6000]))
            best = []
            for r in rem:
                tw = [w for w in norm(r["title"]) if len(w) > 3]
                if tw:
                    best.append((sum(w in words for w in tw) / len(tw), r))
            best.sort(key=lambda z: -z[0])
            hit = [best[0][1]] if best and best[0][0] > 0.9 and (len(best) < 2 or best[1][0] < 0.8) else []
            how = "title"
        if len({r["pmid"] for r in hit}) != 1:
            # fallback: file name equals the DOI suffix, accepted only if half of the title words occur on the first pages
            stem = re.sub(r" \(\d+\)$", "", f.stem.lower())
            dots = re.sub(r"[-_ ]", ".", stem)
            cand = [r for r in rem if r["doi"].rsplit("/", 1)[-1] in (stem, dots) or r["doi"].split("/", 1)[-1] in (stem, dots)]
            if not cand and re.fullmatch(r"\d{6}", stem):  # old NAR file names: volume (2 digits) and page (4 digits)
                vol, pg = stem[:2], int(stem[2:])
                cand = [r for r in rem if re.fullmatch(rf"10\.1093/nar/{vol}\.\d+\.{pg}", r["doi"])]
            words = set(norm(txt[:8000]))
            def cover(r):
                tw = [w for w in norm(r["title"]) if len(w) > 3]
                return sum(w in words for w in tw) / len(tw) if tw else 0
            if len(cand) == 1 and cover(cand[0]) >= 0.5:
                hit, how = cand, "file name + title"
            elif len(cand) == 1 and len(txt.split()) < 100:
                hit, how = cand, "file name only (scanned, no text)"
            # file names of the form author-year-title: the title words of the name must match one paper of the list and the first pages must contain them
            if len({r["pmid"] for r in hit}) != 1:
                fw = {w for w in norm(re.sub(r"^[a-z\-]+-(et-al-)?\d{4}-", "", f.stem.lower().replace("-", " "))) if len(w) > 3}
                sc = []
                for r in rem:
                    tw = {w for w in norm(r["title"]) if len(w) > 3}
                    if tw and fw:
                        sc.append((len(fw & tw) / len(fw | tw), r))
                sc.sort(key=lambda z: -z[0])
                if sc and sc[0][0] >= 0.6 and (len(sc) < 2 or sc[1][0] <= sc[0][0] - 0.2):
                    tw = [w for w in norm(sc[0][1]["title"]) if len(w) > 3]
                    if sum(w in set(norm(txt[:8000])) for w in tw) / len(tw) >= 0.5:
                        hit, how = [sc[0][1]], "title from file name"
        if len({r["pmid"] for r in hit}) != 1:
            log.append((f.name, "", "no unique match", "")); continue
        r = hit[0]
        dst = D / "pdf" / f"{r['pmid']}.pdf"
        if dst.exists():
            log.append((f.name, r["pmid"], "skipped, pdf exists", how)); continue
        shutil.copy2(f, dst)
        log.append((f.name, r["pmid"], "copied", how))
    with open(D / "inbox_ingest_log.tsv", "a") as o:
        for l in log:
            o.write("\t".join(l) + "\n")
    for l in log:
        print(*l, sep="\t")
    print(len([l for l in log if l[2] == "copied"]), "copied of", len(log))


if __name__ == "__main__":
    {"page": page, "ingest": ingest}[sys.argv[1]]()
