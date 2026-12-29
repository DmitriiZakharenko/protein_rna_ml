#!/usr/bin/env python3
"""Script 102: page with direct PDF links, opened one at a time by the person in their own browser.

  python3 scripts/102_pdf_open_page.py elsevier     writes data/external/kd_audit/pdf_open_elsevier.html

For Elsevier the PII of each article is taken from Crossref (alternative-id) and the PDF address is
https://www.sciencedirect.com/science/article/pii/<PII>/pdfft?isDTMRedir=true&download=true
The page has a button that opens the next address in new tabs. Each tab downloads one PDF when the browser is logged in through the library.
Nothing is automated in the browser: the person clicks the button, passes any check page and the downloads go to the normal download folder.
PII values are cached in data/external/kd_audit/pii_cache.json.
"""
import html, json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
PUB = {"elsevier": ("10.1016/", "10.1006/"), "acs": ("10.1021/",), "pnas": ("10.1073/",), "oup": ("10.1093/",), "rna": ("10.1261/",),
       "jbc": ("10.1074/",)}
DIRECT = {"acs": "https://pubs.acs.org/doi/pdf/{doi}", "pnas": "https://www.pnas.org/doi/pdf/{doi}"}
SITE = {"elsevier": "sciencedirect.com", "acs": "pubs.acs.org", "pnas": "pnas.org", "oup": "academic.oup.com", "rna": "rnajournal.cshlp.org", "jbc": "jbc.org"}


def remaining(prefixes):
    done = set((D / "verification/done_pmids.txt").read_text().split())
    out = []
    for l in open(D / "verification/tasks.jsonl"):
        x = json.loads(l)
        d = x.get("doi") or ""
        if x["pmid"] not in done and d.startswith(prefixes) and not (D / "pdf" / f"{x['pmid']}.pdf").exists():
            out.append(dict(pmid=x["pmid"], doi=d, rows=len(x["rows"]), title=x.get("title") or ""))
    return sorted(out, key=lambda r: -r["rows"])


def pii(doi, cache):
    if doi in cache:
        return cache[doi]
    try:
        w = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.crossref.org/works/" + doi, headers={"User-Agent": "research-client"}), timeout=30).read())["message"]
        v = (w.get("alternative-id") or [""])[0]
    except Exception:
        v = ""
    cache[doi] = v
    time.sleep(1)
    return v


CELL = {"10972765": "molecular-cell", "00928674": "cell", "09692126": "structure", "22111247": "cell-reports",
        "10745521": "chemistry-biology", "09609822": "current-biology"}


def cell_press_url(pii):
    """Cell Press journals are served at cell.com, the ScienceDirect article page shows nothing for them."""
    import re
    m = re.fullmatch(r"S(\d{4})(\d{4})(\d{2})(\d{5})(\w)", pii or "")
    if not m or m[1] + m[2] not in CELL:
        return ""
    return f"https://www.cell.com/{CELL[m[1] + m[2]]}/fulltext/S{m[1]}-{m[2]}({m[3]}){m[4]}-{m[5]}"


def main():
    prefixes = PUB[sys.argv[1]]
    cf = D / "pii_cache.json"
    cache = json.load(open(cf)) if cf.exists() else {}
    rem = remaining(prefixes)
    for r in rem:
        if sys.argv[1] == "elsevier":
            r["pii"] = pii(r["doi"], cache)
            r["url"] = cell_press_url(r["pii"]) or (f"https://www.sciencedirect.com/science/article/pii/{r['pii']}?via=ihub" if r["pii"].startswith("S") else f"https://doi.org/{r['doi']}")
        else:
            r["pii"] = "direct" if sys.argv[1] in DIRECT else ""
            r["url"] = DIRECT[sys.argv[1]].format(doi=r["doi"]) if sys.argv[1] in DIRECT else f"https://doi.org/{r['doi']}"
    json.dump(cache, open(cf, "w"))
    pmc = json.load(open(D / "pmc_by_doi.json")) if (D / "pmc_by_doi.json").exists() else {}
    for r in rem:
        r["pmc"] = pmc.get(r["doi"].lower(), "")
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>PDF links</title><style>body{font:15px sans-serif;max-width:980px;margin:2em auto}"
         "li{margin:.3em 0}.done{opacity:.4}button{font-size:16px;padding:.5em 1em;margin:.5em 0}.n{color:#666}</style></head><body>",
         f"<h1>{len(rem)} papers, {sum(r['rows'] for r in rem)} table rows</h1>",
         f"<p>Before the first click: log in at {SITE[sys.argv[1]]} with the library login (Freiburg myLogin or Basel edu-ID), allow pop-ups for this page, and in Chrome set "
         "<code>chrome://settings/content/pdfDocuments</code> to 'Download PDFs'. Then press the button. Each press opens the next paper in a new tab (the browser allows only one pop-up per click). Wait about 20 seconds between presses and the PDFs are saved "
         "to the download folder. If a tab shows a check page, solve it there. Close the tabs when the downloads are done.</p>",
         "<button id='b'>Open the next paper (free PMC copy if there is one)</button> <span id='s' class='n'></span><ol id='l'>"]
    for r in rem:
        first = f"https://pmc.ncbi.nlm.nih.gov/articles/{r['pmc']}/" if r["pmc"] else r["url"]
        pm = f" | <a href='https://pmc.ncbi.nlm.nih.gov/articles/{r['pmc']}/' target='_blank' rel='noopener'>free full text in PMC</a>" if r["pmc"] else ""
        h.append(f"<li data-u='{html.escape(first)}'><a href='{html.escape(r['url'])}' target='_blank' rel='noopener'>{html.escape(r['title'][:100])}</a>{pm} "
                 f" | <a href='https://doi.org/{html.escape(r['doi'])}' target='_blank' rel='noopener'>doi.org</a> "
                 f"<span class='n'>PMID {r['pmid']}, {r['rows']} rows</span></li>")
    h.append("</ol><script>const L=[...document.querySelectorAll('#l li')];let i=0;try{i=+localStorage.getItem('pdf_next_" + sys.argv[1] + "')||0}catch(e){}"
             "const mark=()=>{L.forEach((x,k)=>x.classList.toggle('done',k<i));document.getElementById('s').textContent='opened '+i+' of '+L.length};mark();"
             "document.getElementById('b').onclick=()=>{for(let k=0;k<1&&i<L.length;k++,i++){window.open(L[i].dataset.u,'_blank')}"
             "try{localStorage.setItem('pdf_next_" + sys.argv[1] + "',i)}catch(e){};mark()}</script></body></html>")
    out = D / f"pdf_open_{sys.argv[1]}.html"
    out.write_text("\n".join(h))
    print(out, len(rem), "papers,", sum(1 for r in rem if r["pii"]), "with PII")


if __name__ == "__main__":
    main()
