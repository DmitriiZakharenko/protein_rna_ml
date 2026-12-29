#!/usr/bin/env python3
"""DO NOT RUN. Script 101 was tried once on 2026-12-16 and was followed by an IP block from ScienceDirect. Programmatic access to the publisher sites is not permitted.

Script 101: slow, supervised PDF downloader for the papers that are still unchecked.

It drives a visible Chrome window with its own profile (data/external/kd_audit/.browser_profile). The person logs in there once (institutional login) and the
session cookies stay in that profile. The script never types a password and never tries to get around a captcha, a bot check or a login wall. When such a page
appears it stops and waits until the person has solved it in the window.

  python3 scripts/101_pdf_downloader.py login --site https://www.sciencedirect.com     opens the site and waits (until the flag file .login_done exists or 15 minutes)
  python3 scripts/101_pdf_downloader.py run --prefix 10.1016,10.1006 --limit 20       downloads in the order of the number of table rows, 25 to 45 s between papers
  python3 scripts/101_pdf_downloader.py run --dois 10.1016/j.celrep.2019.11.116         downloads the listed DOIs only (test)

PDFs go to data/external/kd_audit/inbox_pdf/auto_<PMID>.pdf, a line per paper goes to inbox_download_log.tsv. The file is accepted only if it starts with %PDF.
After a run, `python3 scripts/99_collect_pdfs.py ingest` checks the DOI or title of each file and copies it to pdf/<PMID>.pdf.
The profile folder holds the login cookies and must not be committed or shared.
"""
import argparse, json, random, re, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/external/kd_audit"
PROFILE = D / ".browser_profile"
INBOX = D / "inbox_pdf"
LOG = D / "inbox_download_log.tsv"
FLAG = D / ".login_done"
CHALLENGE = re.compile(r"just a moment|verify (you are|that you are) human|captcha|are you a robot|access denied|unusual traffic|checking your browser|"
                       r"proof of work|preparing to download|security check", re.I)


def remaining():
    done = set((D / "verification/done_pmids.txt").read_text().split())
    out = []
    for l in open(D / "verification/tasks.jsonl"):
        x = json.loads(l)
        if x["pmid"] not in done and x.get("doi") and not (D / "pdf" / f"{x['pmid']}.pdf").exists():
            out.append(dict(pmid=x["pmid"], doi=x["doi"], rows=len(x["rows"])))
    return sorted(out, key=lambda r: -r["rows"])


def log(pmid, doi, status, n=0, note=""):
    new = not LOG.exists()
    with open(LOG, "a") as f:
        if new:
            f.write("time\tpmid\tdoi\tstatus\tbytes\tnote\n")
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{pmid}\t{doi}\t{status}\t{n}\t{note}\n")


def context(p):
    PROFILE.mkdir(exist_ok=True)
    return p.chromium.launch_persistent_context(str(PROFILE), channel="chrome", headless=False, accept_downloads=True, viewport=None)


def challenged(page):
    try:
        return bool(CHALLENGE.search((page.title() or "") + " " + page.inner_text("body")[:1500]))
    except Exception:
        return False


def wait_if_challenged(page, minutes=10):
    if not challenged(page):
        return True
    print("A check page is shown. Please solve it in the browser window.", flush=True)
    end = time.time() + minutes * 60
    while time.time() < end:
        time.sleep(5)
        if not challenged(page):
            return True
    return False


def find_pdf_url(page):
    u = page.evaluate("() => { const m = document.querySelector('meta[name=citation_pdf_url]'); return m ? m.content : ''; }")
    if u:
        return u
    return page.evaluate("""() => { const a = [...document.querySelectorAll('a[href]')].find(x => /pdfft|\\/pdf\\b|\\.pdf(\\?|$)/i.test(x.href) &&
                            /pdf/i.test(x.innerText + x.href)); return a ? a.href : ''; }""")


def open_in_window(ctx, pdf, referer, pmid, doi):
    """Opens the PDF address in a window, lets the person pass a check page there, and takes the PDF from the page response or the download."""
    pg = ctx.new_page()
    try:
        for attempt in range(2):
            body = b""
            try:
                with pg.expect_response(lambda r: r.url.split("#")[0] == pdf.split("#")[0] or "pdf" in r.headers.get("content-type", ""), timeout=60000) as ri:
                    pg.goto(pdf, wait_until="commit", timeout=60000)
                body = ri.value.body()
            except Exception:
                try:
                    with pg.expect_download(timeout=30000) as di:
                        pg.goto(pdf, timeout=30000)
                    body = Path(di.value.path()).read_bytes()
                except Exception:
                    pass
            if body[:5] == b"%PDF-":
                return body
            time.sleep(3)
            if challenged(pg):
                if not wait_if_challenged(pg):
                    log(pmid, doi, "stopped: check page not solved"); return "stop"
                continue
            break
        return body
    finally:
        pg.close()


def fetch(ctx, page, rec):
    doi, pmid = rec["doi"], rec["pmid"]
    page.goto(f"https://doi.org/{doi}", wait_until="domcontentloaded", timeout=60000)
    time.sleep(3)
    if not wait_if_challenged(page):
        log(pmid, doi, "stopped: check page not solved"); return "stop"
    pdf = find_pdf_url(page)
    if not pdf:
        log(pmid, doi, "no pdf link", note=page.url[:80]); return "fail"
    r = ctx.request.get(pdf, headers={"Referer": page.url}, timeout=90000)
    body = r.body()
    if body[:5] != b"%PDF-":
        body = open_in_window(ctx, pdf, page.url, pmid, doi)
        if body == "stop":
            return "stop"
    if body[:5] != b"%PDF-" or len(body) < 50000:
        log(pmid, doi, "not a pdf (login needed or blocked)", len(body), pdf[:80]); return "fail"
    INBOX.mkdir(exist_ok=True)
    (INBOX / f"auto_{pmid}.pdf").write_bytes(body)
    log(pmid, doi, "ok", len(body)); return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["login", "run"])
    ap.add_argument("--site", default="https://www.sciencedirect.com")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--dois", default="")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--delay", type=int, nargs=2, default=[25, 45])
    a = ap.parse_args()
    with sync_playwright() as p:
        ctx = context(p)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        if a.mode == "login":
            FLAG.unlink(missing_ok=True)
            page.goto(a.site, wait_until="domcontentloaded", timeout=60000)
            print("Login window open. Log in with the institutional login, then create", FLAG, flush=True)
            end = time.time() + 15 * 60
            while time.time() < end and not FLAG.exists():
                time.sleep(3)
            ctx.close(); return
        todo = remaining()
        if a.dois:
            want = set(a.dois.lower().split(","))
            todo = [r for r in todo if r["doi"].lower() in want]
        elif a.prefix:
            pre = tuple(a.prefix.split(","))
            todo = [r for r in todo if r["doi"].startswith(pre)]
        fails = 0
        for rec in todo[:a.limit]:
            if (INBOX / f"auto_{rec['pmid']}.pdf").exists():
                continue
            try:
                res = fetch(ctx, page, rec)
            except Exception as e:
                log(rec["pmid"], rec["doi"], "error", note=str(e)[:80]); res = "fail"
            print(rec["pmid"], rec["doi"], res, flush=True)
            if res == "stop":
                break
            fails = fails + 1 if res == "fail" else 0
            if fails >= 4:
                print("Four failures in a row, stopping.", flush=True); break
            time.sleep(random.uniform(*a.delay))
        ctx.close()


if __name__ == "__main__":
    main()
