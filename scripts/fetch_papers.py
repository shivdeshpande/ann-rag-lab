"""Download the corpus PDFs listed in data/papers.json from arXiv.

PDFs are not committed (arXiv's default license doesn't allow
redistribution), so everyone rebuilds the corpus with this script.

    python scripts/fetch_papers.py
"""
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "papers.json"
PDF_DIR = ROOT / "data" / "pdfs"
NS = {"a": "http://www.w3.org/2005/Atom"}
HEADERS = {"User-Agent": "ann-rag-lab/0.1 (research corpus builder)"}


def fetch_metadata(ids):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"id_list": ",".join(ids), "max_results": len(ids)}
    )
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        root = ET.fromstring(r.read())
    meta = {}
    for e in root.findall("a:entry", NS):
        aid = e.find("a:id", NS).text.rsplit("/", 1)[-1]
        meta[aid] = {
            "title": " ".join(e.find("a:title", NS).text.split()),
            "published": e.find("a:published", NS).text[:10],
            "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
            "abstract": " ".join(e.find("a:summary", NS).text.split()),
        }
    return meta


def main():
    papers = json.loads(MANIFEST.read_text())
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    missing_meta = [p["id"] for p in papers if "title" not in p]
    if missing_meta:
        meta = fetch_metadata(missing_meta)
        for p in papers:
            p.update(meta.get(p["id"], {}))
        MANIFEST.write_text(json.dumps(papers, indent=2, ensure_ascii=False) + "\n")
        time.sleep(3)

    for p in papers:
        out = PDF_DIR / f"{p['id']}.pdf"
        if out.exists() and out.stat().st_size > 10_000:
            continue
        req = urllib.request.Request(f"https://arxiv.org/pdf/{p['id']}", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        if not data.startswith(b"%PDF"):
            raise RuntimeError(f"{p['id']}: response is not a PDF")
        out.write_bytes(data)
        print(f"downloaded {p['id']} ({len(data) // 1024} KB) {p.get('title', '')[:60]}")
        time.sleep(3)  # be polite to arXiv
    print(f"{len(papers)} papers ready in {PDF_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
