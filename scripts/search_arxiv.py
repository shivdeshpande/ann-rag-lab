"""List recent arXiv candidates on approximate nearest neighbor search.

Used once to pick the corpus. The chosen IDs live in data/papers.json,
so you only need this script if you want to rebuild or extend the corpus.

    python scripts/search_arxiv.py --max 150 > candidates.tsv
"""
import argparse
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}

QUERY = (
    '(abs:"approximate nearest neighbor" OR abs:"vector search" OR '
    'abs:"vector database" OR abs:"graph-based index" OR abs:"similarity search") '
    "AND (cat:cs.DB OR cat:cs.IR OR cat:cs.DS OR cat:cs.LG)"
)


def search(max_results: int, start: int = 0):
    params = {
        "search_query": QUERY,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "start": start,
        "max_results": max_results,
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        root = ET.fromstring(r.read())
    for e in root.findall("a:entry", NS):
        yield {
            "id": e.find("a:id", NS).text.rsplit("/", 1)[-1],
            "published": e.find("a:published", NS).text[:10],
            "title": " ".join(e.find("a:title", NS).text.split()),
            "primary": e.find("{http://arxiv.org/schemas/atom}primary_category").attrib["term"],
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=150)
    args = ap.parse_args()
    for p in search(args.max):
        print(f"{p['id']}\t{p['published']}\t{p['primary']}\t{p['title']}")
    time.sleep(3)  # arXiv asks for >=3s between API calls
