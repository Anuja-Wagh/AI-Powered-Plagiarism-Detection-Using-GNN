"""Optional academic retrieval connectors: CrossRef, Semantic Scholar, arXiv (all free, official APIs).
No scraping; Google Scholar is deliberately not supported (it has no official API).

PRIVACY: queries are fragments of the user's document sent to third-party services, so the
microservice only calls this module when EXTERNAL_RETRIEVAL=1 *and* the request sets use_external."""
import html
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests

STOP = set("""about above after again against also among because been before being between both could does doing
during each from further have having here into itself just more most other over same should some such than that
their them then there these they this those through under until very were what when where which while with would
your""".split())
_ARXIV_LOCK, _arxiv_last = threading.Lock(), [0.0]
NS = {"a": "http://www.w3.org/2005/Atom"}


@dataclass
class Paper:
    source: str                 # CrossRef | SemanticScholar | arXiv
    title: str
    abstract: str
    url: Optional[str] = None
    doi: Optional[str] = None
    year: Optional[int] = None

    def ref(self):
        return {k: v for k, v in {"title": self.title, "url": self.url, "doi": self.doi, "year": self.year}.items() if v}


# ---------------------------------------------------------------------------- query building
def build_queries(sentences: List[str], n: int = 4) -> List[str]:
    """Pick n evenly spaced, information-rich sentences (<= 25 words) as search queries."""
    cands = [s for s in sentences if len(s.split()) >= 8] or list(sentences)
    if not cands or n <= 0:
        return []
    pick = cands if len(cands) <= n else [cands[int(i * len(cands) / n)] for i in range(n)]
    return [" ".join(s.split()[:25]) for s in pick]


def _keywords(q: str, n: int = 6) -> List[str]:
    words = list(dict.fromkeys(w for w in re.findall(r"[a-z][a-z\-]{3,}", q.lower()) if w not in STOP))
    return sorted(words, key=len, reverse=True)[:n]


def _clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"^(abstract|summary)[:.\s]+", "", text, flags=re.I)


# ---------------------------------------------------------------------------- response parsers
def parse_crossref(data: dict) -> List[Paper]:
    out = []
    for it in (data.get("message") or {}).get("items", []):
        abstract = _clean(it.get("abstract", ""))
        if not abstract:
            continue
        year = ((it.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        out.append(Paper("CrossRef", _clean((it.get("title") or [""])[0]), abstract,
                         it.get("URL"), it.get("DOI"), year))
    return out


def parse_semantic_scholar(data: dict) -> List[Paper]:
    out = []
    for it in data.get("data") or []:
        if it.get("abstract"):
            out.append(Paper("SemanticScholar", _clean(it.get("title", "")), _clean(it["abstract"]), it.get("url"),
                             (it.get("externalIds") or {}).get("DOI"), it.get("year")))
    return out


def parse_arxiv(xml_text: str) -> List[Paper]:
    out = []
    for e in ET.fromstring(xml_text).findall("a:entry", NS):
        summary = _clean(e.findtext("a:summary", "", NS))
        if summary:
            published = e.findtext("a:published", "", NS)
            out.append(Paper("arXiv", _clean(e.findtext("a:title", "", NS)), summary, e.findtext("a:id", None, NS),
                             None, int(published[:4]) if published[:4].isdigit() else None))
    return out


# ---------------------------------------------------------------------------- retriever
class ExternalRetriever:
    def __init__(self, sources, per_source=5, timeout=8.0, mailto="", s2_key="", cache_ttl=24 * 3600):
        self.sources, self.per_source, self.timeout, self.ttl = [s.lower() for s in sources], per_source, timeout, cache_ttl
        self.s2_key = s2_key
        self.session = requests.Session()
        self.session.headers["User-Agent"] = f"plagiarism-detector/1.0 (mailto:{mailto})" if mailto else "plagiarism-detector/1.0"
        self.mailto = mailto
        self._cache: Dict[Tuple[str, str], Tuple[float, List[Paper]]] = {}

    def _get(self, url, **kw):
        for attempt in (0, 1):
            r = self.session.get(url, timeout=self.timeout, **kw)
            if r.status_code in (429, 500, 502, 503) and attempt == 0:
                time.sleep(1.5)
                continue
            r.raise_for_status()
            return r

    def _crossref(self, q):
        params = {"query.bibliographic": q, "rows": self.per_source, "select": "DOI,title,abstract,issued,URL"}
        if self.mailto:
            params["mailto"] = self.mailto
        return parse_crossref(self._get("https://api.crossref.org/works", params=params).json())

    def _semantic_scholar(self, q):
        headers = {"x-api-key": self.s2_key} if self.s2_key else {}
        params = {"query": q, "limit": self.per_source, "fields": "title,abstract,year,url,externalIds"}
        return parse_semantic_scholar(self._get("https://api.semanticscholar.org/graph/v1/paper/search",
                                                params=params, headers=headers).json())

    def _arxiv(self, q):
        kw = _keywords(q)
        if not kw:
            return []
        with _ARXIV_LOCK:                       # arXiv asks for at most one request every 3 seconds
            wait = 3.0 - (time.time() - _arxiv_last[0])
            if wait > 0:
                time.sleep(wait)
            _arxiv_last[0] = time.time()
        params = {"search_query": " AND ".join(f"all:{w}" for w in kw), "max_results": self.per_source}
        return parse_arxiv(self._get("https://export.arxiv.org/api/query", params=params).text)

    def _one(self, source, q):
        key = (source, q)
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < self.ttl:
            return hit[1]
        papers = {"crossref": self._crossref, "semanticscholar": self._semantic_scholar, "arxiv": self._arxiv}[source](q)
        if len(self._cache) > 2000:
            self._cache.clear()
        self._cache[key] = (time.time(), papers)
        return papers

    def fetch(self, queries: List[str]) -> Tuple[List[Paper], List[str]]:
        """Run every (source, query) pair in parallel. Returns (deduplicated papers, error messages)."""
        jobs = [(s, q) for q in queries for s in self.sources if s in ("crossref", "semanticscholar", "arxiv")]
        papers, errors = [], []

        def run(job):
            try:
                return self._one(*job), None
            except Exception as e:                       # network/API failures must never break an analysis
                return [], f"{job[0]}: {type(e).__name__}: {e}"[:200]

        with ThreadPoolExecutor(max_workers=6) as pool:
            for res, err in pool.map(run, jobs):
                papers += res
                if err and err not in errors:
                    errors.append(err)
        seen, unique = set(), []
        for p in papers:
            key = (p.doi or "").lower() or re.sub(r"\W+", "", p.title.lower())
            if key and key not in seen:
                seen.add(key)
                unique.append(p)
        return unique, errors
