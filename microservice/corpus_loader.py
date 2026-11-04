"""Corpus discovery and streaming.

Layout (any depth under CORPUS_DIR):
    Wikipedia/wikipedia.en.jsonl.gz     source = folder name
    PAN11/pan11.en.txt                  one sentence per line
    Europarl/europarl.de.txt
    ResearchAbstracts/arxiv.en.jsonl.gz {"text"|"abstract": ..., "title": ..., "url": ...}
    demo.en.txt                         flat files: source = first token of the file name
The language comes from the "<name>.<lang>" suffix; when missing it is detected from the text.
Named corpus_loader (not datasets) so it never shadows the Hugging Face `datasets` package."""
import gzip
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from textutil import split_sentences

SOURCE_LABELS = {
    "pan11": "PAN11", "pan-pc-11": "PAN11", "wikipedia": "Wikipedia", "wiki": "Wikipedia",
    "europarl": "Europarl", "opus": "OPUS", "jrc": "JRC-Acquis", "jrc-acquis": "JRC-Acquis",
    "jrcacquis": "JRC-Acquis", "abstracts": "ResearchAbstracts", "researchabstracts": "ResearchAbstracts",
    "research-abstracts": "ResearchAbstracts", "demo": "Demo",
}
DATASET_IDS = {
    "Wikipedia": "WikipediaDump", "PAN11": "PAN-PC-11", "Europarl": "Europarl-v7", "OPUS": "OPUS",
    "JRC-Acquis": "JRC-Acquis", "ResearchAbstracts": "ResearchAbstracts", "Demo": "DemoCorpus",
}
LANGS = set("ar bg ca cs da de el en es et fa fi fr gl gu he hi hr hu hy id it ja ka ko ku lt lv mk mn "
            "mr ms my nb nl pl pt ro ru sk sl sq sr sv th tr uk ur vi zh".split())
_LANG_SUFFIX = re.compile(r"^(?P<name>.+?)[._](?P<lang>[a-z]{2,3})$")
SPLIT_ABOVE_WORDS = 60          # longer records are split into sentences (abstracts, paragraphs)


@dataclass
class CorpusFile:
    path: str
    key: str                    # path relative to the corpus root; stable identity in the index
    source: str
    dataset: str
    lang: Optional[str]
    kind: str                   # "txt" | "jsonl"
    size: int
    mtime: float


def _open(path, gz):
    return gzip.open(path, "rt", encoding="utf-8", errors="ignore") if gz else open(path, encoding="utf-8", errors="ignore")


def discover(root) -> List[CorpusFile]:
    root = Path(root)
    files = []
    if not root.exists():
        return files
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith((".", "README")):
            continue
        name = p.name
        if name.endswith(".gz"):
            name = name[:-3]
        if name.endswith(".jsonl"):
            kind, stem = "jsonl", name[:-6]
        elif name.endswith(".txt"):
            kind, stem = "txt", name[:-4]
        else:
            continue
        m = _LANG_SUFFIX.match(stem)
        lang = m.group("lang") if m and m.group("lang") in LANGS else None
        base = m.group("name") if lang else stem
        rel = p.relative_to(root)
        raw = rel.parts[0] if len(rel.parts) > 1 else re.split(r"[._]", base)[0]
        source = SOURCE_LABELS.get(raw.lower().replace("_", "-"), raw)
        st = p.stat()
        files.append(CorpusFile(str(p), rel.as_posix(), source, DATASET_IDS.get(source, source),
                                lang, kind, st.st_size, st.st_mtime))
    return files


def _records(cf: CorpusFile) -> Iterator[Tuple[str, Optional[dict]]]:
    with _open(cf.path, cf.path.endswith(".gz")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if cf.kind == "txt":
                yield line, None
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            text = rec.get("text") or rec.get("abstract") or rec.get("sentence")
            if not text:
                continue
            ref = {k: rec[k] for k in ("title", "url", "doi", "id", "year") if rec.get(k)}
            yield text, ref or None


def iter_batches(cf: CorpusFile, batch_size=2000, min_words=3, max_words=120, limit=0, dedup=True):
    """Yield lists of (sentence, ref_json_or_None). Streams; memory stays O(batch)."""
    seen, batch, total = set(), [], 0
    for text, ref in _records(cf):
        n = len(text.split())
        parts = split_sentences(text, min_words, max_words) if n > SPLIT_ABOVE_WORDS else ([text] if n >= min_words else [])
        ref_json = json.dumps(ref, ensure_ascii=False) if ref else None
        for s in parts:
            if dedup:
                h = hash(s.lower())
                if h in seen:
                    continue
                seen.add(h)
            batch.append((s, ref_json))
            total += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
            if limit and total >= limit:
                break
        if limit and total >= limit:
            break
    if batch:
        yield batch
