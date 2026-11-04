"""Convert raw public datasets into the corpus layout read by the indexer (CORPUS_DIR).

  python -m scripts.prepare_datasets wikipedia --input extracted/ --lang en          # wikiextractor --json output
  python -m scripts.prepare_datasets wikipedia --hf 20231101.en --lang en --limit 2000000   # needs `pip install datasets`
  python -m scripts.prepare_datasets pan11     --input pan-plagiarism-corpus-2011/ --lang en
  python -m scripts.prepare_datasets lines     --source Europarl --lang de --input europarl-v7.de-en.de
  python -m scripts.prepare_datasets lines     --source OPUS     --lang fr --input OpenSubtitles.en-fr.fr
  python -m scripts.prepare_datasets jrc       --input jrc-acquis-xml/ --lang es
  python -m scripts.prepare_datasets abstracts --input arxiv-metadata-oai-snapshot.json --lang en \
         --text-field abstract --title-field title --id-field id --url-template https://arxiv.org/abs/{id}

Outputs are written to <out>/<Source>/<name>.<lang>.txt or .jsonl.gz (default out: CORPUS_DIR).
Wikipedia, PAN11 and abstract records keep title/url so reports can cite the exact article or paper."""
import argparse
import glob
import gzip
import html
import json
import os
import re
import sys
from pathlib import Path

import config as C
from textutil import normalize_paragraphs, split_sentences

MIN_WORDS, MAX_WORDS = 4, 120


def _open_out(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "wt", encoding="utf-8") if str(path).endswith(".gz") else open(path, "w", encoding="utf-8")


def _read(path):
    return gzip.open(path, "rt", encoding="utf-8", errors="ignore") if str(path).endswith(".gz") \
        else open(path, encoding="utf-8", errors="ignore")


def _files(pattern_or_dir, exts=None):
    p = Path(pattern_or_dir)
    if p.is_dir():
        return sorted(f for f in p.rglob("*") if f.is_file() and (not exts or f.suffix in exts or f.name.endswith(tuple(exts))))
    return [Path(f) for f in sorted(glob.glob(str(pattern_or_dir)))]


def _sentences(text):
    return split_sentences(text, MIN_WORDS, MAX_WORDS)


# ------------------------------------------------------------------------------------ Wikipedia
def cmd_wikipedia(a):
    out = _open_out(Path(a.out) / "Wikipedia" / f"wikipedia.{a.lang}.jsonl.gz")
    n = 0

    def articles():
        if a.hf:                                   # streaming from the Hugging Face hub (no 20 GB download)
            from datasets import load_dataset
            for r in load_dataset("wikimedia/wikipedia", a.hf, split="train", streaming=True):
                yield r["title"], r["url"], r["text"]
        else:                                      # wikiextractor --json output: one JSON article per line
            for f in _files(a.input):
                with _read(f) as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        yield r.get("title", ""), r.get("url", ""), r.get("text", "")

    for title, url, text in articles():
        for para in normalize_paragraphs(text):
            for s in _sentences(para):
                out.write(json.dumps({"text": s, "title": title, "url": url}, ensure_ascii=False) + "\n")
                n += 1
        if a.limit and n >= a.limit:
            break
    out.close()
    print(f"Wikipedia: {n:,} sentences")


# ------------------------------------------------------------------------------------ PAN11
def cmd_pan11(a):
    """PAN-PC-11 reference side = the source documents (external detection corpus)."""
    out = _open_out(Path(a.out) / "PAN11" / f"pan11.{a.lang}.jsonl.gz")
    docs = [f for f in Path(a.input).rglob("*.txt") if "source-document" in f.parts]
    if not docs:
        sys.exit("No source-document/*.txt files found under " + a.input)
    n = 0
    for f in sorted(docs):
        text = f.read_text(encoding="utf-8", errors="ignore")
        for para in normalize_paragraphs(text):
            for s in _sentences(para):
                out.write(json.dumps({"text": s, "title": f.name, "id": f.stem}, ensure_ascii=False) + "\n")
                n += 1
    out.close()
    print(f"PAN11: {len(docs)} source documents, {n:,} sentences")


# ------------------------------------------------------------------------------------ Europarl / OPUS
def cmd_lines(a):
    """Plain one-sentence-per-line (Moses) files: Europarl, OPUS, Tatoeba ... Use one call per language."""
    out = _open_out(Path(a.out) / a.source / f"{a.source.lower()}.{a.lang}.txt")
    seen, n = set(), 0
    for f in a.input:
        with _read(f) as fh:
            for line in fh:
                s = html.unescape(line.strip())
                if not (MIN_WORDS <= len(s.split()) <= MAX_WORDS) or s.startswith("<") or s.lower() in seen:
                    continue
                seen.add(s.lower())
                out.write(s + "\n")
                n += 1
                if a.limit and n >= a.limit:
                    break
    out.close()
    print(f"{a.source}/{a.lang}: {n:,} sentences")


# ------------------------------------------------------------------------------------ JRC-Acquis
def cmd_jrc(a):
    out = _open_out(Path(a.out) / "JRC-Acquis" / f"jrc-acquis.{a.lang}.txt")
    p = re.compile(r"<p[^>]*>(.*?)</p>", re.S | re.I)
    n = 0
    for f in _files(a.input, {".xml"}):
        raw = f.read_text(encoding="utf-8", errors="ignore")
        for m in p.finditer(raw):
            para = html.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))
            for s in _sentences(re.sub(r"\s+", " ", para).strip()):
                out.write(s + "\n")
                n += 1
    out.close()
    print(f"JRC-Acquis/{a.lang}: {n:,} sentences")


# ------------------------------------------------------------------------------------ research abstracts
def cmd_abstracts(a):
    """JSON-lines metadata dumps (arXiv Kaggle snapshot, Semantic Scholar/S2ORC exports, CrossRef dumps)."""
    out = _open_out(Path(a.out) / "ResearchAbstracts" / f"{a.name}.{a.lang}.jsonl.gz")
    n = papers = 0
    with _read(a.input) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            abstract = re.sub(r"\s+", " ", r.get(a.text_field) or "").strip()
            if not abstract:
                continue
            papers += 1
            ref = {"title": re.sub(r"\s+", " ", r.get(a.title_field) or "").strip()}
            if a.id_field and r.get(a.id_field):
                ref["id"] = str(r[a.id_field])
                if a.url_template:
                    ref["url"] = a.url_template.format(id=r[a.id_field])
            for s in _sentences(abstract):
                out.write(json.dumps({"text": s, **{k: v for k, v in ref.items() if v}}, ensure_ascii=False) + "\n")
                n += 1
            if a.limit and papers >= a.limit:
                break
    out.close()
    print(f"ResearchAbstracts: {papers:,} papers, {n:,} sentences")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, lang=True):
        p.add_argument("--out", default=C.CORPUS_DIR)
        p.add_argument("--limit", type=int, default=0, help="stop after N sentences (papers for abstracts); 0 = all")
        if lang:
            p.add_argument("--lang", required=True, help="ISO code, e.g. en, es, fr, de, ar")

    p = sub.add_parser("wikipedia"); common(p); p.add_argument("--input"); p.add_argument("--hf", help="HF config, e.g. 20231101.en")
    p.set_defaults(fn=cmd_wikipedia)
    p = sub.add_parser("pan11"); common(p); p.add_argument("--input", required=True); p.set_defaults(fn=cmd_pan11)
    p = sub.add_parser("lines"); common(p); p.add_argument("--source", required=True, help="Europarl, OPUS, ...")
    p.add_argument("--input", nargs="+", required=True); p.set_defaults(fn=cmd_lines)
    p = sub.add_parser("jrc"); common(p); p.add_argument("--input", required=True); p.set_defaults(fn=cmd_jrc)
    p = sub.add_parser("abstracts"); common(p); p.add_argument("--input", required=True); p.add_argument("--name", default="abstracts")
    p.add_argument("--text-field", default="abstract"); p.add_argument("--title-field", default="title")
    p.add_argument("--id-field", default="id"); p.add_argument("--url-template", default="")
    p.set_defaults(fn=cmd_abstracts)

    a = ap.parse_args()
    if a.cmd == "wikipedia" and not (a.input or a.hf):
        ap.error("wikipedia needs --input DIR or --hf CONFIG")
        inp = getattr(a, "input", None)
    for p in ([inp] if isinstance(inp, str) else (inp or [])):
        if not Path(p).exists():
            ap.error(f"input path not found: {p}")
    a.fn(a)
    


if __name__ == "__main__":
    main()
