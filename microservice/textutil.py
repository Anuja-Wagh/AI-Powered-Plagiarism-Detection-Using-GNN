"""Small text helpers shared by the service, the corpus loader and the dataset scripts."""
import re

_SPLIT = re.compile(r"(?<=[.!?؟。])\s+|\n+")
_WS = re.compile(r"\s+")


def split_sentences(text, min_words=3, max_words=None):
    out = []
    for part in _SPLIT.split(text):
        part = part.strip()
        n = len(part.split())
        if n < min_words or (max_words and n > max_words):
            continue
        out.append(part)
    return out


def normalize_paragraphs(text):
    """Join hard-wrapped lines (books, PAN11 source documents) back into paragraphs."""
    return [_WS.sub(" ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
