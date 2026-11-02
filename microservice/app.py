"""GNN microservice: multilingual plagiarism analysis.
Pipeline: sentence split -> multilingual embeddings (retrieval) -> optional KG+GNN re-scoring
-> match typing (verbatim / translation / paraphrase / idea) -> AI-content score."""
import os, re, glob, difflib
from functools import lru_cache
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from langdetect import detect, DetectorFactory
from sentence_transformers import SentenceTransformer

from kg import build_graph, ensure_wordnet, N_REL
from gnn import CLUniDepWordGNN
from ai_detect import detect_ai

DetectorFactory.seed = 0
SUPPORTED = {"en", "es", "fr", "ar", "de"}
MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
CORPUS_DIR = os.getenv("CORPUS_DIR", "../data/corpus")
WEIGHTS = os.getenv("GNN_WEIGHTS", "weights/clgnn.pt")
THRESH = float(os.getenv("PLAG_THRESHOLD", "0.78"))   # flagged as plagiarism
IDEA = float(os.getenv("IDEA_THRESHOLD", "0.62"))     # flagged as possible idea overlap
GNN_W = float(os.getenv("GNN_WEIGHT", "0.4"))         # only used when trained weights exist

app = FastAPI(title="CL-UniDepWord-GNN service")
encoder = model = None
trained = False
corpus_items, corpus_emb = [], np.zeros((0, 384), dtype="float32")


def lang_of(text):
    try:
        return detect(text)
    except Exception:
        return "unknown"


def split_sentences(text):
    parts = re.split(r"(?<=[.!?؟。])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.split()) >= 3]


def embed(texts):
    return encoder.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype("float32")


@app.on_event("startup")
def startup():
    global encoder, model, trained, corpus_items, corpus_emb
    ensure_wordnet()
    encoder = SentenceTransformer(MODEL_NAME)
    torch.manual_seed(0)
    model = CLUniDepWordGNN(N_REL, in_dim=encoder.get_sentence_embedding_dimension()).eval()
    if os.path.exists(WEIGHTS):
        model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        trained = True
    # Reference corpora: data/corpus/<dataset>.<lang>.txt, one sentence per line
    for path in glob.glob(os.path.join(CORPUS_DIR, "*.txt")):
        parts = os.path.basename(path)[:-4].split(".")
        lines = [l.strip() for l in open(path, encoding="utf-8", errors="ignore") if len(l.split()) >= 3][:50000]
        lang = parts[-1] if len(parts) > 1 and parts[-1] in SUPPORTED else lang_of(" ".join(lines[:20]))
        corpus_items += [{"source": parts[0], "text": l, "lang": lang} for l in lines]
    if corpus_items:
        corpus_emb = embed([i["text"] for i in corpus_items])


@lru_cache(maxsize=4096)
def graph_emb(text, lang):
    x, ei, et, _ = build_graph(text, lang, encoder)
    with torch.no_grad():
        return model.encode_graph(x, ei, et)[0].numpy()


def classify(sent, match, lang, mlang, score):
    if score >= THRESH:
        if mlang not in (None, "unknown") and mlang != lang:
            return "translation"
        if difflib.SequenceMatcher(None, sent.lower(), match.lower()).ratio() >= 0.9:
            return "verbatim"
        return "paraphrase"
    return "idea" if score >= IDEA else None


class Ref(BaseModel):
    source: str
    text: str
    lang: Optional[str] = None


class Req(BaseModel):
    text: str
    references: List[Ref] = []


@app.get("/health")
def health():
    return {"ok": True, "corpus_sentences": len(corpus_items), "gnn_trained": trained}


@app.post("/analyze")
def analyze(req: Req):
    sents = split_sentences(req.text)
    lang = lang_of(req.text[:5000])
    items, embs = list(corpus_items), [corpus_emb]
    for r in req.references:
        rl = r.lang or lang_of(r.text[:2000])
        rs = split_sentences(r.text)
        if rs:
            items += [{"source": r.source, "text": s, "lang": rl} for s in rs]
            embs.append(embed(rs))
    all_emb = np.vstack(embs) if items else None
    out = []
    if sents:
        d_emb = embed(sents)
        sims = d_emb @ all_emb.T if items else None
        for i, s in enumerate(sents):
            rec = {"idx": i, "text": s, "score": 0.0, "type": None, "source": None, "matched_text": None, "source_lang": None}
            if items:
                j = int(np.argmax(sims[i]))
                score = float(sims[i, j])
                m = items[j]
                if trained and score >= IDEA - 0.1:   # KG + GNN re-scoring of candidate pairs
                    g = float(graph_emb(s, lang) @ graph_emb(m["text"], m["lang"]))
                    score = (1 - GNN_W) * score + GNN_W * g
                rec.update(score=round(score, 4), type=classify(s, m["text"], lang, m["lang"], score))
                if rec["type"]:
                    rec.update(source=m["source"], matched_text=m["text"], source_lang=m["lang"])
            out.append(rec)

    total = sum(len(r["text"]) for r in out) or 1
    plag = sum(len(r["text"]) for r in out if r["type"] in ("verbatim", "translation", "paraphrase"))
    idea = sum(len(r["text"]) for r in out if r["type"] == "idea")
    counts = {t: sum(1 for r in out if r["type"] == t) for t in ("verbatim", "translation", "paraphrase", "idea")}
    plag_pct, idea_pct = round(100 * plag / total, 2), round(100 * idea / total, 2)

    # knowledge graph of the strongest match (or the longest sentence) for visualisation
    graph = {"nodes": [], "edges": []}
    if out:
        pick = max(out, key=lambda r: (r["score"], len(r["text"])))
        graph = build_graph(pick["text"], lang, encoder)[3]
        graph["sentence"] = pick["text"]

    return {
        "language": lang,
        "language_supported": lang in SUPPORTED,
        "plagiarism_percent": plag_pct,
        "idea_overlap_percent": idea_pct,
        "authenticity_score": round(max(0.0, 100 - plag_pct - 0.5 * idea_pct), 2),
        "type_counts": counts,
        "ai": detect_ai([r["text"] for r in out], lang),
        "sentences": out,
        "graph": graph,
        "models": {"embedding": MODEL_NAME, "gnn_trained": trained, "reference_sentences": len(items)},
    }
