"""GNN microservice: multilingual plagiarism analysis against real reference sources.

Pipeline
  1. sentence split + multilingual embeddings (Sentence-BERT)
  2. candidate retrieval, top-k per sentence, merged from three places:
       - FAISS index of large corpora (Wikipedia, PAN11, Europarl, OPUS, JRC-Acquis, research abstracts)
       - the signed-in user's earlier uploads (in-memory)
       - optional CrossRef / Semantic Scholar / arXiv abstracts (opt-in per request)
  3. KG + RotatE/GCN/GAT re-scoring of those top-k candidates only (when trained weights exist)
  4. match typing (verbatim / translation / paraphrase / idea) with full source attribution
  5. AI-content score"""
import hmac
import os
import difflib
import logging
from functools import lru_cache
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException
from langdetect import detect, DetectorFactory
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

import config as C
from ai_detect import detect_ai
from external import ExternalRetriever, build_queries
from gnn import CLUniDepWordGNN
from index_store import IndexStore
from indexer import index_corpus
from kg import build_graph, ensure_wordnet, N_REL
from retrieval import MemoryIndex, merge_hits
from textutil import split_sentences

DetectorFactory.seed = 0
log = logging.getLogger("plagiarism")
SUPPORTED = {"en", "es", "fr", "ar", "de"}
USER_DATASET, EXTERNAL_DATASET = "UserUploads", "ExternalRetrieval"

app = FastAPI(title="CL-UniDepWord-GNN service")
encoder = model = store = external = None
trained = False
faiss_error = None


def lang_of(text):
    try:
        return detect(text)
    except Exception:
        return "unknown"


def embed(texts):
    return encoder.encode(texts, normalize_embeddings=True, batch_size=C.ENCODE_BATCH,
                          show_progress_bar=False).astype("float32")


def open_store():
    global store, faiss_error
    faiss_error = None
    try:
        s = IndexStore(C.INDEX_DIR, encoder.get_sentence_embedding_dimension(), C.EMBED_MODEL, C.INDEX_TYPE,
                       C.HNSW_M, C.HNSW_EF_CONSTRUCTION, C.HNSW_EF_SEARCH, C.IVF_NLIST, C.IVF_PQ_M, C.IVF_NPROBE)
        s.open()
        store = s
    except Exception as e:                   # missing faiss, dimension mismatch, corrupt index ...
        store, faiss_error = None, f"{type(e).__name__}: {e}"
        log.error("FAISS index unavailable: %s", faiss_error)


@app.on_event("startup")
def startup():
    global encoder, model, trained, external
    ensure_wordnet()
    encoder = SentenceTransformer(C.EMBED_MODEL)
    torch.manual_seed(0)
    model = CLUniDepWordGNN(N_REL, in_dim=encoder.get_sentence_embedding_dimension()).eval()
    if os.path.exists(C.WEIGHTS):
        model.load_state_dict(torch.load(C.WEIGHTS, map_location="cpu"))
        trained = True
    open_store()
    if store is not None and C.AUTO_INDEX:   # cheap no-op when nothing new; use scripts.build_index for big corpora
        try:
            index_corpus(store, embed, C.CORPUS_DIR, max_per_file=C.MAX_PER_FILE, log=log.info)
        except Exception as e:
            log.error("Startup indexing failed: %s", e)
    if C.EXTERNAL_ENABLED:
        external = ExternalRetriever(C.EXTERNAL_SOURCES, C.EXTERNAL_PER_SOURCE, C.EXTERNAL_TIMEOUT,
                                     C.CROSSREF_MAILTO, C.S2_API_KEY)


@lru_cache(maxsize=4096)
def graph_emb(text, lang):
    x, ei, et, _ = build_graph(text, lang, encoder)
    with torch.no_grad():
        return model.encode_graph(x, ei, et)[0].numpy()


def classify(sent, match, lang, mlang, score):
    if score >= C.THRESH:
        if mlang not in (None, "unknown") and mlang != lang:
            return "translation"
        if difflib.SequenceMatcher(None, sent.lower(), match.lower()).ratio() >= 0.9:
            return "verbatim"
        return "paraphrase"
    return "idea" if score >= C.IDEA else None


def rescore(sentence, lang, cands, budget):
    """KG + GNN re-scoring restricted to the FAISS/uploads/external top-k candidates of one sentence."""
    if not trained or not cands:
        return cands
    for c in cands:
        if budget[0] <= 0:
            break
        if c["score"] >= C.IDEA - 0.1:
            g = float(graph_emb(sentence, lang) @ graph_emb(c["text"], c["lang"] or "unknown"))
            c["embed_score"], c["gnn_score"] = c["score"], round(g, 4)
            c["score"] = (1 - C.GNN_W) * c["score"] + C.GNN_W * g
            budget[0] -= 1
    return sorted(cands, key=lambda c: -c["score"])


class Ref(BaseModel):
    source: str
    text: str
    lang: Optional[str] = None


class Req(BaseModel):
    text: str
    references: List[Ref] = []
    use_external: bool = False          # opt-in: sends short fragments of the document to CrossRef/S2/arXiv
    top_k: Optional[int] = None


def _public(c):
    return {"source": c["source"], "dataset": c["dataset"], "matched_text": c["text"],
            "similarity": round(c["score"], 4), "lang": c.get("lang"), "reference": c.get("ref")}


@app.get("/health")
def health():
    st = store.stats() if store else {"sentences": 0, "sources": {}, "datasets": {}, "index_class": None}
    return {
        "ok": True,
        "corpus_sentences": st["sentences"],
        "datasets_loaded": sorted(st["sources"]),
        "sources": st["sources"],
        "datasets": st["datasets"],
        "faiss_index": bool(store and store.ready),
        "index_type": st["index_class"],
        "faiss_error": faiss_error,
        "gnn_trained": trained,
        "external_retrieval": {"enabled": external is not None, "sources": C.EXTERNAL_SOURCES if external else []},
    }


@app.get("/index/stats")
def index_stats():
    return store.stats() if store else {"error": faiss_error}


@app.post("/index/reload")
def index_reload(x_admin_token: str = Header(default="")):
    """Reload the persisted index after `python -m scripts.build_index` ran (no restart needed)."""
    if C.ADMIN_TOKEN and not hmac.compare_digest(x_admin_token, C.ADMIN_TOKEN):
        raise HTTPException(403, "Invalid admin token")
    if store is not None:
        store.close()
    open_store()
    return health()


@app.post("/analyze")
def analyze(req: Req):
    sents = split_sentences(req.text)
    lang = lang_of(req.text[:5000])
    k = max(1, min(req.top_k or C.TOP_K, 50))
    dim = encoder.get_sentence_embedding_dimension()
    d_emb = embed(sents) if sents else np.zeros((0, dim), dtype="float32")

    # --- candidate retrieval -------------------------------------------------------------------
    corpus_hits = store.search(d_emb, k) if (store and sents) else [[] for _ in sents]

    user_idx = MemoryIndex(dim)
    for r in req.references:
        rl = r.lang or lang_of(r.text[:2000])
        rs = split_sentences(r.text)
        if rs:
            user_idx.add([{"source": r.source, "dataset": USER_DATASET, "lang": rl, "text": s, "ref": None} for s in rs],
                         embed(rs))
    user_hits = user_idx.search(d_emb, k)

    ext_idx, ext_report = MemoryIndex(dim), {"enabled": False}
    if req.use_external:
        if external is None:
            ext_report = {"enabled": False, "reason": "external retrieval is disabled on the server (EXTERNAL_RETRIEVAL=0)"}
        elif sents:
            papers, errors = external.fetch(build_queries(sents, C.EXTERNAL_QUERIES))
            items = []
            for p in papers:
                pl = lang_of(p.abstract[:500])
                items += [{"source": p.source, "dataset": EXTERNAL_DATASET, "lang": pl, "text": s, "ref": p.ref()}
                          for s in split_sentences(p.abstract)]
            if items:
                ext_idx.add(items, embed([i["text"] for i in items]))
            ext_report = {"enabled": True, "papers": len(papers), "sentences": len(items), "errors": errors}
    ext_hits = ext_idx.search(d_emb, k)

    # --- scoring --------------------------------------------------------------------------------
    budget, out = [C.GNN_MAX_PAIRS], []
    for i, s in enumerate(sents):
        cands = merge_hits(corpus_hits[i], user_hits[i], ext_hits[i], k=k)
        cands = rescore(s, lang, cands, budget)
        rec = {"idx": i, "text": s, "score": 0.0, "similarity": 0.0, "type": None, "source": None,
               "dataset": None, "matched_text": None, "source_lang": None, "reference": None, "matches": []}
        if cands:
            best = cands[0]
            typ = classify(s, best["text"], lang, best["lang"], best["score"])
            rec.update(score=round(best["score"], 4), similarity=round(best["score"], 4), type=typ)
            if typ:
                rec.update(source=best["source"], dataset=best["dataset"], matched_text=best["text"],
                           source_lang=best["lang"], reference=best.get("ref"),
                           matches=[_public(c) for c in cands if c["score"] >= C.IDEA][:C.MAX_MATCHES])
                if "gnn_score" in best:
                    rec.update(embedding_score=round(best["embed_score"], 4), gnn_score=best["gnn_score"])
        out.append(rec)

    total = sum(len(r["text"]) for r in out) or 1
    plag = sum(len(r["text"]) for r in out if r["type"] in ("verbatim", "translation", "paraphrase"))
    idea = sum(len(r["text"]) for r in out if r["type"] == "idea")
    counts = {t: sum(1 for r in out if r["type"] == t) for t in ("verbatim", "translation", "paraphrase", "idea")}
    plag_pct, idea_pct = round(100 * plag / total, 2), round(100 * idea / total, 2)

    agg = {}
    for r in out:
        if r["type"]:
            agg[(r["source"], r["dataset"])] = agg.get((r["source"], r["dataset"]), 0) + 1
    breakdown = [{"source": s, "dataset": d, "sentences": n} for (s, d), n in sorted(agg.items(), key=lambda kv: -kv[1])]

    graph = {"nodes": [], "edges": []}
    if out:
        pick = max(out, key=lambda r: (r["score"], len(r["text"])))
        graph = build_graph(pick["text"], lang, encoder)[3]
        graph["sentence"] = pick["text"]

    st = store.stats() if store else {"sentences": 0}
    return {
        "language": lang,
        "language_supported": lang in SUPPORTED,
        "plagiarism_percent": plag_pct,
        "idea_overlap_percent": idea_pct,
        "authenticity_score": round(max(0.0, 100 - plag_pct - 0.5 * idea_pct), 2),
        "type_counts": counts,
        "source_breakdown": breakdown,
        "ai": detect_ai([r["text"] for r in out], lang),
        "sentences": out,
        "graph": graph,
        "external": ext_report,
        "models": {"embedding": C.EMBED_MODEL, "gnn_trained": trained, "top_k": k,
                   "faiss_index": bool(store and store.ready),
                   "reference_sentences": st["sentences"] + len(user_idx) + len(ext_idx)},
    }
