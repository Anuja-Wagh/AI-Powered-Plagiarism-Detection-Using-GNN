import gzip
import json
import os
import sqlite3
import zlib

import numpy as np
import pytest

from corpus_loader import discover, iter_batches
from external import build_queries, parse_arxiv, parse_crossref, parse_semantic_scholar
from index_store import IndexStore
from indexer import index_corpus
from retrieval import MemoryIndex, merge_hits

DIM = 16


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.random.default_rng(zlib.crc32(t.lower().encode())).normal(size=DIM)
        out.append(v / np.linalg.norm(v))
    return np.array(out, dtype="float32")


@pytest.fixture
def corpus(tmp_path):
    c = tmp_path / "corpus"
    (c / "Wikipedia").mkdir(parents=True)
    (c / "PAN11").mkdir()
    with gzip.open(c / "Wikipedia" / "wikipedia.en.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"text": "The Eiffel Tower was completed in 1889 for the World's Fair.",
                            "title": "Eiffel Tower", "url": "https://en.wikipedia.org/wiki/Eiffel_Tower"}) + "\n")
        f.write(json.dumps({"text": "Paris is the capital and largest city of France.", "title": "Paris"}) + "\n")
    (c / "PAN11" / "pan11.en.txt").write_text(
        "Regular exercise improves memory in older adults.\nRegular exercise improves memory in older adults.\nshort one\n")
    (c / "europarl_de.txt").write_text("Das Parlament hat den Bericht gestern angenommen.\n", encoding="utf-8")
    (c / "README.txt").write_text("ignore me")
    return c


def new_store(tmp_path, **kw):
    s = IndexStore(tmp_path / "idx", DIM, "fake-model", **kw)
    s.open()
    return s


def test_discover_names_sources_and_languages(corpus):
    files = {f.key: f for f in discover(corpus)}
    assert set(files) == {"Wikipedia/wikipedia.en.jsonl.gz", "PAN11/pan11.en.txt", "europarl_de.txt"}
    w = files["Wikipedia/wikipedia.en.jsonl.gz"]
    assert (w.source, w.dataset, w.lang, w.kind) == ("Wikipedia", "WikipediaDump", "en", "jsonl")
    e = files["europarl_de.txt"]
    assert (e.source, e.dataset, e.lang) == ("Europarl", "Europarl-v7", "de")


def test_loader_dedups_filters_and_keeps_refs(corpus):
    by = {f.key: f for f in discover(corpus)}
    rows = [r for b in iter_batches(by["PAN11/pan11.en.txt"]) for r in b]
    assert [t for t, _ in rows] == ["Regular exercise improves memory in older adults."]   # dup + too short dropped
    wiki = [r for b in iter_batches(by["Wikipedia/wikipedia.en.jsonl.gz"]) for r in b]
    assert json.loads(wiki[0][1])["title"] == "Eiffel Tower"


def test_index_search_attribution_and_stats(tmp_path, corpus):
    s = new_store(tmp_path)
    rep = index_corpus(s, fake_embed, corpus, log=lambda *_: None)
    assert rep["sentences_added"] == 4 and s.ntotal == 4
    q = fake_embed(["The Eiffel Tower was completed in 1889 for the World's Fair."])
    hit = s.search(q, 3)[0][0]
    assert hit["source"] == "Wikipedia" and hit["dataset"] == "WikipediaDump" and hit["score"] > 0.99
    assert hit["ref"]["url"].endswith("Eiffel_Tower")
    st = s.stats()
    assert st["sources"] == {"Wikipedia": 2, "PAN11": 1, "Europarl": 1}


def test_incremental_and_persistence(tmp_path, corpus):
    s = new_store(tmp_path)
    index_corpus(s, fake_embed, corpus, log=lambda *_: None)
    s.close()
    s2 = new_store(tmp_path)                                  # reload from disk
    assert s2.ntotal == 4
    rep = index_corpus(s2, fake_embed, corpus, log=lambda *_: None)
    assert rep["sentences_added"] == 0 and len(rep["skipped"]) == 3
    (corpus / "OPUS").mkdir()
    (corpus / "OPUS" / "opus.fr.txt").write_text("Le comité a approuvé les nouvelles règles hier.\n", encoding="utf-8")
    rep = index_corpus(s2, fake_embed, corpus, log=lambda *_: None)
    assert rep["sentences_added"] == 1 and s2.ntotal == 5 and s2.stats()["sources"]["OPUS"] == 1


def test_changed_file_is_reported_not_duplicated(tmp_path, corpus):
    s = new_store(tmp_path)
    index_corpus(s, fake_embed, corpus, log=lambda *_: None)
    with open(corpus / "europarl_de.txt", "a", encoding="utf-8") as f:
        f.write("Ein weiterer Satz ist hinzugefuegt worden.\n")
    rep = index_corpus(s, fake_embed, corpus, log=lambda *_: None)
    assert rep["changed"] == ["europarl_de.txt"] and s.ntotal == 4
    rep = index_corpus(s, fake_embed, corpus, rebuild=True, log=lambda *_: None)
    assert s.ntotal == 5


def test_crash_between_sqlite_commit_and_faiss_save_is_repaired(tmp_path, corpus):
    s = new_store(tmp_path)
    index_corpus(s, fake_embed, corpus, log=lambda *_: None)
    s.close()
    db = sqlite3.connect(tmp_path / "idx" / "meta.sqlite")     # simulate rows committed but FAISS not saved
    db.execute("INSERT INTO sentences VALUES(99,'X','X','en','ghost row',NULL)")
    db.execute("INSERT INTO files VALUES('ghost.txt',1,1,'X','X','en',4,5,1,0)")
    db.commit()
    db.close()
    s2 = new_store(tmp_path)
    assert s2.ntotal == 4 and s2.get_file("ghost.txt") is None
    assert s2.stats()["sentences"] == 4


def test_failed_indexing_run_rolls_back(tmp_path, corpus):
    s = new_store(tmp_path)
    index_corpus(s, fake_embed, corpus, log=lambda *_: None)
    (corpus / "OPUS").mkdir()
    (corpus / "OPUS" / "opus.fr.txt").write_text("Le comité a approuvé les nouvelles règles hier.\n", encoding="utf-8")

    def boom(texts):
        raise RuntimeError("GPU fell over")
    with pytest.raises(RuntimeError):
        index_corpus(s, boom, corpus, log=lambda *_: None)
    assert s.ntotal == 4 and s.get_file("OPUS/opus.fr.txt") is None


def test_model_mismatch_is_refused(tmp_path, corpus):
    s = new_store(tmp_path)
    index_corpus(s, fake_embed, corpus, log=lambda *_: None)
    s.close()
    with pytest.raises(RuntimeError, match="rebuild"):
        IndexStore(tmp_path / "idx", DIM, "another-model").open()


def test_memory_index_and_merge():
    mi = MemoryIndex(DIM)
    items = [{"source": "a.txt", "dataset": "UserUploads", "lang": "en", "text": t, "ref": None} for t in ("one two three", "four five six")]
    mi.add(items, fake_embed([i["text"] for i in items]))
    top = mi.search(fake_embed(["four five six"]), 2)[0]
    assert top[0]["text"] == "four five six" and top[0]["score"] > 0.99
    merged = merge_hits(top, top, [{"source": "x", "dataset": "d", "lang": "en", "text": "z", "score": 0.5, "ref": None}], k=5)
    assert len(merged) == 3 and merged[0]["score"] >= merged[1]["score"]


def test_external_parsers_and_queries():
    cr = parse_crossref({"message": {"items": [
        {"DOI": "10.1/x", "title": ["Memory in ageing"], "abstract": "<jats:p>Abstract Exercise helps memory.</jats:p>",
         "issued": {"date-parts": [[2020]]}, "URL": "https://doi.org/10.1/x"},
        {"DOI": "10.1/y", "title": ["No abstract"]}]}})
    assert len(cr) == 1 and cr[0].abstract == "Exercise helps memory." and cr[0].year == 2020
    s2 = parse_semantic_scholar({"data": [{"title": "T", "abstract": "A b c d.", "year": 2021, "url": "u",
                                           "externalIds": {"DOI": "10.2/z"}}, {"title": "none", "abstract": None}]})
    assert len(s2) == 1 and s2[0].doi == "10.2/z"
    xml = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1234.5678v1</id>
      <title>Graph  networks</title><summary> We study graphs. </summary><published>2019-05-01T00:00:00Z</published></entry></feed>"""
    ax = parse_arxiv(xml)
    assert ax[0].source == "arXiv" and ax[0].title == "Graph networks" and ax[0].year == 2019
    assert ax[0].ref()["url"].startswith("http://arxiv.org")
    sents = [f"This is research sentence number {i} about graph neural networks and plagiarism detection." for i in range(20)]
    qs = build_queries(sents, 4)
    assert len(qs) == 4 and all(len(q.split()) <= 25 for q in qs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
