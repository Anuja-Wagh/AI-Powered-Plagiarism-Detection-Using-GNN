"""Persistent semantic index: FAISS vectors + SQLite metadata (source, dataset, text, reference).

Vector id == row id in SQLite == insertion order, so metadata never has to live in RAM.
Append-only: new corpus files are added incrementally; removing/changing a file needs --rebuild
(HNSW cannot delete vectors).

Crash safety: a file is committed as  SQLite commit -> FAISS save (atomic rename).  On open(),
reconcile() trims any SQLite rows / file records that point past the FAISS vector count, so a crash
between the two steps just means that file is indexed again."""
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS sentences(
  id INTEGER PRIMARY KEY, source TEXT NOT NULL, dataset TEXT NOT NULL,
  lang TEXT, text TEXT NOT NULL, ref TEXT);
CREATE INDEX IF NOT EXISTS ix_sentences_source ON sentences(source);
CREATE TABLE IF NOT EXISTS files(
  path TEXT PRIMARY KEY, size INTEGER, mtime REAL, source TEXT, dataset TEXT, lang TEXT,
  start_id INTEGER, end_id INTEGER, n INTEGER, indexed_at REAL);
"""


def _faiss():
    import faiss
    return faiss


class IndexStore:
    def __init__(self, directory, dim, model_name, kind="hnsw", hnsw_m=32, ef_construction=200,
                 ef_search=128, nlist=4096, pq_m=48, nprobe=16):
        self.dir = Path(directory)
        self.dim, self.model_name, self.kind = dim, model_name, kind
        self.hnsw_m, self.ef_construction, self.ef_search = hnsw_m, ef_construction, ef_search
        self.nlist, self.pq_m, self.nprobe = nlist, pq_m, nprobe
        self.index_path, self.db_path, self.meta_path = (self.dir / "index.faiss", self.dir / "meta.sqlite",
                                                         self.dir / "meta.json")
        self.lock = threading.RLock()
        self.index = None
        self.db = None
        self._stats = {"sentences": 0, "sources": {}, "datasets": {}}

    # ------------------------------------------------------------------ lifecycle
    def open(self):
        faiss = _faiss()
        with self.lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            if self.meta_path.exists():
                meta = json.loads(self.meta_path.read_text())
                if meta.get("model") != self.model_name or meta.get("dim") != self.dim:
                    raise RuntimeError(
                        f"Index in {self.dir} was built with {meta.get('model')} (dim {meta.get('dim')}), "
                        f"but the service uses {self.model_name} (dim {self.dim}). Re-run with --rebuild.")
            self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.executescript(SCHEMA)
            self.index = faiss.read_index(str(self.index_path)) if self.index_path.exists() else None
            if self.index is not None and self.index.d != self.dim:
                raise RuntimeError("FAISS index dimension does not match the embedding model; use --rebuild.")
            self._reconcile()
            self._tune()
            self._refresh_stats()

    def close(self):
        with self.lock:
            if self.db is not None:
                self.db.close()
                self.db = None

    def abort(self):
        """Discard everything since the last commit (used after a failed indexing run)."""
        self.close()
        self.index = None
        self.open()

    def reset(self):
        with self.lock:
            self.db.executescript("DELETE FROM sentences; DELETE FROM files;")
            self.db.commit()
            self.index = None
            for p in (self.index_path, self.meta_path):
                if p.exists():
                    p.unlink()
            self._refresh_stats()

    def _reconcile(self):
        n = self.ntotal
        self.db.execute("DELETE FROM sentences WHERE id >= ?", (n,))
        self.db.execute("DELETE FROM files WHERE end_id > ?", (n,))
        self.db.commit()
        count = self.db.execute("SELECT COUNT(*) FROM sentences").fetchone()[0]
        if count != n:
            raise RuntimeError(f"Metadata has {count} rows but FAISS has {n} vectors. Re-run with --rebuild.")

    def _tune(self):
        if self.index is None:
            return
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = self.ef_search
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = self.nprobe

    # ------------------------------------------------------------------ index construction
    @property
    def ntotal(self):
        return int(self.index.ntotal) if self.index is not None else 0

    @property
    def ready(self):
        return self.ntotal > 0

    @property
    def needs_training(self):
        return self.kind == "ivfpq" and self.index is None

    def _new_index(self, train=None):
        faiss = _faiss()
        d = self.dim
        if self.kind == "flat":
            idx = faiss.IndexFlatIP(d)
        elif self.kind == "hnsw":
            idx = faiss.IndexHNSWFlat(d, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = self.ef_construction
        elif self.kind == "ivfpq":
            if train is None or len(train) < 256:
                raise RuntimeError("IVF-PQ needs a training sample of embeddings (call train()).")
            nlist = max(16, min(self.nlist, len(train) // 40))
            m = self.pq_m
            while d % m:
                m -= 1
            idx = faiss.IndexIVFPQ(faiss.IndexFlatIP(d), d, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
            idx.train(np.ascontiguousarray(train, dtype="float32"))
        else:
            raise ValueError(f"Unknown FAISS_INDEX_TYPE '{self.kind}' (use flat, hnsw or ivfpq)")
        self.index = idx
        self._tune()

    def train(self, sample):
        with self.lock:
            self._new_index(sample)

    # ------------------------------------------------------------------ writing
    def add_batch(self, rows, emb):
        """rows: [(source, dataset, lang, text, ref_json|None)], emb: (n, dim) L2-normalised float32."""
        emb = np.ascontiguousarray(emb, dtype="float32")
        if emb.shape != (len(rows), self.dim):
            raise ValueError(f"expected embeddings of shape {(len(rows), self.dim)}, got {emb.shape}")
        with self.lock:
            if self.index is None:
                self._new_index()
            start = self.ntotal
            self.index.add(emb)
            self.db.executemany(
                "INSERT INTO sentences(id,source,dataset,lang,text,ref) VALUES(?,?,?,?,?,?)",
                [(start + i, *r) for i, r in enumerate(rows)])

    def commit_file(self, cf, lang, start_id, n):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (cf.key, cf.size, cf.mtime, cf.source, cf.dataset, lang, start_id,
                             start_id + n, n, time.time()))
            self.db.commit()
            self.save()
            self._refresh_stats()

    def save(self):
        if self.index is None:
            return
        faiss = _faiss()
        tmp = str(self.index_path) + ".tmp"
        faiss.write_index(self.index, tmp)
        os.replace(tmp, self.index_path)
        self.meta_path.write_text(json.dumps({"model": self.model_name, "dim": self.dim, "kind": self.kind}))

    def get_file(self, key):
        with self.lock:
            r = self.db.execute("SELECT size, mtime, n FROM files WHERE path=?", (key,)).fetchone()
        return {"size": r[0], "mtime": r[1], "n": r[2]} if r else None

    # ------------------------------------------------------------------ reading
    def search(self, emb, k):
        """Top-k per query row -> [[{source, dataset, lang, text, score, ref, id}, ...], ...]."""
        emb = np.ascontiguousarray(emb, dtype="float32")
        with self.lock:
            n = self.ntotal
            if n == 0:
                return [[] for _ in range(len(emb))]
            D, I = self.index.search(emb, min(k, n))
            rows = self._fetch({int(i) for i in I.ravel() if i >= 0})
        out = []
        for drow, irow in zip(D, I):
            hits = []
            for score, i in zip(drow, irow):
                if i < 0 or int(i) not in rows:
                    continue
                src, ds, lang, text, ref = rows[int(i)]
                hits.append({"id": int(i), "source": src, "dataset": ds, "lang": lang, "text": text,
                             "score": float(score), "ref": json.loads(ref) if ref else None})
            out.append(hits)
        return out

    def _fetch(self, ids):
        ids, rows = sorted(ids), {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = "SELECT id,source,dataset,lang,text,ref FROM sentences WHERE id IN (%s)" % ",".join("?" * len(chunk))
            for r in self.db.execute(q, chunk):
                rows[r[0]] = r[1:]
        return rows

    def _refresh_stats(self):
        sources, datasets = {}, {}
        for src, ds, c in self.db.execute("SELECT source, dataset, COUNT(*) FROM sentences GROUP BY source, dataset"):
            sources[src] = sources.get(src, 0) + c
            datasets[ds] = datasets.get(ds, 0) + c
        self._stats = {"sentences": sum(sources.values()), "sources": sources, "datasets": datasets}

    def stats(self):
        return {**self._stats, "index_class": type(self.index).__name__ if self.index is not None else None,
                "vectors": self.ntotal}
