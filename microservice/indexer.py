"""Incremental corpus -> FAISS ingestion. Streams every file in batches; files already indexed
(same relative path, size and mtime) are skipped, so re-running only embeds what is new."""
import time

import numpy as np

from corpus_loader import discover, iter_batches


def _guess_lang(cf):
    try:
        from langdetect import detect
        sample = []
        for batch in iter_batches(cf, 50, limit=50):
            sample = [t for t, _ in batch]
            break
        return detect(" ".join(sample)) if sample else "unknown"
    except Exception:
        return "unknown"


def _training_sample(files, embed, size=200_000, per_file=25_000):
    texts = []
    for cf in files:
        for batch in iter_batches(cf, 5000, limit=per_file):
            texts += [t for t, _ in batch]
        if len(texts) >= size:
            break
    if not texts:
        raise RuntimeError("No sentences found to train the IVF-PQ index.")
    return embed(texts[:size])


def index_corpus(store, embed, corpus_dir, batch_size=2000, max_per_file=0, rebuild=False, log=print):
    """embed(list[str]) -> float32 (n, dim) normalised array. Returns a small report dict."""
    if rebuild:
        store.reset()
    files = discover(corpus_dir)
    report = {"indexed": [], "skipped": [], "changed": [], "sentences_added": 0}
    todo = [cf for cf in files if not store.get_file(cf.key)]
    if store.needs_training and todo:
        log("Training IVF-PQ quantiser ...")
        store.train(_training_sample(todo, embed))
    for cf in files:
        rec = store.get_file(cf.key)
        if rec:
            if rec["size"] != cf.size or abs(rec["mtime"] - cf.mtime) > 1e-3:
                report["changed"].append(cf.key)
                log(f"! {cf.key} changed since it was indexed; run with --rebuild to re-index it")
            else:
                report["skipped"].append(cf.key)
            continue
        lang = cf.lang or _guess_lang(cf)
        start, n, t0 = store.ntotal, 0, time.time()
        try:
            for rows in iter_batches(cf, batch_size, limit=max_per_file):
                store.add_batch([(cf.source, cf.dataset, lang, t, ref) for t, ref in rows],
                                embed([t for t, _ in rows]))
                n += len(rows)
                log(f"  {cf.key}: {n:,} sentences ({n / max(time.time() - t0, 1e-6):.0f}/s)")
            store.commit_file(cf, lang, start, n)
        except BaseException:
            store.abort()           # drop the half-written file, back to the last committed state
            raise
        report["indexed"].append({"file": cf.key, "source": cf.source, "dataset": cf.dataset, "lang": lang, "sentences": n})
        report["sentences_added"] += n
        log(f"Indexed {cf.key} [{cf.source}/{cf.dataset}/{lang}]: {n:,} sentences in {time.time() - t0:.0f}s")
    return report
