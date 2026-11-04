"""Build / update the persistent FAISS index from CORPUS_DIR (incremental, resumable).

  cd microservice
  python -m scripts.build_index                      # index only files that are new
  python -m scripts.build_index --rebuild            # wipe and re-index everything
  python -m scripts.build_index --type ivfpq         # compressed index for 10M+ sentences
  docker compose run --rm gnn python -m scripts.build_index
Then call POST /index/reload on the running service (or restart it)."""
import argparse

import config as C
from index_store import IndexStore
from indexer import index_corpus


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-dir", default=C.CORPUS_DIR)
    ap.add_argument("--index-dir", default=C.INDEX_DIR)
    ap.add_argument("--type", default=C.INDEX_TYPE, choices=["flat", "hnsw", "ivfpq"])
    ap.add_argument("--rebuild", action="store_true", help="discard the existing index first")
    ap.add_argument("--max-per-file", type=int, default=C.MAX_PER_FILE, help="cap sentences per file (0 = all)")
    ap.add_argument("--batch", type=int, default=2000, help="sentences per indexing batch")
    ap.add_argument("--encode-batch", type=int, default=C.ENCODE_BATCH)
    a = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Embedding model {C.EMBED_MODEL} on {device}")
    enc = SentenceTransformer(C.EMBED_MODEL, device=device)

    def embed(texts):
        return enc.encode(texts, normalize_embeddings=True, batch_size=a.encode_batch,
                          show_progress_bar=False).astype("float32")

    store = IndexStore(a.index_dir, enc.get_sentence_embedding_dimension(), C.EMBED_MODEL, a.type, C.HNSW_M,
                       C.HNSW_EF_CONSTRUCTION, C.HNSW_EF_SEARCH, C.IVF_NLIST, C.IVF_PQ_M, C.IVF_NPROBE)
    store.open()
    rep = index_corpus(store, embed, a.corpus_dir, a.batch, a.max_per_file, a.rebuild)
    st = store.stats()
    print(f"\nAdded {rep['sentences_added']:,} sentences | total {st['sentences']:,} | index {st['index_class']}")
    for src, n in sorted(st["sources"].items(), key=lambda kv: -kv[1]):
        print(f"  {src:<20}{n:>12,}")
    store.close()


if __name__ == "__main__":
    main()
