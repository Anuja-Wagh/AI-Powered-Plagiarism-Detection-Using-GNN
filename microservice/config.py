"""Central configuration. Every value can be overridden with an environment variable."""
import os


def _b(name, default="0"):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# --- models -------------------------------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
WEIGHTS = os.getenv("GNN_WEIGHTS", "weights/clgnn.pt")

# --- corpus + FAISS index -----------------------------------------------------------------------
CORPUS_DIR = os.getenv("CORPUS_DIR", "../data/corpus")      # raw sentence files, any depth
INDEX_DIR = os.getenv("INDEX_DIR", "../data/index")         # persisted FAISS index + SQLite metadata
INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "hnsw")          # flat | hnsw | ivfpq
HNSW_M = int(os.getenv("FAISS_HNSW_M", "32"))
HNSW_EF_CONSTRUCTION = int(os.getenv("FAISS_EF_CONSTRUCTION", "200"))
HNSW_EF_SEARCH = int(os.getenv("FAISS_EF_SEARCH", "128"))
IVF_NLIST = int(os.getenv("FAISS_NLIST", "4096"))
IVF_PQ_M = int(os.getenv("FAISS_PQ_M", "48"))               # must divide the embedding dimension
IVF_NPROBE = int(os.getenv("FAISS_NPROBE", "16"))
AUTO_INDEX = _b("AUTO_INDEX", "1")                          # index new corpus files at startup
MAX_PER_FILE = int(os.getenv("MAX_SENTENCES_PER_FILE", "0"))  # 0 = unlimited
ENCODE_BATCH = int(os.getenv("ENCODE_BATCH", "128"))

# --- scoring ------------------------------------------------------------------------------------
THRESH = float(os.getenv("PLAG_THRESHOLD", "0.78"))         # flagged as plagiarism
IDEA = float(os.getenv("IDEA_THRESHOLD", "0.62"))           # flagged as possible idea overlap
GNN_W = float(os.getenv("GNN_WEIGHT", "0.4"))               # only used when trained weights exist
TOP_K = int(os.getenv("TOP_K", "10"))                       # FAISS candidates per sentence
MAX_MATCHES = int(os.getenv("MAX_MATCHES", "3"))            # alternative matches returned
GNN_MAX_PAIRS = int(os.getenv("GNN_MAX_PAIRS", "150"))      # KG+GNN pair budget per document

# --- external academic retrieval (opt-in) -------------------------------------------------------
EXTERNAL_ENABLED = _b("EXTERNAL_RETRIEVAL", "0")
EXTERNAL_SOURCES = [s.strip() for s in os.getenv("EXTERNAL_SOURCES", "crossref,semanticscholar,arxiv").split(",") if s.strip()]
EXTERNAL_PER_SOURCE = int(os.getenv("EXTERNAL_PER_SOURCE", "5"))
EXTERNAL_QUERIES = int(os.getenv("EXTERNAL_QUERIES", "4"))
EXTERNAL_TIMEOUT = float(os.getenv("EXTERNAL_TIMEOUT", "8"))
CROSSREF_MAILTO = os.getenv("CROSSREF_MAILTO", "")          # puts you in CrossRef's "polite" pool
S2_API_KEY = os.getenv("S2_API_KEY", "")                    # optional, raises Semantic Scholar limits

ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")                  # protects /index/reload when set
