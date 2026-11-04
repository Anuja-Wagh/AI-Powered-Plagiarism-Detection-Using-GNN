"""Lets the test-suite run on machines without faiss (uses a tiny numpy stand-in). With faiss-cpu
installed (as in the Docker image) the real library is used automatically."""
import os
import pickle
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import faiss  # noqa: F401
except ImportError:
    import numpy as np
    shim = types.ModuleType("faiss")
    shim.METRIC_INNER_PRODUCT = 0

    class _Flat:
        def __init__(self, d, *a):
            self.d, self.vecs = d, np.zeros((0, d), dtype="float32")
            self.hnsw = types.SimpleNamespace(efSearch=0, efConstruction=0)

        @property
        def ntotal(self):
            return len(self.vecs)

        def add(self, x):
            self.vecs = np.vstack([self.vecs, x])

        def search(self, q, k):
            s = q @ self.vecs.T
            I = np.argsort(-s, axis=1)[:, :k]
            return np.take_along_axis(s, I, 1), I

    shim.IndexFlatIP = _Flat
    shim.IndexHNSWFlat = _Flat
    shim.write_index = lambda idx, path: pickle.dump(idx, open(path, "wb"))
    shim.read_index = lambda path: pickle.load(open(path, "rb"))
    sys.modules["faiss"] = shim
