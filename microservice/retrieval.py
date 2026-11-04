"""In-memory brute-force index (user uploads + external abstracts are small) and hit merging."""
import numpy as np


class MemoryIndex:
    def __init__(self, dim):
        self.items, self.emb = [], np.zeros((0, dim), dtype="float32")

    def __len__(self):
        return len(self.items)

    def add(self, items, emb):
        if items:
            self.items += items
            self.emb = np.vstack([self.emb, emb])

    def search(self, q, k):
        if not self.items:
            return [[] for _ in range(len(q))]
        sims = q @ self.emb.T
        k = min(k, len(self.items))
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        out = []
        for i, row in enumerate(top):
            row = row[np.argsort(-sims[i, row])]
            out.append([{**self.items[j], "score": float(sims[i, j])} for j in row])
        return out


def merge_hits(*lists, k=10):
    """Merge candidate lists for one sentence: best score first, duplicates collapsed."""
    seen, merged = set(), []
    for hit in sorted((h for lst in lists for h in lst), key=lambda h: -h["score"]):
        key = (hit["source"], hit["text"].lower())
        if key not in seen:
            seen.add(key)
            merged.append(hit)
    return merged[:k]
