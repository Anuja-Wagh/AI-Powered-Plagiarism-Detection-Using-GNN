"""Train CL-UniDepWord-GNN on parallel sentences (Europarl / OPUS / JRC-Acquis).
Input TSV (no header): lang1<TAB>text1<TAB>lang2<TAB>text2
Objectives: (1) InfoNCE between aligned sentence graphs, (2) adversarial language discriminator
via gradient reversal, (3) RotatE link prediction on dependency/synset edges.
Usage: python train.py pairs.tsv --epochs 3"""
import argparse, os, random
import torch, torch.nn.functional as F
from torch_geometric.data import Data, Batch
from sentence_transformers import SentenceTransformer
from kg import build_graph, ensure_wordnet, N_REL
from gnn import CLUniDepWordGNN

LANGS = ["en", "es", "fr", "ar", "de"]
ap = argparse.ArgumentParser()
ap.add_argument("tsv"); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--out", default="weights/clgnn.pt")
a = ap.parse_args()

ensure_wordnet()
enc = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
model = CLUniDepWordGNN(N_REL, in_dim=enc.get_sentence_embedding_dimension())
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
rows = [l.rstrip("\n").split("\t") for l in open(a.tsv, encoding="utf-8")]
rows = [r for r in rows if len(r) == 4 and r[0] in LANGS and r[2] in LANGS]


def batch_graphs(texts, langs):
    ds = []
    for t, l in zip(texts, langs):
        x, ei, et, _ = build_graph(t, l, enc)
        ds.append(Data(x=x, edge_index=ei, edge_type=et))
    return Batch.from_data_list(ds)


for ep in range(a.epochs):
    random.shuffle(rows)
    for i in range(0, len(rows) - a.batch + 1, a.batch):
        b = rows[i:i + a.batch]
        g1, g2 = batch_graphs([r[1] for r in b], [r[0] for r in b]), batch_graphs([r[3] for r in b], [r[2] for r in b])
        e1 = model.encode_graph(g1.x, g1.edge_index, g1.edge_type, g1.batch)
        e2 = model.encode_graph(g2.x, g2.edge_index, g2.edge_type, g2.batch)
        nce = F.cross_entropy(e1 @ e2.T / 0.05, torch.arange(len(b)))                     # aligned pairs attract
        lang_y = torch.tensor([LANGS.index(r[0]) for r in b] + [LANGS.index(r[2]) for r in b])
        adv = F.cross_entropy(model.lang_logits(torch.cat([e1, e2]), lam=0.5), lang_y)    # fool discriminator
        s, d = g1.edge_index; et = g1.edge_type
        rot = model.rotate.loss(g1.x[s], et, g1.x[d], g1.x[d[torch.randperm(d.size(0))]]) if s.numel() else 0
        loss = nce + 0.3 * adv + 0.2 * rot
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"epoch {ep + 1} loss {float(loss):.4f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(model.state_dict(), a.out)
