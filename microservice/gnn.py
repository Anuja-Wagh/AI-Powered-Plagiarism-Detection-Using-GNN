"""CL-UniDepWord-GNN: RotatE relation rotation -> GCN -> GAT, with an adversarial language
discriminator (gradient reversal) so graph embeddings become language-invariant."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool


class RotatE(nn.Module):
    """Each relation is a rotation (phase vector) in complex space: t ~ h o r."""
    def __init__(self, n_rel, dim, gamma=6.0):
        super().__init__()
        self.phase = nn.Embedding(n_rel, dim // 2)
        nn.init.uniform_(self.phase.weight, -math.pi, math.pi)
        self.gamma = gamma

    def rotate(self, x, rel):
        re, im = x.chunk(2, dim=-1)
        ph = self.phase(rel)
        c, s = torch.cos(ph), torch.sin(ph)
        return torch.cat([re * c - im * s, re * s + im * c], dim=-1)

    def score(self, h, rel, t):
        return self.gamma - torch.norm(self.rotate(h, rel) - t, dim=-1)

    def loss(self, h, rel, t, t_neg):
        return -(F.logsigmoid(self.score(h, rel, t)).mean() + F.logsigmoid(-self.score(h, rel, t_neg)).mean())


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class CLUniDepWordGNN(nn.Module):
    def __init__(self, n_rel, in_dim=384, hid=256, n_lang=5):
        super().__init__()
        self.rotate = RotatE(n_rel, in_dim)
        self.proj = nn.Linear(in_dim, hid)
        self.gcn = GCNConv(hid, hid)
        self.gat = GATConv(hid, hid // 4, heads=4)
        self.disc = nn.Sequential(nn.Linear(hid, 128), nn.ReLU(), nn.Linear(128, n_lang))

    def encode_graph(self, x, edge_index, edge_type, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long)
        if edge_index.size(1):
            src, dst = edge_index
            msg = self.rotate.rotate(x[src], edge_type)                       # RotatE messages
            agg = torch.zeros_like(x).index_add_(0, dst, msg)
            deg = torch.zeros(x.size(0)).index_add_(0, dst, torch.ones(dst.size(0))).clamp(min=1).unsqueeze(-1)
            x = x + agg / deg
        h = F.relu(self.gcn(self.proj(x), edge_index))                          # GCN node embeddings
        h = self.gat(h, edge_index)                                              # GAT contextual refinement
        return F.normalize(global_mean_pool(h, batch), dim=-1)

    def lang_logits(self, g, lam=1.0):
        return self.disc(GradReverse.apply(g, lam))
