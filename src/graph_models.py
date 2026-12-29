#!/usr/bin/env python3
"""
Graph Representation Models for KG2026 G0-G4 Ablation:
  - G2: RelationalGCN (classic R-GCN baseline referenced in PDF 2)
  - G3: VanillaGraphTransformer (standard GT without KPGT distance/path/conflict biases)
  - G4: KPGTMedicalTripletTransformer (pure-PyTorch adaptation of repos/KPGT/src/model/light.py)
"""

from __future__ import annotations

import math
import random
import re
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEV_MAP = {"none": 0.0, "borderline": 0.25, "mild": 0.4, "moderate": 0.7, "severe": 1.0}


def _tok_jacc(a: str, b: str) -> float:
    sa, sb = set(re.findall(r"[a-z0-9]+", (a or "").lower())), set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def build_assertion_graph_tensors(
    ref_asserts: List[dict],
    cand_asserts: List[dict],
    randomize_edges: bool = False,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Converts serialized ref + cand assertions into PyTorch graph tensors:
      x:        (N, 12) node feature matrix
      dist_mat: (N, N)  shortest-path distance matrix clipped to [0, 8]
      rel_mat:  (N, N)  relation type matrix {0:none/self, 1:intra_link, 2:cross_concept, 3:cross_anat}
      attr_mat: (N, N, 5) pairwise attribute conflict tensor [pol, lat, temp, unc, sev]
      adj_mask: (N, N)  bool mask of connected pairs (plus self-loops)
    """
    nodes = []
    for a in ref_asserts:
        nodes.append((0, a))
    for a in cand_asserts:
        nodes.append((1, a))

    if not nodes:
        return {
            "x": torch.zeros((1, 12), dtype=torch.float32),
            "dist_mat": torch.zeros((1, 1), dtype=torch.long),
            "rel_mat": torch.zeros((1, 1), dtype=torch.long),
            "attr_mat": torch.zeros((1, 1, 5), dtype=torch.float32),
            "adj_mask": torch.ones((1, 1), dtype=torch.bool),
            "comp_mask": torch.ones((1, 1), dtype=torch.bool),
        }

    N = len(nodes)
    x = np.zeros((N, 12), dtype=np.float32)
    rel_mat = np.zeros((N, N), dtype=np.int64)
    attr_mat = np.zeros((N, N, 5), dtype=np.float32)
    G = nx.Graph()
    G.add_nodes_from(range(N))

    edges_raw = []
    for i in range(N):
        G.add_edge(i, i)
        si, ai = nodes[i]
        for j in range(i + 1, N):
            sj, aj = nodes[j]
            same_side = (si == sj)
            c_sim = 1.0 if ai["concept"] == aj["concept"] else _tok_jacc(ai["concept"], aj["concept"])
            shared_anat = (
                ai["anatomy"] != "unspecified"
                and aj["anatomy"] != "unspecified"
                and (ai["anatomy"] == aj["anatomy"] or _tok_jacc(ai["anatomy"], aj["anatomy"]) > 0.35)
            )
            if c_sim >= 0.45 or shared_anat:
                rel = 1 if same_side else (2 if c_sim >= 0.45 else 3)
                both_abs = (ai["polarity"] == "absent" and aj["polarity"] == "absent")
                diff = np.array([
                    float(ai["polarity"] != aj["polarity"]),
                    0.0 if both_abs else float(ai["laterality"] != aj["laterality"] and (ai["laterality"] != "none" or aj["laterality"] != "none")),
                    float(ai["temporal"] != aj["temporal"]),
                    float(ai["uncertainty"] != aj["uncertainty"]),
                    0.0 if both_abs else float(ai["severity"] != aj["severity"] and ai["severity"] != "none" and aj["severity"] != "none"),
                ], dtype=np.float32)
                edges_raw.append((i, j, rel, diff))

    if randomize_edges and len(edges_raw) > 1 and N > 2:
        rng = random.Random(seed + N)
        new_edges = []
        for _, _, rel, diff in edges_raw:
            u = rng.randrange(0, N)
            v = rng.randrange(0, N)
            if u == v:
                v = (u + 1) % N
            new_edges.append((u, v, rel, diff))
        edges_raw = new_edges

    deg = np.ones(N, dtype=np.float32)
    for u, v, rel, diff in edges_raw:
        G.add_edge(u, v)
        rel_mat[u, v] = rel_mat[v, u] = rel
        attr_mat[u, v] = attr_mat[v, u] = diff
        deg[u] += 1.0
        deg[v] += 1.0

    for i, (side, a) in enumerate(nodes):
        x[i] = [
            float(side),
            float(a["polarity"] == "present"),
            float(a["polarity"] == "absent"),
            float(a["polarity"] == "uncertain"),
            float(a["uncertainty"]),
            float(a["laterality"] == "left"),
            float(a["laterality"] == "right"),
            float(a["laterality"] == "bilateral"),
            SEV_MAP.get(a.get("severity", "none"), 0.0),
            float(a.get("temporal", "current") != "current"),
            float(a["anatomy"] != "unspecified"),
            min(1.0, deg[i] / max(1.0, float(N))),
        ]

    dist_mat = np.full((N, N), 8, dtype=np.int64)
    for src, lengths in nx.all_pairs_shortest_path_length(G):
        for dst, d in lengths.items():
            dist_mat[src, dst] = min(d, 8)
    adj_mask = (rel_mat > 0) | np.eye(N, dtype=bool)
    # For Graph Transformer / KPGT allow full connected-component attention (dist < 8)
    comp_mask = dist_mat < 8

    return {
        "x": torch.tensor(x, dtype=torch.float32),
        "dist_mat": torch.tensor(dist_mat, dtype=torch.long),
        "rel_mat": torch.tensor(rel_mat, dtype=torch.long),
        "attr_mat": torch.tensor(attr_mat, dtype=torch.float32),
        "adj_mask": torch.tensor(adj_mask, dtype=torch.bool),
        "comp_mask": torch.tensor(comp_mask, dtype=torch.bool),
    }


class RelationalGCNLayer(nn.Module):
    """Classic 1-hop Relational GCN layer (Schlichtkrull et al., 2018)."""
    def __init__(self, d_in: int, d_out: int, n_rels: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_rels = n_rels
        self.self_lin = nn.Linear(d_in, d_out)
        self.rel_lins = nn.ModuleList([nn.Linear(d_in, d_out, bias=False) for _ in range(n_rels)])
        self.norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, rel_mat: torch.Tensor) -> torch.Tensor:
        out = self.self_lin(x)
        for r in range(1, self.n_rels):
            mask = (rel_mat == r).float()
            deg = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            agg = (mask / deg) @ x
            out = out + self.rel_lins[r](agg)
        return self.drop(F.gelu(self.norm(out)))


class RelationalGCNEncoder(nn.Module):
    """G2: 2-layer Relational GCN baseline."""
    def __init__(self, d_in: int = 12, d_hidden: int = 64, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.layers = nn.ModuleList([RelationalGCNLayer(d_hidden, d_hidden, n_rels=4, dropout=dropout) for _ in range(n_layers)])
        self.out_dim = d_hidden * 2

    def forward(self, g: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = F.gelu(self.in_proj(g["x"]))
        for lyr in self.layers:
            h = h + lyr(h, g["rel_mat"])
        return torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1)


class _KPGTMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, d_hidden: int):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.out_proj = nn.Linear(d_hidden, d_out)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.act(self.in_proj(x)))


class _KPGTResidual(nn.Module):
    def __init__(self, d_feats: int, feat_drop: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_feats)
        self.in_proj = nn.Linear(d_feats, d_feats)
        self.ffn = _KPGTMLP(d_feats, d_feats, d_feats * 4)
        self.drop = nn.Dropout(feat_drop)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.in_proj(y))
        return x + self.drop(self.ffn(self.norm(x)))


class MedicalTripletTransformerLayer(nn.Module):
    """
    Faithful pure-PyTorch adaptation of KPGT's TripletTransformer (repos/KPGT/src/model/light.py).
    When use_kpgt_bias=False, reduces cleanly to G3 (Vanilla Graph Transformer).
    When use_kpgt_bias=True, includes KPGT's dist_attn + path_attn + medical attr_conflict_bias (G4).
    """
    def __init__(self, d_feats: int = 64, n_heads: int = 4, use_kpgt_bias: bool = True, feat_drop: float = 0.1, attn_drop: float = 0.1):
        super().__init__()
        self.d_feats = d_feats
        self.n_heads = n_heads
        self.d_head = d_feats // n_heads
        self.scale = d_feats ** (-0.5)
        self.use_kpgt_bias = use_kpgt_bias
        self.attention_norm = nn.LayerNorm(d_feats)
        self.qkv = nn.Linear(d_feats, d_feats * 3)
        if use_kpgt_bias:
            self.dist_emb = nn.Embedding(9, n_heads)
            self.path_emb = nn.Embedding(4, n_heads)
            self.attr_bias = nn.Linear(5, n_heads)
        self.attn_drop = nn.Dropout(attn_drop)
        self.node_out_layer = _KPGTResidual(d_feats, feat_drop)

    def forward(self, x: torch.Tensor, g: Dict[str, torch.Tensor]) -> torch.Tensor:
        N = x.size(0)
        h = self.attention_norm(x)
        qkv = self.qkv(h).view(N, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, 0] * self.scale, qkv[:, 1], qkv[:, 2]
        logits = torch.einsum("ihd,jhd->ijh", q, k)
        if self.use_kpgt_bias:
            b_dist = self.dist_emb(g["dist_mat"].clamp(0, 8))
            b_path = self.path_emb(g["rel_mat"].clamp(0, 3))
            b_attr = self.attr_bias(g["attr_mat"])
            logits = logits + b_dist + b_path + b_attr
        mask = g["comp_mask"].unsqueeze(-1)
        logits = logits.masked_fill(~mask, -1e9)
        attn = self.attn_drop(F.softmax(logits, dim=1))
        agg = torch.einsum("ijh,jhd->ihd", attn, v).reshape(N, self.d_feats)
        return self.node_out_layer(x, agg)


class KPGTMedicalGraphEncoder(nn.Module):
    """G3 (use_kpgt_bias=False) and G4 (use_kpgt_bias=True): 2-layer Graph / KPGT TripletTransformer."""
    def __init__(self, d_in: int = 12, d_feats: int = 64, n_heads: int = 4, n_layers: int = 2, use_kpgt_bias: bool = True, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_feats)
        self.layers = nn.ModuleList([
            MedicalTripletTransformerLayer(d_feats, n_heads, use_kpgt_bias=use_kpgt_bias, feat_drop=dropout, attn_drop=dropout)
            for _ in range(n_layers)
        ])
        self.out_dim = d_feats * 2

    def forward(self, g: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = F.gelu(self.in_proj(g["x"]))
        for lyr in self.layers:
            h = lyr(h, g)
        return torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1)
