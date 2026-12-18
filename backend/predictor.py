"""
predictor.py — run the trained KnowDDI model on any drug pair.

    from predictor import DDIPredictor
    p = DDIPredictor(config.MODEL_PATH)
    probs = p.predict_ids([(head_node_id, tail_node_id), ...])   # (n, 86)

Each pair goes through the same steps training used:
  1. 2-hop enclosing subgraph around the pair (BFS, max 50 nodes per hop)
     — training's subgraph_extraction_labeling(), with the incidence matrix
       built once instead of once per pair (same result, much faster).
  2. training's SubgraphDataset._prepare_subgraphs() (head/tail labels,
     remove the head-tail edge, directed relational digraph, 3 dig layers).
  3. model forward → softmax over the 86 interaction types.

The graph the subgraphs are cut from is the one stored INSIDE the model
(model.global_graph: train DDI edges + BKG edges + self-loops), so the
predictor always matches the model it loads — no data files needed.
"""

import os
import sys
import random

import numpy as np
import scipy.sparse as ssp
import torch

from config import PYTORCH_DIR

sys.path.insert(0, PYTORCH_DIR)

from utils.graph_utils import incidence_matrix, collate_dgl          # noqa: E402
from data_processor.subgraph_extraction import (                     # noqa: E402
    get_neighbor_nodes, node_label)
from data_processor.datasets import SubgraphDataset                  # noqa: E402

HOP = 2                 # must match extraction (--hop 2)
MAX_NODES_PER_HOP = 50  # must match extraction (--max_nodes_per_hop 50)
DIG_LAYERS = 3          # params.num_dig_layers used in training


class DDIPredictor:
    def __init__(self, model_path, seed=0):
        self.model = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model.eval()
        self.model.params.device = torch.device("cpu")
        self.global_graph = self.model.global_graph
        self.num_rels = self.model.n_rel
        self.rng_seed = seed

        # Rebuild the per-relation adjacency list (training's adj_list) from the
        # graph stored in the model. The last edge type is the self-loop
        # identity added after extraction, so it is left out.
        src, dst = (t.numpy() for t in self.global_graph.edges())
        etype = self.global_graph.edata["type"].numpy()
        n = self.global_graph.num_nodes()
        self.A_list = []
        for r in range(int(etype.max())):          # 0 .. last-1
            m = etype == r
            self.A_list.append(ssp.csc_matrix(
                (np.ones(m.sum(), dtype=np.uint8), (src[m], dst[m])), shape=(n, n)))
        A = incidence_matrix(self.A_list)
        self.A_incidence = (A + A.T).tocsr()

        # Reuse training's _prepare_subgraphs / extract_r_digraph unchanged.
        self._ds = SubgraphDataset.__new__(SubgraphDataset)
        self._ds.global_graph = self.global_graph
        self._ds.dig_layer = DIG_LAYERS

        # The GraphSAGE pass over the whole graph does not depend on the
        # input pair, so compute it once and reuse it for every prediction.
        with torch.no_grad():
            self.global_graph.ndata["h"] = self.model.embedding_model(self.global_graph)
        self._h_cached = True

    # ---- step 1: same as subgraph_extraction_labeling(), precomputed incidence
    def _extract(self, head, tail):
        ind = (int(head), int(tail))
        r1 = get_neighbor_nodes({ind[0]}, self.A_incidence, HOP, MAX_NODES_PER_HOP)
        r2 = get_neighbor_nodes({ind[1]}, self.A_incidence, HOP, MAX_NODES_PER_HOP)
        common = r1 & r2                     # enclosing_subgraph=True
        common.discard(ind[0])
        common.discard(ind[1])
        nodes = list(ind) + list(common)
        sub = [adj[nodes, :][:, nodes] for adj in self.A_list]
        labels, keep = node_label(incidence_matrix(sub), max_distance=HOP)
        return np.array(nodes)[keep].tolist(), labels[keep]

    def _graph_for(self, head, tail):
        nodes, n_labels = self._extract(head, tail)
        return self._ds._prepare_subgraphs(nodes, n_labels)

    def predict_ids(self, pairs, batch_size=64):
        """pairs: list of (head_node_id, tail_node_id). Returns (n, 86) probs."""
        out = []
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i:i + batch_size]
                graphs = []
                for h, t in chunk:
                    # Neighbour sampling is random; seeding per pair keeps a pair's
                    # result independent of which other drugs were selected.
                    random.seed(f"{self.rng_seed}-{h}-{t}")
                    graphs.append(self._graph_for(h, t))
                batch, _, _ = collate_dgl([(g, 0, 0) for g in graphs])
                out.append(torch.softmax(self._forward(batch), dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.num_rels))

    def _forward(self, g):
        # Classifier_model.forward(), minus the global GraphSAGE pass that was
        # cached in __init__ (it is identical for every input).
        m = self.model
        g.ndata["h"] = self.global_graph.nodes[g.ndata["idx"]].data["h"]
        g.ndata["repr"] = self.global_graph.nodes[g.ndata["idx"]].data["repr"]
        head_ids = (g.ndata["id"] == 1).nonzero().squeeze(1)
        tail_ids = (g.ndata["id"] == 2).nonzero().squeeze(1)
        complete = m.gsl_model(g)
        hidden = complete.ndata["repr"]
        from dgl import mean_nodes
        pred = torch.cat([
            mean_nodes(complete, "repr").view(-1, m.score_dim),
            hidden[head_ids].view(-1, m.score_dim),
            hidden[tail_ids].view(-1, m.score_dim)], dim=1)
        return m.W_final(pred)
