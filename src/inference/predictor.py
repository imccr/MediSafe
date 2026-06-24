"""
DDI Predictor
=============
Loads the trained ClassifierModel and runs inference for a single drug pair
(node_id_1, node_id_2).

The predictor reconstructs the drug-flow subgraph on the fly from the global
combined graph (same procedure used during training).
"""

from __future__ import annotations
import torch
import dgl
import numpy as np
import scipy.sparse as ssp

from src.utils.graph_utils import ssp_multigraph_to_dgl, get_neighbors
from src.utils.data_utils import process_files_ddi


class DDIPredictor:
    """
    Wraps the trained model for single-pair or batch inference.

    Args:
        model_path: Path to best_graph_classifier.pth
        data_dir:   Path to data/drugbank/ directory
        device:     'cpu' or 'cuda'
        hop:        Number of hops for enclosing subgraph (default 2)
        dig_layer:  Number of directed-path layers (default 3)
    """

    def __init__(
        self,
        model_path: str,
        data_dir: str,
        device: str = 'cpu',
        hop: int = 2,
        dig_layer: int = 3,
    ):
        self.device = torch.device(device)
        self.hop = hop
        self.dig_layer = dig_layer

        # Load trained model
        self.model = torch.load(model_path, map_location=self.device)
        self.model.eval()

        # Rebuild the global graph and adjacency list for subgraph extraction
        file_paths = {
            'train': f'{data_dir}/train.txt',
            'valid': f'{data_dir}/valid.txt',
            'test':  f'{data_dir}/test.txt',
        }
        bkg_file = f'{data_dir}/BKG_file.txt'
        adj_list, _, _, _, self.id2entity, self.id2relation, self.num_rels = \
            process_files_ddi(file_paths, bkg_file)

        adj_list.append(ssp.identity(len(self.id2entity)))
        self.adj_list = adj_list
        self.global_graph = ssp_multigraph_to_dgl(adj_list).to(self.device)
        self.num_nodes = self.global_graph.num_nodes()

    @torch.no_grad()
    def predict(self, node1: int, node2: int) -> tuple[int, float]:
        """
        Predict DDI class for a drug pair.

        Returns:
            (class_id, confidence) where confidence is the max softmax probability.
        """
        subgraph = self._extract_subgraph(node1, node2)
        if subgraph is None:
            # No shared neighbourhood — return class 0 with zero confidence
            return 0, 0.0

        subgraph = subgraph.to(self.device)
        logits = self.model(subgraph)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        class_id = int(torch.argmax(probs).item())
        confidence = float(probs[class_id].item())
        return class_id, confidence

    def _extract_subgraph(self, n1: int, n2: int):
        """Extract enclosing subgraph around (n1, n2) using BFS."""
        from src.utils.graph_utils import _bfs_relational
        from src.utils.graph_utils import incidence_matrix, remove_nodes

        A_inc = incidence_matrix(self.adj_list)
        A_inc = A_inc + A_inc.T

        def _get_k_hop(root):
            from src.utils.graph_utils import _get_neighbors
            visited = set()
            current = {root}
            for _ in range(self.hop):
                next_lvl = _get_neighbors(A_inc, current) - visited
                visited |= current
                current = next_lvl
            return visited | {root}

        root1_nei = _get_k_hop(n1)
        root2_nei = _get_k_hop(n2)
        inter = root1_nei & root2_nei
        inter.discard(n1)
        inter.discard(n2)
        subgraph_nodes = [n1, n2] + list(inter)

        if len(subgraph_nodes) < 2:
            return None

        # Build subgraph from global DGL graph
        subgraph = self.global_graph.subgraph(subgraph_nodes)
        subgraph.edata['type'] = self.global_graph.edata['type'][
            self.global_graph.subgraph(subgraph_nodes).edata[dgl.EID]
        ]
        subgraph.ndata['idx'] = torch.LongTensor(subgraph_nodes).to(self.device)

        # Mark head (id=1) and tail (id=2)
        n_ids = torch.zeros(len(subgraph_nodes))
        n_ids[0] = 1  # head = n1
        n_ids[1] = 2  # tail = n2
        subgraph.ndata['id'] = n_ids

        # Remove direct edge between head and tail (as done in training)
        try:
            _, _, edges_btw = subgraph.edge_ids(0, 1, return_uv=True)
            subgraph.remove_edges(edges_btw)
        except Exception:
            pass

        # Extract directed subgraph (drug-flow)
        subgraph = self._extract_r_digraph(subgraph)
        return dgl.batch([subgraph])

    def _extract_r_digraph(self, graph):
        head_nodes = (graph.ndata['id'] == 1).nonzero().squeeze(1)
        tail_nodes = (graph.ndata['id'] == 2).nonzero().squeeze(1)
        total_nodes = torch.cat([head_nodes, tail_nodes])

        raw_layer_edges = {}
        cur_heads = head_nodes
        for i in range(self.dig_layer):
            try:
                cur_heads, edges = get_neighbors(graph, cur_heads)
                raw_layer_edges[i] = edges
            except Exception:
                break

        layer_edges_id = torch.LongTensor([])
        cur_tails = tail_nodes
        for i in reversed(range(len(raw_layer_edges))):
            select = torch.nonzero(
                torch.eq(raw_layer_edges[i][:, 1], cur_tails.unsqueeze(1))
            )
            if select.numel() == 0:
                continue
            l_edge = raw_layer_edges[i][select[:, 1]]
            layer_edges_id = torch.cat([layer_edges_id, l_edge[:, 2]])
            cur_tails = torch.unique(l_edge[:, 0])

        total_edges = torch.unique(layer_edges_id, dim=0, sorted=True)
        if total_edges.numel():
            return dgl.edge_subgraph(graph, total_edges)
        return dgl.node_subgraph(graph, total_nodes)
