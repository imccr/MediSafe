import os
import lmdb
import numpy as np
import dgl
import torch
import scipy.sparse as ssp
from torch.utils.data import Dataset
from src.utils.data_utils import process_files_ddi
from src.utils.graph_utils import deserialize, get_neighbors, ssp_multigraph_to_dgl


class SubgraphDataset(Dataset):
    """
    LMDB-backed dataset of pre-computed drug-flow subgraphs.
    Identical logic to KnowDDI; reorganised into src/data_processor/.
    """

    def __init__(
        self,
        db_path,
        db_name,
        raw_data_paths=None,
        add_transpose_rels=None,
        use_pre_embeddings=False,
        dataset='',
        kge_model='',
        ssp_graph=None,
        id2entity=None,
        id2relation=None,
        rel=None,
        global_graph=None,
        dig_layer=4,
        bkg_file_name='',
    ):
        self.main_env = lmdb.open(db_path, readonly=True, max_dbs=3, lock=False)
        self.db = self.main_env.open_db(db_name.encode())
        self.db_path = db_path
        self.db_name = db_name

        bkg_file = f'../data/{dataset}/{bkg_file_name}.txt'

        if ssp_graph is None:
            ssp_graph, triplets, entity2id, relation2id, id2entity, id2relation, rel = \
                process_files_ddi(raw_data_paths, bkg_file)
            self.num_rels = rel
            print(f'Number of relations: {self.num_rels}')

            if add_transpose_rels:
                ssp_graph += [adj.T for adj in ssp_graph]

            ssp_graph.append(ssp.identity(len(id2entity)))
            self.aug_num_rels = len(ssp_graph)
            self.global_graph = ssp_multigraph_to_dgl(ssp_graph)
            self.ssp_graph = ssp_graph
        else:
            self.num_rels = rel
            self.aug_num_rels = len(ssp_graph)
            self.global_graph = global_graph
            self.ssp_graph = ssp_graph

        self.id2entity = id2entity
        self.id2relation = id2relation
        self.num_entity = len(id2entity)
        self.dig_layer = dig_layer

        with self.main_env.begin(db=self.db) as txn:
            self.num_graphs = int.from_bytes(
                txn.get('num_graphs'.encode()), byteorder='little'
            )

    def __len__(self):
        return self.num_graphs

    def __getitem__(self, index):
        with self.main_env.begin(db=self.db) as txn:
            str_id = '{:08}'.format(index).encode('ascii')
            nodes, r_label, g_label, n_labels = deserialize(txn.get(str_id)).values()
            directed_subgraph = self._prepare_subgraphs(nodes, n_labels)
            return directed_subgraph, r_label, g_label

    def _prepare_subgraphs(self, nodes, n_labels):
        subgraph = self.global_graph.subgraph(nodes)
        subgraph.edata['type'] = self.global_graph.edata['type'][
            self.global_graph.subgraph(nodes).edata[dgl.EID]
        ]
        subgraph.ndata['idx'] = torch.LongTensor(np.array(nodes))
        subgraph = self._prepare_features(subgraph, n_labels)
        _, _, edges_btw_roots = subgraph.edge_ids(0, 1, return_uv=True)
        subgraph.remove_edges(edges_btw_roots)
        return self._extract_r_digraph(subgraph)

    def _extract_r_digraph(self, graph):
        head_nodes = (graph.ndata['id'] == 1).nonzero().squeeze(1)
        tail_nodes = (graph.ndata['id'] == 2).nonzero().squeeze(1)
        total_nodes = torch.cat([head_nodes, tail_nodes])

        raw_layer_edges = {}
        cur_heads = head_nodes
        for i in range(self.dig_layer):
            cur_heads, head_edges = get_neighbors(graph, cur_heads)
            raw_layer_edges[i] = head_edges

        layer_edges_id = torch.LongTensor([])
        cur_tails = tail_nodes
        for i in reversed(range(self.dig_layer)):
            select = torch.nonzero(
                torch.eq(raw_layer_edges[i][:, 1], cur_tails.unsqueeze(1))
            )
            l_edge = raw_layer_edges[i][select[:, 1]]
            layer_edges_id = torch.cat([layer_edges_id, l_edge[:, 2]])
            cur_tails = torch.unique(l_edge[:, 0])

        total_edges = torch.unique(layer_edges_id, dim=0, sorted=True)
        if total_edges.numel():
            return dgl.edge_subgraph(graph, total_edges)
        return dgl.node_subgraph(graph, total_nodes)

    def _prepare_features(self, subgraph, n_labels):
        n_nodes = subgraph.number_of_nodes()
        head_id = np.argwhere([l[0] == 0 and l[1] == 1 for l in n_labels])
        tail_id = np.argwhere([l[0] == 1 and l[1] == 0 for l in n_labels])
        n_ids = np.zeros(n_nodes)
        n_ids[head_id] = 1
        n_ids[tail_id] = 2
        subgraph.ndata['id'] = torch.FloatTensor(n_ids)
        return subgraph
