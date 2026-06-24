import numpy as np
import scipy.sparse as ssp
import torch
import networkx as nx
import dgl
import pickle
import random


def serialize(data):
    return pickle.dumps(tuple(data.values()))


def deserialize(data):
    data_tuple = pickle.loads(data)
    keys = ('nodes', 'r_label', 'g_label', 'n_label')
    return dict(zip(keys, data_tuple))


def remove_nodes(A_incidence, nodes):
    idxs = list(set(range(A_incidence.shape[1])) - set(nodes))
    return A_incidence[idxs, :][:, idxs]


def incidence_matrix(adj_list):
    rows, cols, dats = [], [], []
    dim = adj_list[0].shape
    for adj in adj_list:
        coo = adj.tocoo()
        rows += coo.row.tolist()
        cols += coo.col.tolist()
        dats += coo.data.tolist()
    return ssp.csc_matrix(
        (np.array(dats), (np.array(rows), np.array(cols))), shape=dim
    )


def ssp_multigraph_to_dgl(graph):
    """Convert list of sparse adjacency matrices to a DGL multigraph."""
    g_nx = nx.MultiDiGraph()
    g_nx.add_nodes_from(range(graph[0].shape[0]))
    for rel, adj in enumerate(graph):
        for src, dst in zip(adj.tocoo().row, adj.tocoo().col):
            g_nx.add_edge(src, dst, type=rel)
    g_dgl = dgl.DGLGraph(multigraph=True)
    g_dgl = dgl.from_networkx(g_nx, edge_attrs=['type'])
    g_dgl.ndata['idx'] = torch.LongTensor(np.arange(g_dgl.num_nodes()))
    return g_dgl


def collate_dgl(samples):
    graphs, r_labels, g_labels = map(list, zip(*samples))
    return dgl.batch(graphs), r_labels, g_labels


def move_batch_to_device_dgl(batch, device, multi_type=0):
    g_dgl, r_labels, targets = batch
    targets = torch.LongTensor(targets).to(device)
    if multi_type == 1:
        r_labels = torch.LongTensor(r_labels).to(device)
    elif multi_type == 2:
        r_labels = torch.FloatTensor(r_labels).to(device)
    return g_dgl.to(device), r_labels, targets


def _sp_row_vec_from_idx_list(idx_list, dim):
    shape = (1, dim)
    data = np.ones(len(idx_list))
    row_ind = np.zeros(len(idx_list))
    return ssp.csr_matrix((data, (row_ind, list(idx_list))), shape=shape)


def _get_neighbors(adj, nodes):
    sp_nodes = _sp_row_vec_from_idx_list(list(nodes), adj.shape[1])
    sp_neighbors = sp_nodes.dot(adj)
    return set(ssp.find(sp_neighbors)[1])


def _bfs_relational(adj, roots, max_nodes_per_hop=None):
    visited = set()
    current_lvl = set(roots)
    while current_lvl:
        for v in current_lvl:
            visited.add(v)
        next_lvl = _get_neighbors(adj, current_lvl) - visited
        if max_nodes_per_hop and max_nodes_per_hop < len(next_lvl):
            next_lvl = set(random.sample(next_lvl, max_nodes_per_hop))
        yield next_lvl
        current_lvl = set.union(next_lvl)


def get_neighbors(dgl_graph, nodes):
    src, dst, eid = dgl_graph.out_edges(nodes, form='all')
    sampled_edges = torch.cat(
        [src.unsqueeze(1), dst.unsqueeze(1), eid.unsqueeze(1)], dim=1
    ).to(device=nodes.device)
    new_nodes, _ = torch.unique(sampled_edges[:, 1], dim=0, sorted=True, return_inverse=True)
    return new_nodes, sampled_edges
