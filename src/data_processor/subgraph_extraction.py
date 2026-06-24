import logging
from tqdm import tqdm
import lmdb
import multiprocessing as mp
import numpy as np
import scipy.sparse as ssp
from src.utils.data_utils import process_files_ddi
from src.utils.graph_utils import incidence_matrix, remove_nodes, serialize, _bfs_relational


def generate_subgraph_datasets(params):
    """Pre-compute and store all enclosing subgraphs in an LMDB database."""
    bkg_file = os.path.join(params.main_dir, f'../data/{params.dataset}/{params.bkg_file_name}.txt')
    adj_list, triplets, entity2id, relation2id, id2entity, id2relation, rel = \
        process_files_ddi(params.file_paths, bkg_file)

    files_data = {
        split: {'triplets': triplets[split], 'max_size': params.max_links}
        for split in ('train', 'valid', 'test')
    }
    for split in files_data:
        data = files_data[split]
        if data['max_size'] < len(data['triplets']):
            perm = np.random.permutation(len(data['triplets']))[: data['max_size']]
            data['triplets'] = data['triplets'][perm]

    _links2subgraphs(adj_list, files_data, params)


def _links2subgraphs(adj_list, files_data, params):
    max_n_label = {'value': np.array([0, 0])}
    BYTES_PER_DATUM = (
        _get_average_subgraph_size(
            100, list(files_data.values())[0]['triplets'], adj_list, params
        )
        * 1.5
    )
    links_length = sum(len(v['triplets']) * 2 for v in files_data.values())
    env = lmdb.open(params.db_path, map_size=int(links_length * BYTES_PER_DATUM), max_dbs=6)

    def extraction_helper(links, g_labels, split_env):
        with env.begin(write=True, db=split_env) as txn:
            txn.put('num_graphs'.encode(), len(links).to_bytes(
                int.bit_length(len(links)), byteorder='little'
            ))
        with mp.Pool(
            processes=None, initializer=_init_worker, initargs=(adj_list, params, max_n_label)
        ) as p:
            for str_id, datum in tqdm(
                p.imap(_extract_save_subgraph, zip(range(len(links)), links, g_labels)),
                total=len(links),
            ):
                max_n_label['value'] = np.maximum(
                    np.max(datum['n_labels'], axis=0), max_n_label['value']
                )
                with env.begin(write=True, db=split_env) as txn:
                    txn.put(str_id, serialize(datum))

    for split_name, split in files_data.items():
        logging.info(f'Extracting subgraphs for {split_name}')
        g_labels = np.ones(len(split['triplets']))
        split_env = env.open_db(f'{split_name}_subgraph'.encode())
        extraction_helper(split['triplets'], g_labels, split_env)

    with env.begin(write=True) as txn:
        for i, key in enumerate(['max_n_label_sub', 'max_n_label_obj']):
            val = int(max_n_label['value'][i])
            txn.put(key.encode(), val.to_bytes(int.bit_length(val) or 1, byteorder='little'))


def _get_average_subgraph_size(sample_size, links, adj_list, params):
    total = 0
    for idx in np.random.choice(len(links), sample_size):
        n1, n2, r = links[idx]
        nodes, n_labels, sg_size, enc_ratio, n_pruned = _subgraph_extraction_labeling(
            (n1, n2), r, adj_list, params.hop, params.enclosing_subgraph, params.max_nodes_per_hop
        )
        datum = {'nodes': nodes, 'r_label': r, 'g_label': 0, 'n_labels': n_labels,
                 'subgraph_size': sg_size, 'enc_ratio': enc_ratio, 'num_pruned_nodes': n_pruned}
        total += len(serialize(datum))
    return total / sample_size


def _init_worker(adj_list, params, max_label_value):
    global _adj_list, _params, _max_label_value
    _adj_list, _params, _max_label_value = adj_list, params, max_label_value


def _extract_save_subgraph(args):
    idx, (n1, n2, r_label), g_label = args
    nodes, n_labels, sg_size, enc_ratio, n_pruned = _subgraph_extraction_labeling(
        (n1, n2), r_label, _adj_list, _params.hop,
        _params.enclosing_subgraph, _params.max_nodes_per_hop
    )
    datum = {'nodes': nodes, 'r_label': r_label, 'g_label': g_label, 'n_labels': n_labels,
             'subgraph_size': sg_size, 'enc_ratio': enc_ratio, 'num_pruned_nodes': n_pruned}
    return ('{:08}'.format(idx).encode('ascii'), datum)


def _node_label(subgraph, max_distance=1):
    roots = [0, 1]
    sgs_single_root = [remove_nodes(subgraph, [r]) for r in roots]
    dist_to_roots = [
        np.clip(
            ssp.csgraph.dijkstra(sg, indices=[0], directed=False, unweighted=True, limit=1e6)[:, 1:],
            0, 1e7
        )
        for sg in sgs_single_root
    ]
    dist_to_roots = np.array(list(zip(dist_to_roots[0][0], dist_to_roots[1][0])), dtype=int)
    target_labels = np.array([[0, 1], [1, 0]])
    labels = np.concatenate((target_labels, dist_to_roots)) if dist_to_roots.size else target_labels
    enc_nodes = np.where(np.max(labels, axis=1) <= max_distance)[0]
    return labels, enc_nodes


def _get_neighbor_nodes(roots, adj, hop=1, max_nodes_per_hop=None):
    gen = _bfs_relational(adj, roots, max_nodes_per_hop)
    lvls = []
    for _ in range(hop):
        try:
            lvls.append(next(gen))
        except StopIteration:
            break
    return set().union(*lvls)


def _subgraph_extraction_labeling(ind, rel, A_list, hop=1, enclosing=False,
                                   max_nodes_per_hop=None):
    A_inc = incidence_matrix(A_list)
    A_inc += A_inc.T
    n1, n2 = int(ind[0]), int(ind[1])
    root1_nei = _get_neighbor_nodes({n1}, A_inc, hop, max_nodes_per_hop)
    root2_nei = _get_neighbor_nodes({n2}, A_inc, hop, max_nodes_per_hop)
    inter = root1_nei.intersection(root2_nei)
    union = root1_nei.union(root2_nei)

    if enclosing:
        inter.discard(n1)
        inter.discard(n2)
        subgraph_nodes = [n1, n2] + list(inter)
    else:
        union.discard(n1)
        union.discard(n2)
        subgraph_nodes = [n1, n2] + list(union)

    subgraph = [adj[subgraph_nodes, :][:, subgraph_nodes] for adj in A_list]
    labels, enc_nodes = _node_label(incidence_matrix(subgraph), max_distance=hop)
    pruned_nodes = np.array(subgraph_nodes)[enc_nodes].tolist()
    pruned_labels = labels[enc_nodes]

    sg_size = len(pruned_nodes)
    enc_ratio = len(inter) / (len(union) + 1e-3)
    n_pruned = len(subgraph_nodes) - sg_size
    return pruned_nodes, pruned_labels, sg_size, enc_ratio, n_pruned


import os
