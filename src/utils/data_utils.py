import numpy as np
from scipy.sparse import csc_matrix


def process_files_ddi(files, bkg_file):
    """
    Load DrugBank train/valid/test triplets and the Hetionet BKG file.
    Returns adjacency list, triplets dict, and entity/relation mappings.
    """
    entity2id = {}
    relation2id = {}
    triplets = {}
    kg_triple = []
    rel = 0

    for file_type, file_path in files.items():
        data = []
        file_data = np.loadtxt(file_path)
        for triplet in file_data:
            h, t, r = int(triplet[0]), int(triplet[1]), int(triplet[2])
            if h not in entity2id:
                entity2id[h] = h
            if t not in entity2id:
                entity2id[t] = t
            if r not in relation2id:
                relation2id[r] = r
                rel += 1
            if r in relation2id:
                data.append([entity2id[h], entity2id[t], relation2id[r]])
        triplets[file_type] = np.array(data)

    triplet_kg = np.loadtxt(bkg_file)
    for h, t, r in triplet_kg:
        h, t, r = int(h), int(t), int(r)
        if h not in entity2id:
            entity2id[h] = h
        if t not in entity2id:
            entity2id[t] = t
        if rel + r not in relation2id:
            relation2id[rel + r] = rel + r
        kg_triple.append([h, t, r])
    kg_triple = np.array(kg_triple)

    id2entity = {v: k for k, v in entity2id.items()}
    id2relation = {v: k for k, v in relation2id.items()}

    adj_list = []
    n = len(entity2id)
    for i in range(rel):
        idx = np.argwhere(triplets['train'][:, 2] == i)
        adj_list.append(
            csc_matrix(
                (np.ones(len(idx), dtype=np.uint8),
                 (triplets['train'][:, 0][idx].squeeze(1),
                  triplets['train'][:, 1][idx].squeeze(1))),
                shape=(n, n),
            )
        )
    for i in range(rel, len(relation2id)):
        idx = np.argwhere(kg_triple[:, 2] == i - rel)
        adj_list.append(
            csc_matrix(
                (np.ones(len(idx), dtype=np.uint8),
                 (kg_triple[:, 0][idx].squeeze(1),
                  kg_triple[:, 1][idx].squeeze(1))),
                shape=(n, n),
            )
        )

    return adj_list, triplets, entity2id, relation2id, id2entity, id2relation, rel
