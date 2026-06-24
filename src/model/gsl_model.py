import torch
import torch.nn as nn
from collections import OrderedDict
import dgl
from dgl.nn.functional import edge_softmax


class MLP(nn.Module):
    """Multi-layer perceptron used to score connection strength between node pairs."""

    def __init__(self, inp_dim, hidden_dim, num_layers, batch_norm=True, dropout=0.0):
        super(MLP, self).__init__()
        layer_list = OrderedDict()
        in_dim = inp_dim
        for l in range(num_layers):
            if l < num_layers - 1:
                layer_list[f'fc{l}'] = nn.Linear(in_dim, hidden_dim)
                if batch_norm:
                    layer_list[f'norm{l}'] = nn.BatchNorm1d(hidden_dim)
                layer_list[f'relu{l}'] = nn.LeakyReLU()
                if dropout > 0:
                    layer_list[f'drop{l}'] = nn.Dropout(p=dropout)
                in_dim = hidden_dim
            else:
                layer_list['fc_score'] = nn.Linear(in_dim, 1)
        self.network = nn.Sequential(layer_list)

    def forward(self, emb):
        return self.network(emb)


class NodeUpdateModule(nn.Module):
    def __init__(self, emb_dim):
        super(NodeUpdateModule, self).__init__()
        self.linear = nn.Linear(emb_dim, emb_dim)
        self.activation = nn.ReLU()

    def forward(self, node):
        h = self.activation(node.data['h'])
        return {'h': h}


class GraphStructureLearner(nn.Module):
    """
    Estimates a connection-strength score C(u,v,r) for every node pair in the
    drug-flow subgraph using an MLP on the element-wise absolute difference of
    embeddings, concatenated with a learnable relation embedding h_r.

    The learned scores are blended with the original adjacency (parameter alpha)
    and weak edges below threshold gamma are pruned (Stage 4 – Step A).
    """

    def __init__(self, params, rel_emb):
        super().__init__()
        self.lamda = params.lamda
        self.edge_softmax = params.edge_softmax
        self.sparsify = params.sparsify
        self.threshold = params.threshold
        self.func_num = params.func_num
        self.emb_dim = params.emb_dim
        self.rel_emb = rel_emb
        self.gsl_rel_emb_dim = params.gsl_rel_emb_dim

        if self.func_num == 1:
            inp = self.emb_dim + self.gsl_rel_emb_dim if params.gsl_has_edge_emb else self.emb_dim
            self.MLP = MLP(
                inp_dim=inp,
                hidden_dim=params.MLP_hidden_dim,
                num_layers=params.MLP_num_layers,
                batch_norm=True,
                dropout=params.MLP_dropout,
            )
        elif self.func_num == 2:
            self.l1_norm = nn.PairwiseDistance(p=1, keepdim=True)
        elif self.func_num == 3:
            self.l2_norm = nn.PairwiseDistance(p=2, keepdim=True)
        elif self.func_num == 4:
            self.cos = nn.CosineSimilarity(dim=1)

        self.params = params

    def compute_similarity(self, src_h, dst_h, rel_emb, func_num):
        if func_num == 0:
            return torch.ones((src_h.shape[0], 1), device=src_h.device)
        elif func_num == 1:
            diff = torch.exp(-torch.abs(src_h - dst_h))
            inp = torch.cat([diff, rel_emb], dim=1) if self.params.gsl_has_edge_emb else diff
            return self.MLP(inp)
        elif func_num == 2:
            return self.l1_norm(src_h, dst_h)
        elif func_num == 3:
            return self.l2_norm(src_h, dst_h)
        elif func_num == 4:
            return self.cos(src_h, dst_h).unsqueeze(1)

    def forward(self, complete_graph, ori_graph):
        n_feat = complete_graph.ndata['h']
        row, col = complete_graph.all_edges()
        rel_embedding = self.rel_emb(complete_graph.edata['type'])

        weights = self.compute_similarity(n_feat[row], n_feat[col], rel_embedding, self.func_num)
        complete_graph.edges[row, col].data['weight'] = weights

        ori_row, ori_col = ori_graph.all_edges()
        ori_e_weight = torch.ones(
            (ori_graph.number_of_edges(), 1), dtype=torch.float, device=ori_graph.device
        )
        complete_graph.edges[ori_row, ori_col].data['weight'] = (
            (1 - self.lamda) * complete_graph.edges[ori_row, ori_col].data['weight']
            + self.lamda * ori_e_weight
        )

        if self.edge_softmax:
            complete_graph.edata['weight'] = edge_softmax(
                complete_graph, complete_graph.edata['weight']
            )
        if self.sparsify:
            complete_graph.edata['weight'] = torch.where(
                complete_graph.edata['weight'] > self.threshold,
                complete_graph.edata['weight'],
                torch.zeros_like(complete_graph.edata['weight']),
            )

        return complete_graph


class GSLLayer(nn.Module):
    """Single iteration of knowledge subgraph refinement (Stage 4)."""

    def __init__(self, params, rel_emb):
        super().__init__()
        self.emb_dim = params.emb_dim
        self.rel_emb = rel_emb
        self.gsl = GraphStructureLearner(params, rel_emb)
        self.apply_mod = NodeUpdateModule(self.emb_dim)

    def forward(self, complete_graph, ori_graph):
        def msg_func(edges):
            return {'msg': edges.src['h'] * edges.data['weight']}

        def reduce_func(nodes):
            return {'h': torch.sum(nodes.mailbox['msg'], dim=1)}

        complete_graph = self.gsl(complete_graph, ori_graph)
        complete_graph.update_all(msg_func, reduce_func)
        complete_graph.apply_nodes(func=self.apply_mod)
        return complete_graph


class GSLModel(nn.Module):
    """
    Iterative knowledge subgraph refinement model.

    Builds a fully-connected graph over the drug-flow subgraph nodes, then
    runs T iterations of: estimate connection strengths → prune weak edges →
    add similarity edges → refine node embeddings (Stage 4).
    """

    def __init__(self, params):
        super().__init__()
        self.ni_layer = params.num_infer_layers
        self.num_rels = params.num_rels
        self.aug_num_rels = params.aug_num_rels
        self.gsl_rel_emb_dim = params.gsl_rel_emb_dim
        self.rel_emb = nn.Embedding(self.aug_num_rels, self.gsl_rel_emb_dim, sparse=False)
        self.gsl_layers = nn.ModuleList(
            [GSLLayer(params, self.rel_emb) for _ in range(self.ni_layer)]
        )

    def _build_full_connect_graph(self, ori_graph):
        batch_num_nodes = ori_graph.batch_num_nodes()
        block_begin = torch.cat(
            [batch_num_nodes.new_zeros(1), batch_num_nodes.cumsum(dim=0)[:-1]], dim=0
        )
        block_end = batch_num_nodes.cumsum(dim=0)
        dense_adj = torch.zeros(
            (ori_graph.num_nodes(), ori_graph.num_nodes()),
            dtype=torch.float,
            device=ori_graph.device,
        )
        for s, e in zip(block_begin, block_end):
            dense_adj[s:e, s:e] = 1.0
        row, col = torch.nonzero(dense_adj).t().contiguous()

        cg = dgl.graph((row, col)).to(ori_graph.device)
        cg.set_batch_num_nodes(batch_num_nodes)
        cg.set_batch_num_edges(torch.pow(batch_num_nodes, 2))
        for key in ('h', 'repr', 'id', 'idx'):
            cg.ndata[key] = ori_graph.ndata[key]
        cg.edata['type'] = torch.full(
            (cg.number_of_edges(),),
            self.num_rels + 1,
            dtype=ori_graph.edata['type'].dtype,
            device=ori_graph.device,
        )
        ori_row, ori_col = ori_graph.all_edges()
        cg.edges[ori_row, ori_col].data['type'] = ori_graph.edges[ori_row, ori_col].data['type']
        return cg

    def forward(self, g):
        ori_graph = g
        complete_graph = self._build_full_connect_graph(ori_graph)
        for layer in self.gsl_layers:
            complete_graph = layer(complete_graph, ori_graph)
            complete_graph.ndata['repr'] = torch.cat(
                [complete_graph.ndata['repr'], complete_graph.ndata['h'].unsqueeze(1)], dim=1
            )
        return complete_graph
