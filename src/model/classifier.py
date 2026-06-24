import torch
import torch.nn as nn
from dgl import mean_nodes
from .graphsage import GraphSAGE
from .gsl_model import GSLModel


class ClassifierModel(nn.Module):
    """
    Full MediSafe Nepal prediction model (Stage 2–5).

    Pipeline:
      1. GraphSAGE runs on the global combined network to produce generic
         node embeddings.
      2. Each subgraph (drug-flow subgraph for one pair) fetches its node
         embeddings from the global graph.
      3. GSLModel iteratively refines the subgraph structure.
      4. Head, tail and mean subgraph embeddings are concatenated and passed
         through a linear classifier over 86 DDI types.

    Output logits shape: (batch_size, num_rels)
    """

    def __init__(self, params):
        super().__init__()
        self.global_graph = params.global_graph
        self.n_rel = params.num_rels
        self.emb_dim = params.emb_dim

        # score_dim = (pre_embed + GCN layers + GSL layers) * emb_dim
        self.score_dim = (
            1 + params.num_gcn_layers + params.num_infer_layers
        ) * self.emb_dim

        self.embedding_model = GraphSAGE(params)
        self.gsl_model = GSLModel(params)
        # 3 * score_dim: mean subgraph + head + tail embeddings
        self.W_final = nn.Linear(3 * self.score_dim, self.n_rel)

    def forward(self, sub_graphs):
        g = sub_graphs
        # Stage 2: compute generic embeddings on the global graph
        self.global_graph.ndata['h'] = self.embedding_model(self.global_graph)

        # Pull embeddings for subgraph nodes from global graph
        g.ndata['h'] = self.global_graph.nodes[g.ndata['idx']].data['h']
        g.ndata['repr'] = self.global_graph.nodes[g.ndata['idx']].data['repr']

        head_ids = (g.ndata['id'] == 1).nonzero().squeeze(1)
        tail_ids = (g.ndata['id'] == 2).nonzero().squeeze(1)

        # Stages 3–4: drug-flow subgraph + knowledge subgraph refinement
        complete_graph = self.gsl_model(g)

        # Stage 5: prediction
        gsl_hidden = complete_graph.ndata['repr']
        head_hidden = gsl_hidden[head_ids].view(-1, self.score_dim)
        tail_hidden = gsl_hidden[tail_ids].view(-1, self.score_dim)
        g_out = mean_nodes(complete_graph, 'repr').view(-1, self.score_dim)

        pred = torch.cat([g_out, head_hidden, tail_hidden], dim=1)
        return self.W_final(pred)
