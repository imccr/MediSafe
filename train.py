"""
MediSafe Nepal — Training Script
==================================
Trains the knowledge-subgraph-enhanced GNN on the DrugBank dataset.
Architecture: GraphSAGE (Stage 2) + Drug-Flow Subgraph (Stage 3) +
              GSL Refinement (Stage 4) + Linear Classifier (Stage 5).

Best hyperparameters for DrugBank (from KnowDDI paper):
    python train.py --dataset drugbank --experiment_name medisafe_drugbank

Usage on Google Colab (GPU):
    !python train.py --gpu 0 --dataset drugbank --experiment_name medisafe_run1
"""

import os
import sys
import argparse
import random
import logging
import numpy as np
import torch
from warnings import simplefilter
from scipy.sparse import SparseEfficiencyWarning

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.manager.trainer import Trainer
from src.manager.evaluator import EvaluatorMulticlass
from src.model.classifier import ClassifierModel
from src.utils.initialization_utils import initialize_experiment, initialize_model
from src.data_processor.datasets import SubgraphDataset
from src.data_processor.subgraph_extraction import generate_subgraph_datasets

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'


def process_dataset(params):
    params.db_path = os.path.join(
        params.main_dir,
        f'../data/{params.dataset}/digraph_hop_{params.hop}_{params.bkg_file_name}',
    )
    if not os.path.isdir(params.db_path):
        generate_subgraph_datasets(params)

    common = dict(
        db_path=params.db_path,
        use_pre_embeddings=False,
        dataset=params.dataset,
        kge_model='',
        dig_layer=params.num_dig_layers,
        bkg_file_name=params.bkg_file_name,
    )

    train_data = SubgraphDataset(
        db_name='train_subgraph',
        raw_data_paths=params.file_paths,
        add_transpose_rels=params.add_transpose_rels,
        **common,
    )
    test_data = SubgraphDataset(
        db_name='test_subgraph',
        ssp_graph=train_data.ssp_graph,
        id2entity=train_data.id2entity,
        id2relation=train_data.id2relation,
        rel=train_data.num_rels,
        global_graph=train_data.global_graph,
        **common,
    )
    valid_data = SubgraphDataset(
        db_name='valid_subgraph',
        ssp_graph=train_data.ssp_graph,
        id2entity=train_data.id2entity,
        id2relation=train_data.id2relation,
        rel=train_data.num_rels,
        global_graph=train_data.global_graph,
        **common,
    )

    params.num_rels = train_data.num_rels
    params.aug_num_rels = train_data.aug_num_rels
    params.num_nodes = 35000
    params.global_graph = train_data.global_graph.to(params.device)
    logging.info(f'Relations: {params.num_rels}, Augmented: {params.aug_num_rels}')
    return train_data, valid_data, test_data


def main(params):
    simplefilter('ignore', UserWarning)
    simplefilter('ignore', SparseEfficiencyWarning)

    params.file_paths = {
        split: os.path.join(
            params.main_dir, f'../data/{params.dataset}/{split}.txt'
        )
        for split in ('train', 'valid', 'test')
    }

    train_data, valid_data, test_data = process_dataset(params)
    classifier = initialize_model(params, ClassifierModel)

    valid_eval = EvaluatorMulticlass(params, classifier, valid_data)
    test_eval = EvaluatorMulticlass(params, classifier, test_data, is_test=True)
    logging.info(str(classifier))

    trainer = Trainer(params, classifier, train_data, valid_eval, test_eval)
    logging.info('Starting training …')
    trainer.train()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description='MediSafe Nepal — Train DDI model')

    # Global
    parser.add_argument('--seed', type=int, default=1111)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--disable_cuda', action='store_true')
    parser.add_argument('--load_model', action='store_true')
    parser.add_argument('--experiment_name', '-e', type=str, default='medisafe_drugbank')

    # Dataset
    parser.add_argument('--dataset', '-d', type=str, default='drugbank')
    parser.add_argument('--bkg_file_name', type=str, default='BKG_file')
    parser.add_argument('--add_transpose_rels', type=bool, default=False)

    # Subgraph extraction
    parser.add_argument('--max_links', type=int, default=250000)
    parser.add_argument('--hop', type=int, default=2)
    parser.add_argument('--max_nodes_per_hop', type=int, default=200)
    parser.add_argument('--enclosing_subgraph', type=bool, default=True)

    # Trainer
    parser.add_argument('--eval_every_iter', type=int, default=526)
    parser.add_argument('--early_stop_epoch', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--lr_decay_rate', type=float, default=0.93)
    parser.add_argument('--weight_decay_rate', type=float, default=1e-5)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--num_workers', type=int, default=4)

    # GraphSAGE
    parser.add_argument('--emb_dim', type=int, default=32)
    parser.add_argument('--num_gcn_layers', type=int, default=2)
    parser.add_argument('--gcn_aggregator_type', type=str, default='mean')
    parser.add_argument('--gcn_dropout', type=float, default=0.2)

    # GSL model
    parser.add_argument('--num_infer_layers', type=int, default=3)
    parser.add_argument('--num_dig_layers', type=int, default=3)
    parser.add_argument('--MLP_hidden_dim', type=int, default=16)
    parser.add_argument('--MLP_num_layers', type=int, default=2)
    parser.add_argument('--MLP_dropout', type=float, default=0.2)
    parser.add_argument('--func_num', type=int, default=1)
    parser.add_argument('--sparsify', type=int, default=1)
    parser.add_argument('--threshold', type=float, default=0.05)
    parser.add_argument('--edge_softmax', type=int, default=1)
    parser.add_argument('--gsl_rel_emb_dim', type=int, default=32)
    parser.add_argument('--lamda', type=float, default=0.7)
    parser.add_argument('--gsl_has_edge_emb', type=int, default=1)

    params = parser.parse_args()

    def set_seed(seed):
        np.random.seed(seed)
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False

    set_seed(params.seed)
    initialize_experiment(params, __file__)

    params.device = (
        torch.device(f'cuda:{params.gpu}')
        if not params.disable_cuda and torch.cuda.is_available()
        else torch.device('cpu')
    )
    logging.info(f'Using device: {params.device}')
    main(params)
