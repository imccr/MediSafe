import os
import logging
import json
import torch


def initialize_experiment(params, file_name):
    params.main_dir = os.path.join(
        os.path.relpath(os.path.dirname(os.path.abspath(file_name))), '..'
    )
    global_exps_dir = os.path.join(params.main_dir, 'experiments')
    os.makedirs(global_exps_dir, exist_ok=True)

    params.exp_dir = os.path.join(global_exps_dir, params.experiment_name)
    os.makedirs(params.exp_dir, exist_ok=True)

    fh = logging.FileHandler(os.path.join(params.exp_dir, 'log_train.txt'))
    logging.getLogger().addHandler(fh)
    logging.info('============ Initialized logger ============')
    logging.info(
        '\t'.join(f'{k}: {v}' for k, v in sorted(vars(params).items()))
    )
    logging.info('============================================')

    with open(os.path.join(params.exp_dir, 'params.json'), 'w') as f:
        json.dump(vars(params), f)


def initialize_model(params, model_class):
    ckpt = os.path.join(params.exp_dir, 'best_graph_classifier.pth')
    if params.load_model and os.path.exists(ckpt):
        logging.info(f'Loading existing model from {ckpt}')
        return torch.load(ckpt).to(params.device)
    logging.info('No existing model found. Initializing new model.')
    return model_class(params).to(params.device)
