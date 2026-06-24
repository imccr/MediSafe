import os
import time
import random
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from sklearn import metrics
from src.utils.graph_utils import collate_dgl, move_batch_to_device_dgl

GLOBAL_SEED = 1
GLOBAL_WORKER_ID = None


def _worker_init_fn(worker_id):
    global GLOBAL_WORKER_ID
    GLOBAL_WORKER_ID = worker_id
    seed = GLOBAL_SEED + worker_id
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False


class Trainer:
    def __init__(self, params, model, train_data, valid_evaluator, test_evaluator):
        self.params = params
        self.graph_classifier = model
        self.train_data = train_data
        self.valid_evaluator = valid_evaluator
        self.test_evaluator = test_evaluator
        self.updates_counter = 0
        self.early_stop = 0

        n_params = sum(p.numel() for p in model.parameters())
        logging.info(f'Total parameters: {n_params}')

        self.optimizer = Adam(model.parameters(), lr=params.lr, weight_decay=params.weight_decay_rate)
        self.scheduler = ExponentialLR(self.optimizer, params.lr_decay_rate)
        self.criterion = nn.CrossEntropyLoss()
        self._reset()

    def _reset(self):
        self.best_metric = 0.0
        self.not_improved_count = 1

    def train_batch(self):
        total_loss = 0
        all_labels, all_scores = [], []
        loader = DataLoader(
            self.train_data,
            batch_size=self.params.batch_size,
            shuffle=True,
            num_workers=self.params.num_workers,
            collate_fn=collate_dgl,
            worker_init_fn=_worker_init_fn,
        )
        self.graph_classifier.train()
        for b_idx, batch in tqdm(enumerate(loader), total=len(loader)):
            subgraph_data, relation_labels, _ = move_batch_to_device_dgl(
                batch, self.params.device, multi_type=1
            )
            self.optimizer.zero_grad()
            scores = self.graph_classifier(subgraph_data)
            loss = self.criterion(scores, relation_labels)
            loss.backward()
            clip_grad_norm_(self.graph_classifier.parameters(), max_norm=10)
            self.optimizer.step()
            self.updates_counter += 1

            with torch.no_grad():
                total_loss += loss.item()
                all_labels += relation_labels.cpu().numpy().flatten().tolist()
                all_scores += torch.argmax(scores, dim=1).cpu().flatten().tolist()

            if self.updates_counter % self.params.eval_every_iter == 0:
                result, _ = self.valid_evaluator.eval()
                test_result, save_test = self.test_evaluator.eval()
                logging.info(f'Val: {result} | Test: {test_result}')

                if result['auc'] >= self.best_metric:
                    self._save()
                    self.best_metric = result['auc']
                    self.not_improved_count = 1
                else:
                    self.not_improved_count += 1
                    if self.not_improved_count >= self.params.early_stop_epoch:
                        self.early_stop = 1
                        break
                self.scheduler.step()

        f1_macro = metrics.f1_score(all_labels, all_scores, average='macro')
        f1_micro = metrics.f1_score(all_labels, all_scores, average='micro')
        return total_loss / max(b_idx, 1), f1_macro, f1_micro

    def _save(self):
        path = os.path.join(self.params.exp_dir, 'best_graph_classifier.pth')
        torch.save(self.graph_classifier, path)
        logging.info(f'Model saved to {path}')

    def train(self):
        self._reset()
        for epoch in range(1, self.params.num_epochs + 1):
            t0 = time.time()
            loss, f1_macro, f1_micro = self.train_batch()
            logging.info(
                f'Epoch {epoch} | loss={loss:.4f} | f1_macro={f1_macro:.4f} '
                f'| f1_micro={f1_micro:.4f} | best_val_auc={self.best_metric:.4f} '
                f'| time={time.time()-t0:.1f}s'
            )
