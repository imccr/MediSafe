import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn import metrics
from src.utils.graph_utils import collate_dgl, move_batch_to_device_dgl

GLOBAL_SEED = 1


def _init_fn(worker_id):
    import random, os
    seed = GLOBAL_SEED + worker_id
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False


class EvaluatorMulticlass:
    """Evaluator for DrugBank (86-class multiclass prediction)."""

    def __init__(self, params, classifier, data, is_test=False):
        self.params = params
        self.graph_classifier = classifier
        self.data = data
        self.is_test = is_test

    def eval(self):
        scores_all, labels_all = [], []
        loader = DataLoader(
            self.data,
            batch_size=self.params.batch_size,
            shuffle=False,
            num_workers=self.params.num_workers,
            collate_fn=collate_dgl,
            worker_init_fn=_init_fn,
        )
        self.graph_classifier.eval()
        with torch.no_grad():
            for batch in tqdm(loader):
                data, r_labels, _ = move_batch_to_device_dgl(
                    batch, self.params.device, multi_type=1
                )
                score = self.graph_classifier(data)
                labels_all += r_labels.cpu().numpy().flatten().tolist()
                scores_all += torch.argmax(score, dim=1).cpu().flatten().tolist()

        f1_macro = metrics.f1_score(labels_all, scores_all, average='macro')
        f1_micro = metrics.f1_score(labels_all, scores_all, average='micro')
        f1_per_class = metrics.f1_score(labels_all, scores_all, average=None)
        kappa = metrics.cohen_kappa_score(labels_all, scores_all)
        acc = metrics.accuracy_score(labels_all, scores_all)

        return {'auc': f1_macro, 'auc_pr': f1_micro, 'k': kappa, 'acc': acc}, \
               {'f1_per_class': f1_per_class}
