"""Severity prediction (Major / Moderate / Minor) from a separate XGBoost model.

Trained in notebooks/xgboost-ddinter.ipynb on DDInter data. Input is 1,813
features: 7 category + 5 PK + 9 PD (all NaN at inference, as in the reference
notebooks/predict.py) + ChemBERTa(A,B) 768 + TxGNN(A,B) 1,024. Drugs are matched
from the graph to DDInter IDs by name, so unmatched drugs report "Unknown".
"""

import os
import pickle

import numpy as np

import config

LEVELS = ("Major", "Moderate", "Minor", "Unknown")  # sort order, then Unknown fallback
CLASSES = ("Major", "Minor", "Moderate")            # model output order (LabelEncoder, alphabetical)
CHEM_DIM, TXGNN_DIM = 384, 512
N_TABULAR = 7 + 5 + 9
N_FEATURES = N_TABULAR + 2 * CHEM_DIM + 2 * TXGNN_DIM  # 1813


def _load_pickle(name):
    with open(os.path.join(config.SEVERITY_DIR, name), "rb") as f:
        return pickle.load(f)  # trusted, project-generated files only


def _embedding(table, ddinter_id, dim):
    emb = table.get(ddinter_id)
    if emb is None:
        return None
    emb = np.asarray(emb, dtype=np.float32).ravel()
    return emb if emb.shape[0] == dim else None


# Same molecule listed by DDInter under a different name or per-route entry.
# Deliberately excludes look-alikes (cisatracurium, colistimethate, methimazole).
ALIASES = {
    "ipratropium bromide": ["ipratropium"],
    "oxymetazoline": ["oxymetazoline (nasal)", "oxymetazoline (ophthalmic)",
                      "oxymetazoline (topical)"],
    "benzocaine": ["benzocaine (topical)"],
    "benzoyl peroxide": ["benzoyl peroxide (topical)"],
    "silver sulfadiazine": ["silver sulfadiazine (topical)"],
}


class SeverityModel:
    def __init__(self, catalog=None):
        self.loaded = False
        self.catalog = catalog
        try:
            import xgboost as xgb
            self.model = xgb.XGBClassifier()
            self.model.load_model(config.SEVERITY_MODEL)
            self.chem = _load_pickle("chem_dict.pkl")
            self.txgnn = _load_pickle("txgnn_dict.pkl")
            self.names = {k.strip().lower(): ([v] if isinstance(v, str) else v)
                          for k, v in _load_pickle("drugname_to_ids.pkl").items()}
            self.loaded = True
        except (ImportError, OSError) as e:
            print(f"Severity model unavailable, reporting Unknown: {e}")

    def _ids(self, node_id):
        drug = self.catalog.get(node_id) if self.catalog else None
        if not drug:
            return []
        for term in drug["_search"]:  # DrugBank name first, then NLEM name/synonyms
            terms = ALIASES.get(term, [term])
            ids = [i for t in terms for i in self.names.get(t, [])
                   if _embedding(self.chem, i, CHEM_DIM) is not None
                   and _embedding(self.txgnn, i, TXGNN_DIM) is not None]
            if ids:
                return ids
        return []

    def _features(self, a, b):
        return np.concatenate([
            np.full(N_TABULAR, np.nan, dtype=np.float32),
            _embedding(self.chem, a, CHEM_DIM), _embedding(self.chem, b, CHEM_DIM),
            _embedding(self.txgnn, a, TXGNN_DIM), _embedding(self.txgnn, b, TXGNN_DIM),
        ])

    def predict(self, rel_id, head, tail):
        """Returns (level, probability or None). rel_id is unused: severity is pair-level."""
        if not self.loaded:
            return "Unknown", None
        ids_a, ids_b = self._ids(head), self._ids(tail)
        if not ids_a or not ids_b:
            return "Unknown", None
        # Both orderings of every DDInter ID pair, averaged so input order doesn't matter.
        X = np.stack([self._features(x, y) for a in ids_a for b in ids_b
                      for x, y in ((a, b), (b, a))])
        assert X.shape[1] == N_FEATURES
        proba = self.model.predict_proba(X).mean(axis=0)
        top = int(np.argmax(proba))
        return CLASSES[top], float(proba[top])
