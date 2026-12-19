"""Severity prediction (Major / Moderate / Minor) from a separate XGBoost model.

Trained in notebooks/xgboost-ddinter.ipynb on DDInter data. Input is 1,813
features: 7 category + 5 PK + 9 PD (all NaN at inference, as in the reference
notebooks/predict.py) + ChemBERTa(A,B) 768 + TxGNN(A,B) 1,024. Drugs are
preserved through existing DDInter-ID mappings first, then resolved from
normalized names to the newer embedding tables. TxGNN is required; missing
ChemBERTa vectors are represented as NaN.
"""

import os
import pickle
import re
import unicodedata
from collections import defaultdict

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


def _embedding(table, key, dim):
    emb = table.get(key)
    if emb is None:
        return None
    emb = np.asarray(emb, dtype=np.float32).ravel()
    return emb if emb.shape[0] == dim else None


# Same molecule listed by DDInter under a different name or per-route entry.
# Deliberately excludes look-alikes (cisatracurium, colistimethate, methimazole).
ALIASES = {
    "ipratropium bromide": ["ipratropium"],
}
LEGACY_ALIASES = {
    **ALIASES,
    "oxymetazoline": ["oxymetazoline (nasal)", "oxymetazoline (ophthalmic)",
                      "oxymetazoline (topical)"],
    "benzocaine": ["benzocaine (topical)"],
    "benzoyl peroxide": ["benzoyl peroxide (topical)"],
    "silver sulfadiazine": ["silver sulfadiazine (topical)"],
}

_GREEK = str.maketrans({
    "α": " alpha ", "β": " beta ", "γ": " gamma ", "δ": " delta ",
    "κ": " kappa ", "λ": " lambda ", "μ": " mu ", "ω": " omega ",
})
_ROUTE_SUFFIX = re.compile(
    r"\s*\((?:topical|ophthalmic|nasal|otic|oral|inhaled|intravenous|"
    r"intramuscular|rectal|vaginal)(?:\s+(?:solution|suspension|spray))?\)\s*$",
    re.IGNORECASE,
)


def _normalize_name(name):
    """Normalize spelling and punctuation without collapsing salt/formulation names."""
    name = name.translate(_GREEK)
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = name.casefold()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name).split())


def _name_keys(name):
    """Return exact normalized name plus a base key for known terminal route tags."""
    keys = [_normalize_name(name)]
    base = _ROUTE_SUFFIX.sub("", name).strip()
    if base != name.strip():
        keys.append(_normalize_name(base))
    return list(dict.fromkeys(key for key in keys if key))


def _build_name_index(names):
    """Index embedding names by conservative normalized forms."""
    index = defaultdict(list)
    for name in names:
        for key_index, key in enumerate(_name_keys(name)):
            entry = (name, key_index > 0)
            if entry not in index[key]:
                index[key].append(entry)
    return dict(index)


class SeverityModel:
    def __init__(self, catalog=None):
        self.loaded = False
        self.catalog = catalog
        try:
            import xgboost as xgb
            self.model = xgb.XGBClassifier()
            self.model.load_model(config.SEVERITY_MODEL)
            self.chem = _load_pickle("chem_name_embeddings.pkl")
            self.txgnn = _load_pickle("txgnn_name_embeddings.pkl")
            self.legacy_chem = _load_pickle("chem_dict.pkl")
            self.legacy_txgnn = _load_pickle("txgnn_dict.pkl")
            self.legacy_names = {
                k.strip().casefold(): ([v] if isinstance(v, str) else v)
                for k, v in _load_pickle("drugname_to_ids.pkl").items()
            }
            self.name_index = _build_name_index(
                name for name in self.txgnn
                if _embedding(self.txgnn, name, TXGNN_DIM) is not None
            )
            self.loaded = True
        except (ImportError, OSError) as e:
            print(f"Severity model unavailable, reporting Unknown: {e}")

    def _legacy_ids(self, node_id):
        drug = self.catalog.get(node_id) if self.catalog else None
        if not drug or not hasattr(self, "legacy_names"):
            return []
        for term in drug["_search"]:
            ids = []
            for candidate in LEGACY_ALIASES.get(term, [term]):
                for ddinter_id in self.legacy_names.get(candidate, []):
                    chem = _embedding(self.legacy_chem, ddinter_id, CHEM_DIM)
                    txgnn = _embedding(self.legacy_txgnn, ddinter_id, TXGNN_DIM)
                    if chem is not None and txgnn is not None and ddinter_id not in ids:
                        ids.append(ddinter_id)
            if ids:
                return ids
        return []

    def _matched_names(self, node_id):
        drug = self.catalog.get(node_id) if self.catalog else None
        if not drug:
            return [], None, None, None
        for term in drug["_search"]:  # DrugBank name first, then NLEM name/synonyms
            terms = [term, *ALIASES.get(term, [])]
            for candidate_term in terms:
                for key_index, key in enumerate(_name_keys(candidate_term)):
                    candidates = self.name_index.get(key, [])
                    names = list(dict.fromkeys(name for name, _ in candidates))
                    if names:
                        if candidate_term != term:
                            method, matched_by, review_status = (
                                "curated_alias", "curated_alias", "manually_reviewed")
                        elif key_index or any(route_variant for _, route_variant in candidates):
                            method, review_status = "route_variant", "rule_based"
                        else:
                            method, review_status = "normalized_name", "rule_based"
                        if candidate_term == term:
                            if term == drug["name"].casefold():
                                matched_by = "drugbank_name"
                            elif drug["nlem_name"] and term == drug["nlem_name"].casefold():
                                matched_by = "nlem_name"
                            else:
                                matched_by = "drugbank_synonym"
                        return names, matched_by, method, review_status
        return [], None, None, None

    def mapping_for(self, node_id):
        legacy_ids = self._legacy_ids(node_id)
        if legacy_ids:
            return {
                "status": "matched",
                "ddinter_ids": legacy_ids,
                "embedding_names": [],
                "matched_by": "legacy_name_bridge",
                "match_method": "preserved_ddinter_id",
                "review_status": "preserved",
                "chemberta_available": True,
                "severity_method": "chembert_txgnn",
            }
        names, matched_by, method, review_status = self._matched_names(node_id)
        if names:
            chem_available = all(
                _embedding(self.chem, name, CHEM_DIM) is not None for name in names
            )
            return {
                "status": "matched",
                "ddinter_ids": [],
                "embedding_names": names,
                "matched_by": matched_by,
                "match_method": method,
                "review_status": review_status,
                "chemberta_available": chem_available,
                "severity_method": (
                    "chembert_txgnn" if chem_available else "txgnn_only"
                ),
            }
        drug = self.catalog.get(node_id) if self.catalog else None
        return {
            "status": "no_graph_drug" if not drug else "no_txgnn_embedding",
            "ddinter_ids": [],
            "embedding_names": [],
            "matched_by": None,
            "match_method": None,
            "review_status": None,
            "chemberta_available": False,
            "severity_method": "unknown",
        }

    def _vectors_for(self, node_id):
        legacy_ids = self._legacy_ids(node_id)
        if legacy_ids:
            return [
                (
                    _embedding(self.legacy_chem, ddinter_id, CHEM_DIM),
                    _embedding(self.legacy_txgnn, ddinter_id, TXGNN_DIM),
                    "legacy",
                )
                for ddinter_id in legacy_ids
            ]
        return [
            (
                _embedding(self.chem, name, CHEM_DIM),
                _embedding(self.txgnn, name, TXGNN_DIM),
                "name",
            )
            for name in self._matched_names(node_id)[0]
        ]

    def _ids(self, node_id):
        return [identifier for identifier in self._legacy_ids(node_id)] \
            or self._matched_names(node_id)[0]

    @staticmethod
    def _name_embedding(table, name, dim):
        embedding = _embedding(table, name, dim)
        return embedding if embedding is not None else np.full(dim, np.nan, np.float32)

    def _features(self, a, b):
        return np.concatenate([
            np.full(N_TABULAR, np.nan, dtype=np.float32),
            self._name_embedding(self.chem, a, CHEM_DIM),
            self._name_embedding(self.chem, b, CHEM_DIM),
            self._name_embedding(self.txgnn, a, TXGNN_DIM),
            self._name_embedding(self.txgnn, b, TXGNN_DIM),
        ])

    def predict_detail(self, rel_id, head, tail):
        """Returns (level, probability, method); rel_id is unused."""
        if not self.loaded:
            return "Unknown", None, "unknown"
        vectors_a, vectors_b = self._vectors_for(head), self._vectors_for(tail)
        if not vectors_a or not vectors_b:
            return "Unknown", None, "unknown"
        method = (
            "chembert_txgnn"
            if all(chem is not None for chem, _, _ in vectors_a)
            and all(chem is not None for chem, _, _ in vectors_b)
            else "txgnn_only"
        )
        def features(a, b):
            chem_a, txgnn_a, _ = a
            chem_b, txgnn_b, _ = b
            return np.concatenate([
                np.full(N_TABULAR, np.nan, dtype=np.float32),
                chem_a if chem_a is not None else np.full(CHEM_DIM, np.nan, np.float32),
                chem_b if chem_b is not None else np.full(CHEM_DIM, np.nan, np.float32),
                txgnn_a, txgnn_b,
            ])
        # Both drug orders are averaged so input order does not matter.
        X = np.stack([features(x, y) for a in vectors_a for b in vectors_b
                      for x, y in ((a, b), (b, a))])
        assert X.shape[1] == N_FEATURES
        proba = self.model.predict_proba(X).mean(axis=0)
        top = int(np.argmax(proba))
        return CLASSES[top], float(proba[top]), method

    def predict(self, rel_id, head, tail):
        level, probability, _ = self.predict_detail(rel_id, head, tail)
        return level, probability
