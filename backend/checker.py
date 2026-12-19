"""
Polypharmacy checker: every pair of the chosen drugs -> GNN interaction type +
confidence -> severity -> ranked list.
"""

import itertools
import json
import re
import time

import numpy as np

import config
from severity import LEVELS

TOP_K = 3


def load_relations():
    """Load the relation-ID map generated from the trained checkpoint."""
    with open(config.RELATION_NAMES, encoding="utf-8") as f:
        relations = json.load(f)
    return {int(rel_id): description.strip() for rel_id, description in relations.items()}


def load_known_pairs():
    """(head, tail) -> rel_id for every interaction already in DrugBank."""
    known = {}
    for path in config.KNOWN_DDI_FILES:
        with open(path) as f:
            for line in f:
                h, t, r = map(int, line.split())
                known[(h, t)] = r
    return known


def fill(template, drug1, drug2):
    return template.replace("#Drug1", drug1).replace("#Drug2", drug2)


def _norm(text):
    """Direction-free template key: '#Drug2 may ... #Drug1' == 'Drug A may ... Drug B'."""
    text = re.sub(r"#Drug\d|Drug [ABC]|\*", "*", text)
    return re.sub(r"\s+", " ", text).strip().rstrip(".").lower()


def load_template_severity(relations):
    """rel_id -> DDInter-derived severity for its template (templates without data are skipped)."""
    with open(config.TEMPLATE_SEVERITY, encoding="utf-8") as f:
        by_template = {_norm(o["interaction"]): o["severity"]
                       for o in json.load(f) if o["severity"]}
    return {r: by_template[_norm(d)] for r, d in relations.items() if _norm(d) in by_template}


class InteractionChecker:
    def __init__(self, predictor, catalog, severity):
        self.predictor = predictor
        self.catalog = catalog
        self.severity = severity
        self.relations = load_relations()
        self.template_severity = load_template_severity(self.relations)
        self.known = load_known_pairs()
        if predictor:
            missing = set(range(predictor.num_rels)) - self.relations.keys()
            if missing:
                raise ValueError(
                    f"Relation map is missing model relation IDs: {sorted(missing)}"
                )

    def _describe(self, rel_id, head, tail):
        return fill(self.relations.get(rel_id, f"Interaction type {rel_id}"),
                    self.catalog.get(head)["name"], self.catalog.get(tail)["name"])

    def _severity_only(self, a, b):
        level, sev_prob, method = self.severity.predict_detail(None, a, b)
        return {
            "drug_a": self.catalog.public(self.catalog.get(a)),
            "drug_b": self.catalog.public(self.catalog.get(b)),
            "significant": True,
            "prediction": {"rel_id": None, "confidence": None,
                           "description": "Interaction type unavailable: the interaction model is not loaded."},
            "alternatives": [], "known": None, "known_matches_prediction": False,
            "severity": {
                "level": level, "probability": sev_prob,
                "source": "model", "method": method,
            },
        }

    def check(self, node_ids):
        t0 = time.time()
        pairs = list(itertools.combinations(node_ids, 2))

        # The model is directional (head acts on tail), so score both orders
        # of every pair in one batch and keep the more confident one.
        if self.predictor:
            ordered = [p for a, b in pairs for p in ((a, b), (b, a))]
            probs = self.predictor.predict_ids(ordered)

        results = []
        for i, (a, b) in enumerate(pairs):
            if not self.predictor:
                results.append(self._severity_only(a, b))
                continue
            p_ab, p_ba = probs[2 * i], probs[2 * i + 1]
            if p_ab.max() >= p_ba.max():
                head, tail, p = a, b, p_ab
            else:
                head, tail, p = b, a, p_ba

            top = np.argsort(p)[::-1][:TOP_K]
            rel_id, conf = int(top[0]), float(p[top[0]])
            significant = conf >= config.CONFIDENCE_THRESHOLD

            known = None
            for h, t in ((a, b), (b, a)):
                if (h, t) in self.known:
                    r = self.known[(h, t)]
                    known = {"rel_id": r, "description": self._describe(r, h, t)}
                    break

            level, sev_prob, sev_method = (
                self.severity.predict_detail(
                    rel_id, head, tail, self._describe(rel_id, head, tail)
                )
                if significant else ("Unknown", None, "unknown")
            )
            sev_source = "model"
            if level == "Unknown" and significant and rel_id in self.template_severity:
                level, sev_prob, sev_source = self.template_severity[rel_id], None, "template"
                sev_method = "template"

            results.append({
                "drug_a": self.catalog.public(self.catalog.get(a)),
                "drug_b": self.catalog.public(self.catalog.get(b)),
                "significant": significant,
                "prediction": {
                    "rel_id": rel_id,
                    "description": self._describe(rel_id, head, tail),
                    "confidence": conf,
                },
                "alternatives": [
                    {"rel_id": int(r), "description": self._describe(int(r), head, tail),
                     "confidence": float(p[r])} for r in top[1:]],
                "known": known,
                "known_matches_prediction": bool(known and known["rel_id"] == rel_id),
                "severity": {
                    "level": level, "probability": sev_prob,
                    "source": sev_source, "method": sev_method,
                },
            })

        # Significant first, then most severe, then most confident.
        results.sort(key=lambda r: (not r["significant"],
                                    LEVELS.index(r["severity"]["level"]),
                                    -(r["prediction"]["confidence"] or 0)))
        return {
            "results": results,
            "num_pairs": len(pairs),
            "threshold": config.CONFIDENCE_THRESHOLD,
            "severity_model_loaded": self.severity.loaded,
            "interaction_model_loaded": self.predictor is not None,
            "elapsed_s": round(time.time() - t0, 2),
        }
