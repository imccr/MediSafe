"""
Polypharmacy checker: every pair of the chosen drugs -> GNN interaction type +
confidence -> severity -> ranked list.
"""

import csv
import itertools
import time

import numpy as np

import config
from severity import LEVELS

TOP_K = 3


def load_relations():
    """rel_id (0-85) -> description template with #Drug1 / #Drug2.
    id2rel.txt column 1 is 1-based; the dataset labels are 0-85."""
    rel = {}
    with open(config.ID2REL, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 2:
                rel[int(row[0]) - 1] = row[1].strip()
    return rel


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


class InteractionChecker:
    def __init__(self, predictor, catalog, severity):
        self.predictor = predictor
        self.catalog = catalog
        self.severity = severity
        self.relations = load_relations()
        self.known = load_known_pairs()

    def _describe(self, rel_id, head, tail):
        return fill(self.relations.get(rel_id, f"Interaction type {rel_id}"),
                    self.catalog.get(head)["name"], self.catalog.get(tail)["name"])

    def check(self, node_ids):
        t0 = time.time()
        pairs = list(itertools.combinations(node_ids, 2))

        # The model is directional (head acts on tail), so score both orders
        # of every pair in one batch and keep the more confident one.
        ordered = [p for a, b in pairs for p in ((a, b), (b, a))]
        probs = self.predictor.predict_ids(ordered)

        results = []
        for i, (a, b) in enumerate(pairs):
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

            level, sev_prob = (self.severity.predict(rel_id, head, tail)
                               if significant else ("Unknown", None))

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
                "severity": {"level": level, "probability": sev_prob},
            })

        # Significant first, then most severe, then most confident.
        results.sort(key=lambda r: (not r["significant"],
                                    LEVELS.index(r["severity"]["level"]),
                                    -r["prediction"]["confidence"]))
        return {
            "results": results,
            "num_pairs": len(pairs),
            "threshold": config.CONFIDENCE_THRESHOLD,
            "severity_model_loaded": self.severity.loaded,
            "elapsed_s": round(time.time() - t0, 2),
        }
