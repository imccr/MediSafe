"""
Polypharmacy Screening Pipeline
================================
Given a list of n drugs, checks all n(n-1)/2 pairwise combinations,
runs the trained model on each pair, and returns results ranked by severity.

Used by both the Streamlit web app and the FastAPI endpoint.
"""

from __future__ import annotations
from itertools import combinations
from typing import Optional
import torch

from src.nepal.drug_mapper import DrugMapper
from src.nepal.severity_engine import SeverityEngine, Severity
from src.inference.predictor import DDIPredictor


# Confidence threshold below which the pair is marked "no significant interaction"
DEFAULT_CONFIDENCE_THRESHOLD = 0.30


class PolypharmacyScreener:
    def __init__(
        self,
        predictor: DDIPredictor,
        mapper: DrugMapper,
        severity_engine: SeverityEngine,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        self.predictor = predictor
        self.mapper = mapper
        self.severity = severity_engine
        self.threshold = confidence_threshold

    def screen(self, drug_names: list[str]) -> dict:
        """
        Screen all pairwise combinations of the provided drug list.

        Returns:
            {
                "drugs": [resolved drug info, ...],
                "interactions": [interaction result, ...],  # sorted by severity
                "no_interaction": [pair results below threshold],
                "errors": [pairs/drugs that could not be processed]
            }
        """
        # Step 1: resolve all drug names
        resolved = self.mapper.lookup_many(drug_names)
        errors = []
        valid = []
        for r in resolved:
            if r['node_id'] is None:
                errors.append({
                    'drug': r['name'],
                    'message': self._status_message(r),
                })
            else:
                valid.append(r)

        # Step 2: build all pairs from valid drugs
        interactions = []
        no_interaction = []

        for d1, d2 in combinations(valid, 2):
            try:
                result = self._predict_pair(d1, d2)
                if result['has_interaction']:
                    interactions.append(result)
                else:
                    no_interaction.append(result)
            except Exception as e:
                errors.append({
                    'pair': f"{d1['name']} + {d2['name']}",
                    'message': str(e),
                })

        # Step 3: sort interactions by severity (Critical first)
        interactions.sort(
            key=lambda x: (
                self.severity.severity_order(x['severity']),
                -x['confidence'],
            )
        )

        return {
            'drugs': resolved,
            'interactions': interactions,
            'no_interaction': no_interaction,
            'errors': errors,
            'summary': {
                'total_pairs': len(list(combinations(valid, 2))),
                'critical': sum(1 for i in interactions if i['severity'] == Severity.CRITICAL),
                'moderate': sum(1 for i in interactions if i['severity'] == Severity.MODERATE),
                'low': sum(1 for i in interactions if i['severity'] == Severity.LOW),
                'no_interaction': len(no_interaction),
                'errors': len(errors),
            },
        }

    def _predict_pair(self, d1: dict, d2: dict) -> dict:
        node1, node2 = d1['node_id'], d2['node_id']
        class_id, confidence = self.predictor.predict(node1, node2)

        base = {
            'drug1': d1['name'],
            'drug2': d2['name'],
            'drug1_node': node1,
            'drug2_node': node2,
            'drug1_nlem': d1['in_nlem'],
            'drug2_nlem': d2['in_nlem'],
            'class_id': int(class_id),
            'confidence': float(confidence),
        }

        if confidence < self.threshold:
            return {
                **base,
                'has_interaction': False,
                'severity': Severity.LOW,
                'description': 'No significant interaction detected.',
                'recommendation': 'Continue monitoring as clinically indicated.',
            }

        info = self.severity.get_info(class_id, d1['name'], d2['name'])
        return {
            **base,
            'has_interaction': True,
            'severity': info['severity'],
            'description': info['description'],
            'recommendation': info['recommendation'],
            'drugbank_type_id': info['drugbank_type_id'],
        }

    @staticmethod
    def _status_message(r: dict) -> str:
        if r['status'] == 'not_in_dataset':
            return (
                f"'{r['name']}' is in NLEM Nepal 2021 but is not present in the "
                f"DrugBank benchmark dataset. Interaction data is not available."
            )
        return (
            f"'{r['name']}' is not in Nepal's National List of Essential Medicines "
            f"(NLEM 2021) and could not be matched to the dataset."
        )
