import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import config
from checker import InteractionChecker, load_relations, load_template_severity


class CheckerRelationTests(unittest.TestCase):
    def test_load_relations_uses_model_relation_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "relation_names.json"
            path.write_text(
                json.dumps({"0": " First interaction ", "1": "Second interaction"}),
                encoding="utf-8",
            )
            with patch.object(config, "RELATION_NAMES", str(path)):
                relations = load_relations()

        self.assertEqual(relations, {0: "First interaction", 1: "Second interaction"})

    def test_checker_rejects_an_incomplete_relation_map(self):
        with (
            patch("checker.load_relations", return_value={0: "Only relation"}),
            patch("checker.load_known_pairs", return_value={}),
        ):
            with self.assertRaisesRegex(ValueError, "relation IDs: \\[1\\]"):
                InteractionChecker(
                    type("Predictor", (), {"num_rels": 2})(),
                    object(),
                    object(),
                )
    def test_template_severity_ignores_direction_and_skips_missing_data(self):
        relations = {0: "#Drug1 may increase the anticoagulant activities of #Drug2",
                     1: "#Drug2 may increase the anticoagulant activities of #Drug1",
                     2: "#Drug1 may increase the photosensitizing activities of #Drug2"}
        severity = load_template_severity(relations)
        self.assertEqual(severity[0], severity[1])
        self.assertNotIn(2, severity)  # no DDInter data for this template

    def test_passes_predicted_interaction_text_to_severity_model(self):
        class Predictor:
            def predict_ids(self, pairs):
                return np.array([[0.9], [0.8]])

        class Catalog:
            names = {1: "Aspirin", 2: "Warfarin"}

            def get(self, node_id):
                return {"name": self.names[node_id]}

            @staticmethod
            def public(drug):
                return drug

        class Severity:
            loaded = True
            call = None

            def predict_detail(self, rel_id, head, tail, interaction_text):
                self.call = (rel_id, head, tail, interaction_text)
                return "Moderate", 0.8, "chembert_txgnn"

        severity = Severity()
        checker = InteractionChecker.__new__(InteractionChecker)
        checker.predictor = Predictor()
        checker.catalog = Catalog()
        checker.severity = severity
        checker.relations = {0: "#Drug1 may increase the effects of #Drug2"}
        checker.template_severity = {}
        checker.known = {}

        checker.check([1, 2])

        self.assertEqual(
            severity.call,
            (0, 1, 2, "Aspirin may increase the effects of Warfarin"),
        )


if __name__ == "__main__":
    unittest.main()
