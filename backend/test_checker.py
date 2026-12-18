import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
