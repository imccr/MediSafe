import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from checker import InteractionChecker, load_relations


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


if __name__ == "__main__":
    unittest.main()
