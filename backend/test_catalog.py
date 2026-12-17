import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from catalog import DrugCatalog
import config


class DrugCatalogTests(unittest.TestCase):
    def test_nlem_drugs_returns_only_public_entries_in_name_order(self):
        catalog = DrugCatalog.__new__(DrugCatalog)
        catalog.nlem_entries = [
            {"node_id": 1, "name": "Zed", "nlem_name": "Zed tablet", "nlem": True, "_search": ["zed"]},
            {"node_id": 2, "name": "Alpha", "nlem_name": "Alpha tablet", "nlem": True, "_search": ["alpha"]},
            {"node_id": None, "name": "Absent", "nlem_name": "Beta tablet", "nlem": True, "_search": ["absent"]},
        ]

        result = catalog.nlem_drugs()

        self.assertEqual([drug["nlem_name"] for drug in result], ["Alpha tablet", "Beta tablet", "Zed tablet"])
        self.assertIsNone(result[1]["node_id"])
        self.assertTrue(all(drug["nlem"] for drug in result))
        self.assertTrue(all("_search" not in drug for drug in result))

    def test_catalog_keeps_nlem_mappings_without_graph_nodes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            node2id_path = root / "node2id.json"
            drugs_path = root / "drugs.csv"
            nlem_path = root / "nlem.json"
            node2id_path.write_text(json.dumps({"DB001": 1}), encoding="utf-8")
            with drugs_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["drugbank_id", "name", "synonyms"])
                writer.writerow(["DB001", "Zeta", ""])
                writer.writerow(["DB002", "Alpha", ""])
            nlem_path.write_text(
                json.dumps({
                    "zeta medicine": {"drugbank_id": "DB001"},
                    "alpha medicine": {"drugbank_id": "DB002"},
                }),
                encoding="utf-8",
            )

            with (
                patch.object(config, "NODE2ID", str(node2id_path)),
                patch.object(config, "DRUGS_CSV", str(drugs_path)),
                patch.object(config, "NLEM_FILES", [str(nlem_path)]),
            ):
                result = DrugCatalog().nlem_drugs()

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["name"], "Alpha")
        self.assertIsNone(result[0]["node_id"])
        self.assertEqual(result[1]["node_id"], 1)


if __name__ == "__main__":
    unittest.main()
