import unittest

import numpy as np

from severity import (
    CHEM_DIM,
    N_CAT,
    N_TABULAR,
    TXGNN_DIM,
    SeverityModel,
    _build_name_index,
    _name_keys,
    _normalize_name,
)


class SeverityNameMatchingTests(unittest.TestCase):
    def test_normalizes_case_accents_greek_letters_and_punctuation(self):
        self.assertEqual(_normalize_name("β-Blocker, Thérapie"), "beta blocker therapie")

    def test_route_tags_match_base_name_but_salts_stay_distinct(self):
        self.assertIn("oxymetazoline", _name_keys("Oxymetazoline (nasal)"))
        self.assertNotEqual(
            _normalize_name("Atracurium besylate"),
            _normalize_name("Atracurium"),
        )

    def test_route_variants_keep_all_usable_ddinter_ids(self):
        model = SeverityModel.__new__(SeverityModel)
        model.catalog = type(
            "Catalog",
            (),
            {"get": lambda _, node_id: {
                "name": "Unmatched primary name",
                "nlem_name": None,
                "_search": ["unmatched primary name", "oxymetazoline"],
            }},
        )()
        model.name_index = _build_name_index([
            "oxymetazoline (nasal)",
            "oxymetazoline (ophthalmic)",
        ])
        model.chem = {
            "oxymetazoline (nasal)": np.zeros(CHEM_DIM),
            "oxymetazoline (ophthalmic)": np.zeros(CHEM_DIM),
        }
        model.txgnn = {
            "oxymetazoline (nasal)": np.zeros(TXGNN_DIM),
            "oxymetazoline (ophthalmic)": np.zeros(TXGNN_DIM),
        }

        mapping = model.mapping_for(7)
        self.assertEqual(
            mapping["embedding_names"],
            ["oxymetazoline (nasal)", "oxymetazoline (ophthalmic)"],
        )
        self.assertEqual(mapping["match_method"], "route_variant")
        self.assertEqual(mapping["matched_by"], "drugbank_synonym")
        self.assertEqual(mapping["review_status"], "rule_based")

    def test_searches_drugbank_synonyms_after_primary_name(self):
        model = SeverityModel.__new__(SeverityModel)
        model.catalog = type(
            "Catalog",
            (),
            {"get": lambda _, node_id: {
                "name": "Unmatched primary name",
                "nlem_name": None,
                "_search": ["unmatched primary name", "aspirin"],
            }},
        )()
        model.name_index = _build_name_index(["acetylsalicylic acid"])
        model.chem = {"acetylsalicylic acid": np.zeros(CHEM_DIM)}
        model.txgnn = {"acetylsalicylic acid": np.zeros(TXGNN_DIM)}
        model.catalog.get = lambda node_id: {
            "name": "Unmatched primary name",
            "nlem_name": None,
            "_search": ["unmatched primary name", "acetylsalicylic acid"],
        }

        mapping = model.mapping_for(7)
        self.assertEqual(mapping["embedding_names"], ["acetylsalicylic acid"])
        self.assertEqual(mapping["matched_by"], "drugbank_synonym")

    def test_curated_salt_alias_is_explicitly_marked(self):
        model = SeverityModel.__new__(SeverityModel)
        model.catalog = type(
            "Catalog",
            (),
            {"get": lambda _, node_id: {
                "name": "Ipratropium bromide",
                "nlem_name": None,
                "_search": ["ipratropium bromide"],
            }},
        )()
        model.name_index = _build_name_index(["ipratropium"])
        model.chem = {"ipratropium": np.zeros(CHEM_DIM)}
        model.txgnn = {"ipratropium": np.zeros(TXGNN_DIM)}

        mapping = model.mapping_for(7)
        self.assertEqual(mapping["embedding_names"], ["ipratropium"])
        self.assertEqual(mapping["match_method"], "curated_alias")
        self.assertEqual(mapping["review_status"], "manually_reviewed")

    def test_existing_ddinter_mapping_takes_priority(self):
        model = SeverityModel.__new__(SeverityModel)
        model.catalog = type(
            "Catalog",
            (),
            {"get": lambda _, node_id: {
                "name": "Drug",
                "nlem_name": None,
                "_search": ["drug"],
            }},
        )()
        model.legacy_names = {"drug": ["DDInter1"]}
        model.legacy_chem = {"DDInter1": np.zeros(CHEM_DIM)}
        model.legacy_txgnn = {"DDInter1": np.zeros(TXGNN_DIM)}
        model.name_index = _build_name_index(["drug"])
        model.chem = {"drug": np.ones(CHEM_DIM)}
        model.txgnn = {"drug": np.ones(TXGNN_DIM)}

        mapping = model.mapping_for(7)

        self.assertEqual(mapping["ddinter_ids"], ["DDInter1"])
        self.assertEqual(mapping["match_method"], "preserved_ddinter_id")
        self.assertTrue(all(
            np.array_equal(x, model.legacy_txgnn["DDInter1"])
            for _, x, _ in model._vectors_for(7)
        ))

    def test_lookalike_is_not_automatically_matched(self):
        model = SeverityModel.__new__(SeverityModel)
        model.catalog = type(
            "Catalog",
            (),
            {"get": lambda _, node_id: {
                "name": "Atracurium besylate",
                "nlem_name": None,
                "_search": ["atracurium besylate"],
            }},
        )()
        model.name_index = _build_name_index(["cisatracurium"])
        model.chem = {"cisatracurium": np.zeros(CHEM_DIM)}
        model.txgnn = {"cisatracurium": np.zeros(TXGNN_DIM)}

        self.assertEqual(model.mapping_for(7)["status"], "no_txgnn_embedding")

    def test_missing_chemberta_uses_nan_with_txgnn_only(self):
        model = SeverityModel.__new__(SeverityModel)
        model.pk_pd_data = {}
        model.chem = {}
        model.txgnn = {"riboflavin": np.zeros(TXGNN_DIM)}

        features = model._features("riboflavin", "riboflavin")

        self.assertEqual(features.shape, (1813,))
        self.assertTrue(np.isnan(features[:N_CAT]).all())
        self.assertTrue(np.equal(features[N_CAT:N_TABULAR], 0).all())
        self.assertTrue(np.isnan(features[21:789]).all())
        self.assertFalse(np.isnan(features[789:]).any())

    def test_extracts_pk_pd_features_from_exact_interaction_template(self):
        model = SeverityModel.__new__(SeverityModel)
        model.pk_pd_data = {
            "* may increase the anticoagulant activities of *.": {
                "PK": [1, 0, 0, 0, 0],
                "PD": [0, 1, 0, 0, 0, 0, 0, 0, 0],
            }
        }

        category, pk, pd_ = model.find_pk_pd_features(
            "Warfarin may increase the anticoagulant activities of aspirin",
            "Warfarin",
            "aspirin",
        )

        self.assertTrue(np.isnan(category).all())
        np.testing.assert_array_equal(pk, [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(pd_, [0, 1, 0, 0, 0, 0, 0, 0, 0])

    def test_pk_pd_template_fallback_matches_static_subparts(self):
        model = SeverityModel.__new__(SeverityModel)
        model.pk_pd_data = {
            "* may increase the anticoagulant activities of *.": {
                "PK": [0, 0, 0, 0, 1],
                "PD": [0, 0, 0, 0, 0, 0, 0, 0, 1],
            }
        }

        _, pk, pd_ = model.find_pk_pd_features(
            "Warfarin may increase the anticoagulant activities of aspirin. "
            "Additional text.",
            "Warfarin",
            "aspirin",
        )

        np.testing.assert_array_equal(pk, [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(pd_, [0, 0, 0, 0, 0, 0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
