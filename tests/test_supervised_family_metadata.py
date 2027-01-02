import unittest
from collections import Counter

from core.discovery import SUPERVISED_FAMILIES, discover


class SupervisedFamilyMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.discovery = discover(refresh=True)

    def test_family_metadata_covers_every_selectable_supervised_id_once(self):
        algorithms = self.discovery["algorithms"]
        self.assertEqual(len(algorithms), 139)
        selectable = [item for item in algorithms if not item.get("compatibility_alias_of")]
        self.assertEqual(len(selectable), 138)
        supervised = [item for item in selectable if item["learning_paradigm"] == "supervised"]
        self.assertEqual(Counter(item["category"] for item in supervised), {"classification": 37, "regression": 41})
        self.assertEqual(len({item["id"] for item in supervised}), 78)
        self.assertTrue(all(item.get("family_id") and item.get("family_name") and item.get("variant_id") for item in supervised))
        self.assertEqual(set(SUPERVISED_FAMILIES), {item["id"] for item in supervised})
        grouped = [variant for family in self.discovery["families"] for variant in family["variants"]]
        grouped_ids = [item["id"] for item in grouped if item["learning_paradigm"] == "supervised"]
        self.assertCountEqual(grouped_ids, [item["id"] for item in supervised])
        self.assertEqual(len(grouped_ids), len(set(grouped_ids)))
        self.assertEqual(self.discovery["diagnostics"], [])

    def test_refresh_keeps_inventory_and_non_supervised_categories_unchanged(self):
        registered = self.discovery["algorithms"]
        self.assertEqual(len({item["id"] for item in registered}), 139)
        self.assertEqual(sum(bool(item.get("compatibility_alias_of")) for item in registered), 1)
        counts = Counter((item["learning_paradigm"], item["category"]) for item in registered if not item.get("compatibility_alias_of"))
        self.assertEqual(counts[("unsupervised", "clustering")], 18)
        self.assertEqual(counts[("unsupervised", "dimensionality_reduction")], 17)
        self.assertEqual(counts[("unsupervised", "anomaly_detection")], 13)
        self.assertEqual(counts[("semi_supervised", "classification")], 3)
        self.assertEqual(sum(value for (paradigm, _), value in counts.items() if paradigm == "self_supervised"), 2)
        self.assertEqual(counts[("reinforcement", "value_based")], 7)

    def test_family_assignments_keep_solver_modes_inside_existing_estimators(self):
        by_id = {item["id"]: item for item in self.discovery["algorithms"]}
        self.assertEqual(by_id["svm"]["family_id"], by_id["nu_svc"]["family_id"])
        self.assertEqual(by_id["svm"]["family_id"], by_id["linear_svc"]["family_id"])
        self.assertEqual(by_id["ridge_regression"]["family_id"], by_id["lasso"]["family_id"])
        self.assertEqual(by_id["ridge_regression"]["family_id"], by_id["elastic_net"]["family_id"])
        for algorithm_id in ("logistic_regression", "mlp_clf", "gaussian_process_clf"):
            self.assertEqual(by_id[algorithm_id]["variant_id"], algorithm_id)
        self.assertEqual(by_id["decision_tree_id3"]["compatibility_alias_of"], "decision_tree_clf")


if __name__ == "__main__":
    unittest.main()

