import unittest

from core.common.cost_metadata import cost_metadata, variant_cost_metadata
from core.discovery import discover


class VariantCostMetadataTests(unittest.TestCase):
    def test_high_cost_and_configuration_dependent_variants_have_scientific_reasons(self):
        logistic = variant_cost_metadata("logistic_regression", "solver", "newton-cholesky")
        self.assertEqual(logistic["level"], "configuration_dependent")
        self.assertIn("quadratically", logistic["explanation"])

        nonlinear = variant_cost_metadata("svm", "kernel", "rbf")
        self.assertEqual(nonlinear["level"], "configuration_dependent")
        self.assertIn("quadratic", nonlinear["explanation"])

        gaussian_process = variant_cost_metadata("gaussian_process_clf", "kernel", "rbf")
        self.assertEqual(gaussian_process["level"], "intrinsic")
        self.assertTrue(gaussian_process["requires_workload_confirmation"])
        self.assertTrue(gaussian_process["exclude_from_automatic_selection"])

    def test_ordinary_variant_stays_ordinary_and_advanced_input_is_retained(self):
        ordinary = variant_cost_metadata("decision_tree_clf", "criterion", "gini")
        self.assertEqual(ordinary["level"], "ordinary")
        self.assertFalse(ordinary["requires_workload_confirmation"])

        svm = cost_metadata("svm")
        self.assertEqual(svm["advanced_input_requirements"][0]["value"], "precomputed")

    def test_discovery_exposes_option_costs_without_changing_registry_counts(self):
        catalog = discover()["algorithms"]
        selectable = [item for item in catalog if not item.get("compatibility_alias_of")]
        self.assertEqual((len(catalog), len(selectable)), (123, 122))
        logistic = next(item for item in catalog if item["id"] == "logistic_regression")
        option = next(item for item in logistic["cost_metadata"]["variant_options"]
                      if item["parameter"] == "solver" and item["value"] == "newton-cholesky")
        self.assertEqual(option["level"], "configuration_dependent")
        svm = next(item for item in catalog if item["id"] == "svm")
        self.assertTrue(any(item["value"] == "precomputed" for item in svm["cost_metadata"]["advanced_input_requirements"]))


if __name__ == "__main__":
    unittest.main()
