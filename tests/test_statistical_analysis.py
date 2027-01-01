import json
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy import stats

from app import app
from core.statistical_analysis import StatisticalInputError, _holm, analyze


def request_data(test="wilcoxon", algorithms=None, values=None, **overrides):
    algorithms = algorithms or ["algo_a", "algo_b"]
    values = values or [(0.9, 0.8), (0.7, 0.6), (0.8, 0.75), (0.6, 0.5), (0.95, 0.85), (0.72, 0.68)]
    blocks = [{"id": f"dataset-{index}", "label": f"Dataset {index}", "values": dict(zip(algorithms, row))} for index, row in enumerate(values)]
    return {
        "algorithms": algorithms,
        "blocks": blocks,
        "metric": "accuracy",
        "test": test,
        "alpha": 0.05,
        "alternative": "two-sided",
        "correction": "holm",
        "independence_acknowledged": True,
        "normality_acknowledged": True,
        **overrides,
    }


class StatisticalAnalysisTests(unittest.TestCase):
    def test_wilcoxon_exact_matches_scipy_reference(self):
        payload = request_data(values=[(a, b) for a, b in zip([6, 8, 14, 16, 23, 24], [0, 0, 0, 0, 0, 0])])
        result = analyze(payload)["pairwise"][0]
        reference = stats.wilcoxon(np.array([6, 8, 14, 16, 23, 24], dtype=float), method="exact")
        self.assertAlmostEqual(result["statistic"], float(reference.statistic), delta=1e-12)
        self.assertAlmostEqual(result["p_value"], float(reference.pvalue), delta=1e-12)
        self.assertIn("method='exact'", result["method_detail"])
        self.assertEqual(result["effective_n_nonzero"], 6)

    def test_wilcoxon_ties_and_zeros_match_scipy_asymptotic_policy(self):
        payload = request_data(values=[(0.5, 0.5), (0.75, 0.5), (0.875, 0.625), (0.625, 0.375), (0.25, 0.25), (0.9375, 0.6875)])
        result = analyze(payload)["pairwise"][0]
        differences = np.array([0, 0.25, 0.25, 0.25, 0, 0.25])
        reference = stats.wilcoxon(differences, zero_method="wilcox", correction=False, method="asymptotic")
        self.assertAlmostEqual(result["statistic"], float(reference.statistic), delta=1e-12)
        self.assertAlmostEqual(result["p_value"], float(reference.pvalue), delta=1e-12)
        self.assertEqual(result["zero_differences"], 2)
        self.assertEqual(result["tied_absolute_differences"], 3)
        self.assertIn("method='asymptotic'", result["method_detail"])

    def test_all_zero_differences_are_reported_unavailable_not_as_a_result(self):
        result = analyze(request_data(values=[(0.8, 0.8), (0.7, 0.7), (0.9, 0.9)]))["pairwise"][0]
        self.assertIsNone(result["p_value"])
        self.assertEqual(result["zero_differences"], 3)
        self.assertIn("all paired differences are zero", result["unavailable_reason"].lower())

    def test_paired_t_statistic_effect_and_ci_match_scipy_reference(self):
        values = [(0.9, 0.8), (0.7, 0.65), (0.8, 0.7), (0.6, 0.55), (0.95, 0.9), (0.72, 0.68)]
        result = analyze(request_data(test="paired_t", values=values))["pairwise"][0]
        first, second = np.asarray(values).T
        reference = stats.ttest_rel(first, second, alternative="two-sided")
        self.assertAlmostEqual(result["statistic"], float(reference.statistic), delta=1e-12)
        self.assertAlmostEqual(result["p_value"], float(reference.pvalue), delta=1e-12)
        differences = first - second
        mean = float(np.mean(differences))
        standard_error = float(np.std(differences, ddof=1) / math.sqrt(len(differences)))
        critical = float(stats.t.ppf(0.975, len(differences) - 1))
        self.assertAlmostEqual(result["confidence_interval"]["lower"], mean - critical * standard_error, delta=1e-12)
        self.assertAlmostEqual(result["confidence_interval"]["upper"], mean + critical * standard_error, delta=1e-12)
        self.assertAlmostEqual(result["effect_size"]["value"], mean / float(np.std(differences, ddof=1)), delta=1e-12)

    def test_friedman_tie_corrected_statistic_ranks_and_nemenyi_match_scipy_reference(self):
        algorithms = ["A", "B", "C"]
        values = [(0.9, 0.7, 0.6), (0.8, 0.8, 0.6), (0.9, 0.75, 0.7), (0.95, 0.8, 0.65), (0.9, 0.7, 0.7), (0.85, 0.72, 0.62)]
        result = analyze(request_data("friedman_nemenyi", algorithms, values, correction="none"))
        matrix = np.asarray(values)
        reference = stats.friedmanchisquare(*(matrix[:, index] for index in range(3)))
        self.assertAlmostEqual(result["statistic"], float(reference.statistic), delta=1e-12)
        self.assertAlmostEqual(result["p_value"], float(reference.pvalue), delta=1e-12)
        ranks = np.asarray([stats.rankdata(-row, method="average") for row in matrix])
        self.assertEqual([row["algorithm_id"] for row in result["average_ranks"]], algorithms)
        for actual, expected in zip(result["average_ranks"], ranks.mean(axis=0)):
            self.assertAlmostEqual(actual["average_rank"], float(expected), delta=1e-12)
        scale = math.sqrt(3 * 4 / (6 * len(values)))
        expected_cd = float(stats.studentized_range.ppf(0.95, 3, np.inf) / math.sqrt(2) * scale)
        self.assertAlmostEqual(result["critical_difference"]["value"], expected_cd, delta=1e-12)
        for pair in result["pairwise"]:
            q = abs(pair["mean_rank_difference_a_minus_b"]) / scale
            expected_p = float(stats.studentized_range.sf(math.sqrt(2) * q, 3, np.inf))
            self.assertAlmostEqual(pair["p_value"], expected_p, delta=1e-12)

    def test_friedman_constant_scores_get_valid_null_result_and_tied_ranks(self):
        values = [(0.7, 0.7, 0.7), (0.8, 0.8, 0.8), (0.6, 0.6, 0.6)]
        result = analyze(request_data("friedman_nemenyi", ["A", "B", "C"], values, correction="none"))
        self.assertEqual(result["statistic"], 0)
        self.assertEqual(result["p_value"], 1)
        self.assertTrue(all(item["average_rank"] == 2 for item in result["average_ranks"]))

    def test_holm_adjustment_matches_known_step_down_example(self):
        rows = [{"p_value": value, "adjusted_p_value": None} for value in [0.04, 0.01, 0.03]]
        _holm(rows)
        self.assertEqual([round(row["adjusted_p_value"], 6) for row in rows], [0.06, 0.03, 0.06])

    def test_pairwise_wilcoxon_holm_reports_each_n_and_missing_pair(self):
        values = [(0.9, 0.8, 0.7), (0.8, 0.7, None), (0.7, 0.6, 0.5), (0.95, 0.9, 0.8)]
        result = analyze(request_data("pairwise_wilcoxon", ["A", "B", "C"], values, exclusions_acknowledged=True))
        self.assertEqual(len(result["pairwise"]), 3)
        self.assertEqual(result["pairwise"][0]["n"], 4)
        self.assertEqual(result["pairwise"][2]["n"], 3)
        self.assertEqual(len(result["pairwise"][2]["excluded_blocks"]), 1)
        self.assertTrue(all(pair["adjusted_p_value"] is not None for pair in result["pairwise"] if pair["p_value"] is not None))

    def test_invalid_independence_missing_ack_duplicate_blocks_and_nonfinite_values_rejected(self):
        with self.assertRaisesRegex(StatisticalInputError, "independent dataset"):
            analyze(request_data(independence_acknowledged=False))
        missing = request_data(values=[(0.9, 0.8), (0.7, None), (0.8, 0.75)])
        with self.assertRaisesRegex(StatisticalInputError, "explicitly acknowledge"):
            analyze(missing)
        missing["exclusions_acknowledged"] = True
        self.assertEqual(analyze(missing)["incomplete_block_count"], 1)
        duplicate = request_data()
        duplicate["blocks"][1]["id"] = duplicate["blocks"][0]["id"]
        with self.assertRaisesRegex(StatisticalInputError, "identities must be unique"):
            analyze(duplicate)
        invalid = request_data()
        invalid["blocks"][0]["values"]["algo_a"] = float("inf")
        with self.assertRaisesRegex(StatisticalInputError, "non-finite"):
            analyze(invalid)

    def test_paired_t_requires_explicit_normality_assumption_acknowledgement(self):
        payload = request_data(test="paired_t", normality_acknowledged=False)
        with self.assertRaisesRegex(StatisticalInputError, "normality"):
            analyze(payload)

    def test_paired_t_constant_nonzero_differences_have_no_false_ci_or_statistic(self):
        payload = request_data(test="paired_t", values=[(0.9, 0.8), (0.8, 0.7), (0.7, 0.6)])
        result = analyze(payload)["pairwise"][0]
        self.assertIsNone(result["statistic"])
        self.assertIsNone(result["p_value"])
        self.assertIsNone(result["confidence_interval"])
        self.assertIsNone(result["effect_size"]["value"])
        self.assertIn("constant", result["warnings"][0])

    def test_folds_cannot_be_sent_as_unlabelled_independent_blocks(self):
        payload = request_data()
        payload["blocks"] = [{"id": "fold-1", "label": "fold 1", "values": {"algo_a": 0.9, "algo_b": 0.8}}]
        with self.assertRaisesRegex(StatisticalInputError, "Cross-validation folds are not dataset blocks"):
            analyze(payload)

    def test_flask_route_is_explicit_bounded_and_returns_no_nan_json(self):
        client = app.test_client()
        with patch("app.analyze_statistics", return_value=analyze(request_data())) as mocked:
            response = client.post("/api/statistical-analysis", json=request_data())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(mocked.call_count, 1)
        self.assertTrue(response.is_json)
        json.dumps(response.get_json(), allow_nan=False)
        invalid = client.post("/api/statistical-analysis", json=request_data(independence_acknowledged=False))
        self.assertEqual(invalid.status_code, 400)
        oversized = client.post("/api/statistical-analysis", data=b" " * (128 * 1024 + 1), content_type="application/json")
        self.assertEqual(oversized.status_code, 413)


if __name__ == "__main__":
    unittest.main()
