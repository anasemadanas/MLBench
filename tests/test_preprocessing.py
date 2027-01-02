import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from core.common.preprocessing import make_feature_selector, make_preprocessor


class PreprocessingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "amount": [1.0, 2.0, np.nan, 4.0],
            "kind": ["a", "a", None, "rare"],
        })
        self.numeric = ["amount"]
        self.categorical = ["kind"]

    def make(self, options, mode="standard", frame=None):
        return make_preprocessor(
            self.numeric, self.categorical, True, mode=mode, options=options,
            random_state=17, task="classification",
        ).fit(frame if frame is not None else self.frame, [0, 0, 1, 1])

    def test_missing_indicators_keep_fixed_width_for_new_missingness(self):
        fitted = self.make({"missing_indicators": True})
        names = fitted.get_feature_names_out().tolist()
        self.assertEqual(len(names), 5)
        transformed = fitted.transform(pd.DataFrame({"amount": [2.0], "kind": [None]}))
        self.assertEqual(transformed.shape, (1, 5))
        indicators = transformed[:, -2:]
        np.testing.assert_array_equal(indicators, [[0, 1]])
        nonfinite = fitted.transform(pd.DataFrame({"amount": [np.inf], "kind": [None]}))
        np.testing.assert_array_equal(nonfinite[:, -2:], [[1, 1]])

    def test_all_missing_columns_remain_in_the_fitted_feature_contract(self):
        frame = pd.DataFrame({"amount": [np.nan] * 4, "kind": [None] * 4})
        fitted = self.make({"missing_indicators": True, "numeric_imputation": "constant"}, frame=frame)
        transformed = fitted.transform(frame)
        self.assertEqual(transformed.shape, (4, 4))
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(len(fitted.get_feature_names_out()), transformed.shape[1])

    def test_power_quantile_log_and_row_transforms_are_fitted_in_pipeline(self):
        for options in (
            {"numeric_transform": "power", "power_method": "yeo-johnson"},
            {"numeric_transform": "quantile", "quantile_n_quantiles": 10, "quantile_output": "normal"},
            {"numeric_transform": "signed_log1p"},
            {"row_normalization": "l2"},
        ):
            with self.subTest(options=options):
                fitted = self.make(options)
                transformed = fitted.transform(self.frame)
                self.assertEqual(transformed.shape[0], len(self.frame))
                self.assertTrue(np.isfinite(transformed).all())
                self.assertEqual(len(fitted.get_feature_names_out()), transformed.shape[1])

    def test_box_cox_and_log1p_reject_invalid_domains(self):
        zero = self.frame.copy()
        zero.loc[0, "amount"] = 0
        with self.assertRaisesRegex(ValueError, "Box-Cox.*strictly positive"):
            self.make({"numeric_transform": "power", "power_method": "box-cox"}, frame=zero)
        negative = self.frame.copy()
        negative.loc[0, "amount"] = -1
        with self.assertRaisesRegex(ValueError, "log1p.*nonnegative"):
            self.make({"numeric_transform": "log1p"}, frame=negative)

    def test_quantile_clipping_learns_training_bounds_and_reuses_them(self):
        fitted = self.make({"clip_quantile": 0.25, "scaling": "none"})
        clipper = fitted.named_steps["columns"].named_transformers_["numeric"].named_steps["clipper"]
        upper = clipper.upper_bounds_.copy()
        transformed = fitted.transform(pd.DataFrame({"amount": [1000.0], "kind": ["a"]}))
        self.assertLess(transformed[0, 0], 1000)
        np.testing.assert_array_equal(clipper.upper_bounds_, upper)

    def test_frequency_and_count_encoders_are_fold_local_and_handle_unseen_values(self):
        frequency = self.make({"encoding": "frequency"})
        counts = self.make({"encoding": "count"})
        unseen = pd.DataFrame({"amount": [2.0], "kind": ["not-seen"]})
        frequency_output = frequency.transform(unseen)
        count_output = counts.transform(unseen)
        self.assertEqual(frequency_output.shape, (1, 2))
        self.assertEqual(count_output.shape, (1, 2))
        self.assertEqual(frequency_output[0, 1], 0)
        self.assertEqual(count_output[0, 1], 0)
        self.assertTrue(any(name.endswith("kind__frequency") for name in frequency.get_feature_names_out()))
        self.assertTrue(any(name.endswith("kind__count") for name in counts.get_feature_names_out()))

    def test_rare_categories_are_grouped_without_changing_output_width_at_transform(self):
        fitted = self.make({"encoding": "onehot", "min_category_frequency": 2})
        known_width = fitted.transform(self.frame).shape[1]
        unknown_width = fitted.transform(pd.DataFrame({"amount": [3.0], "kind": ["new-category"]})).shape[1]
        self.assertEqual(known_width, unknown_width)
        self.assertLessEqual(fitted.transform(self.frame).shape[1], 3)

    def test_feature_hasher_is_sparse_nonnegative_deterministic_and_uses_bucket_names(self):
        options = {"encoding": "hashing", "hashing_features": 64}
        fitted = self.make(options)
        transformed = fitted.transform(self.frame)
        repeat = self.make(options).transform(self.frame)
        self.assertTrue(sparse.issparse(transformed))
        self.assertEqual(transformed.shape, (4, 65))
        self.assertGreaterEqual(float(transformed[:, 1:].data.min()), 0.0)
        np.testing.assert_array_equal(transformed.toarray(), repeat.toarray())
        names = fitted.get_feature_names_out()
        self.assertEqual(len(names), transformed.shape[1])
        self.assertEqual(names[1], "categorical__hash_bucket_0")
        unseen = fitted.transform(pd.DataFrame({"amount": [3.0], "kind": ["new-category"]}))
        self.assertEqual(unseen.shape, (1, 65))
        self.assertGreater(float(unseen[:, 1:].sum()), 0.0)
        nonnegative = make_preprocessor(
            self.numeric, self.categorical, True, mode="nonnegative", options=options,
        ).fit(self.frame, [0, 0, 1, 1])
        self.assertGreaterEqual(float(nonnegative.transform(self.frame).data.min()), 0.0)
        with self.assertRaisesRegex(ValueError, "hashing_features"):
            self.make({"encoding": "hashing", "hashing_features": 7})

    def test_one_hot_output_stays_sparse_for_wide_low_density_categories(self):
        rows = 20
        frame = pd.DataFrame({"amount": np.arange(rows, dtype=float), "kind": [f"k{i}" for i in range(rows)]})
        fitted = make_preprocessor(["amount"], ["kind"], True, options={"max_categories": 100}).fit(frame)
        transformed = fitted.transform(frame)
        self.assertTrue(sparse.issparse(transformed))

    def test_polynomial_pca_and_sparse_truncated_svd_preserve_feature_names(self):
        polynomial = self.make({"feature_extraction": "polynomial", "polynomial_degree": 2})
        self.assertEqual(len(polynomial.get_feature_names_out()), polynomial.transform(self.frame).shape[1])
        pca = self.make({"feature_extraction": "pca", "feature_components": 2})
        self.assertEqual(pca.transform(self.frame).shape, (4, 2))
        rows = 20
        wide = pd.DataFrame({"amount": np.arange(rows, dtype=float), "kind": [f"k{i}" for i in range(rows)]})
        svd = make_preprocessor(
            ["amount"], ["kind"], True,
            options={"feature_extraction": "truncated_svd", "feature_components": 2, "max_categories": 100},
        ).fit(wide)
        self.assertEqual(svd.transform(wide).shape, (rows, 2))
        self.assertEqual(len(svd.get_feature_names_out()), 2)

    def test_polynomial_and_component_resource_bounds_reject_before_transform(self):
        large_width = np.zeros((4, 200), dtype=float)
        from core.common.preprocessing import BoundedPolynomialFeatures
        with self.assertRaisesRegex(ValueError, "would create"):
            BoundedPolynomialFeatures(degree=3).fit(large_width)
        with self.assertRaisesRegex(ValueError, "feature_components"):
            self.make({"feature_extraction": "pca", "feature_components": 4})

    def test_constant_fill_values_are_typed_and_validated(self):
        fitted = self.make({
            "numeric_imputation": "constant", "numeric_fill_value": 7.5,
            "categorical_imputation": "constant", "categorical_fill_value": "not recorded",
        })
        self.assertTrue(np.isfinite(fitted.transform(self.frame)).all())
        for options in (
            {"numeric_imputation": "constant", "numeric_fill_value": float("inf")},
            {"categorical_imputation": "constant", "categorical_fill_value": 9},
            {"missing_indicators": "true"},
            {"clip_quantile": 0.5},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                make_preprocessor(self.numeric, self.categorical, True, options=options)

    def test_nonnegative_estimators_reject_ordinal_unknown_encoding(self):
        with self.assertRaisesRegex(ValueError, "unseen categories.*non-negative"):
            make_preprocessor(
                self.numeric, self.categorical, True, mode="nonnegative",
                options={"encoding": "ordinal"},
            )

    def test_chi_square_selection_checks_nonnegative_values_and_preserves_names(self):
        positive = make_feature_selector({"method": "k_best", "k": 1, "score": "chi2"}, "classification")
        self.assertEqual(positive.fit_transform(np.array([[0, 1], [1, 0], [0, 2], [3, 0]]), [0, 0, 1, 1]).shape, (4, 1))
        self.assertEqual(positive.get_feature_names_out(["a", "b"]).shape, (1,))
        with self.assertRaisesRegex(ValueError, "Chi-square.*nonnegative"):
            positive.fit(np.array([[0, 1], [-1, 0], [1, 1], [2, 0]]), [0, 0, 1, 1])

    def test_false_positive_filters_use_p_value_scores_and_validate_alpha(self):
        matrix = np.array([[0, 10], [1, 9], [2, 8], [3, 7], [4, 6], [5, 5]], dtype=float)
        target = np.array([0, 0, 0, 1, 1, 1])
        for method in ("fpr", "fdr", "fwe"):
            selector = make_feature_selector({"method": method, "alpha": 0.05, "score": "f"}, "classification")
            self.assertEqual(selector.fit_transform(matrix, target).shape[0], len(target))
        for settings, task in (
            ({"method": "fdr", "score": "mutual_info"}, "classification"),
            ({"method": "k_best", "score": "chi2", "k": 1}, "regression"),
            ({"method": "fpr", "alpha": 0}, "classification"),
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                make_feature_selector(settings, task)

    def test_rfe_and_embedded_selector_fit_counts_match_their_native_estimators(self):
        from sklearn.ensemble import ExtraTreesClassifier
        from sklearn.svm import LinearSVC
        from core.common.optimization import estimated_total_model_fits, feature_selection_fit_units, model_fit_costs

        rng = np.random.default_rng(29)
        matrix = rng.normal(size=(40, 10))
        target = np.tile([0, 1], 20)
        rfe = make_feature_selector(
            {"method": "rfe", "max_features": 3, "step": 0.5}, "classification", random_state=29,
        )
        original_linear_fit = LinearSVC.fit
        linear_fit_calls = []

        def count_linear_fit(estimator, *args, **kwargs):
            linear_fit_calls.append(1)
            return original_linear_fit(estimator, *args, **kwargs)

        with patch.object(LinearSVC, "fit", new=count_linear_fit):
            rfe.fit_transform(matrix, target)
        self.assertEqual(len(linear_fit_calls), 3)
        self.assertEqual(feature_selection_fit_units({"method": "rfe", "max_features": 3, "step": 0.5}, 10), 3)

        embedded = make_feature_selector(
            {"method": "select_from_model", "max_features": 3}, "classification", random_state=29,
        )
        original_trees_fit = ExtraTreesClassifier.fit
        tree_fit_calls = []

        def count_trees_fit(estimator, *args, **kwargs):
            tree_fit_calls.append(1)
            return original_trees_fit(estimator, *args, **kwargs)

        with patch.object(ExtraTreesClassifier, "fit", new=count_trees_fit):
            embedded.fit_transform(matrix, target)
        self.assertEqual(len(tree_fit_calls), 1)
        self.assertEqual(len(embedded.estimator_.estimators_), 32)
        self.assertEqual(feature_selection_fit_units({"method": "select_from_model"}, 10), 32)

        costs = model_fit_costs(
            ["decision_tree_clf"], {"decision_tree_clf": {"id": "decision_tree_clf"}},
            feature_selection={"method": "rfe", "max_features": 3, "step": 0.5}, feature_count=10,
        )
        self.assertEqual(estimated_total_model_fits(["decision_tree_clf"], 2, fit_costs=costs), 8)
        nested_search = {
            "method": "grid_search", "cv": 3, "n_iter": 10,
            "parameter_spaces": {"decision_tree_clf": {"max_depth": [2, 3]}},
        }
        self.assertEqual(estimated_total_model_fits(
            ["decision_tree_clf"], 2, optimization=nested_search, fit_costs=costs,
        ), 56)
        no_signal = make_feature_selector({"method": "fpr", "alpha": 0.001}, "classification")
        with self.assertRaisesRegex(ValueError, "retained no features"):
            no_signal.fit(np.arange(18, dtype=float).reshape(6, 3), np.array([0, 1, 0, 1, 0, 1]))


if __name__ == "__main__":
    unittest.main()
