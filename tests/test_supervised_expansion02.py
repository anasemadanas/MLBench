import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import make_classification, make_regression

from core.common.optimization import model_fit_units
from core.discovery import discover, load_algorithm
from core.execution.supervised_factory import create_builtin_model
from core.common.resource_limits import bound_estimator_jobs
from core.parameter_validation import validate_algorithm_parameters, validate_parameter_grid


class SupervisedExpansion02Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.algorithms = {item["id"]: item for item in discover(refresh=True)["algorithms"]}
        cls.x_clf, cls.y_clf = make_classification(
            n_samples=48, n_features=6, n_informative=4, n_redundant=0,
            random_state=42,
        )
        cls.x_reg, cls.y_reg = make_regression(
            n_samples=48, n_features=6, noise=0.1, random_state=42,
        )

    def test_ensemble_component_choices_are_bounded_and_validated(self):
        metadata = self.algorithms["voting_clf"]
        valid = validate_algorithm_parameters(metadata, {
            "base_estimators": ["logistic_regression", "decision_tree_clf"],
            "weights": [0.25, 0.75],
        })
        estimator, _ = create_builtin_model("voting_clf", "classification", valid)
        self.assertEqual([name for name, _ in estimator.estimators], valid["base_estimators"])
        estimator.fit(self.x_clf, self.y_clf)
        self.assertEqual(estimator.predict(self.x_clf[:3]).shape, (3,))

        for components in (["logistic_regression"], ["logistic_regression", "logistic_regression"],
                           ["unknown", "naive_bayes"]):
            with self.subTest(components=components), self.assertRaises(ValueError):
                validate_algorithm_parameters(metadata, {"base_estimators": components})
        with self.assertRaisesRegex(ValueError, "one finite non-negative value per selected"):
            validate_algorithm_parameters(metadata, {
                "base_estimators": ["logistic_regression", "decision_tree_clf"], "weights": [1.0, 2.0, 3.0],
            })
        with self.assertRaisesRegex(ValueError, "only valid when 'base_estimators'"):
            validate_algorithm_parameters(metadata, {
                "base_estimators": ["logistic_regression", "decision_tree_clf"], "n_estimators": 12,
            })

    def test_linear_families_copy_x_reaches_native_estimator(self):
        for algorithm_id in ("linear_regression", "ridge_regression", "lasso", "elastic_net"):
            with self.subTest(algorithm=algorithm_id):
                params = validate_algorithm_parameters(self.algorithms[algorithm_id], {"copy_X": False})
                estimator, _ = create_builtin_model(algorithm_id, "regression", params)
                self.assertIs(estimator.get_params(deep=False)["copy_X"], False)
                estimator.fit(self.x_reg, self.y_reg)

    def test_stacking_custom_bases_and_final_estimator_fit(self):
        for algorithm_id, task, x, y, parameters in [
            ("stacking_clf", "classification", self.x_clf, self.y_clf, {
                "base_estimators": ["logistic_regression", "naive_bayes"],
                "final_estimator": "decision_tree_clf", "cv": 2,
            }),
            ("stacking_reg", "regression", self.x_reg, self.y_reg, {
                "base_estimators": ["linear_regression", "knn_reg"],
                "final_estimator": "decision_tree_reg", "n_neighbors": 3, "cv": 2,
            }),
        ]:
            with self.subTest(algorithm=algorithm_id):
                metadata = self.algorithms[algorithm_id]
                effective = validate_algorithm_parameters(metadata, parameters, {"training_samples": len(y)})
                _, module = load_algorithm(algorithm_id)
                model, scale = module.create_model_with_context(
                    effective, [f"x{i}" for i in range(self.x_clf.shape[1])], [], {},
                )
                bound_estimator_jobs(model)
                model.fit(pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])]), y)
                self.assertFalse(scale)
                self.assertEqual([name for name, _ in model.estimators], effective["base_estimators"])
                self.assertEqual(type(model.final_estimator).__name__,
                                 "DecisionTreeClassifier" if task == "classification" else "DecisionTreeRegressor")
                self.assertEqual(model.predict(pd.DataFrame(x[:3], columns=[f"x{i}" for i in range(x.shape[1])])).shape, (3,))

    def test_voting_regressor_uses_selected_native_components(self):
        parameters = validate_algorithm_parameters(self.algorithms["voting_reg"], {
            "base_estimators": ["linear_regression", "knn_reg"], "weights": [0.4, 0.6], "n_neighbors": 3,
        })
        model, _ = create_builtin_model("voting_reg", "regression", parameters)
        self.assertEqual([name for name, _ in model.estimators], parameters["base_estimators"])
        model.fit(self.x_reg, self.y_reg)
        np.testing.assert_equal(model.predict(self.x_reg[:3]).shape, (3,))

    def test_native_voting_weights_remain_searchable(self):
        params = validate_algorithm_parameters(self.algorithms["voting_clf"], {
            "base_estimators": ["logistic_regression", "naive_bayes"],
        })
        model, _ = create_builtin_model("voting_clf", "classification", params)
        search = GridSearchCV(model, {
            "weights": [[1.0, 1.0], [0.5, 1.5]],
        }, cv=2, n_jobs=1, error_score="raise")
        search.fit(self.x_clf, self.y_clf)
        self.assertIn(search.best_params_["weights"], ([1.0, 1.0], [0.5, 1.5]))

    def test_lda_and_qda_covariance_choices_construct_and_fit(self):
        for algorithm_id, solver in (("lda", "lsqr"), ("lda", "eigen"), ("qda", "eigen")):
            with self.subTest(algorithm=algorithm_id, solver=solver):
                params = validate_algorithm_parameters(self.algorithms[algorithm_id], {
                    "solver": solver, "covariance_estimator": "oas",
                })
                model, _ = create_builtin_model(algorithm_id, "classification", params)
                self.assertEqual(type(model.covariance_estimator).__name__, "OAS")
                model.fit(self.x_clf, self.y_clf)
                self.assertEqual(model.predict(self.x_clf[:2]).shape, (2,))
        for algorithm_id, solver in (("lda", "svd"), ("qda", "svd")):
            with self.subTest(unsupported_solver=algorithm_id), self.assertRaisesRegex(ValueError, "only valid when 'solver'"):
                params = validate_algorithm_parameters(self.algorithms[algorithm_id], {
                    "solver": solver, "covariance_estimator": "oas",
                })
                create_builtin_model(algorithm_id, "classification", params)

    def test_covariance_configuration_excludes_competing_shrinkage(self):
        for algorithm_id, solver in (("lda", "eigen"), ("qda", "eigen")):
            with self.subTest(algorithm=algorithm_id), self.assertRaisesRegex(ValueError, "either covariance_estimator or nonzero shrinkage"):
                validate_algorithm_parameters(self.algorithms[algorithm_id], {
                    "solver": solver, "covariance_estimator": "oas", "shrinkage": 0.2,
                })
        with self.assertRaisesRegex(ValueError, "only valid when 'solver'"):
            validate_algorithm_parameters(self.algorithms["lda"], {"solver": "eigen", "n_components": 1})

    def test_stacking_validates_internal_fold_class_and_knn_counts(self):
        metadata = self.algorithms["stacking_clf"]
        with self.assertRaisesRegex(ValueError, "smallest class count"):
            validate_algorithm_parameters(metadata, {
                "cv": 5, "base_estimators": ["knn", "naive_bayes"], "n_neighbors": 3,
            }, {"training_samples": 40, "minimum_class_count": 4})
        with self.assertRaisesRegex(ValueError, "smallest internal stacking training partition"):
            validate_algorithm_parameters(metadata, {
                "cv": 4, "base_estimators": ["knn", "naive_bayes"], "n_neighbors": 7,
            }, {"training_samples": 8})

    def test_ensemble_search_spaces_validate_component_candidates(self):
        metadata = self.algorithms["voting_reg"]
        candidate_count = validate_parameter_grid(metadata, {
            "weights": [[1.0, 1.0, 1.0], [0.5, 1.0, 1.5]],
        })
        self.assertEqual(candidate_count, 2)
        with self.assertRaisesRegex(ValueError, "cannot tune factory-only setting.*base_estimators"):
            validate_parameter_grid(metadata, {"base_estimators": [["ridge_regression", "ridge_regression"]]})
        with self.assertRaisesRegex(ValueError, "cannot tune factory-only setting"):
            validate_parameter_grid(metadata, {
                "base_estimators": [["ridge_regression", "linear_regression"]], "n_estimators": [100, 200],
            })
        with self.assertRaisesRegex(ValueError, "cannot tune factory-only setting.*covariance_estimator"):
            validate_parameter_grid(self.algorithms["qda"], {"covariance_estimator": ["none", "oas"]})

    def test_workload_estimates_include_selected_components_and_covariance_fits(self):
        metadata = self.algorithms["stacking_clf"]
        parameters = {"cv": 2, "n_estimators": 4,
                      "base_estimators": ["random_forest_clf", "naive_bayes"]}
        self.assertEqual(model_fit_units(metadata, parameters), 16)  # (2 + 1) * (4 + 1) + meta estimator
        qda = self.algorithms["qda"]
        self.assertEqual(model_fit_units(qda, {"solver": "eigen", "covariance_estimator": "oas"}, class_count=3), 3)
        voting = self.algorithms["voting_reg"]
        self.assertEqual(model_fit_units(voting, {
            "n_estimators": 5,
            "base_estimators": ["ridge_regression", "extra_trees_reg", "knn_reg"],
        }), 7)


if __name__ == "__main__":
    unittest.main()
