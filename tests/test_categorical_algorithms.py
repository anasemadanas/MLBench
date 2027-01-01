import unittest

import numpy as np
import pandas as pd

from algorithms.supervised.classification.categorical_id3 import CategoricalID3Classifier
from algorithms.supervised.classification.categorical_naive_bayes import CategoricalNaiveBayes


class CategoricalID3Tests(unittest.TestCase):
    def test_uses_multiway_entropy_split(self):
        X = pd.DataFrame({"color": ["red", "blue", "green", "yellow"]})
        y = ["yes", "no", "yes", "no"]
        model = CategoricalID3Classifier().fit(X, y)
        self.assertEqual(model.tree_["feature"], 0)
        self.assertEqual(len(model.tree_["branches"]), 4)
        self.assertEqual(model.predict(X).tolist(), y)

    def test_unseen_and_missing_values_are_safe(self):
        X = pd.DataFrame({"weather": ["sun", "sun", "rain", None]})
        y = ["yes", "yes", "no", "no"]
        model = CategoricalID3Classifier().fit(X, y)
        predictions = model.predict(pd.DataFrame({"weather": ["snow", None]}))
        probabilities = model.predict_proba(pd.DataFrame({"weather": ["snow", None]}))
        self.assertEqual(predictions.tolist(), ["no", "no"])
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1))
        self.assertTrue(np.isfinite(probabilities).all())


class CategoricalNaiveBayesTests(unittest.TestCase):
    def test_laplace_smoothing_and_unseen_values(self):
        X = pd.DataFrame({"token": ["x", "x", "y"]})
        y = ["N", "N", "Y"]
        model = CategoricalNaiveBayes(alpha=1.0).fit(X, y)
        self.assertEqual(model.display_name, "Custom Categorical Naive Bayes")
        probabilities = model.predict_proba(pd.DataFrame({"token": ["x", "unseen"]}))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(np.allclose(probabilities.sum(axis=1), 1))
        # Orange Laplace smoothing forms P(class | category), then combines
        # the evidence ratios against the smoothed class priors.
        self.assertAlmostEqual(probabilities[0, 0], 0.75)
        self.assertAlmostEqual(probabilities[1, 0], 0.5)

        stronger_smoothing = CategoricalNaiveBayes(alpha=2.0).fit(X, y)
        self.assertNotAlmostEqual(
            probabilities[0, 0],
            stronger_smoothing.predict_proba(pd.DataFrame({"token": ["x"]}))[0, 0],
        )

    def test_missing_categories_and_invalid_alpha(self):
        X = pd.DataFrame({"category": ["a", None, "b", None]})
        y = [0, 0, 1, 1]
        model = CategoricalNaiveBayes(alpha=0.5).fit(X, y)
        self.assertTrue(np.isfinite(model.predict_proba(pd.DataFrame({"category": [None, "new"]}))).all())
        with self.assertRaisesRegex(ValueError, "alpha"):
            CategoricalNaiveBayes(alpha=0).fit(X, y)


if __name__ == "__main__":
    unittest.main()
