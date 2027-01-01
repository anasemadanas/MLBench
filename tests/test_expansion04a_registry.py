import unittest
from core.discovery import discover

EXPECTED = {
    'extra_tree_clf': 'classification', 'perceptron': 'classification',
    'nearest_centroid': 'classification', 'radius_neighbors_clf': 'classification',
    'extra_tree_reg': 'regression', 'radius_neighbors_reg': 'regression',
    'poisson_reg': 'regression', 'gamma_reg': 'regression', 'tweedie_reg': 'regression',
    'quantile_reg': 'regression', 'ransac_reg': 'regression', 'theil_sen_reg': 'regression',
}

class Expansion04ARegistryTests(unittest.TestCase):
    def test_all_new_estimators_are_discovered_selectable_with_correct_tasks(self):
        result = discover(refresh=True)
        catalog = {item['id']: item for item in result['algorithms']}
        self.assertEqual(len(catalog), len(result['algorithms']))
        self.assertEqual(set(EXPECTED) - set(catalog), set())
        for algorithm_id, task in EXPECTED.items():
            self.assertEqual(catalog[algorithm_id]['task_type'], task)
            self.assertEqual(catalog[algorithm_id]['learning_paradigm'], 'supervised')
            self.assertNotEqual(catalog[algorithm_id].get('availability'), 'unavailable')
        self.assertEqual(result['diagnostics'], [])

    def test_registry_counts_and_compatibility_alias_are_preserved(self):
        result = discover(refresh=True)
        algorithms = result['algorithms']
        self.assertEqual(len(algorithms), 110)
        self.assertEqual(sum(not item.get('compatibility_alias_of') for item in algorithms), 109)
        aliases = [item for item in algorithms if item.get('compatibility_alias_of')]
        self.assertEqual([(item['id'], item['compatibility_alias_of']) for item in aliases], [('decision_tree_id3', 'decision_tree_clf')])
