import unittest
import io
import json
from unittest.mock import patch
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from benchmark import run_benchmark
from core.discovery import discover

class KNNNullableRegressionTests(unittest.TestCase):
    def test_knn_regression_api_uses_nullable_metric_parameters(self):
        from app import app
        import dataset_store
        client = app.test_client()
        data = 'x,target\n' + ''.join(f'{i},{2 * i}\n' for i in range(40))
        upload = client.post('/api/preview', data={'dataset': (io.BytesIO(data.encode()), 'knn.csv')})
        self.assertEqual(upload.status_code, 200, upload.get_json())
        dataset_id = upload.get_json()['dataset_id']
        self.addCleanup(dataset_store.remove_dataset, dataset_id)
        config = {'task': 'regression', 'roles': {'x': 'num', 'target': 'target_reg'},
                  'algorithms': ['knn_reg'], 'algorithm_params': {'knn_reg': {'metric_params': None}},
                  'evaluation_method': 'holdout', 'test_size': 0.25}
        original = KNeighborsRegressor.fit
        seen = []
        def capture(estimator, X, y, *args, **kwargs):
            seen.append(estimator.metric_params)
            return original(estimator, X, y, *args, **kwargs)
        with patch.object(KNeighborsRegressor, 'fit', capture):
            result = client.post('/api/benchmark', data={'dataset_id': dataset_id, 'config': json.dumps(config)})
        self.assertEqual(result.status_code, 200, result.get_data(as_text=True))
        self.assertEqual(result.get_json()['models'][0]['status'], 'success')
        self.assertEqual(seen, [None])

    def test_knn_regression_search_keeps_native_metric_params(self):
        frame = pd.DataFrame({'x': range(40), 'value': [float(x * 2) for x in range(40)]})
        config = {'task': 'regression', 'roles': {'x': 'num', 'value': 'target_reg'},
                  'algorithms': ['knn_reg'], 'algorithm_params': {'knn_reg': {'metric_params': None}},
                  'evaluation_method': 'holdout', 'test_size': 0.25,
                  'optimization': {'method': 'grid_search', 'cv': 2,
                                   'parameter_spaces': {'knn_reg': {'n_neighbors': [2, 3]}}}}
        fits = []
        original = KNeighborsRegressor.fit
        def capture(estimator, X, y, *args, **kwargs):
            fits.append(estimator.metric_params)
            return original(estimator, X, y, *args, **kwargs)
        with patch.object(KNeighborsRegressor, 'fit', capture):
            model = run_benchmark(frame, config)['models'][0]
        self.assertEqual(model['status'], 'success', model)
        self.assertGreater(len(fits), 1)
        self.assertTrue(all(value is None for value in fits))

    def test_knn_classifier_and_regression_variants_fit_with_native_null(self):
        frame = pd.DataFrame({'x': range(40), 'z': [x % 7 for x in range(40)],
                              'label': ['a' if x % 2 else 'b' for x in range(40)],
                              'value': [float(x * 2) for x in range(40)]})
        for task, algorithm, target, cls in [('classification', 'knn', 'label', KNeighborsClassifier),
                                             ('regression', 'knn_reg', 'value', KNeighborsRegressor)]:
            with self.subTest(task=task):
                fits = []
                original = cls.fit
                def capture(estimator, X, y, *args, **kwargs):
                    fits.append((estimator.algorithm, estimator.metric_params, X.copy()))
                    return original(estimator, X, y, *args, **kwargs)
                config = {'task': task, 'roles': {'x': 'num', 'z': 'num', target: 'target_clf' if task == 'classification' else 'target_reg'},
                          'algorithms': [algorithm], 'algorithm_params': {algorithm: {'metric_params': None}},
                          'algorithm_instances': [{'instance_id': 'cfg_knn_' + mode, 'algorithm_id': algorithm,
                                                   'label': mode, 'parameters': {'algorithm': mode, 'metric_params': None}}
                                                  for mode in ['ball_tree', 'kd_tree', 'brute']],
                          'evaluation_method': 'holdout', 'test_size': 0.25}
                with patch.object(cls, 'fit', capture):
                    models = run_benchmark(frame, config)['models']
                self.assertEqual(len(models), 4)
                self.assertTrue(all(model['status'] == 'success' for model in models), models)
                self.assertEqual([item[0] for item in fits], ['auto', 'ball_tree', 'kd_tree', 'brute'])
                self.assertTrue(all(item[1] is None for item in fits))
                for item in fits[1:]:
                    self.assertTrue((item[2] == fits[0][2]).all())
                config['algorithm_params'][algorithm]['metric_params'] = ''
                config['algorithm_instances'] = []
                with patch.object(cls, 'fit') as fit:
                    models = run_benchmark(frame, config)['models']
                    self.assertEqual(models[0]['status'], 'error')
                    self.assertIn('metric_params', models[0]['error'])
                    fit.assert_not_called()

if __name__ == '__main__':
    unittest.main()
