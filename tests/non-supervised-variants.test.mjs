import test from 'node:test';
import assert from 'node:assert/strict';
import { selectableParameterVariants, createAlgorithmVariantInstance, removeAlgorithmVariantInstance, renderAlgorithmFamilies } from '../static/js/utils/algorithm-selection.mjs';
import { estimateNonSupervisedWorkload } from '../static/js/utils/workload-estimate.mjs';

const algorithm = (id, parameters, schema) => ({ id, name: id, paradigm: 'unsupervised', category: 'clustering', parameters, parameter_schema: schema });

test('non-supervised native options are selectable variant entries', () => {
  const kmeans = algorithm('kmeans', { algorithm: 'lloyd', init: 'k-means++' }, {
    algorithm: { type: 'string', default: 'lloyd', label: 'Center update algorithm', options: ['lloyd', 'elkan'] },
    init: { type: 'string', default: 'k-means++', label: 'Initialization', options: ['k-means++', 'random'] },
  });
  const variants = selectableParameterVariants(kmeans);
  assert.deepEqual(variants.map(({ parameter, value }) => [parameter, value]), [
    ['algorithm', 'lloyd'], ['algorithm', 'elkan'], ['init', 'random'],
  ]);
  const instance = createAlgorithmVariantInstance(kmeans, 'algorithm', 'elkan', () => 'cfg_elkan01');
  assert.equal(instance.parameters.algorithm, 'elkan');
  assert.equal(instance.algorithm_id, 'kmeans');
  assert.deepEqual(removeAlgorithmVariantInstance([instance], instance.selection_variant_key), []);
  const container = { dataset: {}, addEventListener() {}, querySelectorAll() { return []; }, innerHTML: '' };
  renderAlgorithmFamilies(container, [kmeans], { paradigm: 'unsupervised', selected: ['kmeans'], allowDuplication: true });
  assert.match(container.innerHTML, /data-selection-variant/);
  assert.match(container.innerHTML, /Elkan/);
  assert.match(container.innerHTML, /data-duplicate-configuration/);
});

test('non-supervised workload estimate includes active independent instances', () => {
  const estimator = algorithm('kmeans', { n_clusters: 2, max_iter: 10, n_init: 1 }, {});
  const base = estimateNonSupervisedWorkload({ algorithms: [estimator], selected: ['kmeans'], rows: 20, features: 2 });
  const both = estimateNonSupervisedWorkload({ algorithms: [estimator], selected: ['kmeans'], rows: 20, features: 2,
    algorithmInstances: [{ instance_id: 'cfg_elkan01', algorithm_id: 'kmeans', parameters: { n_clusters: 2, max_iter: 20 } }] });
  assert.equal(both.contributors.length, 2);
  assert.ok(both.operations > base.operations);
});

test('custom-only configuration estimate does not require default selection', () => {
  const estimator = algorithm('kmeans', { n_clusters: 2 }, {});
  const result = estimateNonSupervisedWorkload({ algorithms: [estimator], rows: 20, features: 2,
    algorithmInstances: [{ instance_id: 'cfg_elkan01', algorithm_id: 'kmeans', parameters: { n_clusters: 2 } }] });
  assert.equal(result.contributors.length, 1);
});

test('conditional NMF beta-loss variants select a compatible native solver', () => {
  const nmf = { id: 'nmf', name: 'NMF', paradigm: 'unsupervised', category: 'dimensionality_reduction',
    parameters: { solver: 'cd', beta_loss: 'frobenius' },
    parameter_schema: {
      solver: { type: 'string', default: 'cd', options: ['cd', 'mu'] },
      beta_loss: { type: 'string', default: 'frobenius', options: ['frobenius', 'kullback-leibler', 'itakura-saito'], requires: { solver: ['mu'] } },
    } };
  const variant = selectableParameterVariants(nmf).find((item) => item.parameter === 'beta_loss' && item.value === 'kullback-leibler');
  assert.ok(variant);
  const instance = createAlgorithmVariantInstance(nmf, variant.parameter, variant.value, () => 'cfg_nmf0001');
  assert.equal(instance.parameters.solver, 'mu');
  assert.equal(instance.parameters.beta_loss, 'kullback-leibler');
  const container = { innerHTML: '' };
  renderAlgorithmFamilies(container, [nmf], { paradigm: 'unsupervised', category: 'dimensionality_reduction' });
  assert.match(container.innerHTML, /Compatibility setting applied automatically: solver = mu/i);
});

test('PCA-family and approved new estimators have nonzero bounded operation and memory estimates', () => {
  const algorithms = [
    algorithm('pca', { n_components: 3, svd_solver: 'randomized', n_oversamples: 4, iterated_power: 3 }, {}),
    algorithm('fast_ica', { n_components: 3, max_iter: 17 }, {}),
    algorithm('truncated_svd', { n_components: 3, n_iter: 4 }, {}),
    algorithm('incremental_pca', { n_components: 3, batch_size: 8 }, {}),
    algorithm('bisecting_kmeans', { n_clusters: 4, n_init: 2, max_iter: 20 }, {}),
  ];
  for (const item of algorithms) {
    const result = estimateNonSupervisedWorkload({ algorithms: [item], selected: [item.id], rows: 40, features: 6,
      taskType: item.id === 'bisecting_kmeans' ? 'clustering' : 'dimensionality_reduction' });
    assert.ok(result.operations > 0, item.id);
    assert.ok(result.pairwiseBytes > 0, item.id);
    assert.equal(result.contributors[0].algorithm_id, item.id);
  }
});

test('meaningful previously Configure-only native settings surface as direct variants', () => {
  for (const [id, name, options] of [
    ['linear_svc', 'multi_class', ['ovr', 'crammer_singer']],
    ['tweedie_reg', 'link', ['auto', 'identity', 'log']],
    ['nearest_centroid', 'metric', ['euclidean', 'manhattan']],
    ['lda', 'covariance_estimator', ['none', 'ledoit_wolf', 'oas', 'empirical']],
    ['bisecting_kmeans', 'bisecting_strategy', ['biggest_inertia', 'largest_cluster']],
  ]) {
    const item = { id, name: id, paradigm: id === 'bisecting_kmeans' ? 'unsupervised' : 'supervised',
      parameters: { [name]: options[0] }, parameter_schema: { [name]: { type: 'string', label: name, options } } };
    const variants = selectableParameterVariants(item).filter((variant) => variant.parameter === name);
    assert.deepEqual(variants.map((variant) => variant.value), options);
  }
});

