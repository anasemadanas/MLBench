"""Central classification of intrinsic and configuration-driven estimator cost."""

HIGH_COST_WARNING_FIT_UNITS = 500
INTRINSICALLY_EXPENSIVE = frozenset({"gaussian_process_clf", "gaussian_process_reg"})
CONFIGURATION_DEPENDENT = frozenset({
    "svm", "nu_svc", "svr", "nu_svr", "one_class_svm",
    "logistic_regression", "knn", "knn_reg", "radius_neighbors_clf", "radius_neighbors_reg",
    "random_forest_clf", "random_forest_reg", "extra_trees_clf", "extra_trees_reg",
    "bagging_clf", "bagging_reg", "adaboost_clf", "adaboost_reg",
    "gradient_boosting_clf", "gradient_boosting_reg", "xgboost_clf", "xgboost_reg",
    "lightgbm_clf", "lightgbm_reg", "catboost_clf", "catboost_reg", "hist_gradient_boosting_clf",
    "ebm_clf", "ebm_reg",
    "hist_gradient_boosting_reg", "voting_clf", "voting_reg", "stacking_clf",
    "stacking_reg", "mlp_clf", "mlp_reg", "ransac_reg", "theil_sen_reg",
    "polynomial_reg", "quantile_reg", "linear_svc", "linear_svr",
    "ridge_classifier_cv", "pls_regression", "ard_regression", "orthogonal_matching_pursuit_cv",
    # Pairwise, graph, iterative, and high-cardinality-cost unsupervised work.
    "agglomerative", "dbscan", "spectral_clustering", "bisecting_kmeans", "gaussian_mixture",
    "bayesian_gaussian_mixture", "kmeans", "minibatch_kmeans", "mean_shift",
    "optics", "hdbscan", "kernel_pca", "incremental_pca", "pca", "fast_ica",
    "hdbscan_external", "fuzzy_cmeans", "pyclustering_cure", "pyclustering_rock", "pyclustering_bang",
    "truncated_svd", "tsne", "umap", "opentsne", "pacmap", "nmf", "one_class_svm",
    "affinity_propagation", "factor_analysis", "gaussian_random_projection",
    "sparse_random_projection", "dictionary_learning", "minibatch_dictionary_learning",
    "isomap", "locally_linear_embedding", "elliptic_envelope", "sgd_one_class_svm",
    "local_outlier_factor", "isolation_forest",
    "pyod_hbos", "pyod_ecod", "pyod_cblof", "pyod_abod", "pyod_loda", "pyod_knn", "pyod_pca", "pyod_inne",
    # Graph propagation and epoch/step-controlled learning.
    "label_propagation", "label_spreading", "self_training",
    "linear_autoencoder", "linear_contrastive", "q_learning", "sarsa",
    "expected_sarsa", "double_q_learning", "monte_carlo_control", "n_step_sarsa",
    "dyna_q",
})
_EXPLANATIONS = {
    "gaussian_process_clf": "Dense kernel storage grows quadratically with rows; fitting work is approximately cubic and multiplies with multiclass strategy and optimizer restarts.",
    "gaussian_process_reg": "Dense kernel storage grows quadratically with rows; fitting work is approximately cubic and multiplies with optimizer restarts.",
}
_CONFIGURATION_EXPLANATIONS = {
    "logistic_regression": "Solver='auto' may select newton-cholesky; its dense Hessian storage grows quadratically with transformed feature count and class count.",
    "knn": "Neighbor search and retained training data work grow with row count and transformed feature count; brute-force queries can be especially costly.",
    "knn_reg": "Neighbor search and retained training data work grow with row count and transformed feature count; brute-force queries can be especially costly.",
    "radius_neighbors_clf": "Radius queries can require quadratic pair storage and distance work; the backend applies a hard pre-fit guard.",
    "radius_neighbors_reg": "Radius queries can require quadratic pair storage and distance work; the backend applies a hard pre-fit guard.",
    "agglomerative": "Pairwise distances and linkage can grow quadratically with rows; the backend bounds pairwise workload before fitting.",
    "bisecting_kmeans": "Repeated cluster bisections multiply work by row count, transformed width, cluster count, and inner K-Means iterations.",
    "dbscan": "Dense neighborhoods can require quadratic distance work and retained neighbor storage; the backend bounds worst-case pairwise work.",
    "spectral_clustering": "Affinity storage grows quadratically and eigensolver work can grow cubically with rows; the backend applies pairwise and operation limits.",
    "gaussian_mixture": "Expectation-maximization work grows with rows, component count, feature covariance size, and iterations.",
    "bayesian_gaussian_mixture": "Variational mixture work grows with rows, component count, feature covariance size, and iterations.",
    "kmeans": "Work grows with rows, transformed width, cluster count, initialization count, and iterations.",
    "minibatch_kmeans": "Work grows with rows, transformed width, cluster count, and iterations; larger batches increase temporary storage.",
    "mean_shift": "Bandwidth estimation and neighborhood updates can approach quadratic row work; the backend bounds the conservative estimate.",
    "optics": "Reachability and neighborhood work can approach quadratic growth with rows; resource limits apply before fitting.",
    "hdbscan": "Hierarchy construction and neighborhood storage can grow sharply with row count and density.",
    "hdbscan_external": "External HDBSCAN hierarchy construction and neighborhood storage can grow sharply with row count and density; its min_samples default semantics differ from scikit-learn HDBSCAN.",
    "fuzzy_cmeans": "Fuzzy C-Means stores dense row-by-cluster membership and distance matrices and repeats membership updates up to max_iter.",
    "pyclustering_cure": "CURE repeatedly merges clusters and updates representative points; the selected Python implementation can require quadratic row work.",
    "pyclustering_rock": "ROCK builds epsilon-neighborhood links and updates cluster links; the selected Python implementation can require quadratic row work.",
    "pyclustering_bang": "BANG partitions feature space into grid levels; grid work and result complexity increase with transformed dimensions and levels.",
    "kernel_pca": "Kernel construction requires pairwise storage and dense decomposition can grow cubically with rows.",
    "incremental_pca": "IncrementalPCA bounds estimator working batches, but the current application still holds the parsed and preprocessed dataset and the complete embedding in memory.",
    "pca": "SVD or covariance decomposition work grows with sample count, transformed width, and retained components.",
    "fast_ica": "FastICA repeats whitening and component updates across samples, features, and convergence iterations.",
    "truncated_svd": "Randomized or ARPACK decomposition work grows with matrix width, components, oversampling, and power iterations.",
    "polynomial_reg": "Dense polynomial expansion can grow combinatorially with transformed input width and degree; the backend checks expanded memory and work before fitting.",
    "quantile_reg": "Linear-programming work and dense design-matrix memory grow with rows, transformed width, iterations, and search repeats.",
    "linear_svc": "Solver work varies with rows, transformed width, classes, loss, and iteration limits.",
    "linear_svr": "Solver work varies with rows, transformed width, loss, and iteration limits.",
    "ridge_classifier_cv": "Cross-validation is nested inside each outer training fit and multiplies with the number of alpha candidates.",
    "pls_regression": "PLS repeatedly decomposes cross-covariance matrices; work grows with rows, feature/target width, and latent components.",
    "ard_regression": "ARD updates a dense feature covariance system iteratively; memory grows quadratically with transformed feature count.",
    "orthogonal_matching_pursuit_cv": "Cross-validated sparse model selection repeats orthogonal decompositions across folds and feature-count candidates.",
    "affinity_propagation": "Message passing stores dense pairwise similarities and iterates over all sample pairs.",
    "factor_analysis": "Iterative latent covariance estimation allocates feature covariance work and repeats with component count and iterations.",
    "gaussian_random_projection": "Automatic JL dimension and the dense random projection matrix can grow with rows, epsilon, and transformed width.",
    "sparse_random_projection": "Projection output and optional inverse components scale with rows, transformed width, and requested JL dimensions.",
    "dictionary_learning": "Dictionary optimization and sparse coding repeat across samples, components, and fit/transform iterations.",
    "minibatch_dictionary_learning": "Mini-batching limits estimator update batches but total fitting, transform work, and the application dataset remain in memory.",
    "isomap": "Neighborhood graph, shortest paths, and spectral embedding require quadratic sample storage and potentially cubic work.",
    "locally_linear_embedding": "Neighborhood graph construction and local dense eigensystems scale with rows, neighbors, and component count.",
    "elliptic_envelope": "Robust covariance estimation uses dense feature covariance operations and iterative subset fitting.",
    "sgd_one_class_svm": "Optimization work scales with rows, transformed features, epochs, and convergence behavior.",
    "tsne": "Embedding optimization repeats neighborhood/gradient work; exact mode and larger iteration counts cost substantially more.",
    "umap": "Approximate neighborhood graph construction and stochastic low-dimensional optimization scale with rows, features, neighbors, and epochs; Numba may compile on the first fit.",
    "opentsne": "Neighbor construction and repeated t-SNE gradient optimization scale with rows, neighborhood size, embedding dimensions, and iterations.",
    "pacmap": "Neighbor-pair construction and staged optimization use FAISS CPU indexes plus near/mid-near/further pair updates.",
    "nmf": "Iterative factorization work grows with rows, transformed width, component count, and iteration count.",
    "one_class_svm": "Nonlinear kernels can require quadratic pairwise work and storage as rows grow.",
    "local_outlier_factor": "Neighbor search can approach quadratic work and memory, especially with brute-force metrics.",
    "isolation_forest": "Training and retained trees grow with estimator count and sampled rows.",
    "label_propagation": "The RBF graph uses dense pairwise affinity and repeated propagation; the backend applies graph work and memory limits.",
    "label_spreading": "The RBF graph uses dense pairwise affinity and repeated propagation; the backend applies graph work and memory limits.",
    "self_training": "Each pseudo-label round may refit the configured Random Forest; workload scales with base tree count, max_iter, feature count, and dataset size.",
    "linear_autoencoder": "Training repeats matrix operations for every epoch and retains per-epoch loss values.",
    "linear_contrastive": "Training repeats positive/negative pair operations for every epoch and retains per-epoch loss values.",
    "q_learning": "Agent work is bounded by training plus evaluation episodes times maximum steps; the server enforces a five-million-step request cap.",
    "sarsa": "Agent work is bounded by training plus evaluation episodes times maximum steps; the server enforces a five-million-step request cap.",
    "expected_sarsa": "Agent work is bounded by training plus evaluation episodes times maximum steps; exploration distributions are discrete and the server enforces a five-million-work-unit request cap.",
    "double_q_learning": "Two state-action tables are bounded by the finite GridWorld and share the five-million-work-unit request cap.",
    "monte_carlo_control": "One bounded episode of state-action-reward history is retained at a time; the server enforces the five-million-work-unit request cap.",
    "n_step_sarsa": "At most n_step transitions are buffered per agent; n_step is capped at 100 and total work is capped at five million units.",
    "dyna_q": "The deterministic GridWorld model is bounded by its finite state-action table; planning_steps is capped at 20 and planning updates count against the five-million-work-unit cap.",
}

ADVANCED_INPUT_REQUIREMENTS = frozenset({"svm", "nu_svc", "svr", "nu_svr"})


def cost_metadata(algorithm_id):
    advanced_inputs = ([{
        "parameter": "kernel",
        "value": "precomputed",
        "label": "Advanced input: precomputed kernel matrix",
        "explanation": "Requires explicit kernel_id and kernel::<sample-id> columns; no ordinary feature preprocessing is applied.",
        "requires_workload_confirmation": True,
    }] if algorithm_id in ADVANCED_INPUT_REQUIREMENTS else [])
    if algorithm_id in INTRINSICALLY_EXPENSIVE:
        return {
            "level": "intrinsic",
            "high_cost": True,
            "explicit_selection_required": True,
            "exclude_from_automatic_selection": True,
            "requires_workload_confirmation": True,
            "warning_fit_units": HIGH_COST_WARNING_FIT_UNITS,
            "explanation": _EXPLANATIONS[algorithm_id],
            "advanced_input_requirements": advanced_inputs,
        }
    if algorithm_id in CONFIGURATION_DEPENDENT:
        return {
            "level": "configuration_dependent",
            "high_cost": False,
            "explicit_selection_required": False,
            "exclude_from_automatic_selection": False,
            "requires_workload_confirmation": False,
            "warning_fit_units": HIGH_COST_WARNING_FIT_UNITS,
            "explanation": _CONFIGURATION_EXPLANATIONS.get(
                algorithm_id,
                "Work can rise substantially with row count, model size, optimizer settings, repeats, or search candidates.",
            ),
            "advanced_input_requirements": advanced_inputs,
        }
    return {
        "level": "ordinary", "high_cost": False,
        "explicit_selection_required": False,
        "exclude_from_automatic_selection": False,
        "requires_workload_confirmation": False,
        "warning_fit_units": HIGH_COST_WARNING_FIT_UNITS,
        "explanation": "",
        "advanced_input_requirements": advanced_inputs,
    }


def variant_cost_metadata(algorithm_id, parameter, value, algorithm_metadata=None):
    """Return authoritative cost status for one exposed native option.

    Most variants inherit their estimator's cost class. Keep the few options
    with distinct scaling behavior explicit so every UI can render them without
    embedding estimator-specific rules.
    """
    metadata = algorithm_metadata or cost_metadata(algorithm_id)
    level = metadata["level"]
    explanation = metadata.get("explanation", "")
    if algorithm_id == "logistic_regression" and parameter == "solver" and value in ("auto", "newton-cholesky"):
        level = "configuration_dependent"
        explanation = (
            "This solver may allocate a dense Hessian whose memory grows quadratically "
            "with transformed feature count and class count."
        )
    elif algorithm_id in {"svm", "nu_svc", "svr", "nu_svr", "one_class_svm"} and parameter == "kernel" and value in ("rbf", "poly", "sigmoid"):
        level = "configuration_dependent"
        explanation = "Nonlinear kernels can require quadratic pairwise work and storage as sample count grows."
    elif algorithm_id in {"knn", "knn_reg"} and parameter == "algorithm" and value == "brute":
        level = "configuration_dependent"
        explanation = "Brute-force neighbor queries compare samples directly and can grow quadratically with row count."
    return {
        "parameter": parameter,
        "value": value,
        "level": level,
        "explanation": explanation,
        "requires_workload_confirmation": bool(metadata.get("requires_workload_confirmation")),
        "exclude_from_automatic_selection": bool(metadata.get("exclude_from_automatic_selection")),
    }
