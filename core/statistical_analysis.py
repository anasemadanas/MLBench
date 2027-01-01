"""Bounded SciPy inference over already-computed MLBench dataset measurements."""

from __future__ import annotations

import itertools
import inspect
import math
from typing import Any

import numpy as np
from scipy import stats

MAX_ALGORITHMS = 10
MAX_BLOCKS = 50
MAX_PAIRWISE = 45
ALPHAS = {0.01, 0.05, 0.10}
HIGHER_METRICS = {
    "accuracy", "balanced_accuracy", "precision", "recall", "f1", "f1_score", "auc", "roc_auc",
    "average_precision", "mcc", "cohen_kappa", "jaccard", "top_3_accuracy", "r2", "explained_variance",
    "silhouette", "silhouette_score", "adjusted_rand", "adjusted_rand_index", "adjusted_mutual_info",
    "adjusted_mutual_info_score", "normalized_mutual_info", "normalized_mutual_info_score", "homogeneity",
    "homogeneity_score", "completeness", "completeness_score", "v_measure", "v_measure_score",
    "fowlkes_mallows", "fowlkes_mallows_score", "rand_score", "calinski_harabasz", "calinski_harabasz_index",
    "success_rate", "average_reward", "mean_reward", "episode_reward", "explained_variance_ratio",
    "explained_variance_ratio_sum",
}
LOWER_METRICS = {
    "mse", "mean_squared_error", "rmse", "root_mean_squared_error", "mae", "mean_absolute_error",
    "median_absolute_error", "max_error", "mape", "mean_absolute_percentage_error", "mean_squared_log_error",
    "mean_pinball_loss", "log_loss", "brier_score", "brier_score_loss", "hamming_loss", "davies_bouldin",
    "davies_bouldin_index",
}
TESTS = {"wilcoxon", "paired_t", "pairwise_wilcoxon", "pairwise_t", "friedman_nemenyi"}
ALTERNATIVES = {"two-sided", "greater", "less"}


class StatisticalInputError(ValueError):
    """Invalid, unsupported, or scientifically unsafe analysis request."""


def metric_direction(metric: str) -> str | None:
    name = metric.lower()
    if name in HIGHER_METRICS:
        return "higher"
    if name in LOWER_METRICS:
        return "lower"
    return None


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clean(value: Any) -> float | None:
    return float(value) if _finite(value) else None


def _validate(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise StatisticalInputError("Analysis input must be a JSON object.")
    algorithms = payload.get("algorithms")
    if not isinstance(algorithms, list) or not 2 <= len(algorithms) <= MAX_ALGORITHMS:
        raise StatisticalInputError(f"Select 2 to {MAX_ALGORITHMS} distinct algorithms.")
    if any(not isinstance(item, str) or not item.strip() or len(item) > 120 for item in algorithms) or len(set(algorithms)) != len(algorithms):
        raise StatisticalInputError("Algorithm IDs must be non-empty, unique strings no longer than 120 characters.")
    blocks = payload.get("blocks")
    if not isinstance(blocks, list) or not 2 <= len(blocks) <= MAX_BLOCKS:
        raise StatisticalInputError(f"Provide 2 to {MAX_BLOCKS} dataset blocks. Cross-validation folds are not dataset blocks.")
    if payload.get("independence_acknowledged") is not True:
        raise StatisticalInputError("Confirm that each dataset block is an independent dataset, not a repeated run, resample, or fold of the same source.")
    metric = payload.get("metric")
    if not isinstance(metric, str) or metric_direction(metric) is None:
        raise StatisticalInputError("This metric has no registered higher/lower direction for inferential ranking. Descriptive values remain available.")
    test_name = payload.get("test")
    if test_name not in TESTS:
        raise StatisticalInputError("Select a supported statistical test.")
    if test_name in {"wilcoxon", "paired_t"} and len(algorithms) != 2:
        raise StatisticalInputError("Wilcoxon and paired t-tests compare exactly two selected algorithms.")
    if test_name in {"paired_t", "pairwise_t"} and payload.get("normality_acknowledged") is not True:
        raise StatisticalInputError("Paired t inference requires explicit acknowledgement of the normality assumption: dataset-level paired differences are approximately normal.")
    if test_name == "friedman_nemenyi" and len(algorithms) < 3:
        raise StatisticalInputError("Friedman with Nemenyi post-hoc requires at least three algorithms.")
    alpha = payload.get("alpha")
    if not _finite(alpha) or float(alpha) not in ALPHAS:
        raise StatisticalInputError("Significance level must be 0.01, 0.05, or 0.10.")
    alternative = payload.get("alternative", "two-sided")
    if alternative not in ALTERNATIVES or (test_name == "friedman_nemenyi" and alternative != "two-sided"):
        raise StatisticalInputError("The selected test does not support this alternative hypothesis.")
    correction = payload.get("correction", "holm")
    if correction not in {"none", "holm"}:
        raise StatisticalInputError("Correction must be none or Holm.")
    if test_name == "friedman_nemenyi" and correction != "none":
        raise StatisticalInputError("Nemenyi already provides an all-pairs family-wise post-hoc comparison; Holm is not applied to it.")
    ids: set[str] = set()
    normalized_blocks = []
    for index, block in enumerate(blocks):
        if not isinstance(block, dict) or not isinstance(block.get("id"), str) or not block["id"] or len(block["id"]) > 180:
            raise StatisticalInputError(f"Dataset block {index + 1} has an invalid identity.")
        if block["id"] in ids:
            raise StatisticalInputError("Dataset block identities must be unique; repeated records from one dataset do not create independent samples.")
        ids.add(block["id"])
        values = block.get("values")
        if not isinstance(values, dict) or set(values) != set(algorithms):
            raise StatisticalInputError(f"Dataset block {index + 1} must contain one explicit value or null for every selected algorithm.")
        normalized = {}
        for algorithm in algorithms:
            value = values[algorithm]
            if value is not None and not _finite(value):
                raise StatisticalInputError(f"Dataset block {index + 1} contains a non-finite or non-numeric measurement.")
            normalized[algorithm] = None if value is None else float(value)
        normalized_blocks.append({"id": block["id"], "label": str(block.get("label", block["id"]))[:180], "values": normalized})
    missing = [block for block in normalized_blocks if any(value is None for value in block["values"].values())]
    if missing and payload.get("exclusions_acknowledged") is not True:
        names = ", ".join(block["label"] for block in missing[:8])
        raise StatisticalInputError(f"{len(missing)} incomplete dataset block(s) contain failed or missing measurements ({names}). Review the matrix and explicitly acknowledge complete-block exclusion before inferential analysis.")
    if len(list(itertools.combinations(algorithms, 2))) > MAX_PAIRWISE:
        raise StatisticalInputError("Pairwise comparison limit exceeded.")
    return {"algorithms": algorithms, "blocks": normalized_blocks, "missing": missing, "metric": metric, "direction": metric_direction(metric), "test": test_name, "alpha": float(alpha), "alternative": alternative, "correction": correction}


def _complete(blocks: list[dict[str, Any]], first: str, second: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    complete = []
    excluded = []
    for block in blocks:
        ids = (first,) if second is None else (first, second)
        if all(block["values"][algorithm] is not None for algorithm in ids):
            complete.append(block)
        else:
            excluded.append({"id": block["id"], "label": block["label"], "reason": "missing or failed metric for a compared algorithm"})
    return complete, excluded


def _holm(results: list[dict[str, Any]]) -> None:
    valid = [(index, row["p_value"]) for index, row in enumerate(results) if _finite(row.get("p_value"))]
    ordered = sorted(valid, key=lambda item: item[1])
    running = 0.0
    count = len(ordered)
    for rank, (index, value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * value))
        results[index]["adjusted_p_value"] = running


def _paired_test(data: dict[str, Any], first: str, second: str, blocks: list[dict[str, Any]], test_name: str, alternative: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    complete, excluded = _complete(blocks, first, second)
    n = len(complete)
    differences = np.asarray([block["values"][first] - block["values"][second] for block in complete], dtype=float)
    record: dict[str, Any] = {"algorithm_a": first, "algorithm_b": second, "test": test_name, "alternative": alternative, "n": n, "effective_n_nonzero": n, "excluded_blocks": excluded, "mean_difference_a_minus_b": _clean(np.mean(differences)) if n else None, "median_difference_a_minus_b": _clean(np.median(differences)) if n else None, "metric_direction": data["direction"], "zero_differences": int(np.count_nonzero(differences == 0)) if n else 0, "tied_absolute_differences": 0, "statistic": None, "p_value": None, "adjusted_p_value": None, "effect_size": None, "confidence_interval": None, "method_detail": ""}
    if n < 2:
        record["unavailable_reason"] = "At least two independent complete dataset blocks are required for a paired test."
        return record, excluded
    if test_name == "wilcoxon":
        nonzero = differences[differences != 0]
        record["effective_n_nonzero"] = int(len(nonzero))
        if not len(nonzero):
            record["unavailable_reason"] = "All paired differences are zero; Wilcoxon with zero_method='wilcox' has no nonzero ranks to test."
            return record, excluded
        _, counts = np.unique(np.abs(nonzero), return_counts=True)
        record["tied_absolute_differences"] = int(np.sum(counts[counts > 1] - 1))
        exact_available = n <= 50 and record["zero_differences"] == 0 and record["tied_absolute_differences"] == 0
        method = "exact" if exact_available else "asymptotic"
        method_parameter = "method" if "method" in inspect.signature(stats.wilcoxon).parameters else "mode"
        result = stats.wilcoxon(differences, zero_method="wilcox", correction=False, alternative=alternative, **{method_parameter: method})
        record.update({"statistic": _clean(result.statistic), "p_value": _clean(result.pvalue), "method_detail": f"SciPy wilcoxon(method='{method}', zero_method='wilcox', correction=False). Exact p-values are used only for n≤50 without zeros or tied absolute differences; ties or zeros use the normal approximation. Zero differences are discarded. Tied absolute differences are average-ranked by SciPy.", "effect_size": {"name": "matched-pairs rank-biserial correlation", "value": None}})
        ranks = stats.rankdata(np.abs(nonzero), method="average")
        denominator = float(np.sum(ranks))
        effect = (float(np.sum(ranks[nonzero > 0])) - float(np.sum(ranks[nonzero < 0]))) / denominator if denominator else None
        record["effect_size"]["value"] = _clean(effect)
        if record["tied_absolute_differences"]:
            record["warnings"] = ["Tied absolute differences affect the signed-rank null distribution; this analysis uses SciPy's asymptotic approximation rather than rounding measurements or claiming an exact p-value."]
        if method == "asymptotic":
            record.setdefault("warnings", []).append("Wilcoxon uses the asymptotic normal approximation because exact signed-rank probabilities are not valid with zeros/ties or exceed the exact sample-size limit.")
    else:
        record.update({"method_detail": "SciPy ttest_rel; assumes independent dataset-level pairs and approximately normal paired differences. Confidence interval is for the mean raw difference A−B.", "effect_size": {"name": "Cohen dz (mean paired difference / sample SD of differences)", "value": None}})
        standard_deviation = float(np.std(differences, ddof=1))
        score_scale = max(1.0, max(abs(block["values"][algorithm]) for block in complete for algorithm in (first, second)))
        numerically_constant = standard_deviation <= 10 * np.finfo(float).eps * score_scale
        mean_difference = float(np.mean(differences))
        if not numerically_constant:
            result = stats.ttest_rel([block["values"][first] for block in complete], [block["values"][second] for block in complete], alternative=alternative)
            record["statistic"] = _clean(result.statistic)
            record["p_value"] = _clean(result.pvalue)
            record["effect_size"]["value"] = _clean(mean_difference / standard_deviation)
            standard_error = standard_deviation / math.sqrt(n)
            degrees = n - 1
            if alternative == "two-sided":
                critical = float(stats.t.ppf(1 - data["alpha"] / 2, degrees))
                low, high = mean_difference - critical * standard_error, mean_difference + critical * standard_error
            elif alternative == "greater":
                critical = float(stats.t.ppf(1 - data["alpha"], degrees))
                low, high = mean_difference - critical * standard_error, None
            else:
                critical = float(stats.t.ppf(1 - data["alpha"], degrees))
                low, high = None, mean_difference + critical * standard_error
            record["confidence_interval"] = {"level": 1 - data["alpha"], "lower": _clean(low), "upper": _clean(high), "method": "paired t interval for mean A−B; one-sided bound when applicable"}
        else:
            record.setdefault("warnings", []).append("Paired differences are constant; Cohen dz and the t statistic are undefined, and no confidence interval is reported.")
    if n < 10:
        record.setdefault("warnings", []).append("Small number of independent dataset blocks; p-value resolution or power may be limited. Cross-validation folds are not counted as independent n.")
    return record, excluded


def analyze(payload: Any) -> dict[str, Any]:
    data = _validate(payload)
    algorithms = data["algorithms"]
    blocks = data["blocks"]
    result: dict[str, Any] = {
        "test": data["test"], "metric": data["metric"], "metric_direction": data["direction"], "alpha": data["alpha"], "alternative": data["alternative"],
        "algorithms": algorithms, "selected_block_count": len(blocks), "independence_acknowledged": True,
        "incomplete_block_count": len(data["missing"]), "excluded_incomplete_blocks": [{"id": b["id"], "label": b["label"], "reason": "one or more selected algorithms have a missing/failed metric"} for b in data["missing"]],
        "warnings": ["Dataset-level independence is a user attestation; MLBench cannot infer independence from dataset names or result records.", "Cross-validation folds and repeated runs on one source dataset were not treated as independent observations."],
        "pairwise": [], "average_ranks": [],
    }
    if data["test"] in {"wilcoxon", "paired_t"}:
        pair, _ = _paired_test(data, algorithms[0], algorithms[1], blocks, data["test"], data["alternative"])
        pair["adjusted_p_value"] = pair["p_value"]
        result["pairwise"] = [pair]
        result["correction"] = "none (single planned pair)"
        result["effective_n"] = pair["n"]
        result["hypotheses"] = {"null": "The paired dataset-level distributions are equal (Wilcoxon symmetry about zero) or the mean raw score difference A−B is zero (paired t-test).", "alternative": data["alternative"]}
        result["excluded_blocks"] = pair["excluded_blocks"]
    elif data["test"] in {"pairwise_wilcoxon", "pairwise_t"}:
        pair_test = "wilcoxon" if data["test"] == "pairwise_wilcoxon" else "paired_t"
        for first, second in itertools.combinations(algorithms, 2):
            pair, _ = _paired_test(data, first, second, blocks, pair_test, data["alternative"])
            result["pairwise"].append(pair)
        if data["correction"] == "holm":
            _holm(result["pairwise"])
        else:
            for pair in result["pairwise"]:
                pair["adjusted_p_value"] = pair["p_value"]
        result["correction"] = data["correction"]
        result["effective_n"] = {f"{pair['algorithm_a']} vs {pair['algorithm_b']}": pair["n"] for pair in result["pairwise"]}
        result["hypotheses"] = {"null": "For each pair, the dataset-level difference distribution is symmetric about zero (Wilcoxon) or mean raw difference A−B equals zero (paired t-test).", "alternative": data["alternative"]}
        result["excluded_blocks"] = []
        result["warnings"].append("Holm adjustment is applied over the valid pairwise tests only; unavailable pairs are listed and are not silently assigned a p-value.")
    else:
        complete = [block for block in blocks if all(block["values"][algorithm] is not None for algorithm in algorithms)]
        if len(complete) < 2:
            raise StatisticalInputError("Friedman analysis needs at least two complete independent dataset blocks after the acknowledged exclusions.")
        matrix = np.asarray([[block["values"][algorithm] for algorithm in algorithms] for block in complete], dtype=float)
        rank_values = -matrix if data["direction"] == "higher" else matrix
        ranks = np.apply_along_axis(stats.rankdata, 1, rank_values, method="average")
        if np.all(np.ptp(rank_values, axis=1) == 0):
            statistic, p_value = 0.0, 1.0
            result["warnings"].append("Every complete dataset block has tied algorithm scores; Friedman provides no evidence of rank differences.")
        else:
            friedman = stats.friedmanchisquare(*(matrix[:, index] for index in range(len(algorithms))))
            statistic, p_value = _clean(friedman.statistic), _clean(friedman.pvalue)
        n, k = matrix.shape
        average_ranks = np.mean(ranks, axis=0)
        for algorithm, average_rank in zip(algorithms, average_ranks):
            result["average_ranks"].append({"algorithm_id": algorithm, "average_rank": _clean(average_rank), "rank_one_is_better": True})
        result["statistic"] = statistic
        result["p_value"] = p_value
        result["effective_n"] = n
        result["effect_size"] = {"name": "Kendall's W", "value": _clean(statistic / (n * (k - 1))) if statistic is not None else None}
        result["hypotheses"] = {"null": "All selected algorithms have the same rank distribution across independent dataset blocks.", "alternative": "At least one algorithm has a different rank distribution."}
        result["method_detail"] = "SciPy friedmanchisquare with its tie-corrected statistic and chi-square p-value approximation; dataset blocks are complete and independent. Mean ranks use average ranks for ties and the registered metric direction."
        result["excluded_blocks"] = [{"id": b["id"], "label": b["label"], "reason": "incomplete block excluded from complete-block Friedman test"} for b in blocks if b not in complete]
        if n < 10:
            result["warnings"].append("Friedman p-value uses a chi-square approximation; with fewer than 10 independent blocks the approximation may be coarse.")
        if hasattr(stats, "studentized_range"):
            scale = math.sqrt(k * (k + 1) / (6 * n))
            q_critical = float(stats.studentized_range.ppf(1 - data["alpha"], k, np.inf) / math.sqrt(2))
            critical_difference = q_critical * scale
            posthoc = []
            for left, right in itertools.combinations(range(k), 2):
                rank_difference = float(average_ranks[left] - average_ranks[right])
                q_statistic = abs(rank_difference) / scale
                posthoc.append({"algorithm_a": algorithms[left], "algorithm_b": algorithms[right], "mean_rank_difference_a_minus_b": _clean(rank_difference), "statistic": _clean(q_statistic), "p_value": _clean(stats.studentized_range.sf(math.sqrt(2) * q_statistic, k, np.inf)), "adjusted_p_value": None, "method": "Nemenyi all-pairs studentized-range approximation"})
            result["pairwise"] = posthoc
            result["critical_difference"] = {"value": _clean(critical_difference), "alpha": data["alpha"], "method": "Nemenyi CD = q_(studentized range, 1−alpha, k, infinity)/sqrt(2) × sqrt(k(k+1)/(6N))", "prerequisites": "Friedman complete independent blocks; all algorithms measured in every retained block."}
        else:
            result["warnings"].append("Nemenyi post-hoc is unavailable because this SciPy installation does not expose scipy.stats.studentized_range.")
        result["correction"] = "Nemenyi all-pairs adjustment; Holm is not applied to Nemenyi p-values."
    result["software"] = {"library": "SciPy", "version": getattr(__import__("scipy"), "__version__", "unknown")}
    result["inference_available"] = bool(result.get("pairwise")) and any(_finite(row.get("p_value")) for row in result["pairwise"])
    return result
