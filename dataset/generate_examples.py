"""Deterministically generate the small synthetic synthetic teaching datasets.

Existing user datasets are intentionally not touched by this generator.
Run with ``python dataset/generate_examples.py`` to create missing examples;
use ``--overwrite`` only when deliberately regenerating the generated files.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


SEED = 202606


def _records(columns, rows):
    return (columns, rows)


def generate_examples():
    rng = np.random.default_rng(SEED)
    examples = {}

    rows = []
    departments = np.array(["Engineering", "Finance", "Operations", "Sales"])
    for i in range(80):
        tenure = int(rng.integers(0, 18))
        spend = round(float(rng.normal(55 + tenure * 2, 13)), 2)
        department = str(departments[i % len(departments)])
        approved = "Yes" if spend + tenure * 1.8 + (department == "Engineering") * 8 >= 92 else "No"
        rows.append([f"c{i:03d}", tenure, spend, department, approved])
    examples["classification_mixed.csv"] = _records(
        ["case_id", "tenure_years", "monthly_spend", "department", "approved"], rows
    )

    rows = []
    for i in range(100):
        x1, x2 = rng.normal(size=2)
        rows.append([round(float(x1), 6), round(float(x2), 6), "rare" if i < 10 else "common"])
    rng.shuffle(rows)
    examples["classification_imbalanced.csv"] = _records(["signal_a", "signal_b", "segment"], rows)

    angle = rng.uniform(0, np.pi, 100)
    noise = rng.normal(0, 0.08, (100, 2))
    x1 = np.cos(angle) + noise[:, 0]
    x2 = np.sin(angle) + (np.where(np.arange(100) < 50, 0.5, -0.5)) + noise[:, 1]
    examples["classification_nonlinear.csv"] = _records(
        ["arc_x", "arc_y", "arc_class"],
        [[round(float(a), 6), round(float(b), 6), "upper" if i < 50 else "lower"]
         for i, (a, b) in enumerate(zip(x1, x2))],
    )

    rows = []
    for i in range(64):
        x = float(rng.normal())
        y = float(rng.normal())
        category = ["oak", "pine", "birch"][i % 3]
        label = "class_a" if x + y > 0 else "class_b"
        if i % 9 == 0:
            x_value = ""
        else:
            x_value = round(x, 6)
        if i % 11 == 0:
            category_value = ""
        else:
            category_value = category
        rows.append([x_value, round(y, 6), category_value, label])
    examples["classification_missing.csv"] = _records(
        ["measurement_x", "measurement_y", "material", "class_label"], rows
    )

    rows = []
    for i in range(80):
        class_id = i % 2
        counts = rng.poisson(lam=np.array([1.0, 2.0, 3.0, 1.5, 0.8, 2.5, 1.2, 2.2]) + class_id * 0.7)
        rows.append([*counts.astype(int).tolist(), f"class_{class_id}"])
    examples["naive_bayes_nonnegative.csv"] = _records(
        [f"count_{i}" for i in range(1, 9)] + ["class_label"], rows
    )

    rows = []
    for class_id in (0, 1):
        probabilities = np.array([0.22, 0.37, 0.49, 0.28, 0.44, 0.31, 0.18, 0.53])
        observed = set()
        while len(observed) < 40:
            values = tuple((rng.random(8) < np.clip(probabilities + class_id * 0.13, 0, 1)).astype(int).tolist())
            if values in observed:
                continue
            observed.add(values)
            rows.append([*values, f"class_{class_id}"])
    examples["bernoulli_nb.csv"] = _records(
        [f"binary_{i}" for i in range(1, 9)] + ["class_label"], rows
    )

    rows = []
    for i in range(80):
        x = float(rng.uniform(-3, 3))
        z = float(rng.uniform(0, 2))
        y = max(0, int(rng.poisson(max(0.15, 1.4 + 0.75 * (x + 3) + z))))
        rows.append([round(x, 6), round(z, 6), y])
    rows[0][2] = 0
    examples["regression_count_target.csv"] = _records(["dose", "exposure", "event_count"], rows)

    rows = []
    for i in range(72):
        x = float(rng.uniform(-2, 2))
        y = 0.0 if i % 9 == 0 else round(float(4 + 2.5 * x + rng.normal(0, 0.45)), 6)
        rows.append([round(x, 6), ["north", "south", "west"][i % 3], y])
    examples["regression_zero_target.csv"] = _records(["input_level", "region", "response"], rows)

    rows = []
    for i in range(80):
        x = float(rng.uniform(-3, 3))
        noise = float(rng.normal(0, 0.6))
        if i % 16 == 0:
            noise += 16 if i % 32 == 0 else -14
        rows.append([round(x, 6), round(float(1.8 * x + 0.4 + noise), 6)])
    examples["regression_outliers.csv"] = _records(["predictor", "response"], rows)

    rows = []
    for i in range(72):
        group = ["site_a", "site_b", "site_c"][i % 3]
        month = i + 1
        trend = 0.35 * month + {"site_a": 0, "site_b": 2, "site_c": -1}[group]
        rows.append([f"2025-{(month - 1) // 12 + 1:02d}-{(month - 1) % 28 + 1:02d}", group,
                     month, round(float(trend + rng.normal(0, 0.2)), 6)])
    examples["evaluation_group_time.csv"] = _records(
        ["observed_at", "site_id", "month_index", "demand"], rows
    )

    rows = []
    for i in range(60):
        x = float(rng.uniform(-2, 2))
        category = ["alpha", "beta", "gamma"][i % 3]
        target = round(float(12 + 3 * x + (category == "beta") * 2 + rng.normal(0, 0.4)), 6)
        rows.append([f"e{i:03d}", round(x, 6), category, target])
    examples["external_train.csv"] = _records(["sample_id", "signal", "group", "target"], rows[:48])
    examples["external_test.csv"] = _records(["sample_id", "signal", "group", "target"], rows[48:])

    angle = np.linspace(0, np.pi, 60)
    moon_a = np.column_stack([np.cos(angle), np.sin(angle)]) + rng.normal(0, 0.045, (60, 2))
    moon_b = np.column_stack([1 - np.cos(angle), 0.45 - np.sin(angle)]) + rng.normal(0, 0.045, (60, 2))
    examples["clustering_moons.csv"] = _records(
        ["x", "y", "reference_cluster"],
        [[round(float(x), 6), round(float(y), 6), label]
         for label, cloud in [("moon_a", moon_a), ("moon_b", moon_b)] for x, y in cloud],
    )

    angles = rng.uniform(0, 2 * np.pi, 120)
    radius = np.where(np.arange(120) < 60, 1.0, 2.2) + rng.normal(0, 0.055, 120)
    examples["clustering_circles.csv"] = _records(
        ["x", "y", "reference_cluster"],
        [[round(float(r * np.cos(a)), 6), round(float(r * np.sin(a)), 6), "inner" if i < 60 else "outer"]
         for i, (r, a) in enumerate(zip(radius, angles))],
    )

    blobs = [("dense", [0, 0], 0.18, 55), ("wide", [4, 1], 0.65, 45),
             ("small", [-3, 3], 0.28, 25), ("noise", [0, 5], 1.25, 10)]
    rows = []
    for name, center, scale, count in blobs:
        points = (rng.uniform([-6.0, -5.0], [6.0, 7.0], (count, 2)) if name == "noise"
                  else rng.normal(center, scale, (count, 2)))
        rows.extend([[round(float(x), 6), round(float(y), 6), name] for x, y in points])
    examples["clustering_variable_density.csv"] = _records(["x", "y", "reference_cluster"], rows)

    rows = []
    for parent, center in [("north", (-3, 0)), ("south", (3, 0))]:
        for child, shift in [("left", (-0.8, 0)), ("right", (0.8, 0))]:
            points = rng.normal([center[0] + shift[0], center[1] + shift[1]], [0.32, 0.38], (30, 2))
            rows.extend([[round(float(x), 6), round(float(y), 6), parent, f"{parent}_{child}"] for x, y in points])
    examples["clustering_hierarchical.csv"] = _records(["x", "y", "broad_group", "reference_cluster"], rows)

    latent = rng.gamma(shape=2.0, scale=1.0, size=(80, 3))
    loadings = rng.uniform(0.15, 1.1, size=(3, 12))
    matrix = latent @ loadings + rng.uniform(0, 0.08, size=(80, 12))
    examples["dimensionality_reduction_nonnegative.csv"] = _records(
        [f"positive_feature_{i:02d}" for i in range(1, 13)],
        [[round(float(value), 6) for value in row] for row in matrix],
    )

    normal = rng.normal([0, 0], [0.45, 0.5], (90, 2))
    isolated = rng.normal([4.5, -4.0], [0.15, 0.15], (5, 2))
    clustered = rng.normal([-3.2, 3.0], [0.22, 0.22], (5, 2))
    rows = []
    for point in normal: rows.append([round(float(point[0]), 6), round(float(point[1]), 6), 0, "normal"])
    for point in isolated: rows.append([round(float(point[0]), 6), round(float(point[1]), 6), 1, "isolated"])
    for point in clustered: rows.append([round(float(point[0]), 6), round(float(point[1]), 6), 1, "clustered"])
    examples["anomaly_patterns.csv"] = _records(["x", "y", "anomaly_reference", "reference_kind"], rows)

    train_x = np.linspace(-2, 2, 24)
    train_y = np.where(train_x < 0, "left", "right")
    test_x = np.array([-2.2, -1.4, -0.3, 0.25, 1.1, 2.1])
    gamma = 0.7
    train_ids = [f"train_{i:02d}" for i in range(len(train_x))]
    train_matrix = np.exp(-gamma * (train_x[:, None] - train_x[None, :]) ** 2)
    test_matrix = np.exp(-gamma * (test_x[:, None] - train_x[None, :]) ** 2)
    train_rows = [[sample_id, label, *[round(float(v), 12) for v in row]]
                  for sample_id, label, row in zip(train_ids, train_y, train_matrix)]
    examples["precomputed_kernel_train.csv"] = _records(
        ["sample_id", "class_reference", *[f"kernel::{sample_id}" for sample_id in train_ids]], train_rows
    )
    pred_rows = [[round(float(v), 12) for v in row] for row in test_matrix]
    examples["precomputed_kernel_prediction.csv"] = _records(
        [f"kernel::{sample_id}" for sample_id in train_ids], pred_rows
    )
    return examples


def write_examples(destination: Path, *, overwrite=False):
    destination.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for filename, (columns, rows) in generate_examples().items():
        path = destination / filename
        if path.exists() and not overwrite:
            skipped.append(filename)
            continue
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
        written.append(filename)
    return written, skipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Replace generated examples; never overwrites legacy datasets by default.")
    args = parser.parse_args()
    output, preserved = write_examples(Path(__file__).resolve().parent, overwrite=args.overwrite)
    print(f"Generated {len(output)} files; preserved {len(preserved)} existing files.")
