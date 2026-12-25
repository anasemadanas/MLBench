import json
import os
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    r2_score, mean_squared_error, mean_absolute_error
)


def load_dataset(csv_path=None, column_specs=None, fallback_mode="classification"):
    """
    column_specs maps 0-based column index to its role/type:
      - "num": numeric feature
      - "cat": categorical feature
      - "drop": ignore/drop column
      - "target": auto-detect classification vs regression
      - "target_clf": force classification target
      - "target_reg": force regression target
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)

        print("Dataset columns:")
        for idx, col in enumerate(df.columns):
            print(f"  [{idx}] -> {col} (dtype: {df[col].dtype})")

        if not column_specs:
            column_specs = {}
            for idx in range(len(df.columns)):
                if idx == len(df.columns) - 1:
                    column_specs[idx] = "target"
                elif pd.api.types.is_numeric_dtype(df.iloc[:, idx]):
                    column_specs[idx] = "num"
                else:
                    column_specs[idx] = "cat"

        for col_idx in column_specs:
            if col_idx < 0 or col_idx >= len(df.columns):
                raise ValueError(f"Column index {col_idx} out of range (total columns: {len(df.columns)}).")

        target_indices = [k for k, v in column_specs.items() if str(v).startswith("target")]
        if len(target_indices) != 1:
            raise ValueError("Specify exactly one target column ('target', 'target_clf', or 'target_reg').")

        target_idx = target_indices[0]
        target_spec = column_specs[target_idx]
        target_col_name = df.columns[target_idx]

        feature_cols = []
        for idx, spec in column_specs.items():
            if idx == target_idx or spec == "drop":
                continue

            col_name = df.columns[idx]
            if spec == "num":
                df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
                feature_cols.append(col_name)
            elif spec == "cat":
                df[col_name] = df[col_name].astype(str).str.strip()
                feature_cols.append(col_name)
            else:
                raise ValueError(f"Unknown spec '{spec}' for column index {idx}.")

        if target_spec == "target_reg":
            df[target_col_name] = pd.to_numeric(df[target_col_name], errors="coerce")
            task_type = "regression"
        elif target_spec == "target_clf":
            df[target_col_name] = df[target_col_name].astype(str).str.strip()
            task_type = "classification"
        else:
            raw_y = df[target_col_name]
            is_clf = (
                raw_y.dtype == "object"
                or str(raw_y.dtype) == "category"
                or raw_y.nunique() <= 10
            )
            task_type = "classification" if is_clf else "regression"
            if task_type == "regression":
                df[target_col_name] = pd.to_numeric(raw_y, errors="coerce")
            else:
                df[target_col_name] = raw_y.astype(str).str.strip()

        df = df.dropna(subset=feature_cols + [target_col_name]).copy()

        X_df = df[feature_cols].copy()
        for col_name in X_df.columns:
            idx = df.columns.get_loc(col_name)
            if column_specs[idx] == "cat":
                le = LabelEncoder()
                X_df[col_name] = le.fit_transform(X_df[col_name])

        if task_type == "classification":
            le_y = LabelEncoder()
            y_enc = le_y.fit_transform(df[target_col_name])
            class_names = [str(c) for c in le_y.classes_]
            return X_df.values, y_enc, "classification", class_names
        else:
            y_num = df[target_col_name].astype(float).values
            return X_df.values, y_num, "regression", []

    if fallback_mode == "regression":
        X, y = make_regression(n_samples=200, n_features=1, noise=15.0, random_state=42)
        return X, y, "regression", []
    else:
        data = load_breast_cancer()
        return data.data, data.target, "classification", list(data.target_names)


def run_logistic_regression(X_train, y_train, X_test, y_test):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_knn(X_train, y_train, X_test, y_test, k=5):
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_svm(X_train, y_train, X_test, y_test, kernel="rbf"):
    model = make_pipeline(StandardScaler(), SVC(kernel=kernel, random_state=42))
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_naive_bayes(X_train, y_train, X_test, y_test):
    model = GaussianNB()
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_decision_tree_clf(X_train, y_train, X_test, y_test, criterion="gini"):
    model = DecisionTreeClassifier(criterion=criterion, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_random_forest_clf(X_train, y_train, X_test, y_test, n_estimators=100):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_linear_regression(X_train, y_train, X_test, y_test):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_ridge_regression(X_train, y_train, X_test, y_test, alpha=1.0):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(X_train, y_train)
    return model.predict(X_test)


def run_decision_tree_reg(X_train, y_train, X_test, y_test):
    model = DecisionTreeRegressor(random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_test)


def evaluate_and_compare(csv_path=None, column_specs=None, test_size=0.3, fallback_mode="classification"):
    X, y, task_type, class_names = load_dataset(
        csv_path=csv_path,
        column_specs=column_specs,
        fallback_mode=fallback_mode
    )

    stratify_param = y if task_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify_param
    )

    output = {
        "task_type": task_type,
        "class_names": class_names,
        "models": []
    }

    if task_type == "classification":
        algorithms = {
            "Logistic Regression": run_logistic_regression,
            "KNN (K=5)": run_knn,
            "SVM (RBF)": run_svm,
            "Naive Bayes (GaussianNB)": run_naive_bayes,
            "Decision Tree (CART / Gini)": lambda *args: run_decision_tree_clf(*args, criterion="gini"),
            "Decision Tree (ID3 / Entropy)": lambda *args: run_decision_tree_clf(*args, criterion="entropy"),
            "Random Forest": run_random_forest_clf,
        }

        avg_mode = "binary" if len(np.unique(y)) == 2 else "weighted"

        for name, fn in algorithms.items():
            y_pred = fn(X_train, y_train, X_test, y_test)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average=avg_mode, zero_division=0)
            rec = recall_score(y_test, y_pred, average=avg_mode, zero_division=0)
            f1 = f1_score(y_test, y_pred, average=avg_mode, zero_division=0)
            cm = confusion_matrix(y_test, y_pred).tolist()

            output["models"].append({
                "name": name,
                "type": "classification",
                "metrics": {
                    "accuracy": round(float(acc), 4),
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1_score": round(float(f1), 4),
                },
                "confusion_matrix": cm
            })

        output["models"].sort(key=lambda m: (m["metrics"]["f1_score"], m["metrics"]["accuracy"]), reverse=True)

    else:
        algorithms = {
            "Linear Regression": run_linear_regression,
            "Ridge Regression": run_ridge_regression,
            "Decision Tree Regressor": run_decision_tree_reg,
        }

        for name, fn in algorithms.items():
            y_pred = fn(X_train, y_train, X_test, y_test)
            r2 = r2_score(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)

            output["models"].append({
                "name": name,
                "type": "regression",
                "metrics": {
                    "r2": round(float(r2), 4),
                    "mse": round(float(mse), 4),
                    "rmse": round(float(rmse), 4),
                    "mae": round(float(mae), 4),
                },
                "sample_predictions": {
                    "actual": [round(float(v), 2) for v in y_test[:25]],
                    "predicted": [round(float(v), 2) for v in y_pred[:25]]
                }
            })

        output["models"].sort(key=lambda m: m["metrics"]["r2"], reverse=True)

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\n=== Task Type: {task_type.upper()} ===")
    for m in output["models"]:
        print(f"- {m['name']}: {m['metrics']}")
    print("\nSaved results to results.json.")


if __name__ == "__main__":
    my_specs = {
        0: "drop",
        1: "num",
        2: "cat",
        3: "num",
        4: "target_clf",
    }

    # evaluate_and_compare(csv_path="your_dataset.csv", column_specs=my_specs)
    evaluate_and_compare(csv_path=None, column_specs=None, fallback_mode="classification")
