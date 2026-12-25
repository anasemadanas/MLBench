import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(numeric, categorical, scale):
    parts = []
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    if numeric:
        parts.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        category_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        parts.append(("categorical", category_pipe, categorical))
    if not parts:
        raise ValueError("Assign at least one feature column as num or cat.")
    return ColumnTransformer(parts)


def numeric_feature_matrix(frame, columns, transformer=None):
    if not columns:
        raise ValueError("Select at least one numeric feature column.")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError("Dataset is missing required feature columns: " + ", ".join(map(str, missing)))

    raw = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    fitted_transformer = transformer
    if fitted_transformer is None:
        fitted_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    matrix = (
        fitted_transformer.fit_transform(raw)
        if transformer is None
        else fitted_transformer.transform(raw)
    )
    matrix = np.asarray(matrix, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Dataset preprocessing produced non-finite numeric features.")
    return matrix, fitted_transformer
