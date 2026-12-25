import pandas as pd


def categorical_key(value, missing_value=None):
    if pd.isna(value):
        return missing_value
    return type(value).__name__, str(value)
