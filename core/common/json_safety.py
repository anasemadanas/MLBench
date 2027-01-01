import math
from collections.abc import Mapping

import numpy as np
import pandas as pd


def json_safe_value(value):
    """Normalize result values for strict JSON, preserving finite values and strings."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return json_safe_value(value.tolist())
    if isinstance(value, np.generic):
        return json_safe_value(value.item())
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("JSON result object keys must be strings.")
        return {key: json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (pd.Series, pd.Index)):
        return json_safe_value(value.to_list())
    return value
