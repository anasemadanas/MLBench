import math
import re


def read_random_state(config, default=42):
    value = config.get("random_state", default)
    if isinstance(value, bool):
        raise ValueError("Random State must be a non-negative integer.")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError("Random State must be a non-negative integer.")
    if isinstance(value, str) and not re.fullmatch(r"\+?\d+", value.strip()):
        raise ValueError("Random State must be a non-negative integer.")
    try:
        seed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Random State must be a non-negative integer.") from exc
    if seed < 0:
        raise ValueError("Random State must be a non-negative integer.")
    return seed
