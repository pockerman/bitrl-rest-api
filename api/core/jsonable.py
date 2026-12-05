"""Convert what the environments return into values that JSON can hold."""
from typing import Any

import numpy as np


def to_jsonable(value: Any) -> Any:
    """Return value with numpy scalars and arrays turned into Python numbers and lists, tuples into
    lists and dictionary keys into strings, recursively."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value
