"""Read and write the .fbin / .ibin formats (uint32 rows, uint32 cols, row-major values)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_bin(path: Path, array: np.ndarray, dtype: type) -> None:
    array = np.ascontiguousarray(array, dtype=dtype)
    with path.open("wb") as f:
        np.array(array.shape, dtype=np.uint32).tofile(f)
        array.tofile(f)


def read_bin(path: Path, dtype: type) -> np.ndarray:
    with path.open("rb") as f:
        rows, cols = np.fromfile(f, dtype=np.uint32, count=2)
        return np.fromfile(f, dtype=dtype, count=int(rows) * int(cols)).reshape(int(rows), int(cols))
