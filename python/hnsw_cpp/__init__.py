"""HNSW approximate nearest-neighbour search, backed by a header-only C++17 core.

>>> import numpy as np, hnsw_cpp
>>> data = np.random.default_rng(0).standard_normal((1000, 32), dtype=np.float32)
>>> index = hnsw_cpp.Index(dim=32, metric="l2")
>>> ids = index.add(data)
>>> neighbours, distances = index.search(data[:5], k=3, ef=64)
"""

from ._core import Index, simd

__all__ = ["Index", "simd"]
__version__ = "0.1.0"
