"""Tests for the Python bindings."""

from __future__ import annotations

import threading

import numpy as np
import pytest

import hnsw_cpp


def exact_knn(data: np.ndarray, queries: np.ndarray, k: int, metric: str = "l2") -> np.ndarray:
    if metric == "l2":
        d = (queries**2).sum(1)[:, None] - 2 * queries @ data.T + (data**2).sum(1)[None, :]
    else:
        d = -(queries @ data.T)
    return np.argsort(d, axis=1)[:, :k]


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found.tolist(), truth.tolist())]))


@pytest.fixture(scope="module")
def dataset():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((3000, 24), dtype=np.float32)
    queries = rng.standard_normal((100, 24), dtype=np.float32)
    index = hnsw_cpp.Index(dim=24, metric="l2", M=16, ef_construction=200)
    ids = index.add(data)
    return data, queries, index, ids


def test_add_returns_sequential_ids(dataset):
    _, _, index, ids = dataset
    assert ids.dtype == np.uint32
    assert ids.tolist() == list(range(3000))
    assert len(index) == 3000


def test_recall_against_exact_search(dataset):
    data, queries, index, _ = dataset
    found, dist = index.search(queries, k=10, ef=128)
    assert found.shape == (100, 10) and dist.shape == (100, 10)
    assert recall(found, exact_knn(data, queries, 10)) >= 0.98
    assert np.all(np.diff(dist, axis=1) >= 0)  # closest first


def test_distances_are_squared_l2(dataset):
    data, queries, index, _ = dataset
    found, dist = index.search(queries[:5], k=3, ef=64)
    expected = ((data[found] - queries[:5, None, :]) ** 2).sum(-1)
    np.testing.assert_allclose(dist, expected, rtol=1e-4, atol=1e-4)


def test_single_vector_query(dataset):
    data, _, index, _ = dataset
    found, dist = index.search(data[7], k=1)
    assert found.shape == (1, 1)
    assert found[0, 0] == 7 and dist[0, 0] == pytest.approx(0.0, abs=1e-5)


def test_threaded_search_matches_single_thread(dataset):
    _, queries, index, _ = dataset
    a, _ = index.search(queries, k=10, ef=64, num_threads=1)
    b, _ = index.search(queries, k=10, ef=64, num_threads=4)
    np.testing.assert_array_equal(a, b)


def test_k_larger_than_size_pads_with_minus_one():
    index = hnsw_cpp.Index(dim=4)
    index.add(np.eye(4, dtype=np.float32))
    found, dist = index.search(np.zeros(4, dtype=np.float32), k=6)
    assert sorted(found[0, :4].tolist()) == [0, 1, 2, 3]
    assert found[0, 4:].tolist() == [-1, -1]
    assert np.isinf(dist[0, 4:]).all()


def test_float64_input_is_converted():
    index = hnsw_cpp.Index(dim=3)
    index.add(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))  # float64
    found, _ = index.search(np.array([0.9, 0.9, 0.9]), k=1)
    assert found[0, 0] == 1


def test_wrong_dimension_raises(dataset):
    _, _, index, _ = dataset
    with pytest.raises(ValueError):
        index.search(np.zeros((2, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        index.add(np.zeros(5, dtype=np.float32))


def test_bad_metric_raises():
    with pytest.raises(ValueError):
        hnsw_cpp.Index(dim=4, metric="manhattan")


def test_cosine_metric():
    rng = np.random.default_rng(1)
    data = rng.standard_normal((2000, 32), dtype=np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    queries = data[:50] + 0.05 * rng.standard_normal((50, 32), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    index = hnsw_cpp.Index(dim=32, metric="cosine")
    index.add(data)
    found, _ = index.search(queries, k=10, ef=128)
    assert index.metric == "ip"
    assert recall(found, exact_knn(data, queries, 10, metric="ip")) >= 0.97


def test_save_and_load(dataset, tmp_path):
    _, queries, index, _ = dataset
    path = str(tmp_path / "index.hnsw")
    index.save(path)
    loaded = hnsw_cpp.Index.load(path)
    assert len(loaded) == len(index) and loaded.dim == index.dim and loaded.M == index.M
    a, da = index.search(queries, k=5, ef=64)
    b, db = loaded.search(queries, k=5, ef=64)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(da, db)


def test_add_while_searching_from_other_threads():
    rng = np.random.default_rng(2)
    index = hnsw_cpp.Index(dim=16)
    index.add(rng.standard_normal((500, 16), dtype=np.float32))
    errors: list[BaseException] = []

    def searcher(seed: int):
        local = np.random.default_rng(seed)  # Generators are not thread-safe
        try:
            for _ in range(50):
                index.search(local.standard_normal((8, 16), dtype=np.float32), k=5, num_threads=1)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=searcher, args=(10 + i,)) for i in range(3)]
    for t in threads:
        t.start()
    for _ in range(10):
        index.add(rng.standard_normal((100, 16), dtype=np.float32))
    for t in threads:
        t.join()
    assert not errors
    assert len(index) == 1500


def test_repr_and_properties(dataset):
    _, _, index, _ = dataset
    assert "dim=24" in repr(index) and "size=3000" in repr(index)
    assert index.max_level >= 1 and index.memory_bytes > 3000 * 24 * 4
    assert hnsw_cpp.simd in ("avx512", "avx2", "scalar")
