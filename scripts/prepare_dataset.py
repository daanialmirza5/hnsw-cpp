"""Download an ann-benchmarks dataset and convert it to .fbin / .ibin files.

    python scripts/prepare_dataset.py sift-128-euclidean --out data

Writes data/<name>/{base.fbin, query.fbin, gt.ibin, meta.json}. Angular
datasets are L2-normalised so that inner product equals cosine similarity.
A few queries are re-checked with exact search to make sure the provided
ground truth matches the converted vectors.

Datasets come from https://github.com/erikbern/ann-benchmarks (Aumüller,
Bernhardsson & Faithfull, "ANN-Benchmarks", Information Systems 2020).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import h5py
import numpy as np

from binio import write_bin

DATASETS = {
    "sift-128-euclidean": "l2",
    "glove-100-angular": "ip",
    "glove-25-angular": "ip",
    "fashion-mnist-784-euclidean": "l2",
    "nytimes-256-angular": "ip",
}
URL = "https://ann-benchmarks.com/{name}.hdf5"


def normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def check_ground_truth(base: np.ndarray, queries: np.ndarray, gt: np.ndarray, metric: str, k: int = 10) -> float:
    """Recompute exact top-k for a few queries and return overlap with the file's ground truth."""
    hits = 0
    sample = range(0, len(queries), max(1, len(queries) // 20))
    for q in sample:
        if metric == "l2":
            d = ((base - queries[q]) ** 2).sum(axis=1)
        else:
            d = -(base @ queries[q])
        exact = np.argpartition(d, k)[:k]
        hits += len(set(exact.tolist()) & set(gt[q, :k].tolist()))
    return hits / (len(sample) * k)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=sorted(DATASETS))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)
    hdf5 = args.out / f"{args.name}.hdf5"
    if not hdf5.exists():
        url = URL.format(name=args.name)
        print(f"downloading {url}", flush=True)
        # The host rejects Python's default User-Agent, so name the client.
        request = urllib.request.Request(url, headers={"User-Agent": "hnsw-cpp-benchmark/0.1"})
        partial = hdf5.with_suffix(".part")
        with urllib.request.urlopen(request) as response, partial.open("wb") as f:
            shutil.copyfileobj(response, f, length=1 << 20)
        partial.rename(hdf5)

    metric = DATASETS[args.name]
    with h5py.File(hdf5, "r") as f:
        base = np.asarray(f["train"], dtype=np.float32)
        queries = np.asarray(f["test"], dtype=np.float32)
        gt = np.asarray(f["neighbors"], dtype=np.int32)
    if metric == "ip":
        base, queries = normalise(base), normalise(queries)

    overlap = check_ground_truth(base, queries, gt, metric)
    print(f"{args.name}: base {base.shape}, queries {queries.shape}, gt {gt.shape}, ground-truth check {overlap:.3f}")
    if overlap < 0.95:  # a little slack for distance ties
        print("ground truth does not match the vectors", file=sys.stderr)
        return 1

    write_bin(out / "base.fbin", base, np.float32)
    write_bin(out / "query.fbin", queries, np.float32)
    write_bin(out / "gt.ibin", gt, np.int32)
    meta = {"name": args.name, "metric": metric, "n": len(base), "dim": base.shape[1], "queries": len(queries)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
