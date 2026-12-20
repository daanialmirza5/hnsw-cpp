"""Run hnswlib on the same data and settings as hnsw_bench, for comparison.

    python scripts/run_hnswlib.py data/sift-128-euclidean --M 16 --efc 200 --out results/x.json

hnswlib (https://github.com/nmslib/hnswlib) is the reference implementation by
the authors of the HNSW paper. Build and search both run on one thread, and
queries are sent as one batch so Python call overhead is not counted.
"""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import hnswlib
import numpy as np

from binio import read_bin


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--efc", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef", default="10,20,40,80,120,200,400,800")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    meta = json.loads((args.data / "meta.json").read_text())
    base = read_bin(args.data / "base.fbin", np.float32)
    queries = read_bin(args.data / "query.fbin", np.float32)
    gt = read_bin(args.data / "gt.ibin", np.int32)[:, : args.k]

    index = hnswlib.Index(space="l2" if meta["metric"] == "l2" else "ip", dim=base.shape[1])
    index.init_index(max_elements=len(base), ef_construction=args.efc, M=args.M)
    index.set_num_threads(1)
    t0 = time.perf_counter()
    index.add_items(base, np.arange(len(base)), num_threads=1)
    build_s = time.perf_counter() - t0
    print(f"hnswlib build: {build_s:.1f}s", flush=True)

    sweep = []
    for ef in (int(x) for x in args.ef.split(",")):
        index.set_ef(max(ef, args.k))
        t0 = time.perf_counter()
        labels, _ = index.knn_query(queries, k=args.k, num_threads=1)
        total = time.perf_counter() - t0
        hits = sum(len(set(labels[i].tolist()) & set(gt[i].tolist())) for i in range(len(queries)))
        recall = hits / (len(queries) * args.k)
        qps = len(queries) / total
        print(f"ef={ef:4d} recall@{args.k}={recall:.4f} qps={qps:9.0f}", flush=True)
        sweep.append({"ef": ef, "recall": recall, "qps": qps})

    result = {
        "implementation": f"hnswlib {version('hnswlib')}",
        "dataset": meta["name"],
        "n": len(base),
        "dim": int(base.shape[1]),
        "queries": len(queries),
        "k": args.k,
        "metric": meta["metric"],
        "M": args.M,
        "ef_construction": args.efc,
        "build_seconds": build_s,
        "sweep": sweep,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
