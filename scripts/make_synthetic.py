"""Create a small random dataset with exact ground truth, for smoke tests.

    python scripts/make_synthetic.py --out data/synthetic --n 20000 --dim 32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from binio import write_bin


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    base = rng.standard_normal((args.n, args.dim), dtype=np.float32)
    queries = rng.standard_normal((args.queries, args.dim), dtype=np.float32)
    # Squared L2 via |q|^2 - 2 q.b + |b|^2, then the k smallest per query.
    d = (queries**2).sum(1)[:, None] - 2 * queries @ base.T + (base**2).sum(1)[None, :]
    gt = np.argsort(d, axis=1)[:, : args.k].astype(np.int32)

    args.out.mkdir(parents=True, exist_ok=True)
    write_bin(args.out / "base.fbin", base, np.float32)
    write_bin(args.out / "query.fbin", queries, np.float32)
    write_bin(args.out / "gt.ibin", gt, np.int32)
    meta = {"name": "synthetic", "metric": "l2", "n": args.n, "dim": args.dim, "queries": args.queries}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.out}: {args.n} x {args.dim}, {args.queries} queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
