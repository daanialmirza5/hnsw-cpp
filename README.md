# hnsw-cpp

[![CI](https://github.com/daanialmirza5/hnsw-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/daanialmirza5/hnsw-cpp/actions/workflows/ci.yml)

A header-only C++17 implementation of **HNSW** (Hierarchical Navigable Small World graphs), the
approximate nearest-neighbour index used inside most vector databases. Written from the paper,
tested against exact search, and benchmarked against [hnswlib](https://github.com/nmslib/hnswlib)
(the reference implementation by the paper's authors) on public ann-benchmarks datasets.

> Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using Hierarchical
> Navigable Small World graphs*, IEEE TPAMI 2020. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)

**Result:** the same recall as hnswlib at every `ef` (within 0.004) on SIFT-1M, GloVe-25 and
Fashion-MNIST, at a similar speed: 7,641 vs 6,840 queries per second at recall@10 0.95 on SIFT-1M,
one thread. Details and caveats in [Benchmark](#benchmark).

![recall vs QPS on SIFT-1M](docs/sift-128-euclidean.png)

## What is in it

| | |
|---|---|
| [`include/hnsw/index.hpp`](include/hnsw/index.hpp) | The index: random levels, greedy descent, beam search, the neighbour-selection heuristic, save/load |
| [`include/hnsw/distance.hpp`](include/hnsw/distance.hpp) | Squared L2 and inner-product kernels, AVX2/FMA with a portable scalar fallback |
| [`include/hnsw/brute_force.hpp`](include/hnsw/brute_force.hpp) | Exact k-NN, used as ground truth in tests and as the speed baseline |
| [`tests/test_hnsw.cpp`](tests/test_hnsw.cpp) | 15 tests: recall vs exact search, graph invariants, save/load, concurrency, edge cases |
| [`bench/bench.cpp`](bench/bench.cpp) | Builds an index from `.fbin` files and sweeps `ef`: recall@k, QPS, p50/p99 latency |
| [`python/`](python/) | Python bindings (pybind11): NumPy in and out, multi-threaded batch search |
| [`scripts/`](scripts/) | Dataset download and conversion, the hnswlib run, report and plots |

No dependencies beyond the standard library.

## Quick start

```cpp
#include "hnsw/index.hpp"

hnsw::IndexParams params;          // M = 16, ef_construction = 200 by default
hnsw::Index index(/*dim=*/64, hnsw::Metric::L2, params);
index.reserve(n);
for (std::size_t i = 0; i < n; ++i) index.add(&data[i * 64]);   // ids are 0, 1, 2, ...

// 10 nearest neighbours, closest first. ef is the search beam width:
// higher means better recall and slower queries.
std::vector<hnsw::SearchResult> hits = index.search(query, /*k=*/10, /*ef=*/64);

index.save("my.hnsw");
hnsw::Index loaded = hnsw::Index::load("my.hnsw");
```

The full program is [`examples/quickstart.cpp`](examples/quickstart.cpp); CI builds and runs it.
For cosine similarity, L2-normalise your vectors and use `Metric::InnerProduct`.

### From Python

```bash
pip install "git+https://github.com/daanialmirza5/hnsw-cpp"   # builds from source; needs a C++17 compiler
```

```python
import numpy as np
import hnsw_cpp

data = np.random.default_rng(0).standard_normal((100_000, 128), dtype=np.float32)
index = hnsw_cpp.Index(dim=128, metric="l2", M=16, ef_construction=200)
index.add(data)                                          # returns the new ids

ids, distances = index.search(data[:1000], k=10, ef=64)  # each (1000, 10), closest first
index.save("my.hnsw"); index = hnsw_cpp.Index.load("my.hnsw")
```

Batch search releases the GIL and spreads queries across threads (`num_threads=0` uses all
cores). That is safe because the C++ `search` is thread-safe. A reader-writer lock stops `add` from
running at the same time as a search from another Python thread. The bindings are in
[`python/bindings.cpp`](python/bindings.cpp), with 13 pytest tests in
[`python/tests`](python/tests).

## Build and test

```bash
cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CMake options: `HNSW_AVX2` (default on, x86-64 only), `HNSW_NATIVE` (`-march=native`),
`HNSW_SANITIZE` (AddressSanitizer + UBSan).

CI runs the tests on Linux with GCC and Clang, with AddressSanitizer + UBSan, with the scalar
kernels only, on macOS arm64 and on Windows with MSVC. It builds and tests the Python package on
all three operating systems, and it runs the whole benchmark pipeline on a small random dataset.

## How it works

Each element gets a random top layer `l = floor(-ln(U) * mL)` with `mL = 1/ln(M)`, so about 1 in
`M` elements reaches layer 1, 1 in `M²` reaches layer 2, and so on. A test checks this
distribution.

**Insert.** Walk greedily from the entry point down to the element's top layer. Then on each
layer from there down to 0, run a beam search of width `ef_construction`. From the results, pick
neighbours with the paper's heuristic (Algorithm 4): keep a candidate only if it is closer to the
new element than to every neighbour already kept. This spreads links in different directions
instead of packing them into one dense cluster, which is what makes the graph navigable on
clustered data. Links are added in both directions. If a neighbour now has too many links
(`M` on upper layers, `2M` on layer 0), its list is pruned again with the same heuristic.

**Search.** Greedy descent through the upper layers, then a beam search of width `ef` on
layer 0. Returns the best `k`.

Implementation details:

- Layer-0 links live in one flat array, `[count, id_1 … id_2M]` per element, so the hot loop
  reads contiguous memory. Upper layers, which hold only about `1/M` of elements, are stored per
  element.
- The visited set is a tag array with an epoch counter, so clearing it between searches is O(1).
- `search` is `const` and thread-safe. Each call borrows a visited list from a small mutex-guarded
  pool. A test checks that concurrent results are identical to serial results.
- The next neighbour's vector is prefetched while the current one is being scored.
- Builds are deterministic for a given seed. A test checks that two builds produce the same
  graph.

## Benchmark

The [Benchmark workflow](.github/workflows/benchmark.yml) downloads ann-benchmarks datasets,
builds both libraries' indexes with the same `M` and `ef_construction` on the same machine, and
sweeps `ef`. Everything runs on one thread. Full tables, plots and machine details are in
[`docs/BENCHMARK.md`](docs/BENCHMARK.md); the raw JSON is in
[`benchmarks/results/`](benchmarks/results/).

Queries per second at recall@10 ≥ 0.95, M=16, ef_construction=200:

| Dataset | Vectors | hnsw-cpp | hnswlib | Build, hnsw-cpp / hnswlib |
|---|---:|---:|---:|---:|
| SIFT (128-d, L2) | 1,000,000 | 7,641 | 6,840 | 249 s / 277 s |
| GloVe (25-d, cosine) | 1,183,514 | 9,227 | 8,250 | 277 s / 341 s |
| Fashion-MNIST (784-d, L2) | 60,000 | 10,960 | 11,272 | 22 s / 23 s |

What this does and does not show:

- **Recall matches hnswlib at every `ef`**, to within 0.004. That is the main correctness check
  on real data: the same algorithm, written independently, finds the same neighbours.
- **Speed is in the same range as hnswlib.** In this run hnsw-cpp was 1–24% faster on SIFT and
  GloVe and between 8% slower and 4% faster on Fashion-MNIST. Each number comes from one run on a
  shared CI machine, so differences under about 10% are within noise.
- **The first run used AVX2 kernels only.** On an Intel Xeon it came out about 10–15% slower
  than hnswlib on Fashion-MNIST. hnswlib's `-march=native` build uses AVX-512 on that CPU, so
  AVX-512 kernels were added before the run above. The two runs landed on different CPUs, so how
  much of the change came from AVX-512 is not measured.

To run it locally (Linux or macOS):

```bash
pip install -r scripts/requirements.txt
cmake -S . -B build -DHNSW_NATIVE=ON && cmake --build build --parallel
python scripts/prepare_dataset.py sift-128-euclidean --out data
./build/hnsw_bench --name sift-128-euclidean --metric l2 \
  --base data/sift-128-euclidean/base.fbin --query data/sift-128-euclidean/query.fbin \
  --gt data/sift-128-euclidean/gt.ibin --out results/sift-128-euclidean.hnsw-cpp.json
python scripts/run_hnswlib.py data/sift-128-euclidean --out results/sift-128-euclidean.hnswlib.json
python scripts/machine_info.py > results/sift-128-euclidean.machine.json
python scripts/report.py results --docs docs
```

## Limits

- No deletion or update of elements, and `add` must not run at the same time as `search`.
  hnswlib supports both (mark-deleted, and fine-grained locks for parallel inserts).
- Index build is single-threaded.
- Only `float32` vectors. No quantisation (PQ/SQ), so memory is about `4·dim + 8M` bytes per
  vector plus upper layers.
- The saved file format uses the machine's byte order and is not portable between little- and
  big-endian machines.

## Datasets and credits

- Datasets from [ann-benchmarks](https://github.com/erikbern/ann-benchmarks)
  (Aumüller, Bernhardsson & Faithfull, *Information Systems* 2020). SIFT: Jégou, Douze & Schmid,
  TPAMI 2011. GloVe: Pennington, Socher & Manning, EMNLP 2014. Fashion-MNIST: Xiao, Rasul &
  Vollgraf, 2017. The datasets are downloaded at run time and are not stored in this repository.
- [hnswlib](https://github.com/nmslib/hnswlib) is used only as the comparison baseline. No code
  is copied from it.
