// The README example: build an index, search it, save it and load it back.
#include <cstdio>
#include <random>
#include <vector>

#include "hnsw/index.hpp"

int main() {
    const std::size_t dim = 64;
    const std::size_t n = 10000;

    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> data(n * dim);
    for (float& x : data) x = normal(rng);

    hnsw::IndexParams params;
    params.M = 16;
    params.ef_construction = 200;
    hnsw::Index index(dim, hnsw::Metric::L2, params);
    index.reserve(n);
    for (std::size_t i = 0; i < n; ++i) index.add(&data[i * dim]);

    // The 5 nearest neighbours of element 42 (itself first, at distance 0).
    for (const hnsw::SearchResult& r : index.search(&data[42 * dim], 5, 64)) {
        std::printf("id=%u distance=%.3f\n", r.id, r.distance);
    }

    index.save("quickstart.hnsw");
    const hnsw::Index loaded = hnsw::Index::load("quickstart.hnsw");
    std::remove("quickstart.hnsw");
    std::printf("loaded %zu vectors, top layer %d\n", loaded.size(), loaded.max_level());
    return loaded.search(&data[42 * dim], 1, 64).front().id == 42 ? 0 : 1;
}
