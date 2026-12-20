// Unit tests. No framework: each test is a function, CHECK records failures,
// and the process exits non-zero if any check failed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "hnsw/brute_force.hpp"
#include "hnsw/index.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

std::vector<float> gaussian(std::size_t n, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> v(n * dim);
    for (float& x : v) x = normal(rng);
    return v;
}

void normalize_rows(std::vector<float>& v, std::size_t dim) {
    for (std::size_t i = 0; i < v.size(); i += dim) {
        float norm = 0.0f;
        for (std::size_t j = 0; j < dim; ++j) norm += v[i + j] * v[i + j];
        norm = std::sqrt(norm);
        for (std::size_t j = 0; j < dim; ++j) v[i + j] /= norm;
    }
}

hnsw::Index build(const std::vector<float>& data, std::size_t dim, hnsw::Metric metric, hnsw::IndexParams params = {}) {
    hnsw::Index index(dim, metric, params);
    const std::size_t n = data.size() / dim;
    index.reserve(n);
    for (std::size_t i = 0; i < n; ++i) index.add(data.data() + i * dim);
    return index;
}

double recall_at_k(const hnsw::Index& index, const std::vector<float>& data, const std::vector<float>& queries,
                   std::size_t k, std::size_t ef) {
    const std::size_t dim = index.dim();
    const std::size_t n = data.size() / dim;
    const std::size_t nq = queries.size() / dim;
    std::size_t hits = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        const float* query = queries.data() + q * dim;
        const auto truth = hnsw::brute_force_search(data.data(), n, dim, index.metric(), query, k);
        const auto got = index.search(query, k, ef);
        std::set<std::uint32_t> truth_ids;
        for (const auto& r : truth) truth_ids.insert(r.id);
        for (const auto& r : got) hits += truth_ids.count(r.id);
    }
    return static_cast<double>(hits) / static_cast<double>(nq * k);
}

void test_distance_kernels_match_scalar() {
    for (std::size_t dim = 1; dim <= 70; ++dim) {
        const auto a = gaussian(1, dim, dim);
        const auto b = gaussian(1, dim, dim + 1000);
        const float l2_ref = hnsw::detail::l2_sq_scalar(a.data(), b.data(), dim);
        const float dot_ref = hnsw::detail::dot_scalar(a.data(), b.data(), dim);
        const float tol = 1e-4f * (1.0f + std::abs(l2_ref));
        CHECK(std::abs(hnsw::l2_sq(a.data(), b.data(), dim) - l2_ref) <= tol);
        CHECK(std::abs(hnsw::dot(a.data(), b.data(), dim) - dot_ref) <= 1e-4f * (1.0f + std::abs(dot_ref)));
    }
}

void test_empty_index_and_k_zero() {
    hnsw::Index index(8, hnsw::Metric::L2);
    const std::vector<float> q(8, 0.0f);
    CHECK(index.search(q.data(), 5, 50).empty());
    index.add(q.data());
    CHECK(index.search(q.data(), 0, 50).empty());
}

void test_single_element() {
    hnsw::Index index(4, hnsw::Metric::L2);
    const float v[4] = {1, 2, 3, 4};
    CHECK(index.add(v) == 0u);
    const auto r = index.search(v, 3, 10);
    CHECK(r.size() == 1);
    CHECK(r[0].id == 0u);
    CHECK(r[0].distance == 0.0f);
}

void test_recall_l2() {
    const std::size_t dim = 32;
    const auto data = gaussian(3000, dim, 1);
    const auto queries = gaussian(100, dim, 2);
    const auto index = build(data, dim, hnsw::Metric::L2);
    const double recall = recall_at_k(index, data, queries, 10, 200);
    std::printf("  recall@10 (L2, n=3000, d=32, ef=200) = %.4f\n", recall);
    CHECK(recall >= 0.98);
    // A larger beam should never be much worse than a smaller one.
    CHECK(recall_at_k(index, data, queries, 10, 400) >= recall - 0.005);
}

// At small beam widths recall is well below 1, so this catches quality
// regressions that the ef=200 test cannot. Thresholds sit a few points below
// the values measured when the test was written (0.94 at ef=20, 0.99 at ef=40).
void test_recall_small_ef() {
    const std::size_t dim = 16;
    const auto data = gaussian(10000, dim, 21);
    const auto queries = gaussian(200, dim, 22);
    const auto index = build(data, dim, hnsw::Metric::L2);
    const double r20 = recall_at_k(index, data, queries, 10, 20);
    const double r40 = recall_at_k(index, data, queries, 10, 40);
    std::printf("  recall@10 (L2, n=10000, d=16): ef=20 %.4f, ef=40 %.4f\n", r20, r40);
    CHECK(r20 >= 0.90);
    CHECK(r40 >= 0.96);
    CHECK(r40 >= r20);
}

void test_recall_inner_product() {
    const std::size_t dim = 48;
    auto data = gaussian(3000, dim, 3);
    auto queries = gaussian(100, dim, 4);
    normalize_rows(data, dim);
    normalize_rows(queries, dim);
    const auto index = build(data, dim, hnsw::Metric::InnerProduct);
    const double recall = recall_at_k(index, data, queries, 10, 200);
    std::printf("  recall@10 (cosine, n=3000, d=48, ef=200) = %.4f\n", recall);
    CHECK(recall >= 0.97);
}

void test_results_sorted_unique_and_k_larger_than_size() {
    const std::size_t dim = 16;
    const auto data = gaussian(50, dim, 5);
    const auto index = build(data, dim, hnsw::Metric::L2);
    const auto r = index.search(data.data(), 200, 200);
    CHECK(r.size() == 50);
    std::set<std::uint32_t> ids;
    for (std::size_t i = 0; i < r.size(); ++i) {
        ids.insert(r[i].id);
        if (i > 0) CHECK(r[i - 1].distance <= r[i].distance);
    }
    CHECK(ids.size() == r.size());
    CHECK(r[0].id == 0u);
}

void test_duplicates() {
    const std::size_t dim = 8;
    std::vector<float> data = gaussian(200, dim, 6);
    const std::vector<float> dup(data.begin(), data.begin() + dim);
    for (int i = 0; i < 60; ++i) data.insert(data.end(), dup.begin(), dup.end());
    const auto index = build(data, dim, hnsw::Metric::L2);
    const auto r = index.search(dup.data(), 10, 100);
    CHECK(r.size() == 10);
    for (const auto& x : r) CHECK(x.distance == 0.0f);
}

void test_graph_invariants() {
    const std::size_t dim = 16;
    hnsw::IndexParams params;
    params.M = 8;
    const auto data = gaussian(2000, dim, 7);
    const auto index = build(data, dim, hnsw::Metric::L2, params);
    std::size_t upper = 0;
    for (std::uint32_t id = 0; id < index.size(); ++id) {
        const int level = index.level(id);
        if (level > 0) ++upper;
        CHECK(level <= index.max_level());
        for (int layer = 0; layer <= level; ++layer) {
            const auto nb = index.neighbors(id, layer);
            CHECK(nb.size() <= (layer == 0 ? 2 * params.M : params.M));
            std::set<std::uint32_t> unique(nb.begin(), nb.end());
            CHECK(unique.size() == nb.size());
            for (std::uint32_t n : nb) {
                CHECK(n != id);
                CHECK(n < index.size());
                CHECK(index.level(n) >= layer);
            }
        }
        if (id > 0) CHECK(!index.neighbors(id, 0).empty());
    }
    // P(level >= 1) = 1/M with mL = 1/ln(M).
    const double frac = static_cast<double>(upper) / static_cast<double>(index.size());
    const double expected = 1.0 / static_cast<double>(params.M);
    std::printf("  fraction on layer >= 1 = %.4f (expected %.4f)\n", frac, expected);
    CHECK(std::abs(frac - expected) < 0.03);
}

void test_deterministic_build() {
    const std::size_t dim = 16;
    const auto data = gaussian(500, dim, 8);
    const auto a = build(data, dim, hnsw::Metric::L2);
    const auto b = build(data, dim, hnsw::Metric::L2);
    for (std::uint32_t id = 0; id < a.size(); ++id) {
        CHECK(a.level(id) == b.level(id));
        CHECK(a.neighbors(id, 0) == b.neighbors(id, 0));
    }
}

void test_save_load_roundtrip() {
    const std::size_t dim = 24;
    const auto data = gaussian(1000, dim, 9);
    const auto queries = gaussian(20, dim, 10);
    const auto index = build(data, dim, hnsw::Metric::L2);
    const std::string path = "test_index.hnsw";
    index.save(path);
    const auto loaded = hnsw::Index::load(path);
    std::remove(path.c_str());
    CHECK(loaded.size() == index.size());
    CHECK(loaded.max_level() == index.max_level());
    for (std::size_t q = 0; q < 20; ++q) {
        const auto r1 = index.search(queries.data() + q * dim, 10, 64);
        const auto r2 = loaded.search(queries.data() + q * dim, 10, 64);
        CHECK(r1.size() == r2.size());
        for (std::size_t i = 0; i < r1.size() && i < r2.size(); ++i) {
            CHECK(r1[i].id == r2[i].id);
            CHECK(r1[i].distance == r2[i].distance);
        }
    }
}

void test_load_rejects_bad_file() {
    const std::string path = "not_an_index.bin";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        std::fputs("hello world, definitely not an index", f);
        std::fclose(f);
    }
    bool threw = false;
    try {
        (void)hnsw::Index::load(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::remove(path.c_str());
    CHECK(threw);
}

void test_concurrent_search_matches_serial() {
    const std::size_t dim = 32;
    const auto data = gaussian(2000, dim, 11);
    const auto queries = gaussian(64, dim, 12);
    const auto index = build(data, dim, hnsw::Metric::L2);
    std::vector<std::vector<hnsw::SearchResult>> serial(64), parallel(64);
    for (std::size_t q = 0; q < 64; ++q) serial[q] = index.search(queries.data() + q * dim, 10, 100);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (std::size_t q = t; q < 64; q += 4) parallel[q] = index.search(queries.data() + q * dim, 10, 100);
        });
    }
    for (auto& th : threads) th.join();
    for (std::size_t q = 0; q < 64; ++q) {
        CHECK(serial[q].size() == parallel[q].size());
        for (std::size_t i = 0; i < serial[q].size() && i < parallel[q].size(); ++i) {
            CHECK(serial[q][i].id == parallel[q][i].id);
        }
    }
}

void test_add_from_own_storage() {
    const std::size_t dim = 8;
    const auto data = gaussian(10, dim, 13);
    auto index = build(data, dim, hnsw::Metric::L2);
    const std::uint32_t id = index.add(index.vector(3));  // pointer into the index itself
    const auto r = index.search(data.data() + 3 * dim, 2, 20);
    CHECK(id == 10u);
    CHECK(r.size() == 2);
    for (const auto& x : r) CHECK(x.distance == 0.0f);
}

void test_invalid_params() {
    bool threw = false;
    try {
        hnsw::IndexParams p;
        p.M = 1;
        hnsw::Index bad(8, hnsw::Metric::L2, p);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

}  // namespace

int main() {
    struct Test {
        const char* name;
        void (*fn)();
    };
    const Test tests[] = {
        {"distance kernels match scalar", test_distance_kernels_match_scalar},
        {"empty index and k = 0", test_empty_index_and_k_zero},
        {"single element", test_single_element},
        {"recall, L2", test_recall_l2},
        {"recall at small ef", test_recall_small_ef},
        {"recall, inner product", test_recall_inner_product},
        {"results sorted, unique, k > size", test_results_sorted_unique_and_k_larger_than_size},
        {"duplicate vectors", test_duplicates},
        {"graph invariants", test_graph_invariants},
        {"deterministic build", test_deterministic_build},
        {"save / load round trip", test_save_load_roundtrip},
        {"load rejects a bad file", test_load_rejects_bad_file},
        {"concurrent search matches serial", test_concurrent_search_matches_serial},
        {"add from the index's own storage", test_add_from_own_storage},
        {"invalid parameters", test_invalid_params},
    };
    std::printf("SIMD kernels: %s\n", hnsw::simd_enabled() ? "AVX2" : "scalar");
    for (const auto& t : tests) {
        const int before = g_failures;
        std::printf("[ RUN  ] %s\n", t.name);
        t.fn();
        std::printf("[ %s ] %s\n", g_failures == before ? " OK " : "FAIL", t.name);
    }
    if (g_failures > 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("all tests passed\n");
    return EXIT_SUCCESS;
}
