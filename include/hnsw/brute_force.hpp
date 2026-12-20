// Exact k-nearest-neighbour search, used as ground truth and as a baseline.
#pragma once

#include <cstddef>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

#include "hnsw/distance.hpp"
#include "hnsw/index.hpp"

namespace hnsw {

/// Scan all `n` rows of `data` (row-major, `dim` floats each) and return the
/// `k` closest to `query`, closest first.
inline std::vector<SearchResult> brute_force_search(const float* data, std::size_t n, std::size_t dim, Metric metric,
                                                    const float* query, std::size_t k) {
    std::priority_queue<std::pair<float, std::uint32_t>> top;  // max-heap of the best k so far
    for (std::size_t i = 0; i < n; ++i) {
        const float d = distance(metric, query, data + i * dim, dim);
        if (top.size() < k) {
            top.emplace(d, static_cast<std::uint32_t>(i));
        } else if (k > 0 && d < top.top().first) {
            top.pop();
            top.emplace(d, static_cast<std::uint32_t>(i));
        }
    }
    std::vector<SearchResult> out(top.size());
    for (std::size_t i = out.size(); i-- > 0;) {
        out[i] = SearchResult{top.top().second, top.top().first};
        top.pop();
    }
    return out;
}

}  // namespace hnsw
