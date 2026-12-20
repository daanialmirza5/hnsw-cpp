// A header-only HNSW (Hierarchical Navigable Small World) index.
//
// Implements the algorithm from Malkov & Yashunin, "Efficient and robust
// approximate nearest neighbor search using Hierarchical Navigable Small World
// graphs", IEEE TPAMI 2020 (arXiv:1603.09320):
//   - exponentially decaying random level per element (mL = 1 / ln M),
//   - greedy descent through the upper layers,
//   - beam search with a dynamic candidate list of size ef on each layer,
//   - the neighbour-selection heuristic (Algorithm 4) when linking and when
//     shrinking an over-full neighbour list.
//
// Thread safety: `search` is const and may be called from many threads at
// once. `add`, `reserve` and `load` must not run concurrently with anything.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hnsw/distance.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#define HNSW_PREFETCH(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0)
#elif defined(__GNUC__) || defined(__clang__)
#define HNSW_PREFETCH(ptr) __builtin_prefetch(ptr)
#else
#define HNSW_PREFETCH(ptr) ((void)0)
#endif

namespace hnsw {

struct IndexParams {
    std::size_t M = 16;                 // links per element on layers >= 1 (2*M on layer 0)
    std::size_t ef_construction = 200;  // beam width while building
    std::uint64_t seed = 42;            // seed for the level generator
};

struct SearchResult {
    std::uint32_t id;
    float distance;
};

class Index {
public:
    Index(std::size_t dim, Metric metric, IndexParams params = {})
        : dim_(dim),
          metric_(metric),
          params_(params),
          max_m_(params.M),
          max_m0_(2 * params.M),
          level_mult_(params.M > 1 ? 1.0 / std::log(static_cast<double>(params.M)) : 1.0),
          rng_(params.seed),
          pool_(std::make_unique<VisitedPool>()) {
        if (dim == 0) throw std::invalid_argument("dim must be > 0");
        if (params.M < 2) throw std::invalid_argument("M must be >= 2");
        if (params.ef_construction == 0) throw std::invalid_argument("ef_construction must be > 0");
    }

    /// Pre-allocate room for `n` elements to avoid re-allocation while adding.
    void reserve(std::size_t n) {
        data_.reserve(n * dim_);
        levels_.reserve(n);
        links0_.reserve(n * stride0());
        upper_.reserve(n);
    }

    /// Insert a vector and return its id (ids are assigned 0, 1, 2, ...).
    std::uint32_t add(const float* vec) {
        if (size_ >= std::numeric_limits<std::uint32_t>::max()) {
            throw std::length_error("index is full");
        }
        const float* data_begin = data_.data();
        if (vec >= data_begin && vec < data_begin + data_.size()) {
            // The caller passed a pointer into our own storage; copy it first
            // because appending may re-allocate.
            const std::vector<float> copy(vec, vec + dim_);
            return add(copy.data());
        }

        const auto id = static_cast<std::uint32_t>(size_);
        const int level = random_level();
        data_.insert(data_.end(), vec, vec + dim_);
        levels_.push_back(level);
        links0_.resize(links0_.size() + stride0(), 0u);
        upper_.emplace_back(static_cast<std::size_t>(level) * (max_m_ + 1), 0u);
        ++size_;

        if (id == 0) {
            entry_ = 0;
            max_level_ = level;
            return id;
        }

        const float* q = vector(id);
        std::uint32_t ep = entry_;
        float ep_dist = dist(q, vector(ep));
        if (level < max_level_) {
            ep = greedy_descent(q, ep, ep_dist, max_level_, level);
        }

        auto visited = pool_->acquire(size_);
        for (int layer = std::min(level, max_level_); layer >= 0; --layer) {
            (*visited).reset(size_);  // each layer is a separate search
            auto found = search_layer(q, ep, ep_dist, params_.ef_construction, layer, *visited);
            std::vector<Candidate> candidates = drain_sorted(found);
            ep = candidates.front().second;
            ep_dist = candidates.front().first;
            const std::vector<Candidate> selected = select_neighbors(candidates, max_m_);
            connect(id, selected, layer);
        }

        if (level > max_level_) {
            max_level_ = level;
            entry_ = id;
        }
        return id;
    }

    /// Return up to `k` approximate nearest neighbours of `query`, closest
    /// first. `ef` is the beam width (raised to `k` if smaller): higher values
    /// give better recall and slower queries.
    std::vector<SearchResult> search(const float* query, std::size_t k, std::size_t ef) const {
        if (size_ == 0 || k == 0) return {};
        ef = std::max(ef, k);

        std::uint32_t ep = entry_;
        float ep_dist = dist(query, vector(ep));
        ep = greedy_descent(query, ep, ep_dist, max_level_, 0);

        auto visited = pool_->acquire(size_);
        auto found = search_layer(query, ep, ep_dist, ef, 0, *visited);
        while (found.size() > k) found.pop();

        std::vector<SearchResult> out(found.size());
        for (std::size_t i = out.size(); i-- > 0;) {
            out[i] = SearchResult{found.top().second, found.top().first};
            found.pop();
        }
        return out;
    }

    std::size_t size() const { return size_; }
    std::size_t dim() const { return dim_; }
    Metric metric() const { return metric_; }
    const IndexParams& params() const { return params_; }
    int max_level() const { return max_level_; }
    int level(std::uint32_t id) const { return levels_.at(id); }
    const float* vector(std::uint32_t id) const { return data_.data() + static_cast<std::size_t>(id) * dim_; }

    /// Neighbour ids of `id` on `layer` (for inspection and tests).
    std::vector<std::uint32_t> neighbors(std::uint32_t id, int layer) const {
        if (id >= size_ || layer < 0 || layer > levels_[id]) {
            throw std::out_of_range("no such element or layer");
        }
        const std::uint32_t* l = links(id, layer);
        return std::vector<std::uint32_t>(l + 1, l + 1 + l[0]);
    }

    /// Bytes held by vectors, links and levels (excludes allocator overhead).
    std::size_t memory_bytes() const {
        std::size_t bytes = data_.capacity() * sizeof(float) + links0_.capacity() * sizeof(std::uint32_t) +
                            levels_.capacity() * sizeof(int) + upper_.capacity() * sizeof(std::vector<std::uint32_t>);
        for (const auto& u : upper_) bytes += u.capacity() * sizeof(std::uint32_t);
        return bytes;
    }

    /// Write the index to a binary file (native byte order).
    void save(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("cannot open " + path + " for writing");
        out.write(kMagic, sizeof(kMagic));
        write_pod(out, kVersion);
        write_pod(out, static_cast<std::uint32_t>(metric_));
        write_pod(out, static_cast<std::uint64_t>(dim_));
        write_pod(out, static_cast<std::uint64_t>(params_.M));
        write_pod(out, static_cast<std::uint64_t>(params_.ef_construction));
        write_pod(out, params_.seed);
        write_pod(out, static_cast<std::uint64_t>(size_));
        write_pod(out, static_cast<std::int32_t>(max_level_));
        write_pod(out, entry_);
        write_vec(out, levels_);
        write_vec(out, data_);
        write_vec(out, links0_);
        for (const auto& u : upper_) write_vec(out, u);
        if (!out) throw std::runtime_error("failed while writing " + path);
    }

    /// Read an index written by `save`.
    static Index load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + path);
        char magic[sizeof(kMagic)];
        in.read(magic, sizeof(magic));
        if (!in || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
            throw std::runtime_error(path + " is not an hnsw-cpp index");
        }
        if (read_pod<std::uint32_t>(in) != kVersion) throw std::runtime_error("unsupported index version");
        const auto metric_raw = read_pod<std::uint32_t>(in);
        if (metric_raw > static_cast<std::uint32_t>(Metric::InnerProduct)) throw std::runtime_error("bad metric");
        const auto dim = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        IndexParams params;
        params.M = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        params.ef_construction = static_cast<std::size_t>(read_pod<std::uint64_t>(in));
        params.seed = read_pod<std::uint64_t>(in);
        const auto size = static_cast<std::size_t>(read_pod<std::uint64_t>(in));

        Index index(dim, static_cast<Metric>(metric_raw), params);
        index.max_level_ = read_pod<std::int32_t>(in);
        index.entry_ = read_pod<std::uint32_t>(in);
        index.size_ = size;
        index.levels_.resize(size);
        index.data_.resize(size * dim);
        index.links0_.resize(size * index.stride0());
        read_vec(in, index.levels_);
        read_vec(in, index.data_);
        read_vec(in, index.links0_);
        index.upper_.resize(size);
        for (std::size_t i = 0; i < size; ++i) {
            const int lvl = index.levels_[i];
            if (lvl < 0 || lvl > kMaxLevel) throw std::runtime_error("corrupt index: bad level");
            index.upper_[i].resize(static_cast<std::size_t>(lvl) * (index.max_m_ + 1));
            read_vec(in, index.upper_[i]);
        }
        if (!in) throw std::runtime_error("truncated index file " + path);
        if (size > 0 && (index.entry_ >= size || index.max_level_ != index.levels_[index.entry_])) {
            throw std::runtime_error("corrupt index: bad entry point");
        }
        // Continue the level sequence deterministically if more elements are added.
        index.rng_.seed(params.seed ^ static_cast<std::uint64_t>(size));
        return index;
    }

private:
    using Candidate = std::pair<float, std::uint32_t>;  // (distance, id)
    using MaxHeap = std::priority_queue<Candidate>;
    using MinHeap = std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>>;

    static constexpr char kMagic[8] = {'H', 'N', 'S', 'W', 'C', 'P', 'P', '1'};
    static constexpr std::uint32_t kVersion = 1;
    static constexpr int kMaxLevel = 32;

    // Visited set with an epoch counter, so clearing it is O(1).
    struct VisitedList {
        std::vector<std::uint32_t> tags;
        std::uint32_t epoch = 0;

        void reset(std::size_t n) {
            if (tags.size() < n) tags.resize(n, 0u);
            if (++epoch == 0) {
                std::fill(tags.begin(), tags.end(), 0u);
                epoch = 1;
            }
        }
        bool insert(std::uint32_t id) {  // true if newly visited
            if (tags[id] == epoch) return false;
            tags[id] = epoch;
            return true;
        }
    };

    // Pool of visited lists so concurrent searches do not share state.
    class VisitedPool {
    public:
        class Lease {
        public:
            Lease(VisitedPool* pool, std::unique_ptr<VisitedList> list) : pool_(pool), list_(std::move(list)) {}
            Lease(const Lease&) = delete;
            Lease& operator=(const Lease&) = delete;
            ~Lease() { pool_->release(std::move(list_)); }
            VisitedList& operator*() { return *list_; }

        private:
            VisitedPool* pool_;
            std::unique_ptr<VisitedList> list_;
        };

        Lease acquire(std::size_t n) {
            std::unique_ptr<VisitedList> list;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!free_.empty()) {
                    list = std::move(free_.back());
                    free_.pop_back();
                }
            }
            if (!list) list = std::make_unique<VisitedList>();
            list->reset(n);
            return Lease(this, std::move(list));
        }

    private:
        void release(std::unique_ptr<VisitedList> list) {
            std::lock_guard<std::mutex> lock(mutex_);
            free_.push_back(std::move(list));
        }

        std::mutex mutex_;
        std::vector<std::unique_ptr<VisitedList>> free_;
    };

    std::size_t stride0() const { return max_m0_ + 1; }

    float dist(const float* a, const float* b) const { return distance(metric_, a, b, dim_); }

    // Each neighbour list is [count, id_1, ..., id_max].
    std::uint32_t* links(std::uint32_t id, int layer) {
        return layer == 0 ? &links0_[static_cast<std::size_t>(id) * stride0()]
                          : &upper_[id][static_cast<std::size_t>(layer - 1) * (max_m_ + 1)];
    }
    const std::uint32_t* links(std::uint32_t id, int layer) const {
        return const_cast<Index*>(this)->links(id, layer);
    }

    int random_level() {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double r = -std::log(1.0 - uniform(rng_)) * level_mult_;
        return std::min(static_cast<int>(r), kMaxLevel);
    }

    // Walk greedily from `ep` on layers (from, to], returning the closest element found.
    std::uint32_t greedy_descent(const float* q, std::uint32_t ep, float& ep_dist, int from, int to) const {
        for (int layer = from; layer > to; --layer) {
            bool changed = true;
            while (changed) {
                changed = false;
                const std::uint32_t* l = links(ep, layer);
                for (std::uint32_t i = 1; i <= l[0]; ++i) {
                    const float d = dist(q, vector(l[i]));
                    if (d < ep_dist) {
                        ep_dist = d;
                        ep = l[i];
                        changed = true;
                    }
                }
            }
        }
        return ep;
    }

    // Beam search on one layer (Algorithm 2). Returns a max-heap of at most `ef` results.
    MaxHeap search_layer(const float* q, std::uint32_t ep, float ep_dist, std::size_t ef, int layer,
                         VisitedList& visited) const {
        MaxHeap top;
        MinHeap candidates;
        visited.insert(ep);
        top.emplace(ep_dist, ep);
        candidates.emplace(ep_dist, ep);

        while (!candidates.empty()) {
            const Candidate current = candidates.top();
            if (current.first > top.top().first && top.size() >= ef) break;
            candidates.pop();

            const std::uint32_t* l = links(current.second, layer);
            const std::uint32_t count = l[0];
            if (count > 0) HNSW_PREFETCH(vector(l[1]));
            for (std::uint32_t i = 1; i <= count; ++i) {
                if (i < count) {
                    HNSW_PREFETCH(vector(l[i + 1]));
                    HNSW_PREFETCH(visited.tags.data() + l[i + 1]);
                }
                const std::uint32_t n = l[i];
                if (!visited.insert(n)) continue;
                const float d = dist(q, vector(n));
                if (top.size() < ef || d < top.top().first) {
                    candidates.emplace(d, n);
                    top.emplace(d, n);
                    if (top.size() > ef) top.pop();
                }
            }
        }
        return top;
    }

    static std::vector<Candidate> drain_sorted(MaxHeap& heap) {
        std::vector<Candidate> out(heap.size());
        for (std::size_t i = out.size(); i-- > 0;) {
            out[i] = heap.top();
            heap.pop();
        }
        return out;  // ascending by distance
    }

    // Neighbour-selection heuristic (Algorithm 4, without extending candidates):
    // keep a candidate only if it is closer to the base element than to every
    // neighbour already kept. This spreads links in different directions.
    std::vector<Candidate> select_neighbors(const std::vector<Candidate>& sorted, std::size_t m) const {
        if (sorted.size() <= m) return sorted;
        std::vector<Candidate> kept;
        kept.reserve(m);
        for (const Candidate& c : sorted) {
            if (kept.size() >= m) break;
            const float* cv = vector(c.second);
            bool good = true;
            for (const Candidate& k : kept) {
                if (dist(cv, vector(k.second)) < c.first) {
                    good = false;
                    break;
                }
            }
            if (good) kept.push_back(c);
        }
        return kept;
    }

    // Link `id` to `selected` on `layer`, adding the reverse links and
    // re-pruning any neighbour whose list would overflow.
    void connect(std::uint32_t id, const std::vector<Candidate>& selected, int layer) {
        const std::size_t max_links = layer == 0 ? max_m0_ : max_m_;
        std::uint32_t* own = links(id, layer);
        own[0] = static_cast<std::uint32_t>(selected.size());
        for (std::size_t i = 0; i < selected.size(); ++i) own[1 + i] = selected[i].second;

        std::vector<Candidate> pool;
        for (const Candidate& s : selected) {
            const std::uint32_t n = s.second;
            std::uint32_t* nl = links(n, layer);
            const std::uint32_t count = nl[0];
            if (count < max_links) {
                nl[1 + count] = id;
                nl[0] = count + 1;
                continue;
            }
            const float* nv = vector(n);
            pool.clear();
            pool.emplace_back(s.first, id);
            for (std::uint32_t i = 1; i <= count; ++i) pool.emplace_back(dist(nv, vector(nl[i])), nl[i]);
            std::sort(pool.begin(), pool.end());
            const std::vector<Candidate> kept = select_neighbors(pool, max_links);
            nl[0] = static_cast<std::uint32_t>(kept.size());
            for (std::size_t i = 0; i < kept.size(); ++i) nl[1 + i] = kept[i].second;
        }
    }

    template <typename T>
    static void write_pod(std::ofstream& out, const T& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }
    template <typename T>
    static void write_vec(std::ofstream& out, const std::vector<T>& v) {
        if (!v.empty()) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    }
    template <typename T>
    static T read_pod(std::ifstream& in) {
        T value{};
        in.read(reinterpret_cast<char*>(&value), sizeof(T));
        if (!in) throw std::runtime_error("truncated index file");
        return value;
    }
    template <typename T>
    static void read_vec(std::ifstream& in, std::vector<T>& v) {
        if (!v.empty()) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    }

    std::size_t dim_;
    Metric metric_;
    IndexParams params_;
    std::size_t max_m_;
    std::size_t max_m0_;
    double level_mult_;
    std::mt19937_64 rng_;

    std::size_t size_ = 0;
    int max_level_ = -1;
    std::uint32_t entry_ = 0;

    std::vector<float> data_;
    std::vector<int> levels_;
    std::vector<std::uint32_t> links0_;
    std::vector<std::vector<std::uint32_t>> upper_;

    std::unique_ptr<VisitedPool> pool_;
};

}  // namespace hnsw
