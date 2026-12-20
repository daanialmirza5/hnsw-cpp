// Python bindings: hnsw_cpp.Index wraps hnsw::Index and works on NumPy arrays.
// Batch search releases the GIL and can split queries across threads, which is
// safe because Index::search is const and thread-safe. A reader-writer lock
// keeps add() from running at the same time as search() or save().
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "hnsw/index.hpp"

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

hnsw::Metric parse_metric(const std::string& name) {
    if (name == "l2") return hnsw::Metric::L2;
    if (name == "ip" || name == "cosine") return hnsw::Metric::InnerProduct;
    throw std::invalid_argument("metric must be 'l2', 'ip' or 'cosine'");
}

std::string metric_name(hnsw::Metric m) { return m == hnsw::Metric::L2 ? "l2" : "ip"; }

// Accept a (dim,) vector or an (n, dim) matrix; return it as (n, dim).
py::buffer_info as_matrix(const FloatArray& a, std::size_t dim, const char* what) {
    py::buffer_info info = a.request();
    if (info.ndim == 1) {
        if (static_cast<std::size_t>(info.shape[0]) != dim) throw std::invalid_argument(std::string(what) + " has the wrong dimension");
        info.shape = {1, info.shape[0]};
        info.strides = {info.shape[1] * static_cast<py::ssize_t>(sizeof(float)), static_cast<py::ssize_t>(sizeof(float))};
        info.ndim = 2;
    } else if (info.ndim != 2 || static_cast<std::size_t>(info.shape[1]) != dim) {
        throw std::invalid_argument(std::string(what) + " must have shape (n, " + std::to_string(dim) + ")");
    }
    return info;
}

class PyIndex {
public:
    PyIndex(std::size_t dim, const std::string& metric, std::size_t M, std::size_t ef_construction, std::uint64_t seed)
        : index_(dim, parse_metric(metric), hnsw::IndexParams{M, ef_construction, seed}) {}

    explicit PyIndex(hnsw::Index&& index) : index_(std::move(index)) {}

    py::array_t<std::uint32_t> add(const FloatArray& vectors) {
        const py::buffer_info info = as_matrix(vectors, index_.dim(), "vectors");
        const auto n = static_cast<std::size_t>(info.shape[0]);
        const auto* data = static_cast<const float*>(info.ptr);
        py::array_t<std::uint32_t> ids(static_cast<py::ssize_t>(n));
        auto out = ids.mutable_unchecked<1>();
        {
            py::gil_scoped_release release;
            std::unique_lock<std::shared_mutex> lock(mutex_);
            index_.reserve(index_.size() + n);
            for (std::size_t i = 0; i < n; ++i) out(static_cast<py::ssize_t>(i)) = index_.add(data + i * index_.dim());
        }
        return ids;
    }

    py::tuple search(const FloatArray& queries, std::size_t k, std::size_t ef, int num_threads) const {
        const py::buffer_info info = as_matrix(queries, index_.dim(), "queries");
        const auto nq = static_cast<std::size_t>(info.shape[0]);
        const auto* data = static_cast<const float*>(info.ptr);
        if (k == 0) throw std::invalid_argument("k must be > 0");

        py::array_t<std::int64_t> ids({static_cast<py::ssize_t>(nq), static_cast<py::ssize_t>(k)});
        py::array_t<float> dists({static_cast<py::ssize_t>(nq), static_cast<py::ssize_t>(k)});
        std::int64_t* id_ptr = ids.mutable_data();
        float* dist_ptr = dists.mutable_data();
        {
            py::gil_scoped_release release;
            std::shared_lock<std::shared_mutex> lock(mutex_);
            // Missing results (k > size) are reported as id -1, distance +inf.
            auto run = [&](std::size_t begin, std::size_t end) {
                for (std::size_t q = begin; q < end; ++q) {
                    const auto res = index_.search(data + q * index_.dim(), k, ef);
                    for (std::size_t j = 0; j < k; ++j) {
                        const bool have = j < res.size();
                        id_ptr[q * k + j] = have ? static_cast<std::int64_t>(res[j].id) : -1;
                        dist_ptr[q * k + j] = have ? res[j].distance : std::numeric_limits<float>::infinity();
                    }
                }
            };
            std::size_t threads = num_threads > 0 ? static_cast<std::size_t>(num_threads)
                                                  : std::max(1u, std::thread::hardware_concurrency());
            threads = std::min(threads, std::max<std::size_t>(nq, 1));
            if (threads <= 1) {
                run(0, nq);
            } else {
                std::vector<std::thread> pool;
                const std::size_t chunk = (nq + threads - 1) / threads;
                for (std::size_t t = 0; t < threads; ++t) {
                    const std::size_t begin = t * chunk, end = std::min(nq, begin + chunk);
                    if (begin < end) pool.emplace_back(run, begin, end);
                }
                for (auto& th : pool) th.join();
            }
        }
        return py::make_tuple(ids, dists);
    }

    void save(const std::string& path) const {
        py::gil_scoped_release release;
        std::shared_lock<std::shared_mutex> lock(mutex_);
        index_.save(path);
    }
    std::size_t size() const { return index_.size(); }
    std::size_t dim() const { return index_.dim(); }
    std::string metric() const { return metric_name(index_.metric()); }
    std::size_t M() const { return index_.params().M; }
    std::size_t ef_construction() const { return index_.params().ef_construction; }
    int max_level() const { return index_.max_level(); }
    std::size_t memory_bytes() const { return index_.memory_bytes(); }

private:
    hnsw::Index index_;
    mutable std::shared_mutex mutex_;
};

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "HNSW approximate nearest-neighbour search (header-only C++17 core).";
    m.attr("simd") = hnsw::simd_enabled() ? "avx2" : "scalar";

    py::class_<PyIndex>(m, "Index")
        .def(py::init<std::size_t, const std::string&, std::size_t, std::size_t, std::uint64_t>(), py::arg("dim"),
             py::arg("metric") = "l2", py::arg("M") = 16, py::arg("ef_construction") = 200, py::arg("seed") = 42,
             "Create an empty index. metric is 'l2' (squared Euclidean) or 'ip'/'cosine' (1 - dot product;\n"
             "normalise vectors first for cosine).")
        .def("add", &PyIndex::add, py::arg("vectors"),
             "Add a (dim,) vector or an (n, dim) float32 array. Returns the new ids.")
        .def("search", &PyIndex::search, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64,
             py::arg("num_threads") = 0,
             "Search a (dim,) vector or (n, dim) array. Returns (ids, distances), each (n, k), closest first.\n"
             "Missing results are id -1 and distance inf. num_threads=0 uses all cores.")
        .def("save", &PyIndex::save, py::arg("path"))
        .def_static(
            "load", [](const std::string& path) { return std::make_unique<PyIndex>(hnsw::Index::load(path)); },
            py::arg("path"))
        .def("__len__", &PyIndex::size)
        .def_property_readonly("dim", &PyIndex::dim)
        .def_property_readonly("metric", &PyIndex::metric)
        .def_property_readonly("M", &PyIndex::M)
        .def_property_readonly("ef_construction", &PyIndex::ef_construction)
        .def_property_readonly("max_level", &PyIndex::max_level)
        .def_property_readonly("memory_bytes", &PyIndex::memory_bytes)
        .def("__repr__", [](const PyIndex& i) {
            return "<hnsw_cpp.Index dim=" + std::to_string(i.dim()) + " metric=" + i.metric() +
                   " size=" + std::to_string(i.size()) + ">";
        });
}
