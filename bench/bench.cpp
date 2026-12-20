// Build an index from a .fbin file, then sweep ef and report recall@k,
// single-thread queries per second and latency percentiles as JSON.
//
//   hnsw_bench --base base.fbin --query query.fbin --gt gt.ibin --metric l2
//              --M 16 --efc 200 --ef 10,20,40,80 --k 10 --out result.json
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hnsw/brute_force.hpp"
#include "hnsw/index.hpp"
#include "hnsw/io.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Args {
    std::string base, query, gt, out = "result.json", name = "dataset";
    hnsw::Metric metric = hnsw::Metric::L2;
    std::size_t M = 16, efc = 200, k = 10, brute_queries = 200;
    std::vector<std::size_t> efs = {10, 20, 40, 80, 120, 200, 400, 800};
};

std::vector<std::size_t> parse_list(const std::string& s) {
    std::vector<std::size_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(std::stoul(item));
    return out;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
        const std::string val = argv[++i];
        if (key == "--base") a.base = val;
        else if (key == "--query") a.query = val;
        else if (key == "--gt") a.gt = val;
        else if (key == "--out") a.out = val;
        else if (key == "--name") a.name = val;
        else if (key == "--metric") {
            if (val == "l2") a.metric = hnsw::Metric::L2;
            else if (val == "ip" || val == "cosine") a.metric = hnsw::Metric::InnerProduct;
            else throw std::invalid_argument("metric must be l2 or ip");
        } else if (key == "--M") a.M = std::stoul(val);
        else if (key == "--efc") a.efc = std::stoul(val);
        else if (key == "--k") a.k = std::stoul(val);
        else if (key == "--ef") a.efs = parse_list(val);
        else if (key == "--brute-queries") a.brute_queries = std::stoul(val);
        else throw std::invalid_argument("unknown option " + key);
    }
    if (a.base.empty() || a.query.empty() || a.gt.empty()) {
        throw std::invalid_argument("--base, --query and --gt are required");
    }
    return a;
}

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const std::size_t i = std::min(v.size() - 1, static_cast<std::size_t>(p * static_cast<double>(v.size())));
    return v[i];
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse(argc, argv);
        const auto base = hnsw::read_bin<float>(args.base);
        const auto queries = hnsw::read_bin<float>(args.query);
        const auto gt = hnsw::read_bin<std::int32_t>(args.gt);
        if (queries.cols != base.cols) throw std::runtime_error("query and base dimensions differ");
        if (gt.rows != queries.rows || gt.cols < args.k) throw std::runtime_error("ground truth does not match queries/k");
        std::fprintf(stderr, "%s: base %zu x %zu, %zu queries, SIMD %s\n", args.name.c_str(), base.rows, base.cols,
                     queries.rows, hnsw::simd_enabled() ? "AVX2" : "scalar");

        hnsw::IndexParams params;
        params.M = args.M;
        params.ef_construction = args.efc;
        hnsw::Index index(base.cols, args.metric, params);
        index.reserve(base.rows);
        const auto t_build = Clock::now();
        for (std::size_t i = 0; i < base.rows; ++i) {
            index.add(base.row(i));
            if ((i + 1) % 100000 == 0) std::fprintf(stderr, "  added %zu (%.1fs)\n", i + 1, seconds_since(t_build));
        }
        const double build_s = seconds_since(t_build);
        std::fprintf(stderr, "build: %.1fs, %.1f MiB\n", build_s, static_cast<double>(index.memory_bytes()) / 1048576.0);

        // Exact search on a subset of queries gives the brute-force baseline speed.
        const std::size_t nb = std::min(args.brute_queries, queries.rows);
        const auto t_brute = Clock::now();
        std::size_t sink = 0;
        for (std::size_t q = 0; q < nb; ++q) {
            sink += hnsw::brute_force_search(base.values.data(), base.rows, base.cols, args.metric, queries.row(q), args.k)
                        .front()
                        .id;
        }
        const double brute_qps = static_cast<double>(nb) / seconds_since(t_brute);

        std::ostringstream sweep;
        for (std::size_t e = 0; e < args.efs.size(); ++e) {
            const std::size_t ef = args.efs[e];
            std::vector<double> latencies_us(queries.rows);
            std::vector<std::vector<hnsw::SearchResult>> results(queries.rows);
            const auto t0 = Clock::now();
            for (std::size_t q = 0; q < queries.rows; ++q) {
                const auto tq = Clock::now();
                results[q] = index.search(queries.row(q), args.k, ef);
                latencies_us[q] = seconds_since(tq) * 1e6;
            }
            const double total_s = seconds_since(t0);
            std::size_t hits = 0;  // scored after timing so bookkeeping is not counted
            for (std::size_t q = 0; q < queries.rows; ++q) {
                std::set<std::int32_t> truth(gt.row(q), gt.row(q) + args.k);
                for (const auto& r : results[q]) hits += truth.count(static_cast<std::int32_t>(r.id));
            }
            const double recall = static_cast<double>(hits) / static_cast<double>(queries.rows * args.k);
            const double qps = static_cast<double>(queries.rows) / total_s;
            std::fprintf(stderr, "ef=%4zu recall@%zu=%.4f qps=%9.0f p50=%.0fus p99=%.0fus\n", ef, args.k, recall, qps,
                         percentile(latencies_us, 0.50), percentile(latencies_us, 0.99));
            sweep << (e ? ",\n    " : "    ") << "{\"ef\": " << ef << ", \"recall\": " << recall << ", \"qps\": " << qps
                  << ", \"p50_us\": " << percentile(latencies_us, 0.50)
                  << ", \"p99_us\": " << percentile(latencies_us, 0.99) << "}";
        }

        std::ofstream out(args.out);
        out << "{\n  \"implementation\": \"hnsw-cpp\",\n  \"dataset\": \"" << args.name << "\",\n"
            << "  \"n\": " << base.rows << ", \"dim\": " << base.cols << ", \"queries\": " << queries.rows
            << ", \"k\": " << args.k << ",\n"
            << "  \"metric\": \"" << (args.metric == hnsw::Metric::L2 ? "l2" : "ip") << "\",\n"
            << "  \"M\": " << args.M << ", \"ef_construction\": " << args.efc << ",\n"
            << "  \"simd\": \"" << (hnsw::simd_enabled() ? "avx2" : "scalar") << "\",\n"
            << "  \"build_seconds\": " << build_s << ",\n"
            << "  \"index_bytes\": " << index.memory_bytes() << ",\n"
            << "  \"brute_force_qps\": " << brute_qps << ",\n"
            << "  \"sweep\": [\n" << sweep.str() << "\n  ]\n}\n";
        std::fprintf(stderr, "brute force: %.1f qps (checksum %zu)\nwrote %s\n", brute_qps, sink, args.out.c_str());
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
