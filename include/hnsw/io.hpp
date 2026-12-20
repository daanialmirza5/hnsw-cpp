// Readers for the .fbin / .ibin formats used by big-ann-benchmarks:
// a uint32 row count, a uint32 column count, then row-major values.
#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hnsw {

template <typename T>
struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<T> values;

    const T* row(std::size_t i) const { return values.data() + i * cols; }
};

template <typename T>
Matrix<T> read_bin(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::uint32_t header[2] = {0, 0};
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in) throw std::runtime_error(path + ": missing header");
    Matrix<T> m;
    m.rows = header[0];
    m.cols = header[1];
    m.values.resize(m.rows * m.cols);
    in.read(reinterpret_cast<char*>(m.values.data()), static_cast<std::streamsize>(m.values.size() * sizeof(T)));
    if (!in) throw std::runtime_error(path + ": file is shorter than its header says");
    return m;
}

}  // namespace hnsw
