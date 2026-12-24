#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <vector>

// Reading and writing .fvecs and .ivecs files, and reading .bvecs files, with the standard
// library only. Each record is a 32-bit dimension followed by that many values of 4 bytes
// (1 byte in .bvecs files), in the byte order of the machine; every record of a file has
// the same dimension.
namespace vecs_example {

// A rows x cols matrix stored row by row in one contiguous array, the layout the index
// and k-means classes take.
template <typename T>
struct Matrix {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<T> values;

    [[nodiscard]] const T* data() const { return values.data(); }
    [[nodiscard]] const T& operator()(size_t row, size_t col) const {
        return values[(row * cols) + col];
    }
};

// An index path from a command-line argument, for the save and load functions of the index
// classes. They take UTF-8 on Windows, where argv is in the active code page; on POSIX
// both are the native path bytes, which this keeps.
inline std::string index_path(const char* argument) {
    // u8string() returns std::string in C++17 and std::u8string since C++20.
    const auto utf8 = std::filesystem::path(argument).u8string();
    return std::string(utf8.begin(), utf8.end());
}

template <typename T>
Matrix<T> read_vecs(const std::filesystem::path& path) {
    static_assert(
        sizeof(T) == 4 || sizeof(T) == 1,
        ".fvecs and .ivecs values have 4 bytes, .bvecs values 1"
    );
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("File does not exist: " + path.string());
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open " + path.string());
    }
    Matrix<T> matrix;
    matrix.values.reserve(std::filesystem::file_size(path) / sizeof(T));
    uint32_t dimension = 0;
    while (input.read(reinterpret_cast<char*>(&dimension), sizeof(dimension))) {
        if (dimension == 0 || (matrix.rows > 0 && dimension != matrix.cols)) {
            throw std::runtime_error(
                path.string() + ": every vector must have the same positive dimension"
            );
        }
        matrix.cols = dimension;
        const size_t offset = matrix.values.size();
        matrix.values.resize(offset + dimension);
        if (!input.read(
                reinterpret_cast<char*>(matrix.values.data() + offset),
                static_cast<std::streamsize>(dimension * sizeof(T))
            )) {
            throw std::runtime_error(path.string() + ": the last vector is incomplete");
        }
        ++matrix.rows;
    }
    if (input.gcount() != 0) {
        throw std::runtime_error(path.string() + ": the last dimension is incomplete");
    }
    if (matrix.rows == 0) {
        throw std::runtime_error(path.string() + " contains no vectors");
    }
    return matrix;
}

template <typename T>
void write_vecs(
    const std::filesystem::path& path, const T* data, size_t rows, size_t cols
) {
    static_assert(sizeof(T) == 4, ".fvecs and .ivecs values have 4 bytes");
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path, std::ios::binary);
    const auto dimension = static_cast<uint32_t>(cols);
    for (size_t row = 0; row < rows; ++row) {
        output.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
        output.write(
            reinterpret_cast<const char*>(data + (row * cols)),
            static_cast<std::streamsize>(cols * sizeof(T))
        );
    }
    output.close();
}

}  // namespace vecs_example
