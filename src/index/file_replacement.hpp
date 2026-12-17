#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <system_error>

#include "rabitqlib/utils/path.hpp"

namespace rabitqlib::index_detail {

// Only a missing or regular destination can be replaced by renaming a sibling onto it.
// Devices, FIFOs, directories and symbolic links keep being written through in place.
inline bool replaceable_by_rename(const std::string& filename) {
    std::error_code error;
    const auto type =
        std::filesystem::symlink_status(io_impl::filesystem_path(filename), error).type();
    return type == std::filesystem::file_type::not_found ||
           type == std::filesystem::file_type::regular;
}

// Give a replacement the permission bits of the regular file it replaces. Ownership and
// hard links are not carried over; a file system that cannot change permissions keeps
// the replacement's defaults rather than failing the save.
inline void copy_permissions(const std::string& existing, const std::string& replacement) {
    std::error_code error;
    const auto status = std::filesystem::status(io_impl::filesystem_path(existing), error);
    if (error || status.type() != std::filesystem::file_type::regular) {
        return;
    }
    std::filesystem::permissions(
        io_impl::filesystem_path(replacement),
        status.permissions(),
        std::filesystem::perm_options::replace,
        error
    );
}

// A name in the directory of `filename` for its temporary file. The name has the same
// length whatever the destination is called, so a destination whose name is as long as
// the file system allows can still be saved. Besides `token` it depends on the
// destination, so saves to different files in one directory keep separate temporaries
// even when their tokens are equal.
inline std::string temporary_sibling(const std::string& filename, uint64_t token) {
#if defined(_WIN32)
    // A colon ends a drive, as in "C:name". These ASCII bytes are separators in UTF-8 too.
    const size_t separator = filename.find_last_of("/\\:");
#else
    const size_t separator = filename.rfind('/');
#endif
    token ^= std::hash<std::string>{}(filename);
    constexpr char kDigits[] = "0123456789abcdef";
    std::string digits(16, '0');
    for (auto digit = digits.rbegin(); digit != digits.rend(); ++digit) {
        *digit = kDigits[token & 0xFU];
        token >>= 4U;
    }
    return filename.substr(0, separator == std::string::npos ? 0 : separator + 1) +
           "rabitqlib-" + digits + ".tmp";
}

// Save through a temporary sibling that replaces `filename` only after `write` succeeds,
// so a failed save leaves any existing file unchanged and removes what it wrote.
// A replaced file keeps its permission bits, but not its owner or other hard links.
// `write(path)` writes the file at `path`. If the destination exists but is not a
// regular file, it is written in place instead.
template <class Write>
void save_replacing(const std::string& filename, Write write) {
    if (!replaceable_by_rename(filename)) {
        write(filename);
        return;
    }

    // A random name keeps concurrent saves to one destination from sharing a temporary.
    std::random_device random;
    const uint64_t token = (static_cast<uint64_t>(random()) << 32U) ^ random();
    const std::string temporary = temporary_sibling(filename, token);
    try {
        write(temporary);
        copy_permissions(filename, temporary);
        std::filesystem::rename(
            io_impl::filesystem_path(temporary), io_impl::filesystem_path(filename)
        );
    } catch (...) {
        try {
            std::error_code ignored;
            std::filesystem::remove(io_impl::filesystem_path(temporary), ignored);
        } catch (...) {  // NOLINT(bugprone-empty-catch): report the save failure instead.
        }
        throw;
    }
}

}  // namespace rabitqlib::index_detail
