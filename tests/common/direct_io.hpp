#ifndef RABITQ_TEST_DIRECT_IO_HPP
#define RABITQ_TEST_DIRECT_IO_HPP

#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <string>

#include "temp_file.hpp"

namespace rabitq_test {

inline constexpr const char* kNoDirectIoMessage =
    "the test temporary directory does not support O_DIRECT; set TEST_TMPDIR to a "
    "directory on a disk file system";

// Probe the test directory once per process.
inline bool temp_dir_supports_direct_io() {
    static const bool supported = [] {
        const std::string path = ::testing::TempDir() + process_unique("direct-io-probe");
        const int fd =
            ::open(path.c_str(), O_WRONLY | O_CREAT | O_DIRECT | O_CLOEXEC, 0600);
        if (fd < 0) {
            return false;
        }
        ::close(fd);
        ::unlink(path.c_str());
        return true;
    }();
    return supported;
}

inline bool direct_io_required() {
    const char* value = std::getenv("RABITQ_REQUIRE_DIRECT_IO");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

}  // namespace rabitq_test

// RABITQ_REQUIRE_DIRECT_IO=1 makes missing O_DIRECT support a failure.
#define RABITQ_SKIP_WITHOUT_DIRECT_IO()                        \
    do {                                                       \
        if (!::rabitq_test::temp_dir_supports_direct_io()) {   \
            if (::rabitq_test::direct_io_required()) {         \
                FAIL() << ::rabitq_test::kNoDirectIoMessage;   \
            }                                                  \
            GTEST_SKIP() << ::rabitq_test::kNoDirectIoMessage; \
        }                                                      \
    } while (false)

#endif  // RABITQ_TEST_DIRECT_IO_HPP
