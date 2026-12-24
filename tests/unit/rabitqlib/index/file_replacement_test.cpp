#include "format/file_replacement.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace {
namespace fs = std::filesystem;
using rabitqlib::index_detail::save_replacing;
using rabitqlib::index_detail::temporary_sibling;

class FileReplacementTest : public ::testing::Test {
   protected:
    fs::path directory_;
    std::string path_;

    void SetUp() override {
        directory_ = fs::path(::testing::TempDir()) /
                     (std::string("rabitq_file_replacement_") +
                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(directory_);
        fs::create_directories(directory_);
        path_ = (directory_ / "out.index").string();
    }

    void TearDown() override {
        std::error_code ignored;
        fs::remove_all(directory_, ignored);
    }

    static void write_text(const std::string& path, const std::string& text) {
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output << text;
        if (!output) {
            throw std::runtime_error("cannot write test file");
        }
    }

    static std::string read_text(const std::string& path) {
        std::ifstream input(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    }

    [[nodiscard]] size_t num_entries() const {
        return static_cast<size_t>(
            std::distance(fs::directory_iterator(directory_), fs::directory_iterator())
        );
    }
};

TEST_F(FileReplacementTest, ReplacesFileWithoutLeftovers) {
    write_text(path_, "old");
    std::string written_path;
    save_replacing(path_, [&](const std::string& path) {
        written_path = path;
        write_text(path, "new");
    });
    EXPECT_NE(written_path, path_);
    EXPECT_EQ(read_text(path_), "new");
    EXPECT_EQ(num_entries(), 1U);
}

TEST_F(FileReplacementTest, KeepsPermissionsOfReplacedFiles) {
#ifdef _WIN32
    GTEST_SKIP() << "Windows exposes only a read-only attribute";
#endif
    constexpr auto kMain =
        fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read;
    write_text(path_, "old");
    fs::permissions(path_, kMain);
    save_replacing(path_, [](const std::string& path) { write_text(path, "new"); });
    EXPECT_EQ(read_text(path_), "new");
    EXPECT_EQ(fs::status(path_).permissions(), kMain);
}

TEST_F(FileReplacementTest, CreatesMissingDestination) {
    save_replacing(path_, [](const std::string& path) { write_text(path, "new"); });
    EXPECT_EQ(read_text(path_), "new");
    EXPECT_EQ(num_entries(), 1U);
}

TEST_F(FileReplacementTest, FailedWriteKeepsFilesAndRemovesTemporaries) {
    write_text(path_, "old");
    try {
        save_replacing(path_, [](const std::string& path) {
            write_text(path, "partial");
            throw std::runtime_error("injected write failure");
        });
        FAIL() << "the write failure must propagate";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "injected write failure");
    }
    EXPECT_EQ(read_text(path_), "old");
    EXPECT_EQ(num_entries(), 1U);
}

TEST_F(FileReplacementTest, TemporaryNamesHaveOneLengthInTheDestinationDirectory) {
    constexpr uint64_t kToken = 0x0123456789ABCDEFULL;
    const auto expect_name = [](const std::string& temporary,
                                const std::string& directory) {
        SCOPED_TRACE(temporary);
        ASSERT_EQ(temporary.size(), directory.size() + 30);
        EXPECT_EQ(temporary.compare(0, directory.size() + 10, directory + "rabitqlib-"), 0);
        EXPECT_EQ(
            temporary.find_first_not_of("0123456789abcdef", directory.size() + 10),
            directory.size() + 26
        );
        EXPECT_EQ(temporary.substr(directory.size() + 26), ".tmp");
    };
    expect_name(temporary_sibling("out.index", kToken), "");
    expect_name(temporary_sibling("some/directory/out.index", kToken), "some/directory/");
    expect_name(temporary_sibling("/" + std::string(255, 'n'), kToken), "/");
#ifdef _WIN32
    expect_name(temporary_sibling("C:\\directory\\out.index", kToken), "C:\\directory\\");
    expect_name(temporary_sibling("C:out.index", kToken), "C:");
#endif

    // The name follows the token and the destination, so neither two saves to one file
    // nor saves to two files in one directory share a temporary.
    EXPECT_NE(
        temporary_sibling("out.index", kToken), temporary_sibling("out.index", kToken + 1)
    );
    EXPECT_NE(
        temporary_sibling("out.index", kToken), temporary_sibling("other.index", kToken)
    );
}

TEST_F(FileReplacementTest, NewFilesKeepTheDefaultPermissions) {
    const std::string direct = (directory_ / "direct.index").string();
    write_text(direct, "new");
    save_replacing(path_, [](const std::string& path) { write_text(path, "new"); });
    EXPECT_EQ(fs::status(path_).permissions(), fs::status(direct).permissions());

#ifndef _WIN32
    // A umask without the owner's write bit: the writer's own open must create the
    // temporary, because a file created that way cannot be opened for writing again.
    const std::string read_only = (directory_ / "read_only.index").string();
    const mode_t ambient = ::umask(0222);
    try {
        save_replacing(read_only, [](const std::string& path) { write_text(path, "new"); });
    } catch (const std::exception& error) { ADD_FAILURE() << error.what(); }
    ::umask(ambient);
    EXPECT_EQ(read_text(read_only), "new");
    EXPECT_EQ(
        fs::status(read_only).permissions(),
        fs::perms::owner_read | fs::perms::group_read | fs::perms::others_read
    );
#endif
}

// A name of 255 bytes is the longest that ext4, XFS, Btrfs and APFS accept, so no name
// derived from it by appending a suffix can be created.
TEST_F(FileReplacementTest, SavesDestinationsWithTheLongestFileName) {
    const std::string longest = (directory_ / std::string(255, 'n')).string();
    try {
        write_text(longest, "old");
    } catch (const std::runtime_error&) {
        GTEST_SKIP() << "this file system or path limit does not allow 255-byte names";
    }
    constexpr auto kMain =
        fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read;
    fs::permissions(longest, kMain);

    // A failed save keeps the file and leaves nothing beside it.
    try {
        save_replacing(longest, [](const std::string& path) {
            write_text(path, "partial");
            throw std::runtime_error("injected write failure");
        });
        FAIL() << "the write failure must propagate";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "injected write failure");
    }
    EXPECT_EQ(read_text(longest), "old");
    EXPECT_EQ(num_entries(), 1U);

    // Replacing it keeps its permissions, and saving creates it when it is missing.
    std::string written_path;
    for (const char* text : {"new", "created"}) {
        save_replacing(longest, [&](const std::string& path) {
            written_path = path;
            write_text(path, text);
        });
        EXPECT_EQ(fs::path(written_path).parent_path(), directory_);
        EXPECT_EQ(fs::path(written_path).filename().string().size(), 30U);
        EXPECT_EQ(read_text(longest), text);
        EXPECT_EQ(num_entries(), 1U);
#ifndef _WIN32
        if (std::string(text) == "new") {
            EXPECT_EQ(fs::status(longest).permissions(), kMain);
        }
#endif
        fs::remove(longest);
    }
}

TEST_F(FileReplacementTest, WritesThroughNonRegularDestinationInPlace) {
    // A directory stands in for devices and FIFOs: nothing may be renamed onto it.
    fs::create_directory(path_);
    std::string written_path;
    EXPECT_THROW(
        save_replacing(
            path_,
            [&](const std::string& path) {
                written_path = path;
                throw std::runtime_error("cannot open the destination");
            }
        ),
        std::runtime_error
    );
    EXPECT_EQ(written_path, path_);
    EXPECT_TRUE(fs::is_directory(path_));
    EXPECT_EQ(num_entries(), 1U);
}

TEST_F(FileReplacementTest, WritesThroughSymbolicLinkInPlace) {
    const std::string target = (directory_ / "target.index").string();
    write_text(target, "old");
    std::error_code error;
    fs::create_symlink(target, path_, error);
    if (error) {
        GTEST_SKIP() << "symbolic links are unavailable: " << error.message();
    }
    save_replacing(path_, [](const std::string& path) { write_text(path, "new"); });
    EXPECT_TRUE(fs::is_symlink(path_));
    EXPECT_EQ(read_text(target), "new");
    EXPECT_EQ(num_entries(), 2U);
}
}  // namespace
