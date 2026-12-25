#pragma once

#include <sys/types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

// libaio's context; only aio.cpp includes <libaio.h>.
struct io_context;

namespace rabitqlib::ivf_ssd::detail {

// The O_DIRECT file descriptor remains valid after a rename.
// Concurrent reads are safe.
class DirectFile {
   public:
    explicit DirectFile(const std::string& path);
    ~DirectFile();
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    [[nodiscard]] int fd() const { return fd_; }
    // Size in bytes when opened.
    [[nodiscard]] uint64_t size() const { return size_; }

    // The buffer, size and offset must be kPageBytes-aligned.
    void read_at(void* buffer, size_t size, uint64_t offset) const;

   private:
    int fd_ = -1;
    uint64_t size_ = 0;
    std::string path_;
};

// Concurrent O_DIRECT writes must target disjoint ranges.
class DirectWriter {
   public:
    explicit DirectWriter(const std::string& path);
    ~DirectWriter();
    DirectWriter(const DirectWriter&) = delete;
    DirectWriter& operator=(const DirectWriter&) = delete;

    // Same alignment requirements as DirectFile::read_at.
    void write_at(const void* data, size_t size, uint64_t offset) const;

    // Free bytes on the file system, or no value if it does not report them.
    [[nodiscard]] std::optional<uint64_t> free_bytes() const;

    // Reserve space for the file; a failure is ignored.
    void preallocate(uint64_t bytes) noexcept;

    // Close the file and report errors, which the destructor ignores.
    void close();

   private:
    int fd_ = -1;
    std::string path_;
};

// Page-aligned read. Its tag must be unique in flight and below kMaxReadsInFlight.
struct ReadRequest {
    void* buffer = nullptr;
    size_t size = 0;
    uint64_t offset = 0;
    uint32_t tag = 0;
};

// A libaio context used by one thread at a time. A forked child must open its own.
// Both reset() and destruction wait for outstanding reads and close the context.
class AioContext {
   public:
    AioContext();
    ~AioContext();
    AioContext(const AioContext&) = delete;
    AioContext& operator=(const AioContext&) = delete;

    // Open a context for up to `max_reads` reads in flight, at most kMaxReadsInFlight.
    // Keeps an open context that is at least as large.
    void open(size_t max_reads);
    // Whether this process opened the context.
    [[nodiscard]] bool is_open() const;
    void reset() noexcept;

    // Reads submitted and not yet collected by poll().
    [[nodiscard]] size_t in_flight() const { return in_flight_; }

    // Requires an open context with room for in_flight() + count reads.
    // Reset the context if submission throws.
    void submit(int fd, const ReadRequest* requests, size_t count);

    // Write the tags of up to `max` completed reads to `tags` and return their number,
    // without waiting. A failed or short read throws std::runtime_error.
    size_t poll(uint32_t* tags, size_t max);

   private:
    struct Slots;  // iocb and io_event arrays, defined in aio.cpp
    io_context* context_ = nullptr;
    pid_t owner_ = 0;       // the process that opened context_
    size_t max_reads_ = 0;  // the size context_ was opened with
    std::unique_ptr<Slots> slots_;
    size_t in_flight_ = 0;
};

}  // namespace rabitqlib::ivf_ssd::detail
