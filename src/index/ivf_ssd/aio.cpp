#include "aio.hpp"

#include <fcntl.h>
#include <libaio.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>

#include "layout.hpp"
#include "rabitqlib/utils/path.hpp"

namespace rabitqlib::ivf_ssd::detail {
namespace {
std::string error_text(int error) { return std::generic_category().message(error); }

// File systems without O_DIRECT support can reject open() with EINVAL.
std::string open_error(const char* action, const std::string& path, int error) {
    std::string message =
        std::string("IVF-SSD cannot ") + action + " " + path + ": " + error_text(error);
    if (error == EINVAL) {
        message += " (the file system does not support O_DIRECT; use a disk file system)";
    }
    return message;
}
}  // namespace

DirectFile::DirectFile(const std::string& path) : path_(path) {
    fd_ = ::open(io_impl::filesystem_path(path).c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) {
        throw std::runtime_error(open_error("open", path, errno));
    }
    struct stat info{};
    if (::fstat(fd_, &info) != 0) {
        const int error = errno;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error(
            "IVF-SSD cannot read the size of " + path + ": " + error_text(error)
        );
    }
    size_ = static_cast<uint64_t>(info.st_size);
}

DirectFile::~DirectFile() {
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

void DirectFile::read_at(void* buffer, size_t size, uint64_t offset) const {
    auto* out = static_cast<char*>(buffer);
    size_t done = 0;
    while (done < size) {
        const ssize_t result =
            ::pread(fd_, out + done, size - done, static_cast<off_t>(offset + done));
        if (result < 0) {
            const int error = errno;
            if (error == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "IVF-SSD cannot read " + path_ + ": " + error_text(error)
            );
        }
        if (result == 0) {
            throw std::runtime_error("IVF-SSD read past the end of " + path_);
        }
        done += static_cast<size_t>(result);
    }
}

DirectWriter::DirectWriter(const std::string& path) : path_(path) {
    fd_ = ::open(
        io_impl::filesystem_path(path).c_str(),
        O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT,
        0666
    );
    if (fd_ < 0) {
        throw std::runtime_error(open_error("create", path, errno));
    }
}

DirectWriter::~DirectWriter() {
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

void DirectWriter::write_at(const void* data, size_t size, uint64_t offset) const {
    const auto* in = static_cast<const char*>(data);
    size_t done = 0;
    while (done < size) {
        const ssize_t result =
            ::pwrite(fd_, in + done, size - done, static_cast<off_t>(offset + done));
        if (result < 0) {
            const int error = errno;
            if (error == EINTR) {
                continue;
            }
            throw std::runtime_error(
                "IVF-SSD cannot write " + path_ + ": " + error_text(error)
            );
        }
        if (result == 0) {
            throw std::runtime_error(
                "IVF-SSD cannot write " + path_ + ": nothing was written"
            );
        }
        done += static_cast<size_t>(result);
    }
}

std::optional<uint64_t> DirectWriter::free_bytes() const {
    struct statvfs volume{};
    // A file system without a size limit reports a size of zero.
    if (::fstatvfs(fd_, &volume) != 0 || volume.f_blocks == 0) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(volume.f_bavail) * volume.f_frsize;
}

void DirectWriter::preallocate(uint64_t bytes) noexcept {
    static_cast<void>(::fallocate(fd_, 0, 0, static_cast<off_t>(bytes)));
}

void DirectWriter::close() {
    const int fd = fd_;
    fd_ = -1;
    if (::close(fd) != 0) {
        const int error = errno;
        throw std::runtime_error(
            "IVF-SSD cannot close " + path_ + ": " + error_text(error)
        );
    }
}

// Each tag indexes both the kernel request and its read parameters.
struct AioContext::Slots {
    std::array<iocb, kMaxReadsInFlight> requests{};
    std::array<ReadRequest, kMaxReadsInFlight> reads{};
    std::array<bool, kMaxReadsInFlight> busy{};
    std::array<iocb*, kMaxReadsInFlight> batch{};
    std::array<io_event, kMaxReadsInFlight> events{};
};

AioContext::AioContext() : slots_(std::make_unique<Slots>()) {}

AioContext::~AioContext() { reset(); }

bool AioContext::is_open() const { return context_ != nullptr && owner_ == ::getpid(); }

void AioContext::open(size_t max_reads) {
    assert(max_reads != 0 && max_reads <= kMaxReadsInFlight && in_flight_ == 0);
    if (is_open() && max_reads_ >= max_reads) {
        return;
    }
    reset();
    io_context_t context = nullptr;
    // The kernel reserves max_reads events of the system-wide fs.aio-max-nr. libaio returns
    // the negated error code.
    const int result = io_setup(static_cast<int>(max_reads), &context);
    if (result < 0) {
        if (result == -EAGAIN) {
            throw std::runtime_error(
                "IVF-SSD cannot create an asynchronous I/O context: too many asynchronous "
                "I/O contexts; raise fs.aio-max-nr"
            );
        }
        throw std::runtime_error(
            "IVF-SSD cannot create an asynchronous I/O context: " + error_text(-result)
        );
    }
    context_ = context;
    owner_ = ::getpid();
    max_reads_ = max_reads;
}

void AioContext::reset() noexcept {
    // After fork(), only the parent can use or destroy its context.
    if (is_open()) {
        // Wait for outstanding reads before reusing their buffers.
        io_destroy(context_);
    }
    context_ = nullptr;
    in_flight_ = 0;
    slots_->busy.fill(false);
}

void AioContext::submit(int fd, const ReadRequest* requests, size_t count) {
    assert(context_ != nullptr && count <= max_reads_ - in_flight_);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t slot = requests[i].tag;
        assert(slot < kMaxReadsInFlight && !slots_->busy[slot]);
        iocb& request = slots_->requests[slot];
        io_prep_pread(
            &request,
            fd,
            requests[i].buffer,
            requests[i].size,
            static_cast<long long>(requests[i].offset)
        );
        slots_->reads[slot] = requests[i];
        slots_->busy[slot] = true;
        slots_->batch[i] = &request;
    }
    size_t submitted = 0;
    while (submitted < count) {
        const int result = io_submit(
            context_, static_cast<long>(count - submitted), slots_->batch.data() + submitted
        );
        if (result == -EINTR || result == -EAGAIN) {
            continue;
        }
        if (result <= 0) {
            in_flight_ += submitted;
            throw std::runtime_error(
                "IVF-SSD cannot submit asynchronous reads: " +
                (result == 0 ? std::string("none was accepted") : error_text(-result))
            );
        }
        submitted += static_cast<size_t>(result);
    }
    in_flight_ += count;
}

size_t AioContext::poll(uint32_t* tags, size_t max) {
    timespec no_wait{0, 0};
    const int result = io_getevents(
        context_,
        0,
        static_cast<long>(std::min(max, kMaxReadsInFlight)),
        slots_->events.data(),
        &no_wait
    );
    if (result == -EINTR) {
        return 0;
    }
    if (result < 0) {
        throw std::runtime_error(
            "IVF-SSD cannot collect asynchronous reads: " + error_text(-result)
        );
    }
    const auto collected = static_cast<size_t>(result);
    for (size_t i = 0; i < collected; ++i) {
        const io_event& event = slots_->events[i];
        const std::ptrdiff_t index = event.obj - slots_->requests.data();
        assert(
            index >= 0 && index < static_cast<std::ptrdiff_t>(kMaxReadsInFlight) &&
            slots_->busy[static_cast<size_t>(index)]
        );
        const auto slot = static_cast<uint32_t>(index);
        const ReadRequest& read = slots_->reads[slot];
        // res holds the bytes read, or a negated error code in an unsigned field.
        const auto bytes = static_cast<long>(event.res);
        if (bytes < 0) {
            throw std::runtime_error(
                "IVF-SSD read at offset " + std::to_string(read.offset) +
                " failed: " + error_text(static_cast<int>(-bytes))
            );
        }
        if (static_cast<uint64_t>(bytes) != read.size) {
            throw std::runtime_error(
                "IVF-SSD short read at offset " + std::to_string(read.offset) + ": " +
                std::to_string(bytes) + " of " + std::to_string(read.size) + " bytes"
            );
        }
        tags[i] = read.tag;
        slots_->busy[slot] = false;
        --in_flight_;
    }
    return collected;
}

}  // namespace rabitqlib::ivf_ssd::detail
