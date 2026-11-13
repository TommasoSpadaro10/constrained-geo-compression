#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <span>
#include <array>

namespace nn {

/* ==========================================================================
 * MILESTONE 1 (Task Architetto): MemoryArena & TensorView
 * Pre-allocazione unica con puntatori allineati a 32/64 byte (Cache Line / AVX2),
 * garantendo ZERO allocazioni dinamiche (malloc/new) durante il loop critico
 * di compressione/decompressione.
 * ========================================================================== */
class MemoryArena {
public:
    explicit MemoryArena(size_t capacity_bytes, size_t default_alignment = 64)
        : capacity_(align_up(capacity_bytes, default_alignment)),
          offset_(0),
          default_alignment_(default_alignment)
    {
        if (default_alignment == 0 || (default_alignment & (default_alignment - 1)) != 0) {
            throw std::invalid_argument("MemoryArena alignment must be a power of 2.");
        }
        void* ptr = std::aligned_alloc(default_alignment_, capacity_);
        if (!ptr) {
            throw std::bad_alloc();
        }
        buffer_ = static_cast<uint8_t*>(ptr);
    }

    ~MemoryArena() {
        std::free(buffer_);
    }

    MemoryArena(const MemoryArena&) = delete;
    MemoryArena& operator=(const MemoryArena&) = delete;

    MemoryArena(MemoryArena&& other) noexcept
        : buffer_(other.buffer_),
          capacity_(other.capacity_),
          offset_(other.offset_),
          default_alignment_(other.default_alignment_)
    {
        other.buffer_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
    }

    MemoryArena& operator=(MemoryArena&& other) noexcept {
        if (this != &other) {
            std::free(buffer_);
            buffer_ = other.buffer_;
            capacity_ = other.capacity_;
            offset_ = other.offset_;
            default_alignment_ = other.default_alignment_;
            other.buffer_ = nullptr;
            other.capacity_ = 0;
            other.offset_ = 0;
        }
        return *this;
    }

    /* Alloca un blocco grezzo allineato a `alignment` (32 o 64 byte) in O(1) */
    [[nodiscard]] void* allocate_bytes(size_t num_bytes, size_t alignment = 64) {
        size_t aligned_offset = align_up(offset_, alignment);
        if (aligned_offset + num_bytes > capacity_) {
            throw std::bad_alloc();
        }
        void* ptr = buffer_ + aligned_offset;
        offset_ = aligned_offset + num_bytes;
        return ptr;
    }

    /* Alloca un array tipizzato di `count` elementi allineato a `alignment` */
    template <typename T>
    [[nodiscard]] T* allocate(size_t count, size_t alignment = 64) {
        return static_cast<T*>(allocate_bytes(count * sizeof(T), alignment));
    }

    template <typename T>
    [[nodiscard]] std::span<T> allocate_span(size_t count, size_t alignment = 64) {
        return std::span<T>(allocate<T>(count, alignment), count);
    }

    /* Checkpoint / Reset istantaneo in O(1) per riuso dello scratchpad nel loop critico */
    [[nodiscard]] size_t save_marker() const noexcept { return offset_; }

    void restore_marker(size_t marker) noexcept {
        if (marker <= offset_) {
            offset_ = marker;
        }
    }

    void reset() noexcept { offset_ = 0; }

    [[nodiscard]] size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] size_t used() const noexcept { return offset_; }
    [[nodiscard]] size_t remaining() const noexcept { return capacity_ - offset_; }

private:
    static constexpr size_t align_up(size_t val, size_t align) noexcept {
        return (val + align - 1u) & ~(align - 1u);
    }

    uint8_t* buffer_{nullptr};
    size_t   capacity_{0};
    size_t   offset_{0};
    size_t   default_alignment_{64};
};

/* RAII Scope Guard per rilascio deterministico dello scratchpad su MemoryArena */
class ArenaScope {
public:
    explicit ArenaScope(MemoryArena& arena) noexcept
        : arena_(arena), marker_(arena.save_marker()) {}
    ~ArenaScope() noexcept { arena_.restore_marker(marker_); }

    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;

private:
    MemoryArena& arena_;
    size_t marker_;
};

/* ==========================================================================
 * TensorView: Vista non-owning multidimensionale (1D/2D/3D) zero-copy
 * su memoria allineata fornita da MemoryArena.
 * ========================================================================== */
template <typename T = float>
class TensorView {
public:
    TensorView(T* data, size_t d0) noexcept
        : data_(data), dims_{d0, 1, 1}, rank_(1), size_(d0) {}

    TensorView(T* data, size_t d0, size_t d1) noexcept
        : data_(data), dims_{d0, d1, 1}, rank_(2), size_(d0 * d1) {}

    TensorView(T* data, size_t d0, size_t d1, size_t d2) noexcept
        : data_(data), dims_{d0, d1, d2}, rank_(3), size_(d0 * d1 * d2) {}

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t rank() const noexcept { return rank_; }
    [[nodiscard]] size_t dim(size_t idx) const noexcept { return dims_[idx]; }

    [[nodiscard]] std::span<T> span() noexcept { return {data_, size_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, size_}; }

    [[nodiscard]] T& operator()(size_t i) noexcept { return data_[i]; }
    [[nodiscard]] const T& operator()(size_t i) const noexcept { return data_[i]; }

    [[nodiscard]] T& operator()(size_t y, size_t x) noexcept {
        return data_[y * dims_[1] + x];
    }
    [[nodiscard]] const T& operator()(size_t y, size_t x) const noexcept {
        return data_[y * dims_[1] + x];
    }

    [[nodiscard]] T& operator()(size_t z, size_t y, size_t x) noexcept {
        return data_[(z * dims_[1] + y) * dims_[2] + x];
    }
    [[nodiscard]] const T& operator()(size_t z, size_t y, size_t x) const noexcept {
        return data_[(z * dims_[1] + y) * dims_[2] + x];
    }

    [[nodiscard]] bool is_aligned(size_t alignment = 32) const noexcept {
        return (reinterpret_cast<uintptr_t>(data_) & (alignment - 1u)) == 0u;
    }

private:
    T* data_;
    std::array<size_t, 3> dims_;
    size_t rank_;
    size_t size_;
};

} // namespace nn
