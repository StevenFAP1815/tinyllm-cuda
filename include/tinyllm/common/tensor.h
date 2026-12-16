#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace tinyllm {

template <typename T, std::size_t Alignment = 64>
struct AlignedAllocator {
    using value_type = T;
    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    AlignedAllocator() noexcept = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    T* allocate(std::size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Alignment}));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t{Alignment}); }

    template <typename U>
    bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept { return true; }
    template <typename U>
    bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept { return false; }
};

template <typename T>
class Tensor {
public:
    using Shape = std::vector<std::size_t>;

    Tensor() = default;
    explicit Tensor(Shape shape, T fill = T{}) : shape_(std::move(shape)) {
        data_.assign(count(shape_), fill);
    }
    Tensor(std::initializer_list<std::size_t> shape, T fill = T{})
        : Tensor(Shape(shape), fill) {}

    const Shape& shape() const { return shape_; }
    std::size_t rank() const { return shape_.size(); }
    std::size_t dim(std::size_t i) const { return shape_.at(i); }
    std::size_t numel() const { return data_.size(); }
    std::size_t bytes() const { return data_.size() * sizeof(T); }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }
    T* begin() { return data_.data(); }
    T* end() { return data_.data() + data_.size(); }
    const T* begin() const { return data_.data(); }
    const T* end() const { return data_.data() + data_.size(); }

    T& operator[](std::size_t i) { return data_[i]; }
    const T& operator[](std::size_t i) const { return data_[i]; }

    template <typename... Index>
    T& at(Index... idx) {
        return data_[offset({static_cast<std::size_t>(idx)...})];
    }
    template <typename... Index>
    const T& at(Index... idx) const {
        return data_[offset({static_cast<std::size_t>(idx)...})];
    }

    T* row(std::size_t i) { return data_.data() + i * row_stride(); }
    const T* row(std::size_t i) const { return data_.data() + i * row_stride(); }

    void reshape(Shape shape) {
        if (count(shape) != numel()) throw std::invalid_argument("Tensor::reshape: numel distinto");
        shape_ = std::move(shape);
    }

    void fill(T value) { std::fill(data_.begin(), data_.end(), value); }

    std::string shape_string() const {
        std::string s = "[";
        for (std::size_t i = 0; i < shape_.size(); ++i) {
            s += std::to_string(shape_[i]) + (i + 1 < shape_.size() ? ", " : "");
        }
        return s + "]";
    }

private:
    static std::size_t count(const Shape& shape) {
        return std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                               [](std::size_t a, std::size_t b) { return a * b; });
    }

    std::size_t row_stride() const { return shape_.empty() ? 0 : numel() / shape_[0]; }

    std::size_t offset(std::initializer_list<std::size_t> idx) const {
        if (idx.size() != shape_.size()) {
            throw std::out_of_range("Tensor::at: se esperaban " + std::to_string(shape_.size()) +
                                    " índices");
        }
        std::size_t off = 0, d = 0;
        for (std::size_t i : idx) {
            if (i >= shape_[d]) throw std::out_of_range("Tensor::at: índice fuera de rango");
            off = off * shape_[d] + i;
            ++d;
        }
        return off;
    }

    Shape shape_;
    std::vector<T, AlignedAllocator<T>> data_;
};

}
