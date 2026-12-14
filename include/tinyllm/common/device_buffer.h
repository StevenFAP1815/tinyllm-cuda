#pragma once
// DeviceBuffer<T>: un arreglo en la memoria de la GPU con dueño único (RAII).
//
// cudaMalloc en el constructor y cudaFree en el destructor: la memoria se libera aunque una
// prueba falle o una excepción salga a mitad de camino. Se puede mover (para guardarlo en una
// clase, como el motor GPU de la etapa 4) pero no copiar: dos dueños liberarían dos veces.
// Compila con nvcc o emulado (cuda_compat.h); en modo emulado la "GPU" es memoria del proceso.

#include <cstddef>
#include <utility>

#include "tinyllm/common/cuda_compat.h"

namespace tinyllm {

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t n) : n_(n) {
        if (n_ > 0) TINYLLM_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), n_ * sizeof(T)));
    }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), n_(std::exchange(other.n_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = std::exchange(other.ptr_, nullptr);
            n_ = std::exchange(other.n_, 0);
        }
        return *this;
    }

    T* get() const { return ptr_; }
    std::size_t size() const { return n_; }
    std::size_t bytes() const { return n_ * sizeof(T); }

    // Copias síncronas de los primeros `count` elementos (por defecto, todos).
    void upload(const T* host, std::size_t count) {
        if (count > 0) TINYLLM_CUDA_CHECK(cudaMemcpy(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T* host, std::size_t count) const {
        if (count > 0) TINYLLM_CUDA_CHECK(cudaMemcpy(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

private:
    void release() {
        if (ptr_) cudaFree(ptr_);
        ptr_ = nullptr;
        n_ = 0;
    }

    T* ptr_ = nullptr;
    std::size_t n_ = 0;
};

}  // namespace tinyllm
