#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>
#include <ff/curve25519.hpp>
#include <ec/xyzz_t.hpp>

using curve25519::fp_t;
using curve25519::CURVE25519_A4;
using Point = xyzz_t<fp_t, fp_t, &CURVE25519_A4>;
using Affine = Point::affine_t;

struct Coordinates {
    unsigned char x[32];
    unsigned char y[32];
};

struct ScalarBytes { unsigned char value[32]; };

constexpr unsigned WINDOW = 5;
constexpr unsigned WINDOWS = (253 + WINDOW - 1) / WINDOW;
constexpr unsigned BUCKETS = 1 << WINDOW;

// A block builds the buckets for one row and one scalar window.
__global__ void buckets(Point *out, const Affine::mem_t *bases,
                        const ScalarBytes *scalars, unsigned size) {
    extern __shared__ int next[];
    __shared__ int heads[BUCKETS];
    const unsigned thread = threadIdx.x;
    if (thread < BUCKETS) heads[thread] = -1;
    __syncthreads();

    unsigned offset = blockIdx.x * WINDOW;
    const auto *row = scalars + size_t(blockIdx.y) * size;
    for (unsigned i = thread; i < size; i += blockDim.x) {
        unsigned digit = row[i].value[offset / 8];
        if (offset / 8 + 1 < 32) digit |= unsigned(row[i].value[offset / 8 + 1]) << 8;
        digit = (digit >> (offset % 8)) & (BUCKETS - 1);
        if (digit) next[i] = atomicExch(&heads[digit], int(i));
    }
    __syncthreads();

    if (thread < BUCKETS) {
        Point weighted;
        weighted.inf();
        // Summation by parts in the next kernel applies each bucket's weight.
        for (int i = heads[thread]; i >= 0; i = next[i]) {
            weighted.add(static_cast<Affine>(bases[i]));
        }
        out[(size_t(blockIdx.y) * WINDOWS + blockIdx.x) * BUCKETS + thread] = weighted;
    }
}

__global__ void reduce_windows(Point *out, const Point *input, unsigned rows) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * WINDOWS) return;
    auto row = input + size_t(i) * BUCKETS;
    Point sum, weighted;
    sum.inf();
    weighted.inf();
    for (unsigned b = BUCKETS - 1; b > 0; --b) {
        sum.add(row[b]);
        weighted.add(sum);
    }
    out[i] = weighted;
}

__global__ void combine(Point *out, const Point *input, unsigned rows) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    const auto *windows = input + size_t(i) * WINDOWS;
    Point result;
    result.inf();
    for (int w = WINDOWS - 1; w >= 0; --w) {
        for (unsigned j = 0; j < WINDOW; ++j) {
            Point copy = result;
            result.add(copy);
        }
        result.add(windows[w]);
    }
    out[i] = result;
}

#ifndef __CUDA_ARCH__
struct Allocation {
    void *address = nullptr;
    ~Allocation() { if (address) cudaFree(address); }
    void reserve(size_t bytes) {
        auto rc = cudaMalloc(&address, bytes);
        if (rc != cudaSuccess) throw rc;
    }
    template<class T> T* get() { return static_cast<T*>(address); }
};

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw status;
}

static Coordinates encode(const Point &result) {
    Coordinates out = {};
    if (result.is_inf()) return out;
    Affine affine = result;
    static_assert(sizeof(Affine) == 2 * sizeof(fp_t));
    static_assert(std::is_trivially_copyable_v<Affine>);
    static_assert(std::is_trivially_copyable_v<fp_t>);
    fp_t coordinates[2];
    std::memcpy(coordinates, &affine, sizeof(affine));
    fp_t::pow_t x, y;
    coordinates[0].to_scalar(x);
    coordinates[1].to_scalar(y);
    std::memcpy(out.x, x, 32);
    std::memcpy(out.y, y, 32);
    return out;
}

extern "C" int spartan_cuda_batch_msm(
    Coordinates *out, const Coordinates *points, const ScalarBytes *scalars,
    unsigned size, unsigned rows) {
    try {
        if (size > 8192 || rows == 0 || size == 0) return cudaErrorInvalidValue;
        std::vector<Affine> bases(size);
        for (unsigned i = 0; i < size; ++i) {
            fp_t x, y;
            x.to(points[i].x, 32, true);
            y.to(points[i].y, 32, true);
            bases[i] = Affine{x, y};
        }
        static_assert(sizeof(Affine::mem_t) == sizeof(Affine));
        constexpr unsigned ROWS_PER_PASS = 128;
        constexpr unsigned THREADS = 128;
        const auto capacity = std::min(rows, ROWS_PER_PASS);
        Allocation d_bases, d_scalars, d_buckets, d_windows, d_results;
        d_bases.reserve(size * sizeof(Affine));
        d_scalars.reserve(size_t(capacity) * size * sizeof(ScalarBytes));
        d_buckets.reserve(size_t(capacity) * WINDOWS * BUCKETS * sizeof(Point));
        d_windows.reserve(size_t(capacity) * WINDOWS * sizeof(Point));
        d_results.reserve(capacity * sizeof(Point));
        check(cudaMemcpy(d_bases.address, bases.data(), size * sizeof(Affine), cudaMemcpyHostToDevice));

        std::vector<Point> results(capacity);
        for (unsigned first = 0; first < rows; first += capacity) {
            auto count = std::min(rows - first, capacity);
            check(cudaMemcpy(d_scalars.address, scalars + size_t(first) * size,
                             size_t(count) * size * sizeof(ScalarBytes), cudaMemcpyHostToDevice));
            buckets<<<dim3(WINDOWS, count), THREADS, size * sizeof(int)>>>(
                d_buckets.get<Point>(), d_bases.get<Affine::mem_t>(),
                d_scalars.get<ScalarBytes>(), size);
            check(cudaGetLastError());
            reduce_windows<<<(count * WINDOWS + THREADS - 1) / THREADS, THREADS>>>(
                d_windows.get<Point>(), d_buckets.get<Point>(), count);
            check(cudaGetLastError());
            combine<<<(count + THREADS - 1) / THREADS, THREADS>>>(
                d_results.get<Point>(), d_windows.get<Point>(), count);
            check(cudaGetLastError());
            check(cudaMemcpy(results.data(), d_results.address, count * sizeof(Point), cudaMemcpyDeviceToHost));
            for (unsigned i = 0; i < count; ++i) out[first + i] = encode(results[i]);
        }
        return 0;
    } catch (cudaError_t error) {
        return error;
    } catch (...) {
        return -1;
    }
}
#endif
