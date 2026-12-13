#include <gtest/gtest.h>

#include <atomic>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "tinyllm/common/stopwatch.h"
#include "tinyllm/common/thread_pool.h"

using tinyllm::ThreadPool;

// Cada índice se procesa exactamente una vez, para distintos hilos y tamaños.
class ThreadPoolCoverage : public ::testing::TestWithParam<std::size_t> {};

TEST_P(ThreadPoolCoverage, EveryIndexVisitedOnce) {
    ThreadPool pool(GetParam());
    for (std::size_t n : {0u, 1u, 2u, 7u, 100u, 1001u}) {
        std::vector<int> visits(n, 0);
        pool.parallel_for(0, n, [&](std::size_t lo, std::size_t hi) {
            for (std::size_t i = lo; i < hi; ++i) ++visits[i];  // bloques disjuntos: sin carreras
        });
        for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(visits[i], 1) << "n=" << n << " i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Threads, ThreadPoolCoverage, ::testing::Values(1, 2, 3, 4, 8));

TEST(ThreadPool, ParallelSumMatchesSequential) {
    ThreadPool pool(4);
    std::vector<long long> values(100000);
    std::iota(values.begin(), values.end(), 1);
    std::atomic<long long> total{0};
    pool.parallel_for(0, values.size(), [&](std::size_t lo, std::size_t hi) {
        long long local = 0;  // suma local y una sola escritura atómica por bloque
        for (std::size_t i = lo; i < hi; ++i) local += values[i];
        total += local;
    });
    EXPECT_EQ(total.load(), 100000LL * 100001LL / 2);
}

TEST(ThreadPool, RespectsOffsetRange) {
    ThreadPool pool(3);
    std::atomic<std::size_t> min_seen{1000}, max_seen{0};
    pool.parallel_for(10, 20, [&](std::size_t lo, std::size_t hi) {
        std::size_t cur = min_seen.load();
        while (lo < cur && !min_seen.compare_exchange_weak(cur, lo)) {}
        cur = max_seen.load();
        while (hi > cur && !max_seen.compare_exchange_weak(cur, hi)) {}
    });
    EXPECT_EQ(min_seen.load(), 10u);
    EXPECT_EQ(max_seen.load(), 20u);
}

TEST(ThreadPool, MinChunkLimitsSplitting) {
    ThreadPool pool(4);
    std::atomic<int> chunks{0};
    pool.parallel_for(0, 10, [&](std::size_t, std::size_t) { ++chunks; }, /*min_chunk=*/8);
    EXPECT_EQ(chunks.load(), 2);  // ceil(10 / 8) bloques, no 4
}

TEST(ThreadPool, ExceptionPropagatesToCaller) {
    ThreadPool pool(4);
    EXPECT_THROW(pool.parallel_for(0, 100,
                                   [](std::size_t lo, std::size_t) {
                                       if (lo > 0) throw std::runtime_error("fallo en un trabajador");
                                   }),
                 std::runtime_error);
    // El pool sigue utilizable después de una excepción.
    std::atomic<int> count{0};
    pool.parallel_for(0, 4, [&](std::size_t lo, std::size_t hi) { count += static_cast<int>(hi - lo); });
    EXPECT_EQ(count.load(), 4);
}

TEST(ThreadPool, ManyConsecutiveCalls) {
    // Simula el uso del motor: miles de parallel_for cortos seguidos (uno por operación).
    ThreadPool pool(4);
    std::atomic<long> total{0};
    for (int iter = 0; iter < 2000; ++iter) {
        pool.parallel_for(0, 64, [&](std::size_t lo, std::size_t hi) { total += static_cast<long>(hi - lo); });
    }
    EXPECT_EQ(total.load(), 2000L * 64);
}

TEST(Stopwatch, IsMonotonic) {
    tinyllm::Stopwatch sw;
    const double t1 = sw.elapsed_us();
    const double t2 = sw.elapsed_us();
    EXPECT_GE(t1, 0.0);
    EXPECT_GE(t2, t1);
    EXPECT_GE(tinyllm::time_ms([] {}), 0.0);
}
