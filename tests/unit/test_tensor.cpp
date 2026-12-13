#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "tinyllm/common/compare.h"
#include "tinyllm/common/tensor.h"

using tinyllm::Tensor;

TEST(Tensor, ShapeAndCount) {
    Tensor<float> t({2, 3, 4}, 1.5f);
    EXPECT_EQ(t.rank(), 3u);
    EXPECT_EQ(t.numel(), 24u);
    EXPECT_EQ(t.bytes(), 24u * sizeof(float));
    EXPECT_EQ(t.shape_string(), "[2, 3, 4]");
    for (float v : t) EXPECT_EQ(v, 1.5f);
}

TEST(Tensor, DataIsAlignedTo64Bytes) {
    for (std::size_t n : {1u, 3u, 17u, 1000u}) {
        Tensor<float> t({n});
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(t.data()) % 64, 0u) << "n=" << n;
    }
}

TEST(Tensor, RowMajorIndexing) {
    Tensor<int> t({2, 3});
    for (std::size_t i = 0; i < t.numel(); ++i) t[i] = static_cast<int>(i);
    EXPECT_EQ(t.at(0, 0), 0);
    EXPECT_EQ(t.at(0, 2), 2);
    EXPECT_EQ(t.at(1, 0), 3);
    EXPECT_EQ(t.at(1, 2), 5);
    EXPECT_EQ(t.row(1)[1], 4);
}

TEST(Tensor, AtChecksBounds) {
    Tensor<float> t({2, 3});
    EXPECT_THROW(t.at(2, 0), std::out_of_range);
    EXPECT_THROW(t.at(0, 3), std::out_of_range);
    EXPECT_THROW(t.at(0), std::out_of_range);  // número de índices incorrecto
}

TEST(Tensor, ReshapeKeepsData) {
    Tensor<int> t({2, 6});
    t.at(1, 0) = 42;
    t.reshape({3, 4});
    EXPECT_EQ(t.at(1, 2), 42);  // posición lineal 6
    EXPECT_THROW(t.reshape({5, 5}), std::invalid_argument);
}

TEST(Compare, IdenticalArraysPass) {
    const float a[] = {1.0f, -2.0f, 3.5f};
    const auto r = tinyllm::compare(a, a, 3);
    EXPECT_TRUE(r.ok);
    EXPECT_EQ(r.max_abs_error, 0.0);
}

TEST(Compare, ToleranceCombinesAbsoluteAndRelative) {
    const float expected[] = {1000.0f, 0.0f};
    const float close[] = {1000.05f, 5e-6f};  // relativo 5e-5 y absoluto 5e-6: dentro
    const float far[] = {1000.5f, 0.0f};      // relativo 5e-4: fuera
    EXPECT_TRUE(tinyllm::compare(close, expected, 2, {1e-5f, 1e-4f}).ok);
    const auto r = tinyllm::compare(far, expected, 2, {1e-5f, 1e-4f});
    EXPECT_FALSE(r.ok);
    EXPECT_EQ(r.mismatches, 1u);
    EXPECT_EQ(r.worst_index, 0u);
    EXPECT_NEAR(r.max_rel_error, 5e-4, 1e-6);
}

TEST(Compare, NanIsAlwaysAMismatch) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float a[] = {nan};
    EXPECT_FALSE(tinyllm::compare(a, a, 1).ok);
}
