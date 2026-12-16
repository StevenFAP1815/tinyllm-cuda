#include <gtest/gtest.h>

#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

#include "tinyllm/sampling/sampling.h"

namespace {

using namespace tinyllm::sampling;

std::vector<float> logits_of(const std::vector<double>& probs) {
    std::vector<float> l;
    for (double p : probs) l.push_back(static_cast<float>(std::log(p)));
    return l;
}

TEST(Sampling, GreedyIsArgmaxWithFirstOnTies) {
    const std::vector<float> l = {0.5f, 2.0f, -1.0f, 2.0f};
    EXPECT_EQ(argmax(l.data(), 4), 1);
    SamplingParams p;
    EXPECT_EQ(sample(l.data(), 4, p, 0.99f), 1);
    p.top_k = 3;
    p.top_p = 0.1f;
    EXPECT_EQ(sample(l.data(), 4, p, 0.0f), 1);
}

TEST(Sampling, UniformIsInRangeReproducibleAndCentered) {
    double sum = 0;
    for (std::uint64_t s = 0; s < 100000; ++s) {
        const float u = uniform(42, s);
        ASSERT_GE(u, 0.0f);
        ASSERT_LT(u, 1.0f);
        sum += u;
    }
    EXPECT_NEAR(sum / 100000, 0.5, 0.005);
    EXPECT_EQ(uniform(7, 3), uniform(7, 3));
    EXPECT_NE(uniform(7, 3), uniform(7, 4));
    EXPECT_NE(uniform(7, 3), uniform(8, 3));
}

TEST(Sampling, InverseCdfPicksTheRightToken) {
    const std::vector<float> l(4, 0.0f);
    SamplingParams p;
    p.temperature = 1.0f;
    EXPECT_EQ(sample(l.data(), 4, p, 0.0f), 0);
    EXPECT_EQ(sample(l.data(), 4, p, 0.3f), 1);
    EXPECT_EQ(sample(l.data(), 4, p, 0.6f), 2);
    EXPECT_EQ(sample(l.data(), 4, p, 0.99f), 3);
}

TEST(Sampling, TopKKeepsTheKLargest) {
    const auto l = logits_of({0.1, 0.4, 0.05, 0.3, 0.15});
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 2;
    std::set<int> seen;
    for (int i = 0; i < 1000; ++i) seen.insert(sample(l.data(), 5, p, uniform(1, i)));
    EXPECT_EQ(seen, (std::set<int>{1, 3}));
    p.top_k = 1;
    for (int i = 0; i < 100; ++i) EXPECT_EQ(sample(l.data(), 5, p, uniform(2, i)), 1);
}

TEST(Sampling, TopPKeepsTheSmallestPrefixThatReachesP) {
    const auto l = logits_of({0.5, 0.3, 0.15, 0.05});
    SamplingParams p;
    p.temperature = 1.0f;
    const auto tokens_with = [&](float top_p) {
        p.top_p = top_p;
        std::set<int> seen;
        for (int i = 0; i < 2000; ++i) seen.insert(sample(l.data(), 4, p, uniform(3, i)));
        return seen;
    };
    EXPECT_EQ(tokens_with(0.45f), (std::set<int>{0}));
    EXPECT_EQ(tokens_with(0.7f), (std::set<int>{0, 1}));
    EXPECT_EQ(tokens_with(0.9f), (std::set<int>{0, 1, 2}));
    EXPECT_EQ(tokens_with(1.0f), (std::set<int>{0, 1, 2, 3}));
}

TEST(Sampling, TopPIsAppliedToTheTopKDistribution) {
    const auto l = logits_of({0.5, 0.3, 0.15, 0.05});
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 2;
    p.top_p = 0.6f;
    for (int i = 0; i < 500; ++i) EXPECT_EQ(sample(l.data(), 4, p, uniform(4, i)), 0);
}

TEST(Sampling, FrequenciesFollowTheTemperedSoftmax) {
    const std::vector<float> l = {1.0f, 0.0f, -0.5f, 2.0f, 0.3f};
    for (float T : {0.5f, 1.0f, 2.0f}) {
        SamplingParams p;
        p.temperature = T;
        std::vector<double> expected(l.size()), count(l.size());
        double z = 0;
        for (std::size_t i = 0; i < l.size(); ++i) z += expected[i] = std::exp((l[i] - 2.0) / T);
        const int n = 200000;
        for (int i = 0; i < n; ++i) count[sample(l.data(), 5, p, uniform(5, i))] += 1;
        for (std::size_t i = 0; i < l.size(); ++i) EXPECT_NEAR(count[i] / n, expected[i] / z, 0.006) << "T=" << T;
    }
}

TEST(Sampling, SameSeedSameSequence) {
    std::vector<float> l(100);
    for (int i = 0; i < 100; ++i) l[i] = std::sin(i * 1.3f) * 3;
    SamplingParams p;
    p.temperature = 0.8f;
    p.top_k = 40;
    p.top_p = 0.9f;
    std::vector<int> a, b, c;
    for (int i = 0; i < 50; ++i) {
        a.push_back(sample(l.data(), 100, p, uniform(11, i)));
        b.push_back(sample(l.data(), 100, p, uniform(11, i)));
        c.push_back(sample(l.data(), 100, p, uniform(12, i)));
    }
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
}

TEST(Sampling, BatchIsRowByRow) {
    const std::vector<float> l = {0, 5, 0,  3, 0, 0};
    const std::vector<float> u = {0.5f, 0.5f};
    std::vector<int> t(2);
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 1;
    sample_batch(l.data(), 2, 3, p, u.data(), t.data());
    EXPECT_EQ(t, (std::vector<int>{1, 0}));
}

TEST(Sampling, RejectsInvalidParameters) {
    const std::vector<float> l = {0, 1};
    SamplingParams p;
    p.temperature = 1.0f;
    p.top_p = 0.0f;
    EXPECT_THROW(sample(l.data(), 2, p, 0.5f), std::invalid_argument);
    p.top_p = 1.5f;
    EXPECT_THROW(sample(l.data(), 2, p, 0.5f), std::invalid_argument);
    p.top_p = 1.0f;
    p.top_k = -1;
    EXPECT_THROW(sample(l.data(), 2, p, 0.5f), std::invalid_argument);
    p.top_k = 0;
    EXPECT_THROW(sample(l.data(), 0, p, 0.5f), std::invalid_argument);
}

}
