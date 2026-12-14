#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "tinyllm/bench/measure.h"
#include "tinyllm/bench/results.h"
#include "tinyllm/bench/stats.h"

using namespace tinyllm::bench;

TEST(Stats, OddNumberOfSamples) {
    const Stats s = summarize({5, 1, 3, 2, 4});
    EXPECT_EQ(s.runs, 5u);
    EXPECT_DOUBLE_EQ(s.median, 3);
    EXPECT_DOUBLE_EQ(s.p25, 2);
    EXPECT_DOUBLE_EQ(s.p75, 4);
    EXPECT_DOUBLE_EQ(s.min, 1);
    EXPECT_DOUBLE_EQ(s.max, 5);
    EXPECT_DOUBLE_EQ(s.mean, 3);
    EXPECT_NEAR(s.stddev, 1.5811388, 1e-6);  // sqrt(2.5)
}

TEST(Stats, EvenNumberOfSamplesInterpolates) {
    const Stats s = summarize({1, 2, 3, 4});
    EXPECT_DOUBLE_EQ(s.median, 2.5);
    EXPECT_DOUBLE_EQ(s.p25, 1.75);
}

TEST(Stats, MedianIsRobustToOutliers) {
    // Una corrida interrumpida por el sistema no debe mover la mediana.
    const Stats s = summarize({10, 10, 10, 10, 10, 10, 10, 10, 10, 500});
    EXPECT_DOUBLE_EQ(s.median, 10);
    EXPECT_GT(s.mean, 50);
}

TEST(Stats, EmptyThrows) { EXPECT_THROW(summarize({}), std::invalid_argument); }

TEST(Measure, WarmupAndRunsAreCounted) {
    int calls = 0;
    const Stats s = measure_cpu([&] { ++calls; }, MeasureConfig{3, 10});
    EXPECT_EQ(calls, 13);
    EXPECT_EQ(s.runs, 10u);
    EXPECT_GE(s.min, 0.0);
}

TEST(Measure, DerivedThroughput) {
    EXPECT_DOUBLE_EQ(gb_per_s(1e9, 1000.0), 1.0);   // 1 GB en 1 s
    EXPECT_DOUBLE_EQ(gflop_per_s(2e9, 1.0), 2000.0);  // 2 GFLOP en 1 ms
    EXPECT_EQ(gb_per_s(1e9, 0.0), 0.0);
}

TEST(Results, CsvEscape) {
    EXPECT_EQ(csv_escape("simple"), "simple");
    EXPECT_EQ(csv_escape("a,b"), "\"a,b\"");
    EXPECT_EQ(csv_escape("di \"hola\""), "\"di \"\"hola\"\"\"");
}

TEST(Results, CsvWriterCreatesDirectoriesAndRows) {
    const auto dir = std::filesystem::temp_directory_path() / "tinyllm_test_results" / "sub";
    std::filesystem::remove_all(dir.parent_path());
    const std::string path = (dir / "out.csv").string();
    {
        CsvWriter csv(path);
        Record r;
        r.benchmark = "memcpy";
        r.impl = "CPU-seq";
        r.config = "bytes=4096;threads=1";
        r.size = 4096;
        r.stats = summarize({1, 2, 3});
        r.gbps = 8.0;
        csv.write(r);
    }
    std::ifstream in(path);
    std::string header, row, extra;
    ASSERT_TRUE(std::getline(in, header));
    ASSERT_TRUE(std::getline(in, row));
    EXPECT_FALSE(std::getline(in, extra));
    EXPECT_EQ(header, CsvWriter::header());
    EXPECT_EQ(row.rfind("memcpy,CPU-seq,bytes=4096;threads=1,4096,3,2,", 0), 0u) << row;
    in.close();  // Windows no permite borrar un archivo abierto (Linux sí)
    std::filesystem::remove_all(dir.parent_path());
}

TEST(Results, EnvironmentJsonHasKeyFields) {
    const std::string env = environment_json();
    for (const char* key : {"tinyllm_version", "compiler", "cuda_enabled", "cpu_model", "gpus"}) {
        EXPECT_NE(env.find(key), std::string::npos) << key;
    }
}
