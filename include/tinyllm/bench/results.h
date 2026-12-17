#pragma once

#include <fstream>
#include <string>

#include "tinyllm/bench/stats.h"

namespace tinyllm::bench {

struct Record {
    std::string benchmark;
    std::string impl;
    std::string config;
    double size = 0;
    Stats stats;
    double gbps = 0;
    double gflops = 0;
};

class CsvWriter {
public:
    explicit CsvWriter(const std::string& path);
    void write(const Record& r);
    const std::string& path() const { return path_; }

    static const char* header();

private:
    std::string path_;
    std::ofstream out_;
};

std::string environment_json();

void write_environment(const std::string& path);

std::string csv_escape(const std::string& field);

}
