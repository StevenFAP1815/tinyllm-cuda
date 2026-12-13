#include "tinyllm/bench/results.h"

#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "tinyllm/common/build_info.h"
#include "tinyllm/common/device_info.h"

namespace tinyllm::bench {

namespace {

std::ofstream open_for_writing(const std::string& path) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(path);
    if (!out) throw std::runtime_error("no se pudo abrir " + path);
    return out;
}

std::string cpu_model() {
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("model name", 0) == 0) {
            const auto colon = line.find(':');
            if (colon != std::string::npos) return line.substr(line.find_first_not_of(' ', colon + 1));
        }
    }
    return "desconocido";
}

std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out + "\"";
}

std::string version_string(int v) {
    if (v == 0) return "n/d";
    return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

}  // namespace

std::string csv_escape(const std::string& field) {
    if (field.find_first_of(",\"\n") == std::string::npos) return field;
    std::string out = "\"";
    for (char c : field) {
        if (c == '"') out += '"';
        out += c;
    }
    return out + "\"";
}

const char* CsvWriter::header() {
    return "benchmark,impl,config,size,runs,median_ms,p25_ms,p75_ms,mean_ms,std_ms,min_ms,max_ms,"
           "gbps,gflops";
}

CsvWriter::CsvWriter(const std::string& path) : path_(path), out_(open_for_writing(path)) {
    out_ << header() << '\n';
}

void CsvWriter::write(const Record& r) {
    const Stats& s = r.stats;
    out_ << csv_escape(r.benchmark) << ',' << csv_escape(r.impl) << ',' << csv_escape(r.config) << ','
         << std::setprecision(10) << r.size << ',' << s.runs << ',' << std::setprecision(6)
         << s.median << ',' << s.p25 << ',' << s.p75 << ',' << s.mean << ',' << s.stddev << ','
         << s.min << ',' << s.max << ',' << r.gbps << ',' << r.gflops << '\n';
    out_.flush();  // si Colab muere a mitad de una corrida larga, lo medido ya está en disco
}

std::string environment_json() {
    const BuildInfo build = build_info();
    const CudaVersions cuda = cuda_versions();
    const auto devices = query_devices();

    std::ostringstream os;
    os << "{\n";
    os << "  \"tinyllm_version\": " << json_string(build.version) << ",\n";
    os << "  \"build_type\": " << json_string(build.build_type) << ",\n";
    os << "  \"compiler\": " << json_string(build.compiler) << ",\n";
    os << "  \"cuda_enabled\": " << (build.cuda_enabled ? "true" : "false") << ",\n";
    os << "  \"cuda_runtime\": " << json_string(version_string(cuda.runtime)) << ",\n";
    os << "  \"cuda_driver\": " << json_string(version_string(cuda.driver)) << ",\n";
    os << "  \"cpu_model\": " << json_string(cpu_model()) << ",\n";
    os << "  \"cpu_logical_cores\": " << std::thread::hardware_concurrency() << ",\n";
    os << "  \"gpus\": [";
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& d = devices[i];
        os << (i ? ", " : "") << "{\"name\": " << json_string(d.name) << ", \"cc\": \""
           << d.compute_major << "." << d.compute_minor << "\", \"sm_count\": " << d.sm_count
           << ", \"global_mem_bytes\": " << d.global_mem_bytes
           << ", \"peak_bandwidth_gbs\": " << d.peak_bandwidth_gbs() << "}";
    }
    os << "]\n}\n";
    return os.str();
}

void write_environment(const std::string& path) {
    auto out = open_for_writing(path);
    out << environment_json();
}

}  // namespace tinyllm::bench
