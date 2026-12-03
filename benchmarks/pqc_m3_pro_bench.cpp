#include "rhen_pqc.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/sysctl.h>

namespace {

std::string query_sysctl_str(const char* name) {
    char buf[256] = {};
    size_t len = sizeof(buf) - 1;
    if (sysctlbyname(name, buf, &len, nullptr, 0) == 0 && len > 0) {
        return std::string(buf);
    }
    return "Apple Silicon";
}

uint64_t query_sysctl_u64(const char* name) {
    uint64_t val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname(name, &val, &len, nullptr, 0) == 0) {
        return val;
    }
    return 0;
}

std::string run_enclave_probe() {
    FILE* pipe = popen("./build/rhen-enclave-helper probe 2>/dev/null", "r");
    if (!pipe) return "{}";
    char buf[512];
    std::string out;
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    pclose(pipe);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return out.empty() ? "{}" : out;
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path = "benchmarks/results/pqc_m3_pro.json";
    if (argc > 1 && argv[1] && std::strlen(argv[1]) > 0) {
        out_path = argv[1];
    }

    char raw_json[8192] = {};
    int rc = rhen_pqc_benchmark_json(250, 150, 12, raw_json, sizeof(raw_json));
    if (rc != 0) {
        std::fprintf(stderr, "[pqc_m3_pro_bench] Benchmark failed with rc=%d\n", rc);
        return 1;
    }

    std::string chip = query_sysctl_str("machdep.cpu.brand_string");
    uint64_t mem_bytes = query_sysctl_u64("hw.memsize");
    int mem_gb = static_cast<int>((static_cast<double>(mem_bytes) / (1024.0 * 1024.0 * 1024.0)) + 0.5);
    std::string enclave_json = run_enclave_probe();

    std::string body(raw_json);
    if (!body.empty() && body.back() == '}') {
        body.pop_back();
        body += ",\"apple_enclave_and_cryptokit\":" + enclave_json + "}";
    }
    if (!body.empty() && body.front() == '{') {
        body = "{\n  \"hardware_chip\": \"" + chip + "\",\n  \"unified_memory_gb\": " +
               std::to_string(mem_gb) + ",\n  " + body.substr(1);
    }

    std::ofstream ofs(out_path);
    if (!ofs) {
        std::fprintf(stderr, "[pqc_m3_pro_bench] Cannot open output path: %s\n", out_path.c_str());
        return 2;
    }
    ofs << body << "\n";
    ofs.close();

    std::printf("[pqc_m3_pro_bench] Wrote unfiltered NIST PQC M3 Pro results to %s\n", out_path.c_str());
    return 0;
}
