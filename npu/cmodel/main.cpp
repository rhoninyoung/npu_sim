#include "model.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
static std::vector<uint8_t> read(const fs::path& path, size_t unit, size_t limit) {
    const auto bytes=fs::file_size(path);
    if (!bytes || bytes%unit || bytes>limit) throw std::runtime_error("size: "+path.string());
    std::vector<uint8_t> data(bytes);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(data.data()),bytes) || file.peek()!=EOF)
        throw std::runtime_error("read: "+path.string());
    return data;
}

int main(int argc, char **argv) {
    try {
        const bool log_matrix=argc==6 && std::string(argv[5])=="--matrix-trace";
        if ((argc!=5 && !log_matrix) || (std::string(argv[1])!="fp16" && std::string(argv[1])!="bf16"))
            throw std::runtime_error("usage: npu-sim fp16|bf16 program_dir input.bin new_output_dir [--matrix-trace]");
        npu::ROMs programs;
        for (unsigned i=0;i<16;++i) {
            auto binary=read(fs::path(argv[2])/("c"+std::to_string(i+100).substr(1)+".bin"),8,65536*8);
            for (size_t j=0;j<binary.size();j+=8) {
                uint64_t word=0;
                for (unsigned k=0;k<8;++k) word|=uint64_t(binary[j+k])<<(8*k);
                programs[i].push_back(word);
            }
        }
        auto ram=read(argv[3],512,65536*512);
        fs::path out=argv[4];
        if (!fs::create_directories(out)) throw std::runtime_error("output already exists");
        std::ofstream trace(out/"trace.csv"), effects(out/"effects.csv");
        trace.exceptions(std::ios::failbit|std::ios::badbit);
        effects.exceptions(std::ios::failbit|std::ios::badbit);
        std::ofstream matrix;
        if (log_matrix) {
            matrix.exceptions(std::ios::failbit|std::ios::badbit);
            matrix.open(out/"matrix.csv");
        }
        npu::run(ram.data(),ram.size(),programs,std::string(argv[1])=="fp16",&trace,&effects,
                 log_matrix ? &matrix : nullptr);
        if (log_matrix) matrix.close();
        trace.close(); effects.close();
        std::ofstream image(out/"shared.tmp",std::ios::binary);
        image.exceptions(std::ios::failbit|std::ios::badbit);
        image.write(reinterpret_cast<const char*>(ram.data()),ram.size());
        image.close();
        fs::rename(out/"shared.tmp",out/"shared.bin");
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"npu-sim: "<<e.what()<<'\n';
        return 1;
    }
}
