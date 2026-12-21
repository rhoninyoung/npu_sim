// Diagnostics for the optional VEXP experiment only. Compare the actual RTL
// source values to the same arithmetic profile as the selected CModel.
#include "../cmodel/numeric.hpp"
#if MESH16_FIXED_EXP
#include "../exp/fixed.hpp"
#endif
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

static uint32_t lane(const std::string& words, unsigned index) {
    return uint32_t(std::stoul(words.substr((255-index)*8,8), nullptr,16));
}
static float as_float(uint32_t bits) {
    float x;
    std::memcpy(&x,&bits,4);
    return x;
}
static uint32_t as_bits(float f) {
    uint32_t x;
    std::memcpy(&x,&f,4);
    return x;
}
static void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid VEXP observation");
}

int main(int argc, char** argv) {
    try {
        check(argc==3 && std::fesetround(FE_TONEAREST)==0);
        const bool half=std::string(argv[1])=="fp16";
        check(half || std::string(argv[1])=="bf16");
        std::ifstream input(argv[2]);
        check(input.is_open());
        uint64_t tiles=0, changed=0, narrowed=0, special=0, beyond_one=0;
        double max_abs=0;
        uint32_t peak=0;
        std::string src,dst;
        unsigned core=0,seq=0;
        while (input >> core >> seq >> src >> dst) {
            check(core<16 && seq<1048576 && src.size()==2048 && dst.size()==2048);
            for (const auto* line:{&src,&dst})
                check(line->find_first_not_of("0123456789abcdefABCDEF")==std::string::npos);
            for (unsigned i=0;i<256;i++) {
                const auto a=lane(src,i), b=lane(dst,i);
#if MESH16_FIXED_EXP
                const float ref=mesh16_exp_fixed::evaluate(as_float(a));
#else
                const float ref=std::exp(as_float(a));
#endif
                const float result=as_float(b);
                if (mesh16::narrow(ref,half)!=mesh16::narrow(result,half)) ++narrowed;
                if (std::isnan(ref) && std::isnan(result)) continue;
                if (as_bits(ref)==b) continue;
                ++changed;
                if (!(std::isfinite(ref) && std::isfinite(result)) || std::signbit(result)) {
                    ++special;
                    continue;
                }
                // Positive IEEE encodings are monotonic, including subnormals.
                const uint32_t ulp=std::max(b,as_bits(ref))-std::min(b,as_bits(ref));
                if (ulp>1) ++beyond_one;
                peak=std::max(peak,ulp);
                max_abs=std::max(max_abs,std::fabs(double(result)-double(ref)));
            }
            ++tiles;
        }
        check(input.eof());
        std::cout << std::setprecision(17)
                  << "{\"tiles\":" << tiles << ",\"lanes\":" << 256*tiles
                  << ",\"different_fp32\":" << changed
                  << ",\"different_if_narrowed_immediately\":" << narrowed
                  << ",\"special_mismatches\":" << special
                  << ",\"finite_peak_ulp\":" << peak
                  << ",\"finite_above_one_ulp\":" << beyond_one
                  << ",\"finite_max_abs\":" << max_abs << "}\n";
    } catch (const std::exception& exc) {
        std::cerr << exc.what() << '\n';
        return 1;
    }
}
