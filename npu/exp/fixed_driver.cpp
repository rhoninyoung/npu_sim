// Test the public float ABI, including signed zeros and NaN inputs.
#include "fixed.hpp"
#include <cstdio>

static_assert(mesh16_exp_fixed::evaluate_bits(0x39b4a000u) == 0x3f800b4au);
static_assert(mesh16_exp_fixed::evaluate_bits(0xbe9fe000u) == 0x3f3b56deu);
static_assert(mesh16_exp_fixed::evaluate_bits(0x80000000u) == 0x3f800000u);
static_assert(mesh16_exp_fixed::evaluate_bits(0xff800001u) == 0x7fc00000u);
int main() {
    std::uint32_t bits;
    while (std::scanf("%x",&bits)==1) {
        float input;
        std::memcpy(&input, &bits, 4);
        const float output=mesh16_exp_fixed::evaluate(input);
        std::uint32_t result;
        std::memcpy(&result, &output, 4);
        if (result!=mesh16_exp_fixed::evaluate_bits(bits)) return 2;
        std::printf("%08x %08x\n",bits,result);
    }
    return std::feof(stdin) ? 0 : 1;
}
