#pragma once
// C++17 model of the explicitly selected mesh16_exp::exp32 RTL candidate.
// Integer arithmetic only, including the final binary32 rounding boundary.
#include <cstdint>
#include <cstring>
#include <limits>

namespace mesh16_exp_fixed {
namespace detail {
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// Unsigned Q2.56 constants from coefficients.py, matching mesh16_exp.sv.
inline constexpr u64 log2_e = 103957133576908769ULL;
inline constexpr u64 one = u64{1} << 56;
inline constexpr u64 mask58 = (u64{1} << 58) - 1;
inline constexpr u64 coeff[] = {
    72057594037927936ULL, 49946518145322874ULL, 17310144115608349ULL,
    3999492529606752ULL, 693059242641871ULL, 96078411999645ULL,
    11099413398372ULL, 1099075300422ULL, 95227618214ULL
};
inline constexpr u64 lut[] = {
    72057594037927936ULL, 75247856278606070ULL, 78579363495614382ULL, 82058369138303878ULL,
    85691403519881555ULL, 89485286075220515ULL, 93447138161369714ULL, 97584396424790678ULL,
    101904826760412361ULL, 106416538888706157ULL, 111128001578143158ULL, 116048058541607170ULL,
    121185945036602070ULL, 126551305200413122ULL, 132154210152761458ULL, 138005176899931544ULL
};

// Portable split-limb product. x and y each have <=58 bits. The middle
// terms fit in 60 bits. Only the low 64 bits of (x*y)>>shift are needed.
// Both callers use shifts between 17 and 56, inclusive.
inline constexpr u64 product_shift(u64 x, u64 y, unsigned shift, bool round_half_up) {
    const u64 xl = u32(x), xh = x >> 32, yl = u32(y), yh = y >> 32;
    const u64 p0 = xl * yl;
    const u64 middle = (p0 >> 32) + xl * yh + xh * yl;
    const u64 hi = xh * yh + (middle >> 32);
    const u64 lo = (u64(u32(middle)) << 32) | u32(p0);
    const u64 q = (hi << (64 - shift)) | (lo >> shift);
    return q + (round_half_up ? ((lo >> (shift - 1)) & 1u) : 0u);
}

inline constexpr u64 mulq(u64 x, u64 y) {
    return product_shift(x, y, 56, true) & mask58;
}

// e represents a normalized positive Q2.56 value multiplied by 2^k.
// Direct RNE on the FP32 grid gives the same result as retaining four
// guard/sticky bits and shifting again for gradual underflow in pack32.
inline constexpr u32 pack(int k, u64 e) {
    const int carry = int(e >> 57);
    k += carry;
    if (k > 127) return 0x7f800000u;
    const int exp = k < -126 ? -126 : k;
    const int shift = 33 + carry + (exp - k);
    if (shift >= 64) return 0u;
    const u64 half = u64{1} << (shift - 1);
    const u64 remainder = e & ((half << 1) - 1);
    const u64 kept = e >> shift;
    const u32 rounded = u32(kept + (remainder > half || (remainder == half && (kept & 1))));
    // Add the hidden bit to the biased exponent. This also handles carries
    // from the largest subnormal to normal and from max-finite to infinity.
    return (u32(exp + 126) << 23) + rounded;
}
} // namespace detail

inline constexpr std::uint32_t evaluate_bits(std::uint32_t bits) {
    using namespace detail;
    const u32 exp = (bits >> 23) & 255u;
    const bool negative = (bits >> 31) != 0;
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc00000u;
    if (exp >= 134u) return negative ? 0u : 0x7f800000u;
    if (exp < 100u) return 0x3f800000u;
    const u32 mantissa = (bits & 0x7fffffu) | 0x800000u;
    // Magnitude of z fits 64 bits even though signed Q9.56 needs 65 bits.
    // Truncate before sign application, then split at floor(z), not at zero.
    const u64 magnitude = product_shift(mantissa, log2_e, 150u - exp, false);
    int k = int(magnitude >> 56);
    u64 frac = magnitude & (one - 1);
    if (negative) {
        k = -k - int(frac != 0);
        frac = (one - frac) & (one - 1);
    }
    const u64 r = frac & ((u64{1} << 52) - 1);
    u64 poly = coeff[8];
    for (int i = 7; i >= 0; --i)
        poly = (coeff[i] + mulq(poly, r)) & mask58;
    return pack(k, mulq(lut[frac >> 52], poly));
}

inline float evaluate(float x) noexcept {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4,
                  "VEXP requires binary32 float");
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits = evaluate_bits(bits);
    std::memcpy(&x, &bits, 4);
    return x;
}
} // namespace mesh16_exp_fixed
