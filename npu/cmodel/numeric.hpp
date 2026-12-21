#pragma once
// Conversion between 16-bit storage types and IEEE binary32.
#include <cstdint>
#include <cstring>
namespace mesh16 {
inline uint32_t fp16_to_bits(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000) << 16;
    unsigned exp = (h >> 10) & 31, fraction = h & 1023;
    if (exp == 31) return sign | 0x7f800000 | (fraction << 13);
    if (exp == 0) {
        if (!fraction) return sign;
        // Normalize a nonzero subnormal before rebiasing into binary32.
        exp = 113;
        while (!(fraction & 1024)) {
            fraction <<= 1;
            --exp;
        }
        fraction &= 1023;
    } else {
        exp += 112;
    }
    return sign | (exp << 23) | (fraction << 13);
}

inline uint16_t bits_to_fp16(uint32_t bits) {
    unsigned sign = (bits >> 16) & 0x8000;
    unsigned exp = (bits >> 23) & 255, fraction = bits & 0x7fffff;
    if (exp == 255 && fraction) return 0x7e00; // Canonical quiet NaN.
    if (exp > 142) return uint16_t(sign | 0x7c00);
    if (exp < 102) return uint16_t(sign); // Smaller than half the least subnormal.
    // For underflow include the hidden one and shift it into the fraction.
    unsigned shift = 13, encoded = 0;
    if (exp < 113) {
        fraction |= 0x800000;
        shift += 113 - exp;
    } else {
        encoded = (exp - 112) << 10;
    }
    unsigned bias = (1u << (shift - 1)) - 1 + ((fraction >> shift) & 1);
    // Addition carries into the exponent, including normal and infinity boundaries.
    return uint16_t(sign | (encoded + ((fraction + bias) >> shift)));
}

inline float expand(uint16_t h, bool fp16) {
    uint32_t bits = fp16 ? fp16_to_bits(h) : uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t narrow(float f, bool fp16) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    if (fp16) return bits_to_fp16(bits);
    if ((bits & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    // Round to nearest, resolving halfway cases with the retained low bit.
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

}
