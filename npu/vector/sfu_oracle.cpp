// Independent binary32 reciprocal and two-step reciprocal square root.
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float)==4);
template<class T,class U> static T raw(U src) {
    static_assert(sizeof(T)==sizeof(U));
    T dst;
    std::memcpy(&dst,&src,sizeof(T));
    return dst;
}
static uint32_t code(float v) {
    return std::isnan(v) ? 0x7fc00000u : raw<uint32_t>(v);
}
static void emit(uint32_t bits) {
    float x=raw<float>(bits);
    volatile float root=std::sqrt(x);
    std::printf("%08x %08x %08x %08x\n",bits,code(1.f/x),code(root),code(1.f/root));
}
int main() {
    if (std::fesetenv(FE_DFL_ENV)!=0 || std::fesetround(FE_TONEAREST)!=0) return 2;
    std::mt19937 rng(0x16fa32);
    for (unsigned i=0;i<65536;++i) {
        emit(i<<16);
        emit(code(static_cast<float>(raw<_Float16>(uint16_t(i)))));
    }
    for (uint32_t exp=0;exp<256;++exp)
        for (uint32_t m : {0u,1u,2u,3u,0x3fffffu,0x400000u,0x400001u,0x7ffffeu,0x7fffffu})
            for (uint32_t sign : {0u,0x80000000u}) emit(sign|(exp<<23)|m);
    for (unsigned i=0;i<20000;++i) emit(rng());
}
