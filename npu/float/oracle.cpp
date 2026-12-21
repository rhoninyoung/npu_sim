// Independent host oracle. Requires IEEE _Float16 and default gradual underflow.
// The program is a stimulus generator, never linked into the RTL simulation.
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float)==4);
static_assert(sizeof(_Float16)==2, "Use a compiler with IEEE half");
using u32 = uint32_t;
using u16 = uint16_t;

template<class T, class U> T cast(U x) {
    static_assert(sizeof(T)==sizeof(U));
    T v;
    std::memcpy(&v, &x, sizeof(x));
    return v;
}

u32 fpbits(float v) {
    return std::isnan(v) ? 0x7fc00000u : cast<u32>(v);
}

u16 narrow(bool bf, float x) {
    if (std::isnan(x)) return bf ? 0x7fc0 : 0x7e00;
    if (!bf) return cast<u16>(static_cast<_Float16>(x));
    u32 raw = cast<u32>(x);
    return u16((raw+0x7fff+((raw>>16)&1))>>16);
}

float wide(bool bf, u16 x) {
    return bf ? cast<float>(u32(x)<<16) : static_cast<float>(cast<_Float16>(x));
}

void emit(bool bf, u16 a, u16 b, u32 c, u32 v) {
    float x = wide(bf,a), y = wide(bf,b);
    float f = std::fma(x,y,cast<float>(c));
    std::printf("%d %04x %04x %08x %08x %08x %04x %08x %04x\n",
                int(bf),unsigned(a),unsigned(b),c,v,fpbits(x),
                unsigned(narrow(bf,cast<float>(v))),fpbits(f),unsigned(narrow(bf,f)));
}

// Narrowing for every binary16/bfloat16 code plus neighbourhoods of
// binary32 halfway values, then cancellation, special and random inputs.
void scalar(unsigned count) {
    std::mt19937 rng(0x16a16b);
    const u32 special[] = {0,0x80000000,1,0x80000001,0x7fffff,0x800000,0x807fffff,
        0x80800000,0x33000000,0x33000001,0x387fe000,0x38800000,0x3f800000,
        0x3f808000,0x3f818000,0x3f801000,0x3f803000,0xbf800000,0x477ff000,
        0x47800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7f800001,
        0xffc00000,0x7fc00000};
    for (bool bf : {false,true}) {
        for (unsigned raw=0; raw<65536; ++raw) {
            const u16 x = u16(raw);
            const u16 one = narrow(bf,1.0f);
            u32 probe;
            if (bf) probe = (raw<<16) | 0x8000;
            else {
                // Exact midpoint for adjacent finite FP16 values.
                float left=wide(false,x), right=wide(false,u16(x+1));
                probe = fpbits((left+right)*0.5f);
            }
            emit(bf,x,one,0x80000000u,probe);
        }
        for (u32 x : special) for (u32 y : special) for (u32 z : special) {
            emit(bf,narrow(bf,cast<float>(x)),narrow(bf,cast<float>(y)),z,x);
        }
        for (unsigned i=0; i<count; ++i) {
            u16 a = u16(rng()), b = u16(rng());
            u32 exp = rng();
            float p = wide(bf,a)*wide(bf,b);
            switch (i % 5) {
                case 0: exp = fpbits(-p); break;
                case 1: exp = fpbits(-p) + 1; break;
                case 2: exp = fpbits(-p) - 1; break;
                case 3: exp = (exp & 0x807fffff) | (fpbits(p)&0x7f800000); break;
            }
            emit(bf,a,b,exp,rng());
        }
    }
    // 2^120 * 2^8 + (-2^127) is finite only with a fused update.
    emit(true,0x7b80,0x4380,0xff000000,0x7f7f8000);
    // Positive and negative gradual underflow with a sticky addend.
    emit(true,0x0001,0x3700,0x00000001,0x7f800001);
    emit(true,0x8001,0x3700,0x80000001,0xff800001);
}

// Text in/out to avoid host byte-order dependence for the testbench.
void tiles() {
    unsigned bf, zero;
    int seen=0;
    while (std::scanf("%u%u",&bf,&zero)==2) {
        std::array<u32,256> a{}, b{}, c{};
        for (auto row : {&a,&b,&c})
            for (auto& x : *row)
                if (std::scanf("%x",&x)!=1) throw std::runtime_error("partial tile");
        for (unsigned i=0; i<16; ++i) for (unsigned j=0; j<16; ++j) {
            float acc = zero ? 0.f : cast<float>(c[i*16+j]);
            for (unsigned k=0; k<16; ++k) {
                float x = wide(bf,narrow(bf,cast<float>(a[i*16+k])));
                float y = wide(bf,narrow(bf,cast<float>(b[k*16+j])));
                acc = std::fma(x,y,acc);
            }
            std::printf("%08x %04x\n",fpbits(acc),unsigned(narrow(bf,acc)));
        }
        ++seen;
    }
    if (!seen || !std::feof(stdin)) throw std::runtime_error("tile input");
}
}

int main(int argc, char** argv) {
    if (argc < 2 || std::fesetround(FE_TONEAREST)!=0 ||
        fpbits(std::fma(wide(true,1),0.5f,0.f))!=0x00008000u ||
        fpbits(wide(false,1))!=0x33800000u)
        throw std::runtime_error("IEEE gradual underflow and RNE required");
    if (std::string(argv[1])=="tiles") tiles();
    else if (argc==3 && std::string(argv[1])=="scalar") scalar(unsigned(std::stoul(argv[2])));
    else throw std::runtime_error("oracle scalar n | tiles");
}
