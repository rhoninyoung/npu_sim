// Host std::exp(float) used by the software model. No RTL constants here.
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
int main() {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float)==4);
    if (std::fesetenv(FE_DFL_ENV)!=0 || std::fesetround(FE_TONEAREST)!=0) return 2;
    uint32_t bits;
    while (std::scanf("%x",&bits)==1) {
        float x;
        std::memcpy(&x,&bits,4);
        float v=std::exp(x);
        std::memcpy(&bits,&v,4);
        std::printf("%08x\n",std::isnan(v)?0x7fc00000u:bits);
    }
}
