#include "npu.h"
#include "model.hpp"
#include "numeric.hpp"
#if NPU_FIXED_EXP
#include "../exp/fixed.hpp"
#endif
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace npu {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr unsigned tile_bytes=512, tile=16, max_local=16384, max_shared=65536;
using Block = std::array<uint8_t, tile_bytes>;
using Fragment = std::array<float, tile*tile>;
static_assert(sizeof(Block) == tile_bytes);

static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct FloatEnvironment {
    fenv_t save{};
    FloatEnvironment() {
        check(std::feholdexcept(&save) == 0, "floating environment");
        if (std::fesetenv(FE_DFL_ENV) != 0 || std::fesetround(FE_TONEAREST) != 0) {
            std::fesetenv(&save);
            throw std::runtime_error("cannot enter IEEE default RNE");
        }
    }
    ~FloatEnvironment() { std::fesetenv(&save); }
};

static float extremum(float x, float y, bool maximum) {
    if (std::isnan(x) || std::isnan(y)) return std::numeric_limits<float>::quiet_NaN();
    if (!x && !y) {
        bool neg = maximum ? (std::signbit(x) && std::signbit(y)) : (std::signbit(x) || std::signbit(y));
        return neg ? -0.0f : 0.0f;
    }
    return maximum ? std::max(x, y) : std::min(x, y);
}

struct Owner {
    uint16_t readers=0, writers=0;
    void claim(unsigned core, bool output) {
        uint16_t bit = uint16_t(1u << core);
        check(((writers | (output ? readers : 0)) & ~bit) == 0, "inter-core shared conflict");
        (output ? writers : readers) |= bit;
    }
};
struct Pending {
    unsigned local, shared;
    bool store;
    Block data;
};

struct Insn {
    unsigned op, d, a, b, l, s;
    explicit Insn(uint64_t w): op(w>>56), d((w>>48)&255), a((w>>40)&255),
        b((w>>32)&255), l((w>>16)&65535), s(w&65535) {}
    void validate() const {
        bool ok=false;
        switch (op) {
        case 1: case 2: ok=d<4 && !a && !b && l<max_local; break;
        case 3: ok=d<4 && !a && !b && !l && !s; break;
        case 16: case 17: case 18:
            ok=d<(op==17 ? 8u:16u) && !a && !b && l<max_local && !s; break;
        case 32: case 33: ok=d<8 && a<16 && b<16 && !l && !s; break;
        case 34: ok=d<16 && a<8 && !b && !l && !s; break;
        case 35: ok=d<8 && a<16 && !b && !l && !s; break;
        case 48: case 49: case 50: case 51: case 52:
            ok=d<16 && a<16 && b<16 && !l && !s; break;
        case 53: case 54: case 55: case 56: case 60: case 61: case 62:
            ok=d<16 && a<16 && !b && !l && !s; break;
        case 57: case 58: case 63: ok=d<16 && a<16 && b>=1 && b<=16 && !l && !s; break;
        case 59: ok=d<16 && !a && !b; break;
        case 64: ok=!d && !a && !b && l>=2 && s>=1; break;
        case 216: ok=!d && (a || b) && l && s; break;
        case 255: ok=!d && !a && !b && !l && !s; break;
        }
        check(ok,"illegal opcode, operand or reserved bits");
    }
};

static void validate_rom(const std::vector<uint64_t>& rom) {
    check(!rom.empty() && rom.size()<=65536,"ROM size");
    size_t dynamic=rom.size(), loop_end=0;
    for (size_t pc=0; pc<rom.size(); ++pc) {
        try {
            Insn i(rom[pc]);
            i.validate();
            check((i.op == 255) == (pc+1 == rom.size()), "missing or early EXIT");
            if (i.op == 64) {
                check(pc >= loop_end,"nested LOOP");
                loop_end=pc+1+i.s;
                check(loop_end < rom.size(),"invalid LOOP span");
                dynamic += size_t(i.l-1)*i.s;
                check(dynamic<=1048576,"dynamic count");
            }
        } catch (const std::exception& e) {
            throw std::runtime_error("pc="+std::to_string(pc)+" "+e.what());
        }
    }
}

class Core {
    const unsigned id;
    const bool half;
    std::vector<Block>& shared;
    std::vector<Owner>& owners;
    std::unordered_map<unsigned,Block> local;
    std::array<std::optional<Pending>,4> dma{};
    std::array<std::optional<Fragment>,16> vlm{};
    std::array<std::optional<Fragment>,8> acc{};
    std::ostream *effects, *matrix_trace;
    unsigned seq=0;

    void effect(const char *event, unsigned index) {
        if (effects) *effects << id << ',' << seq << ',' << event << ',' << index << '\n';
    }
    void unlocked(unsigned addr) const {
        for (const auto& p: dma) check(!p || p->local!=addr, "pending local access");
    }
    const Block& read_local(unsigned addr) const {
        auto it=local.find(addr);
        check(it!=local.end(),"uninitialized local block");
        return it->second;
    }
    const Fragment& v(unsigned j) const {
        check(vlm[j].has_value(),"uninitialized VLM");
        return *vlm[j];
    }
    const Fragment& c(unsigned j) const {
        check(acc[j].has_value(),"uninitialized ACC");
        return *acc[j];
    }
    float rounded(float x) const {return expand(narrow(x,half),half);}

    void transfer(const Insn& i) {
        bool write=i.op==2;
        check(!dma[i.d],"duplicate token");
        unlocked(i.l);
        check(i.s<shared.size(),"shared image bounds");
        for (const auto& p: dma)
            check(!p || p->shared!=i.s || !(write || p->store), "pending shared conflict");
        owners[i.s].claim(id,write);
        dma[i.d]=Pending{i.l,i.s,write,write ? read_local(i.l) : shared[i.s]};
        effect(write ? "dma_store":"dma_load", i.s);
    }
    void wait(unsigned token) {
        check(dma[token].has_value(),"idle token");
        const auto& p=*dma[token];
        if (p.store) {
            shared[p.shared]=p.data;
            effect("publish_shared",p.shared);
        } else {
            local[p.local]=p.data;
            effect("publish_local",p.local);
        }
        dma[token].reset();
    }
    void move(const Insn& i) {
        unlocked(i.l);
        if (i.op==16) {
            const auto& src=read_local(i.l);
            auto& dst=vlm[i.d].emplace();
            for (unsigned n=0;n<256;++n)
                dst[n]=expand(uint16_t(src[2*n] | (src[2*n+1]<<8)),half);
            effect("vlm",i.d);
        } else {
            const auto& src=i.op==17 ? c(i.d) : v(i.d);
            auto& dst=local[i.l];
            for (unsigned n=0;n<256;++n) {
                auto val=narrow(src[n],half);
                dst[2*n]=uint8_t(val);
                dst[2*n+1]=uint8_t(val>>8);
            }
            effect("write_local",i.l);
        }
    }
    void matrix(const Insn& i) {
        Fragment left=v(i.a),right=v(i.b);
        for (auto& x:left) x=rounded(x);
        for (auto& x:right) x=rounded(x);
        Fragment dest=i.op==32 ? Fragment{} : c(i.d);
        for (unsigned m=0;m<tile;++m)
            for (unsigned k=0;k<tile;++k)
                for (unsigned n=0;n<tile;++n) {
                    auto& x=dest[m*tile+n];
                    x=std::fma(left[m*tile+k],right[k*tile+n],x);
                }
        // Optional full precision trace, including writes subsequently overwritten.
        if (matrix_trace) {
            auto& out=*matrix_trace;
            out << id << ',' << seq << ',' << i.d << ',' << std::hex << std::setfill('0');
            for (auto it=dest.rbegin(); it!=dest.rend(); ++it) {
                uint32_t bits;
                std::memcpy(&bits,&*it,sizeof(bits));
                out << std::setw(8) << bits;
            }
            out << std::dec << '\n';
        }
        acc[i.d]=dest;
        effect("acc",i.d);
    }
    // The architectural collective partitions C by (tile row, tile column).
    // No assumption about the physical issue order, banking or panel size.
    void panel(const Insn& i) {
        const unsigned m=(i.a<<8)|i.b, n=i.l, q=(i.s+15)/16;
        const unsigned y=m/64, x=n/64;
        const unsigned bbase=4*y*q, cbase=bbase+4*x*q;
        check(!(m%64 || n%64) && y*x<=256 && std::max(x,y)*q+2*x*y<=8192,
              "MMA.PANEL dimensions");
        check(cbase+16*y*x<=shared.size(),"MMA.PANEL Shared bounds");
        auto load=[&](unsigned block, Fragment& values) {
            owners[block].claim(id,false);
            const auto& src=shared[block];
            for(unsigned j=0;j<256;++j)
                values[j]=expand(uint16_t(src[2*j] | (src[2*j+1]<<8)),half);
        };
        for(unsigned r=id/4;r<4*y;r+=4) for(unsigned c=id%4;c<4*x;c+=4) {
            Fragment sum{}, a, b;
            for(unsigned t=0;t<q;++t) {
                load(r*q+t,a);
                load(bbase+t*4*x+c,b);
                for(unsigned h=0;h<16;++h)
                    for(unsigned u=0;u<16;++u)
                        for(unsigned v=0;v<16;++v)
                            sum[16*u+v]=std::fma(a[16*u+h],b[16*h+v],sum[16*u+v]);
            }
            unsigned dst=cbase+r*4*x+c;
            owners[dst].claim(id,true);
            for(unsigned j=0;j<256;++j) {
                auto bits=narrow(sum[j],half);
                shared[dst][2*j]=uint8_t(bits);
                shared[dst][2*j+1]=uint8_t(bits>>8);
            }
            effect("publish_shared",dst);
        }
    }
    void vector(const Insn& i) {
        // Destination is committed only after all source reads, including transpose aliases.
        Fragment dest;
        if (i.op==59) {
            uint32_t bits=(uint32_t(i.l)<<16)|i.s;
            float value;
            std::memcpy(&value,&bits,4);
            dest.fill(value);
        } else {
            const auto& left=v(i.a);
            const auto& right=i.op<=52 ? v(i.b) : left;
            for (unsigned r=0;r<tile;++r) {
                unsigned offset=r*16;
                if (i.op==57 || i.op==58) {
                    float x=i.op==57 ? 0.0f : -std::numeric_limits<float>::infinity();
                    for (unsigned j=0;j<i.b;++j) {
                        float y=left[offset+j];
                        x=i.op==57 ? x+y : extremum(x,y,true);
                    }
                    std::fill_n(dest.begin()+offset,16,x);
                    continue;
                }
                for (unsigned j=0;j<16;++j) {
                    unsigned p=offset+j;
                    float x=left[p], y=right[p];
                    switch (i.op) {
                    case 48: dest[p]=x+y; break;
                    case 49: dest[p]=x-y; break;
                    case 50: dest[p]=x*y; break;
                    case 51: dest[p]=extremum(x,y,true); break;
                    case 52: dest[p]=extremum(x,y,false); break;
                    case 53:
#if NPU_FIXED_EXP
                        dest[p]=npu_exp_fixed::evaluate(x);
#else
                        dest[p]=std::exp(x);
#endif
                        break;
                    case 54: dest[p]=1.0f/x; break;
                    case 55: dest[p]=1.0f/std::sqrt(x); break;
                    case 56: dest[p]=left[j*16+r]; break;
                    case 60: dest[p]=rounded(x); break;
                    case 61: dest[p]=left[j]; break;
                    case 62: dest[p]=left[offset]; break;
                    case 63: dest[p]=j<i.b ? x : 0.0f; break;
                    default: throw std::runtime_error("unimplemented vector");
                    }
                }
            }
        }
        vlm[i.d]=dest;
        effect("vlm",i.d);
    }
    void step(const Insn& i) {
        switch (i.op) {
        case 1: case 2: transfer(i); break;
        case 3: wait(i.d); break;
        case 16: case 17: case 18: move(i); break;
        case 32: case 33: matrix(i); break;
        case 34: vlm[i.d]=c(i.a); effect("vlm",i.d); break;
        case 35: acc[i.d]=v(i.a); effect("acc",i.d); break;
        case 216: panel(i); break;
        case 64: effect("loop_trip_count",i.l); break;
        case 255:
            for (const auto& p:dma) check(!p,"undrained EXIT");
            effect("exit",0); break;
        default: vector(i);
        }
    }
public:
    Core(unsigned n,bool fp16,std::vector<Block>& mem,std::vector<Owner>& access,std::ostream *events,
         std::ostream *matrices):
        id(n),half(fp16),shared(mem),owners(access),effects(events),matrix_trace(matrices) {}
    void execute(const std::vector<uint64_t>& rom, std::ostream *trace) {
        unsigned pc=0,start=0,end=0,left=0;
        while (pc<rom.size()) {
            auto word=rom[pc];
            Insn i(word);
            try { step(i); }
            catch (const std::exception& e) {
                throw std::runtime_error("seq="+std::to_string(seq)+" pc="+std::to_string(pc)+" "+e.what());
            }
            if (trace) *trace << id << ',' << seq << ',' << pc << ',' << std::hex << std::setfill('0')
                              << std::setw(16) << word << std::dec << '\n';
            ++seq; ++pc;
            if (i.op==64) { start=pc; end=pc+i.s; left=i.l; }
            else if (left && pc==end && --left) pc=start;
        }
    }
};

void run(uint8_t *ram, size_t bytes, const ROMs& programs, bool fp16,
         std::ostream *trace, std::ostream *effects, std::ostream *matrix_trace) {
    check(ram && bytes && bytes%tile_bytes==0 && bytes<=max_shared*tile_bytes,"RAM size");
    FloatEnvironment rounding;
    std::vector<Block> image(bytes/tile_bytes);
    std::memcpy(image.data(),ram,bytes);
    std::vector<Owner> owners(image.size());
    if (trace) *trace<<"core,seq,pc,word\n";
    if (matrix_trace) *matrix_trace<<"core,seq,acc,fp32\n";
    if (effects) *effects<<"core,seq,event,index\n";
    bool collective=false;
    for (const auto& rom:programs)
        for (auto word:rom) collective |= (word>>56)==216;
    if (collective) {
        for (const auto& rom:programs)
            check(rom.size()==2 && rom==programs[0] && rom[0]>>56==216 &&
                  rom[1]==(uint64_t(255)<<56),"MMA.PANEL rendezvous");
    }
    for (unsigned id=0;id<16;++id) {
        try {
            validate_rom(programs[id]);
            Core(id,fp16,image,owners,effects,matrix_trace).execute(programs[id],trace);
        } catch (const std::exception& e) {
            throw std::runtime_error("core="+std::to_string(id)+" "+e.what());
        }
    }
    std::memcpy(ram,image.data(),bytes);
}
} // namespace npu

extern "C" const char *npu_abi(void) {return "npu.v0.3";}
extern "C" const char *npu_exp_profile(void) {
#if NPU_FIXED_EXP
    return "exp.q56.v1";
#else
    return "exp.host_float";
#endif
}

extern "C" int npu_run(uint8_t *ram, size_t bytes, const uint64_t *words, size_t word_count,
                          const uint32_t counts[16], int dtype, char *error, size_t capacity) {
    try {
        if (!words || !counts || (dtype!=0 && dtype!=1)) throw std::runtime_error("invalid arguments");
        npu::ROMs programs;
        size_t pos=0;
        for (unsigned core=0; core<16; ++core) {
            size_t n=counts[core];
            if (!n || n>65536 || n>word_count-pos) throw std::runtime_error("program bounds");
            programs[core].assign(words+pos,words+pos+n);
            pos+=n;
        }
        if (pos!=word_count) throw std::runtime_error("unclaimed words");
        npu::run(ram,bytes,programs,dtype==0);
        if (error && capacity) error[0]=0;
        return 0;
    } catch (const std::exception& e) {
        if (error && capacity) std::snprintf(error,capacity,"%s",e.what());
        return 1;
    }
}
