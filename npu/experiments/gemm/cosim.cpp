// RTL drives all memory addresses, transfers and ordering. Only the external
// SRAM is behavioral. FULL_RTL uses integer SV FMA logic; the search
// build uses pipelined std::fma. Neither binary loads the golden image.
#ifndef RB
#define RB 1
#define WB 1
#endif
#ifdef FULL_RTL
#include "Vm16_gemm.h"
using DUT = Vm16_gemm;
#else
#include "Vm16_stream.h"
using DUT = Vm16_stream;
#endif
#include <array>
#include <algorithm>
#include <vector>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <cstdint>
using namespace std;
using Beat = array<uint16_t,64>;
static void check(bool condition, const string &msg) {
    if(!condition) throw runtime_error(msg);
}
#ifndef FULL_RTL
static float widen(uint16_t v,bool bf) {
    if (bf) { uint32_t b=uint32_t(v)<<16; float x; memcpy(&x,&b,4); return x; }
    _Float16 h; memcpy(&h,&v,2); return float(h);
}
static uint16_t narrow(float x,bool bf) {
    if(isnan(x)) return bf?0x7fc0:0x7e00;
    if(bf) {
        uint32_t v; memcpy(&v,&x,4);
        return (v+0x7fff+((v>>16)&1))>>16;
    }
    _Float16 h=_Float16(x); uint16_t v; memcpy(&v,&h,2); return v;
}
#endif
struct Shared {
    int mt,nt,kt,ab,cb;
    vector<Beat> bank[8][2]; // per-slice two independently writable subbanks
    vector<int> seen;
    struct Pos { int p,b,row; };
    Pos locate(int a) const {
        int t=a/4,h=a%4;
        if(t<cb){
            int v=t-ab;
            int p=t<ab?(t/kt)%4:4+(v%nt)%4;
            int idx=t<ab?(t/kt/4)*kt+t%kt:v/4;
            return {p,idx%2,idx/2*4+h};
        }
        int i=(t-cb)/nt,j=(t-cb)%nt;
        int p=i%4+((j%4)>=2?4:0), b=j%2;
        int base=(((p<4?ab:cb-ab)/4+1-b)/2);
        return {p,b,(base+i/4*(nt/4)+j/4)*4+h};
    }
    Shared(int m,int n,int k,const char* input):mt(m/16),nt(n/16),kt(k/16),
            ab(mt*kt),cb(ab+kt*nt),seen((cb+mt*nt)*4) {
        ifstream f(input,ios::binary);
        for(int a=0;a<int(seen.size());++a) {
            auto [p,b,r]=locate(a);
            check(r<16384,"slice overflow");
            auto &mem=bank[p][b];
            check(int(mem.size())==r,"bad physical packing");
            Beat v; check(bool(f.read((char*)&v,128)),"short input");
            mem.push_back(v);
        }
        check(f.peek()==EOF,"long input");
    }
    Beat& at(int a) {
        auto [p,b,r]=locate(a);
        return bank[p][b].at(r);
    }
    void fetch(DUT &d) {
        for(int p=0;p<8;++p) if(d.rd>>p&1) {
            int a=d.ra[p];
            check(a%RB==0 && a+RB<=cb*4 && locate(a).p==p,"illegal read");
            for(int h=0;h<RB;++h) {
                seen[a+h]++;
                memcpy(d.din[p].data()+32*h,at(a+h).data(),128);
            }
        }
    }
    void store(DUT &d) {
        int used=0;
        for(int z=0;z<16;++z) {
            int a=d.wa[z],x=z%4,y=z/4;
            check(a>=cb*4 && a+WB<=int(seen.size()) && a%WB==0,"duplicate/illegal write");
            auto [p,b,r]=locate(a);
            int bit=1<<(2*p+b);
            check(!(used&bit) && p==y+4*(x/2) && b==x%2,"write port conflict");
            used|=bit;
            for(int h=0;h<WB;++h) {
                check(!seen[a+h]++,"duplicate write");
                memcpy(at(a+h).data(),d.dout[z].data()+32*h,128);
            }
        }
    }
    void finish(int gy,int gx,const char* output) {
        ofstream f(output,ios::binary);
        for(int a=0;a<int(seen.size());++a){
            check(seen[a]==(a<4*ab?nt/gx:(a<4*cb?mt/gy:1)),"traffic/coverage mismatch");
            f.write((char*)at(a).data(),128);
        }
        check(bool(f),"bad output");
    }
};
#ifndef FULL_RTL
struct Context {
    float a[16][256],b[16][256],sum[16][256];
    int stage=16;
    bool final=false, live=false;
    void accept(DUT &d) {
        check(stage==16 && live!=bool(d.zero_acc),"ACC hazard");
        live=true; stage=0; final=d.last_k;
        if(d.zero_acc) memset(sum,0,sizeof(sum));
        for(int z=0;z<16;++z) {
            uint16_t ah[256],bh[256];
            memcpy(ah,d.opa[z].data(),512); memcpy(bh,d.opb[z].data(),512);
            for(int j=0;j<256;++j) {
                a[z][j]=widen(ah[j],d.bf); b[z][j]=widen(bh[j],d.bf);
            }
        }
    }
    // Each in-flight context advances by one of the 16 physical stages.
    void advance() {
        int k=stage++;
        for(int z=0;z<16;++z)
            for(int i=0;i<16;++i) {
                float x=a[z][16*i+k];
                for(int j=0;j<16;++j)
                    sum[z][16*i+j]=std::fma(x,b[z][16*k+j],sum[z][16*i+j]);
            }
    }
    void write_result(DUT &d) {
        for(int z=0;z<16;++z){
            uint16_t out[256];
            for(int j=0;j<256;++j) out[j]=narrow(sum[z][j],d.bf);
            memcpy(d.result[z].data(),out,512);
        }
        live=false;
    }
};
#endif
static void edge(DUT &d) {
    d.clk=1; d.eval(); d.clk=0; d.eval();
}
int main(int argc,char**argv) try {
    check(argc==7,"usage: cosim CMD IMAGE OUTPUT STALL_PERIOD CAP TRACE");
    auto cmd=stoull(argv[1],nullptr,16);
    int m=cmd>>32&65535,n=cmd>>16&65535,k=cmd&65535;
    int gy=4<<((cmd>>51)&3),gx=4<<((cmd>>49)&3);
    if(gy==32 && gx==32) gy=gx=24;
    int pause=stoi(argv[4]),cap=stoi(argv[5]);
    ofstream trace;
    if(string(argv[6])!="-"){
        trace.open(argv[6]); trace<<"edge,rd_mask,issue,slot,zero,last,retire,retire_slot,write,done,fire\n";
    }
    DUT d;
    d.clk=0; d.reset=1; d.fire=1; d.start=0; d.eval(); edge(d);
    d.reset=0; d.cmd=cmd; d.start=1; d.eval(); edge(d);
    if(d.reject){
        check(!d.busy && !d.rd && !d.wr && !d.issue,"reject side effects");
        cout<<"{\"rejected\":true}\n"; return 0;
    }
    d.start=0; d.cmd=0; d.eval();
    #ifdef FULL_RTL
    check(d.busy && string(argv[6])=="-","invalid start or trace mode");
#else
    check(d.busy && d.bf==((cmd>>48)&1),"bad decode");
    vector<Context> q(36);
#endif
    Shared ram(m,n,k,argv[2]);
    int cycles=1,stalls=0,issue=0,writes=0,reads=0,full=0,peak=0,first=0,last=0,firstwr=0;
    int64_t fmas=0;
    for(;;) {
        check(++cycles<5000000 && d.busy,"watchdog or lost command");
        d.fire=1; d.eval();
        // Optional conservative cap: serialize one full transfer group, hold
        // all registers while collecting beats. Does not bypass any dependency.
        int demand=__builtin_popcount(d.rd)*128*RB+d.wr*2048*WB;
        int gap=cap?max(0,(demand+cap-1)/cap-1):0;
        if(pause && cycles%pause==0) gap++;
        for(int hold=0;hold<gap;++hold) {
            d.fire=0; d.eval();
            check(!d.rd && !d.wr && !d.issue && !d.done,"stall side effects");
            if(trace.is_open()) trace<<cycles<<",0,0,0,0,0,0,0,0,0,0\n";
            edge(d); ++cycles; ++stalls;
        }
        d.fire=1; d.eval();
#ifndef FULL_RTL
        if(trace.is_open()) trace<<cycles<<","<<+d.rd<<","<<+d.issue<<","<<+d.slot<<","
            <<+d.zero_acc<<","<<+d.last_k<<","<<+d.retire<<","<<+d.retire_slot<<","
            <<+d.wr<<","<<+d.done<<",1\n";
#endif
        if(d.rd){ram.fetch(d); reads+=__builtin_popcount(d.rd)*RB;}
        if(d.issue){
            if(!first) first=cycles;
            last=cycles; ++issue;
#ifdef FULL_RTL
            fmas+=65536;
#else
            q[d.slot].accept(d);
#endif
        }
#ifdef FULL_RTL
        check(!d.tag_fault,"bad pipeline retirement");
#else
        int retiring=-1, used=0;
        for(int i=0;i<36;++i) if(q[i].stage<16) {
            auto &c=q[i];
            int bit=1<<c.stage;
            check(!(used&bit),"stage collision"); used|=bit;
            c.advance(); fmas+=4096;
            if(c.stage==16 && c.final) {retiring=i; c.write_result(d);}
        }
        if(used==65535) ++full;
        peak=max(peak,__builtin_popcount(used));
        check(bool(d.retire)==(retiring!=-1) && (!d.retire || d.retire_slot==retiring),"retire mismatch");
#endif
        if(d.wr) {if(!firstwr) firstwr=cycles; ram.store(d); writes+=16*WB;}
        bool done=d.done;
        d.eval(); edge(d);
        if(done) break;
    }
    check(!d.busy && !d.rd && !d.wr && !d.issue ,"drain");
#ifndef FULL_RTL
    for(auto &c:q) check(c.stage==16 && !c.live,"pending FMA");
#endif
    check(fmas==int64_t(m)*n*k && issue*65536LL==fmas,"work mismatch");
    ram.finish(gy,gx,argv[3]);
    cout<<"{\"cycles\":"<<cycles<<",\"stalls\":"<<stalls<<",\"issue\":"<<issue
        <<",\"fmas\":"<<fmas<<",\"read_beats\":"<<reads<<",\"write_beats\":"<<writes
        <<",\"first_issue\":"<<first<<",\"last_issue\":"<<last<<",\"first_write\":"<<firstwr
#ifndef FULL_RTL
        <<",\"full_pipeline_cycles\":"<<full<<",\"max_stages\":"<<peak
#endif
        <<"}\n";
    d.final();
    return 0;
} catch(const exception &e) {cerr<<e.what()<<"\n";return 1;}
