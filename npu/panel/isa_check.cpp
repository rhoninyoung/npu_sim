// Single ROM-driven runner for ordinary and collective execution. The
// memory model only sees RTL addresses, launches and write handshakes.
#include "Vnpu_isa_array.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>
using namespace std;
using Top=Vnpu_isa_array;

static void check(bool ok,const string& s) { if(!ok) throw runtime_error(s); }
static void edge(Top& d) {d.clk=1;d.eval();d.clk=0;d.eval();}
static void reset(Top& d) {
    d.clk=0;d.rst_n=0;d.enable=0;d.step=1;d.eval();edge(d);
    d.rst_n=1;d.eval();
    check(!d.busy&&!d.fault&&!d.wr&&!d.we&&!d.done,"reset");
}
static unsigned idx(const uint32_t* v,int p) {
    int i=15*p;
    uint64_t w=v[i/32];
    if(i%32>17) w|=uint64_t(v[i/32+1])<<32;
    return (w>>(i%32))&32767;
}

int main(int argc,char** argv) try {
    check(argc==6,"PROGRAM INPUT DIR DTYPE PAUSE (-1 reject, -2 fault then restart)");
    string prog=argv[1],out=argv[3];
    int pause=stoi(argv[5]);
    Top d;
    constexpr int beat_bytes=sizeof(d.dout[0]);
    static_assert(beat_bytes==128 || beat_bytes==256);
    constexpr int beats=beat_bytes/128;
    d.bf16=string(argv[4])=="bf16";
    vector<uint64_t> rom[16];
    memset(d.words.data(),0,36);
    for(int z=0;z<16;++z){
        ifstream f(prog+"/c"+to_string(100+z).substr(1)+".bin",ios::binary);
        uint64_t w;
        while(f.read((char*)&w,8)) rom[z].push_back(w);
        check(f.eof() && !f.gcount() && !rom[z].empty() && rom[z].size()<=65536,"ROM");
        for(int j=0;j<17;++j) d.words[(17*z+j)/32]|=uint32_t((rom[z].size()>>j)&1)<<((17*z+j)%32);
    }
    ifstream infile(argv[2],ios::binary|ios::ate);
    int size=int(infile.tellg());
    check(size>0 && size%512==0 && size<=(32<<20),"input size");
    d.shared_blocks=size/512;
    vector<char> image(size);
    infile.seekg(0);check(bool(infile.read(image.data(),size)),"input");
    auto fetch=[&]() {
        for(int z=0;z<16;++z) {
            unsigned pc=d.pc[z/2]>>(16*(z%2))&65535;
            auto w=rom[z].at(pc);
            memcpy(d.insn.data()+2*z,&w,8);
        }
        d.eval();
    };
    reset(d);
    d.enable=1;fetch();
    if(pause==-1) {
        int faults=0;
        for(int i=0;i<64 && faults<4;++i) {
            fetch();
            check(!d.rd&&!d.we&&!d.wr&&!d.issue&&!d.issued&&!d.retire&&
                  !d.store&&!d.busy&&!d.done,"invalid launch effects");
            check(!faults || d.fault,"fault cleared before reset");
            faults+=d.fault;
            edge(d);
        }
        check(faults==4,"missing sticky rejection");
        reset(d);
        cout<<"reject\n";return 0;
    }
    // Only the host image layout depends on this opcode. There is no
    // mode input to the DUT, and checked launches may delay first read.
    auto cmd=rom[0].front();
    const bool panel=(cmd>>56)==0xd8;
    int y=(cmd>>32&65535)/64,x=(cmd>>16&65535)/64,q=((cmd&65535)+15)/16;
    vector<char> mem(32<<20,char(0xbc));
    auto address=[&](int block) {
        if(!panel) return 8192*((block^(block>>3))&7)+(block>>3);
        int a=4*y*q,b=4*x*q;
        if(block<a) return 8192*((block/q)%4)+(block/q/4)*q+block%q;
        block-=a;
        if(block<b) {
            int right[4]={1,2,0,3};
            return 8192*(4+right[block%4])+block/4;
        }
        block-=b;
        int r=block/(4*x),c=block%(4*x),p=r%4+4*((c%4)>=2);
        return 8192*p+8190-2*((r/4)*x+c/4)+int(c%4==1||c%4==2);
    };
    // A D8 launch owns only its packed prefix. Spare logical blocks do
    // not have C coordinates and must survive the round trip untouched.
    int mapped=size/512;
    if(panel) {
        uint64_t used=4ULL*(x+y)*q+16ULL*x*y;
        check(used<=unsigned(mapped),"short collective image");
        mapped=int(used);
    }
    vector<int> logical(65536,-1);
    for(int b=0;b<mapped;++b) {
        int a=address(b);
        check(logical.at(a)==-1,"alias");
        logical[a]=b;
        memcpy(&mem[a*512],&image[b*512],512);
    }
    auto supply=[&]() {
        for(int p=0;p<8;++p) {
            int a=idx(d.read_index.data(),p);
            memcpy(d.read_data.data()+32*p,&mem[(32768*p+a)*128],128);
        }
        d.eval();
    };
    ofstream coverage(out+"/coverage.csv");
    coverage<<"bank_conflict,mesh_stall,abort_tests\n";
    int aborts=0,clashes=0,stalls=0;
    if(pause==-2) {
        check(!panel,"ordinary ROM required");
        // Corrupt one fetched word during peer issue, then again during
        // actual edge publication. Each aborted image is discarded.
        for(int mode=0;mode<2;++mode) {
            for(int i=0;i<5000;++i) {
                fetch();supply();
                check(!d.fault && !d.done,"missed fault injection window");
                if(i>0 && (mode==0 ? d.issued==65535 : d.we && d.issued)) {
                    unsigned victim=__builtin_ctz(unsigned(d.issued));
                    d.insn[2*victim+1]=0xfe000000;
                    d.eval();
                    for(int j=0;j<48;++j) {
                        check(d.fault && !d.issued && !d.we && !d.wr && !d.retire &&
                              !d.done && !d.issue && !d.rd,"abort escaped");
                        edge(d);
                        fetch();
                    }
                    ++aborts;
                    reset(d);d.enable=1;
                    break;
                }
                edge(d);
            }
            check(aborts==mode+1,"fault injection timeout");
        }
    }
    if(pause>0){
        // Abort with data in flight and check that restarting after reset
        // neither publishes stale tags nor consumes stale operands.
        for(int t=0;t<20;++t){fetch();edge(d);}
        reset(d);d.enable=1;
    }
    ofstream log(out+"/trace.csv"),issue(out+"/issue.csv");
    log<<"cycle,step,a,b,slot,zero,retire,dest,mask,addr,queue,blocked\n";
    issue<<"cycle,core,pc,word\n";
    vector<int> seen(size/128);
    int t=0, seq=0, results=0;
    for(;;) {
        d.step=!(d.busy && pause>0 && t%pause==0);
        fetch();
        if(!panel) supply();
        clashes+=d.bank_conflict;
        stalls+=d.mesh_stall;
        check(!d.fault,"fault at "+to_string(t));
        if(d.done)break;
        if(d.blocked) check(d.step && !d.rd && !d.retire && !d.issue && !d.store && d.occupancy==16,"pressure");
        if(!d.step) check(!d.issue&&!d.retire&&!d.store&&!d.rd&&!d.wr&&!d.issued,"stall");
        for(int z=0;z<16;++z) if(d.issued>>z&1) {
            int pc=d.pc[z/2]>>(16*(z%2))&65535;
            issue<<t<<','<<z<<','<<pc<<','<<hex<<setw(16)<<setfill('0')<<rom[z][pc]<<dec<<'\n';
            ++seq;
        }
        if(panel) check(!d.we,"XY store during collective");
        else check(!d.rd&&!d.wr&&!d.busy,"collective during XY");
        int src[8]={}, reads[2]={-1,-1},addr=-1;
        unsigned mask=d.rd;
        for(int p=0;p<8;++p) {
            if(mask>>p&1) {
                int a=idx(d.read_index.data(),p);
                if(p%4==0)reads[p/4]=a;
                check(reads[p/4]==a && a<4*(p<4?y:x)*q,"read");
                src[p]=(p*32768+a)*128;
            }
            if(d.we>>p&1)
                memcpy(&mem[(p*32768+idx(d.write_index.data(),p))*128],d.write_data.data()+32*p,128);
        }
        check(mask==0||mask==15||mask==240||mask==255,"partial read");
        // The low 15 regions can use 1RW macros. In the last region
        // tile parity selects one of two independent 1R1W stripes.
        unsigned bank_mask=0;
        for(int z=0;z<16;++z) if(d.wr>>z&1){
            int p=z/4+4*(z%4>=2),a=d.wa[z],b=logical.at(p*8192+a/4);
            int group=(8191-a/4)/2,bank=a/4%2;
            unsigned port=1u<<(2*p+bank);
            check(a/4>=7680 && group<y*x && b>=4*(x+y)*q && a%beats==0 &&
                  bank==int(z%4==1 || z%4==2) && !(port&bank_mask),"C bank");
            bank_mask|=port;
            if(mask>>p&1) check(idx(d.read_index.data(),p)/4!=a/4,"Shared RW collision");
            int off=group*4+a%4;
            if(addr<0) addr=off;
            check(off==addr,"C skew");
            for(int h=0;h<beats;++h)check(!seen.at(b*4+a%4+h)++,"duplicate write");
            memcpy(&mem[(p*32768+a)*128],d.dout[z].data(),beat_bytes);
            results+=beats;
        }
        log<<t<<','<<+d.step<<','<<reads[0]<<','<<reads[1]<<','<<(d.issue?int(d.slot):-1)
           <<','<<(d.issue&&d.zero_seed)<<','<<d.retire<<','<<(d.store?int(d.dest):-1)
           <<','<<d.wr<<','<<addr<<','<<d.occupancy<<','<<+d.blocked<<'\n';
        edge(d);
        for(int p=0;p<8;++p) if(mask>>p&1)
            memcpy(d.read_data.data()+32*p,&mem[src[p]],128);
        check(++t<2000000,"timeout");
    }
    check(!panel || (results==64*x*y && seq==32),"coverage");
    for(int n=0;n<4;++n) {
        check(!d.issued&&!d.rd&&!d.we&&!d.wr&&!d.retire&&!d.busy,"not drained");
        edge(d);
    }
    for(int b=0;b<mapped;++b) memcpy(&image[b*512],&mem[address(b)*512],512);
    ofstream data(out+"/result.bin",ios::binary);
    check(bool(data.write(image.data(),size)),"output");
    coverage<<clashes<<','<<stalls<<','<<aborts<<'\n';
    cout<<t<<'\n';d.final();
} catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
