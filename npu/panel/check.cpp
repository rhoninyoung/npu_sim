// Verilator harness. Supplies input bytes and memories only. No arithmetic,
// reference image, expected indices or schedule are provided to the RTL.
#include "Vpanel_array.h"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

static void check(bool ok,const string& msg) { if(!ok) throw runtime_error(msg); }
static void edge(Vpanel_array& d) {d.clk=1;d.eval();d.clk=0;d.eval();}
static void reset(Vpanel_array& d) {
    d.clk=0; d.reset=1; d.legacy=0; d.fire=1; d.start=0; d.cmd=0;
    d.eval(); edge(d); d.reset=0; d.eval();
    check(!d.busy && !d.fault && !d.wr && !d.issue && !d.done,"reset");
}
static void dump(const string& name,const vector<char>& data) {
    ofstream file(name,ios::binary);
    check(bool(file.write(data.data(),data.size())),"output");
}
static unsigned offset(const uint32_t* v,int n) {
    int i=15*n;
    uint64_t w=v[i/32];
    if(i%32>17) w|=uint64_t(v[i/32+1])<<32;
    return (w>>(i%32))&32767;
}
// Use the very same instantiated array in ordinary per-core ROM mode.
static int ordinary(Vpanel_array& d,const vector<char>& image,const string& dir,bool bf) {
    vector<uint64_t> rom[16];
    vector<char> mem(512*512,char(0xbc));
    check(image.size()<=mem.size(),"legacy capacity");
    auto base=[](int i){return 512*(((i^(i>>3))&7)*64+(i>>3));};
    for(int i=0;i<int(image.size()/512);++i) memcpy(&mem[base(i)],&image[512*i],512);
    memset(d.words.data(),0,36);
    for(int z=0;z<16;++z) {
        ifstream f(dir+"/c"+to_string(100+z).substr(1)+".bin",ios::binary);
        uint64_t x;
        while(f.read((char*)&x,8)) rom[z].push_back(x);
        check(f.eof() && !rom[z].empty() && rom[z].size()<=256,"legacy ROM");
        for(int j=0;j<17;++j) d.words[(17*z+j)/32]|=uint32_t((rom[z].size()>>j)&1)<<((17*z+j)%32);
    }
    ofstream trace(dir+"/../ordinary.csv");trace<<"cycle,core,pc\n";
    d.legacy=1; d.legacy_bf=bf; d.shared_blocks=image.size()/512;
    int t=0;
    for(;;) {
        for(int z=0;z<16;++z) {
            unsigned pc=(d.pc[z/2]>>(16*(z%2)))&65535;
            uint64_t ins=rom[z].at(pc);
            memcpy(d.insn.data()+2*z,&ins,8);
        }
        d.eval();
        for(int p=0;p<8;++p) {
            auto i=offset(d.read_index.data(),p);
            check(i<256,"legacy read");
            memcpy(d.read_data.data()+32*p,&mem[(p*256+i)*128],128);
        }
        d.eval();
        check(!d.fault&&!d.busy&&!d.wr,"legacy fault");
        // Sample completion while legacy is still asserted. No new
        // instructions are issued on the ownership release edge.
        if(d.legacy_done) {
            check(!d.issued && !d.we,"legacy completion side effects");
            edge(d);
            break;
        }
        for(int z=0;z<16;++z) if(d.issued>>z&1)
            trace<<t<<','<<z<<','<<((d.pc[z/2]>>(16*(z%2)))&65535)<<'\n';
        for(int p=0;p<8;++p) if(d.we>>p&1) {
            auto i=offset(d.write_index.data(),p);
            check(i<256,"legacy write");
            memcpy(&mem[(p*256+i)*128],d.write_data.data()+32*p,128);
        }
        check(++t<12000,"legacy timeout");
        edge(d);
    }
    vector<char> out(image.size());
    for(int i=0;i<int(out.size()/512);++i) memcpy(&out[512*i],&mem[base(i)],512);
    dump(dir+"/../ordinary.bin",out);
    d.legacy=0;d.eval();check(!d.fault,"release");edge(d);
    return t;
}

int main(int argc,char** argv) try {
    check(argc==6||argc==7,"CMD INPUT OUTPUT TRACE PAUSE [ROM]");
    uint64_t cmd=stoull(argv[1],nullptr,16);
    const int m=(cmd>>32)&65535,n=(cmd>>16)&65535,k=cmd&65535;
    const int mt=m/64,nt=n/64,kt=(k+15)/16;
    const int ab=4*mt*kt,cb=ab+4*nt*kt,groups=mt*nt;
    const int pause=stoi(argv[5]);
    const bool wide=cmd>>49&1;
    Vpanel_array d;
    reset(d);
    if(string(argv[2])=="-"){
        d.cmd=cmd; d.start=1; d.eval();
        check(!d.rd&&!d.wr&&!d.issue,"rejected command caused side effects");
        edge(d);
        check(d.reject&&!d.busy&&!d.wr&&!d.done,"reject");
        cout<<"reject\n";return 0;
    }
    vector<char> data((cb+groups*16)*512);
    ifstream file(argv[2],ios::binary);
    check(bool(file.read(data.data(),data.size()))&&file.peek()==EOF,"input size");
    int ordinary_ticks=argc==7?ordinary(d,data,argv[6],cmd>>48&1):0;
    auto run=[&](bool abort) {
        d.start=1;d.cmd=cmd;d.fire=1;d.eval();
        check(d.rd==255,"valid launch rejected");
        int t=0,local=0,issues=0,stalls=0,beats=0,stores=0,peak=0;
        vector<int> seen(64*groups),seen_local(groups);
        ofstream trace;
        if(!abort) {
            trace.open(argv[4]);
            trace<<"cycle,fire,read_a,read_b,slot,zero,retire,dest,mask,addr,queue\n";
        }
        while(true) {
            d.fire=!(t && pause && t%pause==0); d.eval();
            check(!d.fault&&!d.reject&&!d.we&&!d.issued,"panel fault t="+to_string(t));
            if(!d.fire) {
                ++stalls;
                check(!d.rd&&!d.issue&&!d.store&&!d.retire&&!d.wr&&!d.done,"stall");
            }
            int read[2]={-1,-1},src[8],mask=d.rd;
            for(int p=0;p<8;++p) if(mask>>p&1) {
                int side=p/4,addr=d.ra[p],u=addr/4;
                if(p%4==0) read[side]=addr;
                check(read[side]==addr,"input port disagreement");
                int col=p==7?3:(p+1)%3; // slice 4,5,6,7 -> column 2,0,1,3
                int tile=p<4?(u/kt*4+p)*kt+u%kt:ab+4*u+col;
                check(p<4?tile>=0&&tile<ab:tile>=ab&&tile<cb,"input address");
                src[p]=tile*512+addr%4*128; ++beats;
            }
            check((mask==0||mask==15||mask==240||mask==255),"read enable");
            peak=max(peak,int(d.occupancy));
            if(d.issue) ++issues;
            if(d.store) {
                check(d.dest<groups && !seen_local[d.dest]++,"duplicate local");
                local=t+1;
            }
            int observed=-1;
            for(int z=0;z<16;++z) if(d.wr>>z&1) {
                int x=z%4,y=z/4,near=(x==0||x==3),p=y+4*(x>=2);
                int a=d.wa[z],u=a/4-(p<4?mt:nt)*kt;
                check(u>=0&&u<2*groups && (u&1)==!near && a<32768,"C subbank");
                int off=(u/2)*4+(a%4);
                if(observed<0)observed=off;
                check(observed==off && (!wide || a%4==0),"C address disagreement");
                int tile=((u/2)/nt*4+y)*(n/16)+(u/2)%nt*4+x;
                for(int j=0;j<(wide?4:1);++j) {
                    int beat=tile*4+(a%4)+j;
                    check(!seen.at(beat)++,"duplicate C beat");
                    memcpy(&data[cb*512+beat*128],d.dout[COMPACT?p:z].data()+32*j,128);
                    ++stores;
                }
            }
            if(!abort) trace<<t<<','<<+d.fire<<','<<read[0]<<','<<read[1]<<','
                   <<(d.issue?int(d.slot):-1)<<','<<(d.issue&&d.zero_seed)<<','<<d.retire<<','
                   <<(d.store?int(d.dest):-1)<<','<<d.wr<<','<<observed<<','<<d.occupancy<<'\n';
            bool done=d.done;
            edge(d);
            for(int p=0;p<8;++p) if(mask>>p&1) memcpy(d.din[p].data(),&data[src[p]],128);
            d.cmd=0; d.start=0; d.eval();
            check(++t<3000000,"timeout");
            if(abort&&issues==1){reset(d);return;}
            if(done)break;
        }
        check(!d.busy&&issues==groups*kt&&stores==groups*64&&
              count(seen_local.begin(),seen_local.end(),1)==groups,"drain/coverage");
        for(int i=0;i<4;++i){
            check(!d.wr&&!d.rd&&!d.done&&!d.retire&&!d.store,"late effect");edge(d);
        }
        dump(argv[3],data);
        cout<<"{\"cycles\":"<<t<<",\"local\":"<<local<<",\"issued\":"<<issues
            <<",\"read_beats\":"<<beats<<",\"write_beats\":"<<stores<<",\"stalls\":"<<stalls
            <<",\"max_queue\":"<<peak<<",\"ordinary\":"<<ordinary_ticks<<"}\n";
    };
    if(pause)run(true);
    run(false);d.final();return 0;
} catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
