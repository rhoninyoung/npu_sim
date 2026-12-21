// Synchronous response to the eight actual slice addresses. No oracle data
// is read. A second pass reads the physical banks through registered probes.
#ifdef MAPPED
#include "Vmapped.h"
using Vlean=Vmapped;
#else
#include "Vlean.h"
#endif
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <cstring>
using namespace std;
void test(bool good,const char* why){ if(!good) throw runtime_error(why); }
void edge(Vlean& d){d.clk=1;d.eval();d.clk=0;d.eval();}
int main(int argc,char** argv) try {
    test(argc==6 || argc==7,"CMD INPUT OUT TRACE PAUSE");
    auto cmd=stoull(argv[1],nullptr,16);
    int m=cmd>>32&65535,n=cmd>>16&65535,k=cmd&65535;
    int pause=stoi(argv[5]);
    Vlean d;
    d.clk=0;d.reset=1;d.fire=1;d.start=0;
#ifdef MAPPED
    d.request=0; d.take=0;
#else
    d.probe=0;
#endif
    d.eval();edge(d);
    d.reset=0;d.cmd=cmd;d.start=1;d.eval();
    if(!d.rd) {
        edge(d);test(d.reject && !d.busy && !d.issue && !d.write_en,"reject");cout<<"reject\n"; return 0;
    }
    int ab=m*k/256,cb=(m+n)*k/256,blocks=m*n/256;
    int r=(cmd>>51&3)==3?6:1<<((cmd>>51)&3),c=(cmd>>49&3)==3?6:1<<((cmd>>49)&3);
    vector<char> image((cb+blocks)*512);
    ifstream src(argv[2],ios::binary);
    test(bool(src.read(image.data(),image.size()))&&src.peek()==EOF,"input volume");
    vector<int> fetch(cb*4),written(blocks/16);
    ofstream trace(argv[4]);trace<<"tick,rd,issue,dest,fire\n";
    int reads=0,issues=0,writes=0,first=-1,firstw=-1,stalls=0,cycle=0;
    long long flips=0;
    int readback=0;
#ifdef MAPPED
    auto launch_reads=[](){};
    auto receive=[](){};
#else
    const bool copy=argc==7;
    ifstream moves; vector<char> edge_image=image;
    if(copy) moves.open(argv[6]);
    int copied=0;
    auto launch_reads=[&](){
        d.probe=0;
        if(!copy || copied>=blocks*4) return;
        for(int z=0;z<16;++z){
            int a; test(bool(moves>>a),"short drain schedule");
            if(a<0)continue;
            test(a<blocks/4 && written[a/4] && !d.write_en,"invalid overlap");
            d.probe|=1<<z;
            d.select_row[z]=a;
        }
    };
    auto receive=[&](){
        for(int z=0;z<16;++z) if((d.probe>>z)&1){
            int row=d.select_row[z]/4,h=d.select_row[z]%4;
            int t=cb+(row/(n/64)*4+z/4)*(n/16)+(row%(n/64)*4+z%4);
            memcpy(edge_image.data()+t*512+h*128,d.observed[z].data(),128);
            ++copied;
        }
    };
#endif
    for(;;){
        d.fire=!(cycle && pause && cycle%pause==0); d.eval();
        test(!d.fault&&!d.reject,"tag or address fault");
        if(!d.fire){++stalls;test(!d.rd&&!d.issue&&!d.write_en&&!d.done,"hold");}
        int mask=d.rd,addr[8];
        for(int p=0;p<8;++p) if(mask>>p&1){
            int u=d.ra[p]/4,beat=d.ra[p]%4;
            int x=(p-4); if(p>=4 && p<=6) x=(p-4+2)%3;
            int t=p<4?(u/(k/16)*4+p)*(k/16)+u%(k/16):ab+u*4+x;
            test((p<4?t>=0&&t<ab:t>=ab&&t<cb),"read outside slice");
            ++fetch[t*4+beat];++reads;
            addr[p]=t*512+beat*128;
        }
        if(d.issue){if(first<0)first=cycle;++issues;}
        if(d.write_en) {
            if(firstw<0) firstw=cycle;
            test(d.dest<written.size() && !written[d.dest]++,"duplicate or outside");
            writes+=16;
        }
        trace<<cycle<<","<<mask<<","<<+d.issue<<","<<(d.write_en?int(d.dest):-1)<<","<<+d.fire<<"\n";
        bool end=d.done;
        launch_reads(); d.eval(); test(!d.fault,"bad bank access");
        edge(d); receive();
#ifndef MAPPED
        d.probe=0;
#endif
        if(d.fire) for(int p=0;p<8;++p) if(mask>>p&1) {
            for(int q=0;q<32;++q){
                uint32_t next; memcpy(&next,image.data()+addr[p]+4*q,4);
                flips+=__builtin_popcount(next^d.din[p][q]);
                d.din[p][q]=next;
            }
        }
        d.start=0; d.cmd=0; d.eval();
        test(++cycle<1000000,"timeout");
        if(end) break;
    }
    test(!d.busy && writes==blocks && 65536LL*issues==int64_t(m)*n*k,"coverage");
    for(int a=0;a<cb*4;++a) test(fetch[a]==(a<ab*4?n/(64*c):m/(64*r)),"read coverage");
    d.fire=1;
#ifdef MAPPED
    // Every result beat is requested by a *different* core over the RTL
    // request and data planes. Responders and requesters both see stalls.
    int per=blocks/4;
    vector<int> sent(16),seen(4*blocks);
    int received=0;
    for(int z=0;z<16;++z) d.address[z]=0;
    d.request=65535;d.eval();test(!d.grant,"invalid range");
    d.request=0;
    while(received<4*blocks || !d.idle){
        test(++readback<200000,"mesh timeout");
        d.request=0;
        d.take=readback%7==0 ? 0:65535;
        for(int z=0;z<16;++z)if(sent[z]<per){
            int owner=(z+5)%16, y=owner/4,x=owner%4;
            d.address[z]=((y+4*(x/2))<<15)|(15<<11)|((x%2)<<10)|sent[z];
            d.request|=1<<z;
        }
        d.eval();
        for(int z=0;z<16;++z){
            if((d.request&d.grant)>>z&1) ++sent[z];
            if((d.response&d.take)>>z&1){
                int a=d.payload[z][0], y=a>>15&3,x=2*(a>>17)+(a>>10&1);
                int r=(a&1023)/4,h=a%4;
                test((a>>11&15)==15 && 4*y+x==(z+5)%16 && r<blocks/16,"bad response");
                int t=(r/(n/64)*4+y)*(n/16)+(r%(n/64)*4+x);
                test(!seen.at(4*t+h)++,"duplicate");
                memcpy(image.data()+(cb+t)*512+h*128,d.payload[z].data()+1,128);
                ++received;
            }
        }
        edge(d);
    }
    for(auto v:sent)test(v==per,"request loss");
#else
    if(copy) {
        while(copied<blocks*4){launch_reads();d.eval();edge(d);receive();}
        test(copied==blocks*4,"wrong copy size");
    }
    d.probe=65535;
    for(unsigned row=0;row<written.size();++row) for(int h=0;h<4;++h){
        for(int z=0;z<16;++z)d.select_row[z]=row*4+h;d.eval();edge(d);
        for(int z=0;z<16;++z){
            int t=cb+(row/(n/64)*4+z/4)*(n/16)+(row%(n/64)*4+z%4);
            memcpy(image.data()+t*512+h*128,d.observed[z].data(),128);
        }
    }
    if(copy)test(image==edge_image,"dual schedule data mismatch");
#endif
    ofstream out(argv[3],ios::binary);
    test(bool(out.write(image.data(),image.size())),"output");
    cout<<"{\"remote_read_cycles\":"<<readback<<",\"cycles\":"<<cycle<<",\"stalls\":"<<stalls<<",\"issue\":"<<issues
        <<",\"first_issue\":"<<first<<",\"first_store\":"<<firstw<<",\"read_beats\":"<<reads
        <<",\"store_tiles\":"<<writes<<",\"read_port_bit_flips\":"<<flips<<"}\n";
    d.final();return 0;
} catch(const exception &e) {cerr<<e.what()<<"\n";return 1;}
