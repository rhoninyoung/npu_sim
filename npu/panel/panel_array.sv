`timescale 1ns/1ps
// Two mutually exclusive launch modes, one npu_fp_tile per compute core.
// Legacy ports are the ordinary npu_array. A reserved D8 transaction starts
// on start && fire while idle with legacy disabled. No mid-command switch.
// In reserved mode external synchronous read responses also hold on !fire.
module panel_array #(
    parameter bit COMPACT=0,
    // Native ROM issue is selected at elaboration by npu_isa_array.
    // The standalone descriptor test remains available for D8 comparisons.
    parameter bit NATIVE=0, HALF_RETURN=0,
    localparam integer LAT=NATIVE ? 121:16,
    localparam integer PAGE=COMPACT ? 16:24,
    localparam integer Q_BITS=COMPACT ? 4:8,
    localparam integer OUT_BITS=NATIVE ? (HALF_RETURN ? 1024:2048):COMPACT ? 1024:4096,
    localparam integer PORTS=COMPACT && !NATIVE ? 8:16
) (
    input wire clk,reset,fire,start,input wire [63:0] cmd,input wire [8:0] native_groups,
    output logic busy,reject,output wire fault,done,blocked,
    output wire [7:0] rd,output wire [14:0] ra[0:7],input wire [1023:0] din[0:7],
    output wire issue,zero_seed,store,output wire [15:0] retire,
    output wire [7:0] slot,dest,output wire [15:0] wr,
    output wire [14:0] wa[0:15],output wire [OUT_BITS-1:0] dout[0:PORTS-1],
    output wire [15:0] occupancy,
    input wire legacy,legacy_bf,input wire [16:0] shared_blocks,
    input wire [15:0][16:0] words,input wire [15:0][63:0] insn,
    output wire [15:0][15:0] pc,output wire [15:0] issued,
    output wire [7:0][14:0] read_index,write_index,
    input wire [7:0][1023:0] read_data,output wire [7:0][1023:0] write_data,
    output wire [7:0] we, output wire legacy_done,mesh_stall,bank_conflict
);
    function automatic integer mx(input integer a,b);
        mx=a>b?a:b;
    endfunction
    function automatic integer mn(input integer a,b);
        mn=a<b?a:b;
    endfunction
    // Earliest complete tile on the longest A and B routes reaches the
    // reader at 8+4*i and 10+4*j. Grow a rectangle one row/column at a time.
    function automatic integer startup(input integer r,c);
        integer f;
        begin
            f=10;
            for(integer q=1;q<=5;q=q+1) begin
                if(q<r) f=mx(f,8+4*q-q*mn(q,c));
                if(q<c) f=mx(f,10+4*q-q*mn(q+1,r));
            end
            startup=f;
        end
    endfunction
    function automatic [5:0] coord(input integer s,r,c);
        integer off;
        begin
            coord=0;
            for(integer q=1;q<=5;q=q+1) begin
                off=q*mn(q,c);
                if(q<r && s>=off && s<off+mn(q,c)) coord={3'(q),3'(s-off)};
                off=q*mn(q+1,r);
                if(q<c && s>=off && s<off+mn(q+1,r)) coord={3'(s-off),3'(q)};
            end
        end
    endfunction
    wire [31:0] m=32'(cmd[47:38]),n=32'(cmd[31:22]),k=(32'(cmd[15:0])+15)/16;
    wire [31:0] r=32'(cmd[55:53]),c=32'(cmd[52:50]);
    // A and B occupy opposite physical half-planes. Each edge slice
    // also has two C subbanks, each holding one tile per output group.
    // The native recurrence uses at most seven VLM entries. Legacy compact
    // has one shared link and needs eight clocks per group.
    wire fits=NATIVE ? (r>=4 && c>=4 && r*c<=30 && (k>1 || r*c==16)) :
                      !COMPACT || (!cmd[49] && r<=4 && c<=4 && (m*n<=16 || r*c<=2*k));
    // npu_isa_array has already checked the full, untruncated products
    // and the Shared limit. Keep descriptor-only checks on the old path.
    wire [8:0] groups=NATIVE ? native_groups:9'(m*n);
    logic [8:0] group_limit;
    wire legal=NATIVE ? fits && groups>0 && groups<=256 : fits && cmd[63:56]==8'hd8 && m!=0 && n!=0 && k!=0 &&
        cmd[37:32]==0 && cmd[21:16]==0 && r>=1 && r<=6 && c>=1 && c<=6 &&
        (NATIVE || (m%(r==0?1:r)==0 && n%(c==0?1:c)==0)) && m*n<=256 &&
        m*k+2*m*n<=8192 && n*k+2*m*n<=8192;
    wire idle,base_fault;
    // A ROM launch owns the machine through EXIT and complete drain.
    // Dropping its enable early requires reset, even if the NI looks idle.
    logic rom_active;
    always @(posedge clk) begin
        if(reset) rom_active<=0;
        else if(legacy && !busy) rom_active<=!legacy_done;
    end
    wire own=NATIVE ? (&issued && legacy):(!legacy && !rom_active);
    wire accept=!reset && fire && !busy && own && idle && start && legal;
    wire en=!reset && fire && busy;
    // A full FIFO can withhold a *final* retirement. Freeze every producer
    // including multicast taps and the VLM ring. The FIFO and both return
    // hops keep draining. Never rely on a same-address read/write at full.
    logic [9:0] wb[0:LAT-1];
    assign blocked=NATIVE && en && occupancy==16 && &wb[LAT-1][9:8];
    wire advance=en && !blocked;
    logic bf,wide,loading,running,read_page,use_page;
    logic [31:0] mt,nt,kt,rr,cc,period,warmup;
    logic [31:0] ry,rx,rk,rs,cy,cx,ck,cs;
    // Sweep consecutive panels inside one recurrence window. Two cursors
    // (multicast and issue) run the same order separated by warmup. Each
    // remembers its window base to replay exactly the same groups at K+1.
    logic [31:0] rp,cp,ry0,rx0,cy0,cx0;
    wire [31:0] ryn=rx+cc>=nt ? ry+rr:ry, rxn=rx+cc>=nt ? 0:rx+cc;
    wire [31:0] cyn=cx+cc>=nt ? cy+rr:cy, cxn=cx+cc>=nt ? 0:cx+cc;
    // For one small panel, spend two otherwise empty slots waiting for
    // A1 and B1. A0*B0 can start at 10 rather than waiting for rank 3.
    wire early=NATIVE && mt<=3 && nt<=3;
    wire gap=early && (cs==1 || cs==3);
    wire [31:0] rank=early ? (cs<4 ? cs/2:cs-2):cs;
    wire [5:0] ij=coord(rank,rr,cc);
    wire [31:0] index=(cy+32'(ij[5:3]))*nt+cx+32'(ij[2:0]);
    wire ending=ck+1==kt;
    wire [31:0] slots=rr*cc;
    // At Q=1 the paced producer starts one panel every 32 advances.
    // Otherwise insert slack only after the last whole panel in a sweep.
    wire [31:0] span=NATIVE && kt>1 ? slots:period;
    wire read_last=rp+1==period, issue_last=cp+1==period;
    wire read_next=rs+1==span && rp+1+span<=period;
    wire issue_next=cs+1==span && cp+1+span<=period;
    wire final_step;
    // Partial boundary panels preserve their chosen feedback phase.
    // Unallocated rows or columns never read, issue, or reach retirement.
    wire ready_slot=running && !gap && rank<slots;
    // A and B advance independently through eight physical tile slots.
    // Five or six tiles can overlap the next fill without a second full
    // page. Standalone descriptor mode retains its original page layout.
    logic [2:0] fill_a,fill_b,use_a,use_b;
    always @(posedge clk) begin
        if(reset) begin
            busy<=0; reject<=0; loading<=0; running<=0;
        end else if(fire && !blocked) begin
            reject<=start && !accept;
            if(accept) begin
                group_limit<=groups;
                busy<=1; bf<=cmd[48]; wide<=!COMPACT && cmd[49];
                mt<=m;nt<=n;kt<=k;rr<=r;cc<=c;
                // One K step has no recurrence. Space full bursts by 32
                // edges so the two-beat return cannot overflow the FIFO.
                // For repeated K, 121 advances fit seven 4x4 panels (112
                // groups) or four 5x5 panels (100 groups). Above those
                // counts, extend the window by 7 or 4 VLM slots, respectively,
                // to fit one more panel without changing the FMA latency.
                // Keep these thresholds in sync with panel/timing.py geometry().
                period<=!NATIVE ? mx(16,mx(r*c,4*mx(r,c))) : k==1 ? 32 :
                        r*c==16 && groups>112 ? 128 : r*c==25 && groups>100 ? 125 : LAT;
                rp<=1;cp<=0;ry0<=0;rx0<=0;cy0<=0;cx0<=0;
                warmup<=NATIVE && m<=3 && n<=3 ? 9:startup(r,c)-1;
                fill_a<=0;fill_b<=0;use_a<=0;use_b<=0;
                ry<=0;rx<=0;rk<=0;rs<=1;loading<=1;read_page<=0;
                cy<=0;cx<=0;ck<=0;cs<=0;running<=0;use_page<=0;
            end else if(busy) begin
                if(loading) begin
                    rp<=read_last ? 0:rp+1;
                    if(read_last || read_next) begin
                        rs<=0;read_page<=!read_page;
                        fill_a<=fill_a+rr[2:0];fill_b<=fill_b+cc[2:0];
                        if(read_next) begin
                            ry<=ryn;rx<=rxn;
                        end else if(rk+1==kt) begin
                            rk<=0;ry<=ryn;rx<=rxn;
                            ry0<=ryn;rx0<=rxn;
                            if(ryn>=mt) loading<=0;
                        end else begin
                            rk<=rk+1;ry<=ry0;rx<=rx0;
                        end
                    end else rs<=rs+1;
                end
                if(warmup!=0) begin
                    warmup<=warmup-1;
                    if(warmup==1) running<=1;
                end
                if(running) begin
                    cp<=issue_last ? 0:cp+1;
                    if(issue_last || issue_next) begin
                        cs<=0;use_page<=!use_page;
                        use_a<=use_a+rr[2:0];use_b<=use_b+cc[2:0];
                        if(issue_next) begin
                            cy<=cyn;cx<=cxn;
                        end else if(ending) begin
                            ck<=0;cy<=cyn;cx<=cxn;
                            cy0<=cyn;cx0<=cxn;
                            if(cyn>=mt) running<=0;
                        end else begin
                            ck<=ck+1;cy<=cy0;cx<=cx0;
                        end
                    end else cs<=cs+1;
                end
                if(done) busy<=0;
            end
        end
    end
    // Eight 128-byte synchronous reads. Each directed multicast hop
    // registers one beat. A taps on its row. B forks on its target column.
    wire get_a=advance && loading && rs<rr*4 && ry+rs/4<mt;
    wire get_b=advance && loading && ry<mt && rs<cc*4 && rx+rs/4<nt;
    wire [2:0] select_a,select_b,read_a,read_b;
    wire [4:0] read_beat;
    if(NATIVE) begin:scheduled
        wire [14:0] addr_a,addr_b;
        npu_panel_pipe pipe(.clk,.reset(reset || (!busy && !accept)),.start(accept),.advance,
            .mt(mt[8:0]),.nt(nt[8:0]),.ry(ry[8:0]),.rx(rx[8:0]),.cy(cy[8:0]),.cx(cx[8:0]),
            .kt(kt[12:0]),.rk(rk[12:0]),.rr(rr[2:0]),.cc(cc[2:0]),.fill_a,.fill_b,.use_a,.use_b,
            .rs(rs[4:0]),.rank(rank[4:0]),.get_a,.get_b,.valid(ready_slot),.first(ck==0),.last(ending),
            .reads(rd),.addr_a,.addr_b,.read_tag({read_a,read_b,read_beat}),
            .issue,.zero_seed,.ending(final_step),.select_a,.select_b,.slot);
        for(genvar p=0;p<4;p=p+1) begin:addr
            assign ra[p]=addr_a;
            assign ra[4+p]=addr_b;
        end
    end else begin:descriptor
        assign rd=accept?8'hff:{{4{get_b}},{4{get_a}}};
        for(genvar p=0;p<4;p=p+1) begin:addr
            assign ra[p]=!busy ? 0:15'(((ry+rs/4)*kt+rk)*4+rs%4);
            assign ra[4+p]=!busy ? 0:15'((rk*nt+rx+rs/4)*4+rs%4);
        end
        assign {read_a,read_b,read_beat}={fill_a,fill_b,rs[4:0]};
        assign {select_a,select_b}=ij;
        assign issue=advance && ready_slot;
        assign slot=index[7:0];
        assign zero_seed=ck==0;
        assign final_step=ending;
    end
    logic [7:0] tag[0:5];
    logic [2:0] base_a[0:5],base_b[0:5];
    wire [1023:0] link[0:7][0:5];
    logic [1023:0] hops[0:7][1:5];
    for(genvar p=0;p<8;p=p+1) begin:route
        assign link[p][0]=din[p];
        for(genvar h=1;h<6;h=h+1) begin:delayline
            always @(posedge clk) if(advance && tag[h-1][p<4?6:7]) hops[p][h]<=link[p][h-1];
            assign link[p][h]=hops[p][h];
        end
    end
    always @(posedge clk) begin
        if(reset || !busy) begin
            base_a[0]<=0; base_b[0]<=0;
            tag[0]<=accept && !NATIVE ? 8'hc0 : 0;
            for(integer h=1;h<6;h=h+1) tag[h]<=0;
        end else if(fire && !blocked) begin
            tag[0]<={rd[4],rd[0],read_page,read_beat};
            base_a[0]<=read_a;base_b[0]<=read_b;
            for(integer h=1;h<6;h=h+1) begin
                base_a[h]<=base_a[h-1];base_b[h]<=base_b[h-1];
                tag[h]<=tag[h-1];
            end
        end
    end

    wire [4095:0] a[0:15],b[0:15],result[0:15];
    wire [8191:0] seed[0:15],partial[0:15];
    wire [15:0] unused_halt,local_conflict;
    assign bank_conflict=|local_conflict;
    wire [15:0][19:0] unused_seq;
    wire [15:0][63:0] unused_dec;
    wire [15:0][2:0] unused_spm;
    wire [35:0] unused_rf,unused_df,unused_af;
    // All cores advance in lockstep. A tag checks the feedback identity
    // even when bubbles separate K panels. D=LAT uses direct bypass.
    logic [8:0] delayed[0:19];
    logic [4:0] pos;
    wire direct=period==LAT || (COMPACT && (!NATIVE || kt==1));
    wire [8:0] previous={wb[LAT-1][9] && !wb[LAT-1][8],wb[LAT-1][7:0]};
    wire [8:0] feedback=direct?previous:delayed[pos];
    npu_array #(.COLLECTIVE(NATIVE),.REFERENCE(!NATIVE)) array(.clk,.rst_n(!reset),.enable(legacy && (!busy || NATIVE)),
        .bf16(busy ? bf:legacy_bf),.shared_blocks,.words,.insn,.pc,.issue(issued),
        .halted(unused_halt),.conflict(local_conflict),.mesh_stall,.seq(unused_seq),
        .decoded(unused_dec),.spm_fire(unused_spm),.read_index,.write_index,.read_data,.write_data,.we,
        .fault(base_fault),.idle,.done(legacy_done),.read_fire(unused_rf),.data_fire(unused_df),
        .ack_fire(unused_af),.panel(busy),.step(fire && !blocked),.inject(issue),.clear_sum(zero_seed),
        .ring_read(NATIVE && !direct),.ring_write(previous[8]),.ring_addr(pos[3:0]),
        .panel_a(a),.panel_b(b),.partial_in(seed),.partial_out(partial),.packed_out(result),.retired(retire));

    assign store=advance && &wb[LAT-1][9:8];
    assign dest=wb[LAT-1][7:0];
    always @(posedge clk) begin
        if(reset || !busy) begin
            pos<=0;
            for(integer h=0;h<LAT;h=h+1) wb[h]<=0;
            for(integer h=0;h<20;h=h+1) delayed[h]<=0;
        end else if(fire && !blocked) begin
            wb[0]<={issue,final_step,slot};
            for(integer h=1;h<LAT;h=h+1) wb[h]<=wb[h-1];
            if(!direct) begin
                // Wrap after period-LAT advances, including bubbles. The
                // tag and its VLM sum must return at the same phase of K+1.
                delayed[pos]<=previous;
                pos<=32'(pos)+LAT+1==period ? 0:pos+1'b1;
            end
        end
    end
    // One output group holds one tile per core. Narrow return shares
    // each 128 B link between two cores. Wide return sends both at once.
    logic [8:0] head,tail;
    logic [7:0] queue[0:(1<<Q_BITS)-1];
    logic [2:0] beat;
    wire send=en && (wide ? store : head!=tail);
    wire [7:0] row=wide ? dest:queue[head[Q_BITS-1:0]];
    wire [15:0] conflicts;
    wire [OUT_BITS-1:0] outgoing[0:15];
    assign occupancy={7'b0,tail-head};
    always @(posedge clk) begin
        if(reset || !busy) begin
            head<=0;tail<=0;beat<=0;
        end else if(fire && !wide) begin
            if(store) begin
                queue[tail[Q_BITS-1:0]]<=dest;
                tail<=tail+1'b1;
            end
            if(send) begin
                if(beat==(NATIVE ? (HALF_RETURN ? 3:1):7)) begin
                    head<=head+1'b1;
                    beat<=0;
                end else beat<=beat+1'b1;
            end
        end
    end
    for(genvar z=0;z<16;z=z+1) begin:core
        localparam integer Y=z/4,X=z%4,BY=X==0 ? 1 : X==1 ? 2 : X==2 ? 0 : 3;
        localparam integer DA=X+1, DB=4-X+((Y>BY)?(Y-BY):(BY-Y));
        wire [6:0] ta=tag[DA-1][6:0],tb={tag[DB-1][7],tag[DB-1][5:0]};
        localparam integer IW=$clog2(2*PAGE);
        wire [IW-1:0] ai=NATIVE ? IW'({select_a,2'b0}):
                            IW'(PAGE*int'(use_page)+4*int'(ij[5:3]));
        wire [IW-1:0] bi=NATIVE ? IW'({select_b,2'b0}):
                            IW'(PAGE*int'(use_page)+4*int'(ij[2:0]));
        wire [IW-1:0] wa0=NATIVE ? IW'({base_a[DA-1]+ta[4:2],ta[1:0]}):
                             IW'(PAGE*int'(ta[5])+int'(ta[4:0]));
        wire [IW-1:0] wb0=NATIVE ? IW'({base_b[DB-1]+tb[4:2],tb[1:0]}):
                             IW'(PAGE*int'(tb[5])+int'(tb[4:0]));
        assign conflicts[z]=issue && (|ai[1:0] || |bi[1:0] || (ta[6] && ai[IW-1:2]==wa0[IW-1:2]) || (tb[6] && bi[IW-1:2]==wb0[IW-1:2]));
        if(NATIVE) begin:operands
            npu_panel_cache a_cache(.clk,.write(advance && ta[6]),.wr(wa0),.rd(ai[4:2]),
                .data(link[Y][DA-1]),.tile(a[z]));
            npu_panel_cache b_cache(.clk,.write(advance && tb[6]),.wr(wb0),.rd(bi[4:2]),
                .data(link[4+BY][DB-1]),.tile(b[z]));
        end else begin:reference
            logic [1023:0] aa[0:2*PAGE-1],bb[0:2*PAGE-1];
            always @(posedge clk) if(en) begin
                if(ta[6]) aa[wa0]<=link[Y][DA-1];
                if(tb[6]) bb[wb0]<=link[4+BY][DB-1];
            end
            for(genvar h=0;h<4;h=h+1) begin:gather
                assign a[z][1024*h+:1024]=aa[ai+h];
                assign b[z][1024*h+:1024]=bb[bi+h];
            end
        end
        // Read-old semantics on same-index updates. No extra FP32
        // scratch access for D=LAT. Only completed sums go to result SRAM.
        if(!COMPACT) begin:long_feedback
            logic [8191:0] ring[0:19];
            always @(posedge clk) if(en && !direct && previous[8]) ring[pos]<=partial[z];
            assign seed[z]=direct ? partial[z]:ring[pos];
        end else begin:bypass
            assign seed[z]=partial[z];
        end

        // FIFO entries recycle independently of the logical destination.
        if(NATIVE) begin:split
            wire [2047:0] chunk;
            npu_result_fifo fifo(.clk,.write(store),.half(HALF_RETURN ? beat[1]:beat[0]),
                                 .wr(tail[3:0]),.rd(head[3:0]),.data(result[z]),.result(chunk));
            if(HALF_RETURN) begin:quarter
                assign outgoing[z]=beat[0] ? chunk[2047:1024]:chunk[1023:0];
            end else begin:half
                assign outgoing[z]=chunk;
            end
        end else begin:original
            logic [4095:0] ram[0:(1<<Q_BITS)-1];
            always @(posedge clk) if(store && !wide) ram[tail[Q_BITS-1:0]]<=result[z];
            wire [4095:0] readback=ram[head[Q_BITS-1:0]];
            wire [1023:0] segment=readback[1024*beat[1:0]+:1024];
            if(COMPACT) begin:thin
                assign outgoing[z]=segment;
            end else begin:expand
                assign outgoing[z]=wide ? result[z]:{3072'b0,segment};
            end
        end
    end
    // Two registered hops to the edge. The first hop includes the
    // result-buffer read. Each subbank is addressed in units of 128 B.
    logic [15:0] mask0,mask1;
    logic [14:0] addr0[0:15],addr1[0:15];
    logic [OUT_BITS-1:0] data0[0:15],data1[0:PORTS-1];
    logic [8:0] left;
    wire group_end=wide || (wr[1] && addr1[1][1:0]==(NATIVE && !HALF_RETURN ? 2:3));
    always @(posedge clk) begin
        if(reset || !busy) begin
            mask1<=0;
            if(accept) left<=groups;
        end else if(fire) begin
            mask1<=mask0;
            if(|wr && group_end) left<=left-1'b1;
        end
    end
    for(genvar z=0;z<16;z=z+1) begin:back
        localparam integer X=z%4,NEAR=X==0 || X==3 ? 1:0;
        wire grant=send && (NATIVE || wide || beat[2]==1'(1-NEAR));
        always @(posedge clk) begin
            if(reset || !busy) mask0[z]<=0;
            else if(fire) mask0[z]<=grant;
        end
        always @(posedge clk) if(en) begin
            if(grant) begin
                data0[z]<=outgoing[z];
                // C grows down in pairs from the top of each 4 MiB
                // slice. Only the top 256 KiB needs simultaneous R/W.
                if(NATIVE)
                    addr0[z]<={4'hf,~row,1'(1-NEAR),HALF_RETURN ? beat[1:0]:{beat[0],1'b0}};
                else
                    addr0[z]<=15'(((X<2 ? mt:nt)*kt+2*int'(row)+(1-NEAR))*4+
                                  (wide ? 0:int'(beat[1:0])));
            end
            if(mask0[z]) begin
                addr1[z]<=addr0[z];
            end
        end
        if(!COMPACT || NATIVE) begin:full
            always @(posedge clk) if(en && mask0[z]) data1[z]<=data0[z];
            assign dout[z]=data1[z];
        end
        assign wa[z]=addr1[z];
    end
    // The smaller implementation physically shares the last link
    // between two cores. Address/grant tags remain per source.
    if(COMPACT && !NATIVE) begin:shared_links
        for(genvar p=0;p<8;p=p+1) begin:slice
            localparam integer Z=4*(p%4)+2*(p/4);
            always @(posedge clk) if(en && (mask0[Z] || mask0[Z+1]))
                data1[p]<=mask0[Z] ? data0[Z]:data0[Z+1];
            assign dout[p]=data1[p];
        end
    end
    assign wr=en ? mask1:0;
    assign done=left==1 && |wr && group_end;
    assign fault=base_fault || (rom_active && !legacy) || (busy && legacy && !NATIVE) || (en && (
        (retire!={16{!blocked && wb[LAT-1][9]}}) || |conflicts ||
        (issue && (NATIVE ? 9'(slot)>=group_limit:index>=32'(group_limit))) ||
        (issue && !zero_seed && feedback!={1'b1,slot}) ||
        (store && (9'(dest)>=group_limit || (!wide && (tail>=256 || 32'(occupancy)>=(1<<Q_BITS))))) ||
        (send && store && !wide && row==dest)));
endmodule
