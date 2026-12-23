`timescale 1ns/1ps
// One horizontal link from npu_df, with the west mesh boundary at node 6.
// Keep the five other links open for traffic and downstream backpressure.
// Local port 0 is the slice, port 1 is the core.
module fabric_link #(parameter int W=30) (
    input wire clk,rst_n,
    input wire [1:0] inject,accept,
    output wire [1:0] ready,eject,
    input wire [W-1:0] slice_in,core_in,
    output wire [W-1:0] slice_out,core_out,
    input wire [4:0] iv,downstream,
    output wire [4:0] ir,ov,
    input wire [4:0][W-1:0] data_i,
    output wire [4:0][W-1:0] data_o,
    output wire idle
);
    wire [4:0] a_ready,b_ready,a_valid,b_valid;
    wire [W-1:0] a[0:4],b[0:4],x[0:4],y[0:4];
    wire a_empty,b_empty;
    assign idle=a_empty && b_empty;
    assign a[0]=slice_in;
    assign b[0]=core_in;
    assign a[1]='0;
    assign a[2]=y[1];
    assign b[1]=x[2];
    assign b[2]=data_i[4];
    for(genvar i=0;i<2;i++) begin : vertical
        assign a[3+i]=data_i[i];
        assign b[3+i]=data_i[i+2];
    end
    npu_xy #(.NODE(6),.W(W)) west(clk,rst_n,
        {iv[1:0],b_valid[1],1'b0,inject[0]},a_ready,a,a_valid,
        {downstream[1:0],b_ready[1],1'b0,accept[0]},x,a_empty);
    npu_xy #(.NODE(7),.W(W)) east(clk,rst_n,
        {iv[3:2],iv[4],a_valid[2],inject[1]},b_ready,b,b_valid,
        {downstream[3:2],downstream[4],a_ready[2],accept[1]},y,b_empty);
    assign ready={b_ready[0],a_ready[0]};
    assign eject={b_valid[0],a_valid[0]};
    assign slice_out=x[0];
    assign core_out=y[0];
    assign ir={b_ready[2],b_ready[4:3],a_ready[4:3]};
    assign ov={b_valid[2],b_valid[4:3],a_valid[4:3]};
    assign data_o={y[2],y[4],y[3],x[4],x[3]};
endmodule

// Three independent planes share only the actual endpoint handshakes.
// Keep the 256-bit local memory and 1024-bit Shared memory as ports.
module fabric_pair (
    input wire clk,rst_n,issue,
    input wire [63:0] decoded,
    input wire [2:0] ready,
    input wire [255:0] response,
    output wire [17:0] write_addr,read_addr,
    output wire [255:0] write_data,
    output wire [1:0] req,
    output wire [3:0] done,
    output wire [14:0] read_index,write_index,
    input wire [1023:0] shared_in,
    output wire [1023:0] shared_out,
    output wire we,fault,idle,
    input wire [2:0][4:0] iv,downstream,
    output wire [2:0][4:0] ir,ov,
    input wire [4:0][29:0] rd_i,ack_i,
    output wire [4:0][29:0] rd_o,ack_o,
    input wire [4:0][1056:0] data_i,
    output wire [4:0][1056:0] data_o
);
    wire [1:0] rr,rv,ar,av,dr,dv,tx,rx;
    wire [2:0] empty;
    wire read,read_ready,ack,ack_ready,core_idle,slice_idle,core_fault,slice_fault;
    wire [29:0] request,read_packet,reply,ack_packet;
    wire [1056:0] core_tx,core_rx,slice_tx,slice_rx;
    assign fault=core_fault || slice_fault;
    assign idle=core_idle && slice_idle && (&empty);

    bridge core(.clk,.rst_n,.issue,.decoded,.ready,.response,.request(1'b0),
        .compute_fault(1'b0),.storage_fault(1'b0),.done,.fault(core_fault),.idle(core_idle),
        .write_addr,.read_addr,.write_data,.req,
        .rd_valid(read),.rd_ready(rr[1]),.rd_packet(request),
        .tx_valid(tx[1]),.tx_ready(dr[1]),.tx_packet(core_tx),
        .rx_valid(dv[1]),.rx_ready(rx[1]),.rx_packet(core_rx),
        .ack_valid(av[1]),.ack_packet(ack_packet));
    npu_slice #(.NODE(6)) slice(.clk,.rst_n,.read_index,.write_index,.we,
        .read_data(shared_in),.write_data(shared_out),.protocol_fault(slice_fault),.idle(slice_idle),
        .rd_valid(rv[0]),.rd_ready(read_ready),.rd_packet(read_packet),
        .tx_valid(tx[0]),.tx_ready(dr[0]),.tx_packet(slice_tx),
        .rx_valid(dv[0]),.rx_ready(rx[0]),.rx_packet(slice_rx),
        .ack_valid(ack),.ack_ready(ar[0]),.ack_packet(reply));

    fabric_link #(.W(30)) requests(clk,rst_n,{read,1'b0},{1'b0,read_ready},rr,rv,
        30'd0,request,read_packet,,iv[0],downstream[0],ir[0],ov[0],rd_i,rd_o,empty[0]);
    fabric_link #(.W(1057)) payload(clk,rst_n,tx,rx,dr,dv,
        slice_tx,core_tx,slice_rx,core_rx,iv[1],downstream[1],ir[1],ov[1],data_i,data_o,empty[1]);
    fabric_link #(.W(30)) responses(clk,rst_n,{1'b0,ack},2'b10,ar,av,
        reply,30'd0,,ack_packet,iv[2],downstream[2],ir[2],ov[2],ack_i,ack_o,empty[2]);
endmodule
