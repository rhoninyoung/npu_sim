`timescale 1ns/1ps
module npu_df #(parameter int W=1052) (
    input wire clk, rst_n,
    input wire [35:0] inject, output wire [35:0] ready,
    input wire [W-1:0] data_i [0:35],
    output wire [35:0] eject, input wire [35:0] accept,
    output wire [W-1:0] data_o [0:35], output wire idle
);
    wire [4:0] iv[0:35],ir[0:35],ov[0:35],downstream[0:35];
    wire [W-1:0] rx [0:35][0:4],tx [0:35][0:4];
    wire [35:0] empty;
    assign idle=&empty;
    for (genvar t=0;t<36;t++) begin : routers
        // Use local one-dimensional buses for Icarus unpacked array connections.
        wire [W-1:0] a [0:4], b [0:4];
        for (genvar d=0;d<5;d++) begin : links
            assign a[d]=rx[t][d];
            assign tx[t][d]=b[d];
            if (d==0) begin : local_port
                assign iv[t][0]=inject[t];
                assign ready[t]=ir[t][0];
                assign rx[t][0]=data_i[t];
                assign eject[t]=ov[t][0];
                assign downstream[t][0]=accept[t];
                assign data_o[t]=tx[t][0];
            end else if ((d==1 && t%6==0) || (d==2 && t%6==5) ||
                         (d==3 && t<6) || (d==4 && t>=30)) begin : boundary
                assign iv[t][d]=0;
                assign rx[t][d]='0;
                assign downstream[t][d]=0;
            end else begin : neighbor
                localparam int T=d==1 ? t-1 : d==2 ? t+1 : d==3 ? t-6 : t+6;
                localparam int D=d==1 ? 2 : d==2 ? 1 : d==3 ? 4 : 3;
                assign iv[t][d]=ov[T][D];
                assign rx[t][d]=tx[T][D];
                assign downstream[t][d]=ir[T][D];
            end
        end
        npu_xy #(.NODE(t),.W(W)) u_router(clk,rst_n,iv[t],ir[t],a,ov[t],downstream[t],b,empty[t]);
    end
endmodule
