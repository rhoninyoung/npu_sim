`timescale 1ns/1ps
// Passive taps. The original baseline testbench supplies ROM, memory, clock,
// watchdog, checked drain window and statistics for both designs.
`define TILE tb.dut.tiles[7].core.tile
module pipeline_tb;
    array_tb #(.CORES(1)) tb();
    integer events, states, edge_id;
    initial begin
        events=$fopen("events.csv","w");
        states=$fopen("states.csv","w");
        if (!events || !states) $fatal(1,"cannot open trace");
        $fdisplay(events,"cycle,channel,addr,word");
        $fdisplay(states,"cycle,state,issue,valid,ready,conflict,done");
        edge_id=0;
    end
    always @(posedge tb.clk) begin
        if (tb.rst_n && tb.enable && !tb.done) begin
            $fdisplay(states,"%0d,%0d,%b,%b,%b,%b,%h",edge_id,`TILE.compute.state,
                      `TILE.issue,`TILE.valid,`TILE.ready,`TILE.conflict,`TILE.done);
            if (`TILE.spm_fire[0])
                $fdisplay(events,"%0d,%s,%05h,%064h",edge_id,`TILE.store[0]?"STS":"LDS",
                          `TILE.addr[0],`TILE.store[0]?`TILE.wdata[0]:`TILE.rdata[0]);
            if (`TILE.spm_fire[1])
                $fdisplay(events,"%0d,SCATTER,%05h,%064h",edge_id,`TILE.addr[1],`TILE.wdata[1]);
            if (`TILE.spm_fire[2])
                $fdisplay(events,"%0d,GATHER,%05h,%064h",edge_id,`TILE.addr[2],`TILE.rdata[2]);
            if (`TILE.rd_valid && `TILE.rd_ready)
                $fdisplay(events,"%0d,AR,0,%h",edge_id,`TILE.rd_packet);
            if (`TILE.tx_valid && `TILE.tx_ready)
                $fdisplay(events,"%0d,TX,0,%h",edge_id,`TILE.tx_packet);
            if (`TILE.rx_valid && `TILE.rx_ready)
                $fdisplay(events,"%0d,RX,0,%h",edge_id,`TILE.rx_packet);
            if (`TILE.ack_valid)
                $fdisplay(events,"%0d,ACK,0,%h",edge_id,`TILE.ack_packet);
`ifdef BRIDGE
            for (integer p=0;p<3;p=p+1) begin
                if (`TILE.local_spm.take[p] && !`TILE.store[p])
                    $fdisplay(events,"%0d,REQUEST%0d,%05h,0",edge_id,p,
                              `TILE.local_spm.request_addr[p]);
            end
`endif
            edge_id=edge_id+1;
        end
`ifdef BRIDGE
        if (tb.done && (|`TILE.local_spm.result || |`TILE.local_spm.take ||
                       `TILE.local_spm.client[0].active || `TILE.local_spm.client[2].active))
            $fatal(1,"bridge not drained");
`endif
    end
endmodule
`undef TILE
