"""ASAP7 stage 1 cuts. Project repeated coordinates without changing the design RTL."""
from pathlib import Path
import re

from ..isa import require


def read(name):
    return Path("npu", name + ".sv").read_text()


def part(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a)]


def matrix():
    t = read("float/npu_fp_tile")
    require("16:121" in t and t.count("for (integer l=0;l<256;l=l+1)") == 15,
            "Revisit K16 partition")
    ctl = part(t, "    reg [LAT-1:0]", "    reg [8191:0] partial")
    ctl += part(t, "    assign out_valid", "    assign out_acc")
    ctl += part(t, "    // The tail", "    if (REFERENCE)")
    header = """input clk, rst_n, advance, out_ready, in_valid, in_bf16, input [2:0] in_dst,
    output in_ready,out_valid,out_bf16, output [2:0] out_dst, output wire [7:0] pending"""
    tags = f"""module tags({header}, output [120:0] v,m);
    localparam LAT=121;
{ctl}
    assign v=valid;
    assign m=mode;
endmodule
"""
    # Keep one (m,n) through ALL K positions. Each node uses a distinct A and B.
    # Retain the entire valid/destination scoreboard and the original enable logic.
    regs = part(t, "        reg [41:0] p1", "        // Count").replace("[0:255]", "")
    ops = part(t, "                if (valid[7*k])", "            end\n")
    ops = (ops.replace(" for (integer l=0;l<256;l=l+1)", "")
           .replace("[l]", "").replace("[32*l+:32]", "")
           .replace("[16*(l/16)+:16]", "[15:0]").replace("[256+16*(l%16)+:16]", "[31:16]"))
    shifts = part(t, "        always @(posedge clk) if (in_ready) begin\n            if (in_valid) seed",
                  "                if (valid[7*k])")
    chain = f"""module chain({header}, input packed16,in_zero,
    input [511:0] a,b, input [255:0] packed_a,packed_b, input [31:0] in_acc,
    output [31:0] out_acc, output [15:0] out_store);
    import npu_fp::*;
    localparam LAT=121;
{ctl}
    reg [31:0] partial[0:15], ab[0:15][0:105], seed[0:8];
    wire [255:0] left,right;
    for(genvar i=0;i<16;i=i+1) begin
        assign left[16*i+:16] = packed16 ? packed_a[16*i+:16] : narrow(in_bf16,a[32*i+:32]);
        assign right[16*i+:16] = packed16 ? packed_b[16*i+:16] : narrow(in_bf16,b[32*i+:32]);
    end
    assign out_acc=partial[15];
    assign out_store=narrow(out_bf16,out_acc);
{regs}
{shifts.replace("8192'd0", "32'd0").replace("gather(left,right,k)", "{right[16*k+:16],left[16*k+:16]}")}
{ops}
            end
        end
endmodule
"""
    # Disjoint area units. One skew unit carries one bit per k, plus 16 seed bits.
    skew = f"""module skew(input clk, in_ready, in_valid, in_zero, input [104:0] valid,
    input [15:0] operands,in_acc, output [15:0] last, init);
    reg ab[0:15][0:105];
    reg [15:0] seed[0:8];
    assign init=seed[8];
    for(genvar i=0;i<16;i=i+1) assign last[i]=ab[i][7*i];
{shifts.replace("8192'd0", "16'd0").replace("gather(left,right,k)", "operands[k]")}
            end
        end
endmodule
"""
    stage = (ops.replace("ab[k][7*k]", "pair").replace("k==0 ? seed[8]:partial[k-1]", "ps")
             .replace("partial[k]", "result").replace("[k]", "").replace("7*k", "0"))
    mac = f"""module mac(input clk, in_ready, input [14:0] valid, input [0:0] mode,
    input [31:0] pair,ps, output reg [31:0] result);
    import npu_fp::*;
{regs.replace("[0:15]", "")}
    always @(posedge clk) if(in_ready) begin
{stage}
    end
endmodule
"""
    return dict(chain=chain, tags=tags, skew=skew, mac=mac,
                packin="""module packin(input bf,panel,input [31:0] x,input [15:0] p,output [15:0] y);
    assign y=panel ? p : npu_fp::narrow(bf,x);
endmodule
""", packout="""module packout(input bf,input [31:0] x,output [15:0] y);
    assign y=npu_fp::narrow(bf,x);
endmodule
""")


def arithmetic():
    # Registered primitive checks separate arithmetic depth from vector distribution.
    expressions = dict(add32="plus32(x,y)", mul32="times32(x,y)", sqrt32_test="sqrt32(x)",
                       rcp="recip32(x)", rsqrt="recip32(sqrt32(x))",
                       qmul="npu_exp::mulq(x,y)", exp32_test="npu_exp::exp32(x)")
    for name, expression in expressions.items():
        width = 58 if name == "qmul" else 32
        fields = f"[{width-1}:0]"
        yield name, f"""module {name}(input clk, input {fields} a,b, output reg {fields} z);
    import npu_vec_fp::*;
    reg {fields} x,y;
    always @(posedge clk) begin
        x<=a;
        y<=b;
        z<={expression};
    end
endmodule
"""


def bridge():
    """Keep NI, both 1024-bit bursts, handshakes and all return-token logic."""
    t = read("tile/npu_tile")
    ports = part(t, "    output wire rd_valid", "    input wire panel")
    wires = part(t, "    wire [2:0] valid", "    wire [255:0] unused")
    return f"""module bridge(input clk,rst_n,issue,compute_fault,storage_fault,
    input [63:0] decoded,input [2:0] ready,input request,input [255:0] response,
{ports}
    output [3:0] done,output fault,idle,output [2:0] spm_fire,
    output [17:0] write_addr,read_addr,output [255:0] write_data,output [1:0] req);
    localparam [5:0] NODE=7;
{wires.replace("store,ready", "store")}
    assign valid[0]=request;
    assign rdata[2]=response;
    assign write_addr=addr[1];
    assign write_data=wdata[1];
    assign read_addr=addr[2];
    assign req=valid[2:1];
    wire [3:0] net_done;
    wire network_fault,network_idle;
    assign fault=compute_fault || storage_fault || network_fault;
    assign spm_fire=valid & ready;
{t[t.index('    // Data from a read burst'):]}"""


def column(n, integrated=False):
    """Take n FP32 columns in all 16 rows including VLM, ACC, LSU and state."""
    require(n in (1,2,16), "Use one, two or all sixteen columns")
    t = read("tile/npu_compute")
    name = 'issue_path' if integrated else f'col{n}'
    ctrl = part(t, "    npu_core_ctrl", "    assign issue")
    p = part(t, "    input wire clk", "    output wire [4095:0] packed_out")
    extra = """    input [8191:0] result,vector_data, input [3:0] vector_dst,
    input vector_ready,vector_valid,vector_illegal,
    output [8191:0] first,second,matrix_a,matrix_b,matrix_ps,
    output matrix_zero,matrix_valid,output [2:0] matrix_dst,
    output retired,input bf16"""
    if integrated:
        extra += ", output [120:0] v,m"
    else:
        extra += """, input [3:0] cause,input valid,result_valid,result_bf16,
    input [2:0] wb_dst, input [7:0] pending,output [7:0] hazards,output ready,fetch"""
        for field in ("[15:0] pc", "halted", "[63:0] decoded"):
            p = p.replace("output wire " + field, "input wire " + field)
        p = p.replace("halted,fault", "halted,output wire fault").replace("output wire [19:0] seq,", "")
    body = t[t.index("    import npu_fp::*;"):]
    body = body.replace(part(t, "    wire vector_ready", "    wire supported"), "")
    body = body.replace(part(t, "    if(COLLECTIVE)", "    wire load_last"), "")
    mat = part(t, "    npu_fp_tile", "    always @(posedge clk)")
    taps = """    assign matrix_a=panel ? {4096'd0,panel_a} : first;
    assign matrix_b=panel ? {4096'd0,panel_b} : second;
    assign matrix_ps=panel ? (use_ring ? first:partial_in) : seed;
    assign matrix_valid=panel ? inject : issue && (op==32 || op==33);
    assign matrix_zero=panel ? clear_sum : op==32;
    assign matrix_dst=panel ? 3'd0 : vd[2:0];
"""
    if integrated:
        taps += """    tags scoreboard(.clk,.rst_n(rst_n && (panel || (run && !failed))),
        .advance(!panel || step),.in_valid(matrix_valid),.in_ready(unused_ready),
        .in_bf16(bf16),.in_dst(matrix_dst),.out_valid(result_valid),.out_ready(1'b1),
        .out_bf16(result_bf16),.out_dst(wb_dst),.pending,.v,.m);
"""
    else:
        body = body.replace(ctrl, "")
        for field in ("[3:0] cause,unused_busy,unused_complete", "valid,unused_wait,unused_operand",
                      "result_valid,result_bf16", "[7:0] pending", "[2:0] wb_dst"):
            body = body.replace(f"    wire {field};\n", "")
        for field in ("fetch", "ready", "[7:0] hazards"):
            body = body.replace("wire " + field + "=", "assign " + field.split()[-1] + "=")
    body = body.replace(mat, taps).replace("    wire [8191:0] result;", "")
    for signal in ("first", "second"):
        body = body.replace(f"wire [8191:0] {signal}=", f"assign {signal}=")
    text = f"module {name}(\n{p}{extra}\n);\n    localparam COLLECTIVE=1;\n{body}"
    # Full-width issue keeps the original row packing, register files and
    # enables. Only the matrix arithmetic and vector engine end at ports.
    if n == 16:
        return text
    # Substitute simultaneously. The new width of one port can equal an old
    # width of another (e.g. 256-bit panel vs. the original memory interface).
    edits = {
        "[511:0]": f"[{32*n-1}:0]", "9'b0": f"{5+(n-1)}'b0", "+:512": f"+:{32*n}",
        "7679:512": f"{480*n-1}:{32*n}", "[8191:0]": f"[{512*n-1}:0]",
        "[7679:0]": f"[{480*n-1}:0]", "[4095:0]": f"[{256*n-1}:0]",
        "4096'd0": f"{256*n}'d0", "[255:0]": f"[{16*n-1}:0]", "g<16": f"g<{n}",
    }
    require(all(old in text for old in edits), "Revisit storage cut")
    return re.sub("|".join(map(re.escape,edits)),lambda m: edits[m[0]],text)


def vector():
    # Retain the full input tile for transpose reads. Only row 0 retires.
    for name, path, limit in (("row", "vector/npu_vector", "row<16"),
                              ("qrow", "integration/npu_exp_dispatch", "r<16")):
        text = read(path)
        require(text.count(limit) == 1, "Revisit vector partition")
        yield name, (text.replace(limit, limit[:-2] + "1")
                     .replace("[8191:0] out_data", "[511:0] out_data")
                     .replace("[8191:0] normal_data,result", "[511:0] normal_data,result")
                     .replace("bad ? 8192'd0", "bad ? 512'd0"))


def ctrl_external():
    """Diagnostic only. Expose read and write ports of the validity bitmap."""
    t = read("rtl/npu_core_ctrl")
    require(t.count("local_valid")==5, "Revisit local bitmap interface")
    t = t.replace("output wire [3:0] cause", """output wire [3:0] cause,
    input wire live,output wire [13:0] read_id,write_id,output wire write_en,clear""")
    t = t.replace("    reg [16383:0] local_valid;", "")
    t = t.replace("local_valid[local_id]", "live", 1)
    t = t.replace("            local_valid <= 0;", "")
    t = t.replace(part(t,"                    if (!writes_shared[token]) local_valid",
                       "                v_valid <= v_valid"),"                end\n")
    return t.replace("endmodule","""    assign read_id = local_id;
    assign write_id = take_wait ? local_slot[token] : local_id;
    assign write_en = fire && !dma && (take_wait ? !writes_shared[token] : local_write);
    assign clear = !run;
endmodule""")


def issue_cut(pending_cut):
    """Bracket two candidate sources of delay. Retain both sides of the tag cut."""
    s = column(1, True)
    extra = "input live,output [13:0] read_id,write_id,output write_en,clear"
    if pending_cut:
        extra += ",input [7:0] pending_in,output [7:0] pending_out"
        s = s.replace("8'd0 : pending;", "8'd0 : pending_in;\n    assign pending_out=pending;")
    s = s.replace("output [120:0] v,m", f"output [120:0] v,m,{extra}")
    return s.replace(".cause\n", ".cause,.live,.read_id,.write_id,.write_en,.clear\n")
