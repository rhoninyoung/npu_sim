"""Check full-width RTL admission against unbounded integer arithmetic."""
from pathlib import Path
import argparse
import subprocess
from ..isa import require


def cases():
    for y in range(1,257):
        for x in range(1,256//y+1):
            qmax=min(4096,(8192-2*y*x)//max(y,x))
            for q in sorted({1,2,qmax,min(qmax+1,4096)}):
                used=4*(y+x)*q+16*y*x
                for blocks in sorted({min(used-1,65536),min(used,65536),65536}):
                    yield y,x,min(65535,16*q),blocks
    for y,x in ((0,1),(1,0),(1,257),(256,256),(513,1),(1023,1023),(16,17),(1,1)):
        for k in (0,1,15,16,17,65535):
            for blocks in (0,24,65536,65537):
                yield y,x,k,blocks


def verify(root):
    root.mkdir(parents=True)
    expected=[]
    with (root/"input.txt").open("w") as f:
        for y,x,k,blocks in cases():
            q=(k+15)//16
            ok=(0<y*x<=256 and q>0 and max(y,x)*q+2*y*x<=8192 and
                4*(y+x)*q+16*y*x<=blocks<=65536)
            expected.append(y*x if ok else 0)
            print(f"{y<<38|x<<22|k:x} {blocks:x}",file=f)
    (root/"tb.sv").write_text("""
module tb;
    reg clk=0;
    reg [55:0] descriptor;
    reg [16:0] blocks;
    wire ok;
    wire [8:0] groups;
    integer f;
    npu_panel_bounds dut(.*);
    initial begin
        f=$fopen("input.txt","r");
        while($fscanf(f,"%h %h",descriptor,blocks)==2) begin
            repeat(6) begin #1 clk=1; #1 clk=0; end
            $display("%0d",ok ? groups:0);
        end
    end
endmodule
""")
    subprocess.run(["iverilog","-g2012","-s","tb","-o",root/"bounds.vvp",
                   "npu/panel/npu_panel_bounds.sv",root/"tb.sv"],check=True)
    actual=subprocess.check_output(["vvp","bounds.vvp"],cwd=root,text=True).splitlines()
    require(list(map(int,actual))==expected,"D8 groups or capacity mismatch")
    return len(expected)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    print("PASS bounds",verify(p.parse_args().out))
