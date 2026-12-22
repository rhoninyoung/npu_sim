"""Probe descriptor-to-read and select-to-FMA timing with the same ABC setup."""
from .ppa import run,body
from .. import asap7
from .run import REPORT
from pathlib import Path
from npu.isa import write_json
REPORT.mkdir(parents=True,exist_ok=True)
base=Path('npu/experiments/gemm_cost')
source=(base/'lean.sv').read_text()
legal=source[source.index(' wire [31:0] m='):source.index(' wire accept=')]
desc=run('decode','''module top(input [63:0] cmd,output first_read);
localparam integer ROWS=256;
'''+legal+'''
  assign first_read=legal && m*k<=30720 && n*k<=30720;
endmodule
''')
# One PE at stage zero including LUT, the 6-to-1 operand select and
# feedback selection. Excludes bank setup, placement and route delay.
address=source[source.index(' function automatic [2:0] wrap6'):source.index(' wire [31:0] idx=')]
pe=run('stage0','''module top(input [95:0] a,b, input [31:0] old,even_q,odd_q,
input [2:0] ca0,cb0,input [5:0] cs,input [2:0] rr,cc,
input six,zero_acc,odd_sel,bf,output [31:0] y);
'''+body+'\n'+(base/'order.svh').read_text()+address+'''
wire [31:0] acc=zero_acc ? 0 : six ? (odd_sel ? odd_q:even_q) : old;
assign y=fma16(bf,a[ai*16+:16],b[bi*16+:16],acc);
endmodule
''')
write_json(REPORT/'paths.json',dict(technology=asap7.provenance(),first_read=desc,stage0=pe))
