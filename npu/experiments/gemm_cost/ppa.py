"""Reduced physical proxies. Synthesize the original scalar FMA and scalable bit lanes.
No target-node or signoff interpretation. Keep the reference library outside reports.
"""
import re,json,subprocess
from pathlib import Path
from npu.isa import sha,write_json
from .run import OUT,REPORT
root=Path('.local/tools/ppa-local')
yosys=root/'venv/bin/yowasp-yosys'
ref=root/'ref/ref.lib'
rtl=Path('npu/float/mesh16_fp.sv').read_text()
body=rtl.split('package mesh16_fp;')[1].split('endpackage')[0].split('function automatic logic [31:0] fma16')[0]
body+='function automatic logic [31:0] fma16'+rtl.split('function automatic logic [31:0] fma16')[1].split('endfunction')[0]+'endfunction'
def run(name,verilog):
    work=OUT/'synth'
    work.mkdir(exist_ok=True)
    p=work/(name+'.sv')
    p.write_text(verilog)
    ys=work/(name+'.ys')
    (work/'io.constr').write_text("set_driving_cell INV_X1\nset_load 3.0\n")
    ys.write_text(f"""read_verilog -sv {p}
synth -top top -noabc
dfflibmap -liberty {ref}
abc -liberty {ref} -constr {work}/io.constr
stat -liberty {ref}
""")
    log=work/(name+'.log')
    with log.open('w') as f:
        status=subprocess.run([yosys,'-s',ys],stdout=f,stderr=subprocess.STDOUT)
    txt=log.read_text()
    if status.returncode: raise RuntimeError(txt[-800:])
    print(name,*[x for x in txt.splitlines() if 'Chip area' in x or 'Delay =' in x][-3:],flush=True)
    area=float(re.findall(r'Chip area.*?:\s*([0-9.]+)',txt)[-1])
    delay=re.findall(r'Delay\s*=\s*([0-9.]+)',txt)
    return dict(area_lib_units=area,abc_delay_ps=float(delay[-1]) if delay else None)
if __name__=='__main__':
    results={}
    for n in (1,4):
        v=f'module top(input bf,input [{16*n-1}:0] a,b,input [31:0] ps,output [31:0] out);\n'+body+'\nwire [31:0] z0=ps;\n'
        for i in range(n): v+=f'wire [31:0] z{i+1}=fma16(bf,a[{16*i}+:16],b[{16*i}+:16],z{i});\n'
        results['fma'+str(n)]=run(f'fma{n}',v+f'assign out=z{n}; endmodule\n')
    for depth in (1,6,10,12,20,30,36,72):
        w=max(1,(depth-1).bit_length())
        v=f"""module top(input clk,we,input [{w-1}:0] ra,wa,input [7:0] d,output [7:0] q);
        reg [7:0] mem[0:{depth-1}];
        always @(posedge clk) if(we) mem[wa]<=d;
        assign q=mem[ra];
        endmodule"""
        results['rf'+str(depth)]=run(f'rf{depth}',v)
    write_json(REPORT/'synth.json',dict(lib_sha256=sha(ref),version=subprocess.check_output([yosys,'-V'],text=True).strip(),
        source=(root/'ref/ref.url').read_text().strip(),cells=results))
