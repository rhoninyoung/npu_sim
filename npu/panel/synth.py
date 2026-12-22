"""Check full logical bank ports and map one byte lane against a local library."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from ..isa import require, sha, write_json
from ..experiments import asap7


def check(out):
    flags=asap7.mapping_flags()
    read_libs="\n".join(f"read_liberty -lib -ignore_miss_func -ignore_miss_dir {lib}"
                        for lib in asap7.libraries("TT"))
    out.mkdir(parents=True)
    results={}
    (out/"load.constr").write_text(asap7.CONSTRAINTS)
    for name,count,depth,width in (("npu_panel_cache",4,8,1024),("npu_result_fifo",2,16,2048)):
        src=Path("npu/panel")/(name+".sv")
        script=out/(name+".ys")
        net=out/(name+".json")
        script.write_text(f"""read_verilog -sv {src}
hierarchy -top {name}
proc
opt
memory_collect
check -assert
write_json {net}
synth -top {name} -noabc
check -assert
stat
design -reset
read_verilog -sv {src}
chparam -set W 8 {name}
synth -top {name} -noabc
dfflibmap {flags}
abc {flags} -constr {out}/load.constr
{read_libs}
check -assert
stat {flags}
""")
        log=out/(name+".log")
        with log.open("w") as f:
            subprocess.run([asap7.YOSYS,"-s",script],stdout=f,stderr=subprocess.STDOUT,check=True)
        cells=json.loads(net.read_bytes())["modules"][name]["cells"]
        banks=[c["parameters"] for c in cells.values() if c["type"]=="$mem_v2"]
        require(len(banks)==count,"bank count")
        for bank in banks:
            for param,expected in dict(WIDTH=width,SIZE=depth,RD_PORTS=1,WR_PORTS=1,
                                       RD_CLK_ENABLE=0,WR_CLK_ENABLE=1).items():
                require(int(bank[param],2)==expected, f"{name} {param}")
        text=log.read_text()
        bits=count*depth*width
        cells=re.findall(r"(\d+)\s+\$_DFFE_PP_",text)
        require(bool(cells) and max(map(int,cells))==bits, "full-width DFF count")
        delay=re.findall(r"Delay\s*=\s*([0-9.]+)",text)
        results[name]=dict(banks=count,depth=depth,width=width,bytes=count*depth*width//8,
                           read_ports=1,write_ports=1,full_dffe=bits,sha256=sha(src),
                           lane8_area=float(re.findall(r"Chip area.*?:\s*([0-9.]+)",text)[-1]),
                           lane8_delay_ps=float(delay[-1]) if delay else None)
    require(2*results["npu_panel_cache"]["bytes"]+results["npu_result_fifo"]["bytes"]==16384,
            "budget")
    write_json(out/"summary.json",dict(status="PASS",banks=results,technology=asap7.provenance(),
               scope="full port inference and 8-bit mapped lane only, no placement or STA"))
    print(results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    check(parser.parse_args().out)
