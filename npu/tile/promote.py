"""Exercise the compiler target independently, then compare its selected ROMs with the RTL search."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
from .aot import Gemm
from ..bench import square128_inputs
from ..compiler import compile_export
from ..demo import put_inputs,read_outputs
from ..isa import require,sha,write_json
from ..oracle import judge


def main(root):
    out=root/"blocking-aot"
    out.mkdir()
    inputs,expected=square128_inputs()
    ep=torch.export.export(Gemm(),inputs,strict=True)
    torch.export.save(ep,out/"square128.pt2")
    m=compile_export(ep,out/"aot",target="blocking-gemm")
    put_inputs(out/"inputs",m,inputs)
    subprocess.run([sys.executable,"-S","-m","npu.execute",out/"aot",out/"inputs",out/"result","--keep-images"],check=True)
    proof=judge(read_outputs(out/"result")[0],expected,exact=True)
    selected=json.loads((root/"array-search/prediction.json").read_bytes())["selected"]
    trial=root/"array-search/winner"
    require(m["predicted_rtl_edges"]==selected["cycles"] and m["launches"][0]["plan"]==selected["plan"],
            "target did not recover the selected schedule")
    hashes=[sha(trial/"program"/f"c{i:02}.bin") for i in range(16)]
    require(m["launches"][0]["sha256"]==hashes,"compiler selected different ROMs")
    require(sha(out/"result/k000.out")==sha(trial/"expected.bin"),"compiler result drift")
    differences=sum(a!=b for a,b in zip((out/"result/k000.in").read_bytes(),(trial/"input.bin").read_bytes()))
    # AOT starts with zeroed work buffers; the adversarial standalone image
    # poisons them. Check that *only* output memory differs initially.
    require((out/"result/k000.in").read_bytes()[:65536]==(trial/"input.bin").read_bytes()[:65536],"input mismatch")
    write_json(out/"summary.json",dict(status="PASS",target=m["schedule_target"],proof=proof,
               predicted_rtl_edges=m["predicted_rtl_edges"],abstract_cycles=m["abstract_cycles"],
               program_sha256=hashes,initial_output_buffer_byte_differences=differences,
               input_bytes=65536,output_sha256=sha(out/"result/k000.out")))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    main(ap.parse_args().root)
