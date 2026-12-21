"""Verify the held-request adapter and eight malformed client sequences."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
SOURCES=[HERE.parent/"memory/m16_local_pipe.sv",HERE/"m16_read_bridge.sv",HERE/"contract_tb.sv"]


def run(out):
    out=out.resolve()
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out) as work:
        commands={
            "iverilog_build":["iverilog","-g2012","-s","contract_tb","-o","test.vvp",*SOURCES],
            "iverilog":["vvp","test.vvp"],
            "verilator_build":["verilator","--binary","--timing","-j","4","--top-module","contract_tb",*SOURCES],
            "verilator":["obj_dir/Vcontract_tb"]}
        for name,cmd in commands.items():
            p=subprocess.run(cmd,cwd=work,timeout=120,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            (out/(name+".log")).write_text(p.stdout)
            if p.returncode or (not name.endswith("_build") and "BRIDGE_PASS lsu_beats=16 dma_beats=4 faults=8" not in p.stdout):
                raise RuntimeError(p.stdout[-1600:])
    report=dict(status="PASS",scope="adapter only",checked_lsu_beats=16,checked_dma_beats=4,
                negative_cases=8,simulators=["Icarus","Verilator"],
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES})
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
