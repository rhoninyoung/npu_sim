"""Distinguish a one-ULP internal VEXP error from matching final kernel images."""
import argparse
import json
from pathlib import Path
import struct
import sys

if __package__:
    from . import exp_check, exp_audit
else:
    import exp_check, exp_audit

isa,require=exp_check.isa,exp_check.require

# The operand was observed at core 0, seq 37, lane 212 of softmax/trial-03.
# Compare the actual VEXP result with this host's stored binary32 reference.
SOURCE="""
VFIL 0, 0xbe9fe000
VEXP 1, 0
VFIL 2, 0x3f3b56df
VSUB 3, 1, 2
VST 3, 0
TDMA_ST 0, 0, 0
WAIT 0
EXIT
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    out=parser.parse_args().output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    require(not any(out.iterdir()),"choose an empty output directory")
    isa.emit_programs([isa.assemble(SOURCE)]+[[isa.encode("EXIT")]]*15,out/"program")
    # Nonzero initial contents distinguish a real write of zero from a missing DMA.
    (out/"input.bin").write_bytes(b"\xa5"*512)
    (out/"expected.bin").write_bytes(bytes(512))
    x,low,high=(exp_audit.value(w) for w in (0xbe9fe000,0x3f3b56de,0x3f3b56df))
    with exp_audit.decimal.localcontext() as context:
        context.prec=100
        fraction=(context.exp(x)-low)/(high-low)
    require(exp_audit.oracle(0xbe9fe000)==0x3f3b56de and 0<fraction<0.5,"invalid witness")
    pairs={}
    for dtype,code in (("fp16",0x8001),("bf16",0xb380)):
        dest=out/dtype
        try:
            exp_check.run(out/"program",out/"input.bin",out/"expected.bin",dtype,dest,16)
        except ValueError as exc:
            if "experimental RTL / CModel mismatch" not in str(exc):
                raise
        else:
            raise ValueError("witness no longer diverges, re-evaluate current RTL and host reference")
        _,_,src,dst=(dest/"exp.txt").read_text().split()
        require(src=="be9fe000"*256 and dst=="3f3b56de"*256,"unexpected VEXP observation")
        result=json.loads((dest/"summary.json").read_bytes())
        require(result["status"]=="FAIL" and result["exp_diagnostics"]["finite_peak_ulp"]==1
                and result["exp_diagnostics"]["different_if_narrowed_immediately"]==0
                and result["shared_delta"]["different_lanes"]==256, "unexpected witness")
        require((dest/"shared.bin").read_bytes()==struct.pack("<H",code)*256, "wrong residual")
        pairs[dtype]=dict(cmodel_code="0000",rtl_code=f"{code:04x}",different_lanes=256)
    report=dict(status="REPRODUCED",scope="VEXP experimental path, intentional numerical mismatch",
                source=SOURCE,input_fp32="be9fe000",host_fp32="3f3b56df",rtl_fp32="3f3b56de",
                decimal_offset_ulp=str(fraction),residual=-2.0**-24,stores=pairs)
    isa.write_json(out/"summary.json",report)
    print(json.dumps(report))


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"VEXP witness failed: {exc}")
