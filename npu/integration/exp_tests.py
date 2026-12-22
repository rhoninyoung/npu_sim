"""Small exact-value tests for the separately enabled VEXP system."""
import argparse
from pathlib import Path
import struct
import sys

if __package__:
    from . import exp_check
else:
    import exp_check

isa,require=exp_check.isa,exp_check.require

SOURCE="""
TDMA_LD 0, 0, 0
WAIT 0
LDS 15, 0
VEXP 15, 15
VST 15, 1
TDMA_ST 0, 1, 1
VFIL 1, 0xff800000
VEXP 1, 1
VEXP 2, 1
VADD 2, 2, 2
VST 2, 2
TDMA_ST 1, 2, 2
WAIT 0
WAIT 1
EXIT
"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    require(not any(out.iterdir()),"choose an empty output directory")
    programs=[isa.assemble(SOURCE)]+[[isa.encode("EXIT")]]*15
    isa.emit_programs(programs,out/"program")
    for dtype,one,pos_inf,nan in (("fp16",0x3c00,0x7c00,0x7e00),("bf16",0x3f80,0x7f80,0x7fc0)):
        root=out/dtype
        root.mkdir()
        source=struct.pack("<8H",0,0x8000,pos_inf,pos_inf|0x8000,nan,nan|0x8001,0,0)*32
        result=struct.pack("<8H",one,one,pos_inf,0,nan,nan,one,one)*32
        expected=source+result+struct.pack("<H",0x4000)*256
        (root/"input.bin").write_bytes(source+bytes(1024))
        (root/"expected.bin").write_bytes(expected)
        exp_check.run(out/"program",root/"input.bin",root/"expected.bin",dtype,root/"system",16)
        damaged=bytearray(expected)
        damaged[1030]^=1
        delta=exp_check.difference(damaged,expected,dtype)
        require(delta["different_lanes"]==1 and delta["examples"][0]["block"]==2
                and delta["examples"][0]["lane"]==3,"bad mismatch address")
    isa.write_json(out/"summary.json",dict(status="PASS",experimental=True,source=SOURCE,
                                             dtypes=["fp16","bf16"],exp_tiles_per_dtype=3))


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError) as exc:
        sys.exit(f"Experimental regression failed: {exc}")
