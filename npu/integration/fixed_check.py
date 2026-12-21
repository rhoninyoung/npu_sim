"""Replay the cancellation witness with the independent fixed-point CModel profile."""
import argparse
from pathlib import Path
import struct
import sys

if __package__:
    from . import exp_check,exp_challenge,exp_audit
else:
    import exp_check,exp_challenge,exp_audit

isa,require=exp_check.isa,exp_check.require


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    out=parser.parse_args().output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    require(not any(out.iterdir()),"choose an empty output directory")
    require((exp_check.NPU/"exp/fixed.hpp").is_file(),"missing fixed-point reference header")
    programs=[isa.assemble(exp_challenge.SOURCE)]+[[isa.encode("EXIT")]]*15
    isa.emit_programs(programs,out/"program")
    (out/"input.bin").write_bytes(b"\xa5"*512)
    require(exp_audit.oracle(0xbe9fe000)==0x3f3b56de,"independent VEXP witness")
    reports={}
    for dtype in ("fp16","bf16"):
        # Exact difference of adjacent binary32 outputs on opposite sides of
        # the rounding decision. Encode the residual without using the CModel.
        residual=-2.0**-24
        word=struct.pack("<e",residual) if dtype=="fp16" else struct.pack("<f",residual)[2:]
        expected=out/f"expected-{dtype}.bin"
        expected.write_bytes(word*256)
        dest=out/dtype
        report=exp_check.run(out/"program",out/"input.bin",expected,dtype,dest,1,fixed_exp=True)
        require(report["status"]=="PASS" and report["exp_profile"]=="exp.q56.v1"
                and report["shared_delta"]["different_lanes"]==0,"residual mismatch")
        observed=report["exp_diagnostics"]
        require(observed["lanes"]==256 and observed["different_fp32"]==0,"VEXP mismatch")
        _,_,src,dst=(dest/"exp.txt").read_text().split()
        require(src=="be9fe000"*256 and dst=="3f3b56de"*256,"wrong witness")
        reports[dtype]=dict(code=f"{int.from_bytes(word,'little'):04x}",lanes=256,
                            shared_sha256=report["shared_sha256"],different_fp32=0,
                            different_stored=0,trace_sha256=isa.sha(dest/"trace.csv"))
    summary=dict(status="PASS",experimental=True,scope="cancellation witness only",
                 exp_profile="exp.q56.v1",compile_flags=["-DMESH16_FIXED_EXP=1"],
                 source=exp_challenge.SOURCE,input_fp32="be9fe000",result_fp32="3f3b56de",
                 residual=-2.0**-24,stores=reports)
    isa.write_json(out/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"Fixed-profile integration failed: {exc}")
