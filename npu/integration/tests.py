"""Small independent FP16/BF16 GEMM oracle, control overlap and injection tests."""
import argparse
import csv
from pathlib import Path
import struct
import sys

if __package__:
    from . import check
else:
    import check

isa,require=check.isa,check.isa.require

# The first MMA remains live when v0 is overwritten. The snapshot taken at issue
# must survive. Put B transposed in memory to stress aliasing on VTRANS, too.
SOURCE = """
TDMA_LD 0, 16383, 0
TDMA_LD 1, 0, 1
WAIT 1
LDS 1, 0
VTRANS 1, 1
WAIT 0
LDS 0, 16383
VFIL 2, 0x3f800000
V2ACC 7, 2
MMA 7, 0, 1
VFIL 0, 0
ACC2V 2, 7
VST 2, 1
TDMA_ST 1, 1, 2
LDS 0, 16383
LOOP 2, 1
MMA 7, 0, 1
STS 7, 2
TDMA_ST 2, 2, 3
ACC2V 15, 7
VROUND 15, 15
VROW 15, 15
VCOL 15, 15
VZERO_TAIL 15, 15, 13
VST 15, 3
TDMA_ST 3, 3, 4
MMA.Z 7, 0, 1
STS 7, 4
TDMA_ST 0, 4, 5
WAIT 2
WAIT 0
WAIT 3
WAIT 1
TDMA_LD 3, 5, 6
WAIT 3
LDS 3, 5
VROW 3, 3
ACC2V 5, 7
VROUND 5, 5
VADD 5, 5, 3
VROUND 5, 5
VFIL 6, 0
VMAX 5, 5, 6
VZERO_TAIL 5, 5, 13
VST 5, 6
TDMA_ST 0, 6, 7
VFIL 4, 0x40800000
VRSQRT 4, 4
VRCP 4, 4
VSUB 5, 5, 4
VMUL 5, 5, 4
VMIN 5, 5, 4
VRSUM 5, 5, 13
VRMAX 5, 5, 7
VST 5, 7
TDMA_ST 1, 7, 8
WAIT 1
WAIT 0
EXIT
"""


def fixture(dtype,root):
    def pack(value):
        # All intermediate integers are exact in binary16, bfloat16 and binary32.
        require(abs(value)<256, "fixture range")
        if dtype=="fp16":
            return struct.pack("<e",value)
        return struct.pack("<f",value)[2:]
    def block(fn):
        return b"".join(pack(fn(i,j)) for i in range(16) for j in range(16))
    def a(m,k):
        return (m+3*k)%5-2
    def b(k,n):
        return (2*k+n+1)%3-1
    def dot(m,n):
        return sum(a(m,k)*b(k,n) for k in range(16))
    data=block(a)+block(lambda n,k:b(k,n))
    bias=block(lambda i,j:(j%7)-3 if i==0 else 100)
    def relu(i,j):
        return max(0,dot(i,j)+(j%7)-3) if j<13 else 0
    def reduced(i,_j):
        return sum(min(2,2*(relu(i,j)-2)) for j in range(13))
    expected=(data+block(lambda m,n:1+dot(m,n))+block(lambda m,n:1+3*dot(m,n))
              +block(lambda m,n:1+3*dot(0,0) if n<13 else 0)+block(dot)+bias+block(relu)+block(reduced))
    root.mkdir()
    (root / "input.bin").write_bytes(data+b"\xa5"*2048+bias+b"\x5a"*1024)
    (root / "expected.bin").write_bytes(expected)
    programs=[isa.assemble(SOURCE)]+[[isa.encode("EXIT")]]*15
    require({isa.decode(w)[0] for w in programs[0]} == check.SUPPORTED, "incomplete ISA coverage")
    isa.emit_programs(programs,root/"program")


def corruption_test(root,rtl,dtype):
    damaged=root/"fault"
    damaged.mkdir()
    normal=root/"normal"
    for name in ("program.hex","sizes.hex"):
        (damaged/name).write_bytes((normal/name).read_bytes())
    # Flip a sign in A[0,0] *only* in the DUT RAM. Trace and effects must still
    # match. Compare written tiles to prove the numerical checker catches it.
    image=bytearray((root/"input.bin").read_bytes())
    image[1] ^= 0x80
    (damaged/"input.hex").write_text(
        "".join(image[i:i+512][::-1].hex()+"\n" for i in range(0,len(image),512)))
    log=check.invoke([check.tool("vvp"),rtl,f"+BF={int(dtype=='bf16')}","+LIMIT=5000"],
                     damaged,"system.log")
    require("SYSTEM_PASS" in log, "fault run did not finish")
    for name in ("trace.csv","effects.csv"):
        require((normal/name).read_bytes()==(damaged/name).read_bytes(), "unexpected control mismatch")
    raw=b"".join(bytes.fromhex(row)[::-1] for row in (damaged/"output.hex").read_text().splitlines())
    expected=(root/"expected.bin").read_bytes()
    require(len(raw)==len(expected),"truncated fault image")
    try:
        check.verify_equal(raw[1024:],expected[1024:],"injected fault")
    except ValueError as exc:
        require("mismatch" in str(exc),"wrong fault")
        return sum(a!=b for a,b in zip(raw[1024:],expected[1024:]))
    raise ValueError("injected input sign fault did not reach output")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--k-par",type=int,choices=(16,),default=16)
    args=parser.parse_args()
    dest=args.output.resolve()
    dest.mkdir(exist_ok=True,parents=True)
    require(not any(dest.iterdir()),"choose an empty output directory")
    model=check.model_build(dest)
    rtl=check.rtl_build(dest,9,args.k_par)
    stats={}
    for dtype in ("fp16","bf16"):
        root=dest/dtype
        fixture(dtype,root)
        result=check.execute(root/"program",root/"input.bin",root/"expected.bin",
                             dtype,root/"normal",args.k_par,model,rtl)
        require(result["matrix"]==4 and result["dma"]==9,"count mismatch")
        require(result["acc_stalls"]>0,"missing matrix dependency")
        with (root/"normal/matrix.csv").open() as stream:
            tags=[(int(r["core"]),int(r["seq"]),int(r["acc"])) for r in csv.DictReader(stream)]
        require(tags==[(0,j,7) for j in (9,16,17,27)],"matrix tags lost under backpressure")
        stats[dtype]={"cycles":result["cycles"], "acc_stalls":result["acc_stalls"],
                      "mismatched_output_bytes_after_injection":corruption_test(root,rtl,dtype)}
    unsupported=dest/"unsupported"
    isa.emit_programs([isa.assemble("VFIL 0, 0\nVEXP 0, 0\nEXIT")]+
                      [[isa.encode("EXIT")]]*15,unsupported)
    try:
        check.execute(unsupported,root/"input.bin",root/"expected.bin",dtype,dest/"bad",
                      args.k_par,model,rtl)
    except ValueError as exc:
        require("unsupported opcode VEXP" in str(exc),"wrong unsupported error")
    else:
        raise ValueError("accepted VEXP")
    report=dict(status="PASS",opcodes=sorted(check.SUPPORTED),rejected="VEXP",tests=stats)
    isa.write_json(dest/"summary.json",report)
    print(report)


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"System regression failed: {exc}")
