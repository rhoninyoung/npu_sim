"""Check captured VEXP results against high-precision decimal exponentiation."""
import argparse
import decimal
import functools
import json
from pathlib import Path
import struct
import sys

if __package__:
    from . import exp_check
else:
    import exp_check

D=decimal.Decimal
INF=0x7f800000


def value(bits):
    return D.from_float(struct.unpack(">f",struct.pack(">I",bits))[0])


def nearest(y):
    # Binary64 supplies a nearby candidate only. Choose among its binary32
    # neighbors using decimal distances, with ties resolved by the low bit.
    try:
        pivot=struct.unpack(">I",struct.pack(">f",float(y)))[0]
    except OverflowError:
        pivot=INF
    candidates=range(max(0,pivot-1),min(INF,pivot+1)+1)
    def distance(code):
        # Overflow rounds as if the significand continued at exponent 128.
        point=value(code) if code<INF else D(2**128)
        return abs(point-y),code&1
    with decimal.localcontext() as ctx:
        ctx.prec=300
        return min(candidates,key=distance)


@functools.lru_cache(maxsize=131072)
def oracle(bits):
    x=value(bits)
    if x.is_nan():
        return 0x7fc00000
    if x>=90:
        return INF
    if x<=-110:
        return 0
    # Re-evaluate at two precisions. This is a high-precision numerical audit,
    # not exhaustive proof of correct rounding over all binary32 inputs.
    a=nearest(decimal.Context(prec=80).exp(x))
    b=nearest(decimal.Context(prec=120).exp(x))
    exp_check.require(a==b,f"unstable decimal oracle x={bits:08x}")
    return b


def audit(folder):
    report=json.loads((folder/"summary.json").read_bytes())
    exp_check.require(report["experimental"] and report["exp_diagnostics"]["tiles"]>0,
                      "missing VEXP evidence")
    count=mismatches=0
    examples=[]
    with (folder/"exp.txt").open() as trace:
        for line in trace:
            core,seq,src,dst=line.split()
            exp_check.require(len(src)==len(dst)==2048,"truncated VEXP tile")
            for lane in range(256):
                off=8*(255-lane)
                x=int(src[off:off+8],16)
                y=int(dst[off:off+8],16)
                expected=oracle(x)
                count+=1
                if expected!=y:
                    mismatches+=1
                    if len(examples)<6:
                        examples.append(dict(core=int(core),seq=int(seq),lane=lane,
                                             src=f"{x:08x}",rtl=f"{y:08x}",decimal=f"{expected:08x}"))
    exp_check.require(count==report["exp_diagnostics"]["lanes"],"invalid VEXP lane count")
    return dict(run=str(folder),lanes=count,rtl_vs_decimal=mismatches,examples=examples,
                trace_sha256=exp_check.isa.sha(folder/"exp.txt"),
                rtl_vs_host=report["exp_diagnostics"]["different_fp32"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    reports=[audit(d) for d in args.runs]
    report=dict(runs=reports,precisions=[80,120],lanes=sum(r["lanes"] for r in reports),
                rtl_vs_decimal=sum(r["rtl_vs_decimal"] for r in reports),
                rtl_vs_host=sum(r["rtl_vs_host"] for r in reports))
    if args.output:
        with args.output.open("x") as out:
            json.dump(report,out,indent=2)
            out.write("\n")
    print(json.dumps(report))
    exp_check.require(not report["rtl_vs_decimal"],"captured VEXP differs from decimal oracle")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"VEXP audit failed: {exc}")
