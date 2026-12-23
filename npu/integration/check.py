"""Run real NPU GEMM ROMs against the RTL control and floating-point tile."""
import argparse
import filecmp
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
NPU = HERE.parent
sys.path.insert(0,str(NPU.parent))
from npu import isa, machine
from npu.tensor import STAGES
from npu.vector.timing import COLUMN_CYCLES
from npu.rtl.check import invoke, stage, tool

SOURCES = [NPU / "float" / "npu_fp.sv", NPU / "float" / "npu_fp_tile.sv",
           NPU / "vector" / "npu_vec_fp.sv", NPU / "vector" / "npu_vec_sfu.sv", NPU / "vector" / "npu_vec_alu.sv",
           NPU / "vector" / "npu_vector.sv",
           NPU / "rtl" / "npu_decode.sv", NPU / "rtl" / "npu_core_ctrl.sv", HERE / "system_tb.sv"]
SUPPORTED = {
    "TDMA_LD","TDMA_ST","WAIT","LDS","STS","VST","MMA.Z","MMA","ACC2V","V2ACC",
    "VRCP","VRSQRT","VADD","VSUB","VMUL","VMAX","VMIN","VRSUM","VRMAX",
    "VFIL","VROUND","VTRANS","VROW","VCOL","VZERO_TAIL","LOOP","EXIT"
}


def model_build(out):
    # Build from the current checkout so the host reference cannot silently drift.
    model = NPU / "cmodel"
    binary = out / "npu"
    invoke([tool("c++"),"-std=c++17","-O2","-fno-fast-math","-ffp-contract=off",
            model/"model.cpp",model/"main.cpp","-o",binary],out,"model-build.log")
    return binary


def rtl_build(out,blocks,parallel):
    isa.require(parallel==16, "fixed M16 N16 K16 pipeline")
    invoke([tool("iverilog"),"-g2012","-s","system_tb",f"-Psystem_tb.BLOCKS={blocks}",
            f"-Psystem_tb.LAT={STAGES}",
            "-o","sim.vvp",*SOURCES],out,"rtl-build.log")
    return out / "sim.vvp"


def watchdog_limit(launch,base):
    # Worst-case chain: every MMA consumes the previous writeback.
    return max(base*(c["dynamic"]+1)+STAGES*sum(c["ops"].get(op,0) for op in ("MMA","MMA.Z"))
               + sum(16*steps*c["ops"].get(op,0) for op,steps in COLUMN_CYCLES.items())
               for c in launch["cores"])


def verify_equal(actual,expected,label):
    if actual == expected:
        return
    for j, (a,b) in enumerate(zip(actual,expected)):
        if a != b:
            raise ValueError(f"{label} mismatch at Shared block {j//512} byte {j%512}: "
                             f"actual {a:#04x}, expected {b:#04x}")
    raise ValueError(f"{label} size mismatch: actual {len(actual)}, expected {len(expected)}")


def execute(program_dir, image, expected, dtype, dest, parallel=16, model=None, rtl=None):
    isa.require(dtype in ("fp16","bf16") and parallel == 16, "invalid configuration")
    programs = isa.load_programs(program_dir)
    for c, prog in enumerate(programs):
        for pc, w in enumerate(prog):
            name, _ = isa.decode(w)
            isa.require(name in SUPPORTED, f"unsupported opcode {name} core={c} pc={pc}")
    size = image.stat().st_size
    isa.require(0 < size <= isa.SPEC["shared_spm_bytes"] and size%512 == 0
                and size == expected.stat().st_size, "input and expected must be full Shared images")
    blocks = size//512
    launch = machine.verify(programs,blocks)
    dest.mkdir(exist_ok=True,parents=True)
    isa.require(not any(dest.iterdir()), "choose an empty output directory")
    source = [*SOURCES,HERE/"check.py",NPU/"isa.py",NPU/"machine.py",NPU/"tensor.py",NPU/"rtl"/"check.py",
              isa.ISA_FILE,*sorted((NPU/"cmodel").glob("*.*"))]
    hashes = {str(s.relative_to(NPU)):isa.sha(s) for s in source}
    stage(programs,dest)
    with image.open("rb") as data, (dest/"input.hex").open("w") as source:
        for _ in range(blocks):
            source.write(data.read(512)[::-1].hex()+"\n")
    if model is None:
        model = model_build(dest)
    invoke([model,dtype,program_dir.resolve(),image.resolve(),"cmodel"],dest,"model-run.log")
    model_out = dest/"cmodel"
    reference = (model_out/"shared.bin").read_bytes()
    verify_equal(reference,expected.read_bytes(),"CModel / supplied golden")

    if rtl is None:
        rtl = rtl_build(dest,blocks,parallel)
    watchdog = watchdog_limit(launch,32)
    log = invoke([tool("vvp"),rtl,f"+BF={int(dtype=='bf16')}",f"+LIMIT={watchdog}"],
                 dest,"system.log")
    done = re.findall(r"^CORE_DONE core=(\d+) cycles=(\d+)$",log,re.M)
    isa.require([int(c) for c,_ in done] == list(range(16)), "incomplete core replay")
    result = re.search(r"^SYSTEM_PASS (.+)$",log,re.M)
    isa.require(result, "missing RTL termination marker")
    stats = {k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",result.group(1))}
    matrix = sum(c["ops"].get(op,0) for c in launch["cores"] for op in ("MMA","MMA.Z"))
    vector = sum(cnt for c in launch["cores"] for op,cnt in c["ops"].items()
                 if 48 <= isa.OPS[op][0] <= 63)
    dma = sum(c["ops"].get(op,0) for c in launch["cores"] for op in ("TDMA_LD","TDMA_ST"))
    isa.require(stats["matrix"] == matrix and stats["dma"] == dma
                and stats["issued"] == launch["dynamic"] and stats["vector"] == vector
                and stats["beats"] == matrix
                and stats["cycles"] == sum(int(v) for _,v in done), "RTL accounting mismatch")
    for name in ("trace.csv","effects.csv"):
        isa.require(filecmp.cmp(dest/name,model_out/name,shallow=False), f"RTL / CModel {name} mismatch")
    with (dest/"output.hex").open() as lines, (dest/"shared.bin").open("wb") as output:
        for row in lines:
            isa.require(len(row.strip())==1024, "malformed 512-byte RTL block")
            output.write(bytes.fromhex(row)[::-1])
    verify_equal((dest/"shared.bin").read_bytes(),reference,"RTL / CModel")
    report = dict(status="PASS",abi=isa.ABI,dtype=dtype,k_parallel=parallel,
                  scope="one RTL controller + FP and vector tiles, 16 streams replayed serially, behavioral storage/DMA",
                  timing="synthetic testbench edges only",cores=16,shared_bytes=size,
                  input_sha256=isa.sha(image),expected_sha256=isa.sha(expected),
                  shared_sha256=isa.sha(dest/"shared.bin"),trace_sha256=isa.sha(dest/"trace.csv"),
                  effects_sha256=isa.sha(dest/"effects.csv"),fma=matrix*4096,
                  source_sha256=hashes,
                  program_sha256=[isa.sha(program_dir/f"c{i:02d}.bin") for i in range(16)],
                  compare=["CModel trace","CModel effects","CModel Shared","supplied Shared"],**stats)
    isa.write_json(dest/"summary.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program_dir",type=Path)
    parser.add_argument("input_bin",type=Path)
    parser.add_argument("expected_bin",type=Path)
    parser.add_argument("dtype",choices=("fp16","bf16"))
    parser.add_argument("out_dir",type=Path)
    parser.add_argument("--k-par",type=int,choices=(16,),default=16)
    args=parser.parse_args()
    report = execute(args.program_dir,args.input_bin,args.expected_bin,args.dtype,
                     args.out_dir.resolve(),args.k_par)
    print(json.dumps({k:v for k,v in report.items() if not k.endswith("sha256")},sort_keys=True))


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        sys.exit(f"Integration failed: {exc}")
