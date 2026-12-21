"""Sanitized C++ differential on the finalist ROMs. Check a fixed grid control with identical inputs."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
from .isa import ROOT,require,sha,write_json
from .sim.replay import DEFAULT_BINARY,replay


def main(out,mesh):
    path=out/"regression"
    path.mkdir()
    binary=path/"sanitized"
    flags=["-std=c++17","-g","-O1","-ffp-contract=off","-fno-fast-math","-fno-omit-frame-pointer",
           "-fsanitize=address,undefined","-fno-sanitize-recover=all"]
    subprocess.run(["c++",*flags,ROOT/"cmodel/main.cpp",ROOT/"cmodel/model.cpp","-o",binary],check=True)
    count=0
    for d in sorted((out/"kernels").glob("*/trial-*")):
        case=d.parent.name
        dtype=json.loads((d.parent/"verdict.json").read_text())["dtype"]
        dest=path/case/d.name
        subprocess.run([binary,dtype,d/"program",d/"input.bin",dest],check=True)
        for f in ("trace.csv","effects.csv","shared.bin"):
            require(sha(dest/f)==sha(d/"cmodel"/f),"sanitizer mismatch")
        count+=1
    old=path/"overlap"
    # Independently construct an explicit grid schedule and exact integer oracle.
    from .bench import square128_inputs
    from .kernels import Plan, generate, standalone
    from .isa import emit_programs
    from .oracle import make_image, pack_tensor
    task=standalone("mm",[(128,128)]*2)
    inputs,expected=square128_inputs()
    image=make_image(task,inputs,"fp16")
    old.mkdir()
    emit_programs(generate(task,Plan(4,2,2,"grid",True,4)),old/"program")
    (old/"shared.bin").write_bytes(image)
    image[task.output.base*512:]=pack_tensor(expected)
    (old/"expected.bin").write_bytes(image)
    subprocess.run([binary,"fp16",old/"program",old/"shared.bin",old/"cmodel"],check=True)
    square128=out/"kernels/square128"
    w=json.loads((square128/"verdict.json").read_text())["feedback"]["winner"]
    winner=square128/f"trial-{w:02}"
    require(sha(old/"shared.bin")==sha(winner/"input.bin") and sha(old/"expected.bin")==
            sha(old/"cmodel/shared.bin")==sha(winner/"cmodel/shared.bin"),"128³ inputs or golden differ")
    info=replay(old/"program",old/"sim",mesh_binary=mesh,shared_blocks=192,compare_trace=(old/"cmodel/trace.csv",))
    latest=json.loads((winner/"sim/summary.json").read_text())
    require(info["profile"]==latest["profile"] and info["mesh_sha256"]==latest["mesh_sha256"],"profile drift")
    report=dict(status="PASS",sanitized_finalists=count,flags=flags,control="grid 2x2 resident, window=4, stores=4",
                input_sha256=sha(old/"shared.bin"),output_sha256=sha(old/"expected.bin"),
                grade=info["status"],grid_cycles=info["cycles"],grid_bytes=info["bytes"],
                winner_cycles=latest["cycles"],winner_bytes=latest["bytes"],measurement="UNMEASURED")
    write_json(path/"summary.json",report)
    print(report)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--mesh-binary",type=Path,default=DEFAULT_BINARY)
    args=ap.parse_args()
    main(args.out,args.mesh_binary)
