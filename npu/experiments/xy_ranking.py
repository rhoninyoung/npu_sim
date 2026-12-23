"""Compare XY schedule predictions to the native array on fixed ROM pairs."""
import argparse
import csv
from pathlib import Path
import subprocess

from ..bench import square128_inputs
from ..isa import emit_programs, load_programs, require, sha, write_json
from ..kernels import Plan, generate, standalone
from ..oplab.gate import NumericGate
from ..oracle import make_image, pack_tensor
from ..runtime import Device
from ..sim.replay import estimate
from ..tile.cycles import simulate
from ..tune import search


def run(out,exe,archive):
    task=standalone("mm",[(128,128)]*2)
    xs,expected=square128_inputs()
    image=make_image(task,xs,"fp16")
    expected=image[:task.output.base*512]+pack_tensor(expected)
    gate=NumericGate(task,"fp16")
    results={}
    def check(name,rom,src,gold):
        d=out/name
        emit_programs(rom,d/"program")
        proof=gate(rom)
        require(Device().launch(rom,bytearray(src),"fp16")==gold,"reference image")
        (d/"input.bin").write_bytes(src)
        log,cost=simulate(rom,16,task.blocks)
        rtl=int(subprocess.check_output([exe,d/"program",d/"input.bin",d,"fp16","0"]))
        require((d/"result.bin").read_bytes()==gold and rtl==cost["cycles"],name+" drain or data")
        with (d/"issue.csv").open() as f:
            issued=[(int(r["cycle"]),int(r["core"]),int(r["pc"]),int(r["word"],16))
                    for r in csv.DictReader(f)]
        require(issued==[(t,z,pc,rom[z][pc]) for t,z,_,pc,_ in log],name+" issue")
        results[name]=dict(proxy=estimate(rom)["cycles"],xy=cost["cycles"],rtl=rtl,
                           input=sha(d/"input.bin"),output=sha(d/"result.bin"),proof=proof)
    for w in (3,4):
        check(f"window{w}",generate(task,Plan(w,2,2,"column",True,4)),image,expected)
    if archive:
        # Historical bytes are test vectors only. Re-admit on the current ABI.
        for name,path in (("winner","array-search/winner"),("early","early-store/square128/picked")):
            base=archive/path
            check(name,load_programs(base/"program"),(base/"input.bin").read_bytes(),
                  (base/"expected.bin").read_bytes())
        for k in ("input","output"):
            require(results["winner"][k]==results["early"][k],"archive input or output drift")
    require(results["window3"]["rtl"]<results["window4"]["rtl"],"window ranking")
    shapes={}
    for n in (64,96,128):
        trial=search(standalone("mm",[(n,n)]*2),dtype="fp16")
        shapes[str(n)]=trial["xy"]
    write_json(out/"summary.json",dict(roms=results,exe=sha(exe),model_only=shapes))
    print(shapes)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("exe",type=Path)
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    run(args.out,args.exe,args.archive)
