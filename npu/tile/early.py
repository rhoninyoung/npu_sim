"""Third round: validate early stores and alternating operands on 128³ and an unseen K tail."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from .aot import Gemm
from .check import run
from .correlate import one
from .stream import generate_stream
from ..bench import square128_inputs
from ..compiler import compile_export
from ..demo import put_inputs,read_outputs
from ..execute import load_package,execute
from ..isa import pack,require,write_json,sha
from ..kernels import Plan,generate,standalone
from ..oracle import judge,random_inputs,reference,make_image
from ..runtime import Device
from ..sim.replay import DEFAULT_BINARY,replay


def main(root,mesh):
    torch.set_num_threads(1)
    out=root/"early-store"
    out.mkdir()
    binary=root/"array16/array.vvp"
    dev=Device()
    tasks=[]
    reports={}
    with ThreadPoolExecutor(3) as pool:
        for tag,k,dtype in (("square128",128,"fp16"),("tail",97,"bf16")):
            d=out/tag
            d.mkdir()
            t=standalone("mm",[(128,k),(k,128)])
            if tag=="square128":
                inputs,expected=square128_inputs()
                image=(root/"array16/square128/input.bin").read_bytes()
            else:
                inputs=random_inputs(t,dtype,71931)
                expected=reference(t,inputs)
                image=bytes(make_image(t,inputs,dtype))
            ep=torch.export.export(Gemm(),inputs,strict=True)
            torch.export.save(ep,d/"model.pt2")
            manifest=compile_export(ep,d/"aot",target="streaming-gemm")
            put_inputs(d/"inputs",manifest,inputs)
            execute(d/"aot",d/"inputs",d/"result",keep=True)
            proof=judge(read_outputs(d/"result")[0],expected,exact=(tag=="square128"))
            prog=load_package(d/"aot")[2][0]
            init=(d/"result/k000.in").read_bytes()
            require(init[:t.output.base*512]==image[:t.output.base*512],"input bytes")
            golden=(d/"result/k000.out").read_bytes()
            if tag=="square128":
                require(golden==(root/"array16/square128/expected.bin").read_bytes(),"128³ golden")
            result=json.loads((d/"aot/k000/blocking.json").read_bytes())
            rows=result["trials"]
            selected=rows[result["winner"]]
            before=min((r for r in rows if "rotation" not in r),
                       key=lambda r:(r["cycles"],r["data"],r["conflicts"],r["id"]))
            for r in rows:
                plan=Plan(**r["plan"])
                p=generate_stream(t,plan,r["rotation"]) if "rotation" in r else generate(t,plan)
                require(hashlib.sha256(b"".join(map(pack,p))).hexdigest()==r["program_sha256"],"schedule drift")
                require(dev.launch(p,bytearray(image),dtype)==golden,"candidate mismatch")
            print(tag,"checked",len(rows),before["cycles"],selected,flush=True)
            reports[tag]=dict(dtype=dtype,k=k,oracle=proof,candidates=len(rows),before=before,
                              selected=selected,early_candidates=sum("rotation" in r for r in rows))
            tasks.append((tag,"picked",selected,pool.submit(run,d/"picked",binary,16,dtype,prog,image,golden)))
            if tag=="tail":
                base=generate(t,Plan(**before["plan"]))
                tasks.append((tag,"previous",before,pool.submit(run,d/"previous",binary,16,dtype,base,image,golden)))
            else:
                require(before["program_sha256"]==json.loads((root/"array-search/summary.json").read_bytes())
                        ["selected"]["program_sha256"],"baseline drift")
        for tag,kind,r,future in tasks:
            d=out/tag
            hw=future.result()
            require(hw["cycles"]==r["cycles"],"edge mismatch")
            if kind=="picked":
                require(hw["program_sha256"]==load_package(d/"aot")[1]["launches"][0]["sha256"],"AOT mismatch")
            row=one(d/kind,d/(kind+"-check"),16)
            linked=replay(d/kind/"program",d/(kind+"-sim"),mesh_binary=mesh,
                          shared_blocks=(d/kind/"input.bin").stat().st_size//512)
            require(hw["data"]==linked["df_beats"],"traffic drift")
            reports[tag][kind]=dict(verification=row,booksim=linked["cycles"],rtl=hw["cycles"])
            print(tag,kind,hw["cycles"],linked["cycles"],flush=True)
    write_json(out/"summary.json",dict(status="PASS",cases=reports,rtl_sha256=sha(binary),
               seed_tail=71931,measurement="UNMEASURED",scope="pipelined 16-core GEMM only"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--mesh-binary",type=Path,default=DEFAULT_BINARY)
    args=parser.parse_args()
    main(args.root.resolve(),args.mesh_binary.resolve())
