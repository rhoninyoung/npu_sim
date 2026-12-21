"""Challenge BookSim finalists against the blocking physical core. Validate new winner in RTL."""
import argparse
import hashlib
import json
from pathlib import Path
from .check import run
from .cycles import simulate
from ..isa import pack,require,write_json
from ..kernels import Plan,standalone,generate
from ..runtime import Device
from ..sim.replay import DEFAULT_BINARY,replay


def main(root,mesh):
    root=root.resolve()
    out=root/"array-search"
    out.mkdir()
    base=root/"array16"
    verdict=json.loads((root/"kernels/square128/verdict.json").read_bytes())
    t=standalone("mm",[(128,128),(128,128)])
    source=(base/"square128/input.bin").read_bytes()
    golden=(base/"square128/expected.bin").read_bytes()
    device=Device()
    rows=[]
    seen=set()
    def trial(plan,idx):
        program=generate(t,plan)
        digest=hashlib.sha256(b"".join(pack(p) for p in program)).hexdigest()
        if digest in seen:
            return
        if idx is not None:
            require(verdict["trials"][idx]["program_sha256"]==digest,"changed search space")
        seen.add(digest)
        t.check(program)
        require(device.launch(program,bytearray(source),"fp16")==golden,"candidate numerical failure")
        _,info=simulate(program,16,t.blocks)
        rows.append(dict(id=len(rows),first_search_id=idx,program_sha256=digest,plan=vars(plan),**info))
    for r in verdict["trials"]:
        trial(Plan(**r["plan"]),r["id"])
    for order in ("row","column","snake","grid"):
        for window in (2,3,4):
            for stores in (1,2,3,4):
                trial(Plan(window,2,2,order,True,stores),None)
    best=min(rows,key=lambda r:(r["cycles"],r["data"],r["conflicts"],r["id"]))
    write_json(out/"prediction.json",dict(trials=rows,selected=best))
    print(len(rows),best,flush=True)
    p=generate(t,Plan(**best["plan"]))
    rtl=run(out/"winner",base/"array.vvp",16,"fp16",p,source,golden)
    for key in ("cycles","issued","req","data","ack","overlap","conflicts","lsu","scatter","gather"):
        require(rtl[key]==best[key],"cycle-model mismatch "+key)
    ref=replay(out/"winner/program",out/"sim",mesh_binary=mesh,shared_blocks=t.blocks)
    write_json(out/"summary.json",dict(status="PASS",selected=best,candidates=len(rows),
               earlier_candidates=len(verdict["trials"]),rtl=rtl["cycles"],booksim=ref["cycles"],
               scope="closed-loop search on fixed 128³ shape, all checked in CModel, selected variant in Icarus"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--mesh-binary",type=Path,default=DEFAULT_BINARY)
    args=parser.parse_args()
    main(args.root,args.mesh_binary)
