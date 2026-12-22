"""Close the GEMM scheduling loop using four ROM sets on one compiled RTL top."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from .check import run
from ..isa import load_programs, require, sha, write_json


def main(root):
    root=root.resolve()
    out=root/"array-rerank"
    out.mkdir()
    base=root/"array16"
    square128=root/"kernels/square128"
    result=json.loads((square128/"verdict.json").read_bytes())
    winner=result["feedback"]["winner"]
    programs={f'trial-{e["id"]:02}':square128/f'trial-{e["id"]:02}' for e in result["linked"]}
    programs["grid"]=root/"regression/overlap"
    selected=f"trial-{winner:02}"
    binary=base/"array.vvp"
    image=(base/"square128/input.bin").read_bytes()
    golden=(root/"regression/overlap/expected.bin").read_bytes()

    def exercise(item):
        key,src=item
        program=src/"program"
        sim=json.loads((src/"sim/summary.json").read_bytes())
        require((src/("shared.bin" if key=="grid" else "input.bin")).read_bytes()==image,"input drift")
        if key==selected:
            hw=json.loads((base/"square128/summary.json").read_bytes())
        else:
            hw=run(out/key,binary,16,"fp16",load_programs(program),image,golden)
        require(hw["status"]=="PASS" and hw["program_sha256"]==[sim["program_sha256"][f"c{i:02}.bin"] for i in range(16)]
                and hw["fma"]==2097152 and hw["data"]==sim["df_beats"] and hw["issued"]==sim["dynamic"],
                "noncomparable execution")
        return dict(name=key,rtl=hw["cycles"],model=sim["cycles"],data_beats=hw["data"],traffic=sim["bytes"],
                    conflict_core_cycles=hw["conflicts"],parallel_handshakes=hw["overlap"],issued=hw["issued"],
                    program=hw["program_sha256"],output_sha256=hw["shared_sha256"])

    with ThreadPoolExecutor(max_workers=3) as pool:
        runs=list(pool.map(exercise,programs.items()))
    require(len(set(r["output_sha256"] for r in runs))==1,"different numerical results")
    data=dict(status="PASS",grade="simulated RTL rising edges, no frequency or device measurement",
              scope="one 128³ case on pipelined GEMM subsystem",binary_sha256=sha(binary),runs=runs,
              best_by_rtl=min(runs,key=lambda r:(r["rtl"],r["traffic"]))["name"],
              best_by_model=min(runs,key=lambda r:(r["model"],r["traffic"]))["name"])
    write_json(out/"summary.json",data)
    print(data["best_by_rtl"],data["best_by_model"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
