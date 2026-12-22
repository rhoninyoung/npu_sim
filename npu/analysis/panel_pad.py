"""Try zero extension for adverse compact-panel shapes. Score original MACs."""
import argparse
from itertools import product
import json
from pathlib import Path
import tempfile

import torch
from torch.nn.functional import pad

from ..isa import emit_programs, load_programs, require, sha, write_json
from ..kernels import standalone, generate, Plan
from ..oplab.gate import NumericGate
from ..oracle import read_tensor, make_image, reference, judge, pack_tensor
from ..panel.check import run
from ..panel.lower import lower
from ..panel.model import PEAK


def aligned(size):
    return sorted({(size+block-1)//block*block for block in (64,128,192,256)})


def challenge(root, name, dest):
    base = root/name
    record = json.loads((base/"case.json").read_bytes())
    m,n,k = record["shape"]
    dt = record["dtype"]
    original = standalone("mm",[(m,k),(k,n)])
    image = (base/"input.bin").read_bytes()
    golden = (base/"golden.bin").read_bytes()
    require(sha(base/"input.bin") == record["input"] and
            sha(base/"golden.bin") == record["golden"], "baseline changed")
    a,b = [read_tensor(image,buf,dt) for buf in original.inputs]
    candidates = []
    for y,x in product(aligned(m),aligned(n)):
        task = standalone("mm",[(y,k),(k,x)])
        rom = generate(task,Plan(4,4,2,"row",True,4))
        inputs = (pad(a,(0,0,0,y-m)),pad(b,(0,x-n)))
        gate = NumericGate(task,dt)
        memory = make_image(task,inputs,dt)
        # Exact equality after discarding the padded rows and columns
        # is mandatory for every layout before its schedule is priced.
        expected = gate.device.launch(rom,memory.copy(),dt)
        output = read_tensor(expected, task.output, dt)
        judge(output, reference(task,inputs))
        cropped = image[:original.output.base*512]+pack_tensor(output[:m,:n])
        require(cropped == golden, "padding changed an original output")
        (panel, proof), = lower(task,rom,gate,("compact",))
        best = proof["ranked"][0]
        candidates.append((dict(m=y,n=x,cycles=best["cycles"],read_beats=best["read_beats"],
                                word=best["word"],schedules=len(proof["ranked"]),rom=proof["gate"]["rom"]),
                           panel,proof,rom,memory,expected))
    candidates.sort(key=lambda t: (t[0]["cycles"],t[0]["read_beats"],t[0]["word"]))
    choice,p,proof,rom,memory,expected = candidates[0]
    d = dest/name
    sub = d/"compact"
    sub.mkdir(parents=True)
    emit_programs(rom,d/"program")
    require(rom == load_programs(d/"program"), "padded ROM")
    (d/"input.bin").write_bytes(memory)
    (d/"golden.bin").write_bytes(expected)
    (sub/"word.bin").write_bytes(p.word.to_bytes(8,"little"))
    write_json(sub/"search.json",proof)
    rtl = run(root/"obj1/Vpanel_array", sub,p,len(proof["ranked"]))
    prev = json.loads((base/"compact/pass.json").read_bytes())
    unpadded = next(t for t,*_ in candidates if (t["m"],t["n"]) == (m,n))
    require(unpadded["cycles"] == prev["cycles"] and unpadded["word"] == prev["word"], "baseline")
    result = dict(case=name,original=prev["cycles"],padded_shape=[p.m,p.n,p.k],
                  cycles=rtl["cycles"],useful_pct=100*m*n*k/(PEAK*rtl["cycles"]),
                  extra_mac_ratio=p.m*p.n/(m*n)-1,
                  layout_candidates=[t[0] for t in candidates])
    write_json(d/"summary.json",result)
    print(name, result["padded_shape"],prev["cycles"],rtl["cycles"],result["useful_pct"],flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    root = parser.parse_args().root
    torch.set_num_threads(2)
    require(json.loads((root/"summary.json").read_bytes())["status"] == "PASS", "run make panel first")
    out = Path(tempfile.mkdtemp(prefix="padding-",dir=root))
    print(out,flush=True)
    rows = [challenge(root, f"{name}-{dt}", out)
            for name in ("odd","square384") for dt in ("fp16","bf16")]
    write_json(out/"summary.json",dict(status="PASS",results=rows,script=sha(__file__),
               compact_rtl=sha(root/"obj1/Vpanel_array")))
