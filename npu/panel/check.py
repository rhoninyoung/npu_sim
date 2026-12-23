"""Rebuild real dual-mode RTL, qualify C-Model first, then compare every edge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

import torch
from ..experiments.gemm.inputs import SHAPES
from ..isa import emit_programs, require, sha, write_json
from ..kernels import standalone, generate, Plan
from ..oplab.gate import NumericGate
from ..oracle import read_tensor, random_inputs, make_image, reference, judge
from ..runtime import DEFAULT_LIB
from ..tile.cycles import simulate
from ..tile.stream import generate_stream
from .lower import lower, MODES
from .model import Panel, SPEC, PEAK

CASES = dict(SHAPES, tail=(128,128,97), odd=(320,320,320), mixed=(256,384,256),
             edge3=(192,192,192), store_bound=(512,512,16))



def prepare(out, name, shape, dtype, prior=False):
    m,n,k = shape
    task = standalone("mm", [(m,k),(k,n)])
    if name in ("square128", "tail"):
        # Same ROM generators and plans as the prior 82-candidate winners.
        plan = Plan(3,2,2,"column",True,4)
        rom = generate_stream(task, plan, 3) if k == 128 else generate(task, plan)
    else:
        rom = generate(task, Plan(4,4,2,"row",True,4))
    gate = NumericGate(task, dtype)
    plans = []
    for mode, (panel, proof) in zip(MODES, lower(task, rom, gate), strict=True):
        d = out/mode
        d.mkdir(parents=True)
        (d/"word.bin").write_bytes(panel.word.to_bytes(8,"little"))
        write_json(d/"search.json", proof)
        plans.append((d, panel, len(proof["ranked"])))
    # Never pass expected bytes or a schedule to the RTL driver.
    dt,seed,image,expected = gate.samples[int(dtype == "bf16")]
    if prior:
        # Rebuild the earlier 82-plan study inputs without reading any archive.
        if name == "square128":
            from ..bench import square128_inputs
            inputs, expected = square128_inputs()
            seed = "square128_inputs"
        else:
            seed = 71931
            inputs = random_inputs(task,dt,seed)
            expected = reference(task, inputs)
        image = make_image(task, inputs, dt)
    for buf in task.inputs:
        read_tensor(image, buf, dt, check_padding=True)
    golden = gate.device.launch(rom, image.copy(), dt)
    verdict = judge(read_tensor(golden,task.output,dt), expected, exact=seed == "square128_inputs")
    (out/"input.bin").write_bytes(image)
    (out/"golden.bin").write_bytes(golden)
    emit_programs(rom, out/"program")
    write_json(out/"case.json", dict(shape=shape, dtype=dt, seed=seed, torch=verdict,
               input=sha(out/"input.bin"), golden=sha(out/"golden.bin"), rom=proof["gate"]["rom"]))
    return plans, (rom, task.blocks) if task.blocks <= 512 and max(map(len,rom)) <= 256 else None


def match(path, expected):
    with path.open() as f:
        rows = csv.reader(f)
        next(rows)
        for i, exp in enumerate(expected):
            got = tuple(map(int,next(rows,())))
            if got != exp:
                raise ValueError(f"{path} row {i}: expected {exp}, got {got}")
        require(next(rows,None) is None, f"{path}: excess rows")


def run(exe, d, panel, candidates, ordinary=None, pause=0):
    out = d.parent
    word = int.from_bytes((d/"word.bin").read_bytes(), "little")
    require(Panel.parse(word) == panel, "AOT mismatch")
    stats, meta, rows = panel.predict(pause, trace=True)
    args = [exe, f"{word:016x}", out/"input.bin", d/"result.bin", d/"trace.csv", str(pause)]
    if ordinary:
        args.append(out/"program")
    result = json.loads(subprocess.check_output(args, text=True))
    ticks = result.pop("ordinary")
    if ordinary:
        rom, blocks = ordinary
        trace, info = simulate(rom, 16, blocks, descriptor_reference=True)
        match(out/"ordinary.csv", ((t,z,pc) for t,z,_,pc,_ in trace))
        require(info["cycles"] == ticks and sha(out/"ordinary.bin") == sha(out/"golden.bin"),
                f"{out} ordinary ROM mismatch")
        write_json(out/"ordinary.json", info)
    require(result == stats, f"{d} P-Model mismatch {result} vs {stats}")
    match(d/"trace.csv", rows)
    require(sha(d/"result.bin") == sha(out/"golden.bin"), f"{d} C-Model mismatch")
    record = dict(case=out.name, mode=d.name, m=panel.m, n=panel.n, k=panel.k,
                  dtype=panel.dtype, panel=f"{panel.r}x{panel.c}", candidates=candidates,
                  word=f"{word:016x}", **result, **meta, ordinary=ticks, sha256=sha(d/"result.bin"))
    write_json(d/"pass.json", record)
    print(out.name, d.name, record["panel"], stats["cycles"], "edges PASS", flush=True)
    return record


def rectangles(exe, root):
    # Challenge the order/feedback logic even for plans that never win.
    # Two adjacent output panels exercise page reuse across a K restart.
    for r in range(1,7):
        for c in range(1,7):
            dtype = "bf16" if (r+c)%2 else "fp16"
            shape = 64*r, 128*c, 49
            out = root/f"rect-{r}-{c}"
            plans, _ = prepare(out, "stress", shape, dtype)
            d, _, count = plans[(r+c)%2]
            p = Panel(*shape,dtype,r,c,bool((r+c)%2))
            rows = json.loads((d/"search.json").read_bytes())["ranked"]
            require(any(int(x["word"],16) == p.word for x in rows), "ungated panel")
            (d/"word.bin").write_bytes(p.word.to_bytes(8,"little"))
            yield run(exe,d,p,count,None,5)


def reject(exe, compact=False):
    word = Panel(256,256,256,"fp16",4,4,False).word
    bad = [word ^ (1<<56), word | (1<<32), word | (1<<16), word & ~65535,
           word & ~(7<<53), word | (3<<50), word ^ (1<<53), word & ~(65535<<32),
           (word & ~65535) | 65535, word | (1024<<32) | (1024<<16)]
    if compact:
        unsupported = [Panel(256,256,256,"fp16",4,4,True),
                       Panel(384,384,256,"fp16",6,6,False),
                       Panel(512,512,64,"fp16",4,4,False)]
        for p in unsupported:
            require(not p.fits_compact(), "expected rejection")
            require(subprocess.check_output([exe,f"{p.word:016x}","-","-","-","0"],
                    text=True).strip() == "reject", "compact overcommit")
    for value in bad:
        try:
            Panel.parse(value)
        except ValueError:
            require(subprocess.check_output([exe,f"{value:016x}","-","-","-","0"],
                    text=True).strip() == "reject", "invalid command accepted")
        else:
            raise ValueError(f"negative fixture parsed {value:x}")
    return len(bad)+(len(unsupported) if compact else 0)


def sources():
    paths = [Path("Makefile"), DEFAULT_LIB]
    for pattern in ("panel/*.*","float/npu_fp*.sv","rtl/npu_*.sv","fabric/npu_*.sv",
                    "vector/npu_*.sv","exp/npu_exp.sv","exp/npu_exp_lane.sv","integration/npu_exp_dispatch.sv",
                    "tile/npu_*.sv","tile/stream.py","tile/cycles.py","spec/*.json","oplab/gate.py",
                    "cmodel/*.cpp","cmodel/*.hpp","*.py","experiments/gemm/inputs.py"):
        paths.extend(Path("npu").glob(pattern))
    return {str(p):sha(p) for p in paths}


def main(root, jobs):
    torch.set_num_threads(2)
    root.mkdir(parents=True)
    before = sources()
    with ThreadPoolExecutor(max_workers=2) as builds:
        compiled = [builds.submit(subprocess.run,
                    ["bash","npu/panel/build.sh",root/f"obj{i}",str(i)], check=True) for i in range(2)]
        for job in compiled:
            job.result()
    exe, small = (root/f"obj{i}/Vpanel_array" for i in range(2))
    rejected = reject(exe)+reject(small,True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures, stress = [], []
        for name, shape in CASES.items():
            for dtype in ("fp16","bf16"):
                out = root/f"{name}-{dtype}"
                plans, ordinary = prepare(out, name, shape, dtype)
                for d,p,count in plans:
                    binary = small if d.name == "compact" else exe
                    futures.append(pool.submit(run,binary,d,p,count,ordinary if d.name == "base" else None))
                    if name in ("short", "tail", "square256", "odd", "mixed", "square384"):
                        sub = out/("pause-"+d.name)
                        sub.mkdir()
                        (sub/"word.bin").write_bytes(p.word.to_bytes(8,"little"))
                        stress.append(pool.submit(run,binary,sub,p,0,None,7))
                for job in futures+stress:
                    if job.done():
                        job.result()
        prior = []
        for name, dt in (("square128","fp16"), ("tail","bf16")):
            plans, ordinary = prepare(root/"prior"/name, name, CASES[name], dt, prior=True)
            for d,p,count in plans:
                prior.append(run(small if d.name == "compact" else exe,d,p,count,
                                 ordinary if d.name == "base" else None))
        extra = list(rectangles(exe, root/"stress"))
        results = [job.result() for job in futures]
        paused = [job.result() for job in stress]
    for base, wide, compact in zip(results[::3],results[1::3],results[2::3], strict=True):
        require(base["sha256"] == compact["sha256"] == wide["sha256"], "profile image")
        if base["word"] == compact["word"]:
            d = root/base["case"]
            require(sha(d/"base/trace.csv") == sha(d/"compact/trace.csv"), "compact timing drift")
    require(before == sources(), "source changed during qualification")
    with (root/"profile.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    summary = dict(status="PASS", spec=SPEC, peak_mac_per_cycle=PEAK, sources=before,
                   cases=len(CASES)*2, rtl=len(results), prior=len(prior), reset_pause=len(paused)+len(extra), rectangles=len(extra), rejected=rejected,
                   rom_replays=sum(bool(row["ordinary"]) for row in results+prior),
                   candidates=sum(row["candidates"] for row in results),
                   checked_edges=sum(row["cycles"] for row in results+paused+extra+prior),
                   profile_sha256=sha(root/"profile.csv"))
    write_json(root/"summary.json",summary)
    print(root/"summary.json", {k:v for k,v in summary.items() if type(v) is int})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--jobs",type=int,default=3)
    args = parser.parse_args()
    main(args.out,args.jobs)
