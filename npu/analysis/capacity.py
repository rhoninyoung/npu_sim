"""Check exact 512-byte SPM addresses against nine candidate capacities."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from npu import execute, ir, isa, kernels, runtime
from npu.isa import require
from npu.kernels import Asm, Plan, generate

MIB = 1 << 20
TILE = 512
LOCAL_OPS = {isa.OPS[n][0] for n in ("TDMA_LD","TDMA_ST","LDS","STS","VST")}


def load(path, archived):
    if not archived:
        g, m, programs = execute.load_package(path)
    else:
        # Earlier ROMs can still be verified against the same ISA. Never regenerate
        # them in place with today's lowering and call that fixed mapping.
        require(isa.sha(path/"manifest.json") == (path/"manifest.sha256").read_text().strip(),
                "manifest drift")
        m = json.loads((path/"manifest.json").read_bytes())
        require(m["format"] == 1 and m["abi"] == isa.ABI and
                m["isa_sha256"] == isa.sha(isa.ISA_FILE) and
                m["graph_sha256"] == isa.sha(path/"graph.json"), "graph or ABI drift")
        g = json.loads((path/"graph.json").read_bytes())
        require(ir.place(g) == m["placement"], "archived layout mismatch")
        programs = []
        for index, entry in enumerate(m["launches"]):
            folder = path / f"k{index:03}" / "program"
            require([isa.sha(folder/f"c{i:02}.bin") for i in range(16)] == entry["sha256"],
                    "archived program drift")
            programs.append(isa.load_programs(folder))
    require(len(g["nodes"]) == len(m["launches"]) == len(programs), "launch count")
    require(len(m["inputs"]) == len(g["inputs"]), "input count")
    for i, x in enumerate(g["inputs"]):
        if x["kind"] == "constant":
            require(m["inputs"][i]["sha256"] == isa.sha(path/f"const{i:03}.bin"),
                    "constant drift")
    for n, entry in zip(g["nodes"], m["launches"]):
        require((n["op"], n["name"]) == (entry["op"], entry["output"]), "launch mismatch")
    return g, m, programs


def reshape(source, shapes):
    g = deepcopy(source)
    require(set(shapes) == {v["name"] for v in g["inputs"]}, "unexpected source inputs")
    for x in g["inputs"]:
        x["shape"] = list(shapes[x["name"]])
    shapes = dict(shapes)
    for n in g["nodes"]:
        if n["op"] == "scale":
            n["attrs"]["value"] = shapes["q" if "q" in shapes else "x"][-1]**-0.5
        shape = kernels.infer(n["op"], [shapes[a] for a in n["args"]], n["attrs"])
        n["shape"] = list(shape)
        shapes[n["name"]] = shape
    ir.check_ir(g)
    return g


def describe(case, source, g, layout, origin):
    # Lowest possible peak under current whole-tensor, no-spill lifetimes.
    peak = 0
    for i in range(-1, len(g["nodes"])+1):
        ranges = sorted((q["base"], q["base"]+q["blocks"]) for q in layout["tensors"].values()
                        if q["first"] <= i <= q["last"])
        require(all(a[1] <= b[0] for a,b in zip(ranges, ranges[1:])), "live overlap")
        require(all(0 <= a < b <= layout["blocks"] for a,b in ranges), "allocation range")
        peak = max(peak, sum(b-a for a,b in ranges))
    return dict(case=case, source=source, origin=origin, dtype=g["dtype"],
                inputs={x["name"]: x["shape"] for x in g["inputs"]},
                shared_bytes=layout["bytes"], peak_live_bytes=peak*TILE,
                shared_without_reuse=layout["without_reuse"], layout=layout["tensors"],
                launches=[], local_bytes=0, max_words_per_core=0, dynamic=0, dma_blocks=0)


def verify(row, task, p, name):
    # All selected capacities are contiguous prefixes of the existing address
    # spaces. After semantic preflight, maxima are exact range checks per variant.
    stats = task.check(p)
    high = shared = n_dma = 0
    h = hashlib.sha256()
    for prog, stat in zip(p, stats["cores"]):
        h.update(struct.pack("<I", len(prog)))
        h.update(isa.pack(prog))
        n_dma += sum(stat["ops"].get(op, 0) for op in ("TDMA_LD","TDMA_ST"))
        for word in prog:
            op = word >> 56
            if op in LOCAL_OPS:
                high = max(high, (word >> 16 & 65535)+1)
            if op in (1, 2):
                shared = max(shared, (word & 65535)+1)
    require(shared*TILE <= row["shared_bytes"], "DMA above allocated image")
    words = max(map(len,p))
    row["launches"].append(dict(name=name, op=task.op, local_bytes=high*TILE,
                                 shared_address_end=shared*TILE, dma_blocks=n_dma,
                                 max_words_per_core=words, dynamic=stats["dynamic"],
                                 rom_sha256=h.hexdigest()))
    row["max_words_per_core"] = max(row["max_words_per_core"], words)
    row["local_bytes"] = max(row["local_bytes"], high*TILE)
    row["dynamic"] += stats["dynamic"]
    row["dma_blocks"] += n_dma


def examine(case, source, g, manifest, programs=None):
    layout = ir.place(g)
    row = describe(case, source, g, layout, "fixed_aot" if programs else "reallocated_fixed_plan")
    for i, (node, task, entry) in enumerate(zip(g["nodes"], ir.tasks(g,layout), manifest["launches"])):
        p = programs[i] if programs else generate(task, Plan(**entry["plan"]))
        verify(row, task, p, node["name"])
    return row


def stream_max(task):
    """Single row, four in-flight blocks, consume in order. No whole-row buffer."""
    a = Asm(Plan(window=4))
    x, = task.inputs
    require(x.rows == 1 and task.op == "amax", "only single-row amax")
    for j, slot in a.loads([(x.at(0,j),j) for j in range(x.n)]):
        a("LDS",8,slot)
        a("VRMAX",10 if j else 11,8,x.tail(j))
        if j:
            a("VMAX",11,11,10)
    a.store(11,task.output,0,0)
    a("WAIT",0)
    a("EXIT")
    return [a.words]+[[isa.encode("EXIT")] for _ in range(15)]


def reductions(device, width):
    g = dict(dtype="bf16", inputs=[dict(name="x",shape=[1,width],kind="input")],
             nodes=[dict(name="y",op="amax",args=["x"],shape=[1,1],attrs={})], outputs=["y"])
    layout = ir.place(g)
    task, = ir.tasks(g,layout)
    # All valid entries are negative. One less negative value appears at the
    # final valid column, making zero padding or a skipped tail observable.
    image = bytearray(layout["bytes"])
    for j in range(task.inputs[0].n):
        start = task.inputs[0].at(0,j)*TILE
        n = task.inputs[0].tail(j)
        image[start:start+2*n] = b"\x00\xc0"*n  # BF16 -2
    image[start+2*n-2:start+2*n] = b"\x80\xbf"  # BF16 -1
    expected = image.copy()
    out = task.output.base*TILE
    expected[out:out+2] = b"\x80\xbf"
    for method in ("cached","stream"):
        row = describe(f"amax-{width}-{method}", "standalone", g, layout, method)
        p = generate(task,Plan(window=4)) if method == "cached" else stream_max(task)
        verify(row, task, p, "y")
        require(device.launch(p, image.copy(), "bf16") == expected, "amax CModel mismatch")
        row["cmodel"] = "PASS_FULL_IMAGE"
        yield row


def evaluate(row, local_mib, shared_mib):
    reasons = []
    if row["local_bytes"] > local_mib*MIB:
        reasons.append("LOCAL_RANGE")
    if row["shared_bytes"] > shared_mib*MIB:
        reasons.append("SHARED_LIVE" if row["peak_live_bytes"] > shared_mib*MIB else "SHARED_LAYOUT")
    return "+".join(reasons) if reasons else "FIT"


def run(graphs, out, archived=False):
    cases, sources = [], {}
    for family in ("block","residual","decode"):
        for dtype in ("fp16","bf16"):
            key = f"{family}-{dtype}"
            path = graphs/key/"fused/aot"
            g, m, programs = load(path, archived)
            require(g["dtype"] == dtype, "unexpected precision")
            sources[key] = isa.sha(path/"manifest.json")
            cases.append(examine(key,key,g,m,programs))
            if dtype != "bf16":
                continue
            variants = {}
            if family == "decode":
                for length in (8192,16384,32768):
                    variants[f"decode-d128-l{length}"] = dict(q=(1,128),k=(length,128),v=(length,128))
            elif family == "residual":
                variants["residual-m1024-d128"] = dict(x=(1024,128),w=(128,128),b=(128,))
            else:
                variants["block-l256-d64-h128"] = dict(
                    x=(256,64),p_gain=(64,),p_q_weight=(64,64),p_k_weight=(64,64),
                    p_v_weight=(64,64),p_o_weight=(64,64),p_gate_weight=(128,64),
                    p_up_weight=(128,64),p_down_weight=(64,128))
            for name, shapes in variants.items():
                cases.append(examine(name,key,reshape(g,shapes),m))

    device = runtime.Device()
    for width in (65537,131073):
        cases.extend(reductions(device,width))
    out.mkdir(parents=True)
    with (out/"matrix.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("case","core_mib","shared_mib","status","local_bytes",
                         "shared_bytes","peak_live_bytes","max_words_per_core","dma_blocks"))
        for row in cases:
            row["capacity"] = {}
            for local in (2,4,8):
                for shared in (8,16,32):
                    status = evaluate(row,local,shared)
                    row["capacity"][f"{local}/{shared}"] = status
                    writer.writerow((row["case"],local,shared,status,row["local_bytes"],
                                     row["shared_bytes"],row["peak_live_bytes"],
                                     row["max_words_per_core"],row["dma_blocks"]))
    report = dict(status="CHECKED_ADDRESS_RANGES", scope="same ABI, no DDR spill, no timing or PPA",
                  archived=archived, abi=isa.ABI, manifests=sources, kernel_sha256=isa.sha(kernels.__file__),
                  cmodel_sha256=isa.sha(runtime.DEFAULT_LIB), script_sha256=isa.sha(__file__),
                  cases=cases)
    isa.write_json(out/"summary.json",report)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--archived", action="store_true",
                        help="earlier lowering, same ABI. Revalidate existing words without re-emission")
    args = parser.parse_args()
    for r in run(**vars(args)):
        print(r["case"],r["local_bytes"],r["shared_bytes"],r["peak_live_bytes"],
              r["max_words_per_core"],r["capacity"]["2/8"])
