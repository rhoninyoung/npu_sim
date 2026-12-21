#!/usr/bin/env python3
"""Independent static PyTorch export fixtures. Requires only torch and stdlib."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn
from torch.nn import functional as F


class ResidualRMS(nn.Module):
    def forward(self, x, skip, gamma):
        return F.rms_norm(x + skip, (63,), gamma, eps=1e-5)


class ResidualLayer(nn.Module):
    def forward(self, x, skip, gamma, beta):
        return F.layer_norm(x + skip, (63,), gamma, beta, eps=1e-5)


class MatmulBiasGELU(nn.Module):
    def forward(self, a, b, bias):
        return F.gelu(a @ b + bias, approximate="tanh")


class SharedRMS(nn.Module):
    def forward(self, x, skip, gamma):
        residual = x + skip
        y = F.rms_norm(residual, (63,), gamma, eps=1e-5)
        return y, residual


DEFAULT = Path(__file__).resolve().parents[2] / "runs/operators/export"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
NORM = ((257, 63), (257, 63), (63,))
MODELS = {
    "residual_rms_norm": (ResidualRMS, NORM),
    "residual_layer_norm": (ResidualLayer, NORM + ((63,),)),
    "mm_bias_gelu_tanh": (MatmulBiasGELU, ((113, 63), (63, 119), (119,))),
    "shared_rms": (SharedRMS, NORM),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw(tensor):
    require(tensor.dtype in DTYPES.values(), "unexpected tensor dtype")
    require(torch.isfinite(tensor).all().item(), "non-finite fixture")
    return bytes(tensor.detach().cpu().contiguous().view(torch.uint8).flatten().tolist())


def outputs(value):
    return value if isinstance(value, tuple) else (value,)


def sample(name, dtype, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    values = []
    for i, shape in enumerate(MODELS[name][1]):
        x = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.375
        if name != "mm_bias_gelu_tanh" and i == 2:
            x += 1.
        values.append(x.to(DTYPES[dtype]))
    return tuple(values)


def specs():
    for i, name in enumerate(MODELS):
        for j, dtype in enumerate(DTYPES):
            # Separate capture and held-out generators. All 16 seeds are unique.
            key = 2*i+j
            yield name, dtype, 740100+key, 818700+key


def describe(ep, name):
    ep.validate()
    require(not ep.state_dict and not ep.range_constraints, "unexpected weights or dynamic dimensions")
    calls = [n for n in ep.graph.nodes if n.op=="call_function"]
    output, = [n for n in ep.graph.nodes if n.op=="output"]
    result = tuple(output.args[0])
    if name == "shared_rms":
        add, = [n for n in calls if n.target==torch.ops.aten.add.Tensor]
        norm, = [n for n in calls if n.target==torch.ops.aten.rms_norm.default]
        require(result==(norm,add) and norm.args[0] is add and set(add.users)=={norm,output},
                "expected one shared Add feeding RMSNorm and the second result")
    else:
        require(len(result)==1, "unexpected return structure")
    return [str(n.target) for n in calls], [n.name for n in result]


def dump_tensors(folder, prefix, tensors):
    desc = []
    for i,t in enumerate(tensors):
        filename = f"{prefix}{i}.bin"
        blob = raw(t)
        (folder / filename).write_bytes(blob)
        desc.append(dict(file=filename, shape=list(t.shape), bytes=len(blob)))
    return desc


def create_case(root, name, dtype, trace_seed, seed):
    folder = root / f"{name}-{dtype}"
    folder.mkdir()
    module = MODELS[name][0]().eval()
    capture = sample(name, dtype, trace_seed)
    test = sample(name, dtype, seed)
    require(all(not torch.equal(a,b) for a,b in zip(capture,test)), "capture and test overlap")
    ep = torch.export.export(module, capture, strict=True)
    torch.export.save(ep, folder/"model.pt2")
    targets, results = describe(ep, name)
    with torch.no_grad():
        expected = outputs(module(*test))
    inputs = dump_tensors(folder, "input", test)
    refs = dump_tensors(folder, "expected", expected)
    files = {p.name:digest(p) for p in sorted(folder.iterdir())}
    return dict(name=name, dtype=dtype, path=folder.name, status="PASS",
                trace_seed=trace_seed, seed=seed, targets=targets, result_nodes=results,
                inputs=inputs, outputs=refs, files=files)


def tensor_from_disk(folder, spec, dtype):
    data = bytearray((folder/spec["file"]).read_bytes())
    require(len(data)==spec["bytes"], "fixture length")
    return torch.frombuffer(data, dtype=DTYPES[dtype]).reshape(spec["shape"])


def verify(root):
    report = json.loads((root/"summary.json").read_text())
    require(report["status"]=="PASS" and len(report["cases"])==len(MODELS)*len(DTYPES),
            "incomplete export set")
    for row, (name,dtype,trace_seed,seed) in zip(report["cases"],specs()):
        folder = root/f"{name}-{dtype}"
        require((row["path"],row["name"],row["dtype"],row["status"],row["trace_seed"],row["seed"]) ==
                (folder.name,name,dtype,"PASS",trace_seed,seed), "case identity")
        filenames = {"model.pt2"} | {f"input{i}.bin" for i in range(len(MODELS[name][1]))}
        filenames |= {"expected0.bin","expected1.bin"} if name=="shared_rms" else {"expected0.bin"}
        require(set(row["files"])==filenames, "unexpected artifact inventory")
        for filename in filenames:
            require(digest(folder/filename)==row["files"][filename], f"digest drift {folder/filename}")
        ep = torch.export.load(folder/"model.pt2")
        targets, results = describe(ep,name)
        require((targets,results)==(row["targets"],row["result_nodes"]), "graph drift")
        inputs = tuple(tensor_from_disk(folder,s,dtype) for s in row["inputs"])
        test = sample(name,dtype,seed)
        require(len(inputs)==len(test) and all(torch.equal(a,b) for a,b in zip(inputs,test)),
                "held-out input drift")
        with torch.no_grad():
            eager = outputs(MODELS[name][0]().eval()(*inputs))
            reloaded = outputs(ep.module()(*inputs))
        require(len(eager)==len(reloaded)==len(row["outputs"]), "output arity")
        for i,(a,b,spec) in enumerate(zip(eager,reloaded,row["outputs"])):
            disk = tensor_from_disk(folder,spec,dtype)
            require(a.shape==b.shape==disk.shape and a.dtype==b.dtype==disk.dtype and
                    raw(a)==raw(b)==raw(disk), f"{folder.name}: held-out output {i}")
        if name=="shared_rms":
            require(raw(reloaded[1])==raw(inputs[0]+inputs[1]), "second result must be x+skip")
    return report


def create(root):
    require(not root.exists(),"output directory exists; use --verify or choose a new path")
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".export-set-") as temp:
        staging = Path(temp)/"data"
        staging.mkdir()
        rows = [create_case(staging,*spec) for spec in specs()]
        report = dict(status="PASS", torch_version=str(torch.__version__), strict=True,
                      device="cpu", layout="row-major, little-endian, no padding or headers",
                      hash_algorithm="sha256", cases=rows)
        (staging/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        verify(staging)
        staging.rename(root)
    return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",nargs="?",type=Path,default=DEFAULT)
    cli.add_argument("--verify",action="store_true",help="Replay this locally generated set")
    args=cli.parse_args()
    require(sys.byteorder=="little","requires a little-endian host")
    torch.set_num_threads(1)
    root=args.output.resolve()
    report=verify(root) if args.verify else create(root)
    for row in report["cases"]:
        print(row["path"],row["targets"],row["result_nodes"])
    print(f"PASS {len(report['cases'])} reloaded exports, {root/'summary.json'}")


if __name__=="__main__":
    main()
