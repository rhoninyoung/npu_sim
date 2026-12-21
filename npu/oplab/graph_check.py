"""Numerical regression for the graph schedule bank. No timing model calls."""

import argparse
import hashlib
from pathlib import Path

import torch

from ..isa import OPS, pack, require, write_json
from ..oracle import judge, read_tensor
from ..runtime import Device
from .graphs import cases


def _slice(image, b):
    return image[512*b.base:512*(b.base+b.size)]


def _key(launches):
    # Length-prefix each ROM so the hash is sensitive to core partitioning.
    result = hashlib.sha256()
    for programs in launches:
        require(len(programs)==16,"core count")
        for rom in programs:
            result.update(len(rom).to_bytes(4,"little"))
            result.update(pack(rom))
    return result.hexdigest()


def _witness(device, case, source, serial):
    # Deliberately bypass dtype boundaries; preserving them is part of the graph.
    programs, = case["variants"]["fused_scalar_dma"]
    changed = [[w for w in rom if w >> 56 != OPS["VROUND"][0]] for rom in programs]
    image = bytearray(source)
    device.launch(changed,image,case["dtype"])
    mutated = read_tensor(image,case["output"],case["dtype"])
    different = int((mutated.view(torch.int16) != serial.view(torch.int16)).sum().item())
    require(different>0,"VROUND negative control did not change output")
    return different


def check_case(device, case, seed):
    image, ref = case["sample"](seed)
    dtype, y = case["dtype"], case["output"]
    variants = case["variants"]
    require(next(iter(variants))=="serial" and len(variants)>=3,"variant coverage")
    seen = set()
    logs = []
    for name, launches in variants.items():
        fused = name!="serial"
        require(len(launches)==(1 if fused else len(case["steps"])),"launch count")
        key = _key(launches)
        require(key not in seen,"duplicate schedule")
        seen.add(key)
        actual = bytearray(image)
        for p in launches:
            device.launch(p,actual,dtype)
            for b in case["inputs"]:
                require(_slice(actual,b)==_slice(image,b),"input corruption")
        value = read_tensor(actual,y,dtype,check_padding=True)
        metrics = judge(value,ref)
        physical = _slice(actual,y)
        if fused:
            require(physical==baseline,"fusion changed bytes including padding or signed zero")
            for b in case["intermediates"]:
                require(_slice(actual,b)==_slice(image,b),"fused Shared scratch write")
        else:
            baseline = physical
            serial = value
            for b in case["intermediates"]:
                temp = read_tensor(actual,b,dtype,check_padding=True)
                require(torch.isfinite(temp).all().item(),"intermediate not written")
        logs.append(dict(name=name,launches=len(launches),rom_sha256=key,
                         output_sha256=hashlib.sha256(physical).hexdigest(),error=metrics))
    return dict(name=case["name"],dtype=dtype,shapes=case["shapes"],steps=case["steps"],
                seed=seed,input_sha256=hashlib.sha256(image).hexdigest(),variants=logs,
                dropped_vround_mismatches=_witness(device,case,image,serial))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--library",type=Path,help="Optional NPU shared library")
    args=cli.parse_args()
    torch.set_num_threads(1)
    device=Device(args.library.resolve()) if args.library else Device()
    rows=[check_case(device,c,s) for c in cases() for s in (2026,8913)]
    args.output.mkdir(exist_ok=True,parents=True)
    flat=[v for row in rows for v in row["variants"]]
    result=dict(status="PASS",exp_profile=device.exp_profile,scope="C-Model, synthetic graph fixtures",
                torch_version=str(torch.__version__),case_seeds=len(rows),trial_count=len(flat),
                launches=sum(x["launches"] for x in flat),negative_trials=len(rows),
                min_negative_code_differences=min(r["dropped_vround_mismatches"] for r in rows),
                max_absolute_error={dt:max(v["error"]["max_abs"] for r in rows
                                       if r["dtype"]==dt for v in r["variants"]) for dt in ("fp16","bf16")})
    write_json(args.output/"cases.json",rows)
    write_json(args.output/"summary.json",result)
    print(result)


if __name__=="__main__":
    main()
