"""Generate deterministic synthetic inputs and validate C ABI outputs against PyTorch."""
import argparse
from pathlib import Path
import torch
from npu.isa import sha, write_json, require
from npu.kernels import standalone,generate,Plan
from npu.oracle import random_inputs,make_image,judge,reference,read_tensor
from npu.runtime import Device, DEFAULT_LIB
from .lower import candidates
ROOT=Path('runs/gemm-stream')
SHAPES={'square128':(128,128,128),'wide':(256,128,128),'square256':(256,256,256),
        'square512':(512,512,512),'square1024':(1024,1024,1024),
        'deep':(256,256,1024),'rect':(1024,512,512),
        'shallow':(512,512,64),'square384':(384,384,384),
        'multi6':(768,768,128),'skinny':(128,256,128),'short':(64,64,32)}
def cases():
    for name,shape in SHAPES.items():
        for dtype in ('fp16','bf16'):
            yield name,dtype,shape

def prepare(device,name,dt,shape,root=ROOT):
    tag=name+'-'+dt
    directory=root/tag
    directory.mkdir(exist_ok=True,parents=True)
    m,n,k=shape
    task=standalone('mm',[(m,k),(k,n)])
    plans=candidates(task,dt)
    source='synthetic'
    seed=8913 if dt=='bf16' else 2026
    tensors=random_inputs(task,dt,seed)
    image=make_image(task,tensors,dt)
    programs=generate(task,Plan(4,4,2,'row',True,4))
    golden=device.launch(programs,image.copy(),dt)
    proof=judge(read_tensor(golden,task.output,dt),reference(task,tensors))
    require(golden[:task.output.base*512]==image[:task.output.base*512],'input modified')
    (directory/'input.bin').write_bytes(image)
    (directory/'golden.bin').write_bytes(golden)
    write_json(directory/'case.json',dict(name=name,shape=shape,dtype=dt,source=source,
        input_sha256=sha(directory/'input.bin'),golden_sha256=sha(directory/'golden.bin'),
        seed=seed,torch=proof,lib_sha256=sha(DEFAULT_LIB),max_rom=max(map(len,programs)),
        plans=[p.stats() for p in plans]))
    print(tag,'golden OK',proof['max_abs'],flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT)
    output=parser.parse_args().out
    torch.set_num_threads(2)
    device=Device()
    for args in cases():
        prepare(device,*args,root=output)
