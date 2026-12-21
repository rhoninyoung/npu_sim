"""Stress ring wraparound and the mesh responses with independent random tensors."""
import tempfile,json,subprocess
from pathlib import Path
import torch
from npu.experiments.gemm.lower import Schedule
from npu.kernels import standalone,generate,Plan
from npu.runtime import Device
from npu.oracle import random_inputs,make_image,read_tensor,reference,judge
from npu.isa import require,sha,write_json
from .run import OUT,REPORT
def main():
    torch.set_num_threads(2)
    device=Device()
    logs=[]
    with tempfile.TemporaryDirectory() as wd:
        w=Path(wd)
        for r,c in [(1,1),(1,2),(1,4),(2,1),(2,2),(2,4),(4,1),(4,2),(4,4),(6,6)]:
            for variant,dt in enumerate(('fp16','bf16')):
                seed=212700+100*r+10*c+variant
                m,n=64*r*(1+variant),64*c*(2-variant)
                k=(128 if r==6 else max(16,4*r*c))+16*(1+variant*4)
                p=Schedule(m,n,k,dt,r,c)
                task=standalone('mm',[(m,k),(k,n)])
                inputs=random_inputs(task,dt,seed)
                image=make_image(task,inputs,dt)
                gold=device.launch(generate(task,Plan(4,4,2,'row',True,4)),image.copy(),dt)
                proof=judge(read_tensor(gold,task.output,dt),reference(task,inputs))
                (w/'in').write_bytes(image)
                command=f'{p.word()|(1<<56):016x}'
                res=json.loads(subprocess.check_output([OUT/'build-mapped/Vmapped',command,w/'in',
                                    w/'out',w/'trace',str(5+variant*2)]))
                require((w/'out').read_bytes()==gold and res['stalls']>0 and res['remote_read_cycles']>0,
                        f'differential {r}x{c} {dt}')
                logs.append(dict(shape=[m,n,k],panel=[r,c],dtype=dt,seed=seed,cmd=command,
                       proof=proof,sha256=sha(w/'out'),**res))
                print(r,c,dt,res['cycles'],flush=True)
    write_json(REPORT/'stress.json',logs)
if __name__=='__main__':main()
