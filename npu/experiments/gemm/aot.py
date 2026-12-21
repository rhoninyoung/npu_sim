"""Opt-in native stream descriptor backend. Does not change mesh16.v0.2."""
import json
from pathlib import Path
import torch
from npu.frontend import capture
from npu.ir import place,tasks
from npu.isa import require,sha,write_json
from npu.oracle import DTYPES
from .lower import lower
from .run import ROOT

def compile_stream(exported_program,dest):
    graph,constants=capture(exported_program)
    require(not constants and len(graph['inputs'])==2 and len(graph['nodes'])==1,'one input pair and one MM')
    node=graph['nodes'][0]
    require(node['op']=='mm' and graph['outputs']==[node['name']],'one MM output')
    layout=place(graph)
    task,=tasks(graph,layout)
    schedule=lower(task,graph['dtype'])
    dest=Path(dest)
    dest.mkdir(exist_ok=True,parents=True)
    binary=dest/'command.bin'
    binary.write_bytes(schedule.word().to_bytes(8,'little'))
    write_json(dest/'manifest.json',dict(target='experimental.gemm.stream.d6',graph=graph,
        placement=layout,physical_layout='row-A-left.column-B-right.split-C',default_schedule=schedule.stats(),
        command_sha256=sha(binary),torch_version=str(torch.__version__)))
    return schedule

class MM(torch.nn.Module):
    def forward(self,a,b):
        return torch.mm(a,b)

if __name__=='__main__':
    passed=[]
    for f in sorted(ROOT.glob('*/case.json')):
        info=json.loads(f.read_text())
        m,n,k=info['shape']
        dt=DTYPES[info['dtype']]
        ep=torch.export.export(MM(),(torch.zeros((m,k),dtype=dt),torch.zeros((k,n),dtype=dt)))
        plan=compile_stream(ep,f.parent/'aot')
        require((f.parent/'command.bin').read_bytes()==(f.parent/'aot/command.bin').read_bytes(),'different binary')
        require(plan.stats()==info['plans'][0],'plan mismatch')
        passed.append(f.parent.name)
    write_json(ROOT/'aot.json',dict(checked=passed))
    print('torch.export verified',len(passed))
