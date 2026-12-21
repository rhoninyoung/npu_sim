"""Opt-in D7 lowering. Bind an existing one-MM export to physical slices."""
import json,torch
from npu.frontend import capture
from npu.ir import place,tasks
from npu.kernels import standalone
from npu.oracle import DTYPES
from npu.isa import require,write_json,sha
from npu.experiments.gemm.aot import MM
from .run import plan,OUT,SRC,REPORT

def compile_shared(ep,dest):
    g,const=capture(ep)
    require(not const and len(g['inputs'])==2 and len(g['nodes'])==1,'two tensors and one mm')
    node=g['nodes'][0]
    require(node['op']=='mm' and g['outputs']==[node['name']],'one output')
    task,=tasks(g,place(g))
    (m,k),(other,n)=[x.shape for x in task.inputs]
    require(other==k and task==standalone('mm',[(m,k),(k,n)]),'A | B -> C')
    p=plan(m,n,k,g['dtype'])
    dest.mkdir(parents=True,exist_ok=True)
    dest.joinpath('word.bin').write_bytes(int(p['word'],16).to_bytes(8,'little'))
    write_json(dest/'abi.json',dict(target='experimental-d7',plan=p,graph=g,
           slice_bytes=4<<20,result_offset=3840<<10,result_subbank_bytes=128<<10,
           right_slice_to_column=[2,0,1,3],consumer_access='read-only after done, release before next start'))
    return p

def address(i,j,h,nt):
    """C tile (i,j), beat h, nt = N/16. Return a physical 128B word address."""
    return ((i%4+4*(j%4//2))<<15)|(15<<11)|((j%2)<<10)|(((i//4)*(nt//4)+j//4)*4+h)

if __name__=='__main__':
    ledger={}
    torch.set_num_threads(2)
    for f in sorted(OUT.glob('*/pass.json')):
        d=f.parent
        q=json.loads(f.read_text())
        m,n,k=(q[x] for x in ('m','n','k'))
        dt=DTYPES[q['dtype']]
        ep=torch.export.export(MM(),(torch.zeros((m,k),dtype=dt),torch.zeros((k,n),dtype=dt)))
        p=compile_shared(ep,d/'aot')
        require(sha(d/'command.bin')==sha(d/'aot/word.bin'),'command drift')
        # Independent physical mapping and logical unpack. Check all XY replies.
        seen=set()
        for i in range(m//16):
            for j in range(n//16):
                for h in range(4):
                    a=address(i,j,h,n//16)
                    require(0<=a<262144 and a not in seen and ((a>>11)&15)==15,'alias')
                    seen.add(a)
        require(len(seen)==m*n//64,'coverage')
        ledger[d.name]=dict(word=p['word'],beats=len(seen))
    require(len(ledger)==24,'AOT coverage')
    write_json(REPORT/'aot.json',ledger)
    print('AOT PASS',len(ledger))
