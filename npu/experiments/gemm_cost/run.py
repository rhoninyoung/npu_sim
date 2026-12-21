"""Recompile each original MM, preserve blocked values and all golden bytes."""
import json,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from npu.experiments.gemm.lower import candidates
from npu.kernels import standalone
from npu.isa import sha,write_json,require
OUT=Path('runs/gemm-distributed')
SRC=OUT/'inputs'
REPORT=Path('reports/gemm-distributed')
def plan(m,n,k,dt):
    t=standalone('mm',[(m,k),(k,n)])
    require(m*n<=1048576 and max(m,n)*k<=30720*256,'distributed Shared capacity')
    def cost(p):
        r,c=p.rows,p.cols
        d=max(16,r*c)
        g=m*n//(4096*r*c)
        f=(10 if r==1 else 12) if r==c else max(r,c)*4+6
        t=f+g*(k//16)*d-(d-r*c)+16
        return t,p.stats()['read_bytes'],p.word()
    p=min(candidates(t,dt),key=cost)
    cycles,_,word=cost(p)
    return dict(m=m,n=n,k=k,dtype=dt,cycles=cycles,ideal=m*n*k//65536,r=p.rows,c=p.cols,
                word=f'{word|(1<<56):016x}')
def test(path):
    d=OUT/path.name
    d.mkdir(exist_ok=True)
    meta=json.loads((path/'case.json').read_text())
    p=plan(*meta['shape'],meta['dtype'])
    (d/'command.bin').write_bytes(int(p['word'],16).to_bytes(8,'little'))
    require(sha(path/'input.bin')==meta['input_sha256'],'input drift')
    def run(pause):
        tag='stall' if pause else 'full'
        r=json.loads(subprocess.check_output([OUT/'build/Vlean',p['word'],path/'input.bin',
                   d/(tag+'.bin'),d/(tag+'.csv'),str(pause)]))
        require(sha(d/(tag+'.bin'))==meta['golden_sha256']==sha(path/'golden.bin'),'bad image '+path.name)
        require(r['cycles']-r['stalls']==p['cycles'] and r['issue']==p['ideal'],'bad schedule')
        return r
    res=run(0)
    stall=run(13) if meta['name'] in ('square384','wide','multi6','shallow','square128','short') else None
    write_json(d/'pass.json',dict(**p,rtl=res,stall=stall,sha=meta['golden_sha256'],source=str(path)))
    print(path.name,res['cycles'],100*p['ideal']/res['cycles'],flush=True)
if __name__=='__main__':
    dirs=sorted(f.parent for f in SRC.glob('*/case.json'))
    require(len(dirs)==24,'input set')
    with ThreadPoolExecutor(3) as pool: list(pool.map(test,dirs))
    for cmd in ('d614010001000100','d714010001000101','d714000001000100','d714080008000100','d718010001000100'):
        require(subprocess.check_output([OUT/'build/Vlean',cmd,'-','-','-','0'])==b'reject\n','bad reject')
    print("24 cases, 5 rejects")
