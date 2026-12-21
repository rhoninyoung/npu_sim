"""Isolate transfer width in RTL. Hold the image, opcode, tiling and clock count convention fixed."""
from .run import ROOT,REPORT
from npu.isa import require,write_json,sha
from pathlib import Path
import subprocess, csv, json
from concurrent.futures import ThreadPoolExecutor

def run_one(d):
    meta=json.loads((d/'case.json').read_text())
    p=meta['plans'][0]
    m,n,k=meta['shape']
    i=p['ideal_compute']
    cases={}
    for rb,wb,lat in [(2,4,4),(1,1,16),(2,4,16),(1,2,16),(1,4,16)]:
        # The intermediate port widths isolate the bottleneck on selected
        # shapes. The two end designs cover the complete matrix.
        cfg=f'{rb}{wb}'+('fast' if lat==4 else '')
        if cfg in ('12','14') and (meta['dtype']!='fp16' or meta['name'] in ('square1024','rect')):
            continue
        r,c=p['rows'],p['cols']
        fill=p['fill'] if rb==1 else 9 if r==c else max(r,c)*2+7
        drain=72//wb if r==6 else 4*r*c//wb+2
        stride=max(4*max(r,c)//rb,r*c,lat)
        scheduled=p['wave_rows']*p['wave_cols']*(k//16)*stride
        if lat==4:
            drain=drain-12 if r==6 else drain+lat-stride
        t=1+fill+scheduled+drain
        out=d/f'ports{cfg}.bin'
        model=ROOT/'build'/f'rtl{cfg}'/'Vnpu_gemm'
        counters=json.loads(subprocess.check_output([model,p['command'],d/'input.bin',out,'0','0','-']))
        require(counters['cycles']==t and counters['issue']==i and counters['stalls']==0,'cycles')
        require(counters['first_issue']==fill+2 and counters['fmas']==m*n*k,'launch/work')
        require(counters['read_beats']*128==p['read_bytes'] and counters['write_beats']*128==p['write_bytes'],'bytes')
        require(sha(out)==meta['golden_sha256'],'full RTL image mismatch')
        if cfg not in ('24','24fast'): out.unlink()
        logical=max(i,2*m*k/(512*rb),2*n*k/(512*rb),2*m*n/(2048*wb))
        require(i<=logical<=t,'peak')
        cases[cfg]=dict(case=d.name,m=m,n=n,k=k,dtype=meta['dtype'],command=p['command'],
                     peak=131072,latency=lat,read_B_per_cycle=1024*rb,write_B_per_cycle=2048*wb,
                     ideal=i,logical_roof=logical,launch=1,fill=fill,scheduled=scheduled,drain=drain,
                     **counters,flop_cycle=round(2*m*n*k/t,3),peak_pct=round(i/t*100,4),
                     roof_pct=round(100*logical/t,4),pass90=100*i>=90*t,pass95=100*i>=95*t,
                     sha256=meta['golden_sha256'])
    write_json(d/'ports.json',cases)
    print(d.name,{k:v['cycles'] for k,v in cases.items()},flush=True)
    return cases

if __name__=='__main__':
    dirs=sorted(p.parent for p in ROOT.glob('*/case.json'))
    with ThreadPoolExecutor(3) as pool:
        results=list(pool.map(run_one,dirs))
    with (REPORT/'ports.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=results[0]['11'])
        out.writeheader()
        out.writerows(r for tests in results for r in tests.values())
    for cfg in ('11','24','24fast'):
        tests=[t[cfg] for t in results]
        print(cfg,len(tests),sum(t['pass90'] for t in tests),sum(t['pass95'] for t in tests))
