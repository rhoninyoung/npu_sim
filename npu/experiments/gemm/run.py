"""Replay every legal schedule, then gate each winner on complete 16-core RTL."""
import csv, json, subprocess, sys, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from npu.isa import sha,write_json,require
from npu.kernels import standalone
from .lower import PEAK, candidates
ROOT=Path('runs/gemm-stream')
REPORT=Path('reports/gemm-stream')
MODEL=ROOT/'build/Vm16_stream'
RTL=ROOT/'build/rtl11/Vm16_gemm'

def replay(d,p,dst,full=False,pause=0,cap=0,trace='-'):
    r=json.loads(subprocess.check_output([RTL if full else MODEL,p['command'],d/'input.bin',dst,
                                          str(pause),str(cap),trace]))
    require(not r.get('rejected'),'valid command rejected')
    require(r['cycles']==p['predicted']+r['stalls'] and r['issue']==p['ideal_compute'],'cycle/issue')
    require(r['fmas']==p['m']*p['n']*p['k'],'work')
    require((r['read_beats']*128,r['write_beats']*128)==(p['read_bytes'],p['write_bytes']),'traffic')
    require(dst.read_bytes()==(d/'golden.bin').read_bytes(),f'image mismatch {d} {p}')
    return dict(**r,sha256=sha(dst))

def test(d):
    meta=json.loads((d/'case.json').read_text())
    require(meta['input_sha256']==sha(d/'input.bin') and meta['golden_sha256']==sha(d/'golden.bin'),'image drift')
    m,n,k=meta['shape']
    task=standalone('mm',[(m,k),(k,n)])
    plans=[p.stats() for p in candidates(task,meta['dtype'])]
    require(plans==meta['plans'],'stale schedule')
    winner=plans[0]
    (d/'command.bin').write_bytes(int(winner['command'],16).to_bytes(8,'little'))
    full=replay(d,winner,d/'rtl_full.bin',True)
    write_json(d/'rtl_full.json',dict(**full,command=winner['command'],cores=16))
    trials=[]
    with tempfile.TemporaryDirectory() as scratch:
        dst=Path(scratch)/'out.bin'
        for i,p in enumerate(plans):
            r=replay(d,p,dst,trace=d/'trace.csv' if i==0 else '-')
            trials.append(dict(**p,**r))
            if i==0:
                require(all(r[key]==value for key,value in full.items()),'different RTL vs cosim')
        best=min(trials,key=lambda row:(row['cycles'],row['read_bytes'],row['command']))
        require(best['command']==winner['command'],'selection regret')
        extras={}
        if meta['name'] in ('square128','wide','square256','square384','square512','shallow','multi6'):
            for label,pause,cap in [('pause11',11,0),('serialized256',0,256)]:
                if cap and meta['name'] not in ('square128','wide','square512'): continue
                a=replay(d,winner,dst,pause=pause,cap=cap)
                b=replay(d,winner,dst,True,pause,cap)
                require(all(a[key]==v for key,v in b.items()),'stress divergence')
                extras[label]=b
        if meta['name']=='multi6':
            six=next(p for p in plans if p['rows']==6)
            extras['six_boundary']=replay(d,six,dst,True,13)
        write_json(d/'stress.json',extras)
    write_json(d/'search.json',trials)
    print(d.name,full['cycles'],round(100*winner['ideal_compute']/full['cycles'],3),len(plans),flush=True)

def reject():
    bad={'bad_op':0xd700004000400010,'reserved':0xd620004000400010,
         'zero':0xd600000000400010,'short_m':0xd600002000400030,
         'k_tail':0xd600004000400011,'n_tail':0xd600004000410010,
         'shape':0xd614008001000080,'invalid_six':0xd618018001800080,
         'six_short':0xd61e018001800070,'drain':0xd614010001000030,
         'slice_imbalance':0xd600200000400400,'too_large':0xd600ffc0ffc0fff0}
    for word in bad.values():
        for simulator in (MODEL,RTL):
            result=json.loads(subprocess.check_output([simulator,f'{word:016x}','-','-','0','0','-']))
            require(result=={'rejected':True},'descriptor accepted')
    for args in [('mm',[(128,127),(127,128)],'fp16'),('mm',[(32,48),(48,64)],'bf16'),
                 ('mm',[(64,64),(64,64)],'fp32'),('add',[(64,64),(64,64)],'fp16')]:
        try: candidates(standalone(args[0],args[1]),args[2])
        except ValueError: continue
        raise AssertionError('compiler failed to reject')
    write_json(ROOT/'reject.json',dict(compiler_rejects=4,rtl_and_model_rejects={k:f'{v:016x}' for k,v in bad.items()}))

def collect(dirs):
    rows=[]
    for d in dirs:
        meta=json.loads((d/'case.json').read_text())
        m,n,k=meta['shape']
        trials=json.loads((d/'search.json').read_text())
        p=trials[0]
        t=p['cycles']
        i=p['ideal_compute']
        # Three independent resources for the resident contract. Logical
        # bytes read A and B once. Actual traffic is separately reported.
        a,b,w=2*m*k,2*k*n,2*m*n
        roof=max(i,a/512,b/512,w/2048)
        mapped=max(i,a*p['wave_cols']/512,b*p['wave_rows']/512,w/2048)
        require(i<=roof<=mapped<=t,'impossible bound')
        row=dict(case=d.name,m=m,n=n,k=k,dtype=meta['dtype'],panel=f"{p['rows']}x{p['cols']}",
                 candidates=len(trials),ideal=i,logical_roof=roof,traffic_floor=mapped,cycles=t,
                 flop_cycle=round(2*m*n*k/t,3),peak_pct=round(i/t*100,4),roof_pct=round(100*roof/t,4),
                 pass90=100*i>=90*t,pass95=100*i>=95*t,launch=1,fill=p['fill'],inactive=p['scheduled']-i,
                 drain=p['drain'],read_B=p['read_bytes'],write_B=p['write_bytes'],full=p['full_pipeline_cycles'],
                 budget90=i*100//90,budget95=i*100//95,
                 exact=sha(d/'rtl_full.bin')==meta['golden_sha256'],command=p['command'])
        require(row['exact'] and row['launch']+row['fill']+i+row['inactive']+row['drain']==t,'reconciliation')
        rows.append(row)
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'profile.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    summary=dict(peak=PEAK,rtl_cases=len(rows),cosim_candidates=sum(r['candidates'] for r in rows),
                 pass90=sum(r['pass90'] for r in rows),pass95=sum(r['pass95'] for r in rows),rows=rows)
    write_json(REPORT/'profile.json',summary)
    print({k:v for k,v in summary.items() if k!='rows'})

if __name__=='__main__':
    reject()
    dirs=sorted(p.parent for p in ROOT.glob('*/case.json'))
    if '--collect' not in sys.argv:
        with ThreadPoolExecutor(3) as pool: list(pool.map(test,dirs))
    collect(dirs)
