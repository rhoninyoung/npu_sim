"""End-to-end SystemVerilog run with distributed Shared address resolution."""
import json,subprocess,csv
from concurrent.futures import ThreadPoolExecutor
from npu.isa import sha,write_json,require
from .run import OUT,SRC,REPORT
exe=OUT/'build-mapped/Vmapped'
def one(d):
    p=json.loads((d/'pass.json').read_text())
    src=SRC/d.name
    meta=json.loads((src/'case.json').read_text())
    require(sha(src/'input.bin')==meta['input_sha256'],'input')
    r=json.loads(subprocess.check_output([exe,p['word'],src/'input.bin',d/'remote.bin',d/'remote.csv','0']))
    require(r['cycles']==p['cycles'] and r['remote_read_cycles']>0 and sha(d/'remote.csv')==sha(d/'full.csv'),'schedule mismatch')
    require(sha(d/'remote.bin')==sha(src/'golden.bin')==p['sha'],'remote data')
    result=dict(case=d.name,cmd=p['word'],ideal=p['ideal'],peak_pct=round(100*p['ideal']/p['cycles'],4),
           remote_reads=p['m']*p['n']//64,sha256=p['sha'],**r)
    print(d.name,p['cycles'],r['remote_read_cycles'],flush=True)
    write_json(d/'remote.json',result)
    return result
if __name__=='__main__':
    dirs=sorted(p.parent for p in OUT.glob('*/pass.json'))
    require(len(dirs)==24,'cases')
    with ThreadPoolExecutor(3) as pool: results=list(pool.map(one,dirs))
    for cmd in ('d614010001000100','d714010001000101','d714000001000100','d714080008000100','d718010001000100','d714080001001000'):
        require(subprocess.check_output([exe,cmd,'-','-','-','0'])==b'reject\n','expected reject')
    with (REPORT/'remote.csv').open('w',newline='') as f:
        tab=csv.DictWriter(f,fieldnames=results[0]);tab.writeheader();tab.writerows(results)
    print('PASS 24 cases, 6 negative checks')
