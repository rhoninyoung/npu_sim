"""Validate stored results without trusting summary percentages or compiler estimates."""
from pathlib import Path
import json, csv, math
from npu.isa import sha,write_json,require
from .run import REPORT, ROOT
from .lower import PEAK

def get(path):
    return json.loads(path.read_text())

def main():
    main=get(REPORT/'profile.json')
    ports=list(csv.DictReader((REPORT/'ports.csv').open()))
    require(PEAK==131072==main['peak'],'peak changed')
    checks=[]
    manifest={}
    aot=get(ROOT/'aot.json')['checked']
    for row in main['rows']:
        d=ROOT/row['case']
        m,n,k=(row[x] for x in 'mnk')
        exact=m*n*k*2//PEAK
        require(exact==row['ideal'] and m*n*k*2==exact*PEAK,'useful work')
        meta=get(d/'case.json')
        sha_out=sha(d/'golden.bin')
        require(sha_out==meta['golden_sha256'] and sha(d/'input.bin')==meta['input_sha256'],'input/golden')
        require(row['case'] in aot and (d/'command.bin').read_bytes()==(d/'aot/command.bin').read_bytes()
                ==int(row['command'],16).to_bytes(8,'little'),'AOT command')
        trials=get(d/'search.json')
        require(len(trials)==row['candidates'] and all(v['sha256']==sha_out and v['cycles']==v['predicted']
                for v in trials) and min(v['cycles'] for v in trials)==row['cycles'],'search mismatch')
        r=get(d/'rtl_full.json')
        require(r['cores']==16 and r['sha256']==sha_out and r['cycles']==row['cycles'],'primary RTL')
        trace=list(csv.DictReader((d/'trace.csv').open()))
        require(len(trace)==r['cycles']-1 and all(int(x['edge'])==i+2 for i,x in enumerate(trace)),
                'launch or trace length')
        require(sum(int(x['issue']) for x in trace)==exact and sum(int(x['retire']) for x in trace)==m*n//4096,
                'MMA and output tile coverage')
        require(sum(int(x['write']) for x in trace)*16==r['write_beats'] and
                sum(bin(int(x['rd_mask'])).count('1') for x in trace)==r['read_beats'],'traffic trace')
        require(sum(int(x['done']) for x in trace)==1 and trace[-1]['done']==trace[-1]['write']=='1','last commit')
        cases=get(d/'ports.json')
        for cfg,file in [('11','rtl_full.bin'),('24','ports24.bin'),('24fast','ports24fast.bin')]:
            c=cases[cfg]
            require(c['sha256']==sha_out==sha(d/file) and c['command']==row['command'],'wrong output')
            require(c['cycles']==sum(c[x] for x in ('launch','fill','scheduled','drain')),'lost cycles')
            require(c['ideal']==exact==c['issue'] and c['fmas']==m*n*k and
                    math.isclose(c['peak_pct'],100*exact/c['cycles'],abs_tol=0.000051),'work')
            require(c['pass90']==(100*exact>=90*c['cycles']) and c['pass95']==(100*exact>=95*c['cycles']),'gate')
            require(any(v['case']==d.name and int(v['read_B_per_cycle'])==c['read_B_per_cycle']
                and int(v['write_B_per_cycle'])==c['write_B_per_cycle'] and int(v['latency'])==c['latency']
                and int(v['cycles'])==c['cycles'] and v['sha256']==sha_out for v in ports),'CSV mismatch')
        require(cases['11']['cycles']==r['cycles'],'repeat')
        for v in get(d/'stress.json').values():
            require(v['sha256']==sha_out and v['stalls']>0,'hold behavior')
        if (d/'sv.json').is_file():
            sv=get(d/'sv.json')
            require(sv['cycles']==r['cycles']+sv['stalls'] and sha(d/'sv.bin')==sv['sha256'],'Icarus')
            if sv['fp_cores']==16: require(sv['sha256']==sha_out,'full SV')
        for f in list(d.glob('*.json'))+list(d.glob('*.bin'))+[d/'trace.csv',d/'aot/manifest.json',d/'aot/command.bin']:
            manifest[str(f)]=sha(f)
        checks.append(dict(case=d.name,shape=[m,n,k],cycles=[cases[q]['cycles'] for q in ('11','24','24fast')],
                      pct=[cases[q]['peak_pct'] for q in ('11','24','24fast')],
                      fast_frequency_floor_pct=round(100*cases['24fast']['cycles']/cases['24']['cycles'],4),
                      wider_frequency_floor_pct=round(100*cases['24']['cycles']/cases['11']['cycles'],4)))
    require(len(checks)==24 and len({v['case'] for v in checks})==24,'coverage')
    for f in [*Path('npu/experiments/gemm').glob('*.*'),Path('npu/float/mesh16_fp.sv'),ROOT/'reject.json',
              ROOT/'aot.json',REPORT/'profile.json',REPORT/'profile.csv',REPORT/'ports.csv']:
        manifest[str(f)]=sha(f)
    gates=[]
    for i,cfg in enumerate(('11','24','24fast')):
        passed={gate:sum(v['ideal']*100>=gate*c['cycles'][i] for c,v in zip(checks,main['rows']))
                for gate in (90,95)}
        gates.append(dict(config=cfg,pass90=passed[90],pass95=passed[95]))
    summary=dict(verification='RTL_SIMULATION',measurement='UNMEASURED',peak=PEAK,raw_port_runs=len(ports),
                 rtl_cases=len(checks),gates=gates,cases=checks)
    write_json(REPORT/'audit.json',summary)
    for path in (REPORT/'audit.json',Path('npu/experiments/gemm/README.md')):
        manifest[str(path)]=sha(path)
    write_json(REPORT/'sha256.json',manifest)
    print(len(manifest),'files',summary['gates'])
if __name__=='__main__':
    main()
