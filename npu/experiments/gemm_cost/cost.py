"""First-principles service bounds and data-only switching proxies.
Run under NPU_PYTHON (Python >=3.10 for int.bit_count).
"""
import json,csv,itertools,math
from pathlib import Path
from .run import REPORT,OUT,SRC
from .. import asap7
from .order import make
from npu.isa import require,sha,write_json
def load(p):
    return json.loads(p.read_text())

def power(src,d,p):
    image=(src/'input.bin').read_bytes()
    golden=(src/'golden.bin').read_bytes()
    m,n,k=[p[x] for x in 'mnk']
    def flips(rb,r,c):
        last=[0]*8; delta=[0]*8
        for y in range(0,m//16,r*4):
            for x in range(0,n//16,c*4):
                for q in range(k//16):
                    for j in range(8):
                        for t in range(r if j<4 else c):
                            block=((y+t*4+j)*(k//16)+q if j<4 else m*k//256+q*(n//16)+x+t*4+j-4)
                            for a in range(512*block,512*(block+1),rb):
                                v=int.from_bytes(image[a:a+rb],'little')
                                delta[j]+=(v^last[j]).bit_count()
                                last[j]=v
        return sum(delta),sum(x*w for x,w in zip(delta,[4,4,4,4,7,6,5,4]))
    a7,h7=flips(128,p['r'],p['c'])
    require(a7==p['rtl']['read_port_bit_flips'],'switching replay')
    old=load(src/'case.json')['plans'][0]
    a6,h6=flips(256,old['rows'],old['cols'])
    last=[0]*16
    c6=0
    # D6 writes the full 512 B tile/core for WB=4. Near/far carry one/two hops.
    stream=Path('runs/gemm-stream')/d.name
    for name in ('input.bin','golden.bin'):
        require(sha(stream/name)==sha(src/name),'D6 and D7 fixtures differ')
    with (stream/'trace.csv').open() as f:
        wave=0
        for line in csv.DictReader(f):
            if line['retire']!='1':continue
            s=int(line['retire_slot']);r,c=old['rows'],old['cols']
            wy,wx=divmod(wave,old['wave_cols'])
            if r==c:
                q=math.isqrt(s);u=s-q*q
                i,j=(q,u) if u<=q else (u-q-1,q)
            else:i,j=divmod(s,c)
            for z in range(16):
                y,x=divmod(z,4)
                t=(wy*r*4+i*4+y)*(n//16)+wx*c*4+j*4+x
                addr=2*(m+n)*k+512*t
                v=int.from_bytes(golden[addr:addr+512],'little')
                c6+=(last[z]^v).bit_count()*(2 if x in (1,2) else 1)
                last[z]=v
            if s==r*c-1:wave+=1
    require(wave==old['wave_cols']*old['wave_rows'],'coverage')
    acc=2*(m*n//256)*(k//16-1)*1024
    hop=0
    for z in range(16):
        owner=(z+5)%16
        hop+=abs(z%4-owner%4)+abs(z//4-owner//4)
    return dict(case=d.name,old_input_transitions=a6,new_input_transitions=a7,
        old_input_bit_hops=h6,old_output_bit_hops=c6,new_input_bit_hops=h7,
        publication_reduction_pct=round(100*(1-h7/(h6+c6)),3),
        old_acc_rw_B=acc,new_acc_fifo_rw_B=acc if p['r']==6 else 0,
        old_outq_rw_B=4*m*n,new_outq_rw_B=0,remote_data_B_hops=hop*(2*m*n//16))

def bounds():
    # Aligned uniform r*c panels. At full rate iteration interval is bounded
    # below by distinct work, serial FP32 recurrence and busiest input slice.
    # No extra initial copies, operand compression or inter-panel caching.
    tests=[]
    for m in (256,384):
        k=m
        axes=[i for i in range(1,m//64+1) if m%(64*i)==0]
        for port,r,c in itertools.product((32,64,96,128,160,192,224,256),axes,axes):
            d=max(r*c,16,math.ceil(512*r/port),math.ceil(512*c/port))
            u=(m//(64*r))*(m//(64*c))*(k//16)
            total=(u-1)*d+r*c+16+12
            tests.append(dict(m=m,r=r,c=c,B_per_slice=port,D=d,cycles=total,
                pass90=100*m**3>=90*total*65536,feedback_slots=d-16))
    valid={m:[t for t in tests if t['m']==m and t['B_per_slice']==128 and t['pass90']] for m in (256,384)}
    require(not any(t['pass90'] for t in tests if t['m']==256 and t['B_per_slice']<128),'BW bound')
    require(len(valid[256])==len(valid[384])==1 and valid[384][0]['feedback_slots']==20,'geometry proof')
    with (REPORT/'bounds.csv').open('w',newline='') as f:
        tab=csv.DictWriter(f,fieldnames=tests[0]);tab.writeheader();tab.writerows(tests)
    return valid

def main():
    proof=bounds()
    for n in [4,6]:require(make(n,6) and all(make(n,a) is None for a in range(n,6)),'slot minimization')
    synth=load(REPORT/'synth.json')
    require(synth.get('technology')==asap7.provenance(), 'Regenerate ASAP7 synth.json with gemm_cost.ppa')
    areas=synth['cells']
    # Uniform standard-cell array proxy (per 8-bit lane). Exclude physically
    # unchanged panel-to-FMA alignment, FMA pipeline, and 32 MiB of SRAM.
    area=lambda depth,width:areas[f'rf{depth}']['area_lib_units']*width
    old=area(30,1024)+area(36,1024)+area(72,512)
    new=area(6,1024)+area(10,2048)+area(1,3072)
    ppa=dict(old_lane_proxy=old,new_lane_proxy=new,reduction_pct=round(100*(1-new/old),3),
        fma_delay_ratio=areas['fma4']['abc_delay_ps']/areas['fma1']['abc_delay_ps'],
        old_buffers_KiB=102,new_payload_KiB=26,new_with_readback_and_tail_KiB=29)
    power_rows=[]; cases=[]; hashes={}
    for meta in sorted(OUT.glob('*/pass.json')):
        d=meta.parent;src=SRC/d.name
        p=load(meta); z=load(d/'edge.json'); v=load(d/'remote.json')
        require(sha(src/'golden.bin')==p['sha']==v['sha256']==z['sha256'],'golden')
        for name in ('copy.bin','full.bin','remote.bin'):
            require(sha(d/name)==p['sha'],'mismatch')
        if p['stall']:
            require(sha(d/'stall.bin')==p['sha'] and p['stall']['stalls']>0,'stalls')
        require(sha(d/'remote.csv')==sha(d/'full.csv')==sha(d/'replay.csv'),'events')
        require(v['cycles']==p['cycles']==z['local'] and v['remote_reads']==p['m']*p['n']//64,'publication')
        power_rows.append(power(src,d,p))
        cases.append(dict(**z,remote_read_cycles=v['remote_read_cycles'],budget90=p['ideal']*10//9,
                          slack90=p['ideal']*10//9-p['cycles']))
        for f in d.rglob('*'):
            if f.is_file():hashes[str(f)]=sha(f)
    require(len(cases)==24,'missing test')
    with (REPORT/'activity.csv').open('w',newline='') as f:
        tab=csv.DictWriter(f,fieldnames=power_rows[0]);tab.writeheader();tab.writerows(power_rows)
    summary=dict(technology=synth['technology'],ppa=ppa,proof=proof,cases=cases,passed90=sum(x['local_90'] for x in cases),
        passed95=sum(100*x['ideal']>=95*x['local'] for x in cases),edge90=sum(x['edge_90'] for x in cases))
    write_json(REPORT/'audit.json',summary)
    for f in [*REPORT.glob('*.csv'),*REPORT.glob('*.json'),
              *Path('npu/experiments/gemm_cost').glob('*.*'),Path('npu/float/npu_fp.sv'),Path('npu/experiments/asap7.py'),
              Path('npu/fabric/npu_xy.sv'),Path('npu/fabric/npu_df.sv')]:
        if f.name=='hashes.json' or not f.is_file(): continue
        hashes[str(f)]=sha(f)
    write_json(REPORT/'hashes.json',hashes)
    print(ppa,len(cases),summary['passed90'],summary['passed95'],summary['edge90'])
if __name__=='__main__':main()
