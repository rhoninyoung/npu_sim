"""Same-ROM TensorCore checks: independent timing, every FP32 result and Shared."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import struct
import subprocess

from ..isa import encode, require, sha, write_json
from ..runtime import BUILD, Device
from ..tensor import STAGES, MAC_PER_TILE, MMA_II
from ..sim.replay import TRACE, Profile, prepare, schedule
from . import check, correlate


def peak(dtype):
    """Different dense operands on every edge, then dependent reuse and drain."""
    rng = random.Random(161616)
    def element():
        # Exactly representable inputs. Fractional products and sums exercise FP32.
        x = rng.uniform(-2,2)
        return struct.pack('<e',x) if dtype=='fp16' else struct.pack('<f',x)[2:]
    image = b''.join(element() for _ in range(128*256)) + b'\xad\xde'*(128*256)
    programs = []
    for core in range(16):
        p = []
        for i in range(8):
            # Alternate near and far sides of the mesh. No barrier or forced issue.
            row = 2*i + core%4//2
            side = (core%2) ^ (i%2)
            block = 8*row + ((core//4 + 4*side) ^ (row%8))
            p.extend([encode("TDMA_LD",0,i,block),encode("WAIT",0),encode("LDS",i,i)])
        # Read the last LDS destination immediately. Both models must wait
        # for all eight operands before the first matrix can issue.
        for j in range(160):
            p.append(encode("MMA.Z",j%8,(j//8)%8,7-j%8))
        # Each reader must see the newest of twenty outstanding/recent writes.
        p.extend(encode("MMA",j,6,j) for j in range(8))
        p.extend([encode("LOOP",3,1),encode("MMA",7,7,1)])
        for j in reversed(range(8)):
            p.extend([encode("STS",j,8+j),encode("TDMA_ST",0,8+j,128+8*core+j),encode("WAIT",0)])
        # Check EXIT drains the final result, even with no following STS.
        p.extend([encode("MMA.Z",0,7,7),encode("EXIT")])
        programs.append(p)
    return programs,image,Device().launch(programs,bytearray(image),dtype)


def square():
    from ..bench import square128_inputs
    from ..oracle import make_image, pack_tensor
    task=check.standalone("mm",[(128,128)]*2)
    inputs,expected=square128_inputs()
    image=bytes(make_image(task,inputs,"fp16"))
    return (check.generate(task,check.Plan(4,2,2,"column",True,4)),image,
            image[:task.output.base*512]+pack_tensor(expected))


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def longest(ticks):
    run=best=0
    last=-2
    for tick in sorted(ticks):
        run=run+1 if tick==last+1 else 1
        best=max(best,run)
        last=tick
    return best


def check_matrix_timing(case, issued):
    """Also compare the analytical model inside the compute-only region.

    DMA/LSU timing is deliberately different. Align at the first MMA per
    core, and stop on the first STS. Include LOOP and same-slot recurrences.
    """
    profile=Profile()
    prepared,_=prepare(check.load_programs(case/'program'),profile)
    path=case/'analytical.csv'
    with path.open('w',newline='') as f, (case/'analytical-trace.csv').open('w',newline='') as ids:
        writer=csv.writer(f)
        writer.writerow(TRACE.split(','))
        identity=csv.writer(ids)
        identity.writerow(['core','seq','pc','word'])
        schedule(prepared,profile,{},writer,identity)
    origins={}
    done=set()
    modeled=rows(path)
    require(len(modeled)==len(issued),"analytical trace length")
    compared=0
    for a,r in zip(modeled,issued):
        require(all(a[k]==r[k] for k in ('core','seq','pc','word')),"analytical ROM mismatch")
        c=int(a['core'])
        if a['op']=='STS':
            done.add(c)
        if c in done or a['engine']!='VMAT':
            continue
        tick,edge=int(a['issue']),int(r['cycle'])
        offset=origins.setdefault(c,edge-tick)
        require(tick+offset==edge and int(a['end'])+offset==edge+STAGES,
                f"analytical matrix timing mismatch core={c} seq={a['seq']}")
        compared+=1
    require(compared==16*(160+8+3),"missing compute-only region")
    return compared


def validate(case, prediction, cores, is_peak):
    """No timing feedback to either P-Model. Compare in-order retirements by core."""
    key=lambda r:(int(r['core']),int(r['seq']))
    issued=sorted(rows(case/'issue.csv'),key=key)
    cmodel=case/'cmodel'
    ref=rows(cmodel/'trace.csv')
    require([{k:r[k] for k in ('core','seq','pc','word')} for r in issued]==
            [r for r in ref if int(r['core'])<cores],"C-Model instruction trace")
    require((case/'shared.bin').read_bytes()==(cmodel/'shared.bin').read_bytes(),"C-Model Shared")
    gold=rows(cmodel/'matrix.csv')
    predicted=sorted(rows(prediction/'matrix.csv'),key=key)
    observed=sorted(rows(case/'matrix.csv'),key=lambda r:(int(r['core']),int(r['cycle'])))
    require(len(gold)==len(predicted)==len(observed)>0,"retirement count")
    full=[set() for _ in range(cores)]
    retire=[[] for _ in range(cores)]
    for g,p,o in zip(gold,predicted,observed):
        require(key(g)==key(p) and g['acc']==p['acc'] and
                all(p[k]==o[k] for k in ('core','cycle','acc','stages')),f"retirement {key(g)}")
        require(g['fp32']==o['fp32'],f"FP32 mismatch core,seq={key(g)}")
        core,tick=int(o['core']),int(o['cycle'])
        retire[core].append(tick)
        if int(o['stages'],16)==(1<<STAGES)-1:
            full[core].add(tick)
    simultaneous=set.intersection(*full)
    shared_run=longest(simultaneous)
    aligned=0
    starts=[[] for _ in range(cores)]
    for r in issued:
        if int(r['word'],16)>>56 in (0x20,0x21):
            starts[int(r['core'])].append(int(r['cycle']))
    require(all([t+STAGES for t in src]==dest for src,dest in zip(starts,retire)),
            "nonconstant matrix latency")
    if is_peak:
        aligned=check_matrix_timing(case, issued)
        require(min(map(longest,starts))>=160 and min(map(longest,retire))>=160 and shared_run>=16,
                "missing simultaneous II=1 window")
        for src in starts:
            # Last Z of the burst, the last dependent MMA, then three loop iterations.
            require(src[167:171]==[src[159]+n*STAGES for n in range(1,5)],"same-slot recurrence")
    return dict(analytical_compute_only_writes=aligned,writebacks=len(gold),checked_fp32=len(gold)*256,
                consecutive_issues_per_core=list(map(longest,starts)),
                consecutive_results_per_core=list(map(longest,retire)),
                all_cores_full_consecutive_cycles=shared_run,
                all_cores_full_edges=sorted(simultaneous),
                matrix_sha256=sha(case/'matrix.csv'),reference_sha256=sha(cmodel/'matrix.csv'))


def archived(baseline,cores):
    """Reuse only the old ROM, inputs and golden data. Never replay old timing."""
    suite=json.loads((baseline/'correlation/summary.json').read_bytes())
    require(suite['status']=='PASS' and len({r['case'] for r in suite['rows']})==len(suite['rows'])==14,
            "expected a complete 14-case matrix baseline")
    for entry in suite['rows']:
        if entry['cores']!=cores:
            continue
        name=entry['case']
        src=(baseline/name).resolve()
        require(src.is_relative_to(baseline) and src==baseline/name,"invalid baseline path")
        hw=json.loads((src/'summary.json').read_bytes())
        require(hw['status']=='PASS' and hw['cores']==cores and hw['cycles']==entry['cycles'],
                "inconsistent baseline")
        correlate.check_identity(src,hw)
        yield (name,hw['dtype'],(check.load_programs(src/'program'),(src/'input.bin').read_bytes(),
                                  (src/'expected.bin').read_bytes()),hw)


def main(out,baseline=None):
    out.mkdir(parents=True)
    cases=[]
    for cores in (1,16):
        root=out/f'array{cores}'
        root.mkdir()
        binary=check.compile_top(root,cores,lint=(cores==1),compiled=(cores==16))
        if baseline:
            fixtures=list(archived(baseline,cores))
        else:
            fixtures=[(dtype,dtype,check.synthetic(dtype,cores),None) for dtype in ('fp16','bf16')]
            if cores==16:
                fixtures.append(('square128','fp16',square(),None))
        if cores==16:
            fixtures.extend(('peak-'+dt,dt,peak(dt),None) for dt in ('fp16','bf16'))
        def exercise(fixture):
            label,dtype,(programs,image,oracle),prior=fixture
            case=(out if prior else root)/label
            case.parent.mkdir(parents=True,exist_ok=True)
            hw=check.run(case,binary,cores,dtype,programs,image,oracle)
            subprocess.run([BUILD/'npu-sim',dtype,case/'program',case/'input.bin',
                            case/'cmodel','--matrix-trace'],check=True)
            prediction=case.with_name(case.name+'-prediction')
            model=correlate.one(case,prediction,cores)
            evidence=validate(case,prediction,cores,label.startswith('peak-'))
            if prior:
                require(all(hw[k]==prior[k] for k in ('program_sha256','input_sha256','shared_sha256','issued')),
                        "baseline drift")
                evidence['baseline_cycles']=prior['cycles']
            print(label,'full window',evidence['all_cores_full_consecutive_cycles'],flush=True)
            return dict(name=str(case.relative_to(out)),cores=cores,cycles=hw['cycles'],issued=model['issued'],
                        critical=correlate.account(case,hw['cycles']),
                        shared_sha256=hw['shared_sha256'],input_sha256=hw['input_sha256'],
                        program_sha256=hw['program_sha256'],**evidence)
        with ThreadPoolExecutor(max_workers=3) as pool:
            cases.extend(pool.map(exercise,fixtures))
    require(len(cases)==(16 if baseline else 7),"incomplete suite")
    sources=check.RTL+[check.HERE/'array_tb.sv',Path(__file__),check.HERE/'cycles.py',
                      check.HERE/'correlate.py',check.HERE/'check.py',check.NPU/'tensor.py',
                      check.NPU/'sim/replay.py',check.NPU/'spec/isa.json',
                      *sorted((check.NPU/'cmodel').glob('*.*'))]
    result=dict(status='PASS',scope='general ISA TensorCore + LSU + Mesh / Icarus (1 core), Verilator (16 cores), no physical timing',
                stages=STAGES,ii=MMA_II,peak_mac_per_core_cycle=MAC_PER_TILE//MMA_II,
                compared_issues=sum(r['issued'] for r in cases),
                compared_writebacks=sum(r['writebacks'] for r in cases),
                checked_fp32=sum(r['checked_fp32'] for r in cases),
                source_sha256={str(p.relative_to(check.NPU)):sha(p) for p in sources},cases=cases)
    write_json(out/'summary.json',result)
    print(out/'summary.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--baseline',type=Path,help='reuse 14 archived qualification ROMs plus both peak cases')
    args=parser.parse_args()
    main(args.output.resolve(),args.baseline.resolve() if args.baseline else None)
