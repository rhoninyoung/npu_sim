"""Cross-check the SystemVerilog FP array on the same images as cosim."""
from pathlib import Path
import subprocess,sys,json
from concurrent.futures import ThreadPoolExecutor
from npu.isa import write_json,sha,require
from npu.kernels import standalone
from .lower import lower
SRC=Path('npu/experiments/gemm')
ROOT=Path('runs/gemm-stream')
JOBS={'square128-fp16':(16,0),'wide-bf16':(16,0),'wide-fp16':(16,0),
      'square384-fp16':(1,0),'shallow-bf16':(1,11),'short-bf16':(16,7)}
def run(name):
    ncore,period=JOBS[name]
    path=ROOT/name
    info=json.loads((path/'case.json').read_text())
    m,n,k=info['shape']
    plan=lower(standalone('mm',[(m,k),(k,n)]),info['dtype'])
    stats=plan.stats()
    data=(path/'input.bin').read_bytes()
    inp=path/'input.hex'
    inp.write_text(''.join(data[i:i+128][::-1].hex()+'\n' for i in range(0,len(data),128)))
    log=subprocess.check_output(['vvp',ROOT/f'build/tb{ncore}',f'+cmd={plan.word():x}',f'+beats={len(data)//128}',
                          f'+period={period}',f'+input={inp}',f'+output={path}/sv.hex'],text=True)
    (path/'sv.log').write_text(log)
    out=b''.join(bytes.fromhex(line)[::-1] for line in (path/'sv.hex').read_text().splitlines() if not line.startswith('//'))
    golden=(path/'golden.bin').read_bytes()
    base=(m+n)*k*2
    require(len(out)==len(golden) and out[:base]==golden[:base],'memory length or input changed')
    checked=0
    for tile in range(m*n//256):
        y,x=divmod(tile,n//16)
        a=base+tile*512
        if y%4*4+x%4<ncore:
            require(out[a:a+512]==golden[a:a+512],f'{name} wrong tile {tile}')
            checked+=512
    require(checked==2*m*n*ncore//16,'wrong coverage')
    counters={q.split('=')[0]:int(q.split('=')[1]) for q in log.splitlines()[0].split()}
    require(counters['cycles']==stats['predicted']+counters['stalls'] and counters['work']==stats['ideal_compute'],
            'RTL cycle mismatch')
    require(counters['read_beats']*128==stats['read_bytes'] and counters['write_beats']*128==stats['write_bytes'],'traffic')
    (path/'sv.bin').write_bytes(out)
    counters.update(checked_output_bytes=checked,fp_cores=ncore,full_image=(out==golden),period=period,
                    command=stats['command'],sha256=sha(path/'sv.bin'))
    write_json(path/'sv.json',counters)
    print(name,counters,flush=True)
if __name__=='__main__':
    for n in (1,16):
        subprocess.run(['iverilog','-g2012','-s','tb_gemm',f'-Ptb_gemm.ACTIVE={n}','-o',ROOT/f'build/tb{n}',
                'npu/float/mesh16_fp.sv',SRC/'m16_stream.sv',SRC/'m16_k16_pipe.sv',SRC/'tb_gemm.sv'],check=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run,sys.argv[1:] or list(JOBS)))
