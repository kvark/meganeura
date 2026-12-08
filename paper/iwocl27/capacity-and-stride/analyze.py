from pathlib import Path
import json, re, subprocess
import numpy as np
from statistics import median
from collections import defaultdict

def rows(i):
    return [json.loads(s) for s in Path(f'cuda/run-{i}.jsonl').read_text().splitlines()]

out={}
for key in sorted({r['shape'] for r in rows(0)}):
    sweep=[r for r in rows(0) if r['shape']==key]
    groups=defaultdict(list)
    for i in range(10,15):
        for r in rows(i):
            if r['shape']==key:
                groups[str(r['tile'])].append(r)
    assert len(groups)==6 and all(len(g)==5 for g in groups.values())
    defs=[]
    for high in (False,True):
        g=min((g for g in groups.values() if (g[0]['shared']>49152)==high), key=lambda g:median(r['us'] for r in g))
        r=g[0]
        (bm,bn),bk,stages,warps=r['tile']
        prefix=Path(f'cuda/{key}-{bm}-{bn}-{bk}-{stages}-{warps}')
        asm=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',prefix.with_suffix('.cubin')],text=True)
        prefix.with_suffix('.sass').write_text(asm)
        assert 'HMMA.16816.F32' in asm
        defs.append(dict(tile=r['tile'],shared_KiB=r['shared']/1024,blocks_per_sm=r['blocks_per_sm'],
                         active_warps_per_sm=r['blocks_per_sm']*warps,us=median(x['us'] for x in g),
                         repeats=[x['us'] for x in g]))
    out[key]=dict(winners=defs,runs=len(sweep),qualified=sum('us' in x for x in sweep),
                  above_cap=sum('us' in x and x['shared']>49152 for x in sweep))
print(json.dumps(out,indent=1))
Path('cuda/summary.json').write_text(json.dumps(out,indent=2))
ref=np.fromfile('sycl/ref.f64',np.float64)
sycl={}
for label in ('runtime','constant'):
    times=[]
    errors=[]
    asm=Path(f'sycl/{label}.asm').read_text()
    for rep in range(10,18):
        y=np.fromfile(f'sycl/{label}{rep}.f32',np.float32)
        errors.append(np.linalg.norm(y.astype(np.float64)-ref)/np.linalg.norm(ref))
        times.append(float(np.median(np.loadtxt(f'sycl/{label}{rep}.ns'))/1000))
        assert np.array_equal(y,np.fromfile('sycl/constant10.f32',np.float32))
    assert max(errors)<1e-5
    sycl[label]=dict(per_process_us=times,us=median(times),relative_rms=max(errors),
                     static_block2d=asm.count('load_block2d.ugm'),static_dpas=asm.count('dpas.8x8'))
print(sycl)
Path('sycl/summary.json').write_text(json.dumps(sycl,indent=2))
