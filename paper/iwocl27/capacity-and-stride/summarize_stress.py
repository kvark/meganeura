from pathlib import Path
from statistics import median
import json, subprocess
from collections import defaultdict
root=Path('cuda-stress')
screen=[json.loads(l) for l in (root/'run-0.jsonl').read_text().splitlines()]
assert len(screen)==144
groups=defaultdict(list)
for i in range(1,4):
    for l in (root/f'run-{i}.jsonl').read_text().splitlines():
        row=json.loads(l)
        groups[str(row['tile'])].append(row)
assert len(groups)==6 and all(len(g)==3 for g in groups.values())
bests=[]
for hi in (False,True):
    g=min((g for g in groups.values() if (g[0]['shared']>49152)==hi),key=lambda g:median(x['us'] for x in g))
    r=g[0]
    (bm,bn),bk,stages,warps=r['tile']
    base=root/f'4096x4096x4096-{bm}-{bn}-{bk}-{stages}-{warps}'
    asm=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',base.with_suffix('.cubin')],text=True)
    assert 'HMMA.16816.F32' in asm
    base.with_suffix('.sass').write_text(asm)
    bests.append(dict(tile=r['tile'],shared_KiB=r['shared']/1024,blocks_per_sm=r['blocks_per_sm'],
                      us=median(x['us'] for x in g),repeats=[x['us'] for x in g]))
info=dict(screened=len(screen),within=sum('us' in x and x['shared']<=49152 for x in screen),
          above=sum('us' in x and x['shared']>49152 for x in screen),winners=bests)
(root/'summary.json').write_text(json.dumps(info,indent=2))
print(info)
