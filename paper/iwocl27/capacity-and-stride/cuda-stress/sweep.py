import ctypes as ct
import itertools
import json
import os
import random
import statistics as st
import sys
from pathlib import Path
import torch
import triton
from kernel import mm

root = Path(__file__).resolve().parent
rep = int(sys.argv[1])
shapes = [(4096,4096,4096)]
lib = ct.CDLL("libcuda.so.1")
def query(name,*args):
    out = ct.c_int()
    code = getattr(lib,name)(ct.byref(out),*args)
    if code:
        raise RuntimeError((name,code))
    return out.value

torch.set_num_threads(3)
device = torch.cuda.get_device_properties(0)
max_shared = device.shared_memory_per_block_optin
rng = random.Random(2300+rep)
tiles = list(itertools.product([(32,64),(64,64),(64,128),(128,64),(128,128),(64,256),(256,64),(128,256),(256,128)], [32,64], [2,3,4,5], [4,8]))
out = root/f'run-{rep}.jsonl'
def emit(**row):
    with out.open('a') as f:
        f.write(json.dumps(row)+'\n')

selection = root/('finalists.json' if rep >= 10 else 'selection.json')
if rep:
    winners = json.loads(selection.read_text())
else:
    (root/'device.txt').write_text(f'{device}\n{torch.__version__=} {triton.__version__=} {max_shared=}\n')
rng.shuffle(shapes)
for shape in shapes:
    m,k,n = shape
    key = 'x'.join(map(str,shape))
    g = torch.Generator().manual_seed(rep + 42)
    a = torch.randn((m,k),generator=g,dtype=torch.float16)
    b = torch.randn((k,n),generator=g,dtype=torch.float16)
    ref = a.double() @ b.double()
    x,w = a.cuda(),b.cuda()
    y = torch.empty((m,n),device='cuda',dtype=torch.float32)
    choices = list(tiles) if rep == 0 else winners[key]
    rng.shuffle(choices)
    for tile in choices:
        (bm,bn),bk,stages,warps = tile
        grid = (triton.cdiv(m,bm),triton.cdiv(n,bn))
        def op():
            return mm[grid](x,w,y,m,n,k,False,bm,bn,bk,num_stages=stages,num_warps=warps)
        try:
            y.fill_(float('nan'))
            kernel = op()
        except triton.runtime.errors.OutOfResources as exc:
            emit(shape=key,tile=tile,error=str(exc))
            continue
        h=ct.c_void_p(kernel.function)
        shared = kernel.metadata.shared + query('cuFuncGetAttribute',1,h)
        blocks = query('cuOccupancyMaxActiveBlocksPerMultiprocessor',h,warps*32,ct.c_size_t(kernel.metadata.shared))
        ptx = kernel.asm['ptx']
        assert 'mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32' in ptx
        relative = ((y.cpu().double()-ref).norm()/ref.norm()).item()
        assert relative < 1e-5, (shape,tile,relative)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(32):
                op()
        for _ in range(10):
            graph.replay()
        events=[]
        for _ in range(15 if rep else 7):
            a0, a1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a0.record()
            graph.replay()
            a1.record()
            events.append((a0,a1))
        torch.cuda.synchronize()
        us=[a0.elapsed_time(a1)*1000/32 for a0,a1 in events]
        if rep:
            name = f'{key}-{bm}-{bn}-{bk}-{stages}-{warps}'
            (root/f'{name}.cubin').write_bytes(kernel.asm['cubin'])
        emit(shape=key,tile=tile,us=st.median(us),samples_us=us,shared=shared,
             blocks_per_sm=blocks,warps=warps,regs=kernel.n_regs,relative_rms=relative)
    print('finished',rep,key,flush=True)
if not rep:
    rows = [json.loads(s) for s in out.read_text().splitlines()]
    winners={}
    for key in sorted({r['shape'] for r in rows}):
        valid = [r for r in rows if r['shape']==key and 'us' in r]
        selected=[]
        for limit in (48*1024,max_shared):
            candidates = [r for r in valid if (r['shared']<=48*1024)==(limit==48*1024)]
            selected.extend(r['tile'] for r in sorted(candidates,key=lambda r:r['us'])[:3])
        winners[key]=selected
    selection.write_text(json.dumps(winners,indent=2))
