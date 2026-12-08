import ctypes as c
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
import torch

rep = int(sys.argv[1])
root = Path(__file__).resolve().parent.parent
out = root/'reservation'/f'run-{rep}.jsonl'
if out.exists(): raise RuntimeError(out)
torch.cuda.init()
context_tensor=torch.empty(1,device="cuda")
torch.set_num_threads(3)
assert '5070' in torch.cuda.get_device_name()
drv = c.CDLL('libcuda.so.1')
def call(name,*args):
    rc = getattr(drv,name)(*args)
    if rc: raise RuntimeError(name,rc)
def query(name,*args):
    v=c.c_int()
    call(name,c.byref(v),*args)
    return v.value
cases=list(json.loads((root/'cuda/summary.json').read_text()).items())
random.Random(653+rep).shuffle(cases)
gen=torch.Generator().manual_seed(991+rep)
for shape,case in cases:
    m,k,n=map(int,shape.split('x'))
    low,high=case['winners']
    (bm,bn),bk,stages,warps=low['tile']
    path=root/'cuda'/f'{shape}-{bm}-{bn}-{bk}-{stages}-{warps}.cubin'
    mod,fn=c.c_void_p(),c.c_void_p()
    call('cuModuleLoad',c.byref(mod),str(path).encode())
    call('cuModuleGetFunction',c.byref(fn),mod,b'mm')
    static=query('cuFuncGetAttribute',1,fn)
    caps=[int(w['shared_KiB']*1024) for w in [low,high]]
    call('cuFuncSetAttribute',fn,8,max(caps)-static)
    call('cuFuncSetAttribute',fn,9,100) # same maximum shared-memory carveout preference
    if rep%2: caps.reverse()
    a = torch.randn((m,k),dtype=torch.float16,generator=gen)
    b = torch.randn((k,n),dtype=torch.float16,generator=gen)
    ref=a.double()@b.double()
    x,w=a.cuda(),b.cuda()
    y=torch.empty((m,n),device='cuda')
    args=[c.c_uint64(ptr) for ptr in (x.data_ptr(),w.data_ptr(),y.data_ptr(),0,0)]
    ptrs=(c.c_void_p*5)(*(c.addressof(arg) for arg in args))
    for total in caps:
        dynamic=total-static
        active=query('cuOccupancyMaxActiveBlocksPerMultiprocessor',fn,warps*32,c.c_size_t(dynamic))
        def op():
            call('cuLaunchKernel',fn,(m+bm-1)//bm,(n+bn-1)//bn,1,warps*32,1,1,
                 dynamic,c.c_void_p(torch.cuda.current_stream().cuda_stream),ptrs,None)
        y.fill_(float('nan'))
        op()
        error=((y.cpu().double()-ref).norm()/ref.norm()).item()
        assert error<1e-5
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(32): op()
        for _ in range(80): g.replay()
        samples=[]
        for _ in range(25):
            s,e=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            s.record(); g.replay(); e.record(); e.synchronize()
            samples.append(s.elapsed_time(e)*1000/32)
        row=dict(shape=shape,shared=total,blocks=active,us=statistics.median(samples),
                 samples=samples,relative_rms=error,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with out.open('a') as f: f.write(json.dumps(row)+'\n')
        del g
    call('cuModuleUnload',mod)
