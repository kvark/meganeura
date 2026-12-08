"""Time the precompiled square GEMMs. Use --smoke only on the RTX 5070."""
import argparse
import ctypes as c
import json
import random
import statistics
from pathlib import Path
import torch

args=argparse.ArgumentParser(__doc__)
args.add_argument('--smoke',action='store_true')
args.add_argument('--out',default='h100-timings.jsonl')
a=args.parse_args()
root=Path(__file__).resolve().parent
out=Path(a.out)
if out.exists(): raise SystemExit(f'Result already exists: {out}')
torch.cuda.init()
device=torch.cuda.get_device_properties(0)
arch=device.major*10+device.minor
assert (a.smoke and arch==120) or (not a.smoke and arch==90 and 'H100' in device.name),device
torch.set_num_threads(3)
drv=c.CDLL('libcuda.so.1')
def call(name,*args):
    rc=getattr(drv,name)(*args)
    if rc: raise RuntimeError(name,rc)
def int_query(name,*args):
    result=c.c_int()
    call(name,c.byref(result),*args)
    return result.value
gen=torch.Generator().manual_seed(493)
ah,bh=[torch.randn((1024,1024),dtype=torch.float16,generator=gen) for _ in range(2)]
ref=ah.double()@bh.double()
x,w=ah.cuda(),bh.cuda()
y=torch.empty((1024,1024),dtype=torch.float32,device='cuda')
params=[c.c_uint64(v) for v in (x.data_ptr(),w.data_ptr(),y.data_ptr(),0,0)]
pointers=(c.c_void_p*5)(*(c.addressof(v) for v in params))
conditions=sorted(root.glob('sm120-*/config.json' if a.smoke else 'warp*/config.json'))
assert len(conditions)==(2 if a.smoke else 4)
budget=24*1024
for rep in range(1 if a.smoke else 6):
    order=conditions.copy()
    random.Random(621+rep).shuffle(order)
    for path in order:
        meta=json.loads(path.read_text())
        assert meta['shared']<=budget
        module, fn=c.c_void_p(),c.c_void_p()
        call('cuModuleLoad',c.byref(module),str(path.parent/'kernel.cubin').encode())
        call('cuModuleGetFunction',c.byref(fn),module,b'mm')
        static=int_query('cuFuncGetAttribute',1,fn)
        dynamic=budget-static
        assert dynamic>=meta['shared']
        occupancy=int_query('cuOccupancyMaxActiveBlocksPerMultiprocessor',fn,128,c.c_size_t(dynamic))
        def launch():
            call('cuLaunchKernel',fn,16,16,1,128,1,1,dynamic,c.c_void_p(torch.cuda.current_stream().cuda_stream),pointers,None)
        y.fill_(float('nan'))
        launch()
        error=((y.cpu().double()-ref).norm()/ref.norm()).item()
        assert error<1e-5,error
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(32): launch()
        for _ in range(50): graph.replay()
        samples=[]
        for _ in range(30):
            b,e=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            b.record(); graph.replay(); e.record(); e.synchronize()
            samples.append(b.elapsed_time(e)*1000/32)
        row=dict(device=device.name,torch=torch.__version__,arch=arch,mode=meta['mode'],stages=meta['stages'],
                 repeat=rep,shared_bytes=budget,blocks_per_sm=occupancy,registers=int_query('cuFuncGetAttribute',4,fn),
                 relative_rms=error,us=statistics.median(samples),samples_us=samples)
        with out.open('a') as f: f.write(json.dumps(row)+'\n')
        del graph
        call('cuModuleUnload',module)
