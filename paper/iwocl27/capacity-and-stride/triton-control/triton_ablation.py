"""Controlled Torch-tensor/Triton GEMM, separate from the vendor-library baseline.

Hold source, tile, data and FP32 accumulation fixed. Vary pipeline depth,
Intel 2D-block-IO support and GRF mode; verify generated code before attributing
a timing change to an instruction. These are not cuBLAS/oneDNN runtime flags.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

p=argparse.ArgumentParser()
p.add_argument('--device',choices=['cuda','xpu'],required=True)
p.add_argument('--stages',type=int,default=3)
p.add_argument('--grf',default='default')
p.add_argument('--no-block2d',action='store_true')
p.add_argument('--no-matrix',action='store_true')
p.add_argument('--block-pointers',action='store_true')
p.add_argument('--out',required=True)
p.add_argument('--m',type=int,default=1024)
p.add_argument('--k',type=int,default=1024)
p.add_argument('--n',type=int,default=1024)
a=p.parse_args()
out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
os.environ['TRITON_CACHE_DIR']=str(out/'cache')
import torch
import triton
import triton.language as tl

if a.device=='xpu':
 from triton.backends.intel.driver import XPUDriver
 triton.runtime.driver.set_active(XPUDriver())
 from triton.backends.intel.compiler import XPUBackend
 orig=XPUBackend.annotate_module.__func__
 @classmethod
 def annotate(cls,opts,properties,options):
  props=dict(properties)
  if a.no_block2d:props['has_2d_block_io']=False
  if a.no_matrix:props['has_subgroup_matrix_multiply_accumulate']=False
  return orig(cls,opts,props,options)
 XPUBackend.annotate_module=annotate

@triton.jit
def mm(A,B,C,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BLOCK_POINTERS:tl.constexpr,
       BM:tl.constexpr=64,BN:tl.constexpr=64,BK:tl.constexpr=32):
 i=tl.program_id(0)*BM+tl.arange(0,BM)
 j=tl.program_id(1)*BN+tl.arange(0,BN)
 k=tl.arange(0,BK)
 if BLOCK_POINTERS:
  ap=tl.make_block_ptr(A,(M,K),(K,1),(tl.program_id(0)*BM,0),(BM,BK),(1,0))
  bp=tl.make_block_ptr(B,(K,N),(N,1),(0,tl.program_id(1)*BN),(BK,BN),(1,0))
 acc=tl.full((BM,BN),0,tl.float32)
 for t in range(tl.cdiv(K,BK)):
  kk=t*BK+k
  if BLOCK_POINTERS:
   x=tl.load(ap,boundary_check=(0,1),padding_option='zero')
   w=tl.load(bp,boundary_check=(0,1),padding_option='zero')
   ap=tl.advance(ap,(0,BK));bp=tl.advance(bp,(BK,0))
  else:
   x=tl.load(A+i[:,None]*K+kk[None,:],(i[:,None]<M)&(kk[None,:]<K),0)
   w=tl.load(B+kk[:,None]*N+j[None,:],(kk[:,None]<K)&(j[None,:]<N),0)
  acc+=tl.dot(x,w,input_precision='ieee')
 tl.store(C+i[:,None]*N+j[None,:],acc,(i[:,None]<M)&(j[None,:]<N))

torch.set_num_threads(1)
def fill(n,seed):
 i=torch.arange(n);return ((((i*31+seed*17)%251).float()-125.)*.004)
x=fill(a.m*a.k,7).reshape(a.m,a.k).to(a.device,torch.float16)
w=fill(a.k*a.n,1).reshape(a.k,a.n).to(a.device,torch.float16)
y=torch.empty((a.m,a.n),device=a.device,dtype=torch.float32)
mod=torch.cuda if a.device=='cuda' else torch.xpu
options=dict(num_warps=4,num_stages=a.stages)
if a.device=='xpu':options.update(grf_mode=a.grf,generate_native_code=True)
kernel=None
def op():
 global kernel
 kernel=mm[(triton.cdiv(a.m,64),triton.cdiv(a.n,64))](x,w,y,a.m,a.n,a.k,a.block_pointers,**options)
 return y
for _ in range(5):op()
mod.synchronize()
for name,data in kernel.asm.items():
 (out/f'kernel.{name}').write_bytes(data if isinstance(data,bytes) else str(data).encode())
ref=x.cpu().double()@w.cpu().double()
err=y.cpu().double()-ref
assert y.isfinite().all()
relative=(err.square().mean()/ref.square().mean()).sqrt().item()
assert relative<1e-4,relative
start=time.perf_counter()
while time.perf_counter()-start<1:
 op();mod.synchronize()
graph=torch.cuda.CUDAGraph() if a.device=='cuda' else torch.xpu.XPUGraph()
side=mod.Stream();side.wait_stream(mod.current_stream())
with mod.stream(side):
 for _ in range(3):op()
mod.current_stream().wait_stream(side)
with (torch.cuda.graph(graph) if a.device=='cuda' else torch.xpu.graph(graph)):
 for _ in range(30):op()
for _ in range(5):graph.replay()
mod.synchronize()
times=[]
for _ in range(30):
 b,e=mod.Event(enable_timing=True),mod.Event(enable_timing=True)
 b.record();graph.replay();e.record();e.synchronize()
 times.append(b.elapsed_time(e)/30)
result=dict(args=vars(a),torch=torch.__version__,triton=triton.__version__,gpu_ms=statistics.median(times),samples_ms=times,relative_rms=relative,metadata=repr(kernel.metadata))
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
