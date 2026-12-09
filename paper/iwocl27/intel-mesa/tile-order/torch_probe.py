"""Matched-input operator diagnostics; profiling/dumping runs are never timing runs."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import statistics
import time

import torch

p = argparse.ArgumentParser()
p.add_argument('--device', choices=['cuda', 'xpu'], required=True)
p.add_argument('--shape', default='square-1024')
p.add_argument('--dtype', choices=['f32', 'f16', 'bf16'], default='f32')
p.add_argument('--mode', choices=['baseline', 'tf32', 'no-reduced-reduction', 'fp16-accum', 'no-cudnn', 'deterministic', 'channels-last', 'no-mkldnn', 'f32-output'], default='baseline')
p.add_argument('--describe', action='store_true')
p.add_argument('--capture', action='store_true', help='CUDA profiler API range around a warmed call')
p.add_argument('--profile', action='store_true')
p.add_argument('--trace')
p.add_argument('--reuse-output', action='store_true')
a = p.parse_args()
shapes = {
    'square-1024': ('gemm', (1024, 1024, 1024)),
    'square-2048': ('gemm', (2048, 2048, 2048)),
    'square-4096': ('gemm', (4096, 4096, 4096)),
    'llm-ff-up': ('gemm', (512, 576, 1536)),
    'unet-ff-up': ('gemm', (64, 256, 1024)),
    'whisper-ff-up': ('gemm', (1500, 384, 1536)),
    'unet-ff-down': ('gemm', (64, 1024, 256)),
    'unet-ctx-kv': ('gemm', (77, 768, 256)),
    'unet-3x3-64@32': ('conv', (64, 32, 32, 64, 3, 1, 1)),
    'resnet-3x3-64@56': ('conv', (64, 56, 56, 64, 3, 1, 1)),
    'resnet-3x3-512@7': ('conv', (512, 7, 7, 512, 3, 1, 1)),
    'resnet-stem-7x7': ('conv', (3, 224, 224, 64, 7, 2, 3)),
}
for _line in open(__import__('os').environ.get('EXTRA_SHAPES', '/dev/null')):
    _f = _line.split()
    if _f and _f[0] == 'gemm':
        shapes[_f[1]] = ('gemm', tuple(int(x) for x in _f[2:5]))
kind, dims = shapes[a.shape]
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = a.mode == 'tf32'
torch.backends.cudnn.allow_tf32 = a.mode == 'tf32'
if a.device == 'xpu':
    torch._C._set_onednn_allow_tf32(a.mode == 'tf32')
torch.backends.cudnn.benchmark = True
if a.mode == 'no-reduced-reduction':
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
if a.mode == 'fp16-accum':
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
if a.mode == 'no-cudnn':
    torch.backends.cudnn.enabled = False
if a.mode == 'no-mkldnn':
    torch.backends.mkldnn.enabled = False
if a.mode == 'deterministic':
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
mod = torch.cuda if a.device == 'cuda' else torch.xpu
dtype = {'f32': torch.float32, 'f16': torch.float16, 'bf16': torch.bfloat16}[a.dtype]

def fill(n, seed):
    i = torch.arange(n, dtype=torch.int64)
    return ((((i * 31 + seed * 17) % 251).float() - 125.0) * 0.004)

if kind == 'gemm':
    m, k, n = dims
    x = fill(m*k, 7).reshape(m, k).to(a.device, dtype)
    w = fill(k*n, 1).reshape(k, n).to(a.device, dtype)
    op = (lambda: torch.mm(x, w, out_dtype=torch.float32)) if a.mode == 'f32-output' else (lambda: x @ w)
    if a.reuse_output:
        output_dtype=torch.float32 if a.mode=='f32-output' else dtype
        output=torch.empty((m,n),device=a.device,dtype=output_dtype)
        op=(lambda: torch.mm(x,w,out_dtype=torch.float32,out=output)) if a.mode=='f32-output' else (lambda: torch.mm(x,w,out=output))
    oracle = (x.cpu().double() @ w.cpu().double()).float()
    flops = 2*m*k*n
else:
    ci, h, ww, co, k, s, pad = dims
    x = fill(ci*h*ww, 7).reshape(1, ci, h, ww).to(a.device, dtype)
    w = fill(co*ci*k*k, 1).reshape(co, ci, k, k).to(a.device, dtype)
    if a.mode == 'channels-last':
        x = x.contiguous(memory_format=torch.channels_last)
        w = w.contiguous(memory_format=torch.channels_last)
    op = lambda: torch.nn.functional.conv2d(x, w, stride=s, padding=pad)
    oracle = torch.nn.functional.conv2d(x.cpu().double(), w.cpu().double(), stride=s, padding=pad).float()
    oh, ow = (h+2*pad-k)//s+1, (ww+2*pad-k)//s+1
    flops = 2*co*oh*ow*ci*k*k

with torch.inference_mode():
    # Warm deterministic, device-resident tensors; conversions are outside timing.
    for _ in range(5):
        y = op()
    mod.synchronize()
    got = y.float().cpu()
    err = got - oracle
    result = dict(device=a.device, torch=torch.__version__, gpu=mod.get_device_name(),
                  shape=a.shape, dims=dims, kind=kind, dtype=a.dtype, mode=a.mode,
                  max_abs_error=err.abs().max().item(),
                  relative_rms=(err.double().square().mean().sqrt()/oracle.double().square().mean().sqrt()).item(),
                  finite=bool(got.isfinite().all()), reuse_output=a.reuse_output, env={k:v for k,v in os.environ.items() if k.startswith(('ONEDNN_', 'DNNL_', 'CUDNN_', 'CUBLAS_', 'NVIDIA_', 'IGC_', 'SYCL_'))})
    if not a.describe:
        start = time.perf_counter()
        while time.perf_counter()-start < 1.0:
            op()
            mod.synchronize()
        side = mod.Stream()
        side.wait_stream(mod.current_stream())
        with mod.stream(side):
            for _ in range(3): op()
        mod.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph() if a.device == 'cuda' else torch.xpu.XPUGraph()
        ctx = torch.cuda.graph(graph) if a.device == 'cuda' else torch.xpu.graph(graph)
        with ctx:
            outs = [op() for _ in range(30)]
        for _ in range(5): graph.replay()
        mod.synchronize()
        # Verify that capture does not change this operation's result.
        scale = max(got.abs().max().item(), 1e-20)
        result['capture_error'] = max((o.float()-y.float()).abs().max().item() for o in outs)
        assert result['capture_error'] <= 1e-5*scale, result
        times = []
        for _ in range(30):
            begin, end = mod.Event(enable_timing=True), mod.Event(enable_timing=True)
            begin.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end)/30)
        result.update(gpu_ms=statistics.median(times), samples_ms=times,
                      tflops=flops/statistics.median(times)/1e9)
    if a.profile:
        from torch.profiler import profile, ProfilerActivity
        activity = ProfilerActivity.CUDA if a.device == 'cuda' else ProfilerActivity.XPU
        with profile(activities=[ProfilerActivity.CPU, activity]) as prof:
            op()
            mod.synchronize()
        result['kernels'] = sorted({e.name for e in prof.events() if e.device_type.name in ('CUDA', 'XPU')})
        if a.trace: prof.export_chrome_trace(a.trace)
    if a.capture:
        assert a.device == 'cuda'
        torch.cuda.cudart().cudaProfilerStart()
        op()
        mod.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    print(json.dumps(result), flush=True)
