# What NVIDIA's Vulkan compiler emits for cooperative matrix loads

November 30, 2026. GeForce RTX 5070 (sm_120), driver 595.91, `nvdisasm` from
CUDA 13.1.

The question is whether the Vulkan driver uses TMA, asynchronous copies or
register reallocation without the API exposing them, for example to implement
the tensor-addressed loads of `VK_NV_cooperative_matrix2`. It does not, in any
shader we tried.

## Repeated under driver 595.112 (December 9)

`run.sh 1024 1024 1024` three times and `llama.sh` once after the driver
update; files in `results-595.112/` in the layout of `results/`, with the
three timings per variant in `times.tsv`. The paper's Table 5 uses this set.
All eleven pipelines have the same register counts, shared memory sizes,
instruction counts and load forms as under 595.91, and none contains a TMA
operation, a bulk copy, `cp.async`, a transaction barrier or `setmaxnreg`.
Medians: 59.85, 120.13, 120.35, 113.87, 82.81, 79.22 and 74.60 µs in the
order of the table below, each within 1% of the November time.

## Method

`cm2probe` (this directory, Rust and `ash`) creates one compute pipeline with a
private NVIDIA shader cache (`__GL_SHADER_DISK_CACHE_PATH`), prints its
executable statistics and, in `run` mode, times the GEMM with GPU timestamps and
checks sampled outputs against an f64 reference. `sass.py` extracts the machine
code from the cache: entries hold zstd frames, and each code frame is aligned
on the first sm_120 `NOP` and disassembled raw with `nvdisasm -b SM120`. It
counts the instructions of interest: `UTMALDG`/`UTMASTG` and the other TMA
operations, `UBLKCP` (bulk copy), `LDGSTS` (`cp.async`), `SYNCS` (transaction
barriers), `USETMAXREG`, and ordinary loads and stores.

Two sets of shaders, F16 operands with F32 accumulation:

- `shaders/gemm.comp`, a 1024³ GEMM in seven variants (`run.sh 1024 1024
  1024`): workgroup and subgroup scope, tensor-addressed loads
  (`coopMatLoadTensorNV`) and ordinary strided loads, clamped and unclamped
  tensor layouts.
- llama.cpp's production `mul_mm_cm2.comp` at commit `779b413a`, compiled for
  F16 and created in four of its tile configurations (`llama.sh`; pipelines are
  created, not timed).

## Results

`results/<variant>/` holds `run.log` (statistics, time, error), `counts.txt`
(instructions of interest) and `loads.txt` (each load and store form).

| Shader | Registers | Shared memory | 1024³ time | Loads and stores |
|---|---:|---:|---:|---|
| workgroup 128×128, tensor, clamped | 128 | 18.5 KiB | 59.6 µs | `LDG.E.U16` → `STS` → `LDSM` |
| workgroup 128×128, tensor | 193 | 0 | 119.5 µs | `LDG.E.U16` |
| workgroup 128×128, strided | 252 | 0 | 119.8 µs | `LDG.E.U16` |
| workgroup 256×128, tensor | 255 | 27 KiB | 113.3 µs | `LDG.E.U16` |
| workgroup 64×128, tensor | 174 | 0 | 82.4 µs | `LDG.E.U16` |
| subgroup 64×64, tensor | 255 | 2.4 KiB | 78.7 µs | `LDG.E.U16` |
| subgroup 64×64, strided | 255 | 5.9 KiB | 74.2 µs | `LDG.E.U16` |
| llama.cpp large, aligned | 255 | 47 KiB | — | `LDG.E.128` → `STS.128` → `LDSM` |
| llama.cpp large, unaligned | 255 | 47 KiB | — | `LDG.E.128` → `STS.128` → `LDSM` |
| llama.cpp medium, aligned | 255 | 36 KiB | — | `LDG.E.128` → `STS.128` → `LDSM` |
| llama.cpp small, aligned | 255 | 18 KiB | — | `LDG.E.128` → `STS.128` → `LDSM` |

All outputs agree with the reference (worst sampled relative error 2.3e-7).
None of the eleven pipelines contains a TMA instruction, a bulk copy,
`LDGSTS`, a `SYNCS` barrier or `USETMAXREG`. Every product runs on
`HMMA.16816.F32`, the warp-level MMA that CUDA's `mma.sync` also compiles to.
Tensor-addressed loads become scalar 16-bit loads (`LDG.E.U16`). The only
variant of ours that stages through shared memory is the clamped one, and it is
twice as fast as the others. For comparison, Meganeura's tuned Vulkan kernel
takes about 47 µs on this product and cuBLAS about 37.5 µs.

## Reproducing

```sh
cargo build --release
GLSLANG=/path/to/glslangValidator ./run.sh 1024 1024 1024
GLSLANG=/path/to/glslangValidator ./llama.sh
```

`glslangValidator` needs `GL_NV_cooperative_matrix2` support; `sass.py`
needs Python 3.14 (`compression.zstd`) and `nvdisasm` on `PATH` (set `CUDA`).
`MEGANEURA_DEVICE_ID` selects the device by PCI device id (default 12036, the
RTX 5070). Outputs, including full disassembly, go to `out/`.

The probe also has `info` (cooperative matrix 2 properties and flexible
dimensions) and `denorm` (whether a cooperative F16 product keeps subnormal
operands, used for the Mesa 26.3 study on Intel).
