# An external benchmark, and what decides NVIDIA's load code

December 8, 2026. RTX 5070 (driver 595.112.07) and Arc B570 (Mesa 26.0.3).
One question started this: the Vulkanised 2025 talk on cooperative matrices
reports about 98 TFLOP/s on an RTX 4070, and nothing the paper measured on an
RTX 5070 came near it.

## The benchmark

[vk_cooperative_matrix_perf](https://github.com/jeffbolznv/vk_cooperative_matrix_perf)
at commit `6ed40b4` (August 10, 2026), built with g++ against the Vulkan
headers of Mesa 26.3 and run with the SPIR-V it ships. It has two kernels:
`shmem` stages operands through shared memory in the shader with 128-bit
loads and uses `VK_KHR_cooperative_matrix` only; `workgroup` uses the
workgroup-scope matrices and tensor-addressed loads of
`VK_NV_cooperative_matrix2`. It times 100 dispatches in one submission by wall
clock and counts 2·M·N·K operations per product, as the paper does.
`only-filter.patch` adds an environment variable that runs a single pipeline,
so that its machine code can be read from a private shader cache.

Best tile per kernel, median of three fresh processes, C operand off
(`--load-c=off`; 1000 dispatches at 1024³):

| RTX 5070 | 1024³ TFLOP/s | µs | 4096³ TFLOP/s | µs |
|---|---:|---:|---:|---:|
| `shmem`, F16 → F32 | 40.3 | 53.3 | 61.3 | 2244 |
| `workgroup`, F16 → F32 | 39.8 | 53.9 | 63.0 | 2181 |
| `shmem`, F16 → F16 | 66.4 | 32.3 | 96.4 | 1426 |
| `workgroup`, F16 → F16 | 65.7 | 32.7 | 107.2 | 1282 |

The talk's figures are reproduced with F16 accumulation. With F32
accumulation, which is what the paper times, the benchmark is level with
cuBLAS at 4096³ (2202–2345 µs in November; 2144 µs in the pass of the same
day in `../operator-recollection`, 2216 µs with an F32 result) and behind it
at 1024³ (37.6 µs).
The benchmark passes its correctness mode on both GPUs (214 cases on the
RTX 5070, 32 on the B570).

On the Arc B570 the `shmem` kernel reaches 1.9 TFLOP/s for F16 → F32 at 1024³
(1142 µs) and 5.6 for F16 → F16, in one process. Meganeura's kernel takes
about 110 µs there and oneDNN 44 µs. The cause was not investigated. A
4096³ run with 100 dispatches in one submission exceeded the xe driver's job
timeout and lost the device; the device recovered.

Machine code of the F32-accumulating pipelines (128×128 tile, K 16):

| Pipeline | Global loads | Staging | Multiply |
|---|---|---|---|
| `shmem` | `LDG.E.128` ×4 | `STS.128`, written by the shader | `HMMA.16816.F32` ×16 |
| `workgroup` | `LDG.E.128` ×16 | `STS.128`, emitted by the compiler | `HMMA.16816.F32` ×128 |

Neither contains an asynchronous copy.

## What decides the load code

The paper's Table 5 found 2-byte loads for every cooperative matrix shader of
ours, and 128-bit loads here. Two differences were candidates: the benchmark
declares its operand buffers as arrays of `uvec4`, and it compiles the matrix
dimensions in as specialization constants where our probe shaders read them
from push constants. `gemm.comp` is the November probe shader with both as
switches; `run.sh` builds, times and disassembles each variant with the
runner in `../missing-features/vulkan-sass`.

| 1024³, workgroup 128×128, K 32 | Global loads | µs |
|---|---|---:|
| tensor loads, run-time dimensions | 768 × 2-byte | 120.1 |
| same, `uvec4` buffers | 768 × 2-byte | 120.1 |
| tensor loads, constant dimensions | 32 × 128-bit, staged by the compiler | 56.6 |
| same, `uvec4` buffers | 32 × 128-bit, staged by the compiler | 56.6 |
| strided loads, run-time stride | 768 × 2-byte | 120.4 |
| strided, constant loop bound only | 768 × 2-byte | 123.1 |
| strided, constant stride only | 32 × 128-bit, staged by the compiler | 55.4 |
| strided, both constant | 32 × 128-bit, staged by the compiler | 51.8 |

The stride decides. The declared element type does nothing, and a constant
loop bound alone does nothing. Further cells, all with constant dimensions
unless noted:

| Shader | 1024³ µs | 4096³ µs |
|---|---:|---:|
| workgroup 128×64, K 32, strided | 41.4 | 2186 |
| workgroup 128×128, K 32, strided | 51.8 | 2115 |
| workgroup 128×128, K 16, tensor | 53.0 | 2155 |
| workgroup 128×128, K 32, tensor | 56.6 | 2402 |
| workgroup 128×128, K 32, tensor, run time | 120.1 | 5109 |
| workgroup 128×128, K 32, tensor, clamped | 62.0 (2-byte loads, staged) | – |
| subgroup 64×64, K 32, strided | 59.1 (run time: 74.9) | – |
| subgroup 16×16, K 16, strided | 128.9 (run time: 194.4) | – |

One process per cell. Every variant agrees with a double-precision reference
to 3·10⁻⁷ relative error on sampled outputs.

## Meganeura's own kernel on the same day

Main `444da34e` through the operator probe, two processes each: 47.2 µs at
1024³ (staged workgroup kernel), 315 µs at 2048³ (54.6 TFLOP/s) and 5040 µs
at 4096³. At 4096³ the tuner refuses all 36 candidates with `ScratchLimit`
and the direct kernel with 2-byte loads stays selected. Forced onto its
staged 128×64 tile the product takes 2508 µs (54.8 TFLOP/s). The tuner has no
constant-stride direct candidate on NVIDIA.

## What this changes in the paper

- The baseline stands: with F32 accumulation, a third-party Vulkan kernel is
  where cuBLAS is at 4096³ and where our kernels are at 1024³.
- "NVIDIA's compiler turns cooperative matrix loads into scalar loads" holds
  for run-time strides only. A constant stride is worth more than staging in
  the shader, and it is the same statement the Intel section makes about Mesa.
- A 15-line shader with constant dimensions and workgroup-scope matrices is
  within about 10% of cuBLAS at 1024³ and level with it at 4096³. Workgroup
  scope is an NVIDIA extension; at subgroup scope the constant stride gains a
  fifth and staging in the shader is still needed.
- Table 1's Vulkan column describes Meganeura before these findings.

## Files

- `benchmark.tsv`: every half-precision and bfloat16 tile of every benchmark
  run; `summ.py` prints the best tile per kernel from the raw logs.
- `load-variants.tsv`: time, error and instruction counts per variant.
- `ours.tsv`: the operator probe's results, including the forced tiles.
- `gemm.comp`, `run.sh`: the load experiment. `collect.py` wrote the tables.
- `only-filter.patch`: the single-pipeline filter for the benchmark.

The benchmark's source, the logs, the shader caches and the disassembly stay
on the development machine.
