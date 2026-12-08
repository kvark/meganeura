# IWOCL slide draft: what Vulkan does not expose

Text and numbers for two or three slides, now talk material for Sections 4.2
and 4.3 of the [paper](main.tex). GeForce RTX 5070, CUDA 13.1, driver
595.91; F16 operands, F32 accumulation; medians of three fresh processes.
Evidence and reproduction: [CUDA twins](missing-features/cuda-twins/README.md)
and [Vulkan disassembly](missing-features/vulkan-sass/README.md).

---

## Slide 1: Three features a Vulkan shader cannot reach

| Feature | CUDA on RTX 5070 | Vulkan |
|---|---|---|
| Asynchronous tensor copies (TMA) completing on transaction barriers | yes | no |
| Register reallocation between warpgroups (`setmaxnreg`) | yes | no |
| Thread-block clusters: shared memory across blocks, multicast loads, two-SM MMA | clusters yes; multicast emulated in software; two-SM MMA on datacenter parts only | no |

The driver does not use them behind the API either. NVIDIA's Vulkan compiler
turns `VK_NV_cooperative_matrix2` tensor loads into ordinary loads in all seven
GEMM variants we wrote and in llama.cpp's production `mul_mm_cm2`: `LDG`,
sometimes staged through `STS` and `LDSM`, then `HMMA`. No TMA, no `cp.async`,
no register reallocation.

Speaker note: the evidence is the driver's own cached machine code, read with
`nvdisasm`.

---

## Slide 2: What they are worth on this GPU

One CUDA GEMM with identical arithmetic and shared-memory layout; only the
feature changes.

| Change | 1024³ | 4096³ |
|---|---:|---:|
| Ordinary loads → TMA, 128×128 tile (best pipeline depth for each) | 55.9 → 50.5 µs | 2428 → 2207 µs |
| Ordinary loads → TMA, 128×256 tile | 53.6 → 51.0 µs | 2315 → 2180 µs |
| TMA → warp-specialized TMA, 128×256 tile | 51.0 → 50.0 µs | 2180 → 2168 µs |
| Best ordinary-load kernel → best kernel using the features | −7.5% | −6.3% |

- TMA is worth 4–10% at the same tile, and it saves registers: to come that
  close, ordinary loads keep a second tile in flight at 242 registers per thread
  against 186.
- Warp specialization adds up to 2.4% at 128×256. Its larger role is enabling
  bigger tiles together with register reallocation.
- Without register reallocation, a 192×256 specialized kernel spills 1 KB per
  thread and runs three times slower. With it, the kernel matches the fastest
  one we have at 1536³.
- Cluster multicast is emulated in software on this GPU: 646 ms per 1024³ GEMM
  against 54 µs for plain TMA.
- Across four shapes, the best kernel using the features is 6–11% faster than
  the best ordinary-load kernel.

Speaker note: even in CUDA, these features depend on compiler details. The
usual `.shared::cluster` form of a TMA load makes ptxas for this GPU insert a
fallback call per load, and any such call silently disables `setmaxnreg`. We
found it in the disassembly; the `.shared::cta` form fixes both and is up to 7%
faster.

---

## Slide 3 (optional): Why it matters more on datacenter parts

On consumer Blackwell the features are worth 6–11% on large products in our
kernel family. Hopper's `wgmma` and datacenter Blackwell's `tcgen05` read
operands straight from shared memory and are normally fed by TMA, specialized
warps and clusters; ptxas rejects both for the RTX 5070. A portable API that
stops at `mma.sync`-style cooperative matrices leaves those paths out of reach.
We could not time a datacenter GPU, so this slide states the design dependency
rather than a measured gap.
