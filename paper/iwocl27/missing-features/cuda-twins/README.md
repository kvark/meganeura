# What Vulkan does not expose: CUDA twins on the RTX 5070

November 30, 2026. GeForce RTX 5070 (sm_120, 48 SMs), driver 595.91, CUDA 13.1.
Evidence for the IWOCL talk's claim of which GPU features Vulkan lacks today.

## Repeated under driver 595.112 (December 9)

The same binary, `run.sh`, `run2.sh` and `run_form.sh` again after the driver
update, three fresh processes each; raw files in `results-595.112/`,
`results2-595.112/` and `results-form-595.112.jsonl`
(`python3 summarize.py results-595.112`). The paper's Table 4 uses this set.
The rest of this file describes the November 30 set under 595.91.

| | 1024³ | 1536³ | 3072×4096×4096 | 4096³ |
|---|---:|---:|---:|---:|
| Best ordinary-load kernel, 595.91 | 53.62 | 128.6 | 1718 | 2315 |
| Best kernel using the features, 595.91 | 49.58 | 114.0 | 1603 | 2168 |
| Difference | −7.5% | −11.4% | −6.7% | −6.3% |
| Best ordinary-load kernel, 595.112 | 53.20 | 123.7 | 1655 | 2240 |
| Best kernel using the features, 595.112 | 49.23 | 110.4 | 1550 | 2092 |
| Difference | −7.5% | −10.8% | −6.3% | −6.6% |
| cuBLAS, 595.91 → 595.112 | 40.83 → 38.42 | 122.6 → 114.4 | 1732 → 1663 | 2333 → 2218 |

- The main set runs up to 4% faster than in November and cuBLAS 4 to 7%
  faster. The equal-tile controls of `run2.sh` agree with November within 1%
  in every cell, so the shift in the main set is between sets of processes
  as much as between drivers.
- TMA against ordinary loads: 9.4 to 10.6% at 128×128 and 4.2 to 5.2% at
  128×256 (November: 9.1 to 10.0% and 4.5 to 5.8%). Warp specialization on
  top of TMA: 1.4 to 2.4% (November: 0.5 to 2.4%). `cp.async` against
  single-tile ordinary loads at 128×128: 0.4 to 1.4%.
- `ws192` produced wrong results in one of three processes at
  3072×4096×4096 again.
- `.shared::cta` against `.shared::cluster`: 2.5 to 7.5% faster for the three
  kernels without specialization, 0.2 to 0.5% slower for `ws`, as before.

## Method

`twins.cu` is one GEMM, C = A·Bᵀ with F16 operands (K contiguous), F32
accumulation and output, `mma.sync.m16n8k16` and `ldmatrix` throughout. Shared
tiles use the TMA 64-byte swizzle in every variant, so the arithmetic and the
shared-memory reads are identical. A variant changes only how data reaches
shared memory, how warps are organized, or whether registers move between
warpgroups. Each process first launches every variant once and compares its
output with cuBLAS, then times it: one-second warmup, then 30 samples of 30
back-to-back launches with CUDA events, median. A variant slower than 5 ms per
launch gets three single-launch samples instead. Each cell below is the median
of three fresh processes in alternating variant order.

| Variant | What reaches shared memory, and how | Vulkan today |
|---|---|---|
| `sync` | ordinary 128-bit loads into registers, then stores; one tile in flight, two shared stages | expressible |
| `sync-d2` | the same with two tiles in flight in registers | expressible |
| `cpasync` | `cp.async` (LDGSTS), three stages | not expressible |
| `tma`, `tma-s2` | TMA tensor loads completing on mbarriers, one issuing thread; three or two stages | not expressible |
| `ws`, `ws-realloc` | warp specialization: a producer warpgroup issues TMA, two consumer warpgroups compute, full/empty mbarriers; `-realloc` adds `setmaxnreg` (producer 40, consumers 232 registers) | not expressible |
| `tma-mc` | `tma` in a two-CTA cluster; each CTA loads half of the shared A tile and multicasts it to both | not expressible |
| `cublas` | `cublasGemmEx` reference | — |

Tiles are 128×128×32 on 256 threads unless the name says otherwise: `-256` is
128×256 (four stages for TMA and `cp.async`), `ws` is 128×256 on 384 threads with
four stages, and `-192` is 192×256 with three stages.

## Results (µs)

`run.sh`, `results/`, `python3 summarize.py results`:

| Variant | Registers | 1024³ | 1536³ | 3072×4096×4096 | 4096³ |
|---|---:|---:|---:|---:|---:|
| `sync` | 142 | 58.75 | 135.1 | 1901 | 2558 |
| `sync-d2` | 154 | 55.91 | 128.6 | 1803 | 2428 |
| `sync-d2-256` | 242 | 53.62 | 156.2 | 1718 | 2315 |
| `cpasync` | 128 | 58.15 | 133.1 | 1882 | 2513 |
| `tma` | 114 | 54.18 | 122.5 | 1750 | 2356 |
| `tma-s2` | 119 | 50.46 | 116.3 | 1634 | 2207 |
| `tma-256` | 186 | 51.03 | 149.2 | 1639 | 2180 |
| `tma-256-s2` | 184 | 51.28 | 150.2 | 1645 | 2190 |
| `ws` | 168 | 49.98 | 145.7 | 1603 | 2168 |
| `ws-realloc` | 40 / 232 | 49.58 | 146.5 | 1605 | 2168 |
| `tma-192` | 242 | — | 116.5 | 1767 | — |
| `ws192` | 168, 1000 B local | — | 347.3 | 5195 ⚠ | — |
| `ws192-realloc` | 40 / 232 | — | 114.0 | 1749 | — |
| `tma-mc` | 124 | 646,480 | 1,462,305 | — | — |
| `cublas` | — | 40.83 | 122.6 | 1732 | 2333 |

Processes agree within about 1%, except at 1536³ (up to 5% for `tma-s2`,
`tma-192` and `ws192-realloc`) and cuBLAS at 4096³ (2202–2345). A dash means the
tile does not divide the shape. Every output matches cuBLAS exactly except
⚠, discussed below. At 1536³, 128×256 tiles make 72 blocks for 48 SMs, which
explains the slower `-256` and `ws` kernels there. An earlier set of processes in
the same session ran about 3% faster across the board, cuBLAS included, so we
compare variants only within one set.

| Per shape, same processes | 1024³ | 1536³ | 3072×4096×4096 | 4096³ |
|---|---:|---:|---:|---:|
| Best ordinary-load kernel | 53.62 (`sync-d2-256`) | 128.6 (`sync-d2`) | 1718 (`sync-d2-256`) | 2315 (`sync-d2-256`) |
| Best kernel using the features | 49.58 (`ws-realloc`) | 114.0 (`ws192-realloc`) | 1603 (`ws`) | 2168 (`ws`) |
| Difference | −7.5% | −11.4% | −6.7% | −6.3% |

Equal-tile controls (`run2.sh`, `results2/`, `python3 summarize.py results2`),
a separate set of three processes per shape:

| Variant | Registers | 1024³ | 1536³ | 3072×4096×4096 | 4096³ |
|---|---:|---:|---:|---:|---:|
| `sync-256` (one tile in flight) | 225 | 56.10 | 165.8 | 1806 | 2441 |
| `sync-d2-256` (two tiles in flight) | 242 | 53.43 | 155.7 | 1681 | 2265 |
| `cpasync-256` | 199 | 56.29 | 164.9 | 1743 | 2370 |
| `tma-256` | 186 | 50.84 | 148.8 | 1605 | 2167 |
| `tma-256-s2` | 184 | 51.11 | 149.7 | 1607 | 2153 |
| `ws` | 168 | 49.79 | 145.2 | 1570 | 2131 |
| `sync` | 142 | 58.54 | 132.5 | 1851 | 2493 |
| `sync-d2` | 154 | 55.72 | 123.7 | 1768 | 2397 |
| `tma` | 114 | 54.01 | 120.9 | 1691 | 2285 |
| `tma-s2` | 119 | 50.29 | 111.4 | 1595 | 2158 |

### Asynchronous tensor copies (TMA)

At the same tile and with the best pipeline depth for each, TMA is 9–10% faster
than ordinary loads at 128×128 (`sync-d2` → `tma-s2`) and 4–6% faster at
128×256 (`sync-d2-256` → `tma-256`), in both sets of processes. Ordinary loads
need a second tile in registers to get that close: 242 registers per thread at
128×256 against 186 for TMA. `cp.async` gains only 1–2% over single-tile ordinary
loads.

### Warp specialization

On top of TMA at the same 128×256 tile, the specialized kernel is another
0.5–2.4% faster in the main set (1–2.4% in the controls). Its larger value is
what it enables: with register reallocation it runs a 192×256 tile that the
non-specialized kernel can only fit by using 242 registers per thread.

### Register reallocation (`setmaxnreg`)

At 128×256 the consumers fit in the 168 registers a 384-thread block allows, and
reallocation changes nothing. At 192×256 they do not. Without reallocation the
specialized kernel spills 1000 bytes per thread and takes three times as long
(347 against 114 µs at 1536³, 5195 against 1749 µs at 3072×4096×4096). With it,
the kernel spills 4 bytes and is on par with the fastest kernel at 1536³.

The spilling `ws192` also computes wrong results at 3072×4096×4096: in one of
the three timed processes, in 7 of 10 further processes, and in 11 to 17 of 20
repeated launches within one process. A failing launch has a few hundred to
1,800 wrong elements. In the one launch we mapped, they formed a 16-row band of
the accumulators of several warps in 3 of the 256 blocks, off by up to 5.7. It never failed at 1536³, and it did not fail
under `compute-sanitizer` (racecheck and memcheck report nothing, and all 20
launches were correct while instrumented). The kernels with the same barrier
protocol that do not spill (`ws`, `ws-realloc`, `ws192-realloc`) were correct
in every launch. We have not found the cause; its timing is reported only to
show the cost of spilling.

**A pitfall in CUDA itself.** TMA loads are usually written with a
`.shared::cluster` destination. For sm_120a, ptxas then guards every load with
a call into a driver routine (`CALL.ABS`), taken when the address belongs to
another CTA of the cluster. A kernel containing such a call has its
`setmaxnreg` dropped, reported only as an info message ("C7506 ... 'setmaxnreg'
ignored to maintain compatibility into 'extern' call"). `twins.cu` therefore uses
`.shared::cta`. The guard also costs time: in one session with alternating
processes (`run_form.sh`, `results-form.jsonl`), the `.shared::cta` form is 2–3%
faster for `tma`, 3–4% for `tma-256` and 6–7% for `tma-s2` at 1024³ and 4096³,
and unchanged for `ws`, where a single producer thread absorbs the check.

### Clusters and multicast

Cluster launch and distributed shared memory work on the RTX 5070: a CTA reads
its partner's shared memory, and occupancy allows clusters of up to eight. TMA
multicast compiles to a call into a driver routine instead of the
`UTMALDG.MULTICAST` that Hopper gets, and ptxas warns that it is expected to be
slow. It computes correctly but takes 646 ms per 1024³ GEMM, against 54 µs for
plain TMA. ptxas rejects `wgmma` and `tcgen05`, which includes the two-SM MMA,
for sm_120a. On this GPU the operand broadcast that clusters offer cannot be
measured as a speedup.

## Scope

These are twins of one hand-written kernel family on one consumer GPU. They
measure each feature inside that family, which is not the best achievable
Vulkan or CUDA kernel: Meganeura's tuned Vulkan kernel takes about 47 µs at
1024³, faster than this family's ordinary-load twins, and cuBLAS is faster
still at that size. Datacenter GPUs depend on these features more. Hopper's
`wgmma` and Blackwell's `tcgen05` read operands straight from shared memory and
are normally fed by TMA. We could not time one.

## Reproducing

```sh
./build.sh          # CUDA in /usr/local/cuda-13.1, or set CUDA
./run.sh            # results/
./run2.sh           # results2/
./run_form.sh       # results-form.jsonl
python3 summarize.py results
```

`build.sh` passes `-gencode arch=compute_120a,code=sm_120a`; plain
`-arch=sm_120a` produced sm_120 PTX, without the architecture-specific features.
`./twins M N K variant...` prints one JSON line per variant.
