> Copied on December 8, 2026 from the unversioned study directory
> `/x/Code/inferena-results/iwocl-20261121`: sources, selections, summaries and
> per-process timings. Compiled kernels, disassembly listings, output matrices,
> the SYCL toolchain and the Hopper binaries (`hopper/h100-probe.tgz`) stay
> there, so `analyze.py` and `hopper/run.py` need those files restored or
> rebuilt before they run. The SYCL timings are in `sycl/timings/`.

# Repeated under NVIDIA driver 595.112, 9 December 2026

The CUDA sweep, the 4096³ control and the reservation experiment were run
again with the same scripts after the driver update; the paper's Table 3
uses this set. Files are in `cuda-595.112/`, `cuda-stress-595.112/` and
`reservation-595.112/`. Finalists were taken from the new screening pass by
the rule below (the three leaders on each side of 48 KiB), and a winner is
the finalist with the lowest median over the fresh processes; where two
medians are equal, which the quantized event timer makes possible, the lower
mean decides.

| M × K × N | ≤48 KiB, µs | KiB | >48 KiB, µs | KiB |
|---|---:|---:|---:|---:|
| 1024 × 1024 × 1024 | 35.80 | 12 | 42.49 | 72 |
| 512 × 576 × 1536 | 15.58 | 32 | 16.95 | 64 |
| 1500 × 384 × 1536 | 28.63 | 16 | 36.28 | 64 |
| 64 × 256 × 1024 | 2.04 | 18 | 3.06 | 64 |
| 4096 × 4096 × 4096 | 2208 | 40 | 2204 | 96 |

The five winners at or below 48 KiB are the tiles of November. Above it, the
winners of two products changed to a tile that was a finalist then as well,
at equal time, and the 4096³ winner changed to a 256×128 tile that was not;
that control remains a tie, with two of three processes favouring the larger
kernel.
Reservation, six fresh processes: 12 → 72 KiB 1.52× (November 1.55×),
16 → 64 KiB 1.36× (1.35×), 32 → 64 KiB 1.27× (32 → 96 KiB, 1.27×),
18 → 64 KiB 1.00×.

`triton-control/` holds the one-stage control quoted in Section 4.2 of the
paper: the 64×64×32 Triton kernel with three stages of `cp.async` against
one stage of ordinary loads, three fresh processes each in alternating
order. Under 595.112: 37.56 → 41.02 µs at 1024³ (+9.2%) and 29.08 → 31.39 µs
for 1500×384×1536 (+8.0%). `timings.tsv` also lists the November runs under
595.91 (37.49 → 40.81 and 29.08 → 31.28).

# IWOCL experiments, 21 November 2026

## RTX 5070 shared memory

CUDA driver 595.91.07, PyTorch 2.13.0+cu130, Triton 3.7.1. The opt-in per-block limit queried on the device was 101376 bytes. The Vulkan study reported 49152. Row-major dense GEMMs use F16 input buffers, F32 accumulation and F32 output with warm, reused buffers. This compares resource limits within one CUDA/Triton implementation. CUDA and Vulkan compilers may allocate different amounts of shared memory for a given source algorithm.

Each shape had 80 candidates from five M/N tiles, two K tiles, four buffering depths and two warp counts. Of these, 62 used at most 48 KiB, 16 used more than 48 KiB and two exceeded the device limit. Classification uses total static plus dynamic bytes. The GPU ran every admitted configuration, with a full float64 CPU reference for each input pair. PTX shows m16n8k16 F16-input/F32 accumulation throughout, and finalist disassembly confirms HMMA.16816.F32. A fresh input seed was used in each process.

The screening pass timed seven graph replays of 32 products per candidate after warmup. The three fastest candidates on each side were retimed in five fresh processes with randomized order and 15 replay samples each. Each table entry is the best of these candidates by its median of process medians. Columns compare disjoint resource ranges. The best under the full CUDA allowance is the faster of those two columns.

| M × K × N | ≤48 KiB, µs | KiB | >48 KiB, µs | KiB |
|---|---:|---:|---:|---:|
| 1024 × 1024 × 1024 | 36.15 | 12 | 42.45 | 72 |
| 512 × 576 × 1536 | 15.61 | 32 | 16.95 | 96 |
| 1500 × 384 × 1536 | 28.66 | 16 | 36.25 | 64 |
| 64 × 256 × 1024 | 2.04 | 18 | 3.13 | 64 |

For these shapes, all four winners already fit. Their theoretical occupancy, in resident blocks per SM, was 7, 3, 5 and 5 respectively. All four higher-memory finalists listed here allow only one block per SM. Occupancy is one possible contributor. Tile shape, register pressure, instruction scheduling and buffering also vary. The conclusion concerns this finite kernel family and these shapes. cuda/summary.json contains tile dimensions, stages, warp counts and per-process results. cuda/run-0.jsonl contains the complete screening pass, cuda/run-10 through run-14 the confirmation measurements. The earlier run-1 through run-5 only retested the absolute winners.

### Larger square control

The 4096³ control adds four larger M/N tiles, screening 144 configurations. Of these, 86 qualified at or below the Vulkan limit and 40 above it. The three leading tiles in each range were retimed in three further fresh processes. The best low-memory tile used 40 KiB and took 2.150 ms. The best high-memory tile used 96 KiB and took 2.169 ms. One paired process slightly favors the high-memory kernel, so the measurements support a near tie at this shape. The best overall median still fits below 48 KiB. The three-process repeat values are in cuda-stress/summary.json.

## Intel B570 joint_matrix_load

SYCL compiler Intel LLVM v7.2.0, Level Zero adapter V2, driver 1.14.37020. To run this standalone toolchain on Ubuntu 26.04 we added libm.so.6 as a needed dependency to its private libumf, which otherwise failed in the ELF loader. The system and Intel driver libraries were unchanged.

stride.cpp computes a row-major 1024³ F16/F32 GEMM. Each subgroup of 16 computes one 8 × 16 result tile, in K steps of 16. The only kernel change is whether B’s cooperative load receives the literal 1024 or an integer kernel argument equal to 1024. The base offsets and all other strides and dimensions are identical. The emitted device IR retains the extra argument only in the runtime variant. These small kernels isolate stride propagation and were not tuned as a SYCL counterpart to the Vulkan kernel.

The initial short warmup showed clock-start variation. The reported run (10–17) uses eight fresh processes with alternating order, 600 ms or more of warmup before each variant, then 80 command-event durations. Across process medians, runtime stride took 144.87 µs and literal 143.80 µs. All 16 outputs were bit-identical, relative RMS error 1.44e-7 against full CPU float64. The native binaries obtained from Level Zero show 128 static block2D loads and 64 DPAS instructions each, including the transformed B loads for both. A constant B stride was unnecessary for this SYCL compiler to issue block reads. See sycl/summary.json, stride.device.ll, runtime.asm and constant.asm.

## Hopper async matrix multiply

The two archived H100 cohort files contain 346 JSON and log files. Neither contains the machine-code or profiler capture required for a timing attribution. A matched offline compilation and a device runner are in hopper/. Timing the HMMA and HGMMA kernels on H100 and checking the Vulkan implementation there remain open. No server was provisioned. The same five-argument CUDA driver launch, occupancy query, 24 KiB shared-memory reservation, FP64 reference and graph timing were exercised successfully with two RTX 5070 smoke binaries. hopper/h100-probe.tgz contains the four Hopper binaries and runner.

## Reproduction notes

The CUDA sweep and bounded stress control are self-contained Python scripts in cuda/ and cuda-stress/ with their matching kernel.py. Screening uses sweep.py 0 and randomized, fresh-process repeats read selections from disk. For the four main shapes, finalists.json contains the three screening leaders in each disjoint resource range and repeat IDs 10–14 exercise those six. All raw event samples are retained. The selected kernels reuse fixed buffers. This study measures steady-state operator times and does not estimate per-model application speedups.

For SYCL, generate two 1024-square F16 matrices with numpy.random.default_rng(600).standard_normal, writing a.f16 then b.f16. The CPU reference is their float64 product. Build with the packaged clang++ -O2 -fsycl -fsycl-device-code-split=per_kernel stride.cpp -lze_loader. In the sycl directory select ONEAPI_DEVICE_SELECTOR=level_zero:gpu, put the toolchain lib directory on LD_LIBRARY_PATH and pass the repeat ID and 1024 to the executable. Encoded data and per-launch samples from the run are retained. The .asm listings use the system libiga64 Xe2 disassembler on the .text sections of the native modules. Runtime and literal kernargs were independently inspected in stride.device.ll.
