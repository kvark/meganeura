> Copied on December 8, 2026 from the unversioned study directory
> `/x/Code/inferena-results/iwocl-20261121`: sources, selections, summaries and
> per-process timings. Compiled kernels, disassembly listings, output matrices,
> the SYCL toolchain and the Hopper binaries (`hopper/h100-probe.tgz`) stay
> there, so `analyze.py` and `hopper/run.py` need those files restored or
> rebuilt before they run. The SYCL timings are in `sycl/timings/`.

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
