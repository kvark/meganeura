# Mesa 26.3.1 on the Arc B570: Jay, BRW and the cooperative block-read patch

November 30, 2026. Arc B570 (Xe2), F16 operands, F32 accumulation and output.
The Nov 17 probe binary (Meganeura at PR #350's head) is used throughout, so the
26.0.3 numbers line up with the IWOCL abstract. GPU timestamps, one-second
warmup, 30 samples of 30 executions, median; each cell is the median of three
fresh processes in alternating order (min..max in `summarize.py` output).

Drivers, all built locally with the same options as the Nov 17 study (release,
assertions on) and loaded through `VK_DRIVER_FILES`; the installed driver is
unchanged:

- 26.0.3 BRW: the Nov 17 baseline build; 26.0.3 BRW + block2D: the Nov 17 patched build.
- 26.3.1 Jay: stock 26.3.1, whose default compiler on Xe2 is Jay.
- 26.3.1 BRW: stock 26.3.1 with `INTEL_DEBUG=no-jay`.
- 26.3.1 BRW + block2D: the three block-read commits cherry-picked onto 26.3.1
  without conflicts (worktree `/x/Code/mesa-26.3`, branch
  `perf/cmat-block-loads-26.3`). The patch is gated to BRW, so it does nothing
  under Jay.

## Times (µs)

| Product | Kernel | 26.0.3 BRW | 26.0.3 BRW + block2D | 26.3.1 BRW | 26.3.1 BRW + block2D | 26.3.1 Jay |
|---|---|---:|---:|---:|---:|---|
| 1024×1024×1024 | generic | 110.7 | 111.2 | 148.5 | 148.4 | rejected |
| | specialized | 95.7 | **83.1** | 126.6 | 110.2 | rejected |
| 512×576×1536 | generic | 50.3 | 50.3 | 66.7 | 66.9 | rejected |
| | specialized | 42.1 | 36.7 | 38.8 | **32.2** | rejected |
| 64×256×1024 | generic | 10.1 | 10.1 | 11.5 | 11.5 | rejected |
| | specialized | 10.1 | 8.9 | 6.7 | **5.7** | rejected |
| 1500×384×1536 | generic | 155.7 | 155.1 | 125.0 | 125.4 | rejected |
| | specialized | 156.4 | 156.4 | **121.6** | 122.0 | rejected |

Repeats agree within 1–2% (the 26.0.3 generic square spans 108.6–111.1).

- **The block-read patch still pays on 26.3.1:** 13% (square), 17% (512×576×1536)
  and 16% (64×256×1024) on specialized kernels. The Whisper product stages
  through shared memory and is unaffected, as before.
- **26.3.1 BRW is not uniformly better.** The specialized 64×256×1024 product
  drops from 10.1 to 6.7 µs and Whisper from 156 to 122 µs, but the square
  product regresses by about a third (95.7 → 126.6 µs specialized, 110.7 →
  148.5 generic), and the generic 512×576×1536 product by a third as well.
- **Jay rejects every F16 product.** See below.
- **No large register file on Xe2.** `intel_vrt_register_file_size` returns 128
  for anything before Xe3 in 26.3.1, and current upstream main gates the
  variable register file on `intel_has_vrt` (Xe3+). The large-GRF reports for
  Battlemage do not apply to this Vulkan path.

## Jay flushes F16 subnormals in cooperative products despite DenormPreserve

With Jay, Meganeura's F16 qualification fails: "F16 matrix products require
F16/F32 cooperative matrices that keep subnormal F16 operands; this device
flushes them". A standalone test (`denorm/`, host `cm2probe denorm`) multiplies
an 8×16 F16 matrix of 2^-20 (subnormal) by a 16×16 matrix of ones; every output
should be 2^-16. The device reports `shaderDenormPreserveFloat16 = true` and
`shaderDenormFlushToZeroFloat16 = false`.

| Driver | Cooperative product, no mode | Cooperative product, `DenormPreserve 16` | Plain F16 multiply, no mode | Plain F16 multiply, `DenormPreserve 16` |
|---|---|---|---|---|
| 26.0.3 BRW | 128 zero | 128/128 exact | 128 zero | 128/128 exact |
| 26.3.1 BRW | 128 zero | 128/128 exact | 128 zero | 128/128 exact |
| 26.3.1 Jay | 128 zero | **128 zero** | 128 zero | 128/128 exact |

Jay honours the execution mode for ordinary F16 arithmetic but not for
cooperative matrix products. With 26.3 as the shipped default, F16-storage
graphs lose their DPAS path on Xe2 (the qualification rejects the device). This
is a reproducible report for Mesa; per Mesa's AGENTS.md we do not file it
ourselves.

## The square-product regression and a fix

Machine code for the selected square kernel (listings in the study directory's `isa/`): both versions issue four
`dpas.8x8` per iteration. The A operand differs: 26.0.3 loads it with eight
32-bit messages per iteration (descriptor `0x64200500`, `d32`), 26.3.1 with
sixteen 16-bit messages (`0x64200B00`, `load.ugm.d16u32`), each followed by
scoreboard `sync.nop`s. B takes sixteen 16-bit messages in both.

Two bisects on the measured generic square time over `src/intel` and
`src/compiler` (`bisect-time.sh` with `LOW`/`HIGH` thresholds,
logs in the study directory's `bisect-time/`)
find two commits, with a faster stretch of main between them:

| Commit | Change | Generic square |
|---|---|---:|
| 26.0 branch point (87a8d19b513) | | 111 µs |
| 70e246d7bcd "brw: chop up unaligned access" (MR 40877) | caps each access at its proven alignment | 113.8 → 134.3 µs |
| later main (e.g. 79674eb4677, 22dbd57d9a3) | | 92–94 µs |
| 44fe5b1ce01 "intel/compiler/xe2-3: Lower misaligned LSC access to avoid slow hardware path" (MR 44832) | splits loads whose proven alignment is below their size, working around HSDES 15016519430 | 92.9 → 148.5 µs |

An earlier bisect on the instruction signature (`bisect.sh`, `bisect/`) also
lands on 70e246d7bcd. Its first attempt mis-skipped two commits because the
disassembler's hex case changed between versions; the predicate was fixed and
the range re-run.

Both commits are reasonable on their own; the loss comes from the
cooperative-matrix lowering. Its packed path loads one dword per pair of F16
elements through a pointer cast that declares no alignment, so the dword loads
carry the 2-byte alignment of one element and both workarounds split them. The
SPIR-V frontend also drops the `Aligned` memory operand of
`OpCooperativeMatrixLoadKHR` (`vtn_cmat.c`). The Vulkan spec already guarantees
more: VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986 requires Pointer and
Stride to be aligned to at least the lesser of 16 bytes and the natural
alignment of a row (row-major) or column (column-major).

The fix (`0001-brw-declare-cooperative-load-alignment.patch`, branch
`perf/cmat-align-26.3`; 18 lines in `brw_nir_lower_cooperative_matrix.c`)
casts the pointer with that alignment. A goes back to eight `d32` loads; with
the block-read patch the specialized kernel has eight `d32` A loads, two
`load_block2d` B loads and 177 instructions instead of 208.

| Product | Kernel | 26.0.3 + block2D | 26.3.1 | 26.3.1 + fix | 26.3.1 + block2D | 26.3.1 + block2D + fix |
|---|---|---:|---:|---:|---:|---:|
| 1024×1024×1024 | generic | 111.1 | 148.4 | 93.4 | 148.5 | **92.4** |
| | specialized | 83.2 | 126.7 | 100.3 | 110.2 | **82.9** |
| 512×576×1536 | generic | 49.7 | 66.8 | 40.7 | 67.1 | 40.7 |
| | specialized | 36.7 | 38.7 | 38.7 | 32.2 | **32.2** |
| 64×256×1024 | generic | 10.2 | 11.5 | 7.3 | 11.5 | 7.3 |
| | specialized | 8.9 | 6.7 | 6.7 | 5.7 | **5.7** |
| 1500×384×1536 | generic | 155.1 | 124.9 | 125.0 | 124.9 | 125.1 |
| | specialized | 156.4 | 121.6 | 121.6 | 121.6 | **121.6** |

(`results-align.jsonl`, `summarize.py results-align`; all 26.3.1 arms with
`INTEL_DEBUG=no-jay`.) The fix removes the 26.3.1 regression and makes every
generic kernel 16–28% faster than on 26.0.3. With both patches, each product is
as fast as or faster than its best 26.0.3 configuration. The specialized
kernels without block reads are unaffected or slower than generic ones (square
100.3 vs 93.4 µs), so the block-read patch and the alignment fix matter
together.

Correctness: every timing run's output is bit-identical to 26.0.3's for all
four products and both kernel forms. The Nov 17 float64 quality matrix
(`run_quality_align.py`, `quality-align/`: F16 and BF16; NN, AT, BT; full and
tail rows; with and without a fused addend; F32 and half outputs; generic and
specialized; both fixed drivers) gives 112 cases, all through
`CooperativeTyped`, with zero error-bound violations and worst relative RMS
6.9e-8.

A diagnostic revert of 70e246d7bcd alone on 26.3.1 (branch
`diag/revert-chop-unaligned-26.3`, `results-revert/`) changed nothing, because
44fe5b1ce01 splits the same loads again. It is kept only as a record.

## Files

This directory holds the sources and compact results of the study. Built
drivers, per-run output matrices, machine-code listings and bisect logs stay in
the original study directory and belong in the paper's archived artifact.

- Timings: `run.py` with `results.jsonl`, `run_align.py` with
  `results-align.jsonl`, `run_revert.py` with `results-revert.jsonl`. Each line
  is one fresh process: its median, its 30 samples and the dispatched kernel, or
  the error for the Jay runs. `python3 summarize.py [results|results-align|results-revert]`
  prints the tables above. The run scripts expect the probe binary and the
  driver builds at their original paths.
- Patches, all on Mesa 26.3.1 and all carrying `Generated-by: LLM`:
  `patches/alignment-only.patch` is the fix alone, and
  `patches/block2d-and-alignment/` is the block-read series followed by the fix.
  Nothing was posted upstream.
- Builds: `build.sh` (26.3.1 stock and block-read builds). The alignment-fix
  builds came from the same tree with the patches above applied.
- Jay: `denorm/` holds the two shaders; the host is `cm2probe denorm` in
  [`../missing-features/vulkan-sass`](../missing-features/vulkan-sass/README.md).
- Bisects: `bisect.sh` (instruction signature) and `bisect-time.sh` (measured
  time with `LOW`/`HIGH` thresholds).
- Quality: `run_quality_align.py` and `quality-validation.jsonl` (112 cases,
  one per line).
