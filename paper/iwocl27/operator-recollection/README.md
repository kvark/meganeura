# One collection pass for the operator tables

Timings behind Tables 1, 6 and 7, the size paragraph that opens Section 5 and
Section 6 of the paper, collected on December 8, 2026 in one pass per GPU.

| | |
|---|---|
| Meganeura, "new" | `c6b236c0`, the head of pull request #445 (constant strides for workgroup loads). The binaries were built from `57def329`, which has the same tree and an earlier commit message. |
| Meganeura, "base" | main `444da34e`, the parent of that commit |
| RTX 5070 | NVIDIA driver 595.112.07, CUDA 13.1, PyTorch 2.13.0+cu130 for cuBLAS |
| Arc B570 | Ubuntu's Mesa 26.0.3-1ubuntu1, PyTorch 2.13.0+xpu for oneDNN |

`python3 summarize.py` prints every median the paper quotes from these files.

## Files

- `cells.tsv`: one row per process. `arm` is `new`, `base` or `lib`; `cell`
  is one of
  - `untuned`: the general cooperative kernel, no tuning (Table 1);
  - `tuned`: the kernel the tuner selects in 15 seconds. For 4096³ the
    tuner's scratch limit is raised to 1 GiB, because the race needs 193 MiB
    and the default is 64 MiB;
  - `direct`: the workgroup kernel forced onto the 128×64 tile with 32
    columns of K per stage, loading from storage. With `base` the stride is a
    run-time value, with `new` a constant;
  - `staged`: the same tile with operands staged in the shader. For the two
    products with 1500 and 64 rows the forced tile was not accepted and the
    general kernel ran, as the `kernel` column shows; the paper does not use
    those rows;
  - `cublas`, `cublas-f32out`: `torch.matmul` on F16 tensors, with an F16
    result and with `out_dtype=torch.float32`;
  - `onednn`: the same through PyTorch's XPU backend.
- `variants.tsv`: the load-variant shaders of Table 6, three processes each.
  The shader and its runner are [`../external-anchor`](../external-anchor)
  (`gemm.comp`, `run.sh`, here with `REP` set).
- `models.tsv`: four models compiled by the measured search with a 15-second
  budget, main against the change, five processes per side on the RTX 5070.
  Each side has its own shader cache; the first two processes fill it and are
  marked `measured = no`. `final_programs` lists, for each program the process
  ended on, how many dispatches use cooperative matrices, how many of those
  have half-precision operands, and their tiles. The harness is Inferena,
  which is outside this repository.
- `iwocl_probe.rs`: the operator probe, an example program for the engine.
  Copy it into `examples/` of a Meganeura checkout and build it with
  `cargo build --release --example iwocl_probe`.
- `torch_probe.py`: the library side. `extra-shapes.txt` names the products.
- `cell.sh`, `run5070.sh`, `runb570.sh`: one process, and the two passes.
  They are the scripts that ran, with the development machine's paths
  replaced by variables (`W`, `TORCH_CUDA_PYTHON`, `TORCH_XPU_PYTHON`) and
  the lines that announced the runs to other users of the machine removed.
  They have not been run again in this form.

## Procedure

Every cell is a fresh process. A pass visits the six products in order,
reverses the order for the second round and restores it for the third, and
runs all cells of a product back to back. Each process checks its output
against a double-precision product of the same inputs before timing. The
two GPUs share a power supply and were never loaded at the same time; no
other process held either GPU before or after a pass, and nothing else ran on
the CPU during one.

The Arc pass ran the tuned cell five times per product to see how stable the
selection is. At 1024³ all five selected the specialized kernel (92.8 to
94.8 µs). An earlier single process kept the generic kernel at 109 µs: its
baseline samples were bimodal and the race's noise margin covered the
difference.

## What the set shows beyond the paper's tables

- On the RTX 5070 this pass runs large products 3 to 4% slower than the
  processes of earlier in the day, the library included. Compare within the
  file.
- The tuner's selection at 1024³ on the RTX 5070 is 128×64 once (41.2 µs)
  and 32×64 twice (44.7 and 45.0 µs). It installs the first candidate within
  5% of the fastest.
- On the Arc B570 the tuned kernel is 2.2 times slower than oneDNN at 1024³,
  2.8 times at 2048³ and 5.7 times at 4096³. Its rate falls from 23 to
  9 TFLOP/s over that range while oneDNN stays at 51 to 54. The cause is not
  known.
