# IWOCL 2027 paper

`main.tex` is the draft of a full research paper, *Which GPU Features Matter
for Portable Matrix Multiplication?*, in the ACM `sigconf` format. It builds to
11 pages; the track allows 8 to 12. Submission facts, the open items and their
order are in [submission.md](submission.md). [slides.md](slides.md) is talk
material for Sections 4.2 and 4.3.

Red `[TODO: …]` notes in the PDF mark numbers to re-collect and facts to
confirm. Nothing in the draft is a placeholder number: every figure comes from
a recorded run listed below.

## Build

```sh
./build.sh        # pdflatex, bibtex, pdflatex twice; prints the page count
```

The system TeX Live here lacks the ACM class. A user tree with `acmart` and
its fonts works: point `TEXMFHOME`, `TEXMFVAR` and `TEXMFCONFIG` at an empty
directory, run `tlmgr --usermode init-usertree`, and install `acmart` with the
packages it loads (`libertine`, `inconsolata`, `newtx`, `hyperxmp`, `totpages`,
`everyshi`, `xurl`, `multirow` and the usual `booktabs`, `microtype`,
`xcolor`). `hyperxmp` is not relocatable; unpack its `.sty` from the archive
into the tree by hand.

## Where each number comes from

| In the paper | Source | Collected | Software |
|---|---|---|---|
| Table 1, the starting gap | `instruction-gap-20261115` (outside the repository) | Nov 15–16 | Meganeura `e3215fa2`, PyTorch 2.13.0, NVIDIA 595.91, Mesa 26.0.3 |
| Table 3, capacity; the reservation experiment | [capacity-and-stride](capacity-and-stride/README.md) | Nov 21 | NVIDIA 595.91, PyTorch 2.13.0, Triton 3.7.1 |
| Three stages of `cp.async` against one stage, 37.5 → 40.8 µs | `instruction-gap-20261115` | Nov 15–16 | as Table 1 |
| Table 4, CUDA twins | [missing-features/cuda-twins](missing-features/cuda-twins/README.md) | Dec 1 | CUDA 13.1, NVIDIA 595.91 |
| Table 5, NVIDIA Vulkan machine code | [missing-features/vulkan-sass](missing-features/vulkan-sass/README.md) | Nov 30 | NVIDIA 595.91, llama.cpp `779b413a` |
| Table 6, the stride and the load code; the public benchmark | [external-anchor](external-anchor/README.md) | Dec 8 | NVIDIA 595.112, Mesa 26.0.3, benchmark `6ed40b4`, one process per cell |
| Table 7, staged vector loads | PR #351; raw files in `matrix-loads-20261116` (outside the repository) | Nov 17 | Meganeura `48f16e72` |
| Table 8 and Sections 5.2–5.4, Mesa | [intel-mesa](intel-mesa/README.md) | Nov 30 | probe at PR #350's head, Mesa 26.0.3 and 26.3.1 |
| Section 5.1, Triton on the Arc and oneDNN | `instruction-gap-20261115` | Nov 15–16 | PyTorch 2.13.0 XPU |
| Section 5.5, SYCL stride | [capacity-and-stride/sycl](capacity-and-stride/README.md) | Nov 21 | Intel LLVM v7.2.0, Level Zero 1.14.37020 |
| Section 6, models | `matrix-loads-20261116` | Nov 17 | Inferena `f370afa` |

Two sources, `instruction-gap-20261115` (1.1 GB) and `matrix-loads-20261116`
(2.8 GB), live under `/x/Code/inferena-results` on the development machine and
are not versioned. `capacity-and-stride` and `intel-mesa` were copied here
from unversioned study directories on December 8: sources, summaries and
per-process timings, without binaries, output matrices or listings.

## Where current main stands

The Vulkan-side tables predate three weeks of kernel work and a driver update
(NVIDIA 595.112 is installed now). One process per product on main `444da34e`,
December 8, with the November probe and the normal 15-second tuner:

| Product | RTX 5070, µs | In the draft | Arc B570, stock Mesa 26.0.3, µs | In the draft |
|---|---:|---:|---:|---:|
| 1024×1024×1024 | 47.2 | 47.2 | 110.4 | 110.7 generic, 95.7 specialized |
| 512×576×1536 | 22.4 | 24.8 | 49.8 | 50.3 generic, 42.1 specialized |
| 1500×384×1536 | 42.7 | 71.9 before staging | 157.0 | 155.7 |
| 64×256×1024 | 6.2 | 8.2 | 10.1 | 10.1 |

On the GeForce, three products now select subgroup-tiled kernels that did not
exist in November. On the Arc, the tuner kept the generic kernel for the
square product although the specialized candidate's median was 20% lower in
the race (0.090 against 0.112 ms). The baseline samples were bimodal, 0.103
and 0.123 ms, and the race reported a noise margin of 0.020 ms. In November
the tuner chose the specialized kernel in all nine repeat races. These are
single runs and are not used in the paper. The probe and its outputs are kept
on the development machine until the probe moves into the repository.
