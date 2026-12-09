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
| Table 1, the starting gap; the size paragraph that opens Section 5 | [operator-recollection](operator-recollection/README.md) | Dec 8 | Meganeura `c6b236c0` (PR #445), PyTorch 2.13.0, NVIDIA 595.112, Ubuntu's Mesa 26.0.3, three processes per cell |
| Table 3, capacity; the reservation experiment | [capacity-and-stride](capacity-and-stride/README.md) | Nov 21 | NVIDIA 595.91, PyTorch 2.13.0, Triton 3.7.1 |
| Three stages of `cp.async` against one stage, 37.5 → 40.8 µs | `instruction-gap-20261115` (outside the repository) | Nov 15–16 | Meganeura `e3215fa2`, PyTorch 2.13.0, NVIDIA 595.91 |
| Table 4, CUDA twins | [missing-features/cuda-twins](missing-features/cuda-twins/README.md) | Dec 1 | CUDA 13.1, NVIDIA 595.91 |
| Table 5, NVIDIA Vulkan machine code | [missing-features/vulkan-sass](missing-features/vulkan-sass/README.md) | Nov 30 | NVIDIA 595.91, llama.cpp `779b413a` |
| Table 6, the stride and the load code | shader and runner in [external-anchor](external-anchor/README.md), timings in [operator-recollection](operator-recollection/README.md) (`variants.tsv`) | Dec 8 | NVIDIA 595.112, three processes per cell |
| The public benchmark paragraph | [external-anchor](external-anchor/README.md) | Dec 8 | NVIDIA 595.112, Mesa 26.0.3, benchmark `6ed40b4`, one process per cell |
| Table 7, three ways to load a tile, the tuned kernel and cuBLAS | [operator-recollection](operator-recollection/README.md) | Dec 8 | Meganeura `c6b236c0` (PR #445) and main `444da34e`, NVIDIA 595.112, three processes per cell |
| Table 8 and Sections 5.2–5.4, Mesa | [intel-mesa](intel-mesa/README.md) | Nov 30 | probe at PR #350's head, Mesa 26.0.3 and 26.3.1 |
| Section 5.1, Triton on the Arc and oneDNN | `instruction-gap-20261115` | Nov 15–16 | PyTorch 2.13.0 XPU |
| Section 5.5, SYCL stride | [capacity-and-stride/sycl](capacity-and-stride/README.md) | Nov 21 | Intel LLVM v7.2.0, Level Zero 1.14.37020 |
| Section 6, models | [operator-recollection](operator-recollection/README.md) (`models.tsv`); the November remark from `matrix-loads-20261116` | Dec 8 | as Table 7, Inferena's searched mode with a 15-second budget |

Two sources, `instruction-gap-20261115` (1.1 GB) and `matrix-loads-20261116`
(2.8 GB), live under `/x/Code/inferena-results` on the development machine and
are not versioned. `capacity-and-stride` and `intel-mesa` were copied here
from unversioned study directories on December 8: sources, summaries and
per-process timings, without binaries, output matrices or listings.

## What is pinned and what is not

Tables 1, 6 and 7, the Arc's operator timings and Section 6 come from one
pass on December 8 at the head of pull request #445, which is open: the
revision the paper names will change when it is merged. Tables 3 to 5 ran
under NVIDIA driver 595.91 and have not been repeated under 595.112. Table 8
and Sections 5.2 to 5.4 used a probe built from PR #350's head on November 30
and two self-built Mesa versions. For the square product the engine still
runs the two kernels the table times, and on the distribution's Mesa 26.0.3
the December pass reads 111.0 µs generic and 93.6 µs tuned where the table
has 110.7 and 95.7. For the Whisper projection the tuner now selects a
subgroup-tiled kernel (138.9 µs) that the table does not have.
