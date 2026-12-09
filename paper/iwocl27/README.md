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
| Table 3, capacity; the reservation experiment | [capacity-and-stride](capacity-and-stride/README.md), the `-595.112` directories | Dec 9 | NVIDIA 595.112, PyTorch 2.13.0, Triton 3.7.1; the November 21 set under 595.91 is kept beside it |
| Three stages of `cp.async` against one stage, 37.6 → 41.0 µs | [capacity-and-stride/triton-control](capacity-and-stride/triton-control) | Dec 9 | PyTorch 2.13.0, Triton 3.7.1, NVIDIA 595.112; `timings.tsv` also holds the November runs under 595.91 |
| Table 4, CUDA twins | [missing-features/cuda-twins](missing-features/cuda-twins/README.md), the `-595.112` result files | Dec 9 | CUDA 13.1, NVIDIA 595.112; the November 30 set under 595.91 is kept beside it |
| Table 5, NVIDIA Vulkan machine code | [missing-features/vulkan-sass](missing-features/vulkan-sass/README.md), `results-595.112` | Dec 9 | NVIDIA 595.112, llama.cpp `779b413a`, three processes per timed cell; the November 30 set under 595.91 is kept beside it |
| Table 6, the stride and the load code | shader and runner in [external-anchor](external-anchor/README.md), timings in [operator-recollection](operator-recollection/README.md) (`variants.tsv`) | Dec 8 | NVIDIA 595.112, three processes per cell |
| The public benchmark paragraph | [external-anchor](external-anchor/README.md) | Dec 8 | NVIDIA 595.112, Mesa 26.0.3, benchmark `6ed40b4`, one process per cell |
| Table 7, three ways to load a tile, the tuned kernel and cuBLAS | [operator-recollection](operator-recollection/README.md) | Dec 8 | Meganeura `c6b236c0` (PR #445) and main `444da34e`, NVIDIA 595.112, three processes per cell |
| Table 8 and the times in Sections 5.2–5.3 | [operator-recollection](operator-recollection/README.md) (`mesa.tsv`); drivers and patches from [intel-mesa](intel-mesa/README.md) | Dec 9 | Meganeura `c6b236c0` (PR #445), self-built Mesa 26.0.3 and 26.3.1, three processes per cell |
| Section 5's opening, tile order of large products on the Arc | [intel-mesa/tile-order](intel-mesa/tile-order/README.md) | Dec 9 | Meganeura `c6b236c0` with an experiment patch, Ubuntu's Mesa 26.0.3, PyTorch 2.13.0 XPU, three processes per cell |
| Sections 5.3–5.4: machine code, bisect, validation matrix, Jay | [intel-mesa](intel-mesa/README.md) | Nov 30 | probe at PR #350's head, Mesa 26.0.3 and 26.3.1 |
| Section 5.1, Triton on the Arc and oneDNN | `instruction-gap-20261115` | Nov 15–16 | PyTorch 2.13.0 XPU |
| Section 5.5, SYCL stride | [capacity-and-stride/sycl](capacity-and-stride/README.md) | Nov 21 | Intel LLVM v7.2.0, Level Zero 1.14.37020 |
| Section 6, models | [operator-recollection](operator-recollection/README.md) (`models.tsv`); the November remark from `matrix-loads-20261116` | Dec 8 | as Table 7, Inferena's searched mode with a 15-second budget |

Two sources, `instruction-gap-20261115` (1.1 GB) and `matrix-loads-20261116`
(2.8 GB), live under `/x/Code/inferena-results` on the development machine and
are not versioned. `capacity-and-stride` and `intel-mesa` were copied here
from unversioned study directories on December 8: sources, summaries and
per-process timings, without binaries, output matrices or listings.

## What is pinned and what is not

Tables 1, 6, 7 and 8, the Arc's operator timings and Section 6 come from
passes on December 8 and 9 at the head of pull request #445, which is open:
the revision the paper names will change when it is merged. Tables 3, 4
and 5, the reservation experiment and the Triton control were repeated under
NVIDIA driver 595.112 on December 9, so every NVIDIA number in the paper is
from that driver; the November files under 595.91 are kept beside the new
ones. The
November 30 Mesa table, measured with a probe built from PR #350's head, is
kept in `intel-mesa`; the December pass agrees with it within 3% in every
cell.
