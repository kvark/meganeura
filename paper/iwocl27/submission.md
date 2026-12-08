# IWOCL 2027 submission

**Track:** Full Research Paper. The draft is [main.tex](main.tex); how to build
it and where each number comes from are in [README.md](README.md).

## What the call asks for

From the organizers' [EasyChair call](https://easychair.org/cfp/iwocl2027),
read on December 8, 2026:

- Full research papers are 8 to 12 pages in the ACM `sigconf` template and
  appear in the ACM Digital Library. Short papers are 3 to 4 pages. The call
  does not say whether references count toward the limit, or whether review is
  blind. It asks for original, unpublished research.
- Submission deadline January 15, 2027, 23:59 anywhere on Earth. Notification
  March 1. Camera-ready April 2. The workshop is in person at the University
  of Illinois Chicago, April 27–29, and a presenter must register and attend
  for the paper to be published.
- Every author provides an ORCID. ACM needs the LaTeX source for the
  proceedings.
- At least three program committee members review each submission, on
  relevance and timeliness, technical depth, clarity, findings, and the
  authors' expertise.
- Contact: submissions@iwocl.org.

The topics of interest name OpenCL and SYCL throughout and do not mention
Vulkan or SPIR-V. The closest entries are "AI and machine learning training
and inferencing", "General performance optimizations", "Compiler IR and
optimizations for SYCL and OpenCL programs" and "Novel uses of and extensions
to OpenCL and SYCL". Three facts tie the paper to this audience:

- DPC++ lowers `joint_matrix` to the same SPIR-V cooperative matrix operations
  a Vulkan shader uses (seen in our kernel's device IR; the switch was
  finalized in DPC++ in November 2024). The two compilers for the Arc B570
  emit different loads for them. Section 5.5 shows it with one minimal kernel.
- DPC++ also implements `joint_matrix` on NVIDIA tensor cores through its CUDA
  backend, so a SYCL kernel can be measured on the RTX 5070 as well.
- OpenCL is getting the same operations. A `cl_khr_cooperative_matrix`
  extension that accepts `SPV_KHR_cooperative_matrix` was merged into the
  OpenCL specification sources on December 1, 2026
  ([OpenCL-Docs #1533](https://github.com/KhronosGroup/OpenCL-Docs/pull/1533)),
  and Intel has a vendor extension with OpenCL C built-ins. Its status should
  be confirmed again before submission.

The SYCL program chair, Dounia Khaldi, is the first author of the joint matrix
paper the draft cites and a co-author of the IWOCL 2024 talk on the extension.
The SYCL section will be read by people who know that compiler.

## Title and abstract for the form

**Which GPU Features Matter for Portable Matrix Multiplication? Reading the
machine code behind Vulkan cooperative matrices and SYCL joint matrices**

Vulkan cooperative matrices and SYCL joint matrices give portable kernels the
matrix multiply-accumulate instructions that cuBLAS and oneDNN use. A
half-precision matrix product written with Vulkan cooperative matrices was
still 2.3 to 3.3 times slower than the vendor library on a GeForce RTX 5070 and an Arc B570. We ask
which GPU features the portable interfaces lack that account for the distance.
We hold arithmetic and storage fixed, change one feature at a time, read the
machine code each stack emits, and time the alternatives in fresh processes
against a double-precision reference. Shared-memory capacity explains none of
it: in a sweep of 78 CUDA kernels per shape, every winner fits within Vulkan's
48 KiB. Asynchronous tensor copies, warp specialization and register
reallocation, which no Khronos interface exposes and NVIDIA's Vulkan compiler
never emits, are worth 6–11% together inside one kernel family. How ordinary
loads compile is worth more. NVIDIA's Vulkan compiler turns cooperative matrix
loads into scalar 16-bit loads, and staging operands through vector loads cuts a
product from 86 to 47 µs. On Intel, a stride known at compile time, a
two-dimensional block read and an alignment the specification already
guarantees each move a product by 13–37% in Mesa, while Intel's SYCL compiler
issues block reads for the same SPIR-V operations without help. We provide the
probes, the driver patches and a procedure for asking the same question of
another stack.

Keywords: cooperative matrix, joint matrix, SPIR-V, Vulkan, SYCL, tensor
cores, matrix multiplication, performance portability.

## Open items, most important first

1. **Re-collect the Vulkan-side tables at one pinned revision.** Tables 1, 6
   and 7 and Section 6 were measured November 15–30 on three different
   Meganeura revisions. Main has since gained subgroup-tiled kernels that win
   three of the four products on the RTX 5070, the NVIDIA driver moved from
   595.91 to 595.112, and Table 7 used a probe binary from PR #350's head. The
   probe has to move into the repository and every table be collected in one
   pass. README.md has a first look at current main.
2. **Give the SYCL and OpenCL side real kernels.** On the Arc: a
   `joint_matrix` product with several tiles per subgroup, on the four shapes,
   compared with the Vulkan kernel and oneDNN at equal tiling and with the
   same machine-code counts, plus an OpenCL C kernel using Intel's subgroup
   built-ins. On the RTX 5070: the same `joint_matrix` kernel through DPC++'s
   CUDA backend, with its machine code. This is what places the paper inside
   the call's scope.
3. **Look at the Arc B570 selection on main.** In one run the tuner kept the
   generic kernel although the specialized one measured 20% faster.
4. **Time the Hopper probe.** The runner and build script are in
   `capacity-and-stride/hopper`. Without an H100 the paper can only say that
   datacenter parts depend on these features more.
5. **Decide what goes upstream.** The draft offers three Mesa patches and a
   reproducer for the Jay subnormal defect. An upstream issue or merge request
   number would be stronger than a patch file. Nothing has been posted.
6. **Figures.** The draft has eight tables and no figure. A diagram of the
   paths from global memory to the multiply instruction and a chart of Table 8
   would carry the argument faster.
7. **Bibliography.** Add pages and DOI of the P3HPC paper. The entries added
   for this paper were checked on December 8 against Crossref, the NeurIPS
   proceedings, vendor documentation and the IWOCL programs; the two IWOCL
   items without a DOI need a look at the ACM Digital Library.
8. **Acknowledgment.** ACM policy requires disclosing generative AI use. The
   draft wording follows the P3HPC paper and needs the author's confirmation.
9. **Archive the artifact** with a DOI and name the pinned revisions in the
   appendix. Bring the two result sets that are outside the repository into
   the archive.

## Plan to January 15

Five weeks, in the order the work depends on itself. Items in brackets refer to
the list above.

- **December 9–14, a measurement base.** Pin a Meganeura revision. Move the
  operator probe into this directory as its own crate, next to the Vulkan
  machine-code probe. Collect Tables 1, 6 and 7 again in one pass on both
  GPUs with the installed drivers, three fresh processes per cell, and
  disassemble the kernels main selects now. Rerun the CUDA twins and the
  sweep finalists in the same sessions so that every table shares one cuBLAS
  anchor. Settle the Arc B570 selection question. [1, 3]
- **December 15–23, the SYCL and OpenCL side.** A tuned `joint_matrix` kernel
  on the Arc through Level Zero and the OpenCL backend, an OpenCL C kernel
  with Intel's built-ins, and the `joint_matrix` kernel on the RTX 5070
  through DPC++'s CUDA backend, each with machine-code counts. The CUDA
  backend may need a DPC++ build from source. [2]
- **December 26 – January 3, the remaining evidence.** The Hopper probe if an
  H100 is available. The model-level check at the pinned revision. Two
  figures. [4, 6]
- **January 4–10, writing.** Replace every TODO with the collected numbers,
  rewrite Sections 5.5, 6 and 7 around them, and settle related work. Archive
  the artifact and tag the revisions. Post the Mesa findings if that is the
  decision. [5, 7, 9]
- **January 11–14, submission.** Page budget, a read-through against the ACM
  template, the acknowledgment, ORCID and the EasyChair form. Submit on the
  14th. [8]

The fusion pull requests and a whole-model cohort are outside this plan. The
paper times single matrix products and can be pinned to current main; a
cohort is better gathered after the fusion stack merges.

## History

The first version of this file (November 19–21) was a 900-word abstract for
the technical presentation track, drafted by OpenAI Codex from the project's
benchmark records. Its measurements are Sections 4.1, 4.4, 5.2, 5.5 and 6 of
the paper. The December 1 slide draft on features Vulkan does not expose is
Sections 4.2 and 4.3.
