# Feeding the matrix units on Intel and NVIDIA GPUs

## Technical presentation abstract

A matrix multiply can reach the GPU’s matrix units and still spend much of its time fetching the operands. How can a kernel author tell when the loads deserve more attention than the multiply? Consider the arguments to the experimental SYCL function `joint_matrix_load`. The caller supplies a pointer and a stride. Two kernels can describe exactly the same tile even though one supplies a stride known at compile time and the other reads it at dispatch. Can that distinction change which load instruction the GPU runs?

We investigate that question in Meganeura, an open-source inference and training engine. Our earlier P3HPC study compared complete models running through Vulkan and Metal against compiled PyTorch. Here we follow one operation, a dense matrix product, from shader source to machine code on an Intel Arc B570 and an NVIDIA GeForce RTX 5070. We measure both devices through Vulkan. The inputs reside in memory as 16-bit floats, and the kernels accumulate and return 32-bit floats. We time a batch of 30 barrier-separated executions using GPU timestamps and check numerical outputs against a CPU reference computed in double precision.

On the B570 we generate two versions of the same shader. One reads the matrix dimensions from a uniform buffer. The other embeds them as constants, which gives the driver the row stride of the right operand at compile time. For a 1024-by-1024 square product on unmodified Mesa 26.0.3, specialization cuts latency from 109 to 93 microseconds. We then change Mesa’s Intel compiler to use a two-dimensional block read when the known stride meets the hardware requirements. The specialized product now takes 83 microseconds, while the generic version still takes 109. In the patched compiler’s assembly, the specialized kernel contains two block reads. Both kernels contain the same four matrix multiply-accumulate instructions. This comparison lets us distinguish the gain available to an application today from the additional gain that requires a driver change.

On the RTX 5070 we ask whether a workgroup should first copy the operands into shared memory. We add four tile configurations that load four half-precision values at a time and pad each row in shared memory. Disassembly shows 64-bit global loads in place of scalar 16-bit loads. Giving the tuner these choices cuts the same square product from 86 to 47 microseconds. For a smaller product with 64 output rows, a reduction length of 256 and 1024 output columns, the tuner keeps direct loading at 8.2 microseconds. Copying a tile and synchronizing the workgroup have a cost even when they improve the load instructions.

We close by following the winning kernel back into a model. In a SmolLM2 run on the RTX 5070, the selected program uses 32-bit operand buffers and never selects the staged kernel. Full-model timings for SmolLM2 and Whisper show no consistent improvement. For developers using SYCL joint matrices or writing tiled OpenCL kernels, we give a way to investigate the same question on their stack. Hold operand storage and accumulation fixed, inspect how the compiler loads one tile, time the alternatives at the dimensions the application uses, then check which kernel the application actually dispatches.

## Acknowledgment

OpenAI Codex drafted this abstract from the project’s benchmark records.

## Author notes

The technical presentation track requests 500–1,000 words. The organizers’ EasyChair call lists January 15, 2027 at 23:59 AoE as the deadline and asks each author for an ORCID. The workshop is in person in Chicago, April 27–29. The workshop website still lists the deadline as pending. [2027 call on EasyChair](https://easychair.org/cfp/iwocl2027) · [Workshop submission guidelines](https://www.iwocl.org/call-for-submissions/)

The Intel times are medians from three fresh processes for each configuration on matched Mesa 26.0.3 builds. The block-read disassembly comes from the corresponding patched Mesa main BRW compiler. The NVIDIA numbers compare winners from the original and expanded tuner searches. The patch and both result sets are available in the implementation reviews. [Intel results and Mesa patch](https://github.com/kvark/meganeura/pull/350) · [NVIDIA results](https://github.com/kvark/meganeura/pull/351)

The SYCL example describes the interface. A same-device measurement of runtime and constant strides with this interface would strengthen the workshop connection. The abstract attributes all measured timings to Vulkan. [Experimental oneAPI matrix extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_matrix/sycl_ext_oneapi_matrix.asciidoc)
