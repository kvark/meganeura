# Unreleased

- `Session::wait_checked` is public: the wait that returns the failure of
  the device, or of a wait that came back early, where `Session::wait` logs
  it and goes on. For callers that time a step or hand its outputs on.

- `models::whisper` has the decoder beside the encoder:
  `build_decode_graph` decodes a token a run over caches, as SmolLM2's
  does, and attends to keys and values that `build_cross_states` makes of
  the encoder's states once, in the same graph or, through `cross_inputs`,
  in another. `log_mel_spectrogram` is the front end, with OpenAI's mel
  filters, and `Config::whisper_base` the next size. `Config` has three
  fields more: `n_decoder_layers`, `vocab_size` and
  `max_target_positions`. The `whisper` example transcribes a WAV file.

- `Graph::decompose_where` is public: a copy of a graph with only the
  composites a predicate picks expanded, for back ends outside the crate
  that have operations of their own for the others.

- `Op::ArgMaxInner` is generalized into `Op::TopK { k }` (`Graph::top_k`, with
  `Graph::argmax_inner` forwarding to `k = 1`), `MatMulBatch::Indexed` adds
  runtime-indexed matrix multiplication (`Graph::indexed_matmul`) across all
  dense and block-quantized weight formats (with a grouped Q8_1 integer-dot
  kernel for `Q4_0`, `Q8_0`, and K-quants: 43/23 µs vs 113/60 µs for Q4_0
  `2816→1408`/`704→2816` 8-expert layers on an RTX 5070, and 85/48 µs vs
  330/177 µs on an Arc B570), and the GGUF loader supports Gemma 4 MoE
  (`26B-A4B`) models (including global-layer `k_eq_v` without `attn_v.weight`;
  `Q4_0`/`Q8_0`/`F16`/`F32` files are supported, while mixed K-quant files that
  store `K=704` `ffn_down_exps` as `Q5_1` require a follow-up `Q5_1` decoder).

- The twelve matrix-multiply `Op` variants (`MatMul`, `MatMulAT`, `MatMulBT`,
  `BlockMatMul`, `BlockMatMulAT`, `BlockMatMulBT`, `BatchMatMul`,
  `BatchMatMulAT`, `BatchMatMulBT`, `FusedMatMulAdd`, `FusedMatMulATAdd`,
  `FusedMatMulBTAdd`) are unified into `Op::MatMul { transpose, batch, addend }`,
  using `MatMulTranspose` and `MatMulBatch`. Fused `+ D` addends now support
  batched and blocked products too, with bidirectional egglog fusion rules
  discoverable by both optimization and candidate search. Existing `Graph`
  builders (`matmul*`, `block_matmul*`, `batch_matmul*`) are unchanged.

- A GGUF model whose `token_embd.weight` is Q6_K (Qwen3 Q4_0 and Q4_K_M,
  Gemma 4) keeps the table packed instead of widening it to f16.
  `Graph::embedding_q6k` gathers from it, and a tied output head multiplies
  by it on the grouped K-quant GEMV, which also quantizes the head's input
  to 8 bits like the other integer-dot products. Qwen3-0.6B Q4_0 decodes
  in 4.06 instead of 4.44 ms a token on an RTX 5070 and in 6.36 instead of
  7.49 ms on an Arc B570, and prepares in 0.76 instead of 1.64 s and in
  4.33 instead of 6.16 s.

- Integer-dot GEMVs at least 1024 columns wide against Q4_K, Q5_K, Q6_K and
  Q3_K weights take the grouped shape too: 32 lanes per column and eight
  groups of four columns per workgroup, sharing one quantized activation
  block. Qwen3-0.6B Q4_K_M (Q4_K and Q6_K tensors) decodes in 4.85 instead
  of 8.28 ms a token on an RTX 5070 and in 8.03 instead of 12.13 ms on an
  Arc B570; Q5_K and Q3_K are covered by tests, not by a timed model.

- An integer-dot GEMV against GGML Q4_0 weights at least 1024 columns wide
  gives each column 32 lanes and each workgroup eight groups of four
  columns, which share one quantized activation block. It used to give one
  column 256 lanes and quantize the activation again for every four
  columns. One grouped kernel serves Q8 and Q4_0. Qwen3-0.6B Q4_0 decodes in 4.55 instead of
  6.57 ms a token on an RTX 5070 and in 7.49 instead of 10.52 ms on an Arc
  B570.

- Prefill-sized products (M of 9 or more) against GGML Q4_0, Q4_K, Q5_K
  and Q6_K and Meganeura Q4 and Q8 weights run on the subgroup-tiled
  cooperative kernel, which decodes each weight tile to f16 as it stages
  it, instead of the scalar dequantizing kernel; under 128 workgroups they
  split K. From 128 rows, outputs up to 2048 wide take a tile twice as tall
  and half as wide, which decodes each weight block once per 128 rows.
  Prefilling 128 tokens on an RTX 5070: Qwen3-0.6B Q4_0 33.6 to 11.5 ms,
  Q4_K_M 23.5 to 12.2 ms, Q8_0 35.0 to 11.3 ms, SmolLM2-135M Q8_0 10.9 to
  5.8 ms; on an Arc B570 80.5 to 25.9, 61.9 to 27.0, 76.3 to 24.9 and 28.8
  to 9.3 ms. Products agree with an f64 reference within f16 rounding.

- Cached attention, the kernel behind GGUF prefill and decode, gives each
  key of a 16-key tile four lanes and one sum instead of reducing every key
  over all 64 lanes, and rescales once per tile so the value loads of its
  keys overlap. Three barriers a tile instead of eight. GGUF prefill and
  decode take 0.90-0.98 of the time on an RTX 5070 and 0.92-0.97 on an Arc
  B570.

- The tuner's check on kernels that add the same products in another order
  also bounds the total error over all outputs. It used to compare each
  output with the largest one alone, so a single large output could hide
  errors in all the others.

- Parameters live in device-local memory and are uploaded through one
  staging buffer kept for the session; they used to be host-visible. The
  NVIDIA driver serves only about 4.5 GB of host-visible VRAM on a 12 GB
  RTX 5070 even with resizable BAR, and past that the allocator fell back to
  system memory without saying so. Gemma 4 E4B Q4_0 had 26 of its 42 packed
  gate/up weights there: a 128-token prefill now takes 232 ms instead of
  411 ms and a decode step 28.2 ms instead of 77.3 ms, and the model
  prepares in 7.5 s instead of 12-14 s. Migration:
  - `SessionOptions::device_parameters: None` now means device-local where
    it meant host-visible; `Some(Memory::Shared)`
    (`MEGANEURA_DEVICE_PARAMETERS=0`) asks for the old placement, and `1`,
    which used to opt in, is the default.
  - `SessionOptions::reuse_upload_staging` is renamed
    `release_upload_staging`, with the opposite sense and a default of
    keeping the buffer. With `MEGANEURA_REUSE_UPLOAD` unset the staging
    buffer is now kept for the session; `0` releases it after each upload.
  - Measured on discrete GPUs only (RTX 5070, Arc B570, RX 7900 XT), not on
    unified-memory devices; `Memory::Shared` restores the old placement
    where the staging copy costs preparation time and buys nothing.

- Gemma 4's per-layer embeddings take each layer's rows with a gather
  instead of a one-hot matrix product, which multiplied a 128x5376 constant
  (2.75 MB per layer, 115 MB in all) by the table at every prefill. The
  logits are bit-identical; a 128-token prefill takes 2 ms less on an
  RTX 5070 and 5 ms less on an Arc B570.

- A reversed `exclusive_cumsum` no longer returns zeros on NVIDIA's 595
  driver (an RTX 5070): its loop counted an unsigned offset down to zero,
  which the driver miscompiled. The oracle tests
  `primitives::exclusive_cumsum` and `basic::row_normalization_and_scans`
  failed on main there and pass now.

- A GGUF model whose `token_embd.weight` is Q8_0 keeps the table packed
  instead of widening it to f16. `Graph::embedding_q8` gathers from it, and
  a tied output head multiplies by it as a Q8 weight. Qwen3-0.6B Q8_0
  decodes 1.05-1.09x faster on an RTX 5070, 1.13-1.19x on an Arc B570 and
  1.06-1.07x on an RX 7900 XT than with the grouped Q8 GEMV alone,
  SmolLM2-135M 1.01x, 1.05x and 1.01-1.02x, and their plans shrink from
  1019.6 to 889.8 MiB and from 238.0 to 214.4 MiB. The head now quantizes
  its input to 8 bits like the other Q8 products.

- An `embedding_f16` gather whose only reader is a reduction (an RmsNorm,
  say) is no longer folded into it. The folded gather read the half table as
  f32, so the reduction saw garbage: off by up to 7.8 in a 64-wide RmsNorm on
  lavapipe and an RTX 5070. GGUF decoders were not affected, because their
  embedding also feeds the residual add. The plan cache format moves to 54.

- A Q8 integer-dot GEMV at least 1024 columns wide gives each column 32
  lanes and each workgroup four columns, where it used to give one column
  256 lanes. Decoding SmolLM2-135M and Qwen3-0.6B in Q8_0 with
  `gguf_generate` gets 1.32x and 1.47x faster on an RTX 5070 (293 to 388 and
  147 to 216 tokens/s) and 1.24x and 1.58x faster on an Arc B570 (184 to 229
  and 92 to 145), and are level on an RX 7900 XT. Against F32 activations
  the logits stay as close as before, but the summation order changes, so
  greedy text can diverge from earlier builds after a few dozen tokens. An
  explicit `gemv_shape` still wins, and Q4_0 GEMVs keep one column per
  workgroup.

- The tests run on a connected iPhone or iPad: `cargo test --target
  aarch64-apple-ios` hands each executable to `tools/ios_runner.sh`, which
  Xcode signs it through and `devicectl` installs and runs it with. Every
  unit, oracle, regression, smoke and GGUF test passes on an iPhone SE (3rd
  generation, A15). CI links the test executables for iOS and assembles one
  into an app bundle.

- Metal offers the subgroup-tiled kernels to the search: native
  half-precision Winograd products, gathered convolutions, subgroup weight
  gradients and subgroup-tiled matrix products. Blade now reports the
  32-wide SIMD-groups of Apple7 and later GPUs, where it reported a zero
  width that turned them all off, and naga adds cooperative matrices in
  Metal, which the fused addend of a subgroup-tiled product needs.

- Snapdragon 888 / Adreno 660 (Android 14, Vulkan 1.1, driver 0530.53) runs
  the regular suites: blade is updated to a revision that starts compute
  contexts without dynamic rendering or debug utils. Three kernels avoid
  forms its compiler gets wrong. `sum_all`/`mean_all` and cross-entropy give
  every invocation the same trip count through their strided loops: a helper
  whose loop exit diverged within a wave returned garbage, e.g. a sum of 1000
  elements. The reversed exclusive cumsum picks its direction outside the
  loop instead of `select`ing each load's column, which read zeros.

- `argmax_inner` splits a row longer than 2048 columns across workgroups
  (`ShaderEntry::ArgMaxSplit`): one dispatch finds the first largest value of
  every 2048 columns and a second picks the first largest of those. One
  workgroup scanning a whole vocabulary waited on its loads one after
  another: the argmax of Qwen3-0.6B's 151,936 logits drops from 159 to about
  13 us on an RTX 5070 and from 224 to about 22 us on an Arc B570, and
  greedy `gguf_generate` decodes 3% faster on the RTX 5070 (146.3 to 150.6
  tokens/s) and 2% faster on the Arc B570 (92.2 to 93.9). SmolLM2-135M's
  49,152 logits go from 29 to about 10 us and from 64 to about 20 us. Ties
  keep the first column, and a NaN wins only in column 0, as in the
  reference. The plan cache format moves to 53.

- `KernelCosts::measure` collects those constants on a device, as a step of
  its own: it races every candidate kernel on a fixed set of dense products
  and convolutions (as a session lowers them, without cooperative matrices,
  and with the typed operands and the K split a measured search tries) and
  fits each kernel's constants to its times. No model and no search takes
  part, and a search never updates them. It keeps one processor thread busy
  while it races, because an idle processor's wake-up is otherwise timed with
  the samples, and it leaves out of the fit the times over three times their
  estimate, which something held up: other work on the machine, or the device
  itself. `examples/kernel_costs.rs` writes them as JSON. On a machine doing
  nothing else it takes 55 to 90 s on an RTX 5070 and an Arc B570 once their
  shaders are cached, and 30 s on an RX 7900 XT. With these constants and a
  `screen_margin` of 1.35, 15 s searches of SmolLM2-135M, Whisper-tiny,
  SmolVLA and ResNet-50 spend half the time racing kernels (31.8 to 16.0 s on
  the RTX 5070, 27.1 to 12.0 s on the Arc B570, 20.7 to 10.7 s on the RX 7900
  XT) and try 9 to 17% more programs, and in no class does the screen leave
  out the kernel the unscreened search found fastest.

- `TuneOptions::kernel_costs` takes cost constants of a device's kernels
  (`KernelCosts`: per kernel and operand type, the time of a K step, a
  workgroup's fixed part, the workgroup count the device runs side by side and
  how far the kernel's times stray from those three).
  `TuneClass::estimate_tile` turns them into the time of one dispatch without
  compiling anything, and every measured challenger reports it as
  `TuneOutcome::predicted_ms`. With `TuneOptions::screen_margin` (off by
  default) a search leaves unmeasured the matmul challengers estimated more
  than that factor behind the best candidate of their class, where the class's
  first tile counts `min_improvement` faster than its estimate and each kernel
  is allowed its own spread. A kernel without constants is always measured.
  Screened challengers are not compiled and not recorded as decided, so a
  later search without the margin measures them. `TuneClass::screen` is the
  selection as a function, and `TuneReport::screened_candidates` counts what
  it left out.

- Kernel-tuning qualification now uses `reordered_outputs_agree` for K-split
  GEMV classes (`MatMulGemv*`), matching split-K matmuls. Different GEMV thread
  counts and Tree vs Subgroup reductions accumulate K in different orders, so
  wide quantized vocab GEMVs (`1×576×49152` Q4) previously hit false
  `InvalidOutput` rejections on cancelled elements under the per-element bound.

- A workgroup-scope cooperative matmul tile that loads a native F16 or BF16
  operand straight from its storage buffer compiles the product's dimensions
  in as constants. NVIDIA's compiler reads a cooperative matrix one element
  at a time when the load's stride is a run-time value; with a constant
  stride it reads 16 bytes at a time and stages the tile through shared
  memory itself. On an RTX 5070 (driver 595.112) the kernel tuning selects
  for an F16 product goes from 47.2 to 44.5 us at 1024 cubed and from 314 to
  275 us at 2048 cubed. Such a pipeline serves one product size. Tiles that
  stage both operands, subgroup tiles and converted F32 operands keep one
  pipeline for every size. Kernel memos of earlier revisions are discarded,
  so a tile that lost a race with a run-time stride is raced again.

- Fuses `M=1` `SwiGLUConcat` into `Q4_0` integer-dot `MatMulGemv` dispatches
  (`fuse_swiglu_into_gemv`), reusing the horizontally concatenated gate+up
  weight buffer so each workgroup computes gate and up columns side by side
  and emits `silu(gate) * up` directly. Composes with `RmsNorm` GEMV folding,
  both tree and subgroup reductions, and GEMV tuning, while leaving `Q8`
  eligible for grouped (`column_groups > 1`) GEMV tuning.

- Once its first graph forms have run, the measured search tries queued
  precision alternatives (F16 or BF16 matrix inputs, reduced-precision
  gradients, Winograd and attention precision) ahead of its submission-chunk
  probes. Before, the two took turns, and the reduced-precision gradients
  came at trials 17 to 21 of a 30 s search on an RTX 5070. Training step
  times with 15 s searches: Whisper-tiny 10.6-10.9 ms to 7.2-7.3 ms, SmolVLA
  4.6-4.7 ms to 4.0 ms. SmolLM2-135M training still ends before its first
  precision trial at 15 s.

- A horizontal pack of scalar products that lowering sized for the 32-wide
  tile runs the 32-wide kernel. It ran the 64-wide one on the members'
  grid, so three workgroups in four computed tiles outside the output.
  SmolVLA training has 14 such pairs: 45.6 → 24.8 µs and 22.5 → 12.3 µs
  each on the RTX 5070, 163 → 73 µs and 72 → 35 µs on the Arc B570 (GPU
  step time 0.987 and 0.976 of before).

- A RmsNorm is no longer folded into the cooperative load of a product that
  reads it as a transposed A (`MatMulAT`, `FusedMatMulATAdd`). The fold's
  factors index the rows and K columns of a plain A, so
  `matmul_at(rms_norm(x), w)` returned wrong values on devices with
  cooperative matrices. The product now reads the normalized tensor. The
  plan cache format moves to 49, which discards plans that carry the fold.

- A kernel race that reads GPU timestamps opens every timed submission with
  one more pass, which runs the first candidate once and whose time is
  dropped. On an Arc B570 the first pass after the GPU wakes from idle reads
  55-90 us long, and the round order puts the incumbent there in two or three
  rounds of six. With a cold or disabled shader cache the race then kept the
  generic typed kernel where the specialized one is 14% faster, in 12 of 16
  processes; with the lead-in pass it selects the specialized kernel in 16 of
  16. Races on the host clock are unchanged.

- The ONNX importer ranks `TopK` rows instead of taking the maximum k times
  when every row's pairwise comparisons fit in 2^22 elements (16 MB),
  through existing kernels only:
  - An element's rank counts the larger elements of its row and the equal
    ones at lower columns, in one row reduction. Ranks are distinct, so each
    column scatters into its rank's slot; the values are gathered from them.
  - Any k up to the row length, with ties to the lower index as before.
  - D-FINE-N's 300 of 1,500 scores and 4 of 33 bins per box take 865
    dispatches in all instead of 2,052, and the graph builds in a quarter
    of the time, with bit-identical outputs.
  - Longer rows keep the k passes, up to k = 512.

- The specialized typed cooperative matmul visits a product's 32x32 output
  tiles in blocks when the left operand is over 8 MiB. Its dispatch grid is
  one block, up to four tile rows by a strip of tile columns that spans at
  most 8 MiB of the right operand, with a layer per block, and the kernel's
  code is read back from that grid:
  - A grid of every tile advances the tile row fastest, so each column of
    tiles reads all of the left operand again. An Arc B570 keeps 8 MiB of it
    cached and re-reads 18 MiB.
  - Tuned on the B570 with F16 operands, 3072-cubed takes 3.4 ms instead of
    6.2, 4096-cubed 7.7 ms instead of 14.6, and a 4096x4096 left operand
    with 1024 or 512 output columns 2.2 and 1.1 ms instead of 3.7 and 2.0,
    with identical output bits. Products with a smaller left operand and
    the RTX 5070's selections do not change.
  - The generic typed kernel, K-partitioned products and products without
    tuning keep the grid of every tile. Racing any of the shapes above
    needs `TuneOptions::max_scratch_bytes` raised from its 64 MiB default.
    Kernel memos of earlier revisions are discarded, and the plan cache
    format moves to 48, so that an older reader never runs a blocked grid.

- When the measured search's queued blocked-attention trial lands on a graph
  form without attention the blocked kernel takes, it runs on the first form
  that has some instead of being skipped. Training searches also measure F16
  flash staging before the three backward tile geometries: Whisper-tiny
  training on RX 7900 XT gains 12% from it and at most 2% from geometry, and
  it came last within the 15 s budget.

- A graph form that loses to the incumbent's by less than 3% at the same
  choice, with a plan of a different size, is a near-tie. After a win that
  changes the precision of products, once no queued trial would first reduce
  another input kind, the narrowest near-tie is measured once more with the
  incumbent's choice. Forms are compared before precision, which can favour
  one form far more than another. A near-tie whose plan has as many
  dispatches as the incumbent's current one is passed over for the next:
  in SmolVLA training on RX 7900 XT the incumbent can change to a form with
  the narrowest tie's plan, and retrying that form kept the search from the
  other near-tie, which F16 takes to 4.51-4.67 ms instead of 4.87-5.01.

- The generic cooperative matmul and convolution paths use rectangular
  hardware shapes. `CoopCaps::f16_shape` picks `16×16×16`, `8×16×16` or
  `8×8×8`, and `CoopConfig` carries the native shape into `subgroup_kernel`
  while keeping the 32-wide workgroup output tile. Intel Xe2 (Arc B570), whose
  only F16 shape is `8×16×16`, previously ran no cooperative dispatches
  outside the typed search path.

- Cooperative dense matrix products (`coop_tiled.rs`, `gen_matmul_coop_stored`,
  horizontal batched cooperative matmuls) and cooperative 2D convolutions
  (`conv_coop.rs`) now all lower through the single subgroup-tiled product
  kernel (`codegen::workgroup::subgroup_kernel`), retiring `matmul_coop.wgsl`,
  `matmul_coop_tiled.wgsl`, and ~950 lines of duplicate WGSL codegen.
  `subgroup_kernel` now supports full-range F32 cooperative multiply, fused
  A-operand prologues (`MatMulPrologue`), uniform fast-path vector loads with
  unaligned scalar tail fallback, horizontal multi-copy dispatch, and
  split-K-safe addend seeding. Fixed-program mode on RTX 5070 improves across
  all five cohort models (ResNet-50 inference −10.7%, SmolVLA −9.8%,
  SmolLM2-135M −8.2%, Whisper-tiny −2.7%).

- Occupancy thresholds (`SCALAR_OCCUPIED`, `MIN_F16_COOP_WORKGROUPS`,
  `MIN_F32_COOP_WORKGROUPS`, `MIN_GRAD_INPUT_WORKGROUPS`,
  `SMALL_TILE_BELOW_WORKGROUPS`), device-scaled workgroup targets, widest-tile
  selection, and all eight reduction-partition heuristics across
  `kernels::matmul`, `kernels::conv`, `codegen::workgroup`, `compile::lower`,
  `compile::emit`, `compile::split_k`, and `train::search` are consolidated
  into one `kernels::occupancy` module with a single `PartitionPolicy`.

- 1×1 stride-1 convolutions over fewer than 1024 output pixels run on the
  register product kernel, with the weight as A shared by every image. On
  Adreno 740 D-FINE-N's 1×1 convolutions at 15×20 run 1.5–1.7× faster;
  larger images keep the direct convolution kernel, which wins there.

- On devices without cooperative matrices, eligible plain and batch-major
  f32 products with N and K multiples of four use a direct register kernel.
  Each thread accumulates four rows by one vec4 of columns. Plain products
  with K ≥ 8192 retain the existing long-reduction policy. On Adreno 740
  (Quest 3S), D-FINE-N's products take 5.1 ms instead of 21.6 ms per frame.

- Forward convolutions that cooperative tiles do not take run on a direct
  register-blocked kernel instead of the shared-memory im2col tiles. Each
  thread accumulates up to 16 output channels for 2–4 output pixels, with
  the geometry baked in and no workgroup memory. On Adreno 740 (Quest 3S)
  D-FINE-N's convolutions take 24 ms instead of 71 ms per frame, and single
  shapes run 2.3–15× faster (`bench/dfine_shapes.txt` with `op_bench`); an
  RTX 3050 without cooperative matrices is about 2× faster.

- The ONNX importer runs D-FINE (onnx-community's `dfine_n_coco-ONNX` at a
  fixed 640×640 input). Its logits and boxes match onnxruntime within 4e-4,
  apart from two queries whose near-equal scores select in the other order.
  - A node whose every input is a constant is evaluated at import and
    becomes one constant. Shape arithmetic and the anchor and position
    tables exporters compute from it then cost nothing on the GPU. `Range`,
    `Where`, `Equal`, `Greater`, `Less`, `And`, `Or`, `Not`, `Sin`, `Cos`,
    `ConstantOfShape` and `ScatterND` import this way, with no kernel of
    their own. A reshaped constant counts as a constant.
  - `MaxPool` rounds up with `ceil_mode`, counting windows as PyTorch does.
  - `ReduceMean`, `ReduceSum` and `ReduceMax` may drop the reduced axis.
  - `Transpose` takes more than four axes when, after dropping unit axes and
    merging axes that move together, at most four remain.
  - `Gather` takes constant indices along any axis of computed data.
  - `MatMul` takes a vector on either side, as NumPy does.

- The ONNX importer reads `Pad`, `Clip`, `Tile` and `GatherElements`, and
  `TopK` with k up to 512, the operators D-FINE needs beyond those already
  supported. All lower onto existing kernels:
  - `Pad` takes the constant, edge, reflect and wrap modes, pads and values
    as attributes or inputs, and `axes`. Negative padding crops the axis
    before the rest is padded.
  - `Clip` takes its bounds as attributes or constant inputs. A missing
    bound is the largest finite value, so infinite inputs saturate.
  - `Tile` repeats an axis by broadcasting the block from it inward.
  - `GatherElements` reads through one gather of computed offsets.
    Negative indices count from the end; others are clamped into the axis,
    since the gather has no bounds of its own. Indices are truncated, since
    integer division of index tensors imports as F32.
  - `TopK` takes a pass per element, so D-FINE's k = 300 over 24,000 scores
    builds in about 0.7 s in release and runs some 1,800 dispatches. Its
    masks now share one column constant instead of building one per pass.

- The ONNX importer reads `Slice` with steps other than one, forward and
  backward, such as the pixel phases of YOLOv5's Focus layer and reversals.
  Bounds clamp as ONNX specifies, including exporters' `INT64_MAX` and
  `INT64_MIN` sentinels and backward slices that end before the axis. A
  strided axis gathers its slices as rows, in one dispatch; a unit step still
  narrows the axis as before. A slice that leaves nothing is refused.

- The ONNX importer reads grouped and depthwise `Conv`, `ConvTranspose`,
  `Resize`, `TopK` and `GridSample`, all through existing kernels:
  - A `Conv` whose groups hold one input channel each runs the depthwise
    kernel, which repeats each input plane when a group has several
    outputs. Other groups run one convolution each, joined along channels.
    The depthwise kernel has no derivative, so such a model imports for
    inference.
  - `ConvTranspose` takes per-axis strides, padding that differs between
    the sides, `output_padding`, `output_shape`, `auto_pad` and groups.
    Dilation is refused.
  - `Resize` covers the spatial axes in nearest, linear and cubic modes,
    every coordinate transform but `tf_crop_and_resize`, `exclude_outside`,
    `antialias`, `axes` and `keep_aspect_ratio_policy`. Each resized axis is
    a constant interpolation matrix applied by a matrix product; an axis
    that only repeats pixels whole times repeats them instead.
  - `TopK` takes up to 64 elements along any axis of up to four, largest or
    smallest, sorted, ties to the lower index.
  - `GridSample` samples NCHW bilinearly or at the nearest pixel, a half
    rounding to even, with zero or border padding. Cubic sampling and
    reflection padding are refused.

- `TuningKnobs::prefer_matmul` names a dense-product path
  (`kernels::matmul::Path`, now public) for session construction to try
  first wherever that path admits the product, as
  `CompileOptions::prefer_attention_grad` does for attention gradients. A
  test sweep generated from the kernel families uses it to run every path a
  device has against the reference at that path's own tile edges. Left
  unset, nothing changes.

- A cache write stays between the readers of the cache it was given and the
  readers of its result. `cache_write` and `cache_write_prefix` replace their
  cache in place, and a graph that also read that cache, such as
  `add(cache, relu(x))` beside the write, saw the new row. An add of the
  updated cache fused into an `RmsNorm` emitted ahead of the write read the
  old one. Emission, scheduling, prepared stages and dispatch fusion now keep
  each read on its side of the write. A graph that no order satisfies fails to
  compile and names `Graph::materialize`: the replaced cache as a graph
  output, a node that reads it and also depends on the result, or a second
  write to it.

- Measured construction qualifies the ordinary program before it prepares
  anything else. `build_measured` used to extract the other graph forms, lay
  out their derivatives, lower them and probe the device's matrix arithmetic
  before its first trial. A search limited to one program paid for all of
  that: 11.3 ms of preparation against 1.0 ms with `max_graphs = 1` on a
  six-layer 32×32 product chain, and 0.9 ms for both now. A deadline that ran
  out during preparation returned an error and no session. The ordinary
  program is now lowered, run and qualified first, whatever the deadline, and
  the alternatives are prepared when a second program is about to be
  measured. A search that stops at the ordinary program reports one graph
  form and no unsupported arithmetic, and
  `BuildSearchReport::preparation_time` counts both steps.

- A GPU observation that failed no longer counts as a result. The ordinary
  cooperative-matmul probe compared each element with "error above the
  tolerance", which NaN never is, so a kernel that produced NaN qualified;
  the probe now starts from NaN-filled output and passes only elements within
  the tolerance. A probe whose submission the device does not finish fails.
  Program search and `save_checkpoint` stop with an error when a wait fails or
  returns early, where they used to time, qualify or serialize whatever the
  buffers held. `Session::wait` keeps its signature and now logs such a wait
  as an error.

- Three entry points now do what they say. `Eager::eval` keys its cached
  session on the graph's contents; it used to key on the node count, so a
  second graph of the same size got the first one's answers. The NNEF
  importer applies `transpose` at every rank up to four, with `axes` shorter
  than the rank leaving the remaining axes in place; any transpose that was
  not two-dimensional used to be imported as a relabelled copy. Orders it
  cannot express are refused as unsupported. `build_measured` refuses
  `share_parameters_from`, which it used to accept and then ignore.

- Gradient clipping no longer changes values that are not one parameter's
  own gradient. A gradient that reached its parameter through additions
  alone could be the constant that seeds the backward pass, or a buffer
  shared with another parameter. Clipping scaled it in place, so the
  constant stayed scaled on every later step and a shared gradient could be
  scaled once per parameter. Such gradients are now copied into buffers of
  their own. Plans whose gradients were already exclusive are unchanged, and
  the plan cache format moves to 47.

- `Graph::materialize` of a matmul result keeps its copy. The matmul used to
  absorb the copy as its epilogue, the one fusion that ignored the barrier.

- The ONNX importer reads models with its own protobuf decoder and no longer
  depends on `oxionnx-core` and `oxionnx-proto`, which change to the Business
  Source License from 0.1.8. Initializers become parameters in file order,
  external data is read by offset instead of loading the whole file per
  tensor, and model-local functions are not inlined. An ONNX `Gelu` node
  imports as the exact form unless its `approximate` attribute is `tanh`;
  it was always the tanh form before. Any other value of the attribute is
  refused.

- ONNX convolutional networks import and run. Every ResNet export used to
  panic in `Conv`, whose input and kernel kept their N-D shapes; `Conv`,
  `MaxPool`, `BatchNormalization`, `GlobalAveragePool` and `Gemm` now view
  their operands the way their kernels read them. A convolution's bias is
  added per channel, `BatchNormalization` folds into per-channel constants,
  and `MaxPool` strides default to 1 as the spec says. Windows honour
  `auto_pad` and per-axis padding; grouped, dilated and asymmetrically
  padded windows are refused with an error. `Split` imports, with its sizes
  from an input, the `split` attribute, or `num_outputs`.

- A one-element parameter that the loss does not reach, or that sits behind
  `stop_gradient`, is no longer updated. Autodiff used to mark a missing
  gradient with a scalar zero that the compiler recognized by its size, so
  such a parameter received that zero as its gradient and decayed under
  AdamW. `Graph::param_grads` now names the parameter of every gradient
  output, and only parameters with a gradient have one.
  `Graph::append_param_grads` replaces `append_param_grad_outputs`, and the
  plan cache format moves to 46.

- A step recorded with `Session::record` transforms a 3×3 convolution's
  Winograd weights itself. Recording used to mark that transform as done
  before the caller had submitted anything. After a weight change, the
  session's next `step` then skipped it and convolved with the transform of
  the old weights until the recording ran, or for good when the recording was
  dropped. A second recording submitted ahead of the first had the same stale
  transform. A recording now carries every dispatch of the step and leaves the
  session's own note of kept transforms alone, so an inference step recorded
  for the application runs one weight transform per such convolution each
  time. Steps the session submits itself keep the transform between steps as
  before.

- Whole-program search measures register-blocked attention for forward and backward passes. Eligible programs can use scaled F16 cooperative gradients with F32 accumulation.

- `KernelMemo` revision moves to 19: decisions are now keyed by `(class, initial)`
  with an order-independent set of decided challengers (retaining separate entries
  when distinct challenger subsets disallow a prior winner) rather than by the
  ordered candidate list. Pre-19 memo files are cleanly discarded on load.

- Checked cooperative dense products and convolutions also support native
  8x8x8 F32, F16/F32 and BF16/F32 tiles on Metal. Auto search can qualify these
  reduced multiplication paths on Apple GPUs with F32 storage and outputs.

- `Graph::gelu_erf` builds `Op::GeluErf`, a composite that lowers to one
  pointwise kernel and differentiates from its input alone. Reductions, norm
  gradients and the max-pool gradient size their launches to occupy the
  device. LayerNorm sums with subgroups where the device has them.

- Measured construction automatically considers device-qualified BF16 and rectangular F16
  multiplication for eligible dense products and forward convolutions under
  `CoopPolicy::Auto`, with F32 storage and outputs. Checked rectangular subgroup tiles and dense workgroup tuning remain
  subject to whole-program accuracy and timing gates. Unsupported arithmetic is
  reported and omitted before construction; strict policies keep their F32 paths.

- Reduced matrix products, Winograd products and convolutions run on
  subgroup-tiled cooperative kernels on devices with 32-wide subgroups and
  16x16 F16/BF16 matrices. Convolutions of any window, stride and padding
  gather their operands, and strided input gradients run per stride phase.
  `WorkgroupMatmulShape` gains `subgroup_rows` and `prefetch`,
  `ScalarMatmulShape` gains `vector_fragments`, and the kernel memo revision
  moves to 18.

- Measured construction accepts `BuildSearchOptions::qualification_runs` to
  check repeated executions of each candidate outside timing. Persistent
  writes and representative inputs are restored before every qualification
  run, including final incumbent checks. The default remains one run.
  `final_qualification_runs` independently requests fresh checks of the final
  selected program, with estimated time reserved inside the soft search budget
  and the completed count recorded as `final_qualifications`. Its default of
  zero preserves the existing conditional incumbent recheck.
- Kernel tuning defaults to `TuneStrategy::Race`: parallel compilation,
  shared forward/reverse timing rounds, conservative early elimination and
  finalist-only qualification. `TuneCalibration::Measure` caches
  a bounded machine profile per context to order classes and skip a predicted
  negligible tail. Host races retain an encoder per candidate to avoid
  descriptor-cache churn; finalist selection respects the improvement/noise
  guard instead of ranking insignificant differences. Cached winners no
  longer consume probe slots; memory limits, invalid timings and interrupted
  races remain retryable.
  Comparison scratch limits cover bindings and staging; encoder
  uniform-buffer allowances are reserved on top against device headroom, so a
  class whose buffers fit the default 64 MiB (a 2048³ f32 product) is still
  tuned. Rejected candidates allocate no host encoder. Partial machine profiles can fill
  missing measurements when later calls provide more time or scratch space,
  preserving completed measurements without repeating unchanged allowances.
  Host/GPU timing modes have separate memo decisions.
  `build_measured` measures the profile with its own budget before the first
  trial that probes kernels, reports it, and supplies it to later trials.
  Raced and memoized choices still require whole-program qualification and
  paired timing in `build_measured`; isolated wins do not bypass that gate.
- Native BF16 is available as an explicit graph precision policy on Vulkan and
  Metal devices where Blade reports BF16 storage and 16x16x16, 8x16x16 or 8x8x8
  BF16/F32 cooperative matrices. Conversion and connected pointwise boundaries use two-byte storage;
  dense and convolution products accumulate in F32, preserve F32 master
  parameters and gradients, and split long underfilled products across K.
  Dense BF16 products share the existing matmul groups and bindings. A typed
  checked cooperative kernel variant carries their operand, multiplication and
  output types and K partitions.
  Unsupported devices retain the existing F32/F16 paths because no graph is
  narrowed automatically.
- Dense products with two explicit F16 operands run on the same typed
  cooperative kernel, with F16 multiplication and F32 accumulation, on devices
  with F16 storage and 16x16x16, 8x16x16 or 8x8x8 F16/F32 cooperative matrices
  that keep subnormal F16 operands. A one-time probe per context checks the latter;
  Blade requests SPIR-V denormal preservation where supported. Other F16 left operands and
  reduced addends are rejected at compile time: the ordinary kernels honor
  reduced storage only in B and read them as F32.
- Typed cooperative products take part in bounded kernel tuning. Their types
  are part of the class key. Candidates vary subgroup/workgroup tiles and the
  K partition count within the compiled partial buffer; storage and arithmetic
  never change. Supported devices measure square and rectangular workgroup
  tiles in both orientations, up to 128×256 and 256×128. NN, AT and BT products,
  fused addends and reduced outputs share this path. The existing automatic
  F16 path also measures workgroup candidates without narrowing F32 incumbents.
  Qualification runs on private scratch in the operands' storage types against
  references built from operands rounded to the multiplication type. Classes
  with no applicable challenger are left out before the class limit. The
  kernel memo revision is now 8. Workgroup dimensions, invocations, user and
  reserved shared memory are checked against the device before compilation;
  partial tiles, unsupported devices and incompatible fusions keep their
  existing kernels. Cached automatic choices respect the new session's precision
  policy, while explicit typed graphs retain their arithmetic.
- Dense typed F16/BF16 products with native 16x16x16 matrices share the fast
  FP16 generator's vector staging, 2x2 register tiles and direct F32 output
  stores. Whole-vector bindings and whole native output tiles are checked
  independently; output tails use checked stores in the same generator.
  Incomplete vector bindings, rectangular tiles and implicit-GEMM convolutions
  retain their checked implementation. Pipeline keys include the storage layout,
  and split-K keeps the existing partition boundaries and F32 partials.
- Checked 8x16x16 products keep two accumulators per logical 16x16 tile,
  sharing operand staging and barriers across both halves. This avoids
  repeating the K loop on devices with 32-lane subgroups.
- Measured arithmetic search can replace scalar layouts extracted during the
  same search, retaining split-K partial buffers and reductions. Caller-supplied
  layouts and precision-protected products remain fixed.
- The Blade update conditionally enables Vulkan memory-model emission for every
  shader on devices that advertise it, including existing F32/F16 kernels. The
  matching Naga fork carries the BF16 cooperative-matrix and corrected Vulkan
  memory-model emission work pending upstream integration. Ordinary storage
  accesses propagate at storage barriers, avoiding redundant per-access fences.
  Meganeura's direct Naga use remains dev-only and matches Blade's compiler pin.
- Generated shaders are passed to Blade as WGSL source. Naga remains Blade's
  compiler implementation and a Meganeura dev dependency for shader tests and
  analysis tools, but is no longer part of Meganeura's production API;
  `ShaderModule::module` and `module_to_wgsl` are removed.
- Measured construction starts with a qualified untuned fallback. Its tuned
  version, including persisted kernel decisions, must pass whole-program timing
  before replacing it. Both count toward the program and memory bounds; a
  one-program search returns the fallback. Private probes reserve estimated
  time for warmup, paired timing and qualification within the common deadline.
  Incomplete or late comparisons keep the incumbent. Qualified challengers with
  identical execution plans and submission count skip warmup and paired timing.
  Plan equality includes shader tuning knobs, buffer layouts and constants;
  equal dispatch lists alone must not suppress different attention layouts.
  Attention exploration inherits the incumbent's fusion setting and probes its
  alternate setting when a layout wins, before expanding the remaining pairs.
  This reaches more distinct layouts within the same search bounds.
  The memory bound counts inherited immutable parameters once across the pair;
  written parameters and persistent-state snapshots remain private.
  `build_measured_with_inputs` refreshes representative inputs before every
  execution, for applications that upload inputs before stepping. Upload time
  is recorded outside execution samples, inside the common deadline. The
  existing `build_measured` API keeps inputs resident between steps.
- Scalar convolution tuning measures contiguous and interleaved register-tile
  columns separately for forward, input-gradient and weight-gradient kernels.
  The choice is part of the pipeline key, plan and kernel memo; ordinary builds
  retain contiguous columns. Plan-cache format 26 and memo revision 2 invalidate
  older decisions. `bench_gemv_layout` measures dense GEMV layouts with finite
  independent products and a full f64 output check before and after timing.
- Measured search alternates graph forms with physical choices on the current
  winner, reaching more attention layouts within the program bound. Winning
  choices carry over between axes; remaining interactions follow if the budget
  permits.
- Measured search no longer starts a comparison when even its cheapest recent
  complete comparison, excluding kernel probes, could not finish by the
  deadline: an incomplete comparison cannot select its program.
  `BuildSearchOptions::patience` optionally stops the search after that many
  consecutive trials without a new incumbent. `BuildSearchReport` records
  either stop.
- `KernelMemo` is public. `BuildSearchOptions::kernel_memo` lets searches
  share private kernel decisions, and `KernelMemo::save`/`load` carry them
  between processes. Saves use exclusive adjacent temporary files, so concurrent
  writers cannot truncate one another's saves or unrelated `.partial` siblings.
  Decisions are resumed only on the same engine version, memo revision, device,
  driver and decision policy; budgets do not affect them. A resumed winner is
  still covered by whole-program qualification. Without a memo, each search
  keeps its decisions private, as before.
- Measured-search challengers are constructed on the incumbent's identically
  stored parameters that neither program writes, including fused weights with
  matching derivation recipes, instead of allocating and zeroing private copies.
  The new `Session::inherits_parameter` tells an initializer which uploads it
  can skip. Writing an inherited parameter writes the incumbent's storage, so
  initializers must keep writing the same values for every candidate.
- Sessions on one GPU context share compiled pipelines with identical
  generated WGSL, entry point and binding layout, and the last user destroys
  each pipeline. A measured-search challenger now compiles only the kernels
  that differ from the live incumbent's. The cooperative-matrix self-test
  runs once per context and configuration, not once per session. Session
  construction compiles its distinct pipelines on up to eight threads.
- Measured builds qualify a program once before timing it, instead of up to
  four times per trial. The check before kernel tuning runs only when kernel
  classes remain to be probed. The check after measurement runs only for a
  winner. The incumbent is requalified once before construction returns, and
  only if a challenger ran after its own check, not after every trial.
  `BuildSearchTrial::qualifications` and
  `BuildSearchReport::final_qualification_time` record the checks.
- Native16 f32 GEMM keeps K-split boundaries independent of staging width.
  A wider staging tile masks its final half tile instead of moving terms
  between partial sums. This preserves reduction order when tuning staging
  and prefetch, avoiding amplified rounding changes in later f16 attention.
- Measured builds retain native16 f32 attention forward, dQ and dK/dV as
  independent egglog implementation alternatives on supporting devices.
  Selection uses the existing numeric qualification and whole-program timing;
  ordinary builds and precision policies keep their previous choices. Forward
  supports power-of-two heads from 16; backward initially covers 64-wide heads
  with at least 128 rows on each side. Native8 and f16 kernels remain available.
  Plan-cache format 23 rejects reuse by readers that always generate native8
  for f32 attention gradients.
- Devices with native 16x16 f32 cooperative matrices (MI300X on RADV) run
  aligned f32 products on 64-row tiles shared by four subgroups, split
  along K when the output alone cannot occupy the device. Tuning retunes a
  split's tile shape and partition count together with its SumRows. Dense
  f32 GEMVs from 512 columns up group adjacent output columns on these
  devices by default, and `GemvShape::column_groups` also accepts 2.
  Inputs whose allocation a cooperative tile pads accept their logical
  size. Plan-cache format 22.
- `Graph::gelu_erf`: the exact GELU, `x·(1 + erf(x/√2))/2`; `Graph::gelu`
  stays the tanh approximation. The Whisper encoder and the `sd_unet`
  feed-forward now use the exact form, so their outputs and benchmark
  workloads change.
- `normalize_inner_sum` computes as its decomposition does, forward and
  gradient, so the fused and explicit graphs agree bit for bit on lavapipe
  as well.
- Tuning treats disjoint slices of one allocation as separate bindings,
  and the cooperative probe at session start no longer reads mapped
  memory back on the CPU.
- Blade is pinned to `96c1dc7`. Vulkan devices with `shaderFloat16` but no
  f16 cooperative matrix (MI300X on RADV, lavapipe) now get the 16-bit
  storage features that f16 shaders declare, and descriptor sets are reused
  across recordings instead of being reallocated. A Vulkan device must now
  offer both 16-bit storage features for f16 cooperative shapes to be
  reported.
- Kernel families (`kernels`): interchangeable implementations of one
  computation, each declaring what it admits on a target and why it
  declines, with a fallback that admits every supported problem. Attention
  backward is the first: `ShaderEntry::AttentionGrad` carries the part
  (dQ or dK/dV) and path (f32 or f16 cooperative, flash or rowwise) in
  place of eight entries, and one selector replaces the per-part
  promotion logic. Profile and pipeline names read
  `AttentionGrad(dQ-flash)`, `AttentionGrad(dKV-cooperative-f32)` and so
  on. Plan-cache format 21. `CompileOptions::prefer_attention_grad` tries
  one path first wherever it admits the problem, and the oracle suite runs
  every path on shapes spanning each one's admission edges.
- Dense matrix products are the second kernel family: session
  construction picks cooperative, 32-wide or compiled tiles through one
  selector with stated reasons, and tuning asks the same family whether a
  cooperative kernel is legal, where the two kept separate copies of the
  alignment, grid and padding checks.
- Convolutions are the third: the compiler's register-tile choice and
  session construction's cooperative promotion live in one module, and
  promotion states why it declines. Selection is unchanged.
- Measured training builds explore independent scalar dQ and dK/dV layouts
  through egglog, interleaved with graph alternatives under the existing
  search bounds. Each dispatch and pipeline key retains its extracted EPT
  cap. Plan-cache format 19 records these layouts.
- Batch scalar attention-gradient reductions across query/key tiles, reducing
  workgroup synchronization while preserving f32 arithmetic and mask bounds.
  [Repeated Intel measurements](docs/gpu-gap-2026-10.md) reduce Whisper-tiny
  training time by 35.5% and SmolLM2-135M training time by 12.5%.
- `Graph::biased_attention` and `Graph::biased_cached_attention`: softmax
  attention with an additive bias per head, query row and key (T5 relative
  positions, ALiBi), a configurable logit scale, and full, causal or cache
  masking, lowered to one fused kernel for heads up to 512 wide.
- Building blocks in `graph::helpers`, spelled in primitives, for audio and
  sequence models such as Lyria: `elu`, `crop_2d`, `pixel_shuffle_w`,
  `dilate_w`/`dilate_h`, `upsample_nearest`, `conv_transpose_2d` (PyTorch
  kernel layout, separate strides, through the forward convolution),
  `t5_relative_bias` and `t5_relative_bias_cached` (with `t5_bucket`).
  New primitives `to_u32` and `constant_u32` drive gathers by computed or
  constant indices.
- Ops are classified as primitive, composite or private (`Op::class`).
  Every composite has a decomposition into primitives (`Graph::decompose`),
  and optimized builds recognize decompositions again (`Graph::recompose`),
  so a model spelled in primitives builds the plan of the model written
  with composites. Composites a graph names stay as written. Inference
  builds recognize every composite; training builds only a list of those
  whose gradient is verified to be exactly their decomposition's
  (`Graph::recompose_for`), leaving the losses, the inference-only
  attention forms and RoPE with dynamic positions in primitives
  (`Graph::decompose_for` shows a graph as a build in a mode treats it);
  builds with the optimizer off recognize nothing, so they run the
  primitives.
  Recognition matches whole templates exactly, comparing attributes by
  their bits. Tests hold every composite, every model builder, every GGUF
  architecture and the ONNX fixtures to the same dispatches
  (`ExecutionPlan::dispatch_inventory`) and the same values flowing between
  them (`ExecutionPlan::dataflow_digest`), compare each recognized
  composite's gradient with its decomposition's, and compile plans without
  a GPU (`compile_plan`).
- Equivalent spellings build one way: full, cross and multi-head attention
  share a lowering, a sliding window spanning the sequence is causal
  attention, and upsample and per-channel gate attributes that do not
  change the result take one canonical value.
- `MulPerChannel` has a gradient. Its lowering, and `AddPerChannel`'s,
  process every element of a tensor of any rank.
- `CausalAttentionRoPE`, which nothing builds, is a private fused op.
- A primitive op set (`Op::is_primitive`) that model builders can rely on,
  with new primitives `max_inner`, `sqrt`, `rsqrt`, `add_scalar`,
  `broadcast_to` (NumPy broadcasting at equal rank, up to 4) and
  `exclusive_cumsum`, and a gradient for `clamp`.
  `Graph::decomposed_softmax` and `Graph::decomposed_rms_norm` and
  `Graph::decomposed_layer_norm` are written in primitives only; builds
  recognize them as the fused `Softmax`, `RmsNorm` and `LayerNorm` kernels,
  so they reach the same plan-level fusions as the named ops. Norms written
  with `x / sqrt(variance + eps)` are recognized as well.
- The ONNX importer accepts decomposed exports instead of rejecting them:
  `Sqrt`, `Exp`, `Tanh`, `Pow` with a constant exponent, and last-axis
  `ReduceMean`, `ReduceSum` and `ReduceMax` map onto primitives, and binary
  ops follow NumPy broadcasting along each axis and fold scalar constants.
  RMSNorm, LayerNorm and softmax written this way build as the fused
  kernels. Incompatible shapes are load errors rather than panics or wrong
  results.
- New primitives `erf`, `batch_matmul` (with `_at`/`_bt` forms for its
  gradient) and `permute` (rank at most 4). The ONNX importer uses them to
  load transformer layers in the form PyTorch's exporter writes: N-D
  `MatMul`, any `Transpose`, `Slice` and `Concat` on any axis, `Erf`, and
  masks, rotary tables and biases broadcast along trailing axes. Reshape
  honors `0` dimensions and shape constants. `tests/fixtures/onnx` holds
  BERT- and Llama-style layers authored node by node in that form (not
  produced by the exporter itself), with outputs from ONNX's reference
  evaluator; they run on the GPU and build their norms, softmax and SwiGLU
  as fused kernels.
- The ONNX importer folds shape arithmetic (`Shape`, `Gather`, `Concat`,
  `Unsqueeze` on constants), so exports with dynamic axes load; reads
  `Squeeze`/`Unsqueeze` axes from inputs as opset 13 writes them, inserting
  several unsqueezed axes in output order and squeezing only the named
  ones; and expands broadcast axes with `Expand`, as grouped-query
  attention's `repeat_kv` does, in one broadcast. A `Gather` that is neither foldable nor a
  table lookup by U32 indices is a load error rather than a panic.
- Shaders keep every read inside its buffer themselves, since they compile
  without bounds checks: tile loads of the scalar, quantized, cooperative,
  convolution and Winograd matmuls clamp the index of lanes outside the
  matrix (reading past the end crashed software Vulkan); token ids, gather
  indices and cache positions past their table or cache stay inside it,
  bounded by row counts passed in the kernels' parameters; and buffers are
  allocated in whole 16-byte vec4s.
- The new elementwise primitives (`sqrt`, `rsqrt`, `erf`, `sin`, `cos`,
  `add_scalar`) and `max_inner` refuse storage other than F32 at
  construction instead of relabeling it.
- Concatenation, split, convolution, group norm and upsample gradients
  size their operands by element count, so operands of any rank
  differentiate; permute and broadcast gradients accept a gradient that
  arrives through a view.
- Keep scalar consumers of cooperative attention staging in f32. Check
  forward, dQ and dK/dV workgroup storage against the selected device's limit
  and include that limit in plan-cache compatibility.
- Reject malformed ONNX field lengths and reversed NNEF body delimiters;
  retain importer fuzz regressions and check RoPE dimensions before narrowing.
- Fail when a requested GPU cannot be opened. Share GPU contexts across
  test sessions and model generators to avoid exhausting driver resources.
- Compare windowed profiling results with a finite-value tolerance.
- Centralize contraction dimensions, quantized block geometry, attention
  uniforms and mask ranges. Move scheduling into the compiler and separate
  emission, binding, transfers and kernel generation into modules.
- Restore the flat dispatch representation and exhaustive shader binding.
  Cache format 18 rejects older schemas before decoding the execution plan.

- `optimizer_memory::optimizer_clipping_and_diagnostics_ignore_poisoned_allocation_padding`
  compared `f32` results for bit equality across allocation paddings, which
  failed on rounding rather than on a defect. Padding cannot reach the
  arithmetic — every optimizer, clip and accumulation pass bounds its loops by
  the segment table's logical length — but it can permute the order in which
  f32 values are summed, and the LaProp plus adaptive-clip path reduces a
  workgroup-sized tree whose lane occupancy follows the tile layout. Both
  observed values sit within one ULP of the exact f64 result. The test now
  compares with a `1e-5` relative tolerance, which still separates rounding
  from a real poison leak by about five orders of magnitude.
- Adam's bias correction is computed on the host. `adam.wgsl` used to raise
  `pow(beta, step)` once per parameter element — four transcendental ops per
  element, per step, for a value that is uniform across the whole dispatch
  and constant for the step. The uniform now carries `1 / (1 - beta1^step)`
  and `1 / (1 - beta2 ^ step)`, which also keeps one rounding for the whole
  step instead of one per thread.
- Check the test harness itself. `smoke::harness_manifest` walks the `mod`
  graph from the `[[test]]` targets and fails when a file under `tests/` is
  unreachable or a `mod` names a file that is not there. `outline_optimize`,
  `profile_windows` and `resnet_correctness` each carried real assertions
  and none of them was compiled. The two PyTorch-parity tests that compare
  against a gitignored fixture are now `#[ignore]`d instead of returning
  early, so a run without the fixture reports them as not-run rather than
  green.
- Move the lint contract from `lib.rs` to `[lints]` in `Cargo.toml`, add a
  `clippy.toml` with the two thresholds the codebase overrides, and drop 24
  per-function `#[allow(clippy::too_many_arguments)]` attributes that the
  crate-level allow already covered.
- `Session::record` puts a step — inference, or training with its optimizer
  update — into a caller's command encoder instead of a submission of its
  own; the encoder must use automatic barriers.
  `Session::track_submission` lets `wait`, uploads, readbacks and drop wait
  for the caller's submission.
- Fix wrong training gradients: scalar attention backward dropped every
  dimension past 63 for heads wider than 64 on sequences shorter than the
  flash block; LayerNorm weight gradients for two or three rows kept only
  the first row and wrote past the output; MaxPool2d backward spread
  gradients evenly over the wrong elements instead of routing them to each
  window's maximum (ResNet's stem); BCE produced NaN once a sigmoid
  saturated; GroupNorm backward derived its variance by cancellation.
  The plan cache format is bumped so stale plans are rebuilt.
- Fold uniform constant tensors into pointwise kernels, take the ReLU mask
  from its output, and read biases through broadcast loads, so bias adds
  fuse with their activations and backward passes stop reading
  activation-sized constants.
- Spread global and adaptive gradient clipping, and large whole-tensor sums,
  across many workgroups instead of one per tensor.
- Reduce per-channel bias gradients in place instead of transposing them,
  compute GroupNorm backward statistics once, share attention's dot(dO, O)
  between dQ and dK/dV to preserve parallel execution, fold row blocks in
  norm weight gradients, pool wide planes with a workgroup each, tile
  transposes, and read the logits twice rather than three times in cross-entropy.

- Search matrix tiles, K staging, unrolling and split-K as e-graph alternatives,
  preserving logical fusion choices and qualifying complete implementations.
- Use one egglog rewrite engine and calibrated whole-program search instead of live attention/submission retuning.
- Broadcast scalar gradients directly and eliminate single-row RoPE at static position zero.
- Fix split-attention partial indexing and clear empty splits when reusing a KV cache.
- Measure mapped versus staged readback per allocation and size; reuse bounded staging for faster CPU reads.
- Include reduced-storage dense matmuls in scalar-tile tuning, keeping weight decoding and validation unchanged.
- The codegen debug hooks are parameters, not process state. WGSL dumping
  resolved `MEGANEURA_DUMP_WGSL` into a `SessionOptions::wgsl_dump_dir`
  that each session's pipeline layer owns; every module it compiles (the
  standard, coop, weighted, epilogue-fused and scheduled forms, plus the
  tuner's candidates) is written there, each file naming the shader and a
  content hash. Matmul schedules are now measured e-graph alternatives,
  not environment switches. The profiler state is armed once — by
  `init` or by GPU-context initialization — instead of being lazily
  conjured on first use, and `default_gpu_context` returns a fresh
  context per call rather than a hidden process-global first-device
  cache.
- The environment is resolved once: `src/config.rs` is the only place that
  reads `MEGANEURA_*` variables, and its product is configuration — it no
  longer modifies the process environment. The one boolean decoding rule
  is a pure function under test, so the config tests don't flip env vars.
  `MEGANEURA_OPTIMIZER` configures graph rewriting;
  `MEGANEURA_DEVICE_PARAMETERS` / `MEGANEURA_REUSE_UPLOAD` are
  `SessionOptions` fields. Current controls are registered and documented in the
  README; an unknown `MEGANEURA_*` name warns instead of panicking.
- First-party model configs drop their prefixed names — `SmolLM2Config`,
  `SmolVLAConfig`, `SmolVLM2Config`, `SDUNetConfig` and `WhisperConfig`
  are simply `Config` in their modules, so `use
  meganeura::models::smollm2::Config` reads on its own.
- The optional weight-download feature is named `hf-hub` after its
  dependency rather than the generic `hub`.
- GGUF is now a model format, not just a weight container. `load::gguf`
  reads the architecture description into a `ModelConfig`, builds the graph
  it implies, fills it from the file's own tensors, and tokenizes with the
  vocabulary the file embeds — so `load_gguf(path)?.generator(2048)?` is
  everything between a `.gguf` and generated text, with no `tokenizer.json`
  and no hard-coded dimensions. See `examples/gguf_generate.rs`. This lives
  behind the new `gguf` cargo feature; nothing is on by default, so a
  pinning embedder chooses `--features gguf` (and optionally `models`)
  and the loader pulls no external dependency of its own. First-party
  model definitions moved behind a new `models` feature the same way.

  The llama family (also Mistral, SmolLM2, TinyLlama), Qwen2, Qwen3, Gemma,
  Gemma2, Gemma3 and Phi3 build from one parameterised decoder; the enum
  records only where a family departs from the llama shape — Qwen3's
  per-head Q/K norms, Gemma's scaled embeddings and `1 + w` norm weights and
  second pair of norms, Gemma3's five-local-to-one-global window pattern and
  its separate RoPE base for the local layers. An architecture whose graph
  cannot be expressed *exactly* is refused by name rather than approximated,
  since a subtly wrong decoder still emits fluent text: partial RoPE
  (`rope.dimension_count < head_dim`, as Phi2 uses) needs a strided split
  with no op behind it, and Gemma2's `attn_logit_softcapping` has no
  parameter on the cached attention ops. Final logit softcapping *is*
  applied, being expressible after the head. The alias list is deliberately
  short for the same reason — a family mapped onto a graph that is merely
  close to its own would load without complaint and decode wrongly.

  Llama's Q and K are un-permuted on load. GGML has two RoPE conventions,
  and llama.cpp's converter permutes those two weights into a llama GGUF so
  that GGML's *interleaved* rope reproduces what HuggingFace's *half-split*
  rope would have done. Meganeura's RoPE is the half-split one, so the
  permutation has to come back out; leaving it in is not a crash but fluent,
  wrong text. Every other family here converts unpermuted.

  Phi's packed tensors are sliced rather than refused: `attn_qkv.weight`
  backs three projections and Phi3's double-width `ffn_up.weight` backs two.
  Rows are output features and GGUF blocks along the other axis, so a row
  range is a contiguous run of bytes whatever the encoding — and both the
  slice and the un-permute happen in GGUF's own layout, where one rule
  covers every format, rather than after packing into Meganeura's, where
  Q4 keeps block headers in a region of their own.

  Biases are optional. Qwen2 biases Q, K and V but leaves the attention
  output unbiased, and requiring all four rejected every real Qwen2 file; an
  absent bias is a zero bias, which is the graph without the add.

  Gemma norm weights are loaded exactly as written. They are trained centred
  on zero and applied as `1 + w`, but llama.cpp's converter already folds
  the one in, so the file holds the applied scale; shifting again would turn
  a trained zero into two rather than one.

  RoPE position scaling is refused rather than dropped. A file declaring
  `rope.scaling.*`, the legacy `rope.scale_linear`, or carrying a correction
  tensor (Llama 3.1's `rope_freqs.weight`, Phi3's long-context factors) is
  not a plain-RoPE model however ordinary its architecture name looks, and
  reading the base while ignoring the scheme rotates every position wrongly
  while still producing fluent text.

  `tokenizer.ggml.pre` selects the pre-tokenizer, because
  `tokenizer.ggml.model = gpt2` names the merge algorithm and not the rule
  that decides where merges may apply. Llama 3, Qwen and SmolLM all declare
  `gpt2` and split differently — `1234` is one pre-token under GPT-2,
  `123|4` under Llama 3 and `1|2|3|4` under Qwen2 — and merges cannot cross
  a boundary, so the merge list cannot repair the wrong rule. Four rule sets
  are implemented against llama.cpp's own `regex_exprs`; any other
  identifier is refused by name, `default` included, since it is its own
  cascade rather than a synonym for `gpt-2`.

  SentencePiece score ties merge the leftmost pair, matching GGML's
  `llm_bigram_spm` comparator — `Iterator::max_by` keeps the *last* maximum,
  so with `ab` and `bc` scored alike, `abc` would otherwise tokenize as
  `[a, bc]` instead of `[ab, c]`.

  Text generation continues rather than restarts. A generator keeps its KV
  cache between calls, so a second `generate` encodes without the
  vocabulary's BOS — re-applying the policy planted another one mid-sequence
  — and a token the streaming callback has already been shown is committed
  before returning, so cancelling leaves the same state as stopping at
  `max_tokens`.

  One graph shape serves prompt and decode: a block of `block_size` token
  slots of which `valid` are real, starting at `position`, which is what
  `rope_dynamic_offset` and `cached_block_attention` already assume.
  `prefix_last` narrows to the one row that can predict before the output
  head rather than after, so the widest matmul in the model runs once per
  step instead of `block_size` times.

  Two sessions are compiled from it, differing only in `block_size`,
  because a single-row matmul takes the tuned K-split GEMV where a block of
  rows takes the tiled matmul. They are not two copies of the model:
  `share_parameter_from` aliases buffers rather than copying, so the
  weights are stored once and the K/V caches are literally the same
  buffers — a prompt the prefill session processes is already in the cache
  the decode session attends over, with no handoff. `tests/gguf_model.rs`
  pins that: feeding a prompt as one wide block and a token at a time must
  reach the same logits.

  The embedding table is dequantized to f16 whatever the file stores,
  because the gather has no block-quantized variant and a tied head reads
  the same tensor through `matmul_bt`, which block formats cannot serve
  either. It is also the one tensor read in GGUF's own row order rather
  than transposed, hence `GgufTensor::to_f32_rows` alongside `to_f32`: a
  lookup table is a list of rows and is already oriented, where a
  projection weight is a matrix and is not. Every other quantized weight
  keeps the file's own block encoding.

  The tokenizer is implemented here rather than delegated, because
  `tokenizers` is a dev-dependency on purpose — it pulls `onig`'s C library
  through every cross-compile. Both GGUF models are covered: BPE (`gpt2`)
  recodes into GPT-2's printable byte alphabet and merges by merge-list
  rank, and SentencePiece (`llama`) merges by score with `<0x..>` byte
  fallback. The GPT-2 pre-tokenizer pattern is a hand-written scan; std's
  `char::is_alphabetic` and `is_numeric` carry the real Unicode tables, so
  the character classes are not ASCII approximations. End-of-generation is
  a set rather than one id, since an instruction-tuned model ends its turn
  with `<|im_end|>` or `<|eot_id|>` rather than the declared EOS.

- Flash-decoding split-K for cached-block attention (`max_seq > 64`):
  the KV range splits across workgroups per head, each running its own
  online softmax over 32-token chunks, and a combine kernel merges the
  partials into the output. The single kernel's reduction rounds grow
  linearly with kv_len — at a 512-token context that was 85% of decode
  time — while the split form stays flat, matching llama.cpp's
  context-insensitive decode. Gemma 4 tg512 goes from 35 to 125 tok/s.
  Short contexts keep the fused single dispatch, whose per-token loop
  already fits one reduction round.
- RmsNorm with its consumer's residual add fused into one dispatch
  (`ShaderEntry::RmsNormAdd`, selected automatically by
  `fuse_rmsnorm_into_add`). The post-norm of every transformer block feeds
  a residual add; the fused kernel computes the same values without a
  dispatch and a round trip between them. Gemma 4 decode drops from 740 to
  635 dispatches.
- Cached-block attention processes its KV range in 16-token masked
  reduction rounds instead of full tiles plus a per-token remainder loop.
  A ragged tail costs one round instead of six barriers, and long
  contexts halve the round count outright. A subgroup-add form of the
  score reduction was measured and rejected: the wave's cross-lane adds
  cost more than the barriers they remove at a 64-thread workgroup.
- Gemma 4 GGUF text decode (`examples/gemma4.rs`). Pull a GGUF from
  HuggingFace, load it into Meganeura and llama.cpp, and compare decode
  throughput. GeGLU packing uses the same HorizontalConcat as SwiGLU.
  RmsNorm folds into packed GEMVs; `tune_with` searches that kernel,
  including vocab-width Q8 GEMV whose N/4 workgroups exceed the portable
  65535 minimum. Default comparison uses `set_submission_chunks(1)`.
- Quantized activations for packed GEMVs, following llama.cpp's
  `vec_dot_*_q8_1` kernels. A model that ships quantized weights now
  decodes with quantized (Q8_1) activations by default — for GGML Q4_0,
  Meganeura Q8 and the K-quants Q4_K/Q5_K/Q6_K/Q3_K, the formats with a
  kernel layout for it. `CompileOptions::quantized_activations` stays as
  an explicit opt-out because this changes results; tuning may reshape the
  selected kernel but never flips it. Where the device reports
  `shader_integer_dot_product` the four-byte dots are the hardware
  `dot4I8Packed` (DP4A) instruction; other devices run an exact scalar
  expansion of the same arithmetic. An RmsNorm before the GEMV folds into
  the same kernel, keeping one fewer dispatch than the unfused form.
- Native, load-only GGML Q4_0 storage (`DType::Q40` and
  `Graph::parameter_q40`) removes the host repack and stores 4.5 rather than
  5 bits per weight. Q4_1 continues to use Meganeura's existing Q4 layout.
- K-split GEMV now supports 32/64/128/256-thread tree and subgroup reductions
  across plain, fused-add, transposed, f16 and packed-weight kernels.
  `Session::tune_with` searches the shape for GEMV, including reduced-storage
  weights; `CompileOptions::gemv_shape` pins one for reproduction.
- Structured profiles split plans larger than Blade's timestamp budget into
  complete replay windows and stitch per-dispatch samples. The schema is now
  version 2, failed captures restore unprofiled execution, and Blade is pinned
  to resolve after waiting and tolerate Vulkan calibration skew.
- GGUF weight import (`load::gguf`). Reads the container's metadata and tensor
  inventory, and resolves GGML's block encodings into Meganeura's at load time.
  `Q4_1` and `Q8_0` repack losslessly for `set_parameter_packed` — GGML
  splits a block's nibbles across halves and interleaves each block's header
  with its payload, where Meganeura pairs adjacent nibbles and keeps headers
  in their own region. (`Q4_0` repacked here too until it gained native
  storage, above.) The block *order* already agreed, since packing
  performs the `[K, N]` transpose that GGUF's layout implies. See
  `examples/gguf_info.rs`.
- Native GGML K-quant storage: `Q4K`, `Q6K`, `Q5K` and `Q3K`, each with a
  `DType` and a `Graph::parameter_q*k` constructor. Superblocks are stored
  byte-for-byte as GGUF writes them, so loading copies nothing and the tiled
  matmul and K-split GEMV shaders decode them directly. The weights of a
  `Q3_K_M`, `Q4_K_M` or `Q5_K_M` file now load without a requantize. This is
  weight-format support, not a GGUF model builder: `Q2_K` and `Q8_K` are
  still unread, and quantized embedding tables have no gather variant.

  Q4_K reads 10% less weight data than Meganeura Q4 (4.5 bits/weight against
  5.0), because it quantizes its own sub-block scales to 6 bits instead of
  storing an f16 pair per 32 elements. Q6_K replaces what would otherwise be
  Q8_0 for high-precision layers, at 6.56 bits/weight against 9.0 — 27% less.
  Both remove a dequantize/requantize round trip that measured ~3% peak error
  on Q4_K: quantizing an already-quantized weight roughly doubles the error,
  since each stage contributes its own half-step.

  Q5_K is Q4_K plus one bit: the 5-bit quant is the nibble with `qh`'s bit
  for that sub-block contributing 16, at 5.5 bits/weight. Q3_K is the
  smallest at 3.44, and the only one whose high bit is *inverted* — a clear
  `hmask` bit subtracts 4 — with its own 6-bit scale shuffle rather than
  `get_scale_min_k4`.

  Q6_K's 210-byte superblocks and Q3_K's 110-byte ones are not whole numbers
  of words, so they alternate word alignment and the shader reads every field
  byte-addressed; buffers get a zero-padded tail while the superblocks stay
  verbatim. Q4_K (144) and Q5_K (176) need no tail.

  Block scales decode with `unpack2x16float`, so subnormals survive — an
  imported `0x0100` is 2^-16, an ordinary f32, and the hand-assembled
  decoder this replaces folded it to zero and erased the block. Needs
  Blade's `SHADER_FLOAT16_IN_FLOAT32`, hence the dependency bump.

  A GGUF file is mapped once and shared: tensors index ranges of that
  mapping rather than owning copies, and `to_packed` borrows it for the
  K-quants. `load_gguf` does not `read()` the file into a heap buffer;
  pages fault in when a tensor is first touched. `load_gguf_bytes` and
  `load_gguf_shared` still own an in-memory copy for tests and embedded
  payloads.

  These are the first load-only formats: no K-quant encoder is implemented
  here, so they only ever arrive already packed. `set_parameter` rejects
  such parameters and points at `set_parameter_packed`, and
  `generate_module_weighted` asserts rather than falling through to an f32
  shader for a group with no K-quant variant. Packed SwiGLU `gate+up`
  fusion restages the derived concat from those uploads: Q4 merges its
  split header/nibble regions, and the native K-quants concatenate
  unpadded superblocks so a per-source word-alignment tail never lands
  between two sources' blocks — two Q3_K `[256, 1]` sources pad to 112
  bytes each but the combined parameter is 220, not 224.
- `matmul_bt` now rejects block-quantized weights. Their blocks run along
  the parameter's first dimension, which is N for a transposed B, while
  every packed decoder indexes along K — so the kernels that served this
  returned plausible but wrong numbers. The same refusal covers
  `FusedMatMulBTAdd` (greedy `Add(MatMulBT, ?)`) and store-side epilogue
  codegen, which previously compiled a quantized BT kernel after Relu
  fusion. f16 is unaffected, being an elementwise cast rather than a
  block layout.
- Autotuning searches shape-specialized scalar convolutions and K-stage sizes
  for forward and both gradients; unused candidates are released after search.
- Store-side unary epilogues (Relu/Sigmoid/Silu/Neg) now fuse into F16/Q4/Q8
  tiled matmuls instead of running as a separate dispatch. The epilogue does
  not inspect B, so the packed-weight kernels reuse the same `$STORE_BODY`
  hook. Cooperative matmuls stay out.
- Q4 tiled staging unpacks eight nibbles from one data word and reuses the
  block `(d, m)` header, replacing eight independent `dequant_q4` calls. GEMV
  keeps the scalar helper; `MatMulGemvBT` stays off Q4.
- Fixed a 4× over-dispatch: a matmul demoted to 32×32 tiles by the occupancy
  pass kept a 64×64 epilogue shader, so three quarters of its workgroups
  bounds-checked their way to writing nothing. The epilogue pipeline is now
  generated for the dispatch's own tile geometry, staging maps included, and
  the tile is part of the pipeline key.
- A dispatch with a fused epilogue no longer pulls the small-tile or
  weighted kernels into the compile set. Variant selection resolves the
  epilogue first, so those modules could never be selected and were built
  and kept for nothing; groups that also hold an unfused dispatch still get
  them from it.

# v0.3 (8 Sep 2026)

## Inference & models

- Qwen3 example, F16/Q4/Q8 weight storage, and sharded SafeTensors loading
- Q4 projections for SmolLM2 prefill/decode; wider K-split GEMV and RmsNorm fusion
- EfficientNetV2-S feature extractor, depthwise convolution and per-channel ops
- Shared Blade contexts, GPU input/output buffers, external buffer import and
  chunked submissions for renderer integration

## Training

- LaProp, AdamW, adaptive/global gradient clipping and per-parameter learning rates
- Temporal gradient accumulation and multi-input data loaders
- Lazy device-local optimizer moments; batched, host-cached state readback
- Logical-shape checkpoints omit padding and derived Winograd caches;
  formats 1/2 remain readable
- Differentiable row scans, exponential, softplus, normalization and pairwise ops

## Optimizations

- Unified matmul, convolution and attention variants; generated pointwise and
  multi-accumulator reduction kernels with producer/epilogue fusion
- E-graph extraction rewrites the graph, including repeated regions and
  packed SwiGLU; horizontal fusion packs independent same-input matmuls
- Device-local intermediates and lifetime-based buffer aliasing
- Opt-in, state-isolated f32 matmul/convolution tile search with numerical
  qualification, paired measurements and read-optimized private staging
- Parallel GroupNorm, packed narrow reductions and source-parallel scatter-add

## Correctness fixes

- Loss/softmax backward broadcasts use linear storage instead of a dense
  vocabulary-square matrix; fix BCE gradient buffer overrun
- Protect derivative exponent range in automatic cooperative selection
- Fix rewritten graph ordering, partial/batched cooperative convolution,
  mixed-width attention pipelines and scratch synchronization
- Validate checkpoint metadata before writes; preserve logical parameter sizes
  and share derived Winograd caches
- Stage Metal private-buffer access, synchronize uploads and release GPU state

## Infrastructure

- Unified `build(graph, SessionConfig)` and typed compiler/runtime/GPU options;
  environment overrides now require explicit `from_env` opt-in
- Eager graph inspection, named intermediate reads, nonfinite attribution,
  dispatch provenance and structured GPU profiles
- Empty default features; Hub downloads and CPU profiling are opt-in
- Rust 1.92 minimum, published Blade 0.9 and Naga 30 dependencies
- Remove unused Mistral/Phi-3/Gemma-4 builders; replace family-wide
  `TuneOutcome` fields with class/candidate evidence; invalidate old plan caches
- Consolidated regression executables, Rust host coverage and full package
  verification in CI; keep paper artifacts out of the published crate

# v0.2 (14 Apr 2026)

## Inference & models
- Conv2d forward/backward via implicit GEMM (im2col fused into matmul)
- MaxPool2d, GlobalAvgPool ops; GroupNormSilu fused op
- KV cache infrastructure for autoregressive decode
- U-Net, ResNet-50, and Whisper example models
- ONNX and NNEF model loaders
- macOS / Metal support improvements
- Sliding-window attention op for local attention patterns
- Gemma-4 model configs (1B, 4B, 12B, 27B)
- Mistral model configs (7B, Nemo 12B)
- Phi-3 model configs (Mini, Small)

## Training
- Differentiable MultiHeadAttn with GQA and CausalAttention backward
- nn module with Adam optimizer and SGD
- Abs/Log/Recip ops, ScatterAdd, MSE/L1 losses, Embedding backward
- GELU backward, SumRows op for bias/RmsNorm weight gradients
- Weight sharing and checkpointing support
- Metrics callbacks and MemorySummary
- LayerNorm backward (GradW, GradB, GradX)
- FullAttention backward for Whisper training
- Tanh op with backprop support
- Identity op for zero-cost reshape in training graphs
- Whisper encoder training graph helper

## Optimizations
- 4×4 register-tiled matmul: 1.5× faster forward, beats PyTorch inference
- 4×4 register-tiled backward matmuls with fused grad accumulation
- Generalize cooperative matrix for any tile size and precision
- 32×32 small-tile matmul/conv shader variants for low-occupancy layers
- Fuse SGD into step() submission (130ms → 99ms training)
- SwiGLUConcat: merge gate+up into single matmul
- Fused SwiGLU/Silu backward ops
- Fused RmsNorm+MatMul kernel with two-phase dispatch and rsqrt prologue
- Parallelize Conv2dGradWeight and GroupNormGradW shaders
- K-aware coop threshold for high-K backward matmuls
- e-graph: encode full graph with SwiGLU fusion, optimize before autodiff
- Pre-compute barrier group pass names at session creation
- Epilogue fusion infrastructure for matmul dispatch
- CausalAttentionRoPE: fuse RoPE into attention kernel
- BKV=8 tiled attention KV loop and dQ backward kernel
- Parallel prefill for KV-cache SmolLM2 benchmark
- Lower coop workgroup threshold from 128 to 32

## Correctness fixes
- Fix O(rows×cols²) complexity in RmsNormGradW shader
- Fix attention backward precision: store scores, add weight tying
- Fix derived_params lost during autodiff
- Fix GroupNorm grad race condition
- Fix RoPE convention and dispatch ordering
- Fix Adam buffer cleanup
- Fix coop RmsNorm shader: use workgroup reduction, not subgroups
- Eliminate O(N²) score buffer — recompute scores in backward
- Remove coop edge safety check — buffer padding handles all edges
- Various Metal execution fixes

## Infrastructure
- Switch codegen to WGSL templating
- CI latency benchmark with regression detection
- Conv2d split padding into h/w dimensions
- Windows compatibility, automated venv setup
- SmolVLA and SmolLM2 training benchmarks
- Subgroup reference cleanup, link NVIDIA driver bug tracker
- KV-cache decode mode for SmolLM2 benchmark
- Chunk-size flag for SmolVLA training benchmark

# v0.1 (26 Mar 2026)

## Inference & models
- SmolLM2-135M and SmolVLA action expert inference via blade-graphics (Vulkan)
- Vision ops: RoPE, causal/full/cross attention, RMSNorm, LayerNorm, SwiGLU, GELU, Embedding
- Single-pass causal attention (KV computed and consumed in one dispatch)
- HuggingFace SafeTensors model loading

## Optimizations
- Cooperative-matrix 2×2-tile matmul (16×16×16 WMMA, 32×32 output per workgroup)
- FusedMatMulAdd: merges `MatMul + Add` into one dispatch
- SwiGLU elementwise fusion: `silu(gate) * up` in a single kernel
- e-graph (egglog) optimization pass for pattern-driven fusion and canonicalization
- Parallel attention: 64 threads per workgroup (one lane per head dimension)
- Occupancy gate for coop matmul: falls back to scalar tiled path when parallelism is too low (e.g. SmolVLA chunk=50)

## Correctness fixes
- Coop matmul edge-tile corruption: secondary accumulators (acc_01/acc_10/acc_11) now guarded against writing to valid-but-wrong buffer positions when the tile extends past matrix bounds
- Coop self-test fixed (N=16→32) to avoid false negatives that disabled WMMA on working hardware
- Fixed OOB storage buffer reads in tiled matmul shader
- Fixed split-K shader binding crash

## Infrastructure
- Execution plan cache (RON serialization) to skip recompilation on repeated runs
- Perfetto binary trace support (`MEGANEURA_TRACE=path`) with blade GPU timestamps
- Benchmarks: SmolVLA meganeura vs PyTorch ROCm comparison script
- System precondition checks (AC power, GPU busy%, clock speed) before benchmarking
- DataLoader with MNIST IDX parser and mini-batch iteration
- Trainer struct with epoch/batch SGD loop
