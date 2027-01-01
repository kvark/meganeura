use std::fmt;

mod composite;
mod decompose;
mod helpers;
pub(crate) mod key;
mod precision;
pub use composite::OpClass;
pub(crate) use composite::mean_factor;
pub use helpers::{Nchw, t5_bucket};

pub type NodeId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum DType {
    F32,
    F16,
    U32,
    /// Asymmetric 4-bit quantization (Q4_1-style), 32-element blocks.
    /// Each block: 1 f16 scale + 1 f16 min (4 bytes) + 16 packed nibble bytes = 20 bytes.
    /// The `Q4_0` variant name is retained for API compatibility; unlike the
    /// GGML Q4_0 format, this representation stores a per-block minimum.
    Q4_0,
    /// Q8_0: symmetric 8-bit quantization, 32-element blocks.
    /// Each block: 1 f16 scale (padded to u32) + 32 int8 values (8 u32s) = 36 bytes.
    Q8_0,
    /// GGML's Q4_0 — the real one — stored byte-for-byte as it appears in a
    /// GGUF file: 32-element blocks of 18 bytes, holding an f16 `d` and 16
    /// nibble bytes. Value is `d * (q - 8)`, symmetric with no minimum.
    ///
    /// Not to be confused with [`DType::Q4_0`], which despite the name is
    /// Meganeura's own asymmetric Q4_1-style packing at 5.0 bits/weight.
    /// This is 4.5, because a symmetric format needs no per-block minimum,
    /// and it is what a `Q4_0` GGUF actually contains — so loading one no
    /// longer has to rebuild every block into the wider layout.
    ///
    /// GGML splits a block's nibbles across halves: byte `j` holds element
    /// `j` in its low nibble and element `j + 16` in its high nibble, where
    /// Meganeura's own Q4 pairs adjacent elements.
    ///
    /// Load-only, for the same reason as [`DType::Q4K`].
    Q40,
    /// GGML's Q4_K, stored byte-for-byte as it appears in a GGUF file:
    /// 256-element superblocks of 144 bytes, holding an f16 `d` and `dmin`,
    /// eight 6-bit scale/min pairs packed into 12 bytes, and 128 nibble bytes.
    ///
    /// Value is `d * sc_j * q - dmin * m_j` for sub-block `j`, which is the
    /// same `q * scale + min` shape as [`DType::Q4_0`] with the pair derived
    /// per 32-element sub-block instead of stored outright. That buys 4.5
    /// bits/weight against Q4_0's 5.0.
    ///
    /// Unlike every other variant this one is **load-only**: no K-quant
    /// encoder is implemented here, so these weights only ever arrive
    /// already packed. Set them with
    /// [`crate::Session::set_parameter_packed`] from a GGUF file;
    /// `set_parameter` rejects them.
    Q4K,
    /// GGML's Q6_K, stored byte-for-byte as it appears in a GGUF file:
    /// 256-element superblocks of 210 bytes, holding 128 low-nibble bytes,
    /// 64 bytes of high bit-pairs, sixteen *signed* 8-bit sub-block scales,
    /// and an f16 superblock scale.
    ///
    /// Value is `d * scales[i] * (q - 32)` for a 6-bit `q` assembled from
    /// `ql` and `qh`, with one scale per 16 elements. At 6.56 bits/weight
    /// this is the high-precision end of the K-quants, and it replaces what
    /// would otherwise be 9.0 bits/weight in [`DType::Q8_0`].
    ///
    /// 210 is not a multiple of 4, so superblocks alternate between word
    /// alignments and the shader reads them byte-addressed. Buffers are
    /// padded to a word boundary; the superblock bytes themselves are
    /// untouched.
    ///
    /// Load-only, for the same reason as [`DType::Q4K`].
    Q6K,
    /// GGML's Q5_K, stored byte-for-byte as it appears in a GGUF file:
    /// 256-element superblocks of 176 bytes, holding an f16 `d` and `dmin`,
    /// eight 6-bit scale/min pairs in 12 bytes, 32 bytes of high bits, and
    /// 128 nibble bytes.
    ///
    /// [`DType::Q4K`] plus one bit: the 5-bit quant is the nibble with
    /// `qh`'s bit for that sub-block added as 16, giving 32 quantization
    /// levels instead of 16. At 5.5 bits/weight it costs more than
    /// Meganeura Q4's 5.0. Both use 32-element sub-blocks; Q5_K spends the
    /// extra bit on quant resolution while *compressing* its sub-block
    /// scales to 6 bits rather than storing an independent f16 pair.
    ///
    /// Load-only, for the same reason as [`DType::Q4K`].
    Q5K,
    /// GGML's Q3_K, stored byte-for-byte as it appears in a GGUF file:
    /// 256-element superblocks of 110 bytes, holding 32 bytes of high-bit
    /// masks, 64 bytes of 2-bit quants, 12 bytes of packed 6-bit scales,
    /// and an f16 superblock scale.
    ///
    /// Value is `d * (scale - 32) * (q - 4 * (1 - high_bit))` for a 2-bit
    /// `q`, one scale per 16 elements. Note the high bit is *inverted*: a
    /// clear `hmask` bit subtracts 4. At 3.4375 bits/weight this is the
    /// smallest K-quant here.
    ///
    /// 110 is not a multiple of 4, so superblocks alternate between word
    /// alignments and the shader reads them byte-addressed, as for
    /// [`DType::Q6K`].
    ///
    /// Load-only, for the same reason as [`DType::Q4K`].
    Q3K,
    /// Native BF16 storage; arithmetic is widened to F32 except cooperative products.
    BF16,
}

impl DType {
    /// Elements and bytes per quantization block. Tensor allocations pad the
    /// final block to a word boundary; block strides themselves are unpadded.
    pub const fn block_geometry(self) -> Option<(usize, usize)> {
        match self {
            DType::Q8_0 => Some((32, 36)),
            DType::Q4_0 => Some((32, 20)),
            DType::Q40 => Some((32, 18)),
            DType::Q4K => Some((256, 144)),
            DType::Q5K => Some((256, 176)),
            DType::Q6K => Some((256, 210)),
            DType::Q3K => Some((256, 110)),
            _ => None,
        }
    }

    #[track_caller]
    pub fn size_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::U32 => 4,
            DType::Q4_0
            | DType::Q8_0
            | DType::Q40
            | DType::Q4K
            | DType::Q6K
            | DType::Q5K
            | DType::Q3K => {
                panic!("quantized types use block-level sizing")
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TensorType {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl TensorType {
    pub fn new(shape: Vec<usize>, dtype: DType) -> Self {
        Self { shape, dtype }
    }

    pub fn f32(shape: Vec<usize>) -> Self {
        Self::new(shape, DType::F32)
    }

    pub fn f16(shape: Vec<usize>) -> Self {
        Self::new(shape, DType::F16)
    }

    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Allocation size, padded to a word boundary for packed bindings.
    pub fn size_bytes(&self) -> usize {
        let Some((block, stride)) = self.dtype.block_geometry() else {
            return self.num_elements() * self.dtype.size_bytes();
        };
        let blocks = self.num_elements().div_ceil(block);
        (blocks * stride).next_multiple_of(4)
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}<{:?}>", self.dtype, self.shape)
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum PairwiseGradKind {
    DistanceLeft,
    DistanceRight,
    RejectionDirections,
}

/// Which operand of a matrix product is transposed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MatMulTranspose {
    /// `A · B`.
    None,
    /// `Aᵀ · B`.
    A,
    /// `A · Bᵀ`.
    B,
}

/// How outer dimensions map across an [`Op::MatMul`] product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MatMulBatch {
    /// Single 2-D matrix product: `[M, K] × [K, N] → [M, N]`.
    Plain,
    /// Batch-major 3-D product: `[B, M, K] × [B, K, N] → [B, M, N]`.
    Batched,
    /// Interleaved column-block product with `groups` independent blocks:
    /// `[M, G*K] × [G, K, N] → [M, G*N]` (`None`),
    /// `[K, G*M]ᵀ × [K, G*N] → [G, M, N]` (`A`), or
    /// `[M, G*K] × [G, N, K]ᵀ → [M, G*N]` (`B`).
    Blocked { groups: usize },
    /// Indirect batch lookup on `B` via a 3rd `U32` index operand
    /// `ids: [T, S]`: each `(t, s)` multiplies `A` (`[T, K]` when
    /// `!per_slot_a`, or `[T * S, K]` when `per_slot_a`) against slice
    /// `ids[t, s]` of `B` (`slices` slices), producing `[T * S, N]`.
    Indexed { slices: u32, per_slot_a: bool },
}

/// Orientation and fused-addend flag of a 2-D dense matrix product
/// ([`Op::MatMul`] with [`MatMulBatch::Plain`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DenseProduct {
    pub transpose: MatMulTranspose,
    pub addend: bool,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum Op {
    // Leaf nodes
    Parameter {
        name: String,
    },
    Input {
        name: String,
    },
    Constant {
        data: Vec<f32>,
    },
    /// Uniform scalar value broadcast to the node's shape without allocating a
    /// dense host `Vec<f32>`.
    Fill {
        value: f32,
    },

    // Binary
    /// General matrix product (`dot_general`): 2-D (`Plain`), batch-major
    /// (`Batched`), or interleaved column-block (`Blocked`), with optional
    /// transpose on one operand and optional fused elementwise addend (`+ D`
    /// at input 2 when `addend` is true).
    MatMul {
        transpose: MatMulTranspose,
        batch: MatMulBatch,
        addend: bool,
    },
    Add,
    Mul,

    // Unary
    Relu,
    Sigmoid,
    Tanh,
    Neg,
    Abs,
    Log,
    Recip,
    Exp,
    /// The error function, elementwise.
    Erf,
    /// Elementwise sine.
    Sin,
    /// Elementwise cosine.
    Cos,
    /// Convert a `U32` tensor to `F32`, exactly below 2²⁴.
    ToF32,
    /// Convert an `F32` tensor to `U32` indices, truncating toward zero and
    /// clamping negatives to zero.
    ToU32,
    /// Elementwise square root.
    Sqrt,
    /// Elementwise reciprocal square root.
    Rsqrt,
    /// Add a compile-time scalar to every element.
    Offset {
        value: f32,
    },
    /// Numerically stable `ln(1 + exp(beta * x)) / beta`.
    Softplus {
        beta: f32,
    },
    /// Analytic sigmoid derivative for [`Op::Softplus`], preserving the
    /// negative tail and the derivative of one half at zero.
    SoftplusGrad {
        beta: f32,
    },
    /// Elementwise clamp to the inclusive `[min, max]` range.
    Clamp {
        min: f32,
        max: f32,
    },
    /// Multiply every element by a compile-time scalar.
    Scale {
        factor: f32,
    },

    // Reduction
    SumAll,
    MeanAll,
    /// Column-wise sum: `[M, N]` → `[N]` (sum over rows)
    SumRows,
    /// Row-wise sum over the inner axis: [M, N] → [M, 1]  (sum over cols).
    /// Lowers to a schedule-template `ReductionKernel` (per-row reduction),
    /// so the fusion pass can fold a pointwise/gather producer into its
    /// prologue. The differentiable equivalent of `matmul(x, ones[N,1])`.
    SumInner,
    /// Row-wise maximum over the inner axis: `[M, N]` → `[M, 1]`.
    MaxInner,
    /// Columns of the `k` largest values of each row, as exact F32 indices:
    /// `[M, N]` → `[M, k]` (descending, lower-index tie-break). `k == 1` is
    /// `argmax_inner`. A selection has no gradient.
    TopK {
        k: u32,
    },
    /// Backward helper for [`Op::SumInner`]: repeat each `[M, 1]` row across
    /// the inner axis, `[M, 1]` → `[M, N]`.
    BroadcastInner {
        inner: u32,
    },
    /// Normalize every `[M, N]` row by its sum, using
    /// `relu(sum - floor) + floor` as the denominator.
    NormalizeInnerSum {
        inner: u32,
        floor: f32,
    },
    /// Backward helper for [`Op::NormalizeInnerSum`].
    NormalizeInnerSumGrad {
        inner: u32,
        floor: f32,
    },
    /// Squared distance from each `[M, D]` row to `pairs` consecutive
    /// `[M * pairs, D]` rows, producing `[M, pairs]`.
    PairwiseSquaredDistance {
        pairs: u32,
    },
    /// Remove each shared row direction from `pairs` consecutive vectors.
    PairwiseVectorRejection {
        pairs: u32,
    },
    /// Backward helper for indexed pairwise operations.
    PairwiseGrad {
        kind: PairwiseGradKind,
        inner: u32,
        pairs: u32,
    },
    /// Exclusive cumulative sum over the inner axis of a 2D tensor.
    ///
    /// Forward order emits `y[m, n] = sum(x[m, 0..n])`; reverse order emits
    /// `y[m, n] = sum(x[m, n+1..N])`. The two directions are transposes of
    /// one another, so the reverse form is also the forward form's backward.
    ExclusiveCumsum {
        reverse: bool,
    },
    /// Shift rows along the inner axis, filling uncovered elements with zero.
    ShiftInner {
        offset: i32,
    },
    Softmax,

    // Dense F32 targets match logits; indexed U32 targets have one label per row.
    CrossEntropyLoss,
    BceLoss,
    /// Logits gradient already written by a sibling [`Op::CrossEntropyLoss`]
    /// forward kernel on the same `(logits, labels)`. Compile aliases that
    /// buffer; no extra dispatch.
    CrossEntropyLogitsGrad,

    // Comparison (for autodiff)
    Greater,

    // Transpose (swap last two dims)
    Transpose,
    /// Reorder the axes of a tensor of rank at most 4: output axis `d` is
    /// input axis `perm[d]`.
    Permute {
        perm: Vec<usize>,
    },
    /// Repeat the unit axes of a tensor of rank at most 4 to the result's
    /// extents (NumPy broadcasting at equal rank). One strided read; the
    /// gradient sums the repeated axes.
    BroadcastTo,

    // Broadcast add (bias add: [M,N] + [N])
    BiasAdd,
    // Broadcast multiply: [M,N] * [N]
    BiasMul,

    // Dead node (consumed by fusion, skip during compilation)
    Nop,
    /// Identity / reshape: zero-cost view with potentially different shape.
    /// Compiled as buffer alias (no GPU dispatch). Backward reshapes grad back.
    Identity,
    /// Copy a tensor into a distinct intermediate buffer.
    ///
    /// Unlike [`Op::Identity`], this is an explicit GPU dispatch and must not
    /// be fused away. It is useful when consumers benefit from staging an
    /// externally-backed or otherwise non-local buffer in device-local memory.
    /// Backward is the identity.
    Materialize,
    /// Forward identity, backward zero. Lets a graph use a value in two
    /// places where one branch's gradient should not flow back to the
    /// shared producer (the standard "detach" / "stop_gradient" op in
    /// other frameworks). Compiled as a buffer alias, so zero forward
    /// cost; in autodiff, no gradient is accumulated for the input.
    StopGradient,

    // Log-softmax (for numerical stability)
    LogSoftmax,

    /// Scatter-add: accumulate src rows into output indexed by indices.
    ScatterAdd {
        vocab_size: usize,
    },

    // --- Transformer ops ---

    // SiLU activation: x * sigmoid(x)
    Silu,

    // SwiGLU: silu(gate) * up  (inputs: [gate, up])
    SwiGLU,

    // SwiGLU on concatenated input: input[M, 2*N] → output[M, N]
    // gate = input[:, :N], up = input[:, N:], out = silu(gate) * up
    SwiGLUConcat,
    // Backward for SwiGLUConcat: (grad_out[M,N], input[M,2*N]) → grad_input[M,2*N]
    SwiGLUConcatGrad,

    // GeGLU: gelu(gate) * up  (inputs: [gate, up])
    GeGLU,
    // GeGLU on concatenated input: input[M, 2*N] → output[M, N]
    GeGLUConcat,
    // Backward for GeGLUConcat: (grad_out[M,N], input[M,2*N]) → grad_input[M,2*N]
    GeGLUConcatGrad,

    // Fused backward gradient ops for SwiGLU and Silu
    // SwiGLUGradGate: (grad_out, gate, up) → grad_gate
    SwiGLUGradGate,
    // SwiGLUGradUp: (grad_out, gate) → grad_up
    SwiGLUGradUp,
    // SiluGrad: (grad_out, x) → grad_x
    SiluGrad,

    // RMSNorm: x / sqrt(mean(x²) + eps) * weight
    // inputs: [x, weight], eps stored as f32 bits in params
    RmsNorm {
        eps: f32,
    },

    // Embedding lookup: indices → table rows
    // inputs: [indices (U32), table (F32)]
    Embedding,
    // inputs: [indices (U32), table (F16)] → f32 output. f16-table gather.
    // input: [x (F32)] → f16. Cast f32→f16; backward = identity.
    ToF16,
    /// F32 to BF16 with round-to-nearest-even, using F32 straight-through gradients.
    ToBF16,
    /// BF16 to F32, exact.
    FromBF16,

    // Rotary position embeddings
    // inputs: [x] or [x, pos_offset_input]
    // pos_offset: static offset added to each row's position (0 for prefill)
    // When inputs has 2 elements, the second is a u32 buffer whose value is
    // added to position (for decode, this is kv_pos).
    RoPE {
        theta: f32,
        pos_offset: u32,
        /// Dimension of each attention head. RoPE rotations are applied
        /// independently within each head. When equal to the last dim of
        /// the input tensor, the behavior is identical to "global" RoPE.
        head_dim: u32,
        /// When true, a third input supplies one per-pair divisor on the
        /// base-derived rotation — GGML's `rope_freqs` spelling.
        freq_factors: bool,
    },
    /// Backward gradient op for RoPE: applies inverse (transpose) rotation.
    /// Inputs: `[grad_output]`.
    RoPEGrad {
        theta: f32,
        pos_offset: u32,
        head_dim: u32,
    },
    /// RoPE with an explicit position for every input row.
    /// Inputs: `[x (F32), positions (U32)]`.
    RoPEPositions {
        theta: f32,
        head_dim: u32,
    },
    /// Interleaved RoPE with three independent position axes per row.
    /// Inputs: `[x (F32), positions (F32 [seq, 3])]`.
    AxialRoPE {
        theta: f32,
        head_dim: u32,
        axes_dim: [u32; 3],
    },

    // Fused causal multi-head attention with GQA
    // inputs: [q, k, v] as 2D: q=[seq, num_heads*head_dim], k/v=[seq, num_kv_heads*head_dim]
    CausalAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    },
    /// CausalAttention with on-the-fly RoPE: takes un-rotated Q, K, V.
    /// Applies RoPE rotation inside the attention kernel's dot product,
    /// eliminating separate RoPE dispatches. inputs: [Q, K, V]
    CausalAttentionRoPE {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rope_theta: f32,
    },

    // --- Vision / VLA ops ---

    // GELU activation, tanh form: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    Gelu,

    // Exact GELU: (x / 2) * (1 + erf(x / sqrt(2)))
    GeluErf,

    // Standard Layer Normalization: (x - mean) / sqrt(var + eps) * weight + bias
    // inputs: [x, weight, bias]
    LayerNorm {
        eps: f32,
    },

    // Non-causal (full) multi-head attention with GQA
    // inputs: [q, k, v] as 2D: q=[seq, num_heads*head_dim], k/v=[seq, num_kv_heads*head_dim]
    FullAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    },

    /// Self-attention with a causal prefix and a bidirectional suffix. Every
    /// suffix query sees the complete sequence. This is the text + image mask
    /// used by single-stream diffusion transformers such as Qwen-Image 2.1.
    BlockCausalAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        prefix_len: u32,
    },

    // Cross-attention: query attends to key/value from a different sequence
    // inputs: [q, k, v] where q=[q_seq, num_heads*head_dim], k/v=[kv_seq, num_kv_heads*head_dim]
    CrossAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    },

    // Differentiable multi-head attention (GQA-capable) with LSE saved for backward.
    // inputs: [q, k, v]
    // output: O [q_seq, num_heads*head_dim]
    // During compilation, also allocates an LSE buffer [q_seq * num_heads].
    // Forward params are [q_seq, kv_seq, packed_heads, head_dim,
    // window_size, causal_rows].
    MultiHeadAttn {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        is_cross: bool,
    },

    // Backward gradient ops for MultiHeadAttn.
    // inputs: [dO, q, k, v]
    // fwd_node: NodeId of the forward MultiHeadAttn — compile looks up O and LSE buffers.
    MultiHeadAttnGradQ {
        fwd_node: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        is_cross: bool,
    },
    MultiHeadAttnGradK {
        fwd_node: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        is_cross: bool,
    },
    MultiHeadAttnGradV {
        fwd_node: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        is_cross: bool,
    },

    // Exact RmsNorm backward: grad_w[j] = sum_i(dy[i,j] * x[i,j] * rsqrt_i)
    // inputs: [dy, x, w] → [cols]
    RmsNormGradW {
        eps: f32,
    },
    // Exact RmsNorm backward: grad_x[i,j] = rsqrt_i * (dy[i,j]*w[j] - x[i,j]*s_i)
    // inputs: [dy, x, w] → [rows, cols]
    RmsNormGradX {
        eps: f32,
    },

    // LayerNorm backward: grad_w = Σ_rows dy · x̂. inputs: [dy, x, w] → [cols].
    // The bias gradient is a separate SumRows of dy.
    LayerNormGradWB {
        eps: f32,
    },
    // LayerNorm backward: grad_x
    // inputs: [dy, x, w] → [rows, cols]
    LayerNormGradX {
        eps: f32,
    },

    // --- Conv2d ops ---

    // 2D convolution: input[N,C_in,H,W] * kernel[C_out,C_in,kH,kW] → output[N,C_out,oH,oW]
    // inputs: [input, kernel]
    // Tensor is stored as a flat 1D array in NCHW order.
    // Shape is tracked as [N*C_out*oH*oW] in the graph (flat), with spatial
    // metadata encoded in the op for dispatch.
    Conv2d {
        // Input spatial: channels, height, width
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        // Kernel spatial
        out_channels: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    },

    /// Per-channel broadcast multiply: `dst[n,c,h,w] = src[n,c,h,w] * gate[n,c]`.
    /// inputs: [src, gate] where src is `[N*C*H*W]` and gate is `[N*C]`.
    /// Used by Squeeze-and-Excitation in EfficientNet MBConv blocks.
    MulPerChannel {
        channels: u32,
        spatial: u32,
    },

    /// Per-channel broadcast add: `dst[n,c,h,w] = src[n,c,h,w] + bias[c]`.
    /// inputs: [src, bias] where src is `[N*C*H*W]` and bias is `[C]`.
    /// Used to apply a fused-BN per-channel bias to a conv output without
    /// pre-replicating the `[C]` parameter into a `[N*C*H*W]` buffer.
    AddPerChannel {
        channels: u32,
        spatial: u32,
    },

    /// Depthwise 2D convolution (groups == channels).
    /// inputs: [input, kernel] where input is `[N*C*H*W]` and kernel is `[C*kH*kW]`.
    /// Each output channel `c` reads input channel `c` only.  Used by
    /// EfficientNet MBConv blocks.  No autodiff path — frozen-weights only.
    Conv2dDw {
        channels: u32,
        in_h: u32,
        in_w: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    },

    // Conv2d backward w.r.t. input: given grad_output and kernel, produce grad_input.
    // inputs: [grad_output, kernel]
    Conv2dGradInput {
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        out_channels: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    },

    // Conv2d backward w.r.t. kernel: given grad_output and input, produce grad_kernel.
    // inputs: [grad_output, input]
    Conv2dGradWeight {
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        out_channels: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    },

    /// 2D max pooling: `input[N,C,H,W]` → `output[N,C,oH,oW]`
    MaxPool2d {
        channels: u32,
        in_h: u32,
        in_w: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding: u32,
    },

    /// Backward of MaxPool2d. Inputs: `[grad_output, input]`; routes each
    /// output gradient to its window's first maximum.
    MaxPool2dGrad {
        channels: u32,
        in_h: u32,
        in_w: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding: u32,
    },

    /// Global average pooling: `input[N*C*H*W]` → `output[N*C]`
    /// Averages over the spatial dimensions (H,W) for each channel.
    GlobalAvgPool {
        channels: u32,
        spatial: u32, // H * W
    },
    /// Backward of GlobalAvgPool: broadcast `grad_output[batch*channels]` →
    /// `[batch*channels*spatial]`
    /// then divide by spatial.
    GlobalAvgPoolGrad {
        channels: u32,
        spatial: u32,
    },

    // --- GroupNorm ---

    // Group normalization: input[N*C*H*W] with weight[C], bias[C]
    // inputs: [x, weight, bias]
    GroupNorm {
        num_groups: u32,
        eps: f32,
        channels: u32,
        spatial: u32, // H * W
    },

    /// Winograd F(2,3) convolution for 3×3 stride-1 kernels.
    /// Inputs: `[input, kernel]`, the kernel in `Conv2d` layout.
    ///
    /// With `adjoint`, the kernel is read as its flipped channel transpose:
    /// `kernel` is `[in_channels, out_channels, 3, 3]` and the op computes
    /// `Conv2dGradInput` of that kernel for input `grad_output`. That is the
    /// convolution of the output gradient with the rotated kernel at padding
    /// `2 - p`.
    ///
    /// The compiler emits four dispatches: weight transform, input
    /// transform, batched matmul, output transform.
    WinogradConv2d {
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        out_channels: u32,
        padding: u32,
        adjoint: bool,
    },

    /// Fused GroupNorm + SiLU: normalize then apply SiLU activation.
    /// inputs: [x, weight, bias], same shape as GroupNorm.
    GroupNormSilu {
        num_groups: u32,
        eps: f32,
        channels: u32,
        spatial: u32,
    },

    // GroupNorm backward w.r.t. input
    // inputs: [grad_output, input, weight]
    GroupNormGradInput {
        num_groups: u32,
        eps: f32,
        channels: u32,
        spatial: u32,
    },

    // GroupNorm backward w.r.t. weight and bias (concatenated output [2*C])
    // inputs: [grad_output, input]
    GroupNormGradWeightBias {
        num_groups: u32,
        eps: f32,
        channels: u32,
        spatial: u32,
    },

    // --- Concat / Split ---

    // Concatenate along channel dim: [N,Ca,H,W] ++ [N,Cb,H,W] → [N,Ca+Cb,H,W]
    // inputs: [a, b]
    Concat {
        channels_a: u32,
        channels_b: u32,
        spatial: u32,
    },

    // Split (backward of Concat): extract first Ca channels
    // inputs: [grad_output]  (from [N, Ca+Cb, H, W])
    SplitA {
        channels_a: u32,
        channels_b: u32,
        spatial: u32,
    },

    // Split: extract last Cb channels
    SplitB {
        channels_a: u32,
        channels_b: u32,
        spatial: u32,
    },

    // --- Upsample ---

    // Nearest-neighbor 2x upsample: [N,C,H,W] → [N,C,2H,2W]
    // inputs: [x]
    Upsample2x {
        channels: u32,
        in_h: u32,
        in_w: u32,
    },

    // Backward of Upsample2x: [N,C,2H,2W] → [N,C,H,W] (sum 2×2 blocks)
    Upsample2xGrad {
        channels: u32,
        in_h: u32,
        in_w: u32,
    },

    // --- KV cache ops ---

    // Sliding-window causal attention with GQA.
    // Same as CausalAttention but only attends to the last `window_size` positions.
    // inputs: [q, k, v] as 2D: q=[seq, num_heads*head_dim], k/v=[seq, num_kv_heads*head_dim]
    SlidingWindowAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        window_size: u32,
    },

    // Write [1, dim] into row kv_pos of [max_seq, dim] cache buffer.
    // inputs: [new_kv, cache_buf], kv_pos read from a u32 input.
    // output: cache_buf (in-place write at row kv_pos)
    CacheWrite,

    /// Write a runtime-valid prefix of `[block, dim]` into a cache beginning
    /// at `kv_pos`. Inputs: `[new_kv, cache, kv_pos, valid_len]`.
    /// When `ring` is true, rows wrap modulo the cache depth so a sliding-window
    /// cache only allocates `window + block - 1` rows instead of `max_seq_len`.
    /// This is the batched counterpart of [`Op::CacheWrite`].
    CacheWritePrefix {
        ring: bool,
    },

    // Every query attends to the same causally populated cache prefix.
    // inputs: [q, k_cache, v_cache, kv_pos_input]
    // q: [queries, num_heads*head_dim], k_cache/v_cache: [max_seq, kv_dim]
    // kv_pos_input: u32 scalar (last valid cached position, inclusive)
    CachedAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    },

    /// Cached causal attention for a block of query rows. K/V for the valid
    /// block prefix must already have been written to the cache at `kv_pos`.
    /// Inputs: `[q, k_cache, v_cache, kv_pos, valid_len]`.
    CachedBlockAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        /// Zero for full attention, otherwise the inclusive causal window.
        window_size: u32,
        /// When true, `k_cache`/`v_cache` are ring-indexed modulo their row count.
        ring: bool,
    },

    /// Causal chunked self-attention with Transformer-XL relative keys.
    ///
    /// Inputs are `[q, k, v, relative_k]`. Q/K/V are `[seq, heads *
    /// head_dim]`; relative K is `[left_context, heads * head_dim]` ordered
    /// from the furthest relative position to the current position. A query
    /// attends to its current chunk and `left_context - 1` rows before the
    /// chunk. Relative logits apply to only its most recent `left_context`
    /// keys, matching the blocked relative-shift formulation.
    ChunkedRelativeAttention {
        num_heads: u32,
        head_dim: u32,
        left_context: u32,
        softcap_bits: u32,
    },

    /// Copy row `valid_len - 1` from a padded 2-D prefix into a one-row
    /// tensor. Inputs: `[input, valid_len]`.
    PrefixLast,

    /// Softmax attention with an additive bias for every head, query row
    /// and key: `softmax(scale · q·k + bias) · v`, causally masked when
    /// `causal`. Inputs `[q, k, v, bias]`: q `[rows, heads · dim]`, k and v
    /// `[keys, kv_heads · dim]`, bias `[heads, rows, keys]`. T5's relative
    /// positions and ALiBi are such biases.
    BiasedAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale_bits: u32,
        causal: bool,
    },
    /// [`Op::BiasedAttention`] over a cache: every query attends rows
    /// `0..=kv_pos`, with a bias per head and cache row shared by the
    /// queries. Inputs `[q, k_cache, v_cache, kv_pos, bias]`, bias
    /// `[heads, max_seq]`.
    BiasedCachedAttention {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale_bits: u32,
    },
}

impl Op {
    /// Plain 2-D `A · B`.
    pub const fn matmul() -> Self {
        Self::MatMul {
            transpose: MatMulTranspose::None,
            batch: MatMulBatch::Plain,
            addend: false,
        }
    }

    /// Plain 2-D `Aᵀ · B`.
    pub const fn matmul_at() -> Self {
        Self::MatMul {
            transpose: MatMulTranspose::A,
            batch: MatMulBatch::Plain,
            addend: false,
        }
    }

    /// Plain 2-D `A · Bᵀ`.
    pub const fn matmul_bt() -> Self {
        Self::MatMul {
            transpose: MatMulTranspose::B,
            batch: MatMulBatch::Plain,
            addend: false,
        }
    }

    /// Fused 2-D `op(A) · op(B) + D`.
    pub const fn fused_matmul_add(transpose: MatMulTranspose) -> Self {
        Self::MatMul {
            transpose,
            batch: MatMulBatch::Plain,
            addend: true,
        }
    }

    /// Orientation and fused-addend flag if this op is a 2-D dense matrix
    /// product ([`MatMulBatch::Plain`]).
    pub const fn dense_matmul(&self) -> Option<DenseProduct> {
        match *self {
            Self::MatMul {
                transpose,
                batch: MatMulBatch::Plain,
                addend,
            } => Some(DenseProduct { transpose, addend }),
            _ => None,
        }
    }

    /// Remap any non-dataflow `NodeId` references stored directly inside an op
    /// payload (currently `MultiHeadAttnGrad{Q,K,V}::fwd_node`). Every pass
    /// that renumbers graph nodes must invoke this alongside remapping
    /// `node.inputs`.
    pub(crate) fn remap_node_ids(&mut self, mut map: impl FnMut(NodeId) -> NodeId) {
        match *self {
            Op::MultiHeadAttnGradQ {
                ref mut fwd_node, ..
            }
            | Op::MultiHeadAttnGradK {
                ref mut fwd_node, ..
            }
            | Op::MultiHeadAttnGradV {
                ref mut fwd_node, ..
            } => {
                *fwd_node = map(*fwd_node);
            }
            _ => {}
        }
    }
}

/// Implementation chosen for a matrix op. Equality saturation treats these
/// as the same tensor; measured search is what picks one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MatmulImpl {
    pub shape: crate::codegen::ScalarMatmulShape,
    /// `1` is a single kernel. Larger values are split-K.
    pub splits: u32,
}

/// A concrete attention algorithm retained by measured extraction. This does
/// not change the tensor type or permit reduced-precision operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum AttentionImpl {
    CooperativeF32,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub op: Op,
    pub inputs: Vec<NodeId>,
    pub ty: TensorType,
    /// Set when egglog extracted a concrete matrix implementation.
    #[serde(default)]
    pub matmul_impl: Option<MatmulImpl>,
    /// Scalar attention-gradient layout selected by measured extraction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_ept_cap: Option<u32>,
    /// Algorithm selected by measured extraction. Mutually exclusive with a
    /// scalar `attention_ept_cap`; `None` retains ordinary kernel selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_impl: Option<AttentionImpl>,
    /// Explicitly prevent optional reduced-input arithmetic. Autodiff's
    /// automatic derivative guard is tracked separately by `is_derivative`.
    /// Explicit pins also propagate through derivative consumers; pinning a late
    /// forward layer may therefore pin derivatives of earlier layers.
    #[serde(default)]
    pub requires_full_precision: bool,
    /// Automatically protected derivative work; measured arithmetic may qualify
    /// a reduced-input implementation without overriding an explicit pin.
    #[serde(default)]
    pub is_derivative: bool,
    /// Optional human-readable name (e.g. `"blk7.mlp.gate"`). Carried through
    /// autodiff, rewrites, and compilation so dispatch labels, profiler rows,
    /// plan dumps, and debug readback can address values by name instead of
    /// bare node ids.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Node {
    /// Guard used by ordinary construction and storage/fusion passes.
    pub fn full_precision(&self) -> bool {
        self.requires_full_precision || self.is_derivative
    }

    pub(crate) fn precision_key(&self) -> (bool, bool) {
        (self.requires_full_precision, self.is_derivative)
    }
}

/// How a derived parameter is computed from its source(s).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ParamTransform {
    /// Horizontal concatenation: interleave source columns per row.
    HorizontalConcat,
    /// Vertical concatenation: append dense source rows without transposing.
    VerticalConcat,
}

/// A derived parameter is created by the optimizer when fusing ops
/// that require concatenating multiple weights (e.g. gate+up projections).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DerivedParam {
    /// Name of the new parameter (e.g. "gate_proj.weight+up_proj.weight")
    pub name: String,
    /// Source parameters and their extent along the concatenated axis.
    pub sources: Vec<(String, usize)>,
    /// Rows in the derived parameter.
    pub rows: usize,
    /// How to compute this parameter from sources.
    pub transform: ParamTransform,
}

pub struct Graph {
    nodes: Vec<Node>,
    outputs: Vec<NodeId>,
    /// Explicit precision policy inherited by newly appended nodes.
    new_nodes_require_full_precision: bool,
    new_nodes_are_derivatives: bool,
    /// The `Parameter` node behind each trailing entry of `outputs`, which
    /// autodiff appends as that parameter's gradient. Only parameters the
    /// loss reaches are listed, so a parameter without a gradient has no
    /// entry at all. The leading `outputs.len() - grad_params.len()` entries
    /// are user-facing outputs supplied via `set_outputs`.
    grad_params: Vec<NodeId>,
    /// Parameters created by the optimizer from concatenating original params.
    pub derived_params: Vec<DerivedParam>,
}

impl Graph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            outputs: Vec::new(),
            new_nodes_require_full_precision: false,
            new_nodes_are_derivatives: false,
            grad_params: Vec::new(),
            derived_params: Vec::new(),
        }
    }

    /// Rebuild the graph with nodes in topological order, removing Nop nodes.
    /// Returns a new graph with consecutive IDs where every node's inputs
    /// have lower IDs than the node itself.
    #[track_caller]
    pub fn toposort(&self) -> Graph {
        self.deep_clone().into_toposort()
    }

    /// Consuming variant of [`Graph::toposort`].
    ///
    /// Node-owned payloads such as constants are moved into the sorted graph
    /// instead of cloned. This materially lowers construction peaks for large
    /// differentiated graphs while producing the same remapped IR.
    #[track_caller]
    pub(crate) fn into_toposort(self) -> Graph {
        let Graph {
            nodes,
            outputs,
            new_nodes_require_full_precision,
            new_nodes_are_derivatives,
            grad_params,
            derived_params,
        } = self;

        // Build adjacency: for each node, which nodes depend on it
        let n = nodes.len();
        let mut in_degree = vec![0u32; n];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
        let is_nop = nodes
            .iter()
            .map(|node| matches!(node.op, Op::Nop))
            .collect::<Vec<_>>();

        for (i, node) in nodes.iter().enumerate() {
            if is_nop[i] {
                continue;
            }
            for &inp in &node.inputs {
                let inp = inp as usize;
                if !is_nop[inp] {
                    in_degree[i] += 1;
                    dependents[inp].push(i);
                }
            }
        }

        // Kahn's algorithm: process nodes with in_degree 0
        let mut queue = std::collections::VecDeque::new();
        for i in 0..n {
            if !is_nop[i] && in_degree[i] == 0 {
                queue.push_back(i);
            }
        }

        let mut order: Vec<usize> = Vec::new();
        let mut old_to_new: Vec<Option<NodeId>> = vec![None; n];

        while let Some(old_id) = queue.pop_front() {
            let new_id = order.len() as NodeId;
            old_to_new[old_id] = Some(new_id);
            order.push(old_id);

            for &dep in &dependents[old_id] {
                in_degree[dep] -= 1;
                if in_degree[dep] == 0 {
                    queue.push_back(dep);
                }
            }
        }

        // Build the remapped node list by moving payloads out of the old
        // slots. Keeping Option<Node> metadata is cheap; cloning large
        // Constant payloads here is not.
        let mut old_nodes = nodes.into_iter().map(Some).collect::<Vec<_>>();
        let mut new_nodes = Vec::with_capacity(order.len());
        for &old_id in &order {
            let mut node = old_nodes[old_id]
                .take()
                .expect("toposort: active node was already moved");
            node.op.remap_node_ids(|fwd| {
                old_to_new[fwd as usize]
                    .expect("toposort: attention gradient refers to removed forward node")
            });
            node.inputs = node
                .inputs
                .into_iter()
                .filter_map(|inp| old_to_new[inp as usize])
                .collect();
            node.id = new_nodes.len() as NodeId;
            new_nodes.push(node);
        }

        // Remap outputs. An output being Nop'd would silently drop it and
        // shift downstream indices — assert loudly instead so fusion bugs
        // surface at build time rather than as `read_output_by_index`
        // panics at inference time.
        let mut new_outputs: Vec<NodeId> = Vec::with_capacity(outputs.len());
        for (i, &out) in outputs.iter().enumerate() {
            match old_to_new[out as usize] {
                Some(new_id) => new_outputs.push(new_id),
                None => panic!(
                    "toposort: output #{i} (node {out}, op {:?}) was removed as Nop. \
                     A fusion pass Nop'd a node that's listed in `set_outputs`. \
                     Add an `is_output(id)` guard to that fusion.",
                    old_nodes[out as usize]
                        .as_ref()
                        .expect("toposort: removed output slot is missing")
                        .op,
                ),
            }
        }
        let grad_params = grad_params
            .into_iter()
            .map(|param| {
                old_to_new[param as usize].expect("toposort: a trained parameter was removed")
            })
            .collect();
        Graph {
            nodes: new_nodes,
            outputs: new_outputs,
            new_nodes_require_full_precision,
            new_nodes_are_derivatives,
            grad_params,
            derived_params,
        }
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }

    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    /// Returns true if `id` is a graph output (user-facing or param-grad).
    /// Fusions must not Nop nodes that are outputs — their values are
    /// read back by the user or consumed by the optimizer.
    pub fn is_output(&self, id: NodeId) -> bool {
        self.outputs.contains(&id)
    }

    /// Number of user-supplied outputs (those passed to `set_outputs`).
    /// The remaining `num_param_grad_outputs()` entries are parameter
    /// gradients appended by autodiff.
    pub fn num_user_outputs(&self) -> usize {
        self.outputs.len() - self.grad_params.len()
    }

    /// Number of trailing outputs that are param gradients (appended by autodiff).
    pub fn num_param_grad_outputs(&self) -> usize {
        self.grad_params.len()
    }

    /// Each parameter the loss reaches with the node holding its gradient,
    /// in the order of the trailing outputs. A parameter that is missing
    /// here has no gradient and is not trained.
    pub fn param_grads(&self) -> impl Iterator<Item = (NodeId, NodeId)> + '_ {
        let gradients = &self.outputs[self.num_user_outputs()..];
        self.grad_params
            .iter()
            .copied()
            .zip(gradients.iter().copied())
    }

    pub fn set_outputs(&mut self, outputs: Vec<NodeId>) {
        self.outputs = outputs;
        self.grad_params.clear();
    }

    /// Append `(parameter, gradient)` pairs after the user outputs. Only
    /// called by autodiff, with the parameters that have a gradient.
    pub fn append_param_grads(&mut self, pairs: &[(NodeId, NodeId)]) {
        for &(param, gradient) in pairs {
            self.grad_params.push(param);
            self.outputs.push(gradient);
        }
    }

    pub fn add_raw_node(&mut self, op: Op, inputs: Vec<NodeId>, ty: TensorType) -> NodeId {
        let requires_full_precision = self.new_nodes_require_full_precision
            || (self.new_nodes_are_derivatives
                && inputs
                    .iter()
                    .any(|&id| self.node(id).requires_full_precision));
        self.add_raw_node_with_flags(
            op,
            inputs,
            ty,
            requires_full_precision,
            self.new_nodes_are_derivatives,
        )
    }

    pub(crate) fn add_raw_node_with_flags(
        &mut self,
        op: Op,
        inputs: Vec<NodeId>,
        ty: TensorType,
        requires_full_precision: bool,
        is_derivative: bool,
    ) -> NodeId {
        let id = self.nodes.len() as NodeId;
        self.nodes.push(Node {
            id,
            op,
            inputs,
            ty,
            requires_full_precision,
            is_derivative,
            name: None,
            matmul_impl: None,
            attention_ept_cap: None,
            attention_impl: None,
        });
        id
    }

    /// Attach a human-readable name to a node. Names survive autodiff,
    /// rewrites, and toposort, and surface in dispatch labels, profiler rows,
    /// plan dumps, and `Session::read_node`. Returns the id so naming can
    /// wrap a binding: `let h = g.matmul(x, w); let h = g.named(h, "blk0.qkv");`
    pub fn named(&mut self, id: NodeId, name: impl Into<String>) -> NodeId {
        self.nodes[id as usize].name = Some(name.into());
        id
    }

    /// The node's name, if one was attached via [`Graph::named`].
    pub fn node_name(&self, id: NodeId) -> Option<&str> {
        self.nodes[id as usize].name.as_deref()
    }

    /// Field-complete copy. Prefer this over hand-rolled node-by-node
    /// reconstruction, which silently drops any `Node` field it doesn't
    /// know about (that bug has happened with `name`).
    pub fn deep_clone(&self) -> Graph {
        Graph {
            nodes: self.nodes.clone(),
            outputs: self.outputs.clone(),
            new_nodes_require_full_precision: self.new_nodes_require_full_precision,
            new_nodes_are_derivatives: self.new_nodes_are_derivatives,
            grad_params: self.grad_params.clone(),
            derived_params: self.derived_params.clone(),
        }
    }

    /// Mark subsequently appended nodes as numerically sensitive derivative
    /// work. This is intentionally crate-private: graph authors express f32
    /// tensors as usual, while autodiff owns the forward/backward boundary.
    pub(crate) fn begin_derivative_region(&mut self) {
        self.new_nodes_are_derivatives = true;
        self.new_nodes_require_full_precision = false;
    }

    pub(crate) fn pin_new_derivatives(&mut self, pinned: bool) {
        assert!(self.new_nodes_are_derivatives);
        if pinned {
            self.begin_full_precision_region();
        } else {
            self.new_nodes_require_full_precision = false;
        }
    }

    /// Pin subsequently appended nodes against optional reduced-input arithmetic.
    pub(crate) fn begin_full_precision_region(&mut self) {
        self.new_nodes_require_full_precision = true;
    }

    pub fn nodes_mut(&mut self) -> &mut Vec<Node> {
        &mut self.nodes
    }

    fn add_node(&mut self, op: Op, inputs: Vec<NodeId>, ty: TensorType) -> NodeId {
        self.add_raw_node(op, inputs, ty)
    }

    // --- Leaf nodes ---

    pub fn input(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::f32(shape.to_vec());
        self.add_node(
            Op::Input {
                name: name.to_string(),
            },
            vec![],
            ty,
        )
    }

    pub fn parameter(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::f32(shape.to_vec());
        self.add_node(
            Op::Parameter {
                name: name.to_string(),
            },
            vec![],
            ty,
        )
    }

    /// Create a parameter stored as f16 on GPU (half the VRAM of f32).
    /// Weights are converted from f32 to f16 during upload.
    /// Shaders read f16 and cast to f32 for computation.
    pub fn parameter_f16(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::f16(shape.to_vec());
        self.add_node(
            Op::Parameter {
                name: name.to_string(),
            },
            vec![],
            ty,
        )
    }

    fn parameter_packed(&mut self, name: &str, shape: &[usize], dtype: DType) -> NodeId {
        let (block, _) = dtype.block_geometry().expect("block-quantized parameter");
        assert!(
            shape.first().is_some_and(|k| k.is_multiple_of(block)),
            "{dtype:?} needs the reduction extent to be a multiple of {block}, got {shape:?}"
        );
        self.add_node(
            Op::Parameter {
                name: name.to_owned(),
            },
            vec![],
            TensorType::new(shape.to_vec(), dtype),
        )
    }

    /// Create a parameter stored as GGML Q4_K (4.5 bits/element).
    ///
    /// The reduction extent — `shape[0]` — must be a multiple of 256, the
    /// superblock size. These parameters are load-only: fill them with
    /// [`crate::Session::set_parameter_packed`] from the GGUF loader
    /// (`crate::load::gguf`, `gguf` feature), since Q4_K cannot be
    /// produced from f32 on the host. See [`DType::Q4K`].
    pub fn parameter_q4k(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.parameter_packed(name, shape, DType::Q4K)
    }

    /// Create a parameter stored as GGML Q4_0 (4.5 bits/element).
    ///
    /// The reduction extent — `shape[0]` — must be a multiple of 32, the
    /// block size. Load-only, like [`Graph::parameter_q4k`]: fill it with
    /// [`crate::Session::set_parameter_packed`] from the GGUF loader
    /// (`gguf` feature). See [`DType::Q40`].
    ///
    /// This is GGML's symmetric Q4_0. For Meganeura's own asymmetric Q4,
    /// which can be produced from f32 on the host, use
    /// [`Graph::parameter_q4`].
    pub fn parameter_q40(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.parameter_packed(name, shape, DType::Q40)
    }

    /// Create a parameter stored as GGML Q6_K (6.56 bits/element).
    ///
    /// The reduction extent — `shape[0]` — must be a multiple of 256, the
    /// superblock size. Load-only, like [`Graph::parameter_q4k`]: fill it
    /// with [`crate::Session::set_parameter_packed`] from the GGUF loader
    /// (`gguf` feature). See [`DType::Q6K`].
    pub fn parameter_q6k(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.parameter_packed(name, shape, DType::Q6K)
    }

    /// Create a parameter stored as GGML Q5_K (5.5 bits/element).
    ///
    /// The reduction extent — `shape[0]` — must be a multiple of 256.
    /// Load-only, like [`Graph::parameter_q4k`]. See [`DType::Q5K`].
    pub fn parameter_q5k(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.parameter_packed(name, shape, DType::Q5K)
    }

    /// Create a parameter stored as GGML Q3_K (3.44 bits/element).
    ///
    /// The reduction extent — `shape[0]` — must be a multiple of 256.
    /// Load-only, like [`Graph::parameter_q4k`]. See [`DType::Q3K`].
    pub fn parameter_q3k(&mut self, name: &str, shape: &[usize]) -> NodeId {
        self.parameter_packed(name, shape, DType::Q3K)
    }

    /// Create a parameter stored in Meganeura's asymmetric Q4 format
    /// (~5 bits/element, Q4_1-style scale + minimum metadata).
    ///
    /// The underlying [`DType::Q4_0`] name is historical; this is not the
    /// symmetric GGML Q4_0 wire format.
    pub fn parameter_q4(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::new(shape.to_vec(), DType::Q4_0);
        self.add_node(
            Op::Parameter {
                name: name.to_string(),
            },
            vec![],
            ty,
        )
    }

    /// Create a parameter stored as Q8_0 on GPU (8-bit symmetric, ~9 bits/element).
    pub fn parameter_q8(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::new(shape.to_vec(), DType::Q8_0);
        self.add_node(
            Op::Parameter {
                name: name.to_string(),
            },
            vec![],
            ty,
        )
    }

    #[track_caller]
    pub fn constant(&mut self, data: Vec<f32>, shape: &[usize]) -> NodeId {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        let ty = TensorType::f32(shape.to_vec());
        self.add_node(Op::Constant { data }, vec![], ty)
    }

    /// A uniform F32 constant tensor filled with `value` without allocating a
    /// dense host buffer.
    #[track_caller]
    pub fn fill(&mut self, value: f32, shape: &[usize]) -> NodeId {
        let ty = TensorType::f32(shape.to_vec());
        self.add_node(Op::Fill { value }, vec![], ty)
    }

    /// A constant of `U32` indices, below 2²⁴ so they convert exactly.
    #[track_caller]
    pub fn constant_u32(&mut self, data: &[u32], shape: &[usize]) -> NodeId {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        assert!(
            data.iter().all(|&v| v < 1 << 24),
            "U32 constants are held exactly below 2^24"
        );
        let ty = TensorType::new(shape.to_vec(), DType::U32);
        let data = data.iter().map(|&v| v as f32).collect();
        self.add_node(Op::Constant { data }, vec![], ty)
    }

    pub fn scalar(&mut self, value: f32) -> NodeId {
        self.constant(vec![value], &[1])
    }

    // --- Binary ops ---

    #[track_caller]
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let a_shape = &self.node(a).ty.shape;
        let b_shape = &self.node(b).ty.shape;
        assert_eq!(a_shape.len(), 2, "matmul requires 2D tensors");
        assert_eq!(b_shape.len(), 2, "matmul requires 2D tensors");
        assert_eq!(a_shape[1], b_shape[0], "matmul inner dimensions must match");
        let ty = TensorType::f32(vec![a_shape[0], b_shape[1]]);
        self.add_node(Op::matmul(), vec![a, b], ty)
    }

    /// C = A^T @ B  (A is [K, M], B is [K, N], C is [M, N])
    #[track_caller]
    pub fn matmul_at(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let a_shape = &self.node(a).ty.shape;
        let b_shape = &self.node(b).ty.shape;
        assert_eq!(a_shape.len(), 2);
        assert_eq!(b_shape.len(), 2);
        assert_eq!(a_shape[0], b_shape[0], "MatMulAT: K dimensions must match");
        let ty = TensorType::f32(vec![a_shape[1], b_shape[1]]);
        self.add_node(Op::matmul_at(), vec![a, b], ty)
    }

    /// C = A @ B^T  (A is [M, K], B is [N, K], C is [M, N])
    #[track_caller]
    pub fn matmul_bt(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let a_shape = &self.node(a).ty.shape;
        let b_shape = &self.node(b).ty.shape;
        assert_eq!(a_shape.len(), 2);
        assert_eq!(b_shape.len(), 2);
        assert_eq!(a_shape[1], b_shape[1], "MatMulBT: K dimensions must match");
        let ty = TensorType::f32(vec![a_shape[0], b_shape[0]]);
        self.add_node(Op::matmul_bt(), vec![a, b], ty)
    }

    /// Multiply independent column blocks without slicing or transposing storage.
    /// A is `[M, G*K]`, B is `[G, K, N]`, and C is `[M, G*N]`. F32 only.
    #[track_caller]
    pub fn block_matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.block_matmul_impl(a, b, false)
    }

    /// Per-block input-transposed product, used for block-weight gradients.
    /// A is `[K, G*M]`, B is `[K, G*N]`, and C is `[G, M, N]`. F32 only.
    #[track_caller]
    pub fn block_matmul_at(&mut self, a: NodeId, b: NodeId, groups: usize) -> NodeId {
        let a_ty = &self.node(a).ty;
        let b_ty = &self.node(b).ty;
        assert_eq!(a_ty.dtype, DType::F32, "block matmul requires F32");
        assert_eq!(b_ty.dtype, DType::F32, "block matmul requires F32");
        assert_eq!(a_ty.rank(), 2, "block_matmul_at requires 2D inputs");
        assert_eq!(b_ty.rank(), 2, "block_matmul_at requires 2D inputs");
        assert!(groups > 0, "block matmul requires nonempty groups");
        assert!(a_ty.shape.iter().chain(&b_ty.shape).all(|&d| d > 0));
        assert_eq!(a_ty.shape[0], b_ty.shape[0], "block reduction sizes differ");
        assert_eq!(a_ty.shape[1] % groups, 0, "incomplete A blocks");
        assert_eq!(b_ty.shape[1] % groups, 0, "incomplete B blocks");
        let ty = TensorType::f32(vec![groups, a_ty.shape[1] / groups, b_ty.shape[1] / groups]);
        self.add_node(
            Op::MatMul {
                transpose: MatMulTranspose::A,
                batch: MatMulBatch::Blocked { groups },
                addend: false,
            },
            vec![a, b],
            ty,
        )
    }

    /// Per-block weight-transposed product, used for block-input gradients.
    /// A is `[M, G*K]`, B is `[G, N, K]`, and C is `[M, G*N]`. F32 only.
    #[track_caller]
    pub fn block_matmul_bt(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.block_matmul_impl(a, b, true)
    }

    /// One matrix product per batch: `[B, M, K] × [B, K, N] → [B, M, N]`.
    #[track_caller]
    pub fn batch_matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.batch_matmul_impl(a, b, MatMulTranspose::None)
    }

    /// `[B, K, M]ᵀ × [B, K, N] → [B, M, N]`, per batch.
    #[track_caller]
    pub fn batch_matmul_at(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.batch_matmul_impl(a, b, MatMulTranspose::A)
    }

    /// `[B, M, K] × [B, N, K]ᵀ → [B, M, N]`, per batch.
    #[track_caller]
    pub fn batch_matmul_bt(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.batch_matmul_impl(a, b, MatMulTranspose::B)
    }

    #[track_caller]
    fn batch_matmul_impl(&mut self, a: NodeId, b: NodeId, transpose: MatMulTranspose) -> NodeId {
        let a_ty = &self.node(a).ty;
        let b_ty = &self.node(b).ty;
        assert_eq!(a_ty.dtype, DType::F32, "batch matmul requires F32");
        assert_eq!(b_ty.dtype, DType::F32, "batch matmul requires F32");
        let (&[batch, a0, a1], &[b_batch, b0, b1]) = (a_ty.shape.as_slice(), b_ty.shape.as_slice())
        else {
            panic!(
                "batch matmul requires 3D operands, got {:?} and {:?}",
                a_ty.shape, b_ty.shape
            );
        };
        assert_eq!(batch, b_batch, "batch matmul batch sizes differ");
        let (m, k, n, b_k) = match transpose {
            MatMulTranspose::None => (a0, a1, b1, b0),
            MatMulTranspose::A => (a1, a0, b1, b0),
            MatMulTranspose::B => (a0, a1, b0, b1),
        };
        assert_eq!(k, b_k, "batch matmul inner dimensions differ");
        self.add_node(
            Op::MatMul {
                transpose,
                batch: MatMulBatch::Batched,
                addend: false,
            },
            vec![a, b],
            TensorType::f32(vec![batch, m, n]),
        )
    }

    #[track_caller]
    fn block_matmul_impl(&mut self, a: NodeId, b: NodeId, transpose_b: bool) -> NodeId {
        let a_ty = &self.node(a).ty;
        let b_ty = &self.node(b).ty;
        assert_eq!(a_ty.dtype, DType::F32, "block matmul requires F32");
        assert_eq!(b_ty.dtype, DType::F32, "block matmul requires F32");
        assert_eq!(a_ty.rank(), 2, "block matmul requires 2D activations");
        assert_eq!(b_ty.rank(), 3, "block matmul requires 3D weights");
        assert!(a_ty.shape.iter().chain(&b_ty.shape).all(|&d| d > 0));
        let groups = b_ty.shape[0];
        let inner = b_ty.shape[if transpose_b { 2 } else { 1 }];
        let columns = b_ty.shape[if transpose_b { 1 } else { 2 }];
        assert_eq!(
            a_ty.shape[1],
            groups.checked_mul(inner).unwrap(),
            "block widths differ"
        );
        let ty = TensorType::f32(vec![a_ty.shape[0], groups.checked_mul(columns).unwrap()]);
        let transpose = if transpose_b {
            MatMulTranspose::B
        } else {
            MatMulTranspose::None
        };
        self.add_node(
            Op::MatMul {
                transpose,
                batch: MatMulBatch::Blocked { groups },
                addend: false,
            },
            vec![a, b],
            ty,
        )
    }

    #[track_caller]
    pub fn add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let a_ty = &self.node(a).ty;
        let b_ty = &self.node(b).ty;
        assert_eq!(a_ty.shape, b_ty.shape, "add requires matching shapes");
        let ty = a_ty.clone();
        self.add_node(Op::Add, vec![a, b], ty)
    }

    #[track_caller]
    pub fn bias_add(&mut self, a: NodeId, bias: NodeId) -> NodeId {
        let a_shape = &self.node(a).ty.shape;
        let b_shape = &self.node(bias).ty.shape;
        assert_eq!(a_shape.len(), 2, "bias_add requires 2D input");
        assert_eq!(b_shape.len(), 1, "bias must be 1D");
        assert_eq!(a_shape[1], b_shape[0], "bias size must match last dim");
        let ty = self.node(a).ty.clone();
        self.add_node(Op::BiasAdd, vec![a, bias], ty)
    }

    /// Multiply every row of a 2-D tensor by the same 1-D scale vector.
    #[track_caller]
    pub fn bias_mul(&mut self, a: NodeId, scale: NodeId) -> NodeId {
        let a_shape = &self.node(a).ty.shape;
        let s_shape = &self.node(scale).ty.shape;
        assert_eq!(a_shape.len(), 2, "bias_mul requires 2D input");
        assert_eq!(s_shape.len(), 1, "scale must be 1D");
        assert_eq!(a_shape[1], s_shape[0], "scale size must match last dim");
        let ty = self.node(a).ty.clone();
        self.add_node(Op::BiasMul, vec![a, scale], ty)
    }

    /// Broadcast-add a `[1, N]` tensor across a `[M, N]` tensor.
    ///
    /// Uses the BiasAdd shader which does `dst[i] = a[i] + b[i % N]`.
    #[track_caller]
    pub fn broadcast_add(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let a_shape = &self.node(a).ty.shape;
        let b_shape = &self.node(b).ty.shape;
        assert_eq!(a_shape.len(), 2, "broadcast_add requires 2D input");
        assert_eq!(b_shape.len(), 2, "broadcast_add requires 2D addend");
        assert_eq!(
            b_shape[0], 1,
            "broadcast_add requires addend with first dim = 1"
        );
        assert_eq!(
            a_shape[1], b_shape[1],
            "broadcast_add requires matching last dim"
        );
        let ty = self.node(a).ty.clone();
        self.add_node(Op::BiasAdd, vec![a, b], ty)
    }

    #[track_caller]
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let a_ty = &self.node(a).ty;
        let b_ty = &self.node(b).ty;
        assert_eq!(a_ty.shape, b_ty.shape, "mul requires matching shapes");
        let ty = a_ty.clone();
        self.add_node(Op::Mul, vec![a, b], ty)
    }

    #[track_caller]
    pub fn greater(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let a_ty = &self.node(a).ty;
        let b_ty = &self.node(b).ty;
        assert_eq!(a_ty.shape, b_ty.shape, "greater requires matching shapes");
        let ty = a_ty.clone();
        self.add_node(Op::Greater, vec![a, b], ty)
    }

    // --- Unary ops ---

    pub fn relu(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Relu, vec![x], ty)
    }

    pub fn sigmoid(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Sigmoid, vec![x], ty)
    }

    pub fn tanh(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Tanh, vec![x], ty)
    }

    pub fn neg(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Neg, vec![x], ty)
    }

    pub fn abs(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Abs, vec![x], ty)
    }

    pub fn log(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Log, vec![x], ty)
    }

    pub fn recip(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Recip, vec![x], ty)
    }

    pub fn exp(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Exp, vec![x], ty)
    }

    #[track_caller]
    pub fn sin(&mut self, x: NodeId) -> NodeId {
        self.f32_unary(Op::Sin, x, "sin")
    }

    #[track_caller]
    pub fn cos(&mut self, x: NodeId) -> NodeId {
        self.f32_unary(Op::Cos, x, "cos")
    }

    /// Convert `U32` values such as positions to `F32`.
    #[track_caller]
    pub fn to_f32(&mut self, x: NodeId) -> NodeId {
        let ty = &self.node(x).ty;
        assert_eq!(ty.dtype, DType::U32, "to_f32 converts U32 tensors");
        let ty = TensorType::f32(ty.shape.clone());
        self.add_node(Op::ToF32, vec![x], ty)
    }

    /// Convert computed `F32` positions or offsets to `U32` indices, for
    /// a gather.
    #[track_caller]
    pub fn to_u32(&mut self, x: NodeId) -> NodeId {
        let ty = &self.node(x).ty;
        assert_eq!(ty.dtype, DType::F32, "to_u32 converts F32 tensors");
        let ty = TensorType::new(ty.shape.clone(), DType::U32);
        self.add_node(Op::ToU32, vec![x], ty)
    }

    #[track_caller]
    pub fn erf(&mut self, x: NodeId) -> NodeId {
        self.f32_unary(Op::Erf, x, "erf")
    }

    #[track_caller]
    pub fn sqrt(&mut self, x: NodeId) -> NodeId {
        self.f32_unary(Op::Sqrt, x, "sqrt")
    }

    #[track_caller]
    pub fn rsqrt(&mut self, x: NodeId) -> NodeId {
        self.f32_unary(Op::Rsqrt, x, "rsqrt")
    }

    /// Add the compile-time scalar `value` to every element.
    #[track_caller]
    pub fn add_scalar(&mut self, x: NodeId, value: f32) -> NodeId {
        assert!(value.is_finite(), "added scalar must be finite");
        self.f32_unary(Op::Offset { value }, x, "add_scalar")
    }

    /// An elementwise op on F32 storage, its result of the same type. Other
    /// storage is converted explicitly first (`to_f32`).
    #[track_caller]
    fn f32_unary(&mut self, op: Op, x: NodeId, name: &str) -> NodeId {
        let ty = self.node(x).ty.clone();
        assert_eq!(ty.dtype, DType::F32, "{name} computes on F32 storage");
        self.add_node(op, vec![x], ty)
    }

    /// Element-wise difference: `a - b` = `a + neg(b)`.
    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let nb = self.neg(b);
        self.add(a, nb)
    }

    pub fn softplus(&mut self, x: NodeId, beta: f32) -> NodeId {
        assert!(
            beta.is_finite() && beta > 0.0,
            "softplus beta must be finite and positive"
        );
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Softplus { beta }, vec![x], ty)
    }

    pub fn clamp(&mut self, x: NodeId, min: f32, max: f32) -> NodeId {
        assert!(min.is_finite(), "clamp min must be finite");
        assert!(max.is_finite(), "clamp max must be finite");
        assert!(min <= max, "clamp min must not exceed max");
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Clamp { min, max }, vec![x], ty)
    }

    pub fn scale(&mut self, x: NodeId, factor: f32) -> NodeId {
        assert!(factor.is_finite(), "scale factor must be finite");
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Scale { factor }, vec![x], ty)
    }

    /// Reshape: reinterpret the tensor with a new shape (same element count).
    ///
    /// Implemented as `x + 0` with the target shape. The e-graph optimizer
    /// or a future pass could eliminate this, but it's cheap (one element-wise
    /// add of zeros).
    #[track_caller]
    pub fn reshape(&mut self, x: NodeId, new_shape: &[usize]) -> NodeId {
        let old_elems = self.node(x).ty.num_elements();
        let new_elems: usize = new_shape.iter().product();
        assert_eq!(
            old_elems, new_elems,
            "reshape: element count mismatch ({old_elems} vs {new_elems})"
        );
        // Reshape is a zero-cost view — just reinterprets the shape.
        // Uses Identity op (compiled as buffer alias, no GPU dispatch).
        let ty = TensorType::new(new_shape.to_vec(), self.node(x).ty.dtype);
        self.add_raw_node(Op::Identity, vec![x], ty)
    }

    /// Copy `x` into a distinct intermediate buffer.
    ///
    /// This is a memory-placement barrier rather than an algebraic operation:
    /// compilation always emits the copy and pointwise fusion does not remove
    /// it. The returned tensor has the same type and propagates gradients to
    /// `x` unchanged.
    pub fn materialize(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        assert_eq!(
            ty.dtype,
            DType::F32,
            "materialize only supports f32 tensors"
        );
        self.add_raw_node(Op::Materialize, vec![x], ty)
    }

    /// Forward identity, backward zero — the "detach" / `stop_gradient`
    /// op. Use when a value is consumed by two branches and only one
    /// should send gradient back to the producer.
    pub fn stop_gradient(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::StopGradient, vec![x], ty)
    }

    /// Element-wise division: `a / b` = `a * recip(b)`.
    pub fn div(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let r = self.recip(b);
        self.mul(a, r)
    }

    // --- Loss ---

    /// Mean squared error: `mean((pred - target)²)`.
    pub fn mse_loss(&mut self, pred: NodeId, target: NodeId) -> NodeId {
        let diff = self.neg(target);
        let diff = self.add(pred, diff);
        let sq = self.mul(diff, diff);
        self.mean_all(sq)
    }

    /// L1 / mean absolute error: `mean(|pred - target|)`.
    pub fn l1_loss(&mut self, pred: NodeId, target: NodeId) -> NodeId {
        let diff = self.neg(target);
        let diff = self.add(pred, diff);
        let a = self.abs(diff);
        self.mean_all(a)
    }

    /// Swap the last two axes, preserving any leading batch axes.
    #[track_caller]
    pub fn transpose(&mut self, x: NodeId) -> NodeId {
        let x_shape = &self.node(x).ty.shape;
        assert!(x_shape.len() >= 2, "transpose requires at least 2D tensor");
        let mut shape = x_shape.clone();
        let rank = shape.len();
        shape.swap(rank - 2, rank - 1);
        let ty = TensorType::f32(shape);
        self.add_node(Op::Transpose, vec![x], ty)
    }

    /// Reorder the axes of `x`: output axis `d` is input axis `perm[d]`.
    /// Rank at most 4.
    #[track_caller]
    pub fn permute(&mut self, x: NodeId, perm: &[usize]) -> NodeId {
        assert_eq!(
            self.node(x).ty.dtype,
            DType::F32,
            "permute moves F32 elements"
        );
        let shape = self.node(x).ty.shape.clone();
        assert_eq!(perm.len(), shape.len(), "permute needs one entry per axis");
        assert!(shape.len() <= 4, "permute supports rank at most 4");
        let mut seen = [false; 4];
        for &axis in perm {
            assert!(
                axis < perm.len() && !seen[axis],
                "{perm:?} is not a permutation"
            );
            seen[axis] = true;
        }
        let out: Vec<usize> = perm.iter().map(|&axis| shape[axis]).collect();
        self.add_node(
            Op::Permute {
                perm: perm.to_vec(),
            },
            vec![x],
            TensorType::f32(out),
        )
    }

    /// Repeat the unit axes of `x` to `shape`, of the same rank (at most
    /// 4): every other axis must already match.
    #[track_caller]
    pub fn broadcast_to(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        let ty = &self.node(x).ty;
        assert_eq!(ty.dtype, DType::F32, "broadcast_to moves F32 elements");
        assert!(shape.len() <= 4, "broadcast_to supports rank at most 4");
        assert_eq!(ty.rank(), shape.len(), "broadcast_to keeps the rank");
        assert!(
            ty.shape.iter().zip(shape).all(|(&a, &b)| a == b || a == 1),
            "cannot broadcast {:?} to {shape:?}",
            ty.shape
        );
        if ty.shape == shape {
            return x;
        }
        self.add_node(Op::BroadcastTo, vec![x], TensorType::f32(shape.to_vec()))
    }

    // --- Reductions ---

    pub fn sum_all(&mut self, x: NodeId) -> NodeId {
        let ty = TensorType::f32(vec![1]);
        self.add_node(Op::SumAll, vec![x], ty)
    }

    pub fn mean_all(&mut self, x: NodeId) -> NodeId {
        let ty = TensorType::f32(vec![1]);
        self.add_node(Op::MeanAll, vec![x], ty)
    }

    /// Row-wise sum over the inner axis: `x: [M, N] → [M, 1]`. Equivalent
    /// to `matmul(x, ones[N, 1])` but lowers to a fused-able reduction
    /// kernel.
    #[track_caller]
    pub fn sum_inner(&mut self, x: NodeId) -> NodeId {
        let shape = &self.node(x).ty.shape;
        assert_eq!(
            shape.len(),
            2,
            "sum_inner expects a 2D [M, N] input, got shape {shape:?}"
        );
        let m = shape[0];
        let ty = TensorType::f32(vec![m, 1]);
        self.add_node(Op::SumInner, vec![x], ty)
    }

    /// Row-wise maximum over the inner axis: `x: [M, N] → [M, 1]`.
    #[track_caller]
    pub fn max_inner(&mut self, x: NodeId) -> NodeId {
        let shape = &self.node(x).ty.shape;
        assert_eq!(
            shape.len(),
            2,
            "max_inner expects a 2D [M, N] input, got shape {shape:?}"
        );
        assert!(shape[1] > 0, "max_inner needs a non-empty inner row");
        assert_eq!(
            self.node(x).ty.dtype,
            DType::F32,
            "max_inner reduces F32 storage"
        );
        let ty = TensorType::f32(vec![shape[0], 1]);
        self.add_node(Op::MaxInner, vec![x], ty)
    }

    /// Column of the first maximum of each nonempty F32 row, as an exact F32
    /// index: `x: [M, N] → [M, 1]`, like `torch.argmax(x, dim=1)`. Equal
    /// values tie to the lowest column, including signed zeros and
    /// infinities; rows holding NaN are unspecified. A selection has no
    /// derivative. Columns must be exact in F32 (`N <= 2^24`).
    #[track_caller]
    pub fn argmax_inner(&mut self, x: NodeId) -> NodeId {
        self.top_k(x, 1)
    }

    /// Columns of the `k` largest values of each nonempty F32 row, as exact
    /// F32 indices: `x: [M, N] → [M, k]`, descending with lowest-column
    /// tie-break. `k == 1` is [`Self::argmax_inner`]. A selection has no
    /// derivative.
    #[track_caller]
    pub fn top_k(&mut self, x: NodeId, k: u32) -> NodeId {
        let ty = &self.node(x).ty;
        assert_eq!(ty.dtype, DType::F32, "top_k expects F32 values");
        assert_eq!(ty.rank(), 2, "top_k expects [rows, columns]");
        let (rows, columns) = (ty.shape[0], ty.shape[1]);
        assert!(
            (1..=1 << 24).contains(&columns),
            "top_k needs 1..=2^24 columns, got {columns}"
        );
        assert!(
            k > 0 && (k as usize) <= columns,
            "top_k requires 1 <= k <= columns, got k={k} columns={columns}"
        );
        assert!(
            rows > 0
                && rows
                    .checked_mul(columns)
                    .is_some_and(|len| len <= u32::MAX as usize),
            "top_k needs 1..=u32::MAX elements"
        );
        if k == 1 {
            // Lowering packs narrow rows into one workgroup, one row otherwise.
            let packed_rows = if columns <= 32 {
                256 / columns.next_power_of_two()
            } else {
                1
            };
            assert!(
                rows.div_ceil(packed_rows) <= 65535,
                "argmax_inner rows exceed one portable dispatch"
            );
        } else {
            assert!(k <= 32, "top_k currently supports k <= 32, got k={k}");
            assert!(
                rows <= 65535,
                "top_k rows ({rows}) exceed one portable dispatch"
            );
        }
        self.add_node(
            Op::TopK { k },
            vec![x],
            TensorType::f32(vec![rows, k as usize]),
        )
    }

    /// One-hot rows of integer F32 `indices`: `[M]` or `[M, 1]` →
    /// `[M, classes]`, with 1 in the indexed column and 0 elsewhere, like
    /// `torch.nn.functional.one_hot`. An index outside `0..classes` gives a
    /// row of zeros; a fractional one is unspecified. There is no gradient.
    ///
    /// Spelled in primitives as `relu(1 - |index - column|)`. Subtracting
    /// the row of column numbers is a bias, so all the arithmetic after
    /// broadcasting the index fuses into one pointwise kernel.
    #[track_caller]
    pub fn one_hot(&mut self, indices: NodeId, classes: usize) -> NodeId {
        let ty = &self.node(indices).ty;
        assert_eq!(ty.dtype, DType::F32, "one_hot expects F32 indices");
        let rows = ty.shape[0];
        assert!(
            ty.shape == [rows] || ty.shape == [rows, 1],
            "one_hot expects [rows] or [rows, 1] indices, got {:?}",
            ty.shape
        );
        assert!(
            (1..=1 << 24).contains(&classes),
            "one_hot needs 1..=2^24 classes, got {classes}"
        );
        let indices = if ty.rank() == 1 {
            self.view(indices, &[rows, 1])
        } else {
            indices
        };
        let spread = self.broadcast_inner(indices, classes);
        let columns = self.constant((0..classes).map(|c| -(c as f32)).collect(), &[classes]);
        let offset = self.bias_add(spread, columns);
        let distance = self.abs(offset);
        let closeness = self.neg(distance);
        let closeness = self.add_scalar(closeness, 1.0);
        let hot = self.relu(closeness);
        // A selection: nothing upstream of it trains through the indices.
        self.stop_gradient(hot)
    }

    /// One-hot rows selecting the first maximum of each row of `x`:
    /// `one_hot(argmax_inner(x), N)`, as in hard Gumbel-max sampling.
    #[track_caller]
    pub fn argmax_one_hot(&mut self, x: NodeId) -> NodeId {
        let classes = self.node(x).ty.shape.get(1).copied().unwrap_or(0);
        let indices = self.argmax_inner(x);
        self.one_hot(indices, classes)
    }

    /// Row-wise mean over the inner axis: `x: [M, N] → [M, 1]`, spelled
    /// as the sum scaled by `1 / N`.
    #[track_caller]
    pub fn mean_inner(&mut self, x: NodeId) -> NodeId {
        let inner = self.node(x).ty.shape.get(1).copied().unwrap_or(0);
        let sum = self.sum_inner(x);
        self.scale(sum, mean_factor(inner))
    }

    /// Repeat each scalar row of `x: [M, 1]` across `inner` columns.
    pub fn broadcast_inner(&mut self, x: NodeId, inner: usize) -> NodeId {
        let shape = &self.node(x).ty.shape;
        assert_eq!(
            shape.len(),
            2,
            "broadcast_inner expects a 2D [M, 1] input, got shape {shape:?}"
        );
        assert_eq!(shape[1], 1, "broadcast_inner expects one input column");
        assert!(
            inner > 0,
            "broadcast_inner needs at least one output column"
        );
        let inner_u32 = u32::try_from(inner).expect("broadcast_inner width exceeds u32");
        let ty = TensorType::f32(vec![shape[0], inner]);
        self.add_raw_node(Op::BroadcastInner { inner: inner_u32 }, vec![x], ty)
    }

    /// Normalize each row of `x: [M, N]` by
    /// `relu(sum(row) - floor) + floor`.
    ///
    /// Rows whose sum does not exceed `floor` keep a normalized sum below one
    /// instead of being forced to sum to one. This is useful for non-negative
    /// weights that may all underflow to zero.
    pub fn normalize_inner_sum(&mut self, x: NodeId, floor: f32) -> NodeId {
        let ty = self.node(x).ty.clone();
        assert_eq!(
            ty.shape.len(),
            2,
            "normalize_inner_sum expects a 2D [M, N] input, got {:?}",
            ty.shape
        );
        assert_eq!(
            ty.dtype,
            DType::F32,
            "normalize_inner_sum expects an f32 input"
        );
        assert!(
            ty.shape[1] > 0,
            "normalize_inner_sum needs a non-empty inner row"
        );
        assert!(
            floor.is_finite() && floor > 0.0,
            "normalize_inner_sum floor must be positive and finite"
        );
        let inner = u32::try_from(ty.shape[1]).expect("normalize_inner_sum width exceeds u32");
        self.add_raw_node(Op::NormalizeInnerSum { inner, floor }, vec![x], ty)
    }

    /// Compute squared distances from every `[M, D]` row in `left` to its
    /// `pairs` consecutive rows in `right: [M * pairs, D]`.
    pub fn pairwise_squared_distance(
        &mut self,
        left: NodeId,
        right: NodeId,
        pairs: usize,
    ) -> NodeId {
        let left_shape = self.node(left).ty.shape.clone();
        let right_shape = self.node(right).ty.shape.clone();
        assert_eq!(
            left_shape.len(),
            2,
            "pairwise_squared_distance expects a 2D left input, got {left_shape:?}"
        );
        assert_eq!(
            right_shape.len(),
            2,
            "pairwise_squared_distance expects a 2D right input, got {right_shape:?}"
        );
        assert!(
            left_shape[1] > 0,
            "pairwise distance rows must be non-empty"
        );
        assert!(pairs > 0, "pairwise distance needs at least one pair");
        let right_rows = left_shape[0]
            .checked_mul(pairs)
            .expect("pairwise distance row count overflows usize");
        assert_eq!(
            right_shape,
            [right_rows, left_shape[1]],
            "pairwise distance right shape must be [M * pairs, D]"
        );
        u32::try_from(left_shape[1]).expect("pairwise distance width exceeds u32");
        let pairs = u32::try_from(pairs).expect("pairwise distance pair count exceeds u32");
        let ty = TensorType::f32(vec![left_shape[0], pairs as usize]);
        self.add_raw_node(Op::PairwiseSquaredDistance { pairs }, vec![left, right], ty)
    }

    /// Remove each `[M, D]` unit direction's component from its `pairs`
    /// consecutive vectors in `[M * pairs, D]`.
    pub fn pairwise_vector_rejection(
        &mut self,
        vectors: NodeId,
        directions: NodeId,
        pairs: usize,
    ) -> NodeId {
        let vector_ty = self.node(vectors).ty.clone();
        let direction_shape = self.node(directions).ty.shape.clone();
        assert_eq!(
            vector_ty.shape.len(),
            2,
            "pairwise_vector_rejection expects 2D vectors, got {:?}",
            vector_ty.shape
        );
        assert_eq!(
            direction_shape.len(),
            2,
            "pairwise_vector_rejection expects 2D directions, got {direction_shape:?}"
        );
        assert!(
            vector_ty.shape[1] > 0,
            "pairwise vector rows must be non-empty"
        );
        assert!(
            pairs > 0,
            "pairwise vector rejection needs at least one pair"
        );
        let vector_rows = direction_shape[0]
            .checked_mul(pairs)
            .expect("pairwise vector row count overflows usize");
        assert_eq!(
            vector_ty.shape,
            [vector_rows, direction_shape[1]],
            "pairwise vectors must have shape [M * pairs, D]"
        );
        u32::try_from(direction_shape[1]).expect("pairwise vector width exceeds u32");
        let pairs = u32::try_from(pairs).expect("pairwise vector pair count exceeds u32");
        self.add_raw_node(
            Op::PairwiseVectorRejection { pairs },
            vec![vectors, directions],
            vector_ty,
        )
    }

    /// Exclusive cumulative sum over the inner axis of a 2D tensor.
    ///
    /// With `reverse = false`, each output contains the sum of values before
    /// it in the row. With `reverse = true`, it contains the sum after it.
    pub fn exclusive_cumsum(&mut self, x: NodeId, reverse: bool) -> NodeId {
        let ty = self.node(x).ty.clone();
        assert_eq!(
            ty.shape.len(),
            2,
            "exclusive_cumsum expects a 2D [M, N] input, got shape {:?}",
            ty.shape
        );
        assert_eq!(
            ty.dtype,
            DType::F32,
            "exclusive_cumsum expects an f32 input"
        );
        self.add_node(Op::ExclusiveCumsum { reverse }, vec![x], ty)
    }

    /// Shift each row by `offset` elements along its inner axis.
    ///
    /// Positive offsets move values toward larger indices; negative offsets
    /// move them toward smaller indices. Newly uncovered elements are zero.
    pub fn shift_inner(&mut self, x: NodeId, offset: i32) -> NodeId {
        let ty = self.node(x).ty.clone();
        assert_eq!(
            ty.shape.len(),
            2,
            "shift_inner expects a 2D [M, N] input, got shape {:?}",
            ty.shape
        );
        assert_eq!(ty.dtype, DType::F32, "shift_inner expects an f32 input");
        assert_ne!(
            offset,
            i32::MIN,
            "shift_inner offset must be safely negatable"
        );
        self.add_node(Op::ShiftInner { offset }, vec![x], ty)
    }

    pub fn softmax(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Softmax, vec![x], ty)
    }

    pub fn log_softmax(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::LogSoftmax, vec![x], ty)
    }

    // --- Transformer ops ---

    pub fn silu(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Silu, vec![x], ty)
    }

    /// Fused SwiGLU: silu(gate) * up. gate and up must have the same shape.
    pub fn swiglu(&mut self, gate: NodeId, up: NodeId) -> NodeId {
        let ty = self.node(gate).ty.clone();
        self.add_node(Op::SwiGLU, vec![gate, up], ty)
    }

    /// SwiGLU on concatenated input: input[M, 2*N] → output[M, N].
    /// Reads gate from first half, up from second half.
    #[track_caller]
    pub fn swiglu_concat(&mut self, input: NodeId) -> NodeId {
        let in_shape = &self.node(input).ty.shape;
        assert_eq!(in_shape.len(), 2);
        assert_eq!(in_shape[1] % 2, 0, "SwiGLUConcat requires even N");
        let ty = TensorType::f32(vec![in_shape[0], in_shape[1] / 2]);
        self.add_raw_node(Op::SwiGLUConcat, vec![input], ty)
    }

    /// Fused GeGLU: gelu(gate) * up. gate and up must have the same shape.
    pub fn geglu(&mut self, gate: NodeId, up: NodeId) -> NodeId {
        let ty = self.node(gate).ty.clone();
        self.add_node(Op::GeGLU, vec![gate, up], ty)
    }

    /// GeGLU on concatenated input: input[M, 2*N] → output[M, N].
    #[track_caller]
    pub fn geglu_concat(&mut self, input: NodeId) -> NodeId {
        let in_shape = &self.node(input).ty.shape;
        assert_eq!(in_shape.len(), 2);
        assert_eq!(in_shape[1] % 2, 0, "GeGLUConcat requires even N");
        let ty = TensorType::f32(vec![in_shape[0], in_shape[1] / 2]);
        self.add_raw_node(Op::GeGLUConcat, vec![input], ty)
    }

    /// Fused SwiGLU backward: grad_gate = grad_out * up * dsilu(gate)
    pub fn swiglu_grad_gate(&mut self, grad_out: NodeId, gate: NodeId, up: NodeId) -> NodeId {
        let ty = self.node(gate).ty.clone();
        self.add_raw_node(Op::SwiGLUGradGate, vec![grad_out, gate, up], ty)
    }

    /// Fused SwiGLU backward: grad_up = grad_out * silu(gate)
    pub fn swiglu_grad_up(&mut self, grad_out: NodeId, gate: NodeId) -> NodeId {
        let ty = self.node(gate).ty.clone();
        self.add_raw_node(Op::SwiGLUGradUp, vec![grad_out, gate], ty)
    }

    /// Fused Silu backward: grad_x = grad_out * dsilu(x)
    pub fn silu_grad(&mut self, grad_out: NodeId, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_raw_node(Op::SiluGrad, vec![grad_out, x], ty)
    }

    #[track_caller]
    pub fn rms_norm(&mut self, x: NodeId, weight: NodeId, eps: f32) -> NodeId {
        let x_shape = &self.node(x).ty.shape;
        let w_shape = &self.node(weight).ty.shape;
        assert_eq!(x_shape.len(), 2, "rms_norm requires 2D input");
        assert_eq!(w_shape.len(), 1, "rms_norm weight must be 1D");
        assert_eq!(
            x_shape[1], w_shape[0],
            "rms_norm weight size must match last dim"
        );
        let ty = self.node(x).ty.clone();
        self.add_node(Op::RmsNorm { eps }, vec![x, weight], ty)
    }

    pub fn rms_norm_grad_w(&mut self, dy: NodeId, x: NodeId, w: NodeId, eps: f32) -> NodeId {
        let w_ty = self.node(w).ty.clone();
        self.add_raw_node(Op::RmsNormGradW { eps }, vec![dy, x, w], w_ty)
    }

    pub fn rms_norm_grad_x(&mut self, dy: NodeId, x: NodeId, w: NodeId, eps: f32) -> NodeId {
        let x_ty = self.node(x).ty.clone();
        self.add_raw_node(Op::RmsNormGradX { eps }, vec![dy, x, w], x_ty)
    }

    pub fn layer_norm_grad_wb(&mut self, dy: NodeId, x: NodeId, w: NodeId, eps: f32) -> NodeId {
        let w_ty = self.node(w).ty.clone();
        self.add_raw_node(Op::LayerNormGradWB { eps }, vec![dy, x, w], w_ty)
    }

    pub fn layer_norm_grad_x(&mut self, dy: NodeId, x: NodeId, w: NodeId, eps: f32) -> NodeId {
        let x_ty = self.node(x).ty.clone();
        self.add_raw_node(Op::LayerNormGradX { eps }, vec![dy, x, w], x_ty)
    }

    pub fn input_u32(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::new(shape.to_vec(), DType::U32);
        self.add_node(
            Op::Input {
                name: name.to_string(),
            },
            vec![],
            ty,
        )
    }

    #[track_caller]
    pub fn embedding(&mut self, indices: NodeId, table: NodeId) -> NodeId {
        let idx_shape = &self.node(indices).ty.shape;
        let tbl_shape = &self.node(table).ty.shape;
        assert_eq!(
            self.node(indices).ty.dtype,
            DType::U32,
            "embedding indices must be U32"
        );
        assert_eq!(idx_shape.len(), 1, "embedding indices must be 1D");
        assert_eq!(tbl_shape.len(), 2, "embedding table must be 2D");
        let seq_len = idx_shape[0];
        let hidden = tbl_shape[1];
        let ty = TensorType::f32(vec![seq_len, hidden]);
        self.add_node(Op::Embedding, vec![indices, table], ty)
    }

    /// Cast an f32 tensor to f16 (same shape, `DType::F16`). Forward
    /// rounds to half precision; backward is the identity (the standard
    /// mixed-precision "straight-through" — f32 master weights, f16 copy
    /// for a bandwidth-bound forward read). Pair with [`Self::embedding_f16`]
    /// to halve the bytes read by a scattered gather.
    pub fn to_f16(&mut self, x: NodeId) -> NodeId {
        let shape = self.node(x).ty.shape.clone();
        let ty = TensorType::new(shape, DType::F16);
        self.add_node(Op::ToF16, vec![x], ty)
    }

    /// Round F32 values into native BF16 storage. Gradients remain F32.
    pub fn to_bf16(&mut self, x: NodeId) -> NodeId {
        let input = &self.node(x).ty;
        assert_eq!(input.dtype, DType::F32);
        let ty = TensorType::new(input.shape.clone(), DType::BF16);
        self.add_node(Op::ToBF16, vec![x], ty)
    }

    /// Widen BF16 storage to F32 without changing its values.
    pub fn from_bf16(&mut self, x: NodeId) -> NodeId {
        let input = &self.node(x).ty;
        assert_eq!(input.dtype, DType::BF16);
        let ty = TensorType::f32(input.shape.clone());
        self.add_node(Op::FromBF16, vec![x], ty)
    }

    /// Embedding gather from an **f16** table → f32 output. Same as
    /// [`Self::embedding`] but the table is `DType::F16` (half the bytes
    /// read per gathered element). Backward scatter-adds f32 gradients
    /// into the table's grad (so it composes with `to_f16` → the f32
    /// parameter).
    #[track_caller]
    pub fn embedding_f16(&mut self, indices: NodeId, table: NodeId) -> NodeId {
        let idx_shape = &self.node(indices).ty.shape;
        let tbl = self.node(table);
        assert_eq!(
            self.node(indices).ty.dtype,
            DType::U32,
            "embedding_f16 indices must be U32"
        );
        assert_eq!(
            tbl.ty.dtype,
            DType::F16,
            "embedding_f16 table must be F16 (use to_f16)"
        );
        assert_eq!(idx_shape.len(), 1, "embedding_f16 indices must be 1D");
        assert_eq!(tbl.ty.shape.len(), 2, "embedding_f16 table must be 2D");
        let seq_len = idx_shape[0];
        let hidden = tbl.ty.shape[1];
        let ty = TensorType::f32(vec![seq_len, hidden]);
        self.add_node(Op::Embedding, vec![indices, table], ty)
    }

    /// Embedding gather from a **Q8** table → f32 output, for inference.
    ///
    /// The table is a [`Self::parameter_q8`] shaped `[hidden, vocab]`, the
    /// orientation of a matmul weight, so `matmul(x, table)` reads the same
    /// buffer as a tied output head. `hidden` must be a multiple of 32.
    #[track_caller]
    pub fn embedding_q8(&mut self, indices: NodeId, table: NodeId) -> NodeId {
        let idx_shape = &self.node(indices).ty.shape;
        let tbl = self.node(table);
        assert_eq!(
            self.node(indices).ty.dtype,
            DType::U32,
            "embedding_q8 indices must be U32"
        );
        assert_eq!(
            tbl.ty.dtype,
            DType::Q8_0,
            "embedding_q8 table must be Q8 (use parameter_q8)"
        );
        assert_eq!(idx_shape.len(), 1, "embedding_q8 indices must be 1D");
        assert_eq!(tbl.ty.shape.len(), 2, "embedding_q8 table must be 2D");
        let seq_len = idx_shape[0];
        let hidden = tbl.ty.shape[0];
        assert!(
            hidden.is_multiple_of(32),
            "embedding_q8 hidden size {hidden} is not a multiple of 32"
        );
        let ty = TensorType::f32(vec![seq_len, hidden]);
        self.add_node(Op::Embedding, vec![indices, table], ty)
    }

    /// Embedding gather from a GGML **Q6_K** table → f32 output, for
    /// inference.
    ///
    /// Like [`Self::embedding_q8`], the table is a [`Self::parameter_q6k`]
    /// shaped `[hidden, vocab]`, so a tied output head can `matmul` by the
    /// same buffer. `hidden` must be a multiple of 256, the superblock.
    #[track_caller]
    pub fn embedding_q6k(&mut self, indices: NodeId, table: NodeId) -> NodeId {
        let idx_shape = &self.node(indices).ty.shape;
        let tbl = self.node(table);
        assert_eq!(
            self.node(indices).ty.dtype,
            DType::U32,
            "embedding_q6k indices must be U32"
        );
        assert_eq!(
            tbl.ty.dtype,
            DType::Q6K,
            "embedding_q6k table must be Q6_K (use parameter_q6k)"
        );
        assert_eq!(idx_shape.len(), 1, "embedding_q6k indices must be 1D");
        assert_eq!(tbl.ty.shape.len(), 2, "embedding_q6k table must be 2D");
        let seq_len = idx_shape[0];
        let hidden = tbl.ty.shape[0];
        assert!(
            hidden.is_multiple_of(256),
            "embedding_q6k hidden size {hidden} is not a multiple of 256"
        );
        let ty = TensorType::f32(vec![seq_len, hidden]);
        self.add_node(Op::Embedding, vec![indices, table], ty)
    }

    /// Store matrix weights as f16 for an inference graph.
    ///
    /// Converts every f32 parameter whose only uses are the weight operand of
    /// a dense matrix product or the table of an embedding gather. Uploads
    /// round f32 values to f16; kernels read f16 and compute in f32.
    /// Parameters with any other use, and graph outputs, stay f32. Returns
    /// the names of the converted parameters. Training graphs need f32
    /// master parameters, so call this only before building inference.
    ///
    /// This reduces weight storage, not necessarily latency: some devices
    /// and shapes lose a faster f32-storage kernel. Measure the target model
    /// before enabling it as a performance optimization.
    pub fn store_weights_f16(&mut self) -> Vec<String> {
        let mut eligible = vec![true; self.nodes.len()];
        let mut used = vec![false; self.nodes.len()];
        for node in &self.nodes {
            for (position, &input) in node.inputs.iter().enumerate() {
                used[input as usize] = true;
                let weight_operand = position == 1
                    && matches!(
                        node.op,
                        Op::MatMul {
                            transpose: MatMulTranspose::None | MatMulTranspose::B,
                            batch: MatMulBatch::Plain,
                            ..
                        } | Op::Embedding
                    );
                if !weight_operand {
                    eligible[input as usize] = false;
                }
            }
        }
        for &output in &self.outputs {
            eligible[output as usize] = false;
        }
        let mut converted = Vec::new();
        for node in &mut self.nodes {
            if let Op::Parameter { ref name } = node.op
                && node.ty.dtype == DType::F32
                && used[node.id as usize]
                && eligible[node.id as usize]
            {
                node.ty.dtype = DType::F16;
                converted.push(name.clone());
            }
        }
        converted
    }

    /// Scatter-add: accumulate `src[i]` rows into `output[indices[i]]`.
    #[track_caller]
    pub fn scatter_add(&mut self, indices: NodeId, src: NodeId, vocab_size: usize) -> NodeId {
        let src_shape = &self.node(src).ty.shape;
        assert_eq!(src_shape.len(), 2);
        let embed_dim = src_shape[1];
        let ty = TensorType::f32(vec![vocab_size, embed_dim]);
        self.add_node(Op::ScatterAdd { vocab_size }, vec![indices, src], ty)
    }

    pub fn rope(&mut self, x: NodeId, theta: f32, head_dim: u32) -> NodeId {
        self.rope_with_offset(x, theta, 0, head_dim)
    }

    pub fn rope_grad(
        &mut self,
        grad_output: NodeId,
        theta: f32,
        pos_offset: u32,
        head_dim: u32,
    ) -> NodeId {
        let ty = self.node(grad_output).ty.clone();
        self.add_raw_node(
            Op::RoPEGrad {
                theta,
                pos_offset,
                head_dim,
            },
            vec![grad_output],
            ty,
        )
    }

    #[track_caller]
    pub fn rope_with_offset(
        &mut self,
        x: NodeId,
        theta: f32,
        pos_offset: u32,
        head_dim: u32,
    ) -> NodeId {
        let x_shape = &self.node(x).ty.shape;
        assert_eq!(x_shape.len(), 2, "rope requires 2D input");
        let dim = u32::try_from(x_shape[1]).expect("rope head dimension exceeds u32");
        assert_eq!(dim % 2, 0, "rope requires even last dim");
        assert_eq!(dim % head_dim, 0, "rope: dim must be divisible by head_dim");
        assert_eq!(head_dim % 2, 0, "rope: head_dim must be even");
        let ty = self.node(x).ty.clone();
        self.add_node(
            Op::RoPE {
                theta,
                pos_offset,
                head_dim,
                freq_factors: false,
            },
            vec![x],
            ty,
        )
    }

    /// RoPE with a dynamic position offset read from an input buffer.
    /// The position for each row is `row_index + offset_buf[0]`.
    #[track_caller]
    pub fn rope_dynamic_offset(
        &mut self,
        x: NodeId,
        theta: f32,
        offset_input: NodeId,
        head_dim: u32,
    ) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(
            Op::RoPE {
                theta,
                pos_offset: 0,
                head_dim,
                freq_factors: false,
            },
            vec![x, offset_input],
            ty,
        )
    }

    /// [`Self::rope_dynamic_offset`] with a per-pair divisor, GGML's
    /// `rope_freqs` spelling.
    #[track_caller]
    pub fn rope_dynamic_offset_factors(
        &mut self,
        x: NodeId,
        theta: f32,
        offset_input: NodeId,
        head_dim: u32,
        factors: NodeId,
    ) -> NodeId {
        let x_shape = &self.node(x).ty.shape;
        assert_eq!(x_shape.len(), 2, "rope requires 2D input");
        let dim = u32::try_from(x_shape[1]).expect("rope head dimension exceeds u32");
        assert_eq!(dim % 2, 0, "rope requires even last dim");
        assert_eq!(dim % head_dim, 0, "rope: dim must be divisible by head_dim");
        assert_eq!(head_dim % 2, 0, "rope: head_dim must be even");
        let factor_ty = &self.node(factors).ty;
        assert_eq!(factor_ty.dtype, DType::F32, "rope factors must be f32");
        assert_eq!(
            factor_ty.shape,
            vec![(head_dim / 2) as usize],
            "rope factors must have one value per pair in a head"
        );
        let ty = self.node(x).ty.clone();
        self.add_node(
            Op::RoPE {
                theta,
                pos_offset: 0,
                head_dim,
                freq_factors: true,
            },
            vec![x, offset_input, factors],
            ty,
        )
    }

    /// Apply RoPE using one explicit position per row.
    #[track_caller]
    pub fn rope_with_positions(
        &mut self,
        x: NodeId,
        theta: f32,
        positions: NodeId,
        head_dim: u32,
    ) -> NodeId {
        let x_shape = &self.node(x).ty.shape;
        assert_eq!(x_shape.len(), 2, "rope requires 2D input");
        let dim = u32::try_from(x_shape[1]).expect("rope head dimension exceeds u32");
        assert_eq!(dim % 2, 0, "rope requires even last dim");
        assert_eq!(dim % head_dim, 0, "rope: dim must be divisible by head_dim");
        assert_eq!(head_dim % 2, 0, "rope: head_dim must be even");
        let position_ty = &self.node(positions).ty;
        assert_eq!(position_ty.dtype, DType::U32, "rope positions must be U32");
        assert_eq!(
            position_ty.shape,
            vec![x_shape[0]],
            "rope needs one position per row"
        );
        let ty = self.node(x).ty.clone();
        self.add_node(
            Op::RoPEPositions { theta, head_dim },
            vec![x, positions],
            ty,
        )
    }

    /// Apply adjacent-pair, three-axis RoPE using one signed `(frame, y, x)`
    /// position per row.
    #[track_caller]
    pub fn axial_rope_with_positions(
        &mut self,
        x: NodeId,
        theta: f32,
        positions: NodeId,
        head_dim: u32,
        axes_dim: [u32; 3],
    ) -> NodeId {
        let x_shape = &self.node(x).ty.shape;
        assert_eq!(x_shape.len(), 2, "axial rope requires 2D input");
        let dim = u32::try_from(x_shape[1]).expect("rope dimension exceeds u32");
        assert!(head_dim > 0, "axial rope requires a nonzero head dimension");
        assert_eq!(dim % head_dim, 0, "rope: dim must be divisible by head_dim");
        assert!(
            axes_dim
                .iter()
                .all(|axis| *axis > 0 && axis.is_multiple_of(2)),
            "axial rope axis dimensions must be nonzero and even"
        );
        assert_eq!(
            axes_dim.iter().sum::<u32>(),
            head_dim,
            "axial rope axis dimensions must sum to head_dim"
        );
        let position_ty = &self.node(positions).ty;
        assert_eq!(
            position_ty.dtype,
            DType::F32,
            "axial rope positions must be F32"
        );
        assert_eq!(position_ty.shape, vec![x_shape[0], 3]);
        let ty = self.node(x).ty.clone();
        self.add_node(
            Op::AxialRoPE {
                theta,
                head_dim,
                axes_dim,
            },
            vec![x, positions],
            ty,
        )
    }

    #[track_caller]
    fn attention_type(
        &self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> TensorType {
        let q_shape = &self.node(q).ty.shape;
        let k_shape = &self.node(k).ty.shape;
        let v_shape = &self.node(v).ty.shape;
        assert_eq!(q_shape.len(), 2, "q must be 2D");
        assert_eq!(k_shape.len(), 2, "k must be 2D");
        assert_eq!(v_shape.len(), 2, "v must be 2D");
        assert_eq!(
            q_shape[1],
            (num_heads * head_dim) as usize,
            "q dim mismatch"
        );
        assert_eq!(
            k_shape[1],
            (num_kv_heads * head_dim) as usize,
            "k dim mismatch"
        );
        assert_eq!(
            v_shape[1],
            (num_kv_heads * head_dim) as usize,
            "v dim mismatch"
        );
        assert_eq!(v_shape[0], k_shape[0], "v seq must match k seq");
        TensorType::f32(q_shape.clone())
    }

    #[track_caller]
    pub fn causal_attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> NodeId {
        let ty = self.attention_type(q, k, v, num_heads, num_kv_heads, head_dim);
        assert_eq!(
            self.node(k).ty.shape[0],
            ty.shape[0],
            "k seq must match q seq"
        );
        self.add_node(
            Op::CausalAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            },
            vec![q, k, v],
            ty,
        )
    }

    /// Sliding-window causal attention with GQA.
    ///
    /// Same as `causal_attention` but each position only attends to the
    /// last `window_size` positions (inclusive).
    #[track_caller]
    pub fn sliding_window_attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        window_size: u32,
    ) -> NodeId {
        let ty = self.attention_type(q, k, v, num_heads, num_kv_heads, head_dim);
        assert_eq!(
            self.node(k).ty.shape[0],
            ty.shape[0],
            "k seq must match q seq"
        );
        assert!(window_size > 0, "window_size must be > 0");
        self.add_node(
            Op::SlidingWindowAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                window_size,
            },
            vec![q, k, v],
            ty,
        )
    }

    // --- GroupNorm ops ---

    /// Group normalization. Input is flat `[N*C*H*W]`, weight `[C]`, bias `[C]`.
    pub fn group_norm(
        &mut self,
        x: NodeId,
        weight: NodeId,
        bias: NodeId,
        _batch: u32,
        channels: u32,
        spatial: u32,
        num_groups: u32,
        eps: f32,
    ) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(
            Op::GroupNorm {
                num_groups,
                eps,
                channels,
                spatial,
            },
            vec![x, weight, bias],
            ty,
        )
    }

    /// GroupNorm backward w.r.t. input.
    pub fn group_norm_grad_input(
        &mut self,
        grad_output: NodeId,
        input: NodeId,
        weight: NodeId,
        batch: u32,
        channels: u32,
        spatial: u32,
        num_groups: u32,
        eps: f32,
    ) -> NodeId {
        let in_size = batch as usize * channels as usize * spatial as usize;
        let ty = TensorType::f32(vec![in_size]);
        self.add_raw_node(
            Op::GroupNormGradInput {
                num_groups,
                eps,
                channels,
                spatial,
            },
            vec![grad_output, input, weight],
            ty,
        )
    }

    /// GroupNorm backward w.r.t. weight+bias (concatenated `[2*C]` output).
    pub fn group_norm_grad_weight_bias(
        &mut self,
        grad_output: NodeId,
        input: NodeId,
        channels: u32,
        spatial: u32,
        num_groups: u32,
        eps: f32,
    ) -> NodeId {
        let ty = TensorType::f32(vec![2 * channels as usize]);
        self.add_raw_node(
            Op::GroupNormGradWeightBias {
                num_groups,
                eps,
                channels,
                spatial,
            },
            vec![grad_output, input],
            ty,
        )
    }

    // --- Concat / Split ops ---

    /// Concatenate two tensors along the channel dimension (NCHW).
    /// Both inputs must be flat 1D tensors. `spatial` = H * W.
    pub fn concat(
        &mut self,
        a: NodeId,
        b: NodeId,
        batch: u32,
        channels_a: u32,
        channels_b: u32,
        spatial: u32,
    ) -> NodeId {
        let total = batch as usize * (channels_a + channels_b) as usize * spatial as usize;
        let ty = TensorType::f32(vec![total]);
        self.add_node(
            Op::Concat {
                channels_a,
                channels_b,
                spatial,
            },
            vec![a, b],
            ty,
        )
    }

    /// Split first Ca channels from `[N, Ca+Cb, H, W]`.
    pub fn split_a(
        &mut self,
        x: NodeId,
        batch: u32,
        channels_a: u32,
        channels_b: u32,
        spatial: u32,
    ) -> NodeId {
        let total = batch as usize * channels_a as usize * spatial as usize;
        let ty = TensorType::f32(vec![total]);
        self.add_raw_node(
            Op::SplitA {
                channels_a,
                channels_b,
                spatial,
            },
            vec![x],
            ty,
        )
    }

    /// Split last Cb channels from `[N, Ca+Cb, H, W]`.
    pub fn split_b(
        &mut self,
        x: NodeId,
        batch: u32,
        channels_a: u32,
        channels_b: u32,
        spatial: u32,
    ) -> NodeId {
        let total = batch as usize * channels_b as usize * spatial as usize;
        let ty = TensorType::f32(vec![total]);
        self.add_raw_node(
            Op::SplitB {
                channels_a,
                channels_b,
                spatial,
            },
            vec![x],
            ty,
        )
    }

    // --- Upsample ops ---

    /// Nearest-neighbor 2x upsampling: `[N,C,H,W]` → `[N,C,2H,2W]`.
    pub fn upsample_2x(
        &mut self,
        x: NodeId,
        batch: u32,
        channels: u32,
        in_h: u32,
        in_w: u32,
    ) -> NodeId {
        let total = batch as usize * channels as usize * (in_h * 2) as usize * (in_w * 2) as usize;
        let ty = TensorType::f32(vec![total]);
        self.add_node(
            Op::Upsample2x {
                channels,
                in_h,
                in_w,
            },
            vec![x],
            ty,
        )
    }

    /// Backward of 2x upsample: `[N,C,2H,2W]` → `[N,C,H,W]`.
    pub fn upsample_2x_grad(
        &mut self,
        grad_output: NodeId,
        batch: u32,
        channels: u32,
        in_h: u32,
        in_w: u32,
    ) -> NodeId {
        let total = batch as usize * channels as usize * in_h as usize * in_w as usize;
        let ty = TensorType::f32(vec![total]);
        self.add_raw_node(
            Op::Upsample2xGrad {
                channels,
                in_h,
                in_w,
            },
            vec![grad_output],
            ty,
        )
    }

    // --- Conv2d ops ---

    /// 2D convolution: input[N, C_in, H, W] * kernel[C_out, C_in, kH, kW] → output[N, C_out, oH, oW].
    ///
    /// Tensors are flat 1D arrays in NCHW order. `input` shape must be `[N * C_in * H * W]`
    /// and `kernel` shape `[C_out * C_in * kH * kW]` (both stored as single-dim in the graph).
    pub fn conv2d(
        &mut self,
        input: NodeId,
        kernel: NodeId,
        batch: u32,
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        out_channels: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding: u32,
    ) -> NodeId {
        self.conv2d_hw(
            input,
            kernel,
            batch,
            in_channels,
            in_h,
            in_w,
            out_channels,
            kernel_h,
            kernel_w,
            stride,
            padding,
            padding,
        )
    }

    /// Conv2d with separate height/width padding (for Conv1d emulation etc.).
    /// Input and kernel must have the flat shapes documented by [`Self::conv2d`].
    #[track_caller]
    pub fn conv2d_hw(
        &mut self,
        input: NodeId,
        kernel: NodeId,
        batch: u32,
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        out_channels: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    ) -> NodeId {
        let input_size = batch as usize * in_channels as usize * in_h as usize * in_w as usize;
        let kernel_size =
            out_channels as usize * in_channels as usize * kernel_h as usize * kernel_w as usize;
        assert_eq!(
            self.node(input).ty.shape,
            [input_size],
            "Conv2d expects a flat NCHW input matching batch/channels/spatial extents; reshape first"
        );
        assert_eq!(
            self.node(kernel).ty.shape,
            [kernel_size],
            "Conv2d expects a flat kernel matching channels/kernel extents; reshape first"
        );
        let out_h = (in_h + 2 * padding_h - kernel_h) / stride + 1;
        let out_w = (in_w + 2 * padding_w - kernel_w) / stride + 1;
        let out_size = batch as usize * out_channels as usize * out_h as usize * out_w as usize;
        let ty = TensorType::f32(vec![out_size]);
        self.add_node(
            Op::Conv2d {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            },
            vec![input, kernel],
            ty,
        )
    }

    /// Per-channel broadcast multiply: `dst[n,c,h,w] = src[n,c,h,w] * gate[n,c]`.
    ///
    /// `src` shape `[N*C*H*W]`; `gate` shape `[N*C]`.  Output matches `src`.
    /// Used by EfficientNet's Squeeze-and-Excitation block.
    pub fn mul_per_channel(
        &mut self,
        src: NodeId,
        gate: NodeId,
        channels: u32,
        spatial: u32,
    ) -> NodeId {
        let ty = self.node(src).ty.clone();
        self.add_node(Op::MulPerChannel { channels, spatial }, vec![src, gate], ty)
    }

    /// Per-channel broadcast add: `dst[n,c,h,w] = src[n,c,h,w] + bias[c]`.
    ///
    /// `src` shape `[N*C*H*W]`; `bias` shape `[C]`.  Output matches `src`.
    /// Lets a fused-BN per-channel bias term be applied to a conv output
    /// without pre-replicating the safetensor's `[C]` data into a
    /// `[N*C*H*W]`-sized parameter buffer.  Compare `mul_per_channel`,
    /// whose gate is `[N*C]` (per-batch-and-channel) for the SE pathway.
    pub fn add_per_channel(
        &mut self,
        src: NodeId,
        bias: NodeId,
        channels: u32,
        spatial: u32,
    ) -> NodeId {
        let ty = self.node(src).ty.clone();
        self.add_node(Op::AddPerChannel { channels, spatial }, vec![src, bias], ty)
    }

    /// Depthwise Conv2d (groups == channels).
    ///
    /// `kernel` shape is `[C * kH * kW]`. Output shape is
    /// `[N, C, oH, oW]` flattened (same NCHW layout convention as
    /// [`Self::conv2d`]). No autodiff support — used only with frozen
    /// pretrained weights (e.g. P2P-fine-tuned EfficientNet).
    pub fn conv2d_dw(
        &mut self,
        input: NodeId,
        kernel: NodeId,
        batch: u32,
        channels: u32,
        in_h: u32,
        in_w: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    ) -> NodeId {
        let out_h = (in_h + 2 * padding_h - kernel_h) / stride + 1;
        let out_w = (in_w + 2 * padding_w - kernel_w) / stride + 1;
        let out_size = batch as usize * channels as usize * out_h as usize * out_w as usize;
        let ty = TensorType::f32(vec![out_size]);
        self.add_node(
            Op::Conv2dDw {
                channels,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            },
            vec![input, kernel],
            ty,
        )
    }

    /// Conv2d backward w.r.t. input.
    pub fn conv2d_grad_input(
        &mut self,
        grad_output: NodeId,
        kernel: NodeId,
        batch: u32,
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        out_channels: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    ) -> NodeId {
        let in_size = batch as usize * in_channels as usize * in_h as usize * in_w as usize;
        let ty = TensorType::f32(vec![in_size]);
        self.add_raw_node(
            Op::Conv2dGradInput {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            },
            vec![grad_output, kernel],
            ty,
        )
    }

    /// Conv2d backward w.r.t. kernel weights.
    pub fn conv2d_grad_weight(
        &mut self,
        grad_output: NodeId,
        input: NodeId,
        in_channels: u32,
        in_h: u32,
        in_w: u32,
        out_channels: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding_h: u32,
        padding_w: u32,
    ) -> NodeId {
        let kernel_size =
            out_channels as usize * in_channels as usize * kernel_h as usize * kernel_w as usize;
        let ty = TensorType::f32(vec![kernel_size]);
        self.add_raw_node(
            Op::Conv2dGradWeight {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            },
            vec![grad_output, input],
            ty,
        )
    }

    pub fn max_pool_2d(
        &mut self,
        input: NodeId,
        batch: u32,
        channels: u32,
        in_h: u32,
        in_w: u32,
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        padding: u32,
    ) -> NodeId {
        let out_h = (in_h + 2 * padding - kernel_h) / stride + 1;
        let out_w = (in_w + 2 * padding - kernel_w) / stride + 1;
        let out_size = batch as usize * channels as usize * out_h as usize * out_w as usize;
        self.add_node(
            Op::MaxPool2d {
                channels,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                padding,
            },
            vec![input],
            TensorType::f32(vec![out_size]),
        )
    }

    pub fn global_avg_pool(
        &mut self,
        input: NodeId,
        batch: u32,
        channels: u32,
        spatial: u32,
    ) -> NodeId {
        self.add_node(
            Op::GlobalAvgPool { channels, spatial },
            vec![input],
            TensorType::f32(vec![batch as usize, channels as usize]),
        )
    }

    /// Write `new_kv` [1, dim] into row `kv_pos` of `cache` [max_seq, dim].
    /// Returns a node representing the updated cache buffer.
    ///
    /// The write replaces `cache` in place. Other nodes may still read
    /// `cache`, and run before the write. What cannot be ordered is refused
    /// when the graph compiles: `cache` as a graph output, a node that reads
    /// it and also depends on the result, and a second write to it. Read the
    /// old value through [`Self::materialize`] in those cases.
    #[track_caller]
    pub fn cache_write(&mut self, new_kv: NodeId, cache: NodeId, kv_pos: NodeId) -> NodeId {
        assert_eq!(
            self.node(new_kv).ty.dtype,
            DType::F32,
            "cache_write requires F32 new_kv"
        );
        assert_eq!(
            self.node(cache).ty.dtype,
            DType::F32,
            "cache_write only supports F32 caches (use cache_write_prefix for F16)"
        );
        let nk_shape = &self.node(new_kv).ty.shape;
        let c_shape = &self.node(cache).ty.shape;
        assert_eq!(nk_shape.len(), 2, "new_kv must be 2D");
        assert_eq!(nk_shape[0], 1, "new_kv must have seq_len=1");
        assert_eq!(c_shape.len(), 2, "cache must be 2D");
        assert_eq!(nk_shape[1], c_shape[1], "dim must match");
        let ty = self.node(cache).ty.clone();
        self.add_node(Op::CacheWrite, vec![new_kv, cache, kv_pos], ty)
    }

    /// Write the first `valid_len` rows of a fixed-size block into a cache,
    /// starting at the dynamic `kv_pos` offset. The write is in place, with
    /// the limits [`Self::cache_write`] describes.
    #[track_caller]
    pub fn cache_write_prefix(
        &mut self,
        new_kv: NodeId,
        cache: NodeId,
        kv_pos: NodeId,
        valid_len: NodeId,
    ) -> NodeId {
        self.cache_write_prefix_impl(new_kv, cache, kv_pos, valid_len, false)
    }

    /// Ring-buffered variant of [`Self::cache_write_prefix`]: row `i` writes
    /// into slot `(kv_pos + i) % cache_rows` so sliding-window layers need
    /// only `window_size + block_len - 1` cache rows rather than `max_seq_len`.
    #[track_caller]
    pub fn cache_write_prefix_ring(
        &mut self,
        new_kv: NodeId,
        cache: NodeId,
        kv_pos: NodeId,
        valid_len: NodeId,
    ) -> NodeId {
        self.cache_write_prefix_impl(new_kv, cache, kv_pos, valid_len, true)
    }

    #[track_caller]
    fn cache_write_prefix_impl(
        &mut self,
        new_kv: NodeId,
        cache: NodeId,
        kv_pos: NodeId,
        valid_len: NodeId,
        ring: bool,
    ) -> NodeId {
        assert_eq!(
            self.node(new_kv).ty.dtype,
            DType::F32,
            "cache_write_prefix requires F32 source data"
        );
        let nk_shape = &self.node(new_kv).ty.shape;
        let c_shape = &self.node(cache).ty.shape;
        assert_eq!(nk_shape.len(), 2, "new_kv must be 2D");
        assert_eq!(c_shape.len(), 2, "cache must be 2D");
        assert_eq!(nk_shape[1], c_shape[1], "dim must match");
        if ring {
            assert!(
                c_shape[0] >= nk_shape[0] && c_shape[0] > 0,
                "ring cache rows ({}) must cover block_len ({})",
                c_shape[0],
                nk_shape[0]
            );
        }
        for (name, input) in [("kv_pos", kv_pos), ("valid_len", valid_len)] {
            let ty = &self.node(input).ty;
            assert_eq!(ty.dtype, DType::U32, "{name} must be U32");
            assert_eq!(ty.shape, vec![1], "{name} must be a scalar buffer");
        }
        let ty = self.node(cache).ty.clone();
        assert!(
            matches!(ty.dtype, DType::F32 | DType::F16),
            "cache_write_prefix supports F32 or F16 caches, got {:?}",
            ty.dtype
        );
        if ty.dtype == DType::F16 {
            assert!(
                c_shape[1].is_multiple_of(2),
                "F16 KV cache requires even dim, got {}",
                c_shape[1]
            );
        }
        self.add_node(
            Op::CacheWritePrefix { ring },
            vec![new_kv, cache, kv_pos, valid_len],
            ty,
        )
    }

    /// Cached attention: Q attends to K/V cache.
    /// q: [queries, num_heads*head_dim], k_cache/v_cache: [max_seq, kv_dim].
    /// Every query attends to positions 0..=kv_pos. Unlike
    /// [`Self::cached_block_attention`], this has no token-causal mask within
    /// the query block: one video's frame can attend to all its own patches.
    #[track_caller]
    pub fn cached_attention(
        &mut self,
        q: NodeId,
        k_cache: NodeId,
        v_cache: NodeId,
        kv_pos: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> NodeId {
        assert_eq!(
            self.node(q).ty.dtype,
            DType::F32,
            "cached_attention requires F32 queries"
        );
        assert_eq!(
            self.node(k_cache).ty.dtype,
            DType::F32,
            "cached_attention only supports F32 caches (use cached_block_attention for F16)"
        );
        assert_eq!(
            self.node(v_cache).ty.dtype,
            DType::F32,
            "cached_attention only supports F32 caches (use cached_block_attention for F16)"
        );
        let q_shape = &self.node(q).ty.shape;
        assert_eq!(q_shape.len(), 2, "q must be 2D");
        assert!(q_shape[0] > 0, "cached attention needs a query");
        assert!(
            (1..=512).contains(&head_dim),
            "cached attention supports heads 1 to 512 wide"
        );
        assert!(num_kv_heads > 0 && num_heads.is_multiple_of(num_kv_heads));
        assert_eq!(
            q_shape[1],
            (num_heads * head_dim) as usize,
            "q dim mismatch"
        );
        let k_shape = &self.node(k_cache).ty.shape;
        assert_eq!(k_shape.len(), 2, "cache must be 2D");
        assert!(k_shape[0] > 0, "cache must be nonempty");
        assert_eq!(k_shape[1], (num_kv_heads * head_dim) as usize);
        assert_eq!(&self.node(v_cache).ty.shape, k_shape);
        let ty = TensorType::f32(q_shape.clone());
        self.add_node(
            Op::CachedAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            },
            vec![q, k_cache, v_cache, kv_pos],
            ty,
        )
    }

    /// Cached causal attention for a fixed-size query block with a
    /// runtime-valid prefix. Query row `i` attends through absolute cache
    /// position `kv_pos + i`, so chunks compose exactly with single-token
    /// decoding.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub fn cached_block_attention(
        &mut self,
        q: NodeId,
        k_cache: NodeId,
        v_cache: NodeId,
        kv_pos: NodeId,
        valid_len: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        window_size: u32,
    ) -> NodeId {
        self.cached_block_attention_impl(
            q,
            k_cache,
            v_cache,
            kv_pos,
            valid_len,
            num_heads,
            num_kv_heads,
            head_dim,
            window_size,
            false,
        )
    }

    /// Ring-buffered variant of [`Self::cached_block_attention`]: logical key
    /// `pos` is stored at slot `pos % cache_rows`. Requires `window_size > 0`
    /// and `cache_rows >= window_size + block_len - 1` so an in-place block
    /// write never overwrites a key still live for query row 0.
    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    pub fn cached_block_attention_ring(
        &mut self,
        q: NodeId,
        k_cache: NodeId,
        v_cache: NodeId,
        kv_pos: NodeId,
        valid_len: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        window_size: u32,
    ) -> NodeId {
        self.cached_block_attention_impl(
            q,
            k_cache,
            v_cache,
            kv_pos,
            valid_len,
            num_heads,
            num_kv_heads,
            head_dim,
            window_size,
            true,
        )
    }

    #[track_caller]
    #[allow(clippy::too_many_arguments)]
    fn cached_block_attention_impl(
        &mut self,
        q: NodeId,
        k_cache: NodeId,
        v_cache: NodeId,
        kv_pos: NodeId,
        valid_len: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        window_size: u32,
        ring: bool,
    ) -> NodeId {
        assert!(
            head_dim <= 512,
            "cached attention supports head dimensions up to 512"
        );
        assert_eq!(
            self.node(q).ty.dtype,
            DType::F32,
            "cached_block_attention requires F32 queries"
        );
        let q_shape = &self.node(q).ty.shape;
        let k_shape = &self.node(k_cache).ty.shape;
        let v_shape = &self.node(v_cache).ty.shape;
        assert_eq!(q_shape.len(), 2, "q must be 2D");
        assert_eq!(k_shape, v_shape, "K/V cache shapes must match");
        assert_eq!(k_shape.len(), 2, "K/V caches must be 2D");
        assert_eq!(
            q_shape[1],
            (num_heads * head_dim) as usize,
            "q dim mismatch"
        );
        assert_eq!(
            k_shape[1],
            (num_kv_heads * head_dim) as usize,
            "cache dim mismatch"
        );
        if ring {
            assert!(
                window_size > 0,
                "ring cached attention requires window_size > 0"
            );
            let min_rows = window_size as usize + q_shape[0].saturating_sub(1);
            assert!(
                k_shape[0] >= min_rows,
                "ring cache rows ({}) must be at least window_size + block_len - 1 ({min_rows})",
                k_shape[0]
            );
        }
        let k_dtype = self.node(k_cache).ty.dtype;
        let v_dtype = self.node(v_cache).ty.dtype;
        assert_eq!(k_dtype, v_dtype, "K/V cache dtypes must match");
        assert!(
            matches!(k_dtype, DType::F32 | DType::F16),
            "cached_block_attention supports F32 or F16 caches, got {k_dtype:?}"
        );
        if k_dtype == DType::F16 {
            assert!(
                head_dim.is_multiple_of(2),
                "F16 KV cache requires even head_dim, got {head_dim}"
            );
        }
        for (name, input) in [("kv_pos", kv_pos), ("valid_len", valid_len)] {
            let ty = &self.node(input).ty;
            assert_eq!(ty.dtype, DType::U32, "{name} must be U32");
            assert_eq!(ty.shape, vec![1], "{name} must be a scalar buffer");
        }
        let ty = TensorType::f32(vec![q_shape[0], q_shape[1]]);
        self.add_node(
            Op::CachedBlockAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                window_size,
                ring,
            },
            vec![q, k_cache, v_cache, kv_pos, valid_len],
            ty,
        )
    }

    /// Causal chunked attention with projected Transformer-XL relative keys.
    /// `left_context` includes the extra oldest relative-position row used by
    /// Gemma's blocked shift; the effective causal window has
    /// `left_context - 1` keys.
    #[track_caller]
    pub fn chunked_relative_attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        relative_k: NodeId,
        num_heads: u32,
        head_dim: u32,
        left_context: u32,
        softcap: f32,
    ) -> NodeId {
        assert!(
            head_dim <= 512,
            "attention supports head dimensions up to 512"
        );
        assert!(
            left_context > 1,
            "left_context must include a key window and shifted relative row"
        );
        assert!(
            softcap > 0.0 && softcap.is_finite(),
            "softcap must be finite and positive"
        );
        let q_shape = &self.node(q).ty.shape;
        let k_shape = &self.node(k).ty.shape;
        let v_shape = &self.node(v).ty.shape;
        let relative_shape = &self.node(relative_k).ty.shape;
        assert_eq!(q_shape.len(), 2, "q must be 2D");
        assert_eq!(q_shape, k_shape, "Q/K shapes must match");
        assert_eq!(q_shape, v_shape, "Q/V shapes must match");
        assert_eq!(
            q_shape[1],
            (num_heads * head_dim) as usize,
            "attention dimension mismatch"
        );
        assert_eq!(
            relative_shape,
            &vec![left_context as usize, q_shape[1]],
            "relative K shape mismatch"
        );
        self.add_node(
            Op::ChunkedRelativeAttention {
                num_heads,
                head_dim,
                left_context,
                softcap_bits: softcap.to_bits(),
            },
            vec![q, k, v, relative_k],
            self.node(q).ty.clone(),
        )
    }

    /// Softmax attention with an additive bias per head, query row and key:
    /// `softmax(scale · q·k + bias) · v`, causally masked when `causal`.
    /// `bias` is `[num_heads, rows, keys]`; see [`Op::BiasedAttention`].
    ///
    /// Inference-only: the named op has no gradient, though its
    /// decomposition into primitives does. The fused kernel takes heads up
    /// to 512 wide, a limit of that kernel rather than of the operation.
    #[track_caller]
    pub fn biased_attention(
        &mut self,
        [q, k, v, bias]: [NodeId; 4],
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        causal: bool,
    ) -> NodeId {
        let ty = self.attention_type(q, k, v, num_heads, num_kv_heads, head_dim);
        let (rows, keys) = (ty.shape[0], self.node(k).ty.shape[0]);
        assert!(
            head_dim <= 512,
            "biased attention supports heads up to 512 wide"
        );
        assert!(scale.is_finite(), "attention scale must be finite");
        assert!(
            !causal || rows == keys,
            "causal attention needs as many keys as queries"
        );
        assert_eq!(
            self.node(bias).ty,
            TensorType::f32(vec![num_heads as usize, rows, keys]),
            "bias must be [heads, rows, keys]"
        );
        self.add_node(
            Op::BiasedAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                scale_bits: scale.to_bits(),
                causal,
            },
            vec![q, k, v, bias],
            ty,
        )
    }

    /// Cached attention over rows `0..=kv_pos` with a bias per head and
    /// cache row, `[num_heads, max_seq]`; see [`Op::BiasedCachedAttention`].
    ///
    /// Inference-only, with the fused kernel's head width limit of 512.
    #[track_caller]
    pub fn biased_cached_attention(
        &mut self,
        [q, k_cache, v_cache, kv_pos, bias]: [NodeId; 5],
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> NodeId {
        assert_eq!(
            self.node(q).ty.dtype,
            DType::F32,
            "biased_cached_attention requires F32 queries"
        );
        assert_eq!(
            self.node(k_cache).ty.dtype,
            DType::F32,
            "biased_cached_attention only supports F32 caches"
        );
        assert_eq!(
            self.node(v_cache).ty.dtype,
            DType::F32,
            "biased_cached_attention only supports F32 caches"
        );
        let ty = self.attention_type(q, k_cache, v_cache, num_heads, num_kv_heads, head_dim);
        let max_seq = self.node(k_cache).ty.shape[0];
        assert!(
            head_dim <= 512,
            "biased attention supports heads up to 512 wide"
        );
        assert!(scale.is_finite(), "attention scale must be finite");
        let pos = &self.node(kv_pos).ty;
        assert!(
            pos.dtype == DType::U32 && pos.shape == [1],
            "kv_pos must be a U32 scalar"
        );
        assert_eq!(
            self.node(bias).ty,
            TensorType::f32(vec![num_heads as usize, max_seq]),
            "bias must be [heads, max_seq]"
        );
        self.add_node(
            Op::BiasedCachedAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                scale_bits: scale.to_bits(),
            },
            vec![q, k_cache, v_cache, kv_pos, bias],
            ty,
        )
    }

    /// Select the last valid row of a padded 2-D prefix.
    #[track_caller]
    pub fn prefix_last(&mut self, input: NodeId, valid_len: NodeId) -> NodeId {
        let input_shape = &self.node(input).ty.shape;
        assert_eq!(input_shape.len(), 2, "prefix_last input must be 2D");
        let valid_ty = &self.node(valid_len).ty;
        assert_eq!(valid_ty.dtype, DType::U32, "valid_len must be U32");
        assert_eq!(valid_ty.shape, vec![1], "valid_len must be a scalar buffer");
        self.add_node(
            Op::PrefixLast,
            vec![input, valid_len],
            TensorType::f32(vec![1, input_shape[1]]),
        )
    }

    /// Indexed matrix multiply (`mul_mat_id`), lowered as [`Op::MatMul`] with
    /// [`MatMulBatch::Indexed`].
    ///
    /// `w` holds `slices` stacked matrices as `[slices * N, K]` (F32/F16) or
    /// `[K, slices * N]` (block-quantized), `ids` has shape `[T, S]` u32, and
    /// `x` has shape `[T, K]` when `!per_slot_a` or `[T * S, K]` when
    /// `per_slot_a`. Produces `[T * S, N]` f32.
    #[track_caller]
    pub fn indexed_matmul(
        &mut self,
        x: NodeId,
        w: NodeId,
        ids: NodeId,
        slices: u32,
        per_slot_a: bool,
    ) -> NodeId {
        assert_eq!(self.node(x).ty.dtype, DType::F32);
        assert_eq!(self.node(ids).ty.dtype, DType::U32);
        assert!(slices > 0, "indexed_matmul needs slices > 0");
        let x_shape = &self.node(x).ty.shape;
        let w_ty = &self.node(w).ty;
        let w_shape = &w_ty.shape;
        let i_shape = &self.node(ids).ty.shape;
        assert_eq!(x_shape.len(), 2, "x must be 2D");
        assert_eq!(w_shape.len(), 2, "w must be 2D");
        assert_eq!(i_shape.len(), 2, "ids must be 2D [T, S]");
        let t = i_shape[0];
        let s = i_shape[1];
        let expected_x_rows = if per_slot_a { t * s } else { t };
        assert_eq!(x_shape[0], expected_x_rows, "x row count mismatch");
        let is_packed = w_ty.dtype.block_geometry().is_some();
        let (n_total, k_dim) = if is_packed {
            (w_shape[1], w_shape[0])
        } else {
            (w_shape[0], w_shape[1])
        };
        assert_eq!(x_shape[1], k_dim, "K dimension mismatch");
        assert!(
            n_total.is_multiple_of(slices as usize),
            "w output rows ({n_total}) must be a multiple of slices ({slices})"
        );
        let n_slice = n_total / slices as usize;
        let ty = TensorType::f32(vec![t * s, n_slice]);
        let transpose = if is_packed {
            MatMulTranspose::None
        } else {
            MatMulTranspose::B
        };
        self.add_node(
            Op::MatMul {
                transpose,
                batch: MatMulBatch::Indexed { slices, per_slot_a },
                addend: false,
            },
            vec![x, w, ids],
            ty,
        )
    }

    // --- Vision / VLA ops ---

    /// GELU in its tanh approximation (PyTorch `approximate="tanh"`).
    pub fn gelu(&mut self, x: NodeId) -> NodeId {
        let ty = self.node(x).ty.clone();
        self.add_node(Op::Gelu, vec![x], ty)
    }

    /// Exact GELU, `x · (1 + erf(x/√2)) / 2` (PyTorch's default).
    pub fn gelu_erf(&mut self, x: NodeId) -> NodeId {
        self.f32_unary(Op::GeluErf, x, "gelu_erf")
    }

    #[track_caller]
    pub fn layer_norm(&mut self, x: NodeId, weight: NodeId, bias: NodeId, eps: f32) -> NodeId {
        let x_shape = &self.node(x).ty.shape;
        let w_shape = &self.node(weight).ty.shape;
        let b_shape = &self.node(bias).ty.shape;
        assert_eq!(x_shape.len(), 2, "layer_norm requires 2D input");
        assert_eq!(w_shape.len(), 1, "layer_norm weight must be 1D");
        assert_eq!(b_shape.len(), 1, "layer_norm bias must be 1D");
        assert_eq!(
            x_shape[1], w_shape[0],
            "layer_norm weight size must match last dim"
        );
        assert_eq!(
            x_shape[1], b_shape[0],
            "layer_norm bias size must match last dim"
        );
        let ty = self.node(x).ty.clone();
        self.add_node(Op::LayerNorm { eps }, vec![x, weight, bias], ty)
    }

    #[track_caller]
    pub fn full_attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> NodeId {
        let ty = self.attention_type(q, k, v, num_heads, num_kv_heads, head_dim);
        assert_eq!(
            self.node(k).ty.shape[0],
            ty.shape[0],
            "k seq must match q seq"
        );
        self.add_node(
            Op::FullAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            },
            vec![q, k, v],
            ty,
        )
    }

    #[track_caller]
    pub fn block_causal_attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        prefix_len: u32,
    ) -> NodeId {
        let ty = self.attention_type(q, k, v, num_heads, num_kv_heads, head_dim);
        assert_eq!(self.node(k).ty.shape[0], ty.shape[0]);
        assert!(prefix_len as usize <= ty.shape[0]);
        self.add_node(
            Op::BlockCausalAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                prefix_len,
            },
            vec![q, k, v],
            ty,
        )
    }

    #[track_caller]
    pub fn cross_attention(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
    ) -> NodeId {
        let ty = self.attention_type(q, k, v, num_heads, num_kv_heads, head_dim);
        self.add_node(
            Op::CrossAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            },
            vec![q, k, v],
            ty,
        )
    }

    /// Differentiable multi-head attention with LSE output for backward.
    /// Handles both self-attention (q_seq == kv_seq, is_cross=false) and
    /// cross-attention (q_seq != kv_seq, is_cross=true).
    #[track_caller]
    pub fn multi_head_attn(
        &mut self,
        q: NodeId,
        k: NodeId,
        v: NodeId,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        is_cross: bool,
    ) -> NodeId {
        let ty = self.attention_type(q, k, v, num_heads, num_kv_heads, head_dim);
        self.add_node(
            Op::MultiHeadAttn {
                num_heads,
                num_kv_heads,
                head_dim,
                is_cross,
            },
            vec![q, k, v],
            ty,
        )
    }

    // --- Loss ---

    #[track_caller]
    pub fn cross_entropy_loss(&mut self, logits: NodeId, labels: NodeId) -> NodeId {
        let l_shape = &self.node(logits).ty.shape;
        let t_shape = &self.node(labels).ty.shape;
        assert_eq!(l_shape, t_shape, "logits and labels must match");
        let ty = TensorType::f32(vec![1]);
        self.add_node(Op::CrossEntropyLoss, vec![logits, labels], ty)
    }

    /// Mean cross-entropy for F32 `[batch, classes]` logits and U32 `[batch]`
    /// class indices. Labels stay indexed through loss and gradient evaluation.
    /// Dense or weighted targets use [`Self::cross_entropy_loss`].
    ///
    /// Supports up to 2²⁴ classes. Out-of-range indices produce zero target
    /// rows, contributing zero loss and gradient; the divisor remains `batch`.
    #[track_caller]
    pub fn cross_entropy_loss_indices(&mut self, logits: NodeId, labels: NodeId) -> NodeId {
        let ty = &self.node(logits).ty;
        assert_eq!(ty.dtype, DType::F32, "cross-entropy logits must be F32");
        assert_eq!(ty.shape.len(), 2, "cross-entropy logits must be a matrix");
        let (batch, classes) = (ty.shape[0], ty.shape[1]);
        assert!(batch > 0 && (1..=1 << 24).contains(&classes));
        let targets = &self.node(labels).ty;
        assert_eq!(targets.dtype, DType::U32, "class indices must be U32");
        assert_eq!(
            targets.shape,
            [batch],
            "one class index is required per row"
        );

        self.add_node(
            Op::CrossEntropyLoss,
            vec![logits, labels],
            TensorType::f32(vec![1]),
        )
    }

    /// Binary cross-entropy loss: `-mean(t*log(p) + (1-t)*log(1-p))`.
    ///
    /// `pred` should be in (0, 1) (e.g. after sigmoid).
    /// Both `pred` and `labels` must have the same shape; output is scalar `[1]`.
    #[track_caller]
    pub fn bce_loss(&mut self, pred: NodeId, labels: NodeId) -> NodeId {
        let p_shape = &self.node(pred).ty.shape;
        let l_shape = &self.node(labels).ty.shape;
        assert_eq!(p_shape, l_shape, "pred and labels must match");
        let ty = TensorType::f32(vec![1]);
        self.add_node(Op::BceLoss, vec![pred, labels], ty)
    }
}

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for node in &self.nodes {
            match node.name {
                Some(ref name) => write!(f, "%{} \"{}\" = {:?}(", node.id, name, node.op)?,
                None => write!(f, "%{} = {:?}(", node.id, node.op)?,
            }
            for (i, input) in node.inputs.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "%{}", input)?;
            }
            writeln!(f, ") : {}", node.ty)?;
        }
        write!(f, "outputs: ")?;
        for (i, out) in self.outputs.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "%{}", out)?;
        }
        writeln!(f)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_weight_storage_converts_only_supported_uses() {
        let mut graph = super::Graph::new();
        let x = graph.input("x", &[3, 8]);
        let indices = graph.input_u32("indices", &[3]);
        let plain = graph.parameter("plain", &[8, 8]);
        let transposed = graph.parameter("transposed", &[8, 8]);
        let tied = graph.parameter("tied", &[8, 8]);
        let already_half = graph.parameter_f16("already_half", &[8, 8]);
        let mut outputs = vec![
            graph.matmul(x, plain),
            graph.matmul_bt(x, transposed),
            graph.matmul(x, tied),
            graph.embedding(indices, tied),
            graph.matmul(x, already_half),
        ];
        for (name, op) in [
            (
                "fused",
                super::Op::fused_matmul_add(super::MatMulTranspose::None),
            ),
            (
                "fused_bt",
                super::Op::fused_matmul_add(super::MatMulTranspose::B),
            ),
        ] {
            let weight = graph.parameter(name, &[8, 8]);
            outputs.push(graph.add_raw_node(
                op,
                vec![x, weight, x],
                super::TensorType::f32(vec![3, 8]),
            ));
        }
        graph.set_outputs(outputs);
        assert_eq!(
            graph.store_weights_f16(),
            ["plain", "transposed", "tied", "fused", "fused_bt"]
        );
        assert!(
            graph.store_weights_f16().is_empty(),
            "conversion is idempotent"
        );
        assert!(
            graph
                .outputs()
                .iter()
                .all(|&id| graph.node(id).ty.dtype == super::DType::F32)
        );
        let plan = crate::compile::compile(&graph);
        assert!(
            plan.dispatches
                .iter()
                .all(|d| d.weight_format == crate::compile::WeightFormat::F16)
        );
    }

    #[test]
    fn f16_weight_storage_preserves_other_uses_and_outputs() {
        let mut graph = super::Graph::new();
        let x = graph.input("x", &[8, 8]);
        let shared = graph.parameter("shared", &[8, 8]);
        let exposed = graph.parameter("exposed", &[8, 8]);
        let left = graph.parameter("left", &[8, 8]);
        let unused = graph.parameter("unused", &[8, 8]);
        let y = graph.matmul(x, shared);
        let also_read = graph.relu(shared);
        let z = graph.matmul(x, exposed);
        let a = graph.matmul(left, x);
        graph.set_outputs(vec![y, also_read, z, a, exposed]);
        assert!(graph.store_weights_f16().is_empty());
        for id in [shared, exposed, left, unused] {
            assert_eq!(graph.node(id).ty.dtype, super::DType::F32);
        }
    }

    #[test]
    fn gelu_erf_is_exact_gelu() {
        // x · Φ(x) to f64 precision, and the tanh form at the same points.
        let points = [-1.0_f32, 0.5, 1.0, 2.0];
        let exact = [
            -0.158_655_253_931_457_07,
            0.345_731_230_637_006_56,
            0.841_344_746_068_542_9,
            1.954_499_736_103_641_6,
        ];
        let mut g = super::Graph::new();
        let x = g.input("x", &[points.len()]);
        let erf = g.gelu_erf(x);
        let tanh = g.gelu(x);
        g.set_outputs(vec![erf, tanh]);
        let mut feeds = crate::reference::Feeds::new();
        feeds.set("x", &points);
        let outputs = crate::reference::evaluate_outputs(&g, &feeds).unwrap();
        for (i, &want) in exact.iter().enumerate() {
            assert!(
                (outputs[0].data[i] - want).abs() < 1e-7,
                "gelu_erf({})",
                points[i]
            );
        }
        assert!((outputs[1].data[2] - exact[2]).abs() > 1e-4);
    }

    #[test]
    fn packed_tensor_sizes_include_only_final_word_padding() {
        use super::{DType, TensorType};
        for (dtype, block, one, two) in [
            (DType::Q4_0, 32, 20, 40),
            (DType::Q8_0, 32, 36, 72),
            (DType::Q40, 32, 20, 36),
            (DType::Q4K, 256, 144, 288),
            (DType::Q5K, 256, 176, 352),
            (DType::Q6K, 256, 212, 420),
            (DType::Q3K, 256, 112, 220),
        ] {
            for (elements, bytes) in [
                (0, 0),
                (1, one),
                (block, one),
                (block + 1, two),
                (2 * block, two),
            ] {
                assert_eq!(
                    TensorType::new(vec![elements], dtype).size_bytes(),
                    bytes,
                    "{dtype:?}, {elements} elements"
                );
            }
        }
    }

    #[test]
    fn conv2d_rejects_nonflat_or_mismatched_operands_before_compilation() {
        for (input_shape, weight_shape, batch) in [
            (vec![2, 3, 5, 7], vec![5 * 3 * 2 * 3], 2),
            (vec![2 * 3 * 5 * 7], vec![5, 3, 2, 3], 2),
            (vec![2 * 3 * 5 * 7 - 1], vec![5 * 3 * 2 * 3], 2),
            (vec![2 * 3 * 5 * 7], vec![5 * 3 * 2 * 3], 1),
        ] {
            assert!(
                std::panic::catch_unwind(|| {
                    let mut graph = super::Graph::new();
                    let x = graph.input("x", &input_shape);
                    let w = graph.parameter("w", &weight_shape);
                    graph.conv2d_hw(x, w, batch, 3, 5, 7, 5, 2, 3, 1, 0, 1);
                })
                .is_err()
            );
        }
    }
    use super::*;

    #[test]
    fn graph_display() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3]);
        let w = g.parameter("w", &[3, 4]);
        let y = g.matmul(x, w);
        g.set_outputs(vec![y]);
        let display = format!("{}", g);
        assert!(display.contains("%0"));
        assert!(display.contains("%2"));
        assert!(display.contains("outputs: %2"));
    }

    #[test]
    fn toposort_remaps_attention_forward_node() {
        let mut g = Graph::new();
        let q = g.input("q", &[2, 4]);
        g.add_raw_node(Op::Nop, Vec::new(), TensorType::f32(Vec::new()));
        let k = g.input("k", &[2, 4]);
        let v = g.input("v", &[2, 4]);
        let grad = g.input("grad", &[2, 4]);
        let forward = g.add_raw_node(
            Op::MultiHeadAttn {
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: 4,
                is_cross: false,
            },
            vec![q, k, v],
            TensorType::f32(vec![2, 4]),
        );
        let backward = g.add_raw_node(
            Op::MultiHeadAttnGradQ {
                fwd_node: forward,
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: 4,
                is_cross: false,
            },
            vec![grad, q, k, v],
            TensorType::f32(vec![2, 4]),
        );
        g.set_outputs(vec![backward]);

        let sorted = g.toposort();
        let forward = sorted
            .nodes()
            .iter()
            .find(|node| matches!(node.op, Op::MultiHeadAttn { .. }))
            .expect("forward attention node not found");
        let backward = sorted.node(sorted.outputs()[0]);
        let Op::MultiHeadAttnGradQ { ref fwd_node, .. } = backward.op else {
            panic!("expected attention gradient output");
        };
        assert_eq!(*fwd_node, forward.id);
    }

    #[test]
    #[should_panic(expected = "matmul inner dimensions must match")]
    fn matmul_shape_mismatch() {
        let mut g = Graph::new();
        let a = g.input("a", &[4, 3]);
        let b = g.input("b", &[5, 2]); // 5 != 3
        g.matmul(a, b);
    }

    #[test]
    #[should_panic(expected = "add requires matching shapes")]
    fn add_shape_mismatch() {
        let mut g = Graph::new();
        let a = g.input("a", &[4, 3]);
        let b = g.input("b", &[4, 5]);
        g.add(a, b);
    }

    #[test]
    #[should_panic(expected = "transpose requires at least 2D tensor")]
    fn transpose_vector() {
        let mut g = Graph::new();
        let x = g.add_raw_node(
            Op::Input {
                name: "x".to_string(),
            },
            vec![],
            TensorType::f32(vec![24]),
        );
        g.transpose(x);
    }

    #[test]
    #[should_panic(expected = "bias must be 1D")]
    fn bias_add_wrong_bias_rank() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let b = g.input("b", &[4, 8]); // 2D, not 1D
        g.bias_add(x, b);
    }

    #[test]
    fn axial_rope_rejects_zero_width_axes() {
        for axes_dim in [[0, 8, 8], [8, 0, 8], [8, 8, 0]] {
            let result = std::panic::catch_unwind(|| {
                let mut g = Graph::new();
                let x = g.input("x", &[2, 16]);
                let positions = g.input("positions", &[2, 3]);
                g.axial_rope_with_positions(x, 10_000.0, positions, 16, axes_dim);
            });
            assert!(result.is_err(), "accepted zero-width axes {axes_dim:?}");
        }
    }
}
