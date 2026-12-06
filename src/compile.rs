use crate::codegen::ShaderGroup;
use crate::graph::{DType, Graph, Node, NodeId, Op, PairwiseGradKind};
use crate::schedule::{PointwiseDAG, Pw, ReductionEpilogue, ReductionKernel};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

mod bf16;
pub(crate) mod lower;
mod params;
pub(crate) mod slot;
mod softplus;
mod split_k;
pub use lower::CoopPolicy;
pub use slot::{
    AffineTerm, AttachmentSummary, Coord, Footprint, IndexBound, IndexMap, Indirection, LoadGather,
    LoadSlot, NeighbourStage, PairedStore, RoPEPosition, SlotCapabilities, SlotInput, StoreSlot,
    Stride,
};
pub(crate) use split_k::{epilogue_fits_sum_rows, plan_k_split};
pub(crate) mod stages;
mod validate;
pub(crate) use params::{
    AttentionParams, CachedBlockAttentionParams, DispatchParams, RoPEParams, WinogradInputParams,
    WinogradOutputParams, WinogradWeightParams,
};
pub use validate::{KernelFamily, MAX_STORAGE_BINDINGS};

/// Weight storage format for matmul B operands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightFormat {
    #[default]
    F32,
    F16,
    Q4,
    Q8,
    /// GGML Q4_K: 256-element superblocks with 6-bit sub-block scales.
    /// Load-only; see [`crate::graph::DType::Q4K`].
    Q4K,
    /// GGML Q6_K: 256-element superblocks with signed 8-bit sub-block
    /// scales. Load-only; see [`crate::graph::DType::Q6K`].
    Q6K,
    /// GGML Q5_K: 256-element superblocks, nibble plus a high bit.
    /// Load-only; see [`crate::graph::DType::Q5K`].
    Q5K,
    /// GGML Q3_K: 256-element superblocks, 2-bit quants with an inverted
    /// high bit. Load-only; see [`crate::graph::DType::Q3K`].
    Q3K,
    /// GGML Q4_0: 32-element blocks of an f16 scale and 16 nibble bytes,
    /// symmetric with no minimum. Load-only; see [`crate::graph::DType::Q40`].
    ///
    /// Distinct from [`WeightFormat::Q4`], which is Meganeura's own
    /// asymmetric packing at half a bit per weight more.
    Q40,
}

impl WeightFormat {
    /// The stored dtype, excluding the separately packed Q4/Q8 upload paths.
    pub fn dtype(self) -> Option<crate::graph::DType> {
        use crate::graph::DType;
        match self {
            Self::Q4K => Some(DType::Q4K),
            Self::Q6K => Some(DType::Q6K),
            Self::Q5K => Some(DType::Q5K),
            Self::Q3K => Some(DType::Q3K),
            Self::Q40 => Some(DType::Q40),
            Self::F32 => Some(DType::F32),
            Self::F16 => Some(DType::F16),
            Self::Q4 | Self::Q8 => None,
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(
            self,
            Self::Q4 | Self::Q8 | Self::Q40 | Self::Q4K | Self::Q6K | Self::Q5K | Self::Q3K
        )
    }

    /// Uses a B-buffer representation other than ordinary IEEE f32.
    ///
    /// This deliberately includes f16 as well as block-quantized formats;
    /// these formats share the weighted-shader codegen path even though f16
    /// is not quantization.
    pub fn uses_reduced_storage(self) -> bool {
        !matches!(self, Self::F32)
    }

    pub fn from_dtype(dtype: DType) -> Self {
        match dtype {
            DType::F16 => Self::F16,
            DType::Q4_0 => Self::Q4,
            DType::Q8_0 => Self::Q8,
            DType::Q40 => Self::Q40,
            DType::Q4K => Self::Q4K,
            DType::Q6K => Self::Q6K,
            DType::Q5K => Self::Q5K,
            DType::Q3K => Self::Q3K,
            _ => Self::F32,
        }
    }
}

/// Performance-tuning knobs that shape generated kernels and dispatch
/// geometry. A knob is *data*: it lives in `CompileOptions`, is stamped into
/// the compiled `ExecutionPlan` (geometry and generated WGSL must agree), and
/// participates in the plan-cache fingerprint automatically. Defaults come
/// from capability-signature heuristics plus `MEGANEURA_FLASH_*` env
/// overrides; a session-build tuner can substitute measured values instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TuningKnobs {
    /// Elements-per-thread cap for flash-attention forward codegen.
    pub flash_ept_cap: u32,
    /// Forward attention workgroup, shared tile and lane layout.
    #[serde(default)]
    pub flash: crate::codegen::FlashAttentionShape,
    /// EPT cap for the flash dQ backward kernel.
    pub flash_grad_q_ept_cap: u32,
    /// EPT cap for the fused flash dK/dV backward kernel.
    pub flash_grad_kv_ept_cap: u32,
    /// Vector tiles and subgroup reductions for forward flash attention, and
    /// shuffles for backward queries wider than eight lanes. Search measures
    /// this implementation against scalar forward tiles and workgroup sums.
    #[serde(default)]
    pub flash_subgroup_tiles: bool,
    /// K staging depth of the scalar tiled matmul: 8 | 16 | 32.
    pub matmul_k_stage: u32,
    /// Stagger scalar-matmul B loads across columns instead of routing a
    /// thread through consecutive ones.
    pub matmul_interleave_columns: bool,
    /// A dense-product path to try before the usual order wherever it
    /// admits the product, so a test or benchmark can run each path in
    /// turn. Paths that decline fall back to the usual choice. It sits here
    /// because session construction picks these paths from the plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer_matmul: Option<crate::kernels::matmul::Path>,
}

impl Default for TuningKnobs {
    /// Pure per-platform defaults. Apple Silicon benefits from the extra
    /// parallelism of smaller EPT; 32 keeps register count below the
    /// spilling cliff on Ampere/Blackwell. Backward starts at 16 to limit
    /// register pressure; measured search also compares wider lanes.
    /// `MEGANEURA_FLASH_*_EPT_CAP`
    /// overrides are applied only by [`TuningKnobs::from_env`] (in
    /// `crate::config`) — the library itself never reads the environment.
    /// Matmul K stage and column interleave stay at these defaults. Measured
    /// extraction chooses other schedules; they are not environment switches.
    fn default() -> Self {
        let apple = cfg!(all(target_vendor = "apple", target_arch = "aarch64"));
        let fwd = if apple { 16 } else { 32 };
        Self {
            flash_ept_cap: fwd,
            flash: crate::codegen::FlashAttentionShape::default(),
            flash_grad_q_ept_cap: 16,
            flash_grad_kv_ept_cap: if apple { 8 } else { 16 },
            flash_subgroup_tiles: false,
            matmul_k_stage: 32,
            matmul_interleave_columns: false,
            prefer_matmul: None,
        }
    }
}

/// Options controlling graph → execution-plan compilation.
///
/// Wire these to env vars or CLI flags in your own harness if you want —
/// the library itself takes only this typed struct.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompileOptions {
    /// Apply dispatch-level fusion passes (matmul epilogues, pointwise
    /// chains, reduction prologues, RmsNorm→matmul prologues). These are
    /// numerics-neutral performance transforms; debug sessions disable them
    /// so every graph node's value stays materialized and readable.
    pub fuse_dispatches: bool,
    /// Tuning knobs stamped into the compiled plan.
    pub knobs: TuningKnobs,
    /// Use the cooperative flash-attention forward kernel when the device
    /// supports it.
    pub flash_forward_coop: bool,
    /// Enable the experimental reduced-precision cooperative flash
    /// backward kernels.
    pub flash_backward_coop: bool,
    /// Store forward Q/K and backward Q/K/V tiles as f16 in scalar flash.
    /// Forward V and backward dO stay f32; dot arithmetic stays f32.
    /// Off unless measured search or [`crate::CoopPolicy::AllowF16`] opts in.
    /// Explicit full-precision pins stay f32 either way.
    #[serde(default)]
    pub flash_f16_tiles: bool,
    /// Explicit BF16 forward matrices also use BF16 derivative operands with
    /// F32 accumulation. No effect on ordinary F32 forward operations.
    #[serde(default)]
    pub bf16_matrix_gradients: bool,
    /// Starting workgroup geometry and cross-lane reduction for the K-split
    /// GEMV family, overriding each group's own default.
    ///
    /// This is a starting point, not a decision: `Session::tune_with`
    /// challenges whichever shape is in force and installs what measures
    /// faster. Set it to pin a shape for a benchmark or a reproduction.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemv_shape: Option<crate::codegen::GemvShape>,
    /// Cached-attention implementation: 1 is unsplit, 2..=16 use partials.
    /// None retains the ordinary lowering; measured construction searches this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_attention_splits: Option<u32>,
    /// Two-pass scalar convolution weight gradients. None splits gradients
    /// whose 64-wide grid cannot occupy the device over a long reduction
    /// (`kernels::conv::weight_partitions`); explicit options replace that
    /// policy, and a zero `workgroup_threshold` splits nothing. Splitting
    /// changes reduction order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conv_weight_splits: Option<ConvWeightSplits>,
    /// Quantize the activation row to Q8_1 inside the K-split GEMV and do
    /// the inner product with integer dot products, for the weight formats
    /// that have an int-dot kernel (GGML Q4_0 and Meganeura Q8).
    ///
    /// On by default: a model that ships quantized weights is being decoded
    /// quantized, so its activations join them (llama.cpp's Q8_1 policy),
    /// and no caller wiring should be needed to get it. This is the one
    /// switch here that changes the numbers — the activation loses
    /// precision on top of the weight — so measurement may reshape the
    /// selected kernel but never flips it. Set it false to keep f32
    /// activations, e.g. to pin packed-weight decode fidelity in a test.
    pub quantized_activations: bool,
    /// An attention backward path to try before the usual order wherever
    /// it admits the problem, so a test or benchmark can run each path in
    /// turn. Paths that decline fall back to the usual choice.
    /// Reduced-precision paths require `flash_backward_coop`; explicit
    /// full-precision regions and pinned scalar layouts remain protected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefer_attention_grad: Option<crate::kernels::attention_grad::Path>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            fuse_dispatches: true,
            knobs: TuningKnobs::default(),
            flash_forward_coop: true,
            flash_backward_coop: false,
            flash_f16_tiles: false,
            bf16_matrix_gradients: false,
            gemv_shape: None,
            cached_attention_splits: None,
            conv_weight_splits: None,
            quantized_activations: true,
            prefer_attention_grad: None,
        }
    }
}

/// Bounded split-K lowering for convolution gradients with too few workgroups.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ConvWeightSplits {
    /// Only split dispatches with fewer than this many unsplit workgroups.
    pub workgroup_threshold: u32,
    /// Maximum reduction positions per partition; a positive multiple of 16.
    pub reduction_chunk: u32,
    /// Total logical partial-buffer budget, before aliasing. Selections that
    /// would exceed the remaining budget keep their original implementation.
    pub max_partial_bytes: usize,
}

impl CompileOptions {
    fn gemv_kernel(
        &self,
        group: ShaderGroup,
        format: WeightFormat,
        caps: crate::codegen::CoopCaps,
        n: u32,
    ) -> Kernel {
        let mut shape = self.gemv_shape.map_or_else(
            || crate::codegen::GemvShape::initial(group),
            |shape| shape.for_group(group),
        );
        // Native 16x16 f32 devices include CDNA, whose dense forward GEMVs
        // read best with grouped columns in 256-thread workgroups. Narrower
        // outputs keep one group to retain enough workgroups. Explicit
        // shapes win.
        if self.gemv_shape.is_none()
            && caps.f32_tile == 16
            && format == WeightFormat::F32
            && matches!(group, ShaderGroup::MatMulGemv | ShaderGroup::MatMulGemvAdd)
            && n >= 512
        {
            shape.column_groups = if n <= 2048 {
                2
            } else if n < 16384 {
                4
            } else {
                8
            };
            shape.threads = 256 / shape.column_groups;
        }
        if format.is_quantized() && !(format == WeightFormat::Q8 && self.quantized_activations) {
            shape.column_groups = 1;
        }
        Kernel::Gemv {
            shape,
            integer_dot: self.quantized_activations
                && matches!(group, ShaderGroup::MatMulGemv | ShaderGroup::MatMulGemvAdd)
                && matches!(
                    format,
                    WeightFormat::Q40
                        | WeightFormat::Q8
                        | WeightFormat::Q4K
                        | WeightFormat::Q5K
                        | WeightFormat::Q6K
                        | WeightFormat::Q3K
                ),
        }
    }
}

/// Identifies which shader and entry point to use.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderEntry {
    #[default]
    MatMul,
    /// A generated pointwise or reduction kernel. The dispatch's `kernel`
    /// says what it computes and determines its binding layout.
    Generated,
    MatMulAT,
    MatMulBT,
    BlockMatMul,
    BlockMatMulAT,
    BlockMatMulBT,
    /// Batch-major products: `[B, M, K] × [B, K, N] → [B, M, N]`.
    BatchMatMul,
    BatchMatMulAT,
    BatchMatMulBT,
    /// M=1 GEMV specialization of MatMul. Selected when `C = A × B` has
    /// a single row on the output side (LM decode path).
    MatMulGemv,
    /// M=1 GEMV with fused residual add: `C = A × B + D`.
    /// Selected for FusedMatMulAdd when M=1.
    MatMulGemvAdd,
    /// M=1 MatMulBT specialization (`B` stored `[N,K]`). K-split with
    /// naturally coalesced vec4 reads along the contiguous K axis.
    MatMulGemvBT,
    /// M=1 transposed-B GEMV with a fused addend.
    MatMulGemvBTAdd,
    FusedMatMulAdd,
    FusedMatMulATAdd,
    FusedMatMulBTAdd,
    SgdUpdate,
    AdamUpdate,
    ScatterAdd,
    ScatterAddAtomic,
    SumAll,
    MeanAll,
    CrossEntropyLoss,
    CrossEntropyLossIndices,
    BceLoss,
    Transpose,
    /// RmsNorm with the consumer's residual add folded in. Selected by
    /// `fuse_rmsnorm_into_add` for a norm whose only reader is an `Add`;
    /// computes the same values with one dispatch instead of two.
    RmsNormAdd,
    Embedding,
    ToF16,
    ToBF16,
    FromBF16,
    RoPE,
    RoPEGrad,
    LayerNorm,
    MultiHeadAttn,
    /// Flash Attention 2 forward: BQ>1 multi-query tiling.
    FlashAttention,
    /// Cooperative-matrix flash attention forward (Phase 1: coop QK^T,
    /// scalar softmax + PV). Enabled on compatible devices unless
    /// `MEGANEURA_FLASH_FWD_COOP=0`.
    /// BQ=BKV=16, dispatched as `[ceil(q_seq/16), num_heads, 1]`.
    FlashAttentionCoop,
    /// Forward attention using native 16x16 f32 cooperative matrices.
    FlashAttentionCoopF32,
    /// F16 QK and PV products, with F32 softmax and accumulation.
    FlashAttentionProducts,
    /// Attention backward; the kernel family says which part and path.
    AttentionGrad(crate::kernels::attention_grad::AttentionGrad),
    SwiGLUGradGate,
    SwiGLUGradUp,
    SiluGrad,
    SwiGLUConcat,
    SwiGLUConcatGrad,
    GeGLUConcat,
    GeGLUConcatGrad,
    SumRows,
    RmsNormGradW,
    RmsNormGradWRowPar,
    RmsNormGradX,
    LayerNormGradWB,
    LayerNormGradX,
    /// Precompute rsqrt for RmsNorm (phase 1 of two-phase fusion)
    RmsNormRsqrt,
    /// Precompute per-row `(mean, rstd)` for LayerNorm (phase 1 of two-phase fusion).
    LayerNormStats,
    GroupNorm,
    GroupNormSilu,
    /// Per-slice (sum, M2) of a group, first pass of chunked GroupNorm.
    GroupNormStats,
    /// Per-(batch, group) `(mean, rstd)` directly from NCHW input (chunks == 1).
    GroupNormMeanRstd,
    /// Combine `GroupNormStats` `(sum, M2)` partials into per-(batch, group) `(mean, rstd)`.
    GroupNormCombineStats,
    GroupNormApply,
    GroupNormGradInput,
    GroupNormGradWeightBias,
    /// Per-(batch, group) mean and inverse deviation shared by both
    /// GroupNorm backward kernels.
    GroupNormGradStats,
    Concat,
    SplitA,
    /// Axis permutation of a tensor of rank at most 4.
    Permute,
    SplitB,
    Upsample2x,
    Upsample2xGrad,
    /// Depthwise Conv2d forward (groups == channels). Weight shape
    /// `[C, 1, kH, kW]`; each output channel reads one input channel.
    /// Used by EfficientNet MBConv blocks.
    Conv2dDw,
    /// Per-channel broadcast multiply: `dst[n,c,h,w] = src[n,c,h,w] * gate[n,c]`.
    /// Used by EfficientNet Squeeze-and-Excitation.
    MulPerChannel,
    Conv2dGemm,
    Conv2dGemmSmall,
    /// 16×16 register tile for convolutions whose 32-wide grid is still tiny.
    Conv2dGemm16,
    /// Generated conv2d forward coop kernel specialized for (kernel_h, kernel_w, stride).
    Conv2dGemmCoopGen(u32, u32, u32),
    /// Explicit BF16 operands, F32 accumulation and checked partial tiles.
    Conv2dBF16 {
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        output_bf16: bool,
    },
    Conv2dGradInputGemm,
    Conv2dGradInputGemmSmall,
    Conv2dGradInputGemm16,
    /// Generated conv2d grad_input coop kernel specialized for (kernel_h, kernel_w, stride).
    Conv2dGradInputGemmCoopGen(u32, u32, u32),
    Conv2dGradWeightGemm,
    Conv2dGradWeightGemmSmall,
    Conv2dGradWeightGemm16,
    /// Split reduction tiles into `[split, Co, Ci*Kh*Kw]` partials for SumRows.
    Conv2dGradWeightGemmSplit,
    Conv2dGradWeightGemmSplitSmall,
    Conv2dGradWeightGemmSplit16,
    CacheWrite,
    CacheWritePrefix,
    CachedAttention,
    /// Attention with an additive per-head bias, one workgroup per query
    /// row and head: full, causal or over a cache prefix.
    BiasedAttention,
    CachedQueryAttention,
    CachedBlockAttention,
    /// Flash-decoding split-K partial: per-slice online-softmax partials.
    CachedBlockAttentionSplit,
    /// Merges the split-K partials into the attention output.
    CachedBlockAttentionCombine,
    ChunkedRelativeAttention,
    PrefixLast,
    RoPEDynamic,
    RoPEDynamicFactors,
    RoPEPositions,
    AxialRoPE,
    MaxPool2d,
    MaxPool2dGrad,
    GlobalAvgPool,
    GlobalAvgPoolGrad,
    PairwiseGrad,
    WinogradInputTransform,
    WinogradOutputTransform {
        /// Add the residual input while storing the transformed output.
        fused: bool,
    },
    WinogradBatchedMatMul,
    WinogradWeightTransform,
    /// Squared-gradient partial sums, one slot per workgroup, then a
    /// single-workgroup total of those partials. Pair with `GradClipScale`.
    GradClipNormSq,
    /// In-place scale a gradient buffer by `min(1, max_norm / norm)`,
    /// where `norm = sqrt(acc[0])` from the accumulator
    /// produced by `GradClipNormSq`.
    GradClipScale,
    /// Per-parameter adaptive gradient clipping. One workgroup measures the
    /// parameter and gradient norms and scales the gradient in place.
    AdaptiveGradClip,
    /// Temporal gradient accumulation: `acc[i] += grad[i] * scale`. Adds
    /// each step's fresh (overwritten) grad into a persistent accumulator
    /// so gradients sum across `step()` calls. Cleared by `zero_grad`.
    GradAccum,
}

impl ShaderEntry {
    /// Coarse workload family used by structured performance profiles.
    ///
    /// These categories intentionally match the paper-level decomposition:
    /// they are stable enough to compare profiles across revisions while the
    /// individual shader variants continue to evolve.
    pub fn profile_family(&self) -> &'static str {
        match *self {
            ShaderEntry::Generated => "pointwise",
            ShaderEntry::MatMul
            | ShaderEntry::MatMulAT
            | ShaderEntry::MatMulBT
            | ShaderEntry::BlockMatMul
            | ShaderEntry::BlockMatMulAT
            | ShaderEntry::BlockMatMulBT
            | ShaderEntry::BatchMatMul
            | ShaderEntry::BatchMatMulAT
            | ShaderEntry::BatchMatMulBT
            | ShaderEntry::MatMulGemv
            | ShaderEntry::MatMulGemvAdd
            | ShaderEntry::MatMulGemvBT
            | ShaderEntry::MatMulGemvBTAdd
            | ShaderEntry::FusedMatMulAdd
            | ShaderEntry::FusedMatMulATAdd
            | ShaderEntry::FusedMatMulBTAdd => "matrix",

            ShaderEntry::MultiHeadAttn
            | ShaderEntry::FlashAttention
            | ShaderEntry::FlashAttentionCoop
            | ShaderEntry::FlashAttentionProducts
            | ShaderEntry::FlashAttentionCoopF32
            | ShaderEntry::AttentionGrad(_)
            | ShaderEntry::CachedAttention
            | ShaderEntry::BiasedAttention
            | ShaderEntry::CachedQueryAttention
            | ShaderEntry::CachedBlockAttention
            | ShaderEntry::CachedBlockAttentionSplit
            | ShaderEntry::CachedBlockAttentionCombine
            | ShaderEntry::ChunkedRelativeAttention => "attention",

            ShaderEntry::Conv2dDw
            | ShaderEntry::Conv2dBF16 { .. }
            | ShaderEntry::Conv2dGemm
            | ShaderEntry::Conv2dGemmSmall
            | ShaderEntry::Conv2dGemm16
            | ShaderEntry::Conv2dGemmCoopGen(..)
            | ShaderEntry::Conv2dGradInputGemm
            | ShaderEntry::Conv2dGradInputGemmSmall
            | ShaderEntry::Conv2dGradInputGemm16
            | ShaderEntry::Conv2dGradInputGemmCoopGen(..)
            | ShaderEntry::Conv2dGradWeightGemm
            | ShaderEntry::Conv2dGradWeightGemmSmall
            | ShaderEntry::Conv2dGradWeightGemm16
            | ShaderEntry::Conv2dGradWeightGemmSplit
            | ShaderEntry::Conv2dGradWeightGemmSplitSmall
            | ShaderEntry::Conv2dGradWeightGemmSplit16
            | ShaderEntry::Upsample2x
            | ShaderEntry::Upsample2xGrad
            | ShaderEntry::MaxPool2d
            | ShaderEntry::MaxPool2dGrad
            | ShaderEntry::WinogradInputTransform
            | ShaderEntry::WinogradOutputTransform { .. }
            | ShaderEntry::WinogradBatchedMatMul
            | ShaderEntry::WinogradWeightTransform => "convolution_spatial",

            ShaderEntry::SumAll
            | ShaderEntry::MeanAll
            | ShaderEntry::CrossEntropyLoss
            | ShaderEntry::CrossEntropyLossIndices
            | ShaderEntry::BceLoss
            | ShaderEntry::RmsNormAdd
            | ShaderEntry::LayerNorm
            | ShaderEntry::SumRows
            | ShaderEntry::RmsNormGradW
            | ShaderEntry::RmsNormGradWRowPar
            | ShaderEntry::RmsNormGradX
            | ShaderEntry::LayerNormGradWB
            | ShaderEntry::LayerNormGradX
            | ShaderEntry::RmsNormRsqrt
            | ShaderEntry::LayerNormStats
            | ShaderEntry::GroupNorm
            | ShaderEntry::GroupNormSilu
            | ShaderEntry::GroupNormStats
            | ShaderEntry::GroupNormMeanRstd
            | ShaderEntry::GroupNormCombineStats
            | ShaderEntry::GroupNormApply
            | ShaderEntry::GroupNormGradInput
            | ShaderEntry::GroupNormGradWeightBias
            | ShaderEntry::GroupNormGradStats
            | ShaderEntry::GlobalAvgPool
            | ShaderEntry::GlobalAvgPoolGrad
            | ShaderEntry::PairwiseGrad => "normalization_reduction",

            ShaderEntry::SgdUpdate
            | ShaderEntry::AdamUpdate
            | ShaderEntry::GradClipNormSq
            | ShaderEntry::GradClipScale
            | ShaderEntry::AdaptiveGradClip
            | ShaderEntry::GradAccum => "optimizer",

            ShaderEntry::ScatterAdd
            | ShaderEntry::ScatterAddAtomic
            | ShaderEntry::Transpose
            | ShaderEntry::Embedding
            | ShaderEntry::ToF16
            | ShaderEntry::ToBF16
            | ShaderEntry::FromBF16
            | ShaderEntry::Concat
            | ShaderEntry::SplitA
            | ShaderEntry::SplitB
            | ShaderEntry::Permute
            | ShaderEntry::CacheWrite
            | ShaderEntry::CacheWritePrefix
            | ShaderEntry::PrefixLast => "data_movement",

            ShaderEntry::RoPE
            | ShaderEntry::RoPEGrad
            | ShaderEntry::SwiGLUGradGate
            | ShaderEntry::SwiGLUGradUp
            | ShaderEntry::SiluGrad
            | ShaderEntry::SwiGLUConcat
            | ShaderEntry::SwiGLUConcatGrad
            | ShaderEntry::GeGLUConcat
            | ShaderEntry::GeGLUConcatGrad
            | ShaderEntry::MulPerChannel
            | ShaderEntry::RoPEDynamic
            | ShaderEntry::RoPEDynamicFactors
            | ShaderEntry::RoPEPositions
            | ShaderEntry::AxialRoPE => "pointwise",
        }
    }

    pub const fn is_matmul(&self) -> bool {
        matches!(
            self,
            Self::MatMul
                | Self::MatMulAT
                | Self::MatMulBT
                | Self::FusedMatMulAdd
                | Self::FusedMatMulATAdd
                | Self::FusedMatMulBTAdd
        )
    }

    /// Forward implicit-GEMM convolutions sharing the same parameter layout.
    pub const fn is_conv2d_gemm(&self) -> bool {
        matches!(
            self,
            Self::Conv2dGemm
                | Self::Conv2dGemmSmall
                | Self::Conv2dGemm16
                | Self::Conv2dGemmCoopGen(..)
        )
    }

    pub const fn is_attention(&self) -> bool {
        matches!(
            self,
            Self::FlashAttention
                | Self::MultiHeadAttn
                | Self::FlashAttentionCoop
                | Self::FlashAttentionProducts
                | Self::FlashAttentionCoopF32
        )
    }

    pub fn shader_group(&self) -> crate::codegen::ShaderGroup {
        use crate::codegen::ShaderGroup;
        match *self {
            ShaderEntry::Generated => ShaderGroup::Generated,
            ShaderEntry::MatMul => ShaderGroup::MatMul,
            ShaderEntry::MatMulAT => ShaderGroup::MatMulAT,
            ShaderEntry::MatMulBT => ShaderGroup::MatMulBT,
            ShaderEntry::BlockMatMul => ShaderGroup::BlockMatMul,
            ShaderEntry::BlockMatMulAT => ShaderGroup::BlockMatMulAT,
            ShaderEntry::BlockMatMulBT => ShaderGroup::BlockMatMulBT,
            ShaderEntry::BatchMatMul => ShaderGroup::BatchMatMul,
            ShaderEntry::BatchMatMulAT => ShaderGroup::BatchMatMulAT,
            ShaderEntry::BatchMatMulBT => ShaderGroup::BatchMatMulBT,
            ShaderEntry::MatMulGemv => ShaderGroup::MatMulGemv,
            ShaderEntry::MatMulGemvAdd => ShaderGroup::MatMulGemvAdd,
            ShaderEntry::MatMulGemvBT => ShaderGroup::MatMulGemvBT,
            ShaderEntry::MatMulGemvBTAdd => ShaderGroup::MatMulGemvBTAdd,
            ShaderEntry::FusedMatMulAdd => ShaderGroup::MatMulAdd,
            ShaderEntry::FusedMatMulATAdd => ShaderGroup::MatMulATAdd,
            ShaderEntry::FusedMatMulBTAdd => ShaderGroup::MatMulBTAdd,
            ShaderEntry::SgdUpdate => ShaderGroup::Sgd,
            ShaderEntry::AdamUpdate => ShaderGroup::Adam,
            ShaderEntry::ScatterAdd => ShaderGroup::ScatterAdd,
            ShaderEntry::ScatterAddAtomic => ShaderGroup::ScatterAddAtomic,
            ShaderEntry::SumAll | ShaderEntry::MeanAll => ShaderGroup::Reduce,
            ShaderEntry::CrossEntropyLoss | ShaderEntry::CrossEntropyLossIndices => {
                ShaderGroup::CrossEntropy
            }
            ShaderEntry::BceLoss => ShaderGroup::BceLoss,
            ShaderEntry::Transpose => ShaderGroup::Transpose,
            ShaderEntry::RmsNormAdd => ShaderGroup::RmsNormAdd,
            ShaderEntry::Embedding => ShaderGroup::Embedding,
            ShaderEntry::ToF16 => ShaderGroup::ToF16,
            ShaderEntry::ToBF16 => ShaderGroup::ToBF16,
            ShaderEntry::FromBF16 => ShaderGroup::FromBF16,
            ShaderEntry::RoPE => ShaderGroup::RoPE,
            ShaderEntry::RoPEGrad => ShaderGroup::RoPEGrad,
            ShaderEntry::LayerNorm => ShaderGroup::LayerNorm,
            ShaderEntry::MultiHeadAttn => ShaderGroup::MultiHeadAttn,
            ShaderEntry::FlashAttention => ShaderGroup::FlashAttention,
            ShaderEntry::FlashAttentionCoop => ShaderGroup::FlashAttentionCoop,
            ShaderEntry::FlashAttentionCoopF32 => ShaderGroup::FlashAttentionCoopF32,
            ShaderEntry::FlashAttentionProducts => ShaderGroup::FlashAttentionProducts,
            ShaderEntry::AttentionGrad(kernel) => ShaderGroup::AttentionGrad(kernel),
            ShaderEntry::SwiGLUGradGate | ShaderEntry::SwiGLUGradUp | ShaderEntry::SiluGrad => {
                ShaderGroup::SwiGLUGrad
            }
            ShaderEntry::SwiGLUConcat
            | ShaderEntry::SwiGLUConcatGrad
            | ShaderEntry::GeGLUConcat
            | ShaderEntry::GeGLUConcatGrad => ShaderGroup::SwiGLUConcat,
            ShaderEntry::SumRows => ShaderGroup::SumRows,
            ShaderEntry::RmsNormGradW | ShaderEntry::RmsNormGradX => ShaderGroup::RmsNormGrad,
            ShaderEntry::RmsNormGradWRowPar => ShaderGroup::RmsNormGradWRowPar,
            ShaderEntry::LayerNormGradWB | ShaderEntry::LayerNormGradX => {
                ShaderGroup::LayerNormGrad
            }
            ShaderEntry::RmsNormRsqrt => ShaderGroup::RmsNormRsqrt,
            ShaderEntry::LayerNormStats => ShaderGroup::LayerNormStats,
            ShaderEntry::GroupNorm => ShaderGroup::GroupNorm,
            ShaderEntry::GroupNormSilu => ShaderGroup::GroupNormSilu,
            ShaderEntry::GroupNormApply | ShaderEntry::GroupNormStats => ShaderGroup::GroupNorm,
            ShaderEntry::GroupNormMeanRstd | ShaderEntry::GroupNormCombineStats => {
                ShaderGroup::GroupNormMeanRstd
            }
            ShaderEntry::GroupNormGradInput => ShaderGroup::GroupNormGrad,
            ShaderEntry::GroupNormGradWeightBias => ShaderGroup::GroupNormGrad,
            ShaderEntry::GroupNormGradStats => ShaderGroup::GroupNormGrad,
            ShaderEntry::Concat => ShaderGroup::Concat,
            ShaderEntry::SplitA | ShaderEntry::SplitB => ShaderGroup::Split,
            ShaderEntry::Permute => ShaderGroup::Permute,
            ShaderEntry::Upsample2x => ShaderGroup::Upsample,
            ShaderEntry::Upsample2xGrad => ShaderGroup::UpsampleGrad,
            ShaderEntry::Conv2dDw => ShaderGroup::Conv2dDw,
            ShaderEntry::MulPerChannel => ShaderGroup::MulPerChannel,
            ShaderEntry::Conv2dGemm => ShaderGroup::Conv2dGemm,
            ShaderEntry::Conv2dBF16 {
                kernel_h,
                kernel_w,
                stride,
                output_bf16,
            } => ShaderGroup::Conv2dBF16 {
                kernel_h,
                kernel_w,
                stride,
                output_bf16,
            },
            ShaderEntry::Conv2dGemmCoopGen(..) => ShaderGroup::Conv2dGemmCoop,
            ShaderEntry::Conv2dGemmSmall => ShaderGroup::Conv2dGemmSmall,
            ShaderEntry::Conv2dGemm16 => ShaderGroup::Conv2dGemm16,
            ShaderEntry::Conv2dGradInputGemm => ShaderGroup::Conv2dGradInputGemm,
            ShaderEntry::Conv2dGradInputGemmSmall => ShaderGroup::Conv2dGradInputGemmSmall,
            ShaderEntry::Conv2dGradInputGemm16 => ShaderGroup::Conv2dGradInputGemm16,
            ShaderEntry::Conv2dGradInputGemmCoopGen(..) => ShaderGroup::Conv2dGradInputGemmCoop,
            ShaderEntry::Conv2dGradWeightGemm => ShaderGroup::Conv2dGradWeightGemm,
            ShaderEntry::Conv2dGradWeightGemmSmall => ShaderGroup::Conv2dGradWeightGemmSmall,
            ShaderEntry::Conv2dGradWeightGemm16 => ShaderGroup::Conv2dGradWeightGemm16,
            ShaderEntry::Conv2dGradWeightGemmSplit => ShaderGroup::Conv2dGradWeightGemmSplit,
            ShaderEntry::Conv2dGradWeightGemmSplitSmall => {
                ShaderGroup::Conv2dGradWeightGemmSplitSmall
            }
            ShaderEntry::Conv2dGradWeightGemmSplit16 => ShaderGroup::Conv2dGradWeightGemmSplit16,
            ShaderEntry::CacheWrite => ShaderGroup::CacheWrite,
            ShaderEntry::CacheWritePrefix => ShaderGroup::CacheWritePrefix,
            ShaderEntry::CachedAttention => ShaderGroup::CachedAttention,
            ShaderEntry::BiasedAttention => ShaderGroup::BiasedAttention,
            ShaderEntry::CachedQueryAttention => ShaderGroup::CachedQueryAttention,
            ShaderEntry::CachedBlockAttention => ShaderGroup::CachedBlockAttention,
            ShaderEntry::CachedBlockAttentionSplit => ShaderGroup::CachedBlockAttentionSplit,
            ShaderEntry::CachedBlockAttentionCombine => ShaderGroup::CachedBlockAttentionCombine,
            ShaderEntry::ChunkedRelativeAttention => ShaderGroup::ChunkedRelativeAttention,
            ShaderEntry::PrefixLast => ShaderGroup::PrefixLast,
            ShaderEntry::RoPEDynamic | ShaderEntry::RoPEDynamicFactors => ShaderGroup::RoPEDynamic,
            ShaderEntry::RoPEPositions | ShaderEntry::AxialRoPE => ShaderGroup::RoPEDynamic,
            ShaderEntry::MaxPool2d => ShaderGroup::MaxPool2d,
            ShaderEntry::MaxPool2dGrad => ShaderGroup::MaxPool2dGrad,
            ShaderEntry::GlobalAvgPool => ShaderGroup::GlobalAvgPool,
            ShaderEntry::GlobalAvgPoolGrad => ShaderGroup::GlobalAvgPoolGrad,
            ShaderEntry::PairwiseGrad => ShaderGroup::PairwiseGrad,
            ShaderEntry::WinogradInputTransform => ShaderGroup::WinogradInputTransform,
            ShaderEntry::WinogradOutputTransform { fused } => {
                ShaderGroup::WinogradOutputTransform { fused }
            }
            ShaderEntry::WinogradBatchedMatMul => ShaderGroup::WinogradBatchedMatMul,
            ShaderEntry::WinogradWeightTransform => ShaderGroup::WinogradWeightTransform,
            ShaderEntry::GradClipNormSq => ShaderGroup::GradClipNormSq,
            ShaderEntry::GradClipScale => ShaderGroup::GradClipScale,
            ShaderEntry::AdaptiveGradClip => ShaderGroup::AdaptiveGradClip,
            ShaderEntry::GradAccum => ShaderGroup::GradAccum,
        }
    }

    pub fn entry_point(&self) -> &'static str {
        match *self {
            ShaderEntry::Generated => crate::schedule::POINTWISE_ENTRY,
            ShaderEntry::BlockMatMul
            | ShaderEntry::BlockMatMulAT
            | ShaderEntry::BlockMatMulBT
            | ShaderEntry::BatchMatMul
            | ShaderEntry::BatchMatMulAT
            | ShaderEntry::BatchMatMulBT => "main",
            ShaderEntry::MatMul
            | ShaderEntry::MatMulAT
            | ShaderEntry::MatMulBT
            | ShaderEntry::MatMulGemv
            | ShaderEntry::MatMulGemvAdd
            | ShaderEntry::MatMulGemvBT
            | ShaderEntry::MatMulGemvBTAdd
            | ShaderEntry::FusedMatMulAdd
            | ShaderEntry::FusedMatMulATAdd
            | ShaderEntry::FusedMatMulBTAdd
            | ShaderEntry::SgdUpdate
            | ShaderEntry::AdamUpdate
            | ShaderEntry::ScatterAdd
            | ShaderEntry::ScatterAddAtomic
            | ShaderEntry::CrossEntropyLoss
            | ShaderEntry::BceLoss
            | ShaderEntry::Transpose => "main",
            ShaderEntry::CrossEntropyLossIndices => "indexed",
            ShaderEntry::SumAll => "sum_all",
            ShaderEntry::MeanAll => "mean_all",
            ShaderEntry::RmsNormAdd => "main",
            ShaderEntry::Embedding => "main",
            ShaderEntry::ToF16 => "main",
            ShaderEntry::ToBF16 | ShaderEntry::FromBF16 => "main",
            ShaderEntry::RoPE => "main",
            ShaderEntry::RoPEGrad => "main",
            ShaderEntry::LayerNorm => "main",
            ShaderEntry::MultiHeadAttn
            | ShaderEntry::FlashAttention
            | ShaderEntry::FlashAttentionCoop
            | ShaderEntry::FlashAttentionProducts
            | ShaderEntry::FlashAttentionCoopF32
            | ShaderEntry::AttentionGrad(_) => "main",
            ShaderEntry::SwiGLUGradGate => "swiglu_grad_gate",
            ShaderEntry::SwiGLUGradUp => "swiglu_grad_up",
            ShaderEntry::SiluGrad => "silu_grad",
            ShaderEntry::SwiGLUConcat => "swiglu_concat",
            ShaderEntry::SwiGLUConcatGrad => "swiglu_concat_grad",
            ShaderEntry::GeGLUConcat => "geglu_concat",
            ShaderEntry::GeGLUConcatGrad => "geglu_concat_grad",
            ShaderEntry::SumRows => "sum_rows",
            ShaderEntry::RmsNormGradW => "rms_norm_grad_w",
            ShaderEntry::RmsNormGradWRowPar => "rms_norm_grad_w_rowpar",
            ShaderEntry::RmsNormGradX => "rms_norm_grad_x",
            ShaderEntry::LayerNormGradWB => "layer_norm_grad_wb",
            ShaderEntry::LayerNormGradX => "layer_norm_grad_x",
            ShaderEntry::RmsNormRsqrt | ShaderEntry::LayerNormStats => "main",
            ShaderEntry::GroupNorm | ShaderEntry::GroupNormSilu => "main",
            ShaderEntry::GroupNormApply => "apply",
            ShaderEntry::GroupNormStats => "stats",
            ShaderEntry::GroupNormMeanRstd => "from_src",
            ShaderEntry::GroupNormCombineStats => "from_partials",
            ShaderEntry::GroupNormGradInput => "grad_input",
            ShaderEntry::GroupNormGradWeightBias => "grad_weight_bias",
            ShaderEntry::GroupNormGradStats => "grad_stats",
            ShaderEntry::Concat => "main",
            ShaderEntry::SplitA => "split_a",
            ShaderEntry::Permute => "main",
            ShaderEntry::SplitB => "split_b",
            ShaderEntry::Upsample2x => "main",
            ShaderEntry::Upsample2xGrad => "main",
            ShaderEntry::Conv2dDw => "main",
            ShaderEntry::MulPerChannel => "main",
            ShaderEntry::Conv2dGemm
            | ShaderEntry::Conv2dBF16 { .. }
            | ShaderEntry::Conv2dGemmSmall
            | ShaderEntry::Conv2dGemm16
            | ShaderEntry::Conv2dGemmCoopGen(..) => "main",
            ShaderEntry::Conv2dGradInputGemm
            | ShaderEntry::Conv2dGradInputGemmSmall
            | ShaderEntry::Conv2dGradInputGemm16
            | ShaderEntry::Conv2dGradInputGemmCoopGen(..) => "main",
            ShaderEntry::Conv2dGradWeightGemm
            | ShaderEntry::Conv2dGradWeightGemmSmall
            | ShaderEntry::Conv2dGradWeightGemm16
            | ShaderEntry::Conv2dGradWeightGemmSplit
            | ShaderEntry::Conv2dGradWeightGemmSplitSmall
            | ShaderEntry::Conv2dGradWeightGemmSplit16 => "main",
            ShaderEntry::CacheWrite => "main",
            ShaderEntry::CacheWritePrefix => "main",
            ShaderEntry::CachedAttention => "main",
            ShaderEntry::BiasedAttention => "main",
            ShaderEntry::CachedQueryAttention => "main",
            ShaderEntry::CachedBlockAttention => "main",
            ShaderEntry::CachedBlockAttentionSplit => "main",
            ShaderEntry::CachedBlockAttentionCombine => "main",
            ShaderEntry::ChunkedRelativeAttention => "main",
            ShaderEntry::PrefixLast => "main",
            ShaderEntry::RoPEDynamic => "main",
            ShaderEntry::RoPEDynamicFactors => "with_factors",
            ShaderEntry::RoPEPositions => "with_positions",
            ShaderEntry::AxialRoPE => "axial_positions",
            ShaderEntry::MaxPool2d => "max_pool_2d",
            ShaderEntry::MaxPool2dGrad => "main",
            ShaderEntry::GlobalAvgPool => "global_avg_pool",
            ShaderEntry::GlobalAvgPoolGrad => "main",
            ShaderEntry::PairwiseGrad => "main",
            ShaderEntry::WinogradInputTransform
            | ShaderEntry::WinogradOutputTransform { .. }
            | ShaderEntry::WinogradBatchedMatMul
            | ShaderEntry::WinogradWeightTransform => "main",
            ShaderEntry::GradClipNormSq
            | ShaderEntry::GradClipScale
            | ShaderEntry::AdaptiveGradClip
            | ShaderEntry::GradAccum => "main",
        }
    }
}

impl Dispatch {
    /// Coarse workload family for this concrete dispatch.
    ///
    /// Generated schedule kernels retain a legacy `shader` entry for binding
    /// layout compatibility, so their schedule kind takes precedence over
    /// that placeholder when profiling.
    pub fn profile_family(&self) -> &'static str {
        if self.is_row_data_movement() {
            "data_movement"
        } else if self.reduction().is_some() {
            "normalization_reduction"
        } else if self.pointwise().is_some() {
            "pointwise"
        } else {
            self.shader.profile_family()
        }
    }

    fn is_inner_broadcast(&self) -> bool {
        self.shader == ShaderEntry::GlobalAvgPoolGrad && self.params.get(2) == Some(&1)
    }

    fn is_row_data_movement(&self) -> bool {
        self.shader == ShaderEntry::GlobalAvgPoolGrad
            && self.params.get(2).is_some_and(|&mode| mode != 0)
    }

    fn is_zero_fill(&self) -> bool {
        self.pointwise().is_some_and(|dag| {
            dag.n_inputs == 1 && dag.ops == [Pw::const_f32(0.0)] && dag.output == 0
        })
    }

    #[cfg(test)]
    fn is_row_scaled_atomic_scatter(&self) -> bool {
        self.shader == ShaderEntry::ScatterAddAtomic
            && self.params.get(3).is_some_and(|&mode| mode != 0)
    }
}

/// A RmsNorm folded into a GEMV's A operand.
///
/// A modifier on `ShaderEntry::MatMulGemv` rather than a shader entry of
/// its own, in the same way `weight_format` is: variants of a kernel are
/// resolved when the pipeline is picked, so fusions compose with the other
/// axes instead of multiplying the entry enum.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GemvRmsNorm {
    /// The norm's weight vector, applied per element alongside the scale.
    pub weight: BufferRef,
    /// `f32::to_bits` of the norm's epsilon.
    pub eps_bits: u32,
}

/// Maximum extra storage buffers an epilogue may bind alongside the
/// contraction's own inputs and output. Capped so total storage bindings
/// stay within the portable 8-buffer floor (`FusedMatMulAdd` uses 4 base
/// storage buffers + up to 4 epilogue buffers).
pub const MAX_EPILOGUE_INPUTS: usize = 4;

/// A fused epilogue attached to a contraction's store slot (`store(coords, value)`).
pub type MatMulEpilogue = StoreSlot<BufferRef>;

/// Maximum extra storage buffers a load slot may bind alongside the
/// contraction's own inputs and output.
pub const MAX_PROLOGUE_INPUTS: usize = 4;

/// A fused prologue attached to a contraction's load slot (`load(operand, coords)`).
pub type MatMulPrologue = LoadSlot<BufferRef>;
/// Slices to split each GroupNorm group into, so the normalisation's
/// parallelism follows the image instead of the batch.
///
/// The single-pass kernel launches `batch * num_groups` workgroups, which at
/// inference is a handful however large the image is. Enough slices to fill
/// the device, but not so many that a workgroup has less than a few thousand
/// elements to chew on, nor that combining the partials costs more than
/// splitting saved.
pub fn group_norm_chunks(batch: u32, channels: u32, spatial: u32, num_groups: u32) -> u32 {
    const TARGET_WORKGROUPS: u32 = 1024;
    const MIN_PER_WORKGROUP: u32 = 2048;
    let group_size = (channels / num_groups.max(1)) * spatial;
    let by_occupancy = TARGET_WORKGROUPS.div_ceil((batch * num_groups).max(1));
    let by_work = (group_size / MIN_PER_WORKGROUP).max(1);
    let mut chunks = by_occupancy.min(by_work).clamp(1, 256);
    // The generated reduction archetype treats every row as the same length.
    // Pick the closest exact divisor so each chunk is one contiguous row and
    // no bespoke ragged-tail statistics kernel is needed.
    while !group_size.is_multiple_of(chunks) {
        chunks -= 1;
    }
    chunks
}

/// Rows each workgroup folds into one partial row of a norm weight gradient.
///
/// Folding rows shrinks the `[blocks, cols]` partial buffer that SumRows
/// reads back, at the cost of workgroups. Blocks grow until about 192
/// workgroups remain (a few per SM): Whisper's 1500 × 384 LayerNorm took
/// 19.3 µs plus two SumRows passes on one row a workgroup, 9.1 µs plus one
/// on eight (RTX 5070, profiled); 3000 rows did best on 16, 128 on one or
/// two. The kernels split their 256 lanes evenly across a block's rows, so
/// a block is a power of two up to 32.
fn norm_weight_grad_rows_per_workgroup(rows: u32) -> u32 {
    const TARGET_WORKGROUPS: u32 = 192;
    rows.div_ceil(TARGET_WORKGROUPS)
        .next_power_of_two()
        .clamp(1, 32)
}

/// Order dependent dispatches, form barrier groups, then fuse within groups.
pub fn schedule_dispatches(plan: &mut ExecutionPlan, serial: bool, fuse_horizontal: bool) {
    #[cfg(any(test, debug_assertions))]
    let before = plan.dataflow_digest();
    reorder_by_level(&mut plan.dispatches);
    #[cfg(any(test, debug_assertions))]
    assert_eq!(
        plan.dataflow_digest(),
        before,
        "reorder_by_level altered plan dataflow"
    );
    plan.groups = group_and_fuse(&mut plan.dispatches, serial, fuse_horizontal);
}

fn group_and_fuse(
    dispatches: &mut Vec<Dispatch>,
    serial: bool,
    fuse_horizontal: bool,
) -> Vec<std::ops::Range<usize>> {
    let mut groups = if serial {
        (0..dispatches.len()).map(|i| i..i + 1).collect()
    } else {
        compute_groups(dispatches)
    };
    if fuse_horizontal {
        fuse_horizontal_matmuls(dispatches, &mut groups);
    }
    warn_on_hazards(dispatches, &groups);
    groups
}

/// Stable dependency ordering places independent dispatches next to each other.
///
/// The incoming order is the program: a dispatch follows the latest earlier
/// write of each buffer it reads or writes, and every earlier read of a buffer
/// it writes. Keeping WAR and WAW edges preserves in-place cache updates and
/// overlapping writes.
fn reorder_by_level(dispatches: &mut Vec<Dispatch>) {
    let n = dispatches.len();
    if n == 0 {
        return;
    }
    // Map: buffer id → index of the dispatch that writes it.
    let mut producer: HashMap<u32, usize> = HashMap::new();
    // Map: buffer id → the dispatches that read it since that write.
    let mut readers: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut levels = vec![0u32; n];
    for (i, dispatch) in dispatches.iter().enumerate() {
        let writers = dispatch.read_buffers().filter_map(|b| producer.get(&b.0));
        let overwritten = dispatch.write_buffers().filter_map(|b| producer.get(&b.0));
        let replaced = dispatch
            .write_buffers()
            .filter_map(|b| readers.get(&b.0))
            .flatten();
        let level = writers
            .chain(overwritten)
            .chain(replaced)
            .map(|&pred| levels[pred] + 1)
            .max()
            .unwrap_or(0);
        levels[i] = level;
        for b in dispatch.read_buffers() {
            readers.entry(b.0).or_default().push(i);
        }
        for b in dispatch.write_buffers() {
            producer.insert(b.0, i);
            readers.remove(&b.0);
        }
    }
    // Stable sort by level keeps topological order within a level.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| levels[i]);
    let old = std::mem::take(dispatches);
    *dispatches = order.iter().map(|&i| old[i].clone()).collect();
}

/// Start a new compute pass when a dispatch reads an earlier write (RAW),
/// writes a buffer an earlier dispatch of the pass reads (WAR), or writes a
/// buffer an earlier dispatch of the pass already wrote (WAW).
fn compute_groups(dispatches: &[Dispatch]) -> Vec<std::ops::Range<usize>> {
    let mut groups = Vec::new();
    let mut dirty = HashSet::<u32>::new();
    let mut read = HashSet::<u32>::new();
    let mut start = 0;
    for (i, dispatch) in dispatches.iter().enumerate() {
        if dispatch.read_buffers().any(|b| dirty.contains(&b.0))
            || dispatch
                .write_buffers()
                .any(|b| read.contains(&b.0) || dirty.contains(&b.0))
        {
            groups.push(start..i);
            start = i;
            dirty.clear();
            read.clear();
        }
        dirty.extend(dispatch.write_buffers().map(|b| b.0));
        read.extend(dispatch.read_buffers().map(|b| b.0));
    }
    if !dispatches.is_empty() {
        groups.push(start..dispatches.len());
    }
    groups
}

/// Diagnose missing barriers after horizontal fusion.
fn warn_on_hazards(dispatches: &[Dispatch], groups: &[std::ops::Range<usize>]) {
    for group in groups {
        let mut written = HashSet::<u32>::new();
        for i in group.clone() {
            let d = &dispatches[i];
            for ib in d.read_buffers() {
                if written.contains(&ib.0) {
                    log::warn!(
                        "RAW hazard in group: dispatch {} ({:?}) reads buf {} written earlier in same group",
                        i,
                        d.shader,
                        ib.0
                    );
                }
            }
            written.extend(d.write_buffers().map(|b| b.0));
        }
    }
}

/// Pack independent same-A matmuls that share a barrier group into one
/// dispatch (`workgroups[2] = N`, `horizontal_batch = N`).
///
/// Slices may either all carry the same [`StoreSlot`] epilogue, all be bare, or
/// mix slices with one shared epilogue and bare slices (for example GQA/MHA
/// `K+RoPE` paired with bare `V`). Epilogue-bearing slices are placed first
/// (`0..horizontal_epilogue_slices`) so slice 0 owns `matmul_epilogue.inputs`
/// and slices `1..horizontal_epilogue_slices` own `horizontal_epilogue_inputs`.
pub fn fuse_horizontal_matmuls(
    dispatches: &mut Vec<Dispatch>,
    groups: &mut Vec<std::ops::Range<usize>>,
) {
    let old = std::mem::take(dispatches);
    let mut new = Vec::with_capacity(old.len());
    let mut new_groups = Vec::with_capacity(groups.len());
    for group in groups.iter() {
        let members: Vec<usize> = group.clone().collect();
        let mut used = vec![false; members.len()];
        let start = new.len();
        for i in 0..members.len() {
            if used[i] {
                continue;
            }
            let mut batch = vec![members[i]];
            let mut batch_epi: Option<&Dispatch> = old[members[i]]
                .matmul_epilogue
                .is_some()
                .then_some(&old[members[i]]);
            let mut epi_slices = usize::from(batch_epi.is_some());
            // Pass 1: pair matching-epilogue peers first (e.g. Whisper Q+Bias
            // with V+Bias, or MHA Q+RoPE with K+RoPE) before pulling in bare
            // peers in pass 2.
            for mixed in [false, true] {
                for j in (i + 1)..members.len() {
                    if used[j] || batch.len() >= 3 {
                        continue;
                    }
                    let cand = &old[members[j]];
                    let anchor = batch_epi.unwrap_or(&old[members[i]]);
                    let same_epi_presence =
                        anchor.matmul_epilogue.is_some() == cand.matmul_epilogue.is_some();
                    if same_epi_presence == mixed {
                        continue;
                    }
                    let next_count = batch.len() + 1;
                    let next_epi_slices = epi_slices + usize::from(cand.matmul_epilogue.is_some());
                    let epi_owner = batch_epi.or(cand.matmul_epilogue.is_some().then_some(cand));
                    let binding_anchor = epi_owner.unwrap_or(anchor);
                    if can_horizontal_fuse(anchor, cand)
                        && horizontal_binding_count(binding_anchor, next_count, next_epi_slices)
                            <= validate::MAX_STORAGE_BINDINGS
                    {
                        batch.push(members[j]);
                        used[j] = true;
                        epi_slices = next_epi_slices;
                        if batch_epi.is_none() && cand.matmul_epilogue.is_some() {
                            batch_epi = Some(cand);
                        }
                    }
                }
            }
            used[i] = true;
            if batch.len() >= 2 {
                new.push(merge_horizontal(&old, &batch));
            } else {
                new.push(old[members[i]].clone());
            }
        }
        new_groups.push(start..new.len());
    }
    *dispatches = new;
    *groups = new_groups;
}

fn horizontal_binding_count(d: &Dispatch, count: usize, epi_slices: usize) -> usize {
    let pro_bufs = d
        .matmul_prologue
        .as_ref()
        .map_or(0, LoadSlot::storage_buffer_count);
    let (epi_inputs, epi_pos) = d.matmul_epilogue.as_ref().map_or((0, 0), |e| {
        (
            e.inputs.len(),
            usize::from(e.neighbour_pos_buf().is_some())
                + usize::from(e.scatter_pos_buf().is_some()),
        )
    });
    1 + 2 * count + pro_bufs + epi_slices * epi_inputs + epi_pos
}

fn horizontal_workgroups_compatible(a: &Dispatch, b: &Dispatch) -> bool {
    if a.workgroups == b.workgroups {
        return true;
    }
    // Cooperative 16x16 / 8x16x16 widens its column tile from 32 to 64 when
    // carrying a 64-dim RoPE epilogue (`matmul_output_tile_cols`). A bare
    // companion with matching dimensions runs on the widened 64-col horizontal
    // module once merged.
    if a.kernel != Kernel::Cooperative
        || a.workgroups[1] != b.workgroups[1]
        || a.workgroups[2] != 1
        || b.workgroups[2] != 1
    {
        return false;
    }
    let Some((_, n, _)) = a.mnk() else {
        return false;
    };
    let (epi_d, bare_d) = match (a.matmul_epilogue.as_ref(), b.matmul_epilogue.as_ref()) {
        (Some(_), None) => (a, b),
        (None, Some(_)) => (b, a),
        _ => return false,
    };
    let wide_rope = epi_d
        .matmul_epilogue
        .as_ref()
        .and_then(|e| e.neighbour.as_ref())
        .is_some_and(|nb| nb.head_dim() == 64);
    wide_rope && epi_d.workgroups[0] == n.div_ceil(64) && bare_d.workgroups[0] == n.div_ceil(32)
}

fn horizontal_epilogues_compatible(a: &Dispatch, b: &Dispatch) -> bool {
    match (a.matmul_epilogue.as_ref(), b.matmul_epilogue.as_ref()) {
        (None, None) => true,
        (Some(ea), None) => ea.paired.is_none() && !a.writes_cache_row(),
        (None, Some(eb)) => eb.paired.is_none() && !b.writes_cache_row(),
        (Some(ea), Some(eb)) => {
            ea.key() == eb.key()
                && ea.neighbour_pos_buf() == eb.neighbour_pos_buf()
                && ea.scatter_pos_buf() == eb.scatter_pos_buf()
                && ea.paired.is_none()
                && !a.writes_cache_row()
                && !b.writes_cache_row()
        }
    }
}

fn can_horizontal_fuse(a: &Dispatch, b: &Dispatch) -> bool {
    matches!(
        a.shader,
        ShaderEntry::MatMul | ShaderEntry::MatMulAT | ShaderEntry::MatMulBT
    ) && a.shader == b.shader
        && a.workgroups[2] == 1
        && b.workgroups[2] == 1
        && a.params == b.params
        && a.kernel == b.kernel
        && matches!(
            a.kernel,
            Kernel::Default | Kernel::SmallTile | Kernel::Cooperative
        )
        && !a.weight_format.uses_reduced_storage()
        && a.weight_format == b.weight_format
        && a.matmul_prologue == b.matmul_prologue
        && horizontal_epilogues_compatible(a, b)
        && horizontal_workgroups_compatible(a, b)
        && a.gemv_rmsnorm.is_none()
        && b.gemv_rmsnorm.is_none()
        && a.input_buffers.len() == 2
        && b.input_buffers.len() == 2
        && a.input_buffers[0] == b.input_buffers[0]
}

fn merge_horizontal(dispatches: &[Dispatch], batch: &[usize]) -> Dispatch {
    // Place epilogue-bearing slices first so slice 0 always owns
    // `matmul_epilogue` (and any widened cooperative grid) while slices
    // `1..epilogue_slices` own `horizontal_epilogue_inputs`.
    let mut ordered = Vec::with_capacity(batch.len());
    let mut epi_slices = 0u32;
    for &idx in batch {
        if dispatches[idx].matmul_epilogue.is_some() {
            ordered.push(idx);
            epi_slices += 1;
        }
    }
    for &idx in batch {
        if dispatches[idx].matmul_epilogue.is_none() {
            ordered.push(idx);
        }
    }
    let mut merged = dispatches[ordered[0]].clone();
    let n = ordered.len() as u32;
    merged.horizontal_batch = n;
    merged.horizontal_epilogue_slices = epi_slices;
    merged.workgroups[2] = n;
    merged.input_buffers = vec![merged.input_buffers[0]];
    merged.extra_outputs.clear();
    merged.horizontal_epilogue_inputs.clear();
    for (k, &idx) in ordered.iter().enumerate() {
        let d = &dispatches[idx];
        merged.requires_full_precision |= d.requires_full_precision;
        merged.is_derivative |= d.is_derivative;
        merged.input_buffers.push(d.input_buffers[1]);
        if k == 0 {
            merged.output_buffer = d.output_buffer;
        } else {
            merged.extra_outputs.push(d.output_buffer);
            if let Some(ref epi) = d.matmul_epilogue {
                merged
                    .horizontal_epilogue_inputs
                    .extend(epi.inputs.iter().map(|inp| inp.buf));
            }
        }
    }
    merged.label = format!("{}x{}", merged.label, n);
    merged
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// A single GPU dispatch in the execution plan.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dispatch {
    pub shader: ShaderEntry,
    pub workgroups: [u32; 3],
    /// Buffer bindings: maps the node IDs for inputs/outputs to buffer slots.
    pub input_buffers: Vec<BufferRef>,
    pub output_buffer: BufferRef,
    /// Extra output buffers (e.g. LSE + scores for attention forward).
    pub extra_outputs: Vec<BufferRef>,
    /// Extra params to upload as a uniform buffer.
    pub params: Vec<u32>,
    /// Exactly one implementation of the shader's binding contract.
    #[serde(default)]
    pub kernel: Kernel,
    /// The matrix implementation was fixed by extraction. Later kernel
    /// probes must not replace it.
    #[serde(default)]
    pub schedule_locked: bool,
    /// Number of same-A sibling matmuls packed into this dispatch (D1).
    /// 0/1 = not packed. Extra B operands follow A in `input_buffers`;
    /// extra C outputs are `extra_outputs`. `workgroups[2]` is the pack
    /// count when this is ≥ 2 (only applied when the original Z was 1).
    #[serde(default)]
    pub horizontal_batch: u32,
    /// Explicitly forbid optional reduced-input arithmetic. Native F32
    /// cooperative kernels remain eligible; automatic derivative protection
    /// is tracked separately by `is_derivative`.
    #[serde(default)]
    pub requires_full_precision: bool,
    /// Automatic derivative guard, independent of an explicit precision pin.
    #[serde(default)]
    pub is_derivative: bool,
    /// Scalar flash attention may store forward Q/K and backward Q/K/V tiles
    /// as f16. Forward V stays f32. Derivative dispatches stay false until measured
    /// search or [`crate::CoopPolicy::AllowF16`] sets them. Runtime policy and
    /// explicit pins clear the bit. dO is never stored as f16.
    #[serde(default)]
    pub attention_f16_tiles: bool,
    /// Prevent this dispatch from being absorbed into a producer or consumer.
    /// Used for explicit memory-placement boundaries such as [`Op::Materialize`].
    #[serde(default)]
    pub fusion_barrier: bool,
    /// Per-dispatch contraction fusion override from measured extraction.
    #[serde(
        default,
        skip_serializing_if = "crate::graph::ContractionFusion::is_default"
    )]
    pub contraction_fusion: crate::graph::ContractionFusion,
    /// Reads only parameters and writes a buffer that nothing else writes, so
    /// its result holds until a parameter changes. Sessions without
    /// gradients skip it on later steps; its output is never aliased.
    #[serde(default)]
    pub parameter_invariant: bool,
    /// Fused elementwise epilogue (PointwiseDAG) applied in the matmul
    /// store loop. `None` = no epilogue (default). When present, saves
    /// one dispatch + barrier per fused op.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matmul_epilogue: Option<MatMulEpilogue>,
    /// Per-slice epilogue input buffers for horizontal batches (`slices 1..epilogue_slices`),
    /// flattened in slice-major order matching `matmul_epilogue.inputs`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub horizontal_epilogue_inputs: Vec<BufferRef>,
    /// Number of leading horizontal slices (`0..horizontal_epilogue_slices`) that
    /// apply `matmul_epilogue` when `horizontal_batch >= 2`. `0` defaults to all
    /// `horizontal_batch` slices when `matmul_epilogue.is_some()` (and `0` when
    /// `None`). Trailing slices `horizontal_epilogue_slices..horizontal_batch`
    /// store the bare matmul result directly.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub horizontal_epilogue_slices: u32,
    /// RmsNorm folded into this GEMV's A operand. See [`GemvRmsNorm`].
    #[serde(default)]
    pub gemv_rmsnorm: Option<GemvRmsNorm>,
    /// Multiplicative prologue applied during matmul A-tile staging.
    /// When present, the coop matmul fills `$A_TRANSFORM` and
    /// `$PROLOGUE_DECL` template variables from the prologue's factors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matmul_prologue: Option<MatMulPrologue>,
    /// Human-readable label for profiling (e.g. `"MatMul[50,720,960]"`).
    #[serde(default)]
    pub label: String,
    /// Graph node ids this dispatch implements. One entry normally; several
    /// after dispatch-level fusion absorbs a neighbor. Provenance only —
    /// execution never reads it, but labels, plan dumps, profiler rows, and
    /// `Session::read_node` do.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub origin: Vec<NodeId>,
    /// Storage format of the B (weight) input buffer.
    #[serde(default)]
    pub weight_format: WeightFormat,
    /// Reduced storage boundaries in generated scalar kernels. Expressions
    /// remain F32; automatic stores follow the readers' chosen matrix types.
    #[serde(default)]
    pub pointwise_storage: crate::schedule::PointwiseStorage,
    /// Phased strided convolution input gradient reads pre-transposed weights
    /// `Wt[(ci, ky, kx), co]` produced by an explicit preceding `Transpose`.
    #[serde(default)]
    pub conv_transposed_weights: bool,
    /// Reversible store-slot fusion rollback stack recorded by `fuse_epilogues`
    /// and resolved (then cleared) by `select_target_variants`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) unfused_epilogue: Vec<UnfusedEpilogueStage>,
    /// Reversible load-slot fusion rollback stack recorded by `fuse_prologues`
    /// and resolved (then cleared) by `select_target_variants`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) unfused_prologue: Vec<UnfusedPrologueStage>,
}

/// One reversible store-slot fusion stage recorded by `fuse_epilogues`.
///
/// Popping from the back peels off the outermost fused stage (for example, a
/// `NeighbourStage::RoPE` or output scatter) while keeping inner fused
/// pointwise ops, or restores the completely unfused contraction when every
/// stage is popped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct UnfusedEpilogueStage {
    pub prev_epilogue: Option<MatMulEpilogue>,
    pub orig_output_buffer: BufferRef,
    pub orig_requires_full_precision: bool,
    pub orig_is_derivative: bool,
    pub displaced: Dispatch,
}

/// One reversible load-slot fusion stage recorded by `fuse_prologues`.
///
/// Popping from the back peels off the outermost fused load stage (gather or
/// pointwise prologue) and restores the displaced producer dispatch ahead of
/// the contraction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct UnfusedPrologueStage {
    pub prev_prologue: Option<MatMulPrologue>,
    pub orig_input_a: BufferRef,
    pub orig_requires_full_precision: bool,
    pub orig_is_derivative: bool,
    pub displaced: Dispatch,
    /// The graph asked for this stage
    /// ([`crate::graph::ContractionFusion::fuse_pointwise_prologue`]), so
    /// kernel selection keeps it where the kernel can run it and leaves the
    /// comparison with the materialized form to whoever asked.
    #[serde(default)]
    pub requested: bool,
}

/// Mutually exclusive implementations. Bindings and launch geometry live on
/// the dispatch; shader-specific configuration lives only in its variant.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kernel {
    #[default]
    Default,
    SmallTile,
    ScalarMatmul(crate::codegen::ScalarMatmulShape),
    SplitMatmul {
        shape: crate::codegen::ScalarMatmulShape,
        splits: u32,
    },
    SpecializedConv {
        k_tile: u32,
        #[serde(default)]
        interleave_columns: bool,
    },
    Cooperative,
    /// A forward convolution computed directly from registers, with its
    /// geometry baked in: no workgroup memory and no im2col tile. Faster than
    /// the shared-memory tiles where cooperative matrices are absent; the
    /// convolution family's `Register` path chooses it.
    RegisterConv(crate::kernels::conv::RegisterBlock),
    /// A plain or batch-major f32 product computed directly from registers,
    /// dimensions baked in. The matmul family's `Register` path chooses it.
    RegisterMatmul(crate::kernels::matmul::RegisterTile),
    /// Checked partial tiles with explicit operand, multiplication and output
    /// types, and F32 accumulation. Multiple K partitions write F32 partials
    /// for a following SumRows; a reduced output type is only legal after
    /// that reduction.
    CooperativeTyped {
        types: crate::codegen::MatrixTypes,
        splits: u32,
        /// Compile dimensions into the shader; tuning retains a generic alternative.
        #[serde(default)]
        specialize: bool,
    },
    /// Aligned workgroup tiles with F16 or BF16 operands and F32 accumulation.
    CooperativeWorkgroup {
        shape: crate::codegen::WorkgroupMatmulShape,
        /// Explicit arithmetic, or the session's permitted F32-as-F16 path.
        /// Keeping this distinction lets a cached automatic choice fall back
        /// under a different precision policy without changing typed graphs.
        types: Option<crate::codegen::MatrixTypes>,
        splits: u32,
    },
    /// Four subgroup tiles sharing aligned native-f32 operands. More than
    /// one K partition requires a following SumRows dispatch.
    CooperativeTiled {
        shape: crate::codegen::CooperativeMatmulShape,
        splits: u32,
    },
    Gemv {
        shape: crate::codegen::GemvShape,
        /// Precision policy, never enabled by measurement.
        integer_dot: bool,
    },
    Pointwise(PointwiseDAG),
    Reduction(ReductionKernel),
    AttentionBackward {
        ept_cap: u32,
    },
    /// F32 transform arithmetic, narrowed only when writing private scratch.
    WinogradTransform(crate::DType),
    /// Aligned native half operands with F32 accumulation and output.
    WinogradMatmul {
        storage: crate::DType,
        tile: [u32; 2],
    },
    /// Register-blocked implementation of the attention operation in the shader entry.
    BlockAttention,
}

impl Dispatch {
    /// Guard used by ordinary construction and storage/fusion passes.
    pub fn full_precision(&self) -> bool {
        self.requires_full_precision || self.is_derivative
    }

    /// Decode the dense matrix product this dispatch computes, if its shader
    /// entry is one of the six dense matmul forms (`MatMul*` / `FusedMatMul*Add`).
    pub(crate) fn product(&self) -> Option<crate::kernels::matmul::Product> {
        crate::kernels::matmul::Product::of(self)
    }

    /// Logical `(m, n, k)` dimensions, accounting for shader parameter order.
    pub fn mnk(&self) -> Option<(u32, u32, u32)> {
        if let Some(product) = self.product() {
            return Some((product.m, product.n, product.k));
        }
        let p = &self.params;
        let (a, b, c) = (p.first().copied()?, p.get(1).copied()?, p.get(2).copied()?);
        match self.shader {
            ShaderEntry::MatMulGemv | ShaderEntry::MatMulGemvAdd => Some((a, c, b)),
            ShaderEntry::MatMulGemvBT
            | ShaderEntry::MatMulGemvBTAdd
            | ShaderEntry::BlockMatMul
            | ShaderEntry::BlockMatMulAT
            | ShaderEntry::BlockMatMulBT
            | ShaderEntry::BatchMatMul
            | ShaderEntry::BatchMatMulAT
            | ShaderEntry::BatchMatMulBT => Some((a, b, c)),
            _ => None,
        }
    }

    /// Number of leading horizontal slices (`0..result`) that apply
    /// `matmul_epilogue`. Returns `0` when `matmul_epilogue` is `None`;
    /// otherwise defaults to `horizontal_batch.max(1)` when
    /// `horizontal_epilogue_slices == 0`.
    pub fn effective_horizontal_epilogue_slices(&self) -> u32 {
        if self.matmul_epilogue.is_none() {
            0
        } else if self.horizontal_epilogue_slices == 0 {
            self.horizontal_batch.max(1)
        } else {
            self.horizontal_epilogue_slices
        }
    }

    /// Every buffer this dispatch reads, including auxiliary load-slot,
    /// store-slot, scatter-index, and folded-RmsNorm bindings.
    pub(crate) fn read_buffers(&self) -> impl Iterator<Item = BufferRef> + '_ {
        self.input_buffers
            .iter()
            .copied()
            .chain(
                self.matmul_epilogue
                    .iter()
                    .flat_map(|epi| epi.inputs.iter().map(|inp| inp.buf)),
            )
            .chain(self.horizontal_epilogue_inputs.iter().copied())
            .chain(
                self.matmul_epilogue
                    .iter()
                    .filter_map(StoreSlot::neighbour_pos_buf),
            )
            .chain(
                self.matmul_epilogue
                    .iter()
                    .filter_map(StoreSlot::scatter_pos_buf),
            )
            // A partial row write into a persistent KV cache preserves all
            // other rows, so it logically depends on the cache's prior state
            // (matching standalone `CacheWrite` which lists the cache as an
            // input). Reporting `output_buffer` here keeps consecutive cache
            // writes ordered across barrier groups.
            .chain(self.writes_cache_row().then_some(self.output_buffer))
            .chain(
                self.matmul_prologue
                    .iter()
                    .flat_map(|pro| pro.inputs.iter().map(|inp| inp.buf)),
            )
            .chain(
                self.matmul_prologue
                    .iter()
                    .filter_map(LoadSlot::gather_indices_buf),
            )
            .chain(self.gemv_rmsnorm.iter().map(|rn| rn.weight))
    }

    /// True when this dispatch writes a single row into a persistent KV cache
    /// via a fused `CacheWriteRow` scatter map.
    pub(crate) fn writes_cache_row(&self) -> bool {
        self.matmul_epilogue.as_ref().is_some_and(|epi| {
            epi.scatter
                .as_ref()
                .is_some_and(|s| s.cache_write_rows().is_some())
        })
    }

    /// Every buffer this dispatch writes.
    pub(crate) fn write_buffers(&self) -> impl Iterator<Item = BufferRef> + '_ {
        std::iter::once(self.output_buffer).chain(self.extra_outputs.iter().copied())
    }

    pub fn use_coop(&self) -> bool {
        matches!(
            self.kernel,
            Kernel::Cooperative
                | Kernel::WinogradMatmul { .. }
                | Kernel::CooperativeTyped { .. }
                | Kernel::CooperativeTiled { .. }
                | Kernel::CooperativeWorkgroup { .. }
        )
    }

    pub fn use_small_tiles(&self) -> bool {
        matches!(
            self.kernel,
            Kernel::SmallTile
                | Kernel::ScalarMatmul(crate::codegen::ScalarMatmulShape { tile_size: 32, .. })
        )
    }

    pub fn scalar_matmul(&self) -> Option<crate::codegen::ScalarMatmulShape> {
        match self.kernel {
            Kernel::ScalarMatmul(shape) => Some(shape),
            _ => None,
        }
    }

    pub fn conv_k_tile(&self) -> Option<u32> {
        match self.kernel {
            Kernel::SpecializedConv { k_tile, .. } => Some(k_tile),
            _ => None,
        }
    }

    pub fn conv_interleave_columns(&self) -> bool {
        matches!(
            self.kernel,
            Kernel::SpecializedConv {
                interleave_columns: true,
                ..
            }
        )
    }

    pub fn gemv_shape(&self) -> Option<crate::codegen::GemvShape> {
        match self.kernel {
            Kernel::Gemv { shape, .. } => Some(shape),
            _ => None,
        }
    }

    pub fn gemv_int_dot(&self) -> bool {
        matches!(
            self.kernel,
            Kernel::Gemv {
                integer_dot: true,
                ..
            }
        )
    }

    pub fn pointwise(&self) -> Option<&PointwiseDAG> {
        match self.kernel {
            Kernel::Pointwise(ref dag) => Some(dag),
            _ => None,
        }
    }

    pub fn reduction(&self) -> Option<&ReductionKernel> {
        match self.kernel {
            Kernel::Reduction(ref kernel) => Some(kernel),
            _ => None,
        }
    }

    pub fn reduction_mut(&mut self) -> Option<&mut ReductionKernel> {
        match self.kernel {
            Kernel::Reduction(ref mut kernel) => Some(kernel),
            _ => None,
        }
    }
}

/// Reference to a GPU buffer in the execution plan.
#[derive(Clone, Debug, Default, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BufferRef(pub u32);

/// The complete execution plan: a static sequence of dispatches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    /// Buffer sizes in bytes, indexed by BufferRef.
    /// Physical byte size for each logical buffer. Target lowering may grow
    /// individual entries to satisfy cooperative tile-store alignment; see
    /// [`Self::logical_buffers`] and [`Self::logical_buffer_bytes`].
    pub buffers: Vec<usize>,
    /// Unpadded logical byte sizes captured before target lowering pads any
    /// entry in [`Self::buffers`]. Empty when no buffer was padded.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logical_buffers: Vec<usize>,
    /// Which buffers hold parameters (need initialization).
    pub param_buffers: Vec<(String, BufferRef)>,
    /// Logical parameter types, unaffected by runtime allocation padding.
    #[serde(default)]
    pub param_types: HashMap<BufferRef, crate::graph::TensorType>,
    /// Which buffers hold inputs (filled each step).
    pub input_buffers: Vec<(String, BufferRef)>,
    /// Logical input types, unaffected by cooperative tile padding.
    #[serde(default)]
    pub input_types: HashMap<BufferRef, crate::graph::TensorType>,
    /// Constant buffers with their initial data (uploaded once at session creation).
    pub constant_buffers: Vec<(BufferRef, Vec<f32>)>,
    /// Uniform F32 constants (`Op::Fill`): initialized in place on upload without
    /// storing a dense `Vec<f32>` in the graph, plan, or RON cache.
    #[serde(default)]
    pub uniform_constants: Vec<(BufferRef, f32)>,
    /// The dispatch sequence. For a training graph, this includes
    /// forward, backward, and parameter update dispatches.
    pub dispatches: Vec<Dispatch>,
    /// Barrier groups: each range of dispatch indices shares one compute
    /// pass, and pass boundaries emit the barriers that order them.
    ///
    /// Filled by [`schedule_dispatches`] rather than by `compile`, because
    /// the two steps are not separable — horizontal fusion changes how many
    /// dispatches there are, so the groups can only be computed once the
    /// fusion has run. `runtime` records these; `memplan` uses them to find
    /// each buffer's live range. Defaults to one group per dispatch so a
    /// deserialized or hand-built plan is still recordable.
    #[serde(default)]
    pub groups: Vec<std::ops::Range<usize>>,
    /// Index of the loss buffer (first graph output, for reading back).
    pub loss_buffer: Option<BufferRef>,
    /// All graph output buffers (for reading back multiple outputs).
    pub output_buffers: Vec<BufferRef>,
    /// Parameter buffer → gradient buffer mapping (for SGD). A compiled
    /// plan writes each gradient buffer on every step and gives it no other
    /// role, so the update may scale it in place.
    pub param_grad_pairs: Vec<(BufferRef, BufferRef)>,
    /// LSE buffers allocated for MultiHeadAttn forward nodes: (node_id, buffer).
    pub lse_buffers: Vec<(NodeId, BufferRef)>,
    /// Derived parameters: buffer computed from source parameters.
    /// Created by the optimizer when fusing e.g. gate+up projections or Winograd weight transforms.
    /// Format: (derived_buf, [(source_name, num_elements), ...], transform)
    #[allow(clippy::type_complexity)] //TODO
    pub derived_params: Vec<(
        BufferRef,
        Vec<(String, usize)>,
        crate::graph::ParamTransform,
    )>,
    /// Quantized weight buffers: format + matrix dimensions (rows, cols).
    #[serde(default)]
    pub weight_buffers: HashMap<BufferRef, (WeightFormat, usize, usize)>,
    /// Node id → buffer holding that node's value, for every graph node.
    /// Debug/introspection only (`Session::read_node`); aliasing may reuse
    /// the physical allocation once the value's live range ends unless the
    /// session pins it (debug mode).
    #[serde(default)]
    pub node_buffers: Vec<(NodeId, BufferRef)>,
    /// Names attached via `Graph::named`, for name-based lookup in sessions,
    /// dumps, and profiler rows.
    #[serde(default)]
    pub node_names: Vec<(NodeId, String)>,
    /// The tuning knobs this plan was compiled with. Dispatch geometry
    /// depends on them, and pipeline creation must generate WGSL with the
    /// same values — they travel with the plan, not as ambient globals.
    #[serde(default)]
    pub knobs: TuningKnobs,
    /// When `true` (`CompileOptions::fuse_dispatches == false`), lowering
    /// also skips late norm/GEMV prologue fusion so unfused plans remain an
    /// honest unfused reference on every target (including non-coop GPUs).
    #[serde(default)]
    pub(crate) skip_late_fusion: bool,
}

impl ExecutionPlan {
    /// Unpadded logical byte size of `buffer`, unaffected by target cooperative
    /// tile padding.
    pub fn logical_buffer_bytes(&self, buffer: BufferRef) -> usize {
        let idx = buffer.0 as usize;
        self.logical_buffers
            .get(idx)
            .copied()
            .unwrap_or(self.buffers[idx])
    }

    /// Sum of unpadded logical byte sizes across all plan buffers.
    pub fn total_logical_buffer_bytes(&self) -> usize {
        (0..self.buffers.len())
            .map(|i| self.logical_buffer_bytes(BufferRef(i as u32)))
            .sum()
    }

    /// Update both physical capacity and logical byte size of `buffer` (for
    /// non-padding resizes such as storage narrowing or split-K partial sizing).
    pub(crate) fn set_buffer_bytes(&mut self, buffer: BufferRef, bytes: usize) {
        let idx = buffer.0 as usize;
        self.buffers[idx] = bytes;
        if let Some(logical) = self.logical_buffers.get_mut(idx) {
            *logical = bytes;
        }
    }

    /// The dispatches the plan runs, independent of their order and buffer
    /// numbering: each one's shader, kernel, parameters, grid, operand
    /// counts and fused prologue, epilogue, norm, weight format and
    /// precision policy, sorted, then the buffer sizes. Equal inventories
    /// launch the same kernels on the same shapes. They do not show that the
    /// kernels read the same values, which [`Self::dataflow_digest`] does,
    /// and neither measures scheduling, memory traffic or device time.
    pub fn dispatch_inventory(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .dispatches
            .iter()
            .map(|d| {
                format!(
                    "{:?} {:?} {:?} {:?} in={} extra={} epilogue={:?} prologue={:?} norm={:?} weights={:?} batch={:?} precision={:?}",
                    d.shader,
                    d.kernel,
                    d.params,
                    d.workgroups,
                    d.input_buffers.len(),
                    d.extra_outputs.len(),
                    d.matmul_epilogue.as_ref().map(StoreSlot::key),
                    d.matmul_prologue.as_ref().map(LoadSlot::key),
                    d.gemv_rmsnorm.as_ref().map(|n| n.eps_bits),
                    d.weight_format,
                    (d.horizontal_batch, d.effective_horizontal_epilogue_slices()),
                    (d.requires_full_precision, d.is_derivative),
                )
            })
            .collect();
        out.sort();
        let mut buffers = self.buffers.clone();
        buffers.sort_unstable();
        out.push(format!("buffers {buffers:?}"));
        out
    }

    /// A digest of what the plan computes. Each value written is hashed
    /// from everything its dispatch computes it with: shader, kernel,
    /// parameters, grid, fused prologue, epilogue and norm, weight format
    /// and precision policy, and the digests of the values it reads,
    /// including those the fused metadata reads. Leaves are parameters and
    /// inputs by name, derived parameters by source, and constants by
    /// content. The digest covers every value written and the outputs, so
    /// it is independent of dispatch order and buffer numbering but changes
    /// when any dispatch computes differently or reads another value.
    pub fn dataflow_digest(&self) -> u64 {
        use crate::graph::key::structural_key;
        use std::hash::{Hash, Hasher};
        fn hash(value: impl Hash) -> u64 {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            value.hash(&mut h);
            h.finish()
        }
        fn hash_constant_bits(len: usize, bits: impl IntoIterator<Item = u32>) -> u64 {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            "constant".hash(&mut h);
            len.hash(&mut h);
            for b in bits {
                b.hash(&mut h);
            }
            h.finish()
        }
        let mut current: HashMap<BufferRef, u64> = HashMap::new();
        for &(ref name, buf) in self.param_buffers.iter().chain(&self.input_buffers) {
            current.insert(buf, hash(("leaf", name)));
        }
        for &(buf, ref data) in &self.constant_buffers {
            current.insert(
                buf,
                hash_constant_bits(data.len(), data.iter().map(|v| v.to_bits())),
            );
        }
        for &(buf, value) in &self.uniform_constants {
            let elems = self.logical_buffer_bytes(buf) / 4;
            current.insert(
                buf,
                hash_constant_bits(elems, std::iter::repeat_n(value.to_bits(), elems)),
            );
        }
        for &(buf, ref sources, ref transform) in &self.derived_params {
            current.insert(buf, hash(("derived", sources, structural_key(transform))));
        }
        let unwritten = hash("unwritten");
        let mut written = Vec::with_capacity(self.dispatches.len());
        for d in &self.dispatches {
            let value = |b: &BufferRef| current.get(b).copied().unwrap_or(unwritten);
            let reads: Vec<u64> = d.input_buffers.iter().map(value).collect();
            let epilogue = d.matmul_epilogue.as_ref().map(|e| {
                let inputs: Vec<_> = e
                    .inputs
                    .iter()
                    .map(|inp| (value(&inp.buf), inp.map.canonical_key()))
                    .collect();
                let neighbour = e
                    .neighbour
                    .as_ref()
                    .map(|n| (n.key(), n.pos_buf().map(|b| value(&b))));
                let scatter = e
                    .scatter
                    .as_ref()
                    .map(|s| (s.canonical_key(), s.indirect_buf().map(value)));
                let paired = e
                    .paired
                    .as_ref()
                    .map(|p| (structural_key(&p.dag), p.offset));
                (structural_key(&e.dag), inputs, neighbour, scatter, paired)
            });
            let prologue = d.matmul_prologue.as_ref().map(|p| {
                let inputs: Vec<_> = p
                    .inputs
                    .iter()
                    .map(|inp| (value(&inp.buf), inp.map.canonical_key()))
                    .collect();
                let dag = p.dag.as_ref().map(structural_key);
                let gather = p
                    .gather
                    .as_ref()
                    .map(|g| (g.key(), g.map.indirect_buf().map(value)));
                (inputs, dag, gather)
            });
            let norm = d
                .gemv_rmsnorm
                .as_ref()
                .map(|n| (value(&n.weight), n.eps_bits));
            let prior_cache = d.writes_cache_row().then(|| value(&d.output_buffer));
            let slice_inputs: Vec<u64> = d.horizontal_epilogue_inputs.iter().map(value).collect();
            let produced = hash((
                (structural_key(&d.shader), structural_key(&d.kernel)),
                (&d.params, d.workgroups, reads),
                (epilogue, prologue, norm, prior_cache),
                structural_key(&d.weight_format),
                (
                    d.horizontal_batch,
                    d.effective_horizontal_epilogue_slices(),
                    slice_inputs,
                    d.requires_full_precision,
                    d.is_derivative,
                ),
            ));
            for (slot, out) in d.write_buffers().enumerate() {
                let value = hash((produced, slot));
                current.insert(out, value);
                written.push(value);
            }
        }
        written.sort_unstable();
        let outputs: Vec<u64> = self
            .output_buffers
            .iter()
            .map(|b| current.get(b).copied().unwrap_or(unwritten))
            .collect();
        hash((written, outputs))
    }

    fn node_buffer(&self, node_id: NodeId) -> BufferRef {
        let &(mapped_id, buffer) = self
            .node_buffers
            .get(node_id as usize)
            .expect("compiled plan is missing a graph node buffer");
        assert_eq!(
            mapped_id, node_id,
            "compiled node buffers are not ID-sorted"
        );
        buffer
    }

    fn attach_borrowed_constant_buffers(&mut self, graph: &Graph) {
        for node in graph.nodes() {
            match node.op {
                Op::Constant { ref data } => {
                    let buffer = self.node_buffer(node.id);
                    self.constant_buffers
                        .push((buffer, constant_words(data.clone(), node.ty.dtype)));
                }
                Op::Fill { value } => {
                    let buffer = self.node_buffer(node.id);
                    self.uniform_constants.push((buffer, value));
                }
                _ => {}
            }
        }
    }

    fn attach_owned_constant_buffers(&mut self, graph: &mut Graph) {
        for node in graph.nodes_mut() {
            let node_id = node.id;
            let dtype = node.ty.dtype;
            match node.op {
                Op::Constant { ref mut data } => {
                    let buffer = self.node_buffer(node_id);
                    self.constant_buffers
                        .push((buffer, constant_words(std::mem::take(data), dtype)));
                }
                Op::Fill { value } => {
                    let buffer = self.node_buffer(node_id);
                    self.uniform_constants.push((buffer, value));
                }
                _ => {}
            }
        }
    }

    /// Buffers whose contents are observed outside the dispatch that writes
    /// them: graph outputs, the loss, parameters and their gradients,
    /// derived parameters, inputs, constants, attention LSE side outputs,
    /// every dispatch's extra outputs, and the output of a dispatch that
    /// reads a buffer ahead of a write replacing it. A fusion pass may elide
    /// the write of an intermediate only when it is not one of these.
    pub(crate) fn externally_visible_buffers(&self) -> std::collections::HashSet<BufferRef> {
        let mut visible: std::collections::HashSet<BufferRef> =
            self.output_buffers.iter().copied().collect();
        visible.extend(self.loss_buffer);
        visible.extend(self.param_buffers.iter().map(|entry| entry.1));
        visible.extend(
            self.param_grad_pairs
                .iter()
                .flat_map(|&(param, grad)| [param, grad]),
        );
        visible.extend(self.derived_params.iter().map(|entry| entry.0));
        visible.extend(self.input_buffers.iter().map(|entry| entry.1));
        visible.extend(self.constant_buffers.iter().map(|entry| entry.0));
        visible.extend(self.uniform_constants.iter().map(|entry| entry.0));
        visible.extend(self.lse_buffers.iter().map(|entry| entry.1));
        for dispatch in &self.dispatches {
            visible.extend(dispatch.extra_outputs.iter().copied());
        }
        // A dispatch that reads a buffer before a later one replaces it (a
        // cache ahead of its in-place write) has to keep its place. Folded
        // into a consumer beyond the write, it would read the new contents.
        let mut read = vec![false; self.buffers.len()];
        let mut replaced = Vec::new();
        for (index, dispatch) in self.dispatches.iter().enumerate() {
            replaced.extend(
                dispatch
                    .write_buffers()
                    .filter(|buffer| read.get(buffer.0 as usize) == Some(&true))
                    .map(|buffer| (buffer, index)),
            );
            for buffer in dispatch.read_buffers() {
                if let Some(seen) = read.get_mut(buffer.0 as usize) {
                    *seen = true;
                }
            }
        }
        for (buffer, write) in replaced {
            visible.extend(
                self.dispatches[..write]
                    .iter()
                    .filter(|dispatch| dispatch.read_buffers().any(|b| b == buffer))
                    .map(|dispatch| dispatch.output_buffer),
            );
        }
        visible
    }

    fn finish(mut self, options: &CompileOptions) -> Self {
        own_gradients(&mut self);
        self.debug_validate("own_gradients");
        // Only record `skip_late_fusion` when `fuse_dispatches == false` AND a
        // late norm-fusion candidate actually exists in this plan, so plans
        // without norms deduplicate identically in measured search.
        self.skip_late_fusion = !options.fuse_dispatches
            && self.dispatches.iter().any(|d| {
                is_plain_rmsnorm(d)
                    || matches!(
                        d.shader,
                        ShaderEntry::LayerNorm
                            | ShaderEntry::GroupNorm
                            | ShaderEntry::GroupNormSilu
                            | ShaderEntry::GroupNormApply
                    )
            });
        if options.fuse_dispatches {
            fold_uniform_constants(&mut self);
            self.debug_validate("fold_uniform_constants");
            fuse_pointwise_chains(&mut self);
            self.debug_validate("fuse_pointwise_chains");
            fuse_winograd_add(&mut self);
            self.debug_validate("fuse_winograd_add");
            fuse_epilogues(&mut self);
            self.debug_validate("fuse_epilogues");
            fuse_prologues(&mut self);
            self.debug_validate("fuse_prologues");
            // Clear compile-time fusion-policy flags that have already taken
            // effect (or had no effect) so structurally identical plans
            // deduplicate in measured search. Retain the prologue flags only
            // where late `fuse_rmsnorm_prologues` can still act on them.
            let norm_outputs: HashSet<BufferRef> = self
                .dispatches
                .iter()
                .filter(|d| {
                    is_plain_rmsnorm(d)
                        || matches!(
                            d.shader,
                            ShaderEntry::LayerNorm
                                | ShaderEntry::GroupNorm
                                | ShaderEntry::GroupNormSilu
                                | ShaderEntry::GroupNormApply
                        )
                })
                .map(|d| d.output_buffer)
                .collect();
            for d in &mut self.dispatches {
                d.contraction_fusion.unfuse_epilogue = false;
                let reads_late_norm = d.matmul_prologue.is_none()
                    && d.input_buffers
                        .first()
                        .is_some_and(|b| norm_outputs.contains(b));
                if !reads_late_norm {
                    d.contraction_fusion.fuse_pointwise_prologue = false;
                    d.contraction_fusion.unfuse_prologue = false;
                }
            }
            fuse_reduction_chains(&mut self);
            self.debug_validate("fuse_reduction_chains");
            fuse_row_scaled_scatters(&mut self);
            self.debug_validate("fuse_row_scaled_scatters");
            bf16::fuse_boundaries(&mut self);
            self.debug_validate("bf16::fuse_boundaries");
        }
        // RmsNorm+MatMul prologue fusion is applied later in the runtime,
        // after per-dispatch coop selection — the prologue path currently
        // only has a coop-matmul implementation. See Session::with_context.

        self.split_low_occupancy_conv_weights(options.conv_weight_splits);
        self.debug_validate("finish");

        self
    }
}

/// Compile a differentiated graph into an ExecutionPlan.
/// Topological sort of graph nodes (Kahn's algorithm).
/// Returns node IDs in dependency order: producers before consumers, and
/// the first node of each `before` pair ahead of the second.
fn topological_order(graph: &Graph, before: &[(NodeId, NodeId)]) -> Vec<NodeId> {
    let n = graph.nodes().len();
    let mut in_degree = vec![0u32; n];
    // Consumer edges with multiplicity: a node listing the same input
    // twice (Mul(x, x), grad-sum Add(g, g)) contributes two edges and
    // needs two decrements to activate.
    let mut consumers: Vec<Vec<NodeId>> = vec![Vec::new(); n];
    for node in graph.nodes() {
        in_degree[node.id as usize] = node.inputs.len() as u32;
        for &input in &node.inputs {
            consumers[input as usize].push(node.id);
        }
    }
    for &(first, second) in before {
        in_degree[second as usize] += 1;
        consumers[first as usize].push(second);
    }

    let mut queue: std::collections::VecDeque<NodeId> = std::collections::VecDeque::new();
    for node in graph.nodes() {
        if in_degree[node.id as usize] == 0 {
            queue.push_back(node.id);
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(id) = queue.pop_front() {
        order.push(id);
        for &c in &consumers[id as usize] {
            in_degree[c as usize] -= 1;
            if in_degree[c as usize] == 0 {
                queue.push_back(c);
            }
        }
    }

    // Any unvisited nodes (cycles or disconnected) — append in ID order
    if order.len() < n {
        let mut visited = vec![false; n];
        for &id in &order {
            visited[id as usize] = true;
        }
        // The graph alone has no cycle, so a stuck pair closes one: some
        // node that must precede the second also depends on it.
        if let Some(&(_, write)) = before.iter().find(|pair| !visited[pair.1 as usize]) {
            panic!(
                "cache write %{write} cannot follow every reader of the value it replaces, \
                 because one of them also depends on the updated cache; read the old \
                 value through `Graph::materialize`",
            );
        }
        for node in graph.nodes() {
            if !visited[node.id as usize] {
                order.push(node.id);
            }
        }
    }

    order
}

/// The words a constant uploads: its values, or for `U32` constants (held
/// as exact values in the graph) their integer bits.
fn constant_words(data: Vec<f32>, dtype: crate::graph::DType) -> Vec<f32> {
    match dtype {
        crate::graph::DType::U32 => data.into_iter().map(|v| f32::from_bits(v as u32)).collect(),
        _ => data,
    }
}

pub fn compile(graph: &Graph) -> ExecutionPlan {
    compile_with(graph, &CompileOptions::default())
}

pub fn compile_with(graph: &Graph, options: &CompileOptions) -> ExecutionPlan {
    // No coop capability — callers that know the target hardware go
    // through the capabilities-taking paths below.
    compile_with_caps(graph, options, crate::codegen::CoopCaps::default(), 0)
}

/// Compile for a concrete cooperative-matrix capability set.
///
/// `build()` uses this path after probing the context it will attach to the
/// session. Keeping the target explicit avoids a process-global "first GPU
/// wins" decision when an application owns multiple adapters.
pub(crate) fn compile_with_caps(
    graph: &Graph,
    options: &CompileOptions,
    coop_caps: crate::codegen::CoopCaps,
    shared_memory_bytes: u32,
) -> ExecutionPlan {
    let allow_reduced_precision_attention_backward = options.flash_backward_coop;
    compile_with_caps_policy(
        graph,
        options,
        coop_caps,
        shared_memory_bytes,
        allow_reduced_precision_attention_backward,
    )
}

/// Compile an owned graph, moving constant payloads into the execution plan.
///
/// A differentiated recurrent graph can contain large generated constants.
/// The ordinary borrowed API must clone those values into the plan; session
/// construction no longer needs the optimized graph afterward and can avoid
/// holding both copies at once.
pub(crate) fn compile_owned_with_caps(
    mut graph: Graph,
    options: &CompileOptions,
    coop_caps: crate::codegen::CoopCaps,
    shared_memory_bytes: u32,
) -> ExecutionPlan {
    let allow_reduced_precision_attention_backward = options.flash_backward_coop;
    let mut plan = Compiler::new_with_options(
        &graph,
        options.clone(),
        coop_caps,
        shared_memory_bytes,
        allow_reduced_precision_attention_backward,
    )
    .into_plan();
    plan.attach_owned_constant_buffers(&mut graph);
    plan.finish(options)
}

fn compile_with_caps_policy(
    graph: &Graph,
    options: &CompileOptions,
    coop_caps: crate::codegen::CoopCaps,
    shared_memory_bytes: u32,
    allow_reduced_precision_attention_backward: bool,
) -> ExecutionPlan {
    let mut plan = Compiler::new_with_options(
        graph,
        options.clone(),
        coop_caps,
        shared_memory_bytes,
        allow_reduced_precision_attention_backward,
    )
    .into_plan();
    plan.attach_borrowed_constant_buffers(graph);
    plan.finish(options)
}

/// Give every trained parameter a gradient buffer that is its update's own.
///
/// Gradient clipping scales a gradient where it is stored, so that buffer
/// must be written again on every step, belong to one parameter, and hold
/// nothing anyone else reads after the step. A gradient that reaches its
/// parameter through additions alone can instead be the constant that seeds
/// the backward pass, or one buffer that several parameters share. Such a
/// gradient is copied into a buffer of its own; every other gradient stays
/// where its backward dispatch wrote it.
fn own_gradients(plan: &mut ExecutionPlan) {
    let written: HashSet<BufferRef> = plan
        .dispatches
        .iter()
        .flat_map(|dispatch| {
            dispatch
                .extra_outputs
                .iter()
                .copied()
                .chain([dispatch.output_buffer])
        })
        .collect();
    let mut taken: HashSet<BufferRef> = plan.output_buffers.iter().copied().collect();
    taken.extend(plan.loss_buffer);
    taken.extend(plan.param_buffers.iter().map(|entry| entry.1));
    taken.extend(plan.derived_params.iter().map(|entry| entry.0));
    taken.extend(plan.input_buffers.iter().map(|entry| entry.1));
    taken.extend(plan.constant_buffers.iter().map(|entry| entry.0));
    taken.extend(plan.uniform_constants.iter().map(|entry| entry.0));
    taken.extend(plan.lse_buffers.iter().map(|entry| entry.1));
    for index in 0..plan.param_grad_pairs.len() {
        let gradient = plan.param_grad_pairs[index].1;
        if written.contains(&gradient) && taken.insert(gradient) {
            continue;
        }
        let bytes = plan.buffers[gradient.0 as usize];
        debug_assert_eq!(bytes % 4, 0, "a parameter gradient is stored as f32");
        let owned = BufferRef(plan.buffers.len() as u32);
        plan.buffers.push(bytes);
        let len = (bytes / 4) as u32;
        plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            workgroups: [len.div_ceil(256), 1, 1],
            input_buffers: vec![gradient],
            output_buffer: owned,
            params: vec![len, 0, 0, 0],
            kernel: Kernel::Pointwise(PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0)],
                output: 0,
            }),
            fusion_barrier: true,
            is_derivative: true,
            label: format!("GradientCopy[{len}x0]"),
            ..Default::default()
        });
        plan.param_grad_pairs[index].1 = owned;
    }
}

/// Fuse the table-gradient chain produced by
/// `sum_inner(embedding(indices, table) * factors)`:
///
/// `BroadcastInner(row_grad) -> Mul(factors) -> ScatterAddAtomic`
///
/// into one row-scaled atomic scatter. For narrow rows the fused shader maps
/// one invocation to a complete source row; wider rows retain the scalar work
/// mapping. The zeroing pass stays unchanged and the two large intermediate
/// buffers disappear.
fn fuse_row_scaled_scatters(plan: &mut ExecutionPlan) {
    use crate::schedule::Pw;
    use std::collections::{HashMap, HashSet};

    let protected: HashSet<BufferRef> = plan.externally_visible_buffers();

    loop {
        let mut producer = HashMap::new();
        let mut reads = HashMap::new();
        for (index, dispatch) in plan.dispatches.iter().enumerate() {
            producer.insert(dispatch.output_buffer, index);
            for buffer in dispatch.read_buffers() {
                *reads.entry(buffer).or_insert(0usize) += 1;
            }
        }

        let mut candidate = None;
        for (scatter_index, scatter) in plan.dispatches.iter().enumerate() {
            if scatter.shader != ShaderEntry::ScatterAddAtomic
                || scatter.params.get(3) != Some(&0)
                || scatter.input_buffers.len() != 3
            {
                continue;
            }
            let indices = scatter.input_buffers[0];
            let product = scatter.input_buffers[1];
            let Some(&mul_index) = producer.get(&product) else {
                continue;
            };
            let mul = &plan.dispatches[mul_index];
            let plain_mul = mul.input_buffers.len() == 2
                && mul.pointwise() == Some(&pointwise(2, [Pw::Mul(0, 1)]));
            if !plain_mul || protected.contains(&product) {
                continue;
            }

            let broadcast_side = mul
                .input_buffers
                .iter()
                .enumerate()
                .find_map(|(side, buffer)| match producer.get(buffer).copied() {
                    Some(index) if plan.dispatches[index].is_inner_broadcast() => {
                        Some((side, index))
                    }
                    _ => None,
                });
            let Some((broadcast_side, broadcast_index)) = broadcast_side else {
                continue;
            };
            let broadcast = &plan.dispatches[broadcast_index];
            let broadcast_output = broadcast.output_buffer;
            let factors = mul.input_buffers[1 - broadcast_side];
            if broadcast.input_buffers.len() != 1
                || protected.contains(&broadcast_output)
                || reads.get(&broadcast_output).copied() != Some(1)
                || reads.get(&product).copied() != Some(2)
            {
                continue;
            }

            let Some((zero_index, _)) = plan.dispatches.iter().enumerate().find(|entry| {
                let dispatch = entry.1;
                dispatch.is_zero_fill()
                    && dispatch.output_buffer == scatter.output_buffer
                    && dispatch.params.first() == scatter.params.first()
            }) else {
                continue;
            };
            if scatter.params.len() < 4 {
                continue;
            }
            let source_len = scatter.params[1].saturating_mul(scatter.params[2]);
            if mul.params != [source_len, 0, 0, 0]
                || broadcast.params != [source_len, scatter.params[2], 1, 0]
                || scatter.workgroups != [source_len.div_ceil(256), 1, 1]
            {
                continue;
            }
            candidate = Some((
                scatter_index,
                zero_index,
                mul_index,
                broadcast_index,
                indices,
                factors,
                broadcast.input_buffers[0],
            ));
            break;
        }

        let Some((
            scatter_index,
            zero_index,
            mul_index,
            broadcast_index,
            indices,
            factors,
            row_scale,
        )) = candidate
        else {
            break;
        };

        let output = plan.dispatches[scatter_index].output_buffer;
        let total = plan.dispatches[scatter_index].params[0];
        let scatter = &mut plan.dispatches[scatter_index];
        scatter.input_buffers = vec![indices, factors, row_scale, output];
        let small_row = scatter.params[2] <= 16;
        scatter.params[3] = if small_row { 2 } else { 1 };
        if small_row {
            scatter.workgroups = [scatter.params[1].div_ceil(256), 1, 1];
        }
        scatter.kernel = Kernel::Default;
        scatter.label = format!("ScatterAddAtomicRowMul[{total}]");
        // The zero entry point does not read `src`, but its shared binding
        // layout still requires a valid buffer. Stop it from retaining the
        // now-eliminated product buffer.
        plan.dispatches[zero_index].input_buffers = vec![factors];

        let mut remove = [mul_index, broadcast_index];
        remove.sort_unstable();
        for index in remove.into_iter().rev() {
            plan.dispatches.remove(index);
        }
    }
}

/// Replace pointwise reads of uniform constant tensors with literals.
///
/// Autodiff seeds ReLU masks with `zeros[n]` and mean gradients with
/// `scale[n]`. Read from memory, each costs a full tensor pass from a pinned
/// host-visible allocation and takes one of the three input slots a fused
/// chain may use. As literals they cost nothing, so more chains fuse.
/// The constants themselves stay in the plan so `read_node` still sees them.
fn fold_uniform_constants(plan: &mut ExecutionPlan) {
    use crate::schedule::Pw;
    use std::collections::HashMap;

    let uniform: HashMap<BufferRef, u32> = plan
        .constant_buffers
        .iter()
        .filter_map(|&(buffer, ref data)| {
            let bits = data.first()?.to_bits();
            data.iter()
                .all(|value| value.to_bits() == bits)
                .then_some((buffer, bits))
        })
        .chain(
            plan.uniform_constants
                .iter()
                .map(|&(buffer, value)| (buffer, value.to_bits())),
        )
        .collect();
    if uniform.is_empty() {
        return;
    }

    for dispatch in &mut plan.dispatches {
        let Some(dag) = dispatch.pointwise() else {
            continue;
        };
        let mut dag = dag.clone();
        let mut inputs = dispatch.input_buffers.clone();
        // Walk backwards so earlier slot indices stay valid. Keep one input:
        // pointwise dispatches bind at least one stream.
        for slot in (0..inputs.len()).rev() {
            if inputs.len() == 1 {
                break;
            }
            let Some(&bits) = uniform.get(&inputs[slot]) else {
                continue;
            };
            let literal = PointwiseDAG {
                n_inputs: 0,
                ops: vec![Pw::Const(bits)],
                output: 0,
            };
            dag = dag.fuse_input(slot as u8, &literal);
            inputs.remove(slot);
        }
        if inputs.len() != dispatch.input_buffers.len() {
            dispatch.shader = ShaderEntry::Generated;
            dispatch.input_buffers = inputs;
            dispatch.kernel = Kernel::Pointwise(dag);
        }
    }
}

/// Post-compile pass: merge sequential single-use pointwise dispatches into
/// a single deeper-DAG dispatch, eliminating the intermediate buffer and
/// the barrier between them.
///
/// Conservative criteria — a producer P is fused into consumer C only when:
///   1. Both `P.pointwise()` and `C.pointwise()` are `Some`.
///   2. P's output buffer is read by exactly one dispatch (C) and appears
///      in no plan-level role (output/loss/param/input/constant/extra).
///   3. C's workgroups match P's (same output length).
///   4. Exactly one of C's input buffers equals P's output buffer (no
///      diamond — the intermediate is consumed in one slot only).
fn fuse_pointwise_chains(plan: &mut ExecutionPlan) {
    use std::collections::{HashMap, HashSet};

    // Buffers we must not eliminate. Anything here is preserved even if it
    // looks single-use from the dispatch list alone.
    let mut protected: HashSet<BufferRef> = plan.externally_visible_buffers();

    // Iterate until no more fusions apply.
    loop {
        // Recompute indices each pass since dispatches shift.
        let n = plan.dispatches.len();

        // Producer: output_buffer -> dispatch index.
        let mut producer: HashMap<BufferRef, usize> = HashMap::new();
        for (i, d) in plan.dispatches.iter().enumerate() {
            producer.insert(d.output_buffer, i);
        }

        // Reader counts.
        let mut reads: HashMap<BufferRef, usize> = HashMap::new();
        for d in &plan.dispatches {
            for b in d.read_buffers() {
                *reads.entry(b).or_default() += 1;
            }
            // extra_outputs are also "referenced"; count them as protected.
            for b in &d.extra_outputs {
                protected.insert(*b);
            }
        }

        let mut fused_any = false;
        for ci in 0..n {
            let c = &plan.dispatches[ci];
            if c.pointwise().is_none() || c.fusion_barrier {
                continue;
            }

            // Find a fusion candidate: exactly one input slot that resolves
            // to a pointwise producer satisfying the criteria.
            let mut candidate: Option<(u8, usize)> = None; // (input_idx, producer_dispatch_idx)
            for (slot_idx, buf) in c.input_buffers.iter().enumerate() {
                if protected.contains(buf) {
                    continue;
                }
                let Some(&pi) = producer.get(buf) else {
                    continue;
                };
                if pi == ci {
                    continue;
                }
                let p = &plan.dispatches[pi];
                if p.pointwise().is_none() || p.fusion_barrier {
                    continue;
                }
                if reads.get(buf).copied().unwrap_or(0) != 1 {
                    continue;
                }
                // Same per-element workload (len).
                if p.workgroups != c.workgroups {
                    continue;
                }
                if p.params.first() != c.params.first() {
                    continue;
                }
                // The consumer must read this buffer in exactly one slot.
                let slot_count = c.input_buffers.iter().filter(|b| *b == buf).count();
                if slot_count != 1 {
                    continue;
                }
                // A broadcast read wants the producer at another element.
                if c.pointwise()
                    .is_some_and(|dag| dag.broadcasts_input(slot_idx as u8))
                {
                    continue;
                }
                // Arity cap: dynamic pointwise binding supports up to
                // `MAX_POINTWISE_INPUTS` streams (matching `PointwiseStorage::bf16_inputs`).
                let new_arity = p.input_buffers.len() + c.input_buffers.len() - 1;
                if new_arity > crate::schedule::MAX_POINTWISE_INPUTS as usize {
                    continue;
                }
                candidate = Some((slot_idx as u8, pi));
                break;
            }

            let Some((input_idx, pi)) = candidate else {
                continue;
            };

            // Perform the fusion.
            let producer_d = plan.dispatches[pi].clone();
            let consumer_d = &mut plan.dispatches[ci];

            let p_dag = producer_d.pointwise().expect("checked above");
            let c_dag = consumer_d.pointwise().expect("checked above").clone();
            let fused_dag = c_dag.fuse_input(input_idx, p_dag);

            // Rebuild consumer input_buffers: producer inputs, then
            // consumer inputs with the fused slot removed, in order.
            let mut new_inputs: Vec<BufferRef> = producer_d.input_buffers.clone();
            for (idx, b) in consumer_d.input_buffers.iter().enumerate() {
                if idx as u8 != input_idx {
                    new_inputs.push(*b);
                }
            }
            consumer_d.input_buffers = new_inputs;
            consumer_d.kernel = Kernel::Pointwise(fused_dag);
            consumer_d.origin.extend(producer_d.origin.iter().copied());
            // Update the sentinel `shader` so legacy lookup paths resolve —
            // actual binding and pipeline layout come from `DynPointwiseData`
            // and the fused `PointwiseDAG` arity (up to `MAX_POINTWISE_INPUTS`).
            consumer_d.shader = ShaderEntry::Generated;

            // Drop the producer dispatch.
            plan.dispatches.remove(pi);
            fused_any = true;
            break;
        }

        if !fused_any {
            break;
        }
    }
}

fn shared_pointwise_consumers_are_foldable(
    plan: &ExecutionPlan,
    buffer: BufferRef,
    producer: &Dispatch,
    read_count: usize,
) -> bool {
    let mut foldable_reads = 0usize;
    for dispatch in &plan.dispatches {
        let occurrences = dispatch
            .input_buffers
            .iter()
            .filter(|&&input| input == buffer)
            .count();
        if occurrences == 0 {
            continue;
        }
        if occurrences > 1 {
            return false;
        }
        let Some(kernel) = dispatch.reduction() else {
            return false;
        };
        if kernel.input_row_repeats.iter().any(|&factor| factor != 1) {
            return false;
        }
        let per_elem = kernel.n_per_elem as usize;
        let input_index = dispatch
            .input_buffers
            .iter()
            .position(|&input| input == buffer)
            .unwrap();
        if kernel.gather_elem.iter().any(|&g| g)
            || kernel.n_per_row != 0
            || input_index >= per_elem
            || producer.params.first().copied()
                != Some(dispatch.params[0].saturating_mul(dispatch.params[1]))
            || per_elem - 1 + producer.input_buffers.len() > 3
        {
            return false;
        }
        foldable_reads += 1;
    }
    foldable_reads == read_count
}

fn shared_embedding_consumers_are_foldable(
    plan: &ExecutionPlan,
    buffer: BufferRef,
    outer: u32,
    inner: u32,
    read_count: usize,
) -> bool {
    let mut foldable_reads = 0usize;
    for dispatch in &plan.dispatches {
        let occurrences = dispatch
            .input_buffers
            .iter()
            .filter(|&&input| input == buffer)
            .count();
        if occurrences == 0 {
            continue;
        }
        if occurrences > 1 {
            return false;
        }
        let Some(kernel) = dispatch.reduction() else {
            return false;
        };
        if kernel.input_row_repeats.iter().any(|&factor| factor != 1) {
            return false;
        }
        if dispatch.params.first().copied() != Some(outer)
            || dispatch.params.get(1).copied() != Some(inner)
        {
            return false;
        }
        let mut stream_position = 0usize;
        let mut is_direct_stream = false;
        for stream in 0..kernel.n_per_elem as usize {
            let is_gather = kernel.gather_elem.get(stream).copied().unwrap_or(false);
            if !is_gather && dispatch.input_buffers.get(stream_position) == Some(&buffer) {
                is_direct_stream = true;
                break;
            }
            stream_position += if is_gather { 2 } else { 1 };
        }
        if !is_direct_stream {
            return false;
        }
        foldable_reads += 1;
    }
    foldable_reads == read_count
}

/// Post-compile pass: fold producers into a reduction dispatch's prologue,
/// eliminating intermediate buffers. Three phases:
///
///   Phase 1 (pointwise → prologue): a per-element input of the reduction
///   produced by a pointwise dispatch is folded into the prologue DAG via
///   `PointwiseDAG::fuse_input` (grows `n_per_elem`). Shared producers are
///   cloned only when all of their consumers are compatible reductions.
///   Runs while the reduction has no gather streams, so `input_buffers`
///   stays 1:1 with prologue inputs (no gather expansion to track).
///
///   Phase 2 (gather → prologue): a per-element input produced by an
///   `Embedding` (indexed load) is marked a gather stream —
///   `gather_elem[s] = true`, and the stream's buffer is replaced by the
///   table with the indices buffer spliced in right after. Shared embeddings
///   are folded only when all consumers are compatible reductions. This is
///   valid because the gathered axis is the reduced (inner) axis: `embedding`
///   params `[seq, hidden] = [outer, inner]`.
///
///   Phase 3: transpose(broadcast_inner(x)) repeats whole rows of x.
///   A reduction can address those rows directly without either copy.
///
/// Together these let `sum_inner(mul(embedding(idx,tbl), x))` collapse to
/// one fused reduction kernel — the SH colour path — discovered from
/// primitive ops, not hand-written.
fn fuse_reduction_chains(plan: &mut ExecutionPlan) {
    use std::collections::{HashMap, HashSet};

    let protected =
        |plan: &ExecutionPlan| -> HashSet<BufferRef> { plan.externally_visible_buffers() };

    // Helper: producer map + read counts for the current plan.
    let scan = |plan: &ExecutionPlan| -> (HashMap<BufferRef, usize>, HashMap<BufferRef, usize>) {
        let mut producer = HashMap::new();
        for (i, d) in plan.dispatches.iter().enumerate() {
            producer.insert(d.output_buffer, i);
        }
        let mut reads: HashMap<BufferRef, usize> = HashMap::new();
        for d in &plan.dispatches {
            for b in d.read_buffers() {
                *reads.entry(b).or_default() += 1;
            }
        }
        (producer, reads)
    };

    // --- Phase 1: fold pointwise producers into reduction prologues. ---
    loop {
        let prot = protected(plan);
        let (producer, reads) = scan(plan);
        let mut fused = false;

        'outer: for ci in 0..plan.dispatches.len() {
            let c = &plan.dispatches[ci];
            let Some(kernel) = c.reduction() else {
                continue;
            };
            // Phase 1 invariant: no gather streams yet, so input_buffers
            // is 1:1 with prologue inputs (per-elem first, then per-row).
            if kernel.gather_elem.iter().any(|&g| g)
                || kernel.input_row_repeats.iter().any(|&factor| factor != 1)
            {
                continue;
            }
            let outer = c.params[0];
            let inner = c.params[1];
            let per_elem = kernel.n_per_elem as usize;

            for s in 0..per_elem {
                let buf = c.input_buffers[s];
                if prot.contains(&buf) {
                    continue;
                }
                let Some(&pi) = producer.get(&buf) else {
                    continue;
                };
                if pi == ci {
                    continue;
                }
                let p = &plan.dispatches[pi];
                if p.pointwise().is_none_or(PointwiseDAG::has_broadcast) || p.fusion_barrier {
                    continue;
                }
                // Producer must cover the per-element domain (outer*inner).
                if p.params.first().copied() != Some(outer.saturating_mul(inner)) {
                    continue;
                }
                // Arity cap (binding vocab supports ≤3 per-elem streams).
                let new_n_per_elem = per_elem - 1 + p.input_buffers.len();
                if new_n_per_elem > 3 || kernel.n_per_row != 0 {
                    continue;
                }

                let read_count = reads.get(&buf).copied().unwrap_or(0);
                if read_count > 1
                    && !shared_pointwise_consumers_are_foldable(plan, buf, p, read_count)
                {
                    continue;
                }

                let producer_d = plan.dispatches[pi].clone();
                let p_dag = producer_d.pointwise().expect("checked");
                let c = &mut plan.dispatches[ci];
                let kernel = c.reduction_mut().expect("checked");
                kernel.prologue = kernel.prologue.fuse_input(s as u8, p_dag);
                for prologue in &mut kernel.extra_prologues {
                    *prologue = prologue.fuse_input(s as u8, p_dag);
                }
                // The reduction epilogue sees the same per-element streams
                // before its per-column and reduced-value inputs. If it
                // references the folded stream, expand that input there as
                // well; otherwise its declared arity no longer matches
                // n_per_elem and lowering aborts.
                if let Some(epilogue) = kernel.epilogue.as_mut() {
                    epilogue.dag = epilogue.dag.fuse_input(s as u8, p_dag);
                }
                kernel.n_per_elem = new_n_per_elem as u8;
                kernel.gather_elem = Vec::new();
                // Rebuild input_buffers: producer inputs first (matching
                // fuse_input's ordering), then consumer's others.
                let mut new_inputs = producer_d.input_buffers.clone();
                for (idx, b) in c.input_buffers.iter().enumerate() {
                    if idx != s {
                        new_inputs.push(*b);
                    }
                }
                c.input_buffers = new_inputs;
                c.origin.extend(producer_d.origin.iter().copied());
                if read_count == 1 {
                    plan.dispatches.remove(pi);
                }
                fused = true;
                break 'outer;
            }
        }
        if !fused {
            break;
        }
    }

    // --- Phase 2: fold Embedding producers as gather streams. ---
    loop {
        let prot = protected(plan);
        let (producer, reads) = scan(plan);
        let mut fused = false;

        'outer2: for ci in 0..plan.dispatches.len() {
            let c = &plan.dispatches[ci];
            let Some(kernel) = c.reduction() else {
                continue;
            };
            if kernel.input_row_repeats.iter().any(|&factor| factor != 1) {
                continue;
            }
            let outer = c.params[0];
            let inner = c.params[1];
            let per_elem = kernel.n_per_elem as usize;

            // Flat position of each per-element stream in input_buffers,
            // accounting for earlier gather streams (which occupy 2 slots).
            let mut flat = Vec::with_capacity(per_elem);
            let mut pos = 0usize;
            for s in 0..per_elem {
                flat.push(pos);
                pos += if kernel.gather_elem.get(s).copied().unwrap_or(false) {
                    2
                } else {
                    1
                };
            }

            for (s, &flat_pos) in flat.iter().enumerate() {
                if kernel.gather_elem.get(s).copied().unwrap_or(false) {
                    continue; // already a gather leaf
                }
                let buf = c.input_buffers[flat_pos];
                if prot.contains(&buf) {
                    continue;
                }
                let Some(&pi) = producer.get(&buf) else {
                    continue;
                };
                if pi == ci {
                    continue;
                }
                let p = &plan.dispatches[pi];
                // Plain Embedding dispatch: indexed load, gathered axis ==
                // reduced axis (params [seq, hidden] = [outer, inner]).
                let is_embedding = p.shader == ShaderEntry::Embedding
                    && p.reduction().is_none()
                    && p.pointwise().is_none()
                    && p.params.first().copied() == Some(outer)
                    && p.params.get(1).copied() == Some(inner)
                    && p.input_buffers.len() == 2;
                if !is_embedding {
                    continue;
                }
                let read_count = reads.get(&buf).copied().unwrap_or(0);
                if read_count > 1
                    && !shared_embedding_consumers_are_foldable(plan, buf, outer, inner, read_count)
                {
                    continue;
                }
                let idx_buf = p.input_buffers[0]; // Embedding inputs[0] = indices
                let table_buf = p.input_buffers[1]; // inputs[1] = table
                let producer_origin = p.origin.clone();
                // Gathered indices are clamped to the table's rows, one
                // count per kernel: every gathered table must share it.
                let table_rows = p.params[2];
                let kernel_rows = plan.dispatches[ci].params[3];
                if kernel_rows != 0 && kernel_rows != table_rows {
                    continue;
                }

                let c = &mut plan.dispatches[ci];
                c.params[3] = table_rows;
                let kernel = c.reduction_mut().expect("checked");
                if kernel.gather_elem.is_empty() {
                    kernel.gather_elem = vec![false; per_elem];
                }
                kernel.gather_elem[s] = true;
                // Replace stream s's buffer (the embedding output) with the
                // table, and splice the indices buffer right after it.
                c.input_buffers[flat_pos] = table_buf;
                c.input_buffers.insert(flat_pos + 1, idx_buf);
                c.origin.extend(producer_origin);
                // Drop the embedding dispatch if it's now unused.
                if reads.get(&buf).copied().unwrap_or(0) == 1 {
                    plan.dispatches.remove(pi);
                }
                fused = true;
                break 'outer2;
            }
        }
        if !fused {
            break;
        }
    }

    loop {
        let prot = protected(plan);
        let (producer, reads) = scan(plan);
        let mut fused = false;
        'rows: for ci in 0..plan.dispatches.len() {
            let c = &plan.dispatches[ci];
            let Some(kernel) = c.reduction() else {
                continue;
            };
            if c.fusion_barrier || kernel.gather_elem.iter().any(|&g| g) {
                continue;
            }
            let outer = c.params[0];
            let inner = c.params[1];
            let per_elem = kernel.n_per_elem as usize;
            for s in 0..per_elem {
                if kernel.input_row_repeats.get(s).copied().unwrap_or(1) != 1 {
                    continue;
                }
                let buf = c.input_buffers[s];
                let Some(&ti) = producer.get(&buf) else {
                    continue;
                };
                let t = &plan.dispatches[ti];
                if ti >= ci
                    || t.shader != ShaderEntry::Transpose
                    || t.fusion_barrier
                    || t.input_buffers.len() != 1
                    || t.params[0] != inner
                {
                    continue;
                }
                let repeats = t.params[1];
                let batch = t.workgroups[2];
                if repeats <= 1 || batch.checked_mul(repeats) != Some(outer) {
                    continue;
                }
                let expanded = t.input_buffers[0];
                let Some(&bi) = producer.get(&expanded) else {
                    continue;
                };
                let b = &plan.dispatches[bi];
                if bi >= ti
                    || b.fusion_barrier
                    || !b.is_inner_broadcast()
                    || b.input_buffers.len() != 1
                    || b.params[1] != repeats
                    || outer.checked_mul(inner) != b.params.first().copied()
                {
                    continue;
                }
                let input = b.input_buffers[0];
                let origin = t
                    .origin
                    .iter()
                    .chain(&b.origin)
                    .copied()
                    .collect::<Vec<_>>();
                let c = &mut plan.dispatches[ci];
                let kernel = c.reduction_mut().expect("checked");
                kernel.input_row_repeats.resize(per_elem, 1);
                kernel.input_row_repeats[s] = repeats;
                c.input_buffers[s] = input;
                c.origin.extend(origin);
                if reads.get(&buf) == Some(&1) && !prot.contains(&buf) {
                    plan.dispatches.remove(ti);
                    if reads.get(&expanded) == Some(&1) && !prot.contains(&expanded) {
                        plan.dispatches.remove(bi);
                    }
                }
                fused = true;
                break 'rows;
            }
        }
        if !fused {
            break;
        }
    }
}

fn rmsnorm_kernel(cols: u32, eps: f32) -> ReductionKernel {
    use crate::schedule::{PointwiseDAG, Pw, ReduceOp, ReductionEpilogue, ReductionKernel};

    const WG: u32 = 256;
    // A power-of-two lane group at least as wide as the row preserves the
    // existing tree-reduction order. Pack several narrow rows into the
    // otherwise idle lanes of one workgroup.
    let rows_per_workgroup = if (2..=32).contains(&cols) {
        WG / cols.next_power_of_two()
    } else {
        1
    };

    // Prologue: v*v → scalar contribution to sum-of-squares.
    let prologue = PointwiseDAG {
        n_inputs: 1,
        ops: vec![Pw::LoadInput(0), Pw::Mul(0, 0)],
        output: 1,
    };

    // Epilogue inputs (per the canonical layout):
    //   0 = src[row, col]    (per-elem)
    //   1 = weight[col]      (per-col)
    //   2 = sum_of_squares   (reduced scalar, always last)
    //
    // Computes: src * rsqrt(sum_sq * inv_cols + eps) * weight
    let inv_cols = Pw::const_f32(1.0 / cols as f32);
    let eps_c = Pw::const_f32(eps);
    let epilogue_dag = PointwiseDAG {
        n_inputs: 3,
        ops: vec![
            Pw::LoadInput(0), // v0 = src[row, col]
            Pw::LoadInput(1), // v1 = weight[col]
            Pw::LoadInput(2), // v2 = sum_of_squares
            inv_cols,         // v3 = 1/cols
            eps_c,            // v4 = eps
            Pw::Mul(2, 3),    // v5 = mean_sq
            Pw::Add(5, 4),    // v6 = mean_sq + eps
            Pw::Rsqrt(6),     // v7 = rsqrt(...)
            Pw::Mul(0, 7),    // v8 = src * rsqrt
            Pw::Mul(8, 1),    // v9 = (src * rsqrt) * weight
        ],
        output: 9,
    };

    ReductionKernel {
        op: ReduceOp::Sum,
        prologue,
        extra_prologues: vec![],
        epilogue: Some(ReductionEpilogue {
            dag: epilogue_dag,
            n_per_col_inputs: 1,
        }),
        n_per_elem: 1,
        n_per_row: 0,
        workgroup_size: WG,
        rows_per_workgroup,
        gather_elem: Vec::new(),
        input_row_repeats: Vec::new(),
        // Preserve scalar tree reduction order so debug sessions
        // (`fuse_dispatches=false`), prologue-fused RmsNorm, and
        // `fuse_rmsnorm_into_add` (`rms_norm_add.wgsl`) match identically.
        preserve_tree_order: true,
    }
}

pub(crate) fn is_plain_rmsnorm(dispatch: &Dispatch) -> bool {
    // The canonical generated norm only: after pointwise or gather fusion
    // the reduction differs, and a dedicated runtime shader cannot replace it.
    dispatch.input_buffers.len() == 2
        && dispatch.pointwise_storage == crate::schedule::PointwiseStorage::default()
        && dispatch.params.len() >= 3
        && dispatch.reduction()
            == Some(&rmsnorm_kernel(
                dispatch.params[1],
                f32::from_bits(dispatch.params[2]),
            ))
}

/// Fold a plain RmsNorm into its GEMV consumers, provided no other operation
/// needs the materialized normalized values.
pub fn fuse_rmsnorm_into_gemv(plan: &mut ExecutionPlan) {
    use std::collections::HashMap;

    let mut readers: HashMap<BufferRef, Vec<usize>> = HashMap::new();
    for (i, d) in plan.dispatches.iter().enumerate() {
        for buf in d.read_buffers() {
            readers.entry(buf).or_default().push(i);
        }
    }
    let external = plan.externally_visible_buffers();

    let mut drop_norm: Vec<usize> = Vec::new();
    let mut rewrite: Vec<(usize, BufferRef, BufferRef, u32)> = Vec::new();
    for (ni, norm) in plan.dispatches.iter().enumerate() {
        if !is_plain_rmsnorm(norm) {
            continue;
        }
        let normed = norm.output_buffer;
        if external.contains(&normed) {
            continue;
        }
        // Only fuse a single-row norm; the fused kernel assumes M = 1.
        if norm.params.first().copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(consumers) = readers.get(&normed) else {
            continue;
        };
        // Folding is a variant of MatMulGemv: the fused pipeline is
        // `Variant::GemvRmsNorm` — or its int-dot form, `GemvRmsNormIntDot`
        // — keyed by weight format and shape, so a packed GEMV keeps its
        // decoder. Plain GEMV and dense transposed-B GEMV are eligible;
        // fused-add remains separate. Int-dot GEMVs fold too: their activation
        // quantizer runs inside the same workgroup as the prologue, so the
        // integer arithmetic sees exactly the row the unfused path would.
        if consumers.is_empty()
            || consumers.iter().any(|&c| {
                let d = &plan.dispatches[c];
                let extra_storage = d
                    .matmul_epilogue
                    .as_ref()
                    .map_or(0, MatMulEpilogue::storage_buffer_count);
                !matches!(
                    d.shader,
                    ShaderEntry::MatMulGemv | ShaderEntry::MatMulGemvBT
                ) || d.input_buffers.first() != Some(&normed)
                    || d.read_buffers().filter(|&b| b == normed).count() != 1
                    || d.matmul_prologue.is_some()
                    || 4 + extra_storage > 8
            })
        {
            continue;
        }
        let (src, weight, eps_bits) = (
            norm.input_buffers[0],
            norm.input_buffers[1],
            norm.params.get(2).copied().unwrap_or(0),
        );
        for &c in consumers {
            rewrite.push((c, src, weight, eps_bits));
        }
        drop_norm.push(ni);
    }
    if drop_norm.is_empty() {
        return;
    }

    for (idx, src, weight, eps_bits) in rewrite {
        let d = &mut plan.dispatches[idx];
        d.input_buffers[0] = src;
        d.gemv_rmsnorm = Some(GemvRmsNorm { weight, eps_bits });
    }
    let dropped = drop_norm.len();
    drop_norm.sort_unstable();
    for ni in drop_norm.into_iter().rev() {
        plan.dispatches.remove(ni);
    }
    log::info!("fuse_rmsnorm_into_gemv: folded {dropped} RmsNorm dispatches into their GEMVs");
    plan.debug_validate("fuse_rmsnorm_into_gemv");
}

/// Whether a dispatch between positions `from` and `to` writes `buffer`.
/// A read of the buffer moved from one position to the other would then see
/// different contents: an in-place cache write lies between the two.
pub(crate) fn written_between(
    dispatches: &[Dispatch],
    buffer: BufferRef,
    from: usize,
    to: usize,
) -> bool {
    // `get` is empty for a read that does not move.
    dispatches
        .get(from.min(to) + 1..from.max(to))
        .unwrap_or_default()
        .iter()
        .any(|dispatch| dispatch.write_buffers().any(|written| written == buffer))
}

/// Fuse a single-reader `RmsNorm → Add` pair into one `RmsNormAdd`
/// dispatch.
///
/// The Gemma-style decode keeps a norm *after* every block's output GEMV
/// and feeds it straight into the residual add; those two dispatches are a
/// round trip of `hidden` floats for no reason, since the norm kernel
/// already streams the row. The fused kernel computes the same values in
/// the same order, so this is numerics-neutral and requires nothing from
/// the caller. The norm must have exactly one reader (the add), the add
/// must not be its own output, and neither output may be graph-visible —
/// the fused kernel overwrites the add's buffer and drops both others.
pub fn fuse_rmsnorm_into_add(plan: &mut ExecutionPlan) {
    use std::collections::HashMap;

    let plain_add = pointwise(2, [Pw::Add(0, 1)]);

    let mut readers: HashMap<BufferRef, Vec<usize>> = HashMap::new();
    for (i, d) in plan.dispatches.iter().enumerate() {
        for buf in d.read_buffers() {
            readers.entry(buf).or_default().push(i);
        }
    }
    let external = plan.externally_visible_buffers();

    let mut drop_dispatches: Vec<usize> = Vec::new();
    let mut rewrite: Vec<(usize, usize, BufferRef)> = Vec::new();
    for (ni, norm) in plan.dispatches.iter().enumerate() {
        if !is_plain_rmsnorm(norm) {
            continue;
        }
        let normed = norm.output_buffer;
        if external.contains(&normed) {
            continue;
        }
        let Some(cons) = readers.get(&normed) else {
            continue;
        };
        if cons.len() != 1 {
            continue;
        }
        let ai = cons[0];
        let add = &plan.dispatches[ai];
        // Only the canonical Add qualifies. Pointwise fusion may have
        // absorbed a consumer (for example Gemma4's `(norm + embedding) /
        // sqrt(2)`) into its DAG, and RmsNormAdd has no pointwise epilogue,
        // so replacing that dispatch would silently drop the consumer.
        if add.pointwise() != Some(&plain_add) || add.output_buffer == normed {
            continue;
        }
        // The add's other input carries the residual.
        let residual = *add
            .input_buffers
            .iter()
            .find(|&&b| b != normed)
            .expect("an add has two inputs");
        // The fused dispatch runs where the norm did, so the residual is
        // read earlier than the add read it.
        if written_between(&plan.dispatches, residual, ni, ai) {
            continue;
        }
        // The add's result must not be read while the norm is rewritten
        // beneath it — checked by re-examining the add's own readers below.
        rewrite.push((ni, ai, residual));
        drop_dispatches.push(ai);
    }
    if rewrite.is_empty() {
        return;
    }
    let fused = rewrite.len();
    for (ni, ai, residual) in rewrite {
        let out = plan.dispatches[ai].output_buffer;
        let d = &mut plan.dispatches[ni];
        d.shader = ShaderEntry::RmsNormAdd;
        // A scheduled RmsNorm carries a generated reduction kernel which
        // implements only the original normalization. If it survives this
        // rewrite, pipeline selection prefers that kernel over RmsNormAdd
        // and silently drops the residual. Route the fused operation through
        // its dedicated shader and restore its one-workgroup-per-row shape.
        d.kernel = Kernel::Default;
        d.workgroups = [d.params[0], 1, 1];
        d.input_buffers.push(residual);
        d.output_buffer = out;
    }
    drop_dispatches.sort_unstable();
    drop_dispatches.dedup();
    for i in drop_dispatches.into_iter().rev() {
        plan.dispatches.remove(i);
    }
    log::info!("fuse_rmsnorm_into_add: fused {fused} norm+add pairs");
    plan.debug_validate("fuse_rmsnorm_into_add");
}

/// Pointwise prologue DAG applying `(x - mean) * rstd * weight + bias`,
/// optionally followed by `SiLU` (for `GroupNormSilu`).
///
/// Inputs: `0 = x`, `1 = mean`, `2 = rstd`, `3 = weight`, `4 = bias`.
fn norm_apply_dag(apply_silu: bool) -> crate::schedule::PointwiseDAG {
    use crate::schedule::{PointwiseDAG, Pw};
    let mut ops = vec![
        Pw::LoadInput(0), // 0: x
        Pw::LoadInput(1), // 1: mean
        Pw::Sub(0, 1),    // 2: x - mean
        Pw::LoadInput(2), // 3: rstd
        Pw::Mul(2, 3),    // 4: (x - mean) * rstd
        Pw::LoadInput(3), // 5: weight
        Pw::Mul(4, 5),    // 6: norm * weight
        Pw::LoadInput(4), // 7: bias
        Pw::Add(6, 7),    // 8: norm * weight + bias
    ];
    if apply_silu {
        ops.push(Pw::Silu(8)); // 9: silu(norm * weight + bias)
    }
    let output = ops.len() as u16 - 1;
    PointwiseDAG {
        n_inputs: 5,
        ops,
        output,
    }
}

/// Whether `d` is a cooperative or workgroup matmul that can absorb a split
/// normalization prologue on `norm_out` (`[rows, cols]`).
fn matmul_accepts_norm_prologue(
    d: &Dispatch,
    norm_out: BufferRef,
    rows: u32,
    cols: u32,
    extra_factors: usize,
    simple_multiplicative: bool,
) -> bool {
    // A weight-transposed product keeps its materialized input. The tied
    // vocabulary projection of SmolLM2-135M at prefill (128x49152x576) takes
    // 1.06 ms instead of 0.78 ms on Arc B570 and 0.41 ms instead of 0.37 ms
    // on RTX 5070 with the factors in its load, and the norm pass it would
    // replace stays as the statistics pass.
    if !matches!(d.shader, ShaderEntry::MatMul | ShaderEntry::FusedMatMulAdd)
        || d.matmul_prologue.is_some()
        || d.contraction_fusion.unfuse_prologue
        || d.horizontal_batch > 1
        || d.input_buffers.first() != Some(&norm_out)
        || d.read_buffers().filter(|&b| b == norm_out).count() != 1
        || !d.mnk().is_some_and(|(m, _n, k)| m == rows && k == cols)
    {
        return false;
    }
    // A stage with arithmetic of its own (LayerNorm's centre, scale and
    // shift) runs once per column tile that reads the element, and its
    // statistics pass stays either way. Into 1500x384x1536 it takes a
    // cooperative product from 82.9 to 110.6 us on RTX 5070 and from 195.4 to
    // 293.9 us on Arc B570. Fuse it where one tile spans the output, or
    // where the graph asks for it.
    let one_column_tile = |columns: u32| {
        simple_multiplicative
            || d.contraction_fusion.fuse_pointwise_prologue
            || d.mnk().is_some_and(|(_, n, _)| n <= columns)
    };
    let kernel_ok = match d.kernel {
        // Cooperative grids put the column tiles on Y.
        Kernel::Cooperative => {
            simple_multiplicative
                || d.contraction_fusion.fuse_pointwise_prologue
                || d.workgroups[1] <= 1
        }
        Kernel::RegisterMatmul(_) => {
            simple_multiplicative
                && d.shader == ShaderEntry::MatMul
                && d.weight_format == WeightFormat::F32
        }
        Kernel::CooperativeTiled { .. } => {
            simple_multiplicative
                && d.weight_format == WeightFormat::F32
                && d.matmul_epilogue.is_none()
                && matches!(d.shader, ShaderEntry::MatMul | ShaderEntry::MatMulBT)
        }
        Kernel::CooperativeWorkgroup { shape, types, .. } => {
            d.weight_format == WeightFormat::F32
                && shape.subgroup_rows > 0
                && types.is_none_or(|t| t.a == crate::DType::F32)
                && one_column_tile(shape.columns)
        }
        _ => false,
    };
    if !kernel_ok {
        return false;
    }
    slot::slot_fits_binding_budget(d, extra_factors)
}

/// Replace normalization dispatches whose outputs are consumed solely by
/// prologue-capable contractions with tiny statistics dispatches + fused
/// contraction prologues (reduction-split fusion):
///
/// 1. Single- or multi-consumer plain `RmsNorm` → `RmsNormRsqrt` + multiplicative
///    prologue on cooperative / workgroup matmuls (e.g. shared Q/K/V projections).
/// 2. Single- or multi-consumer `LayerNorm` → `LayerNormStats` + affine DAG
///    prologue on cooperative / workgroup matmuls.
/// 3. Single- or multi-consumer `GroupNorm`, `GroupNormSilu`, or `GroupNormApply`
///    → `GroupNormMeanRstd` / `GroupNormCombineStats` + broadcast affine (or
///    affine + SiLU) DAG prologue on `WinogradInputTransform`.
///
/// Scalar matmuls keep their materialized normalized input.
pub fn fuse_norm_prologues(plan: &mut ExecutionPlan) {
    use std::collections::HashMap;

    let mut readers: HashMap<BufferRef, Vec<usize>> = HashMap::new();
    for (i, d) in plan.dispatches.iter().enumerate() {
        for buf in d.read_buffers() {
            readers.entry(buf).or_default().push(i);
        }
    }

    // Collect protected buffers (graph outputs, params, etc.)
    let external = plan.externally_visible_buffers();

    enum NormFusion {
        Rms {
            norm_idx: usize,
            consumers: Vec<usize>,
        },
        Layer {
            norm_idx: usize,
            consumers: Vec<usize>,
        },
        Group {
            norm_idx: usize,
            consumers: Vec<usize>,
            from_partials: bool,
            apply_silu: bool,
        },
    }

    let mut fusions: Vec<NormFusion> = Vec::new();

    for (norm_idx, norm) in plan.dispatches.iter().enumerate() {
        if norm.fusion_barrier || !norm.extra_outputs.is_empty() {
            continue;
        }
        let norm_out = norm.output_buffer;
        if external.contains(&norm_out) {
            continue;
        }
        let Some(consumers) = readers.get(&norm_out) else {
            continue;
        };
        if consumers.is_empty() || consumers.iter().any(|&ci| ci <= norm_idx) {
            continue;
        }

        if is_plain_rmsnorm(norm) {
            let x_buf = norm.input_buffers[0];
            let w_buf = norm.input_buffers[1];
            let rows = norm.params[0];
            let cols = norm.params[1];
            let all_ok = consumers.iter().all(|&ci| {
                matmul_accepts_norm_prologue(&plan.dispatches[ci], norm_out, rows, cols, 2, true)
                    && !written_between(&plan.dispatches, x_buf, norm_idx, ci)
                    && !written_between(&plan.dispatches, w_buf, norm_idx, ci)
            });
            if all_ok {
                fusions.push(NormFusion::Rms {
                    norm_idx,
                    consumers: consumers.clone(),
                });
            }
            continue;
        }

        if norm.shader == ShaderEntry::LayerNorm
            && norm.kernel == Kernel::Default
            && norm.input_buffers.len() == 3
            && norm.params.len() >= 3
        {
            let x_buf = norm.input_buffers[0];
            let w_buf = norm.input_buffers[1];
            let b_buf = norm.input_buffers[2];
            let rows = norm.params[0];
            let cols = norm.params[1];
            let all_ok = consumers.iter().all(|&ci| {
                matmul_accepts_norm_prologue(&plan.dispatches[ci], norm_out, rows, cols, 4, false)
                    && !written_between(&plan.dispatches, x_buf, norm_idx, ci)
                    && !written_between(&plan.dispatches, w_buf, norm_idx, ci)
                    && !written_between(&plan.dispatches, b_buf, norm_idx, ci)
            });
            if all_ok {
                fusions.push(NormFusion::Layer {
                    norm_idx,
                    consumers: consumers.clone(),
                });
            }
            continue;
        }

        if norm.kernel == Kernel::Default
            && matches!(
                norm.shader,
                ShaderEntry::GroupNorm | ShaderEntry::GroupNormSilu | ShaderEntry::GroupNormApply
            )
        {
            let (from_partials, apply_silu, x_buf, weight_buf, bias_buf) = match norm.shader {
                ShaderEntry::GroupNorm
                    if norm.input_buffers.len() == 3 && norm.params.len() >= 5 =>
                {
                    (
                        false,
                        false,
                        norm.input_buffers[0],
                        norm.input_buffers[1],
                        norm.input_buffers[2],
                    )
                }
                ShaderEntry::GroupNormSilu
                    if norm.input_buffers.len() == 3 && norm.params.len() >= 5 =>
                {
                    (
                        false,
                        true,
                        norm.input_buffers[0],
                        norm.input_buffers[1],
                        norm.input_buffers[2],
                    )
                }
                ShaderEntry::GroupNormApply
                    if norm.input_buffers.len() == 4 && norm.params.len() >= 7 =>
                {
                    (
                        true,
                        norm.params[6] != 0,
                        norm.input_buffers[0],
                        norm.input_buffers[2],
                        norm.input_buffers[3],
                    )
                }
                _ => continue,
            };
            let batch = norm.params[0];
            let channels = norm.params[1];
            let spatial = norm.params[2];
            let num_groups = norm.params[3];
            if batch == 0
                || channels == 0
                || spatial == 0
                || num_groups == 0
                || !channels.is_multiple_of(num_groups)
            {
                continue;
            }
            let all_ok = consumers.iter().all(|&ci| {
                let d = &plan.dispatches[ci];
                d.shader == ShaderEntry::WinogradInputTransform
                    && matches!(d.kernel, Kernel::Default | Kernel::WinogradTransform(_))
                    && d.matmul_prologue.is_none()
                    && !d.contraction_fusion.unfuse_prologue
                    && d.input_buffers.first() == Some(&norm_out)
                    && d.read_buffers().filter(|&b| b == norm_out).count() == 1
                    && WinogradInputParams::from_words(&d.params).is_some_and(|wp| {
                        wp.batch == batch
                            && wp.in_channels == channels
                            && wp.in_h.checked_mul(wp.in_w) == Some(spatial)
                    })
                    && !written_between(&plan.dispatches, x_buf, norm_idx, ci)
                    && !written_between(&plan.dispatches, weight_buf, norm_idx, ci)
                    && !written_between(&plan.dispatches, bias_buf, norm_idx, ci)
            });
            if all_ok {
                fusions.push(NormFusion::Group {
                    norm_idx,
                    consumers: consumers.clone(),
                    from_partials,
                    apply_silu,
                });
            }
        }
    }

    let mut rms_count = 0usize;
    let mut ln_count = 0usize;
    let mut gn_count = 0usize;

    for fusion in fusions {
        match fusion {
            NormFusion::Rms {
                norm_idx,
                consumers,
            } => {
                rms_count += 1;
                let norm = &plan.dispatches[norm_idx];
                let x_buf = norm.input_buffers[0];
                let w_norm_buf = norm.input_buffers[1];
                let rows = norm.params[0];
                let cols = norm.params[1];
                let eps_bits = norm.params[2];
                let norm_origin = norm.origin.clone();
                let norm_label = norm.label.clone();

                let rsqrt_buf = BufferRef(plan.buffers.len() as u32);
                plan.buffers.push((rows as usize) * 4);

                plan.dispatches[norm_idx] = Dispatch {
                    shader: ShaderEntry::RmsNormRsqrt,
                    workgroups: [rows, 1, 1],
                    input_buffers: vec![x_buf],
                    output_buffer: rsqrt_buf,
                    extra_outputs: vec![],
                    params: vec![rows, cols, eps_bits, 0],
                    origin: norm_origin.clone(),
                    label: norm_label,
                    ..Default::default()
                };

                let load_slot = LoadSlot {
                    inputs: vec![
                        SlotInput {
                            buf: rsqrt_buf,
                            map: IndexMap::per_row(),
                        },
                        SlotInput {
                            buf: w_norm_buf,
                            map: IndexMap::per_k_col(),
                        },
                    ],
                    dag: None,
                    gather: None,
                };
                slot::attach_load_slot_to_consumers(
                    &mut plan.dispatches,
                    &consumers,
                    x_buf,
                    &load_slot,
                    &norm_origin,
                );
            }
            NormFusion::Layer {
                norm_idx,
                consumers,
            } => {
                ln_count += 1;
                let norm = &plan.dispatches[norm_idx];
                let x_buf = norm.input_buffers[0];
                let w_buf = norm.input_buffers[1];
                let b_buf = norm.input_buffers[2];
                let rows = norm.params[0];
                let cols = norm.params[1];
                let eps_bits = norm.params[2];
                let norm_origin = norm.origin.clone();
                let norm_label = norm.label.clone();

                let mean_buf = BufferRef(plan.buffers.len() as u32);
                plan.buffers.push((rows as usize) * 4);
                let rstd_buf = BufferRef(plan.buffers.len() as u32);
                plan.buffers.push((rows as usize) * 4);

                plan.dispatches[norm_idx] = Dispatch {
                    shader: ShaderEntry::LayerNormStats,
                    workgroups: [rows, 1, 1],
                    input_buffers: vec![x_buf],
                    output_buffer: mean_buf,
                    extra_outputs: vec![rstd_buf],
                    params: vec![rows, cols, eps_bits, 0],
                    origin: norm_origin.clone(),
                    label: norm_label,
                    ..Default::default()
                };

                let load_slot = LoadSlot {
                    inputs: vec![
                        SlotInput {
                            buf: mean_buf,
                            map: IndexMap::per_row(),
                        },
                        SlotInput {
                            buf: rstd_buf,
                            map: IndexMap::per_row(),
                        },
                        SlotInput {
                            buf: w_buf,
                            map: IndexMap::per_k_col(),
                        },
                        SlotInput {
                            buf: b_buf,
                            map: IndexMap::per_k_col(),
                        },
                    ],
                    dag: Some(norm_apply_dag(false)),
                    gather: None,
                };
                slot::attach_load_slot_to_consumers(
                    &mut plan.dispatches,
                    &consumers,
                    x_buf,
                    &load_slot,
                    &norm_origin,
                );
            }
            NormFusion::Group {
                norm_idx,
                consumers,
                from_partials,
                apply_silu,
            } => {
                gn_count += 1;
                let norm = &plan.dispatches[norm_idx];
                let batch = norm.params[0];
                let channels = norm.params[1];
                let spatial = norm.params[2];
                let num_groups = norm.params[3];
                let eps_bits = norm.params[4];
                let (x_buf, stats_src, weight_buf, bias_buf, stats_params) = if from_partials {
                    (
                        norm.input_buffers[0],
                        norm.input_buffers[1],
                        norm.input_buffers[2],
                        norm.input_buffers[3],
                        norm.params.clone(),
                    )
                } else {
                    (
                        norm.input_buffers[0],
                        norm.input_buffers[0],
                        norm.input_buffers[1],
                        norm.input_buffers[2],
                        vec![
                            batch,
                            channels,
                            spatial,
                            num_groups,
                            eps_bits,
                            1,
                            u32::from(apply_silu),
                            0,
                        ],
                    )
                };
                let norm_origin = norm.origin.clone();
                let norm_label = norm.label.clone();

                let ng_total = batch * num_groups;
                let mean_buf = BufferRef(plan.buffers.len() as u32);
                plan.buffers.push((ng_total as usize) * 4);
                let rstd_buf = BufferRef(plan.buffers.len() as u32);
                plan.buffers.push((ng_total as usize) * 4);

                plan.dispatches[norm_idx] = Dispatch {
                    shader: if from_partials {
                        ShaderEntry::GroupNormCombineStats
                    } else {
                        ShaderEntry::GroupNormMeanRstd
                    },
                    workgroups: [ng_total, 1, 1],
                    input_buffers: vec![stats_src],
                    output_buffer: mean_buf,
                    extra_outputs: vec![rstd_buf],
                    params: stats_params,
                    origin: norm_origin.clone(),
                    label: norm_label,
                    ..Default::default()
                };

                let group_size = (channels / num_groups) * spatial;
                let load_slot = LoadSlot {
                    inputs: vec![
                        SlotInput {
                            buf: mean_buf,
                            map: IndexMap::broadcast(group_size, ng_total),
                        },
                        SlotInput {
                            buf: rstd_buf,
                            map: IndexMap::broadcast(group_size, ng_total),
                        },
                        SlotInput {
                            buf: weight_buf,
                            map: IndexMap::per_row(),
                        },
                        SlotInput {
                            buf: bias_buf,
                            map: IndexMap::per_row(),
                        },
                    ],
                    dag: Some(norm_apply_dag(apply_silu)),
                    gather: None,
                };
                slot::attach_load_slot_to_consumers(
                    &mut plan.dispatches,
                    &consumers,
                    x_buf,
                    &load_slot,
                    &norm_origin,
                );
            }
        }
    }

    if rms_count + ln_count + gn_count > 0 {
        log::info!(
            "fuse_norm_prologues: fused {rms_count} RmsNorm, {ln_count} LayerNorm, {gn_count} GroupNorm"
        );
    }
    plan.debug_validate("fuse_norm_prologues");
}

/// Replace eligible normalization dispatches with statistics dispatches and
/// contraction prologues. Alias for [`fuse_norm_prologues`].
pub fn fuse_rmsnorm_prologues(plan: &mut ExecutionPlan) {
    fuse_norm_prologues(plan);
}

/// Fuse a residual addition into the Winograd output transform. Keep the
/// fused operation at the add's position: its other input may be produced
/// after the transform in the original schedule.
fn fuse_winograd_add(plan: &mut ExecutionPlan) {
    let protected = plan.externally_visible_buffers();
    let mut producers = HashMap::new();
    let mut reads = HashMap::<_, usize>::new();
    for (index, dispatch) in plan.dispatches.iter().enumerate() {
        for buffer in dispatch.write_buffers() {
            producers.insert(buffer, index);
        }
        for buffer in dispatch.read_buffers() {
            *reads.entry(buffer).or_default() += 1;
        }
    }
    let add = pointwise(2, [Pw::Add(0, 1)]);
    let mut remove = Vec::new();
    for ci in 0..plan.dispatches.len() {
        let consumer = &plan.dispatches[ci];
        if consumer.pointwise() != Some(&add)
            || consumer.fusion_barrier
            || consumer.pointwise_storage != crate::schedule::PointwiseStorage::default()
        {
            continue;
        }
        for (side, &buffer) in consumer.input_buffers.iter().enumerate() {
            let Some(&pi) = producers.get(&buffer) else {
                continue;
            };
            let producer = &plan.dispatches[pi];
            if pi >= ci
                || producer.shader != (ShaderEntry::WinogradOutputTransform { fused: false })
                || producer.kernel != Kernel::Default
                || producer.fusion_barrier
                || protected.contains(&buffer)
                || reads[&buffer] != 1
            {
                continue;
            }
            let mut fused = producer.clone();
            fused.shader = ShaderEntry::WinogradOutputTransform { fused: true };
            fused.input_buffers.push(consumer.input_buffers[1 - side]);
            fused.output_buffer = consumer.output_buffer;
            fused.origin.extend_from_slice(&consumer.origin);
            fused.requires_full_precision |= consumer.requires_full_precision;
            fused.is_derivative |= consumer.is_derivative;
            plan.dispatches[ci] = fused;
            remove.push(pi);
            break;
        }
    }
    remove.sort_unstable();
    for index in remove.into_iter().rev() {
        plan.dispatches.remove(index);
    }
}

/// Geometry and base storage-buffer count for a contraction dispatch that
/// supports a fused [`MatMulEpilogue`].
fn epilogue_producer_shape(d: &Dispatch) -> Option<(u32, u32, u32, usize)> {
    if d.use_coop()
        || d.fusion_barrier
        || d.contraction_fusion.unfuse_epilogue
        || d.horizontal_batch >= 2
        || !d.extra_outputs.is_empty()
        || !matches!(
            d.kernel,
            Kernel::Default
                | Kernel::SmallTile
                | Kernel::ScalarMatmul(_)
                | Kernel::Gemv { .. }
                | Kernel::SpecializedConv { .. }
        )
    {
        return None;
    }
    let pro_storage = d
        .matmul_prologue
        .as_ref()
        .map_or(0, MatMulPrologue::storage_buffer_count);
    let rms_storage = usize::from(d.gemv_rmsnorm.is_some());
    match d.shader {
        ShaderEntry::MatMul | ShaderEntry::MatMulAT | ShaderEntry::MatMulBT => {
            let (m, n, _k) = d.mnk()?;
            Some((1, m, n, 3 + pro_storage))
        }
        ShaderEntry::FusedMatMulAdd
        | ShaderEntry::FusedMatMulATAdd
        | ShaderEntry::FusedMatMulBTAdd => {
            let (m, n, _k) = d.mnk()?;
            Some((1, m, n, 4 + pro_storage))
        }
        ShaderEntry::MatMulGemv => {
            let (m, n, _k) = d.mnk()?;
            if m != 1 || !n.is_multiple_of(4) {
                return None;
            }
            Some((1, m, n, 3 + rms_storage + pro_storage))
        }
        ShaderEntry::MatMulGemvBT => {
            let (m, n, _k) = d.mnk()?;
            if m != 1 {
                return None;
            }
            Some((1, m, n, 3 + rms_storage + pro_storage))
        }
        ShaderEntry::MatMulGemvAdd => {
            let (m, n, _k) = d.mnk()?;
            if m != 1 || !n.is_multiple_of(4) {
                return None;
            }
            Some((1, m, n, 4 + rms_storage + pro_storage))
        }
        ShaderEntry::MatMulGemvBTAdd => {
            let (m, n, _k) = d.mnk()?;
            if m != 1 {
                return None;
            }
            Some((1, m, n, 4 + rms_storage + pro_storage))
        }
        ShaderEntry::Conv2dGemm | ShaderEntry::Conv2dGemmSmall | ShaderEntry::Conv2dGemm16 => {
            let p = &d.params;
            if p.len() < 11 {
                return None;
            }
            let n = p[9].checked_mul(p[10])?;
            Some((p[0], p[4], n, 3))
        }
        ShaderEntry::Conv2dGradInputGemm
        | ShaderEntry::Conv2dGradInputGemmSmall
        | ShaderEntry::Conv2dGradInputGemm16 => {
            let p = &d.params;
            if p.len() < 11 {
                return None;
            }
            let n = p[2].checked_mul(p[3])?;
            Some((p[0], p[1], n, 3))
        }
        ShaderEntry::WinogradOutputTransform { fused } => {
            let p = &d.params;
            if p.len() < 4 {
                return None;
            }
            let n = p[2].checked_mul(p[3])?;
            Some((p[0], p[1], n, if fused { 3 } else { 2 }))
        }
        _ => None,
    }
}

/// Invert a `ShaderEntry::Permute` dispatch's `params = [total, d1, d2, d3, s0, s1, s2, s3]`
/// into a scatter [`IndexMap`] if (and only if) it is a pure bijection (not a
/// `BroadcastTo` with zero-stride repeated axes).
fn invert_bijective_permute(
    params: &[u32],
    (prod_batch, prod_m, prod_n): (u32, u32, u32),
) -> Option<IndexMap<BufferRef>> {
    if params.len() < 8 {
        return None;
    }
    let total = params[0];
    let prod_elems = prod_batch.checked_mul(prod_m)?.checked_mul(prod_n)?;
    if total != prod_elems || total <= 1 {
        return None;
    }
    let (d1, d2, d3) = (params[1], params[2], params[3]);
    let inner = d1.checked_mul(d2)?.checked_mul(d3)?;
    if inner == 0 || !total.is_multiple_of(inner) {
        return None;
    }
    let d0 = total / inner;
    let dims = [d0, d1, d2, d3];
    let in_strides = [params[4], params[5], params[6], params[7]];
    let out_strides = [
        d1.checked_mul(d2)?.checked_mul(d3)?,
        d2.checked_mul(d3)?,
        d3,
        1,
    ];

    // Collect non-trivial axes and verify they form an exact contiguous
    // row-major input stride factorization (a bijection, not a broadcast).
    let mut axes: Vec<(u32, u32, u32)> = Vec::with_capacity(4);
    for a in 0..4 {
        if dims[a] > 1 {
            if in_strides[a] == 0 {
                return None;
            }
            axes.push((in_strides[a], dims[a], out_strides[a]));
        }
    }
    if axes.is_empty() {
        return None;
    }
    axes.sort_unstable_by_key(|x| x.0);
    let mut expected_stride = 1u32;
    for &(in_s, dim, _) in &axes {
        if in_s != expected_stride {
            return None;
        }
        expected_stride = expected_stride.checked_mul(dim)?;
    }
    if expected_stride != total {
        return None;
    }
    // Outermost-to-innermost input axes.
    let in_dims: Vec<u32> = axes.iter().rev().map(|x| x.1).collect();
    let dst_strides: Vec<u32> = axes.iter().rev().map(|x| x.2).collect();

    // Simplify exact 2D (or per-image batched 2D) transposes to `transpose_2d`
    // so cooperative kernels can read shared-memory scratch column-major.
    if (prod_batch == 1 && in_dims == [prod_m, prod_n] && dst_strides == [1, prod_m])
        || (prod_batch > 1
            && in_dims == [prod_batch, prod_m, prod_n]
            && dst_strides == [prod_m.checked_mul(prod_n)?, 1, prod_m])
    {
        return Some(IndexMap::transpose_2d());
    }
    Some(IndexMap::permute(&in_dims, &dst_strides))
}

/// Convert a `ShaderEntry::Transpose` consumer into a scatter [`IndexMap`].
fn transpose_scatter(
    consumer: &Dispatch,
    (prod_batch, prod_m, prod_n): (u32, u32, u32),
) -> Option<IndexMap<BufferRef>> {
    if consumer.params.len() < 2 {
        return None;
    }
    let t_m = consumer.params[0];
    let t_n = consumer.params[1];
    let t_batch = consumer.workgroups[2];
    if t_m == 0 || t_n == 0 || t_batch == 0 {
        return None;
    }
    let t_elems = t_batch.checked_mul(t_m)?.checked_mul(t_n)?;
    let prod_elems = prod_batch.checked_mul(prod_m)?.checked_mul(prod_n)?;
    if t_elems != prod_elems {
        return None;
    }
    if (t_batch, t_m, t_n) == (prod_batch, prod_m, prod_n) {
        return Some(IndexMap::transpose_2d());
    }
    let (in_dims, dst_strides) = if t_batch == 1 {
        (vec![t_m, t_n], vec![1, t_m])
    } else {
        (vec![t_batch, t_m, t_n], vec![t_m.checked_mul(t_n)?, 1, t_m])
    };
    Some(IndexMap::permute(&in_dims, &dst_strides))
}

/// Unified pointwise-to-slot rewriter shared by both store-slot (`fuse_epilogues`)
/// and load-slot (`fuse_prologues`) fusion passes.
///
/// Rewrites `dag`'s `LoadInput` / `LoadBroadcast` ops against `source_inputs`
/// into `LoadInput(0)` (for `primary_buf`) and interned `SlotInput` entries
/// (`LoadInput(1+)`) with canonical [`IndexMap`]s, respecting the slot's
/// arity and [`MAX_STORAGE_BINDINGS`] budget.
#[allow(clippy::too_many_arguments)]
fn rewrite_pointwise_for_slot(
    site: slot::SlotSite,
    dag: &PointwiseDAG,
    source_inputs: &[BufferRef],
    primary_buf: BufferRef,
    existing_inputs: Vec<SlotInput<BufferRef>>,
    max_inputs: usize,
    base_storage: usize,
    (batch, rows, cols, post_scatter): (u32, u32, u32, bool),
) -> Option<(PointwiseDAG, Vec<SlotInput<BufferRef>>)> {
    let mut slot_inputs = existing_inputs;
    let mut intern = |buf: BufferRef, map: IndexMap<()>| -> Option<u8> {
        let key = map.canonical_key();
        if let Some(pos) = slot_inputs
            .iter()
            .position(|inp| inp.buf == buf && inp.map == key)
        {
            return Some((pos + 1) as u8);
        }
        if slot_inputs.len() >= max_inputs
            || base_storage + slot_inputs.len() >= MAX_STORAGE_BINDINGS
        {
            return None;
        }
        slot_inputs.push(SlotInput { buf, map: key });
        Some(slot_inputs.len() as u8)
    };

    let mut primary_loaded = false;
    let mut rewritten_ops = Vec::with_capacity(dag.ops.len());
    for op in &dag.ops {
        let rewritten = match *op {
            Pw::LoadInput(slot) => {
                let buf = *source_inputs.get(slot as usize)?;
                if buf == primary_buf {
                    primary_loaded = true;
                    Pw::LoadInput(0)
                } else {
                    let map = if post_scatter {
                        IndexMap::per_scattered_element()
                    } else {
                        IndexMap::per_element()
                    };
                    Pw::LoadInput(intern(buf, map)?)
                }
            }
            Pw::LoadBroadcast {
                input: slot,
                divisor,
                modulus,
            } => {
                let buf = *source_inputs.get(slot as usize)?;
                if buf == primary_buf || divisor == 0 || modulus == 0 {
                    return None;
                }
                let map = match site {
                    slot::SlotSite::Store => {
                        if post_scatter {
                            IndexMap::broadcast_scattered(divisor, modulus)
                        } else if divisor == 1 && modulus == cols {
                            IndexMap::per_col()
                        } else if divisor == cols && modulus == rows {
                            IndexMap::per_row()
                        } else if batch > 1
                            && divisor == cols
                            && modulus == batch.saturating_mul(rows)
                        {
                            IndexMap::per_batch_row()
                        } else {
                            IndexMap::broadcast(divisor, modulus)
                        }
                    }
                    slot::SlotSite::Load => {
                        if batch == 1 && divisor == 1 && modulus == cols {
                            IndexMap::per_k_col()
                        } else if batch == 1 && divisor == cols && modulus == rows {
                            IndexMap::per_row()
                        } else {
                            IndexMap::broadcast(divisor, modulus)
                        }
                    }
                };
                Pw::LoadInput(intern(buf, map)?)
            }
            ref other => other.clone(),
        };
        rewritten_ops.push(rewritten);
    }
    if site == slot::SlotSite::Load && !primary_loaded {
        return None;
    }
    let total_inputs = u8::try_from(1 + slot_inputs.len()).ok()?;
    Some((
        PointwiseDAG {
            n_inputs: total_inputs,
            ops: rewritten_ops,
            output: dag.output,
        },
        slot_inputs,
    ))
}

/// Build the merged [`MatMulEpilogue`] obtained by absorbing `consumer`
/// (a `Kernel::Pointwise` dispatch reading `primary_buf`) into `prod`.
fn build_fused_epilogue(
    prod: &Dispatch,
    consumer: &Dispatch,
    consumer_dag: &PointwiseDAG,
    primary_buf: BufferRef,
    (batch, m, n, base_storage): (u32, u32, u32, usize),
) -> Option<MatMulEpilogue> {
    let existing_scatter = prod
        .matmul_epilogue
        .as_ref()
        .and_then(|e| e.scatter.clone());
    // CacheWriteRow updates one row of a larger persistent cache buffer,
    // PairedStore writes two half-width lanes, and a NeighbourStage (RoPE)
    // executes after `dag`, so elementwise consumers trailing any of these
    // cannot fold back into `dag`.
    if existing_scatter
        .as_ref()
        .is_some_and(|s| s.cache_write_rows().is_some())
        || prod
            .matmul_epilogue
            .as_ref()
            .is_some_and(|e| e.neighbour.is_some() || e.paired.is_some())
    {
        return None;
    }
    let post_scatter = existing_scatter.is_some();
    let existing_inputs = prod
        .matmul_epilogue
        .as_ref()
        .map_or_else(Vec::new, |e| e.inputs.clone());
    let (next_dag, epi_inputs) = rewrite_pointwise_for_slot(
        slot::SlotSite::Store,
        consumer_dag,
        &consumer.input_buffers,
        primary_buf,
        existing_inputs,
        MAX_EPILOGUE_INPUTS,
        base_storage,
        (batch, m, n, post_scatter),
    )?;
    let total_inputs = next_dag.n_inputs;
    let dag = match prod.matmul_epilogue {
        Some(ref prev) => next_dag.compose_shared_input0(&prev.dag, total_inputs),
        None => next_dag,
    };
    Some(StoreSlot {
        dag,
        inputs: epi_inputs,
        neighbour: None,
        scatter: existing_scatter,
        paired: None,
    })
}

/// Primary (`d_gate`) and paired (`d_up`) [`PointwiseDAG`]s for backward
/// `SwiGLUConcatGrad` (`LoadInput(0)` = `grad_out`, `LoadInput(gate_slot)` = `gate`,
/// `LoadInput(up_slot)` = `up`), matching `src/shaders/swiglu_concat.wgsl`.
fn swiglu_concat_grad_dags(
    gate_slot: u8,
    up_slot: u8,
    total_inputs: u8,
) -> (PointwiseDAG, PointwiseDAG) {
    let gate_dag = PointwiseDAG {
        n_inputs: total_inputs,
        ops: vec![
            Pw::LoadInput(0),
            Pw::LoadInput(gate_slot),
            Pw::LoadInput(up_slot),
            Pw::Sigmoid(1),
            Pw::Mul(1, 3),
            Pw::Const(1.0f32.to_bits()),
            Pw::Sub(5, 3),
            Pw::Mul(4, 6),
            Pw::Add(3, 7),
            Pw::Mul(0, 2),
            Pw::Mul(9, 8),
        ],
        output: 10,
    };
    let up_dag = PointwiseDAG {
        n_inputs: total_inputs,
        ops: vec![
            Pw::LoadInput(0),
            Pw::LoadInput(gate_slot),
            Pw::Sigmoid(1),
            Pw::Mul(1, 2),
            Pw::Mul(0, 3),
        ],
        output: 4,
    };
    (gate_dag, up_dag)
}

/// Primary (`d_gate`) and paired (`d_up`) [`PointwiseDAG`]s for backward
/// `GeGLUConcatGrad`, matching `src/shaders/swiglu_concat.wgsl`.
fn geglu_concat_grad_dags(
    gate_slot: u8,
    up_slot: u8,
    total_inputs: u8,
) -> (PointwiseDAG, PointwiseDAG) {
    let gate_dag = PointwiseDAG {
        n_inputs: total_inputs,
        ops: vec![
            Pw::LoadInput(0),
            Pw::LoadInput(gate_slot),
            Pw::LoadInput(up_slot),
            Pw::Mul(1, 1),
            Pw::Mul(3, 1),
            Pw::Const(0.044715f32.to_bits()),
            Pw::Mul(5, 4),
            Pw::Add(1, 6),
            Pw::Const(0.797_884_6_f32.to_bits()),
            Pw::Mul(8, 7),
            Pw::Const(2.0f32.to_bits()),
            Pw::Mul(10, 9),
            Pw::Sigmoid(11),
            Pw::Const(1.0f32.to_bits()),
            Pw::Const(0.134145f32.to_bits()),
            Pw::Mul(14, 3),
            Pw::Add(13, 15),
            Pw::Mul(8, 16),
            Pw::Sub(13, 12),
            Pw::Mul(10, 1),
            Pw::Mul(19, 12),
            Pw::Mul(20, 18),
            Pw::Mul(21, 17),
            Pw::Add(12, 22),
            Pw::Mul(0, 2),
            Pw::Mul(24, 23),
        ],
        output: 25,
    };
    let up_dag = PointwiseDAG {
        n_inputs: total_inputs,
        ops: vec![
            Pw::LoadInput(0),
            Pw::LoadInput(gate_slot),
            Pw::Mul(1, 1),
            Pw::Mul(2, 1),
            Pw::Const(0.044715f32.to_bits()),
            Pw::Mul(4, 3),
            Pw::Add(1, 5),
            Pw::Const(0.797_884_6_f32.to_bits()),
            Pw::Mul(7, 6),
            Pw::Const(2.0f32.to_bits()),
            Pw::Mul(9, 8),
            Pw::Sigmoid(10),
            Pw::Mul(1, 11),
            Pw::Mul(0, 12),
        ],
        output: 13,
    };
    (gate_dag, up_dag)
}

/// Absorb single-consumer pointwise chains (unary, binary, and broadcast) and
/// output relayouts (`Transpose`, bijective `Permute`, and GEMV `CacheWrite`)
/// into a preceding matmul, implicit-GEMM conv2d, Winograd output transform,
/// or GEMV. Runtime selection may subsequently use either the scalar or
/// cooperative epilogue implementation.
fn fuse_epilogues(plan: &mut ExecutionPlan) {
    use std::collections::{HashMap, HashSet};
    // Buffers that must keep their producer unchanged: anything the rest
    // of the plan references by buffer ref (user outputs, loss, params,
    // inputs, constants, …). If the contraction's output_buffer is one of
    // these, remapping it to the elementwise op's output buffer would
    // leave the protected buffer unwritten.
    let protected: HashSet<BufferRef> = plan.externally_visible_buffers();

    loop {
        let dispatches = &plan.dispatches;
        let mut producer: HashMap<BufferRef, usize> = HashMap::new();
        let mut read_count: HashMap<BufferRef, usize> = HashMap::new();
        for (i, d) in dispatches.iter().enumerate() {
            producer.insert(d.output_buffer, i);
            for buf in d.read_buffers() {
                *read_count.entry(buf).or_default() += 1;
            }
        }

        // Choose one fusion `(prod_idx, consumer_idx, move_to_consumer, epilogue)`
        // and iterate to a fixed point so chained consumers and updated indices
        // stay consistent.
        let mut found: Option<(usize, usize, bool, MatMulEpilogue)> = None;

        'consumer: for ci in 0..dispatches.len() {
            let consumer = &dispatches[ci];
            if consumer.fusion_barrier || !consumer.extra_outputs.is_empty() {
                continue;
            }

            // Case 1: GEMV → CacheWrite (single-row KV cache write scatter).
            if consumer.shader == ShaderEntry::CacheWrite && consumer.input_buffers.len() == 3 {
                let primary_buf = consumer.input_buffers[0];
                let cache_buf = consumer.output_buffer;
                let pos_buf = consumer.input_buffers[2];
                if !protected.contains(&primary_buf)
                    && read_count.get(&primary_buf).copied().unwrap_or(0) == 1
                    && let Some(&pi) = producer.get(&primary_buf)
                    && pi < ci
                {
                    let prod = &dispatches[pi];
                    let has_scatter = prod
                        .matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.scatter.is_some());
                    let existing_epi_storage = prod
                        .matmul_epilogue
                        .as_ref()
                        .map_or(0, MatMulEpilogue::storage_buffer_count);
                    if matches!(
                        prod.shader,
                        ShaderEntry::MatMulGemv | ShaderEntry::MatMulGemvAdd
                    ) && !has_scatter
                        && prod.matmul_prologue.is_none()
                        && let Some((_, m, n, base_storage)) = epilogue_producer_shape(prod)
                        && m == 1
                        && n.is_multiple_of(4)
                        && base_storage + existing_epi_storage < 8
                        && consumer.params.first().copied() == Some(n)
                        && let Some(&cache_rows) = consumer.params.get(1)
                        && cache_rows > 0
                    {
                        let can_stay_at_prod = producer.get(&pos_buf).is_none_or(|&p| p < pi)
                            && !written_between(dispatches, pos_buf, pi, ci)
                            && !prod.read_buffers().any(|b| b == cache_buf)
                            && !dispatches[pi + 1..ci].iter().any(|d| {
                                d.read_buffers().any(|b| b == cache_buf)
                                    || d.write_buffers().any(|b| b == cache_buf)
                            });
                        let can_move_to_consumer = !can_stay_at_prod
                            && prod
                                .read_buffers()
                                .all(|b| !written_between(dispatches, b, pi, ci));
                        if can_stay_at_prod || can_move_to_consumer {
                            let scatter = Some(IndexMap::cache_write_row(pos_buf, cache_rows));
                            let epilogue = match prod.matmul_epilogue {
                                Some(ref prev) => StoreSlot {
                                    dag: prev.dag.clone(),
                                    inputs: prev.inputs.clone(),
                                    neighbour: prev.neighbour.clone(),
                                    scatter,
                                    paired: None,
                                },
                                None => StoreSlot {
                                    dag: pointwise(1, []),
                                    inputs: vec![],
                                    neighbour: None,
                                    scatter,
                                    paired: None,
                                },
                            };
                            found = Some((pi, ci, !can_stay_at_prod, epilogue));
                            break 'consumer;
                        }
                    }
                }
                continue;
            }

            // Case 1b: MatMul / forward GEMV → RoPE / RoPEDynamic / RoPEPositions / RoPEGrad (neighbour stage).
            if matches!(
                consumer.shader,
                ShaderEntry::RoPE
                    | ShaderEntry::RoPEDynamic
                    | ShaderEntry::RoPEPositions
                    | ShaderEntry::RoPEGrad
            ) && let Some(rope) = RoPEParams::from_words(&consumer.params)
                && rope.head_dim >= 2
                && rope.head_dim.is_multiple_of(2)
                && rope.dim > 0
                && rope.dim.is_multiple_of(rope.head_dim)
            {
                let inverse = consumer.shader == ShaderEntry::RoPEGrad;
                let position = match consumer.shader {
                    ShaderEntry::RoPE | ShaderEntry::RoPEGrad
                        if consumer.input_buffers.len() == 1 =>
                    {
                        Some(RoPEPosition::Static {
                            pos_offset: rope.pos_offset,
                        })
                    }
                    ShaderEntry::RoPEDynamic if consumer.input_buffers.len() == 2 => {
                        Some(RoPEPosition::DynamicOffset {
                            pos_buf: consumer.input_buffers[1],
                            pos_offset: rope.pos_offset,
                        })
                    }
                    ShaderEntry::RoPEPositions if consumer.input_buffers.len() == 2 => {
                        Some(RoPEPosition::PerRow {
                            pos_buf: consumer.input_buffers[1],
                        })
                    }
                    _ => None,
                };
                if let Some(position) = position {
                    let primary_buf = consumer.input_buffers[0];
                    if !protected.contains(&primary_buf)
                        && read_count.get(&primary_buf).copied().unwrap_or(0) == 1
                        && let Some(&pi) = producer.get(&primary_buf)
                        && pi < ci
                    {
                        let prod = &dispatches[pi];
                        let has_neighbour_or_scatter =
                            prod.matmul_epilogue.as_ref().is_some_and(|e| {
                                e.neighbour.is_some() || e.scatter.is_some() || e.paired.is_some()
                            });
                        let existing_epi_storage = prod
                            .matmul_epilogue
                            .as_ref()
                            .map_or(0, StoreSlot::storage_buffer_count);
                        let pos_buf = position.pos_buf();
                        let extra_pos = usize::from(pos_buf.is_some());
                        let stage_footprint = Footprint {
                            row_group: 1,
                            col_group: rope.head_dim,
                        };
                        let eligible_shader = if matches!(
                            prod.shader,
                            ShaderEntry::MatMulGemv | ShaderEntry::MatMulGemvAdd
                        ) {
                            !prod.gemv_int_dot()
                                && prod.matmul_prologue.is_none()
                                && rope.seq == 1
                                && rope.head_dim >= 8
                                && rope.head_dim.is_multiple_of(8)
                        } else if prod.shader.is_matmul() {
                            stage_footprint.fits_tile(64, 64)
                                && !matches!(
                                    prod.kernel,
                                    Kernel::ScalarMatmul(shape)
                                        if !stage_footprint.fits_tile(shape.rows(), shape.cols())
                                )
                        } else {
                            false
                        };
                        if eligible_shader
                            && !has_neighbour_or_scatter
                            && let Some((batch, m, n, base_storage)) = epilogue_producer_shape(prod)
                            && batch == 1
                            && m == rope.seq
                            && n == rope.dim
                            && base_storage + existing_epi_storage + extra_pos
                                <= MAX_STORAGE_BINDINGS
                        {
                            let can_stay_at_prod = pos_buf.is_none_or(|pb| {
                                producer.get(&pb).is_none_or(|&p| p < pi)
                                    && !written_between(dispatches, pb, pi, ci)
                            }) && !dispatches[pi + 1..ci].iter().any(|d| {
                                d.read_buffers().any(|b| b == consumer.output_buffer)
                                    || d.write_buffers().any(|b| b == consumer.output_buffer)
                            });
                            let can_move_to_consumer = !can_stay_at_prod
                                && prod
                                    .read_buffers()
                                    .all(|b| !written_between(dispatches, b, pi, ci));
                            if can_stay_at_prod || can_move_to_consumer {
                                let neighbour = Some(NeighbourStage::RoPE {
                                    head_dim: rope.head_dim,
                                    theta_bits: rope.theta_bits,
                                    position,
                                    inverse,
                                });
                                let epilogue = match prod.matmul_epilogue {
                                    Some(ref prev) => StoreSlot {
                                        dag: prev.dag.clone(),
                                        inputs: prev.inputs.clone(),
                                        neighbour,
                                        scatter: None,
                                        paired: None,
                                    },
                                    None => StoreSlot {
                                        dag: pointwise(1, []),
                                        inputs: vec![],
                                        neighbour,
                                        scatter: None,
                                        paired: None,
                                    },
                                };
                                found = Some((pi, ci, !can_stay_at_prod, epilogue));
                                break 'consumer;
                            }
                        }
                    }
                }
                continue;
            }

            // Case 1c: MatMul → SwiGLUConcatGrad / GeGLUConcatGrad (paired-half store epilogue).
            if matches!(
                consumer.shader,
                ShaderEntry::SwiGLUConcatGrad | ShaderEntry::GeGLUConcatGrad
            ) && consumer.input_buffers.len() == 2
                && consumer.params.len() >= 2
            {
                let gate_up_buf = consumer.input_buffers[0];
                let primary_buf = consumer.input_buffers[1];
                let grad_out_len = consumer.params[0];
                let half_n = consumer.params[1];
                if gate_up_buf != primary_buf
                    && half_n > 0
                    && !protected.contains(&primary_buf)
                    && read_count.get(&primary_buf).copied().unwrap_or(0) == 1
                    && let Some(&pi) = producer.get(&primary_buf)
                    && pi < ci
                {
                    let prod = &dispatches[pi];
                    let has_stage = prod.matmul_epilogue.as_ref().is_some_and(|e| {
                        e.neighbour.is_some() || e.scatter.is_some() || e.paired.is_some()
                    });
                    let existing_inputs =
                        prod.matmul_epilogue.as_ref().map_or(0, |e| e.inputs.len());
                    if prod.shader.is_matmul()
                        && !has_stage
                        && let Some((batch, m, n, base_storage)) = epilogue_producer_shape(prod)
                        && batch == 1
                        && n == half_n
                        && m.checked_mul(n) == Some(grad_out_len)
                        && let Some(wide) = half_n.checked_mul(2)
                        && existing_inputs + 2 <= MAX_EPILOGUE_INPUTS
                        && base_storage + existing_inputs + 2 <= MAX_STORAGE_BINDINGS
                    {
                        let can_stay_at_prod = producer.get(&gate_up_buf).is_none_or(|&p| p < pi)
                            && !written_between(dispatches, gate_up_buf, pi, ci)
                            && !dispatches[pi + 1..ci].iter().any(|d| {
                                d.read_buffers().any(|b| b == consumer.output_buffer)
                                    || d.write_buffers().any(|b| b == consumer.output_buffer)
                            });
                        let can_move_to_consumer = !can_stay_at_prod
                            && prod
                                .read_buffers()
                                .all(|b| !written_between(dispatches, b, pi, ci));
                        if can_stay_at_prod || can_move_to_consumer {
                            let mut epi_inputs = prod
                                .matmul_epilogue
                                .as_ref()
                                .map_or_else(Vec::new, |e| e.inputs.clone());
                            let gate_slot = (epi_inputs.len() + 1) as u8;
                            epi_inputs.push(SlotInput {
                                buf: gate_up_buf,
                                map: IndexMap::row_strided_col(wide, 0),
                            });
                            let up_slot = (epi_inputs.len() + 1) as u8;
                            epi_inputs.push(SlotInput {
                                buf: gate_up_buf,
                                map: IndexMap::row_strided_col(wide, half_n),
                            });
                            let total_inputs = (epi_inputs.len() + 1) as u8;
                            let (mut gate_dag, mut up_dag) =
                                if consumer.shader == ShaderEntry::SwiGLUConcatGrad {
                                    swiglu_concat_grad_dags(gate_slot, up_slot, total_inputs)
                                } else {
                                    geglu_concat_grad_dags(gate_slot, up_slot, total_inputs)
                                };
                            if let Some(ref prev) = prod.matmul_epilogue {
                                gate_dag = gate_dag.compose_shared_input0(&prev.dag, total_inputs);
                                up_dag = up_dag.compose_shared_input0(&prev.dag, total_inputs);
                            }
                            let epilogue = StoreSlot {
                                dag: gate_dag,
                                inputs: epi_inputs,
                                neighbour: None,
                                scatter: Some(IndexMap::row_strided_col(wide, 0)),
                                paired: Some(PairedStore {
                                    dag: up_dag,
                                    offset: half_n,
                                }),
                            };
                            found = Some((pi, ci, !can_stay_at_prod, epilogue));
                            break 'consumer;
                        }
                    }
                }
                continue;
            }

            // Case 2: Contraction → Transpose or bijective Permute (output relayout scatter).
            if matches!(
                consumer.shader,
                ShaderEntry::Transpose | ShaderEntry::Permute
            ) && consumer.input_buffers.len() == 1
            {
                let primary_buf = consumer.input_buffers[0];
                if !protected.contains(&primary_buf)
                    && read_count.get(&primary_buf).copied().unwrap_or(0) == 1
                    && let Some(&pi) = producer.get(&primary_buf)
                    && pi < ci
                {
                    let prod = &dispatches[pi];
                    let has_scatter = prod
                        .matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.scatter.is_some() || e.paired.is_some());
                    if !has_scatter
                        && !matches!(
                            prod.shader,
                            ShaderEntry::MatMulGemv
                                | ShaderEntry::MatMulGemvBT
                                | ShaderEntry::MatMulGemvAdd
                                | ShaderEntry::MatMulGemvBTAdd
                        )
                        && let Some((batch, m, n, _)) = epilogue_producer_shape(prod)
                        && let Some(scatter) = match consumer.shader {
                            ShaderEntry::Transpose => transpose_scatter(consumer, (batch, m, n)),
                            ShaderEntry::Permute => {
                                invert_bijective_permute(&consumer.params, (batch, m, n))
                            }
                            _ => None,
                        }
                    {
                        let can_stay_at_prod = !dispatches[pi + 1..ci].iter().any(|d| {
                            d.read_buffers().any(|b| b == consumer.output_buffer)
                                || d.write_buffers().any(|b| b == consumer.output_buffer)
                        });
                        let can_move_to_consumer = !can_stay_at_prod
                            && prod
                                .read_buffers()
                                .all(|b| !written_between(dispatches, b, pi, ci));
                        if can_stay_at_prod || can_move_to_consumer {
                            let epilogue = match prod.matmul_epilogue {
                                Some(ref prev) => StoreSlot {
                                    dag: prev.dag.clone(),
                                    inputs: prev.inputs.clone(),
                                    neighbour: prev.neighbour.clone(),
                                    scatter: Some(scatter),
                                    paired: None,
                                },
                                None => StoreSlot {
                                    dag: pointwise(1, []),
                                    inputs: vec![],
                                    neighbour: None,
                                    scatter: Some(scatter),
                                    paired: None,
                                },
                            };
                            found = Some((pi, ci, !can_stay_at_prod, epilogue));
                            break 'consumer;
                        }
                    }
                }
                continue;
            }

            // Case 3: Contraction → PointwiseDAG (pre-scatter or post-scatter).
            if consumer.pointwise_storage != crate::schedule::PointwiseStorage::default() {
                continue;
            }
            let Kernel::Pointwise(ref consumer_dag) = consumer.kernel else {
                continue;
            };
            let Some(&consumer_elems) = consumer.params.first() else {
                continue;
            };

            // Try distinct contraction producers feeding `consumer`, preferring
            // the latest producer `pi` so the fused dispatch stays closest to
            // its consumer and naturally absorbs both branches of a residual.
            let mut best: Option<(usize, bool, MatMulEpilogue)> = None;
            let mut seen_bufs = HashSet::new();
            for &primary_buf in &consumer.input_buffers {
                if !seen_bufs.insert(primary_buf) || protected.contains(&primary_buf) {
                    continue;
                }
                let Some(&pi) = producer.get(&primary_buf) else {
                    continue;
                };
                if pi >= ci {
                    continue;
                }
                let slots_reading_primary = consumer
                    .input_buffers
                    .iter()
                    .filter(|&&b| b == primary_buf)
                    .count();
                if read_count.get(&primary_buf).copied().unwrap_or(0) != slots_reading_primary {
                    continue;
                }
                let prod = &dispatches[pi];
                let Some(shape @ (batch, m, n, _)) = epilogue_producer_shape(prod) else {
                    continue;
                };
                let Some(prod_elems) = batch.checked_mul(m).and_then(|v| v.checked_mul(n)) else {
                    continue;
                };
                if prod_elems != consumer_elems {
                    continue;
                }
                let Some(epilogue) =
                    build_fused_epilogue(prod, consumer, consumer_dag, primary_buf, shape)
                else {
                    continue;
                };

                // Determine whether the fused dispatch can stay at `pi` or move
                // down to `ci` without violating any data hazard.
                let can_stay_at_prod = consumer
                    .input_buffers
                    .iter()
                    .copied()
                    .filter(|&b| b != primary_buf)
                    .all(|extra| {
                        producer.get(&extra).is_none_or(|&p| p < pi)
                            && !written_between(dispatches, extra, pi, ci)
                    })
                    && !dispatches[pi + 1..ci].iter().any(|d| {
                        d.read_buffers().any(|b| b == consumer.output_buffer)
                            || d.write_buffers().any(|b| b == consumer.output_buffer)
                    });
                let can_move_to_consumer = !can_stay_at_prod
                    && prod
                        .read_buffers()
                        .all(|b| !written_between(dispatches, b, pi, ci));
                if !can_stay_at_prod && !can_move_to_consumer {
                    continue;
                }
                let move_to_consumer = !can_stay_at_prod;
                if best.as_ref().is_none_or(|entry| pi > entry.0) {
                    best = Some((pi, move_to_consumer, epilogue));
                }
            }

            if let Some((pi, move_to_consumer, epilogue)) = best {
                found = Some((pi, ci, move_to_consumer, epilogue));
                break 'consumer;
            }
        }

        let Some((pi, ci, move_to_consumer, epilogue)) = found else {
            break;
        };

        let consumer = &plan.dispatches[ci];
        let displaced = consumer.clone();
        let elem_output = consumer.output_buffer;
        let consumer_requires_full_precision = consumer.requires_full_precision;
        let consumer_is_derivative = consumer.is_derivative;
        let absorbed_origin = consumer.origin.clone();

        let mut fused = plan.dispatches[pi].clone();
        fused.unfused_epilogue.push(UnfusedEpilogueStage {
            prev_epilogue: fused.matmul_epilogue.clone(),
            orig_output_buffer: fused.output_buffer,
            orig_requires_full_precision: fused.requires_full_precision,
            orig_is_derivative: fused.is_derivative,
            displaced,
        });
        let added_neighbour = fused
            .matmul_epilogue
            .as_ref()
            .is_none_or(|e| e.neighbour.is_none())
            && epilogue.neighbour.is_some();
        let neighbour_fp = epilogue.neighbour_footprint();
        fused.matmul_epilogue = Some(epilogue);
        if added_neighbour {
            if matches!(
                fused.shader,
                ShaderEntry::MatMulGemv | ShaderEntry::MatMulGemvAdd
            ) && let Some((_, n, _)) = fused.mnk()
            {
                let cols = fused.gemv_shape().map_or(1, |s| s.column_groups.max(1));
                fused.workgroups = [(n / 8).div_ceil(cols), 1, 1];
            } else if fused.kernel == Kernel::SmallTile
                && let Some(fp) = neighbour_fp
                && !fp.fits_tile(32, 32)
                && let Some((m, n, _)) = fused.mnk()
            {
                fused.kernel = Kernel::Default;
                fused.workgroups = matmul_workgroups(m, n, 64);
            }
        }
        fused.requires_full_precision |= consumer_requires_full_precision;
        fused.is_derivative |= consumer_is_derivative;
        fused.output_buffer = elem_output;
        fused.origin.extend(absorbed_origin);
        if !fused.label.contains(": ")
            && let Some((prefix, _)) = consumer.label.split_once(": ")
        {
            fused.label = format!("{prefix}: {}", fused.label);
        }

        if move_to_consumer {
            plan.dispatches[ci] = fused;
            plan.dispatches.remove(pi);
        } else {
            plan.dispatches[pi] = fused;
            plan.dispatches.remove(ci);
        }
    }
}

/// Absorb single-consumer input relayouts, gathers, paired gated activations,
/// and pointwise prologues into a following dense matrix product, GEMV, or
/// Winograd input transform:
/// 1. Exact 2D `Transpose` on A or F32 B folds into `MatMulAT` / `MatMulBT`
///    (and reverses back to plain `MatMul` if already transposed).
/// 2. `Embedding(indices, F32 table) → MatMul/GEMV` folds into `InputGather::Embedding`.
/// 3. `Permute(x) → MatMul/GEMV/WinogradInputTransform` (including `BroadcastTo`
///    and reshaped/batched `Transpose`) folds into `InputGather::Permute`.
/// 4. `SwiGLUConcat` / `GeGLUConcat → MatMul/GEMV` folds into
///    `InputGather::PairedSlice` + `MatMulPrologue.dag` (zero extra buffers).
/// 5. `PointwiseDAG → MatMul/GEMV` (when opted in via `ContractionFusion`) or
///    `PointwiseDAG` / `Upsample2x → WinogradInputTransform` folds into
///    `MatMulPrologue`.
fn fuse_prologues(plan: &mut ExecutionPlan) {
    use crate::kernels::matmul::Layout;
    use std::collections::{HashMap, HashSet};

    let protected: HashSet<BufferRef> = plan.externally_visible_buffers();

    enum Action {
        FlipLayout {
            pi: usize,
            ci: usize,
            operand_slot: usize,
            src: BufferRef,
            new_layout: Layout,
            m: u32,
            n: u32,
            k: u32,
        },
        AttachGather {
            pi: usize,
            ci: usize,
            src: BufferRef,
            gather: LoadGather<BufferRef>,
        },
        AttachPointwise {
            pi: usize,
            ci: usize,
            src: BufferRef,
            prologue: MatMulPrologue,
        },
    }

    loop {
        let dispatches = &plan.dispatches;
        let mut producer: HashMap<BufferRef, usize> = HashMap::new();
        let mut read_count: HashMap<BufferRef, usize> = HashMap::new();
        for (i, d) in dispatches.iter().enumerate() {
            producer.insert(d.output_buffer, i);
            for buf in d.read_buffers() {
                *read_count.entry(buf).or_default() += 1;
            }
        }

        let mut action: Option<Action> = None;

        for (ci, c) in dispatches.iter().enumerate() {
            if c.fusion_barrier
                || c.contraction_fusion.unfuse_prologue
                || c.horizontal_batch >= 2
                || !c.extra_outputs.is_empty()
            {
                continue;
            }

            // WinogradInputTransform consumer: Upsample2x, Permute, and PointwiseDAG prologues.
            if c.shader == ShaderEntry::WinogradInputTransform
                && matches!(c.kernel, Kernel::Default | Kernel::WinogradTransform(_))
                && c.params.len() >= 8
            {
                let (batch, in_c, in_h, in_w) =
                    (c.params[0], c.params[1], c.params[2], c.params[3]);
                let Some(spatial) = in_h.checked_mul(in_w) else {
                    continue;
                };
                let Some(total) = batch.checked_mul(in_c).and_then(|v| v.checked_mul(spatial))
                else {
                    continue;
                };
                let Some(&a_buf) = c.input_buffers.first() else {
                    continue;
                };
                if protected.contains(&a_buf) || read_count.get(&a_buf).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let Some(&pi) = producer.get(&a_buf) else {
                    continue;
                };
                if pi >= ci {
                    continue;
                }
                let p = &dispatches[pi];
                if p.fusion_barrier {
                    continue;
                }

                let has_gather = c
                    .matmul_prologue
                    .as_ref()
                    .is_some_and(|pr| pr.gather.is_some());
                if !has_gather
                    && p.shader == ShaderEntry::Upsample2x
                    && p.input_buffers.len() == 1
                    && p.params.len() >= 4
                    && p.params[0] == batch
                    && p.params[1] == in_c
                    && p.params[2].checked_mul(2) == Some(in_h)
                    && p.params[3].checked_mul(2) == Some(in_w)
                    && !written_between(dispatches, p.input_buffers[0], pi, ci)
                {
                    action = Some(Action::AttachGather {
                        pi,
                        ci,
                        src: p.input_buffers[0],
                        gather: LoadGather::new(IndexMap::upsample_2x(p.params[2], p.params[3])),
                    });
                    break;
                }

                if !has_gather
                    && p.shader == ShaderEntry::Permute
                    && p.input_buffers.len() == 1
                    && p.params.len() >= 8
                    && p.params[0] == total
                    && !written_between(dispatches, p.input_buffers[0], pi, ci)
                {
                    let (d1, d2, d3) = (p.params[1], p.params[2], p.params[3]);
                    if let Some(inner) = d1.checked_mul(d2).and_then(|v| v.checked_mul(d3))
                        && inner > 0
                        && total.is_multiple_of(inner)
                    {
                        action = Some(Action::AttachGather {
                            pi,
                            ci,
                            src: p.input_buffers[0],
                            gather: LoadGather::new(IndexMap::permute(
                                &[total / inner, d1, d2, d3],
                                &[p.params[4], p.params[5], p.params[6], p.params[7]],
                            )),
                        });
                        break;
                    }
                }

                if c.matmul_prologue.is_none()
                    && p.pointwise_storage == crate::schedule::PointwiseStorage::default()
                    && let Kernel::Pointwise(ref p_dag) = p.kernel
                    && !p.input_buffers.is_empty()
                    && p.params.first().copied() == Some(total)
                    && !p
                        .input_buffers
                        .iter()
                        .any(|&b| written_between(dispatches, b, pi, ci))
                    && let Some((primary_in, prologue)) =
                        build_pointwise_prologue(p, p_dag, in_c, spatial, batch == 1, 2)
                {
                    action = Some(Action::AttachPointwise {
                        pi,
                        ci,
                        src: primary_in,
                        prologue,
                    });
                    break;
                }
                continue;
            }

            let is_gemv = matches!(
                c.shader,
                ShaderEntry::MatMulGemv
                    | ShaderEntry::MatMulGemvBT
                    | ShaderEntry::MatMulGemvAdd
                    | ShaderEntry::MatMulGemvBTAdd
            );
            if (!c.shader.is_matmul() && !is_gemv)
                || c.use_coop()
                || c.gemv_rmsnorm.is_some()
                || (is_gemv
                    && c.matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.neighbour.is_some()))
                || !matches!(
                    c.kernel,
                    Kernel::Default
                        | Kernel::SmallTile
                        | Kernel::ScalarMatmul(_)
                        | Kernel::Gemv { .. }
                )
            {
                continue;
            }

            if let Some(product) = c.product() {
                let (m, n, k) = (product.m, product.n, product.k);

                // Pattern 1a: exact 2D Transpose on A -> flip Plain <-> TransposedA.
                if c.matmul_prologue.is_none()
                    && let Some(&a_buf) = c.input_buffers.first()
                    && !protected.contains(&a_buf)
                    && read_count.get(&a_buf).copied().unwrap_or(0) == 1
                    && let Some(&pi) = producer.get(&a_buf)
                    && pi < ci
                {
                    let p = &dispatches[pi];
                    if p.shader == ShaderEntry::Transpose
                        && !p.fusion_barrier
                        && p.workgroups[2] == 1
                        && p.input_buffers.len() == 1
                        && p.params.len() >= 2
                    {
                        let src = p.input_buffers[0];
                        let new_layout = match (product.layout, p.params[0], p.params[1]) {
                            (Layout::Plain, tm, tn) if tm == k && tn == m => {
                                Some(Layout::TransposedA)
                            }
                            (Layout::PlainAdd, tm, tn) if tm == k && tn == m => {
                                Some(Layout::TransposedAAdd)
                            }
                            (Layout::TransposedA, tm, tn) if tm == m && tn == k => {
                                Some(Layout::Plain)
                            }
                            (Layout::TransposedAAdd, tm, tn) if tm == m && tn == k => {
                                Some(Layout::PlainAdd)
                            }
                            _ => None,
                        };
                        if let Some(new_layout) = new_layout
                            && !written_between(dispatches, src, pi, ci)
                        {
                            action = Some(Action::FlipLayout {
                                pi,
                                ci,
                                operand_slot: 0,
                                src,
                                new_layout,
                                m,
                                n,
                                k,
                            });
                            break;
                        }
                    }
                }

                // Pattern 1b: exact 2D Transpose on F32 B -> flip Plain <-> TransposedB.
                if c.weight_format == WeightFormat::F32
                    && let Some(&b_buf) = c.input_buffers.get(1)
                    && !protected.contains(&b_buf)
                    && read_count.get(&b_buf).copied().unwrap_or(0) == 1
                    && let Some(&pi) = producer.get(&b_buf)
                    && pi < ci
                {
                    let p = &dispatches[pi];
                    if p.shader == ShaderEntry::Transpose
                        && !p.fusion_barrier
                        && p.workgroups[2] == 1
                        && p.input_buffers.len() == 1
                        && p.params.len() >= 2
                    {
                        let src = p.input_buffers[0];
                        let new_layout = match (product.layout, p.params[0], p.params[1]) {
                            (Layout::Plain, tm, tn) if tm == n && tn == k => {
                                Some(Layout::TransposedB)
                            }
                            (Layout::PlainAdd, tm, tn) if tm == n && tn == k => {
                                Some(Layout::TransposedBAdd)
                            }
                            (Layout::TransposedB, tm, tn) if tm == k && tn == n => {
                                Some(Layout::Plain)
                            }
                            (Layout::TransposedBAdd, tm, tn) if tm == k && tn == n => {
                                Some(Layout::PlainAdd)
                            }
                            _ => None,
                        };
                        if let Some(new_layout) = new_layout
                            && !written_between(dispatches, src, pi, ci)
                        {
                            action = Some(Action::FlipLayout {
                                pi,
                                ci,
                                operand_slot: 1,
                                src,
                                new_layout,
                                m,
                                n,
                                k,
                            });
                            break;
                        }
                    }
                }
            }

            // Patterns 2, 3, 3b, 4 require a non-transposed A operand and no existing prologue.
            let (m, k, base_storage) = if let Some(product) = c.product() {
                if matches!(product.layout, Layout::TransposedA | Layout::TransposedAAdd) {
                    continue;
                }
                (
                    product.m,
                    product.k,
                    if product.layout.has_addend() { 4 } else { 3 },
                )
            } else if is_gemv {
                let Some((m, _n, k)) = c.mnk() else {
                    continue;
                };
                if m != 1 {
                    continue;
                }
                if matches!(
                    c.shader,
                    ShaderEntry::MatMulGemvBT | ShaderEntry::MatMulGemvBTAdd
                ) && !k.is_multiple_of(4)
                {
                    continue;
                }
                let base = if matches!(
                    c.shader,
                    ShaderEntry::MatMulGemvAdd | ShaderEntry::MatMulGemvBTAdd
                ) {
                    4
                } else {
                    3
                };
                (m, k, base)
            } else {
                continue;
            };

            if c.matmul_prologue.is_some() {
                continue;
            }
            let Some(&a_buf) = c.input_buffers.first() else {
                continue;
            };
            if protected.contains(&a_buf) || read_count.get(&a_buf).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(&pi) = producer.get(&a_buf) else {
                continue;
            };
            if pi >= ci {
                continue;
            }
            let p = &dispatches[pi];
            if p.fusion_barrier {
                continue;
            }

            let epilogue_storage = c
                .matmul_epilogue
                .as_ref()
                .map_or(0, MatMulEpilogue::storage_buffer_count);

            // Pattern 2: Embedding(indices, F32 table) -> indirect IndexMap::embedding.
            if p.shader == ShaderEntry::Embedding
                && p.weight_format == WeightFormat::F32
                && p.input_buffers.len() == 2
                && p.params.len() >= 3
                && p.params[0] == m
                && p.params[1] == k
                && p.params[2] > 0
                && base_storage + epilogue_storage < MAX_STORAGE_BINDINGS
            {
                let indices_buf = p.input_buffers[0];
                let table_buf = p.input_buffers[1];
                if !written_between(dispatches, indices_buf, pi, ci)
                    && !written_between(dispatches, table_buf, pi, ci)
                {
                    action = Some(Action::AttachGather {
                        pi,
                        ci,
                        src: table_buf,
                        gather: LoadGather::new(IndexMap::embedding(indices_buf, p.params[2])),
                    });
                    break;
                }
            }

            // Pattern 3: Permute (including BroadcastTo) or reshaped Transpose -> IndexMap::permute.
            if p.input_buffers.len() == 1
                && !written_between(dispatches, p.input_buffers[0], pi, ci)
                && let Some(mk) = m.checked_mul(k)
            {
                let gather = if p.shader == ShaderEntry::Permute && p.params.len() >= 8 {
                    let total = p.params[0];
                    let (d1, d2, d3) = (p.params[1], p.params[2], p.params[3]);
                    let inner = d1.checked_mul(d2).and_then(|v| v.checked_mul(d3));
                    match inner {
                        Some(inner) if total == mk && inner > 0 && total.is_multiple_of(inner) => {
                            Some(LoadGather::new(IndexMap::permute(
                                &[total / inner, d1, d2, d3],
                                &[p.params[4], p.params[5], p.params[6], p.params[7]],
                            )))
                        }
                        _ => None,
                    }
                } else if p.shader == ShaderEntry::Transpose && p.params.len() >= 2 {
                    let (t_m, t_n, t_batch) = (p.params[0], p.params[1], p.workgroups[2]);
                    let elems = t_batch.checked_mul(t_m).and_then(|v| v.checked_mul(t_n));
                    match (elems, t_m.checked_mul(t_n)) {
                        (Some(e), Some(plane)) if e == mk && t_m > 0 && t_n > 0 && t_batch > 0 => {
                            Some(LoadGather::new(IndexMap::permute(
                                &[1, t_batch, t_n, t_m],
                                &[0, plane, 1, t_n],
                            )))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(gather) = gather {
                    action = Some(Action::AttachGather {
                        pi,
                        ci,
                        src: p.input_buffers[0],
                        gather,
                    });
                    break;
                }
            }

            // Pattern 3b: SwiGLUConcat / GeGLUConcat -> paired_slice + PointwiseDAG (0 extra buffers).
            if matches!(
                p.shader,
                ShaderEntry::SwiGLUConcat | ShaderEntry::GeGLUConcat
            ) && p.pointwise_storage == crate::schedule::PointwiseStorage::default()
                && !p.input_buffers.is_empty()
                && p.params.len() >= 2
                && m.checked_mul(k) == Some(p.params[0])
                && p.params[1] == k
                && let Some(stride) = k.checked_mul(2)
                && !written_between(dispatches, p.input_buffers[0], pi, ci)
            {
                let dag = if p.shader == ShaderEntry::SwiGLUConcat {
                    pointwise(2, [Pw::Silu(0), Pw::Mul(2, 1)])
                } else {
                    let mut ops = gelu_ops(0, 2).to_vec();
                    ops.push(Pw::Mul(10, 1));
                    pointwise(2, ops)
                };
                action = Some(Action::AttachPointwise {
                    pi,
                    ci,
                    src: p.input_buffers[0],
                    prologue: LoadSlot {
                        inputs: Vec::new(),
                        dag: Some(dag),
                        gather: Some(LoadGather::paired(stride, k)),
                    },
                });
                break;
            }

            // Pattern 4: PointwiseDAG producer on A -> MatMulPrologue.dag
            // (recomputed per output tile; opted into via ContractionFusion).
            if c.contraction_fusion.fuse_pointwise_prologue
                && p.pointwise_storage == crate::schedule::PointwiseStorage::default()
                && let Kernel::Pointwise(ref p_dag) = p.kernel
                && !p.input_buffers.is_empty()
                && p.params.first().copied() == m.checked_mul(k)
                && !p
                    .input_buffers
                    .iter()
                    .any(|&b| written_between(dispatches, b, pi, ci))
                && let Some((primary_in, prologue)) =
                    build_pointwise_prologue(p, p_dag, m, k, true, base_storage + epilogue_storage)
            {
                action = Some(Action::AttachPointwise {
                    pi,
                    ci,
                    src: primary_in,
                    prologue,
                });
                break;
            }
        }

        let Some(action) = action else {
            break;
        };

        match action {
            Action::FlipLayout {
                pi,
                ci,
                operand_slot,
                src,
                new_layout,
                m,
                n,
                k,
            } => {
                let prod_origin = plan.dispatches[pi].origin.clone();
                let prod_fp = plan.dispatches[pi].requires_full_precision;
                let prod_deriv = plan.dispatches[pi].is_derivative;
                let c = &mut plan.dispatches[ci];
                c.shader = new_layout.entry_ref().clone();
                c.params = new_layout.params_words(m, n, k);
                c.input_buffers[operand_slot] = src;
                if c.kernel == Kernel::SmallTile
                    && matches!(new_layout, Layout::TransposedAAdd | Layout::TransposedBAdd)
                {
                    c.kernel = Kernel::Default;
                    c.workgroups = matmul_workgroups(m, n, 64);
                }
                c.origin.extend(prod_origin);
                c.requires_full_precision |= prod_fp;
                c.is_derivative |= prod_deriv;
                plan.dispatches.remove(pi);
            }
            Action::AttachGather {
                pi,
                ci,
                src,
                gather,
            } => {
                let displaced = plan.dispatches[pi].clone();
                let prod_origin = displaced.origin.clone();
                let prod_fp = displaced.requires_full_precision;
                let prod_deriv = displaced.is_derivative;
                let c = &mut plan.dispatches[ci];
                c.unfused_prologue.push(UnfusedPrologueStage {
                    prev_prologue: c.matmul_prologue.clone(),
                    orig_input_a: c.input_buffers[0],
                    orig_requires_full_precision: c.requires_full_precision,
                    orig_is_derivative: c.is_derivative,
                    displaced,
                    requested: c.contraction_fusion.fuse_pointwise_prologue,
                });
                c.input_buffers[0] = src;
                match c.matmul_prologue {
                    Some(ref mut prev) => prev.gather = Some(gather),
                    None => {
                        c.matmul_prologue = Some(LoadSlot {
                            inputs: Vec::new(),
                            dag: None,
                            gather: Some(gather),
                        });
                    }
                }
                c.origin.extend(prod_origin);
                c.requires_full_precision |= prod_fp;
                c.is_derivative |= prod_deriv;
                plan.dispatches.remove(pi);
            }
            Action::AttachPointwise {
                pi,
                ci,
                src,
                prologue,
            } => {
                let displaced = plan.dispatches[pi].clone();
                let prod_origin = displaced.origin.clone();
                let prod_fp = displaced.requires_full_precision;
                let prod_deriv = displaced.is_derivative;
                let c = &mut plan.dispatches[ci];
                c.unfused_prologue.push(UnfusedPrologueStage {
                    prev_prologue: c.matmul_prologue.clone(),
                    orig_input_a: c.input_buffers[0],
                    orig_requires_full_precision: c.requires_full_precision,
                    orig_is_derivative: c.is_derivative,
                    displaced,
                    requested: c.contraction_fusion.fuse_pointwise_prologue,
                });
                c.input_buffers[0] = src;
                c.matmul_prologue = Some(prologue);
                c.origin.extend(prod_origin);
                c.requires_full_precision |= prod_fp;
                c.is_derivative |= prod_deriv;
                plan.dispatches.remove(pi);
            }
        }
    }
}

/// Convert a single-consumer `Kernel::Pointwise` producer on A (`[m, k]` or
/// batched NCHW `[batch, in_c, spatial]`) into `(primary_a_buf, LoadSlot)`.
fn build_pointwise_prologue(
    prod: &Dispatch,
    dag: &PointwiseDAG,
    m: u32,
    k: u32,
    allow_per_row: bool,
    used_storage: usize,
) -> Option<(BufferRef, MatMulPrologue)> {
    let primary = *prod.input_buffers.first()?;
    let (rewritten_dag, inputs) = rewrite_pointwise_for_slot(
        slot::SlotSite::Load,
        dag,
        &prod.input_buffers,
        primary,
        Vec::new(),
        MAX_PROLOGUE_INPUTS,
        used_storage,
        (if allow_per_row { 1 } else { 2 }, m, k, false),
    )?;
    Some((
        primary,
        LoadSlot {
            inputs,
            dag: Some(rewritten_dag),
            gather: None,
        },
    ))
}

/// A pointwise DAG over `n_inputs` loads followed by `ops`, whose operand
/// indices count the loads first. The last op is the output.
fn pointwise(n_inputs: u8, ops: impl IntoIterator<Item = Pw>) -> PointwiseDAG {
    let mut all: Vec<Pw> = (0..n_inputs).map(Pw::LoadInput).collect();
    all.extend(ops);
    PointwiseDAG {
        n_inputs,
        output: (all.len() - 1) as u16,
        ops: all,
    }
}

/// Tanh-form GELU of value `x`, appended to a DAG whose next value index is
/// `next`: 0.5·x·(1 + tanh(u)) = x·sigmoid(2u), u = √(2/π)·(x + 0.044715·x³).
/// The sigmoid spelling does not cancel to zero for negative x.
fn gelu_ops(x: u16, next: u16) -> [Pw; 9] {
    let n = next;
    [
        Pw::Mul(x, x),                    // n   = x²
        Pw::Mul(n, x),                    // n+1 = x³
        Pw::const_f32(0.044715),          // n+2
        Pw::Mul(n + 1, n + 2),            // n+3 = 0.044715·x³
        Pw::Add(x, n + 3),                // n+4 = x + 0.044715·x³
        Pw::const_f32(2.0 * 0.797_884_6), // n+5 = 2·√(2/π)
        Pw::Mul(n + 4, n + 5),            // n+6 = 2u
        Pw::Sigmoid(n + 6),               // n+7
        Pw::Mul(x, n + 7),                // n+8 = gelu(x)
    ]
}

/// Exact GELU as its decomposition computes it: `(x/2) · (1 + erf(x/√2))`.
fn gelu_erf_ops(x: u16, next: u16) -> [Pw; 8] {
    let n = next;
    [
        Pw::const_f32(std::f32::consts::FRAC_1_SQRT_2), // n
        Pw::Mul(x, n),                                  // n+1 = x/√2
        Pw::Erf(n + 1),                                 // n+2
        Pw::const_f32(1.0),                             // n+3
        Pw::Add(n + 2, n + 3),                          // n+4 = 1 + erf
        Pw::const_f32(0.5),                             // n+5
        Pw::Mul(x, n + 5),                              // n+6 = x/2
        Pw::Mul(n + 6, n + 4),                          // n+7 = gelu(x)
    ]
}

const MAX_COMPUTE_WORKGROUPS_PER_DIMENSION: u32 = 65_535;

/// Conservative launch domain shared by automatic promotion and tuning.
/// A supported matrix shape does not imply a larger dispatch-axis limit.
pub(crate) fn workgroups_within_portable_limits(workgroups: [u32; 3]) -> bool {
    workgroups
        .into_iter()
        .all(|count| count > 0 && count <= MAX_COMPUTE_WORKGROUPS_PER_DIMENSION)
}

/// Reserve complete cooperative output tiles without wrapping shader indices
/// or host byte counts. In particular, a valid 4 GiB allocation is not zero.
pub(crate) fn cooperative_output_bytes(m: u32, n: u32, batch: u32, tile: u32) -> Option<usize> {
    let rows = m.div_ceil(tile).checked_mul(tile)?;
    let cols = n.div_ceil(tile).checked_mul(tile)?;
    let elements = rows.checked_mul(cols)?.checked_mul(batch)?;
    usize::try_from(elements).ok()?.checked_mul(4)
}

#[cfg(test)]
mod dispatch_limits {
    use super::{cooperative_output_bytes, workgroups_within_portable_limits};

    #[test]
    fn cooperative_padding_checks_shader_and_host_extents() {
        assert_eq!(cooperative_output_bytes(65, 272, 1, 32), Some(96 * 288 * 4));
        assert_eq!(
            cooperative_output_bytes(32_767, 32_768, 1, 32),
            usize::try_from(1_u64 << 32).ok(),
        );
        assert_eq!(cooperative_output_bytes(65_535, 65_536, 1, 32), None);
        assert_eq!(cooperative_output_bytes(32, 32, u32::MAX, 32), None);
    }

    #[test]
    fn every_axis_must_be_nonzero_and_within_the_portable_limit() {
        assert!(workgroups_within_portable_limits([65_535; 3]));
        for axis in 0..3 {
            for count in [0, 65_536, u32::MAX] {
                let mut grid = [1; 3];
                grid[axis] = count;
                assert!(!workgroups_within_portable_limits(grid));
            }
        }
    }
}

/// Tile a one-dimensional dispatch across X and Y within the portable limit.
/// The kernel flattens the two-dimensional grid back into `groups` logical
/// workgroups.
pub(crate) fn linear_grid(groups: u32) -> [u32; 3] {
    let y = groups.div_ceil(MAX_COMPUTE_WORKGROUPS_PER_DIMENSION).max(1);
    [groups.div_ceil(y).max(1), y, 1]
}

pub(crate) fn gemv_workgroups(n: u32, shape: crate::codegen::GemvShape) -> [u32; 3] {
    [(n / 4).div_ceil(shape.column_groups), 1, 1]
}

pub(crate) fn row_gemv_workgroups(n: u32) -> [u32; 3] {
    // Large vocabularies can exceed the portable X workgroup limit. Spread
    // rows over Y as well; the kernel flattens the actual dispatch grid.
    let y = n.div_ceil(65_535).max(1);
    [n.div_ceil(y), y, 1]
}

pub(crate) fn matmul_workgroups(m: u32, n: u32, tile: u32) -> [u32; 3] {
    matmul_workgroups_rect(m, n, tile, tile)
}

pub(crate) fn matmul_workgroups_rect(m: u32, n: u32, row_tile: u32, col_tile: u32) -> [u32; 3] {
    let columns = n.div_ceil(col_tile);
    assert!(
        columns <= MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
        "matmul needs {columns} workgroups on X, exceeding the portable limit"
    );
    let rows = m.div_ceil(row_tile);
    let depth = rows.div_ceil(MAX_COMPUTE_WORKGROUPS_PER_DIMENSION).max(1);
    assert!(
        depth <= MAX_COMPUTE_WORKGROUPS_PER_DIMENSION,
        "matmul needs {depth} workgroup layers, exceeding the portable limit"
    );
    let height = rows.div_ceil(depth);
    debug_assert!(height <= MAX_COMPUTE_WORKGROUPS_PER_DIMENSION);
    [columns, height, depth]
}

#[cfg(test)]
mod row_reduction {
    #[test]
    fn splits_only_tall_narrow_row_reductions() {
        // 12544 x 64 is the ResNet stem bias reduction: 2 column groups.
        assert_eq!(super::Compiler::row_reduction_splits(12544, 64), 128);
        assert_eq!(super::Compiler::row_reduction_splits(3136, 64), 49);
        // Few rows, and matrices wide enough to fill the launch, stay one reduction.
        assert_eq!(super::Compiler::row_reduction_splits(32, 64), 1);
        assert_eq!(super::Compiler::row_reduction_splits(10_000, 4096), 1);
    }
}

struct Compiler<'a> {
    graph: &'a Graph,
    plan: ExecutionPlan,
    /// Map from NodeId → BufferRef for each node's output.
    node_buffers: HashMap<NodeId, BufferRef>,
    options: CompileOptions,
    /// Capabilities of the GPU this plan is being compiled for. Flash
    /// attention selection is plan-time (unlike ordinary matmul selection),
    /// so this must be the eventual session's target rather than global state.
    coop_caps: crate::codegen::CoopCaps,
    shared_memory_bytes: u32,
    /// Reduced-input attention backward is deliberately separate
    /// from device capability: availability does not imply adequate gradient
    /// accuracy.
    allow_reduced_precision_attention_backward: bool,
    /// Fused GradKV: maps fwd_node → pending, pre-allocated dV buffer.
    /// Allocate GradV's destination before any Identity/reshape views alias
    /// it. GradK writes both gradients; GradV emits no separate dispatch.
    pending_grad_v_buffers: HashMap<NodeId, BufferRef>,
    attention_row_dots: HashMap<(BufferRef, BufferRef, u32, u32), BufferRef>,
    /// GroupNorm backward statistics per input, grouping and epsilon,
    /// shared by the input and weight/bias gradients.
    group_norm_grad_stats: HashMap<(NodeId, [u32; 4], u32), BufferRef>,
}

// The emitter lives in `compile/emit.rs`: graph traversal that turns nodes
// into dispatches, kept apart from the plan and option types it writes.
mod emit;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;
    use crate::kernels::attention_grad::{self, AttentionGrad, Operands, Part, Path};

    const COOP_F16: Path = Path::Cooperative(Operands::F16);
    const COOP_F32: Path = Path::Cooperative(Operands::F32);

    fn grad(part: Part, path: Path) -> ShaderEntry {
        ShaderEntry::AttentionGrad(AttentionGrad::new(part, path))
    }

    #[test]
    fn f16_attention_respects_explicit_full_precision_forward() {
        let path = Path::Cooperative(Operands::F16);
        for (protected, prefer_f16) in [(false, true), (true, true), (false, false), (true, false)]
        {
            let mut graph = Graph::new();
            let q = graph.parameter("q", &[33, 64]);
            let k = graph.parameter("k", &[33, 64]);
            let v = graph.parameter("v", &[33, 64]);
            let qw = graph.parameter("qw", &[33, 256]);
            let kw = graph.parameter("kw", &[33, 256]);
            let vw = graph.parameter("vw", &[33, 256]);
            if protected {
                graph.begin_full_precision_region();
            }
            let y = graph.multi_head_attn(q, k, v, 1, 1, 64, false);
            let wide = graph.multi_head_attn(qw, kw, vw, 1, 1, 256, false);
            let loss = graph.mean_all(y);
            let wide_loss = graph.mean_all(wide);
            let loss = graph.add(loss, wide_loss);
            graph.set_outputs(vec![loss]);
            let graph = crate::autodiff::differentiate(&graph).into_toposort();
            let plan = compile_with_caps(
                &graph,
                &CompileOptions {
                    prefer_attention_grad: Some(if prefer_f16 { path } else { Path::Flash }),
                    flash_backward_coop: prefer_f16,
                    ..Default::default()
                },
                crate::CoopCaps {
                    f16_tile: 16,
                    f16_attention_rows: 16,
                    ..Default::default()
                },
                49_152,
            );
            let count = plan.dispatches.iter().filter(|d| {
                matches!(d.shader, ShaderEntry::AttentionGrad(kernel) if kernel.path == path)
            }).count();
            assert_eq!(count, if protected || !prefer_f16 { 0 } else { 2 });
            // Head 256 exceeds this memory budget and retains F32 derivatives.
            let wide = plan.dispatches.iter().filter(|d| {
                matches!(d.shader, ShaderEntry::AttentionGrad(_)) && d.params[3] == 256
            });
            assert!(wide.into_iter().all(|d| {
                !matches!(d.shader, ShaderEntry::AttentionGrad(kernel) if kernel.path == path)
            }));
        }
    }

    /// `Dispatch::mnk` must agree with the order each contraction shader's
    /// constructor writes into `params`.
    ///
    /// The rule was written out in three places — the horizontal-batch binding,
    /// the cooperative-prologue binding, and the arms of `bind_dispatch` — and
    /// the first two each listed a different subset of the shaders that need it.
    /// This test states the intended mapping in one place: a `MatMulAT` reads
    /// `(m, n, k)` straight out of `params`, and a `MatMul` reads `(m, k, n)` and
    /// swaps.
    ///
    /// This test only covers the shaders its own table names, so it cannot
    /// detect a contraction shader `mnk` forgot — it was written after one was.
    /// The backstop is the `mnk` closure in `bind_dispatch`, which panics naming
    /// the shader; adding a contraction binding without a row in the table fails
    /// loudly the first time any test reaches it.
    #[test]
    fn mnk_matches_the_params_order_each_shader_is_built_with() {
        /// One row: the shader, the `params` it is constructed with, and what
        /// `mnk` must return for that `params`.
        type Case = (ShaderEntry, [u32; 3], (u32, u32, u32));
        let cases: &[Case] = &[
            // A is [M, K], B is [K, N]: params hold (m, k, n).
            (ShaderEntry::MatMul, [10, 20, 30], (10, 30, 20)),
            (ShaderEntry::MatMulGemv, [10, 20, 30], (10, 30, 20)),
            (ShaderEntry::MatMulGemvAdd, [10, 20, 30], (10, 30, 20)),
            (ShaderEntry::FusedMatMulAdd, [10, 20, 30], (10, 30, 20)),
            // A is already [K, M]: params hold (m, n, k) already.
            (ShaderEntry::MatMulAT, [10, 20, 30], (10, 20, 30)),
            (ShaderEntry::MatMulBT, [10, 20, 30], (10, 20, 30)),
            (ShaderEntry::MatMulGemvBT, [10, 20, 30], (10, 20, 30)),
            (ShaderEntry::MatMulGemvBTAdd, [10, 20, 30], (10, 20, 30)),
            (ShaderEntry::FusedMatMulATAdd, [10, 20, 30], (10, 20, 30)),
            (ShaderEntry::FusedMatMulBTAdd, [10, 20, 30], (10, 20, 30)),
            // Block matmuls are per-block tiles with the block count in
            // `params[3]`, so `(m, n, k)` is already in that order.
            (ShaderEntry::BlockMatMul, [10, 20, 30], (10, 20, 30)),
            (ShaderEntry::BlockMatMulAT, [10, 20, 30], (10, 20, 30)),
            (ShaderEntry::BlockMatMulBT, [10, 20, 30], (10, 20, 30)),
        ];

        for &(ref shader, params, want) in cases.iter() {
            let d = Dispatch {
                shader: shader.clone(),
                params: params.to_vec(),
                ..Dispatch::default()
            };
            assert_eq!(
                d.mnk(),
                Some(want),
                "{shader:?}: params are {params:?}, so mnk must be {want:?}"
            );
        }
    }

    /// A dispatch that is not a contraction must not hand back three numbers
    /// from `params` that merely happen to be there.
    #[test]
    fn mnk_is_none_for_a_non_contraction() {
        let d = Dispatch {
            shader: ShaderEntry::LayerNorm,
            params: vec![64, 64, 0],
            ..Dispatch::default()
        };
        assert_eq!(d.mnk(), None);
    }

    /// `params` shorter than three is not a shape.
    #[test]
    fn mnk_is_none_when_params_are_short() {
        for shader in [ShaderEntry::MatMul, ShaderEntry::MatMulAT] {
            let d = Dispatch {
                shader: shader.clone(),
                params: vec![10, 20],
                ..Dispatch::default()
            };
            assert_eq!(d.mnk(), None, "{shader:?} with two params");
        }
    }

    #[test]
    fn attention_value_gradient_views_share_fused_output() {
        let mut g = Graph::new();
        // A flattened V parameter makes autodiff reshape dV before using it.
        // Check two attention nodes so their fused outputs cannot be shared.
        let q = g.parameter("q", &[3, 8]);
        let k = g.parameter("k", &[5, 8]);
        let flat_v = g.parameter("v", &[40]);
        let v = g.reshape(flat_v, &[5, 8]);
        let first = g.multi_head_attn(q, k, v, 2, 2, 4, true);
        let flat_v2 = g.parameter("v2", &[40]);
        let v2 = g.reshape(flat_v2, &[5, 8]);
        let second = g.multi_head_attn(first, k, v2, 2, 2, 4, true);
        let loss = g.sum_all(second);
        g.set_outputs(vec![loss]);
        let backward = crate::autodiff::differentiate(&g);
        let plan = compile(&backward);
        let buffers: HashMap<_, _> = plan.node_buffers.iter().copied().collect();
        let mut checked = 0;
        for node in backward.nodes() {
            if let Op::MultiHeadAttnGradV { fwd_node, .. } = node.op {
                let fused = plan
                    .dispatches
                    .iter()
                    .find(|d| {
                        d.origin.iter().any(|&id| {
                            matches!(backward.node(id).op,
                            Op::MultiHeadAttnGradK { fwd_node: fwd, .. } if fwd == fwd_node)
                        })
                    })
                    .expect("fused dK/dV producer");
                assert_eq!(fused.extra_outputs, vec![buffers[&node.id]]);
                checked += 1;
            }
            if matches!(node.op, Op::Identity | Op::StopGradient) {
                assert_eq!(
                    buffers[&node.id], buffers[&node.inputs[0]],
                    "view {} must alias its input {}",
                    node.id, node.inputs[0]
                );
            }
        }
        assert_eq!(checked, 2);
    }

    #[test]
    fn test_compile_simple() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 784]);
        let w = g.parameter("w", &[784, 128]);
        let y = g.matmul(x, w);
        let h = g.relu(y);
        g.set_outputs(vec![h]);

        let plan = compile(&g);
        assert_eq!(plan.input_buffers.len(), 1);
        assert_eq!(plan.param_buffers.len(), 1);
        assert_eq!(plan.dispatches.len(), 1); // matmul with fused relu epilogue
    }

    #[test]
    fn scheduled_matmul_impl_locks_the_lowered_kernel() {
        use crate::graph::MatmulImpl;

        let mut g = Graph::new();
        let a = g.input("a", &[50, 720]);
        let b = g.parameter("b", &[720, 960]);
        let y = g.matmul(a, b);
        g.set_outputs(vec![y]);
        g.nodes_mut()[y as usize].matmul_impl = Some(MatmulImpl {
            shape: crate::codegen::ScalarMatmulShape {
                tile_size: 64,
                tile_n: 32,
                k_stage: 32,
                interleave_columns: false,
                unroll_k: true,
                vector_fragments: false,
            },
            splits: 1,
        });
        let plan = compile(&g);
        let dispatch = &plan.dispatches[0];
        assert!(dispatch.schedule_locked);
        match dispatch.kernel {
            Kernel::ScalarMatmul(shape) => {
                assert_eq!((shape.rows(), shape.cols(), shape.k_stage), (64, 32, 32));
            }
            ref other => panic!("expected scalar 64x32, got {other:?}"),
        }
        assert_eq!(dispatch.workgroups, [960u32.div_ceil(32), 1, 1]);

        g.nodes_mut()[y as usize].matmul_impl = Some(MatmulImpl {
            shape: crate::codegen::ScalarMatmulShape {
                tile_size: 64,
                tile_n: 0,
                k_stage: 8,
                interleave_columns: false,
                unroll_k: true,
                vector_fragments: false,
            },
            splits: 8,
        });
        let plan = compile(&g);
        assert!(plan.dispatches[0].schedule_locked);
        match plan.dispatches[0].kernel {
            Kernel::SplitMatmul { splits, shape } => {
                assert_eq!(splits, 8);
                assert_eq!((shape.rows(), shape.cols(), shape.k_stage), (64, 64, 8));
            }
            ref other => panic!("expected split-K, got {other:?}"),
        }
        assert_eq!(plan.dispatches[0].workgroups[2], 8);
        assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumRows);
        assert!(!plan.dispatches[1].schedule_locked);

        // K is too short for eight splits, so the single kernel stays locked.
        let mut tiny = Graph::new();
        let a = tiny.input("a", &[3, 33]);
        let b = tiny.parameter("b", &[33, 5]);
        let y = tiny.matmul(a, b);
        tiny.set_outputs(vec![y]);
        tiny.nodes_mut()[y as usize].matmul_impl = Some(MatmulImpl {
            shape: crate::codegen::ScalarMatmulShape {
                tile_size: 64,
                tile_n: 0,
                k_stage: 8,
                interleave_columns: false,
                unroll_k: true,
                vector_fragments: false,
            },
            splits: 8,
        });
        let plan = compile(&tiny);
        assert_eq!(plan.dispatches.len(), 1);
        assert!(plan.dispatches[0].schedule_locked);
        assert!(matches!(
            &plan.dispatches[0].kernel,
            Kernel::ScalarMatmul(shape) if shape.k_stage == 8 && shape.rows() == 64
        ));
    }

    #[test]
    fn cached_block_attention_splits_decode_but_not_batched_prefill() {
        let compile_shape = |block_len: usize| {
            let mut g = Graph::new();
            let head_dim = 8;
            let max_seq = 128;
            let q = g.input("q", &[block_len, head_dim]);
            let k = g.parameter("k", &[max_seq, head_dim]);
            let v = g.parameter("v", &[max_seq, head_dim]);
            let position = g.input_u32("position", &[1]);
            let valid = g.input_u32("valid", &[1]);
            let output =
                g.cached_block_attention(q, k, v, position, valid, 1, 1, head_dim as u32, 0);
            g.set_outputs(vec![output]);
            compile(&g)
        };

        let decode = compile_shape(1);
        assert!(
            decode
                .dispatches
                .iter()
                .any(|dispatch| dispatch.shader == ShaderEntry::CachedBlockAttentionSplit)
        );
        assert!(
            decode
                .dispatches
                .iter()
                .any(|dispatch| dispatch.shader == ShaderEntry::CachedBlockAttentionCombine)
        );

        let prefill = compile_shape(4);
        assert!(
            prefill
                .dispatches
                .iter()
                .any(|dispatch| dispatch.shader == ShaderEntry::CachedBlockAttention)
        );
        assert!(prefill.dispatches.iter().all(|dispatch| !matches!(
            dispatch.shader,
            ShaderEntry::CachedBlockAttentionSplit | ShaderEntry::CachedBlockAttentionCombine
        )));
    }

    #[test]
    fn owned_compile_preserves_constant_plan_data() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 2]);
        let constant = g.constant(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let output = g.add(x, constant);
        g.set_outputs(vec![output]);

        let options = CompileOptions::default();
        let caps = crate::codegen::CoopCaps::default();
        let borrowed = compile_with_caps(&g, &options, caps, 0);
        let owned = compile_owned_with_caps(g.deep_clone(), &options, caps, 0);

        assert_eq!(
            serde_json::to_value(borrowed).unwrap(),
            serde_json::to_value(owned).unwrap(),
        );
        let Op::Constant { data } = g.node(constant).op.clone() else {
            panic!(
                "expected retained source constant, got {:?}",
                g.node(constant).op,
            );
        };
        assert_eq!(data, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_compile_fused() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 784]);
        let w = g.parameter("w", &[784, 128]);
        let y = g.matmul(x, w);
        let h = g.relu(y);
        g.set_outputs(vec![h]);

        let optimized = crate::optimize::optimize(&g);
        let plan = compile(&optimized);
        // MatMul with Relu fused into epilogue (epilogue fusion pass)
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMul);
        assert_eq!(
            plan.dispatches[0].matmul_epilogue.as_ref().unwrap().dag.ops,
            [
                crate::schedule::Pw::LoadInput(0),
                crate::schedule::Pw::Relu(0)
            ]
        );
    }

    #[test]
    fn test_compile_all_unary_ops() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let r = g.relu(x);
        let s = g.sigmoid(x);
        let n = g.neg(x);
        let e = g.exp(x);
        g.set_outputs(vec![r, s, n, e]);

        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 4);
        use crate::schedule::Pw;
        let last_op = |d: &Dispatch| d.pointwise().expect("generated").ops.last().cloned();
        assert_eq!(last_op(&plan.dispatches[0]), Some(Pw::Relu(0)));
        assert_eq!(last_op(&plan.dispatches[1]), Some(Pw::Sigmoid(0)));
        assert_eq!(last_op(&plan.dispatches[2]), Some(Pw::Neg(0)));
        assert_eq!(last_op(&plan.dispatches[3]), Some(Pw::Exp(0)));
        // All unary ops: params = [len, 0, 0, 0]
        for d in &plan.dispatches {
            assert_eq!(d.params[0], 32); // 4*8
            assert_eq!(d.input_buffers.len(), 1);
        }
    }

    #[test]
    fn test_materialize_is_a_distinct_non_fused_dispatch() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 4]);
        let staged = g.materialize(x);
        let first = g.split_a(staged, 2, 3, 1, 1);
        g.set_outputs(vec![first]);

        let optimized = crate::optimize::optimize(&g);
        let plan = compile(&optimized);

        assert_eq!(plan.dispatches.len(), 2);
        let copy = &plan.dispatches[0];
        assert_eq!(copy.shader, ShaderEntry::Generated);
        assert_eq!(copy.params, [8, 0, 0, 0]);
        assert_eq!(copy.workgroups, [1, 1, 1]);
        assert_eq!(copy.input_buffers.len(), 1);
        assert_ne!(copy.input_buffers[0], copy.output_buffer);
        assert!(copy.pointwise().is_some());
        assert!(copy.fusion_barrier);

        let split = &plan.dispatches[1];
        assert_eq!(split.shader, ShaderEntry::SplitA);
        assert_eq!(split.input_buffers, [copy.output_buffer]);

        // A matmul does not take the copy as its epilogue either.
        let mut g = Graph::new();
        let a = g.input("a", &[4, 8]);
        let w = g.parameter("w", &[8, 4]);
        let product = g.matmul(a, w);
        let staged = g.materialize(product);
        g.set_outputs(vec![staged]);

        let plan = compile(&crate::optimize::optimize(&g));

        assert_eq!(plan.dispatches.len(), 2);
        assert!(plan.dispatches[0].matmul_epilogue.is_none());
        assert!(plan.dispatches[1].fusion_barrier);
    }

    #[test]
    fn test_compile_all_binary_ops() {
        let mut g = Graph::new();
        let a = g.input("a", &[4, 8]);
        let b = g.input("b", &[4, 8]);
        let add = g.add(a, b);
        let mul = g.mul(a, b);
        let gt = g.greater(a, b);
        g.set_outputs(vec![add, mul, gt]);

        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 3);
        use crate::schedule::Pw;
        let last_op = |d: &Dispatch| d.pointwise().expect("generated").ops.last().cloned();
        assert_eq!(last_op(&plan.dispatches[0]), Some(Pw::Add(0, 1)));
        assert_eq!(last_op(&plan.dispatches[1]), Some(Pw::Mul(0, 1)));
        assert_eq!(last_op(&plan.dispatches[2]), Some(Pw::Greater(0, 1)));
        for d in &plan.dispatches {
            assert_eq!(d.input_buffers.len(), 2);
            assert_eq!(d.params[0], 32);
        }
    }

    #[test]
    fn test_compile_bias_add() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 128]);
        let b = g.parameter("b", &[128]);
        let out = g.bias_add(x, b);
        g.set_outputs(vec![out]);

        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].params[0], 512); // 4*128
        let dag = plan.dispatches[0].pointwise().expect("broadcast pointwise");
        assert!(dag.ops.contains(&Pw::LoadBroadcast {
            input: 1,
            divisor: 1,
            modulus: 128,
        }));
    }

    #[test]
    fn test_compile_reductions() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let sa = g.sum_all(x);
        let ma = g.mean_all(x);
        g.set_outputs(vec![sa, ma]);

        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 2);
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::SumAll);
        assert_eq!(plan.dispatches[1].shader, ShaderEntry::MeanAll);
        // params = [len, 0, 0, 0]
        for d in &plan.dispatches {
            assert_eq!(d.params[0], 32);
        }
    }

    #[test]
    fn sum_inner_packs_rows_by_width() {
        let mut narrow = Graph::new();
        let input = narrow.input("input", &[100, 9]);
        let output = narrow.sum_inner(input);
        narrow.set_outputs(vec![output]);
        let narrow_plan = compile(&narrow);
        let narrow_dispatch = &narrow_plan.dispatches[0];
        assert_eq!(narrow_dispatch.workgroups, [1, 1, 1]);
        assert_eq!(narrow_dispatch.reduction().unwrap().rows_per_workgroup, 256);

        // Past 32, about 16 elements a lane: 33 takes four lanes, so 64
        // rows share a workgroup; 4096 takes all 256.
        let mut short = Graph::new();
        let input = short.input("input", &[100, 33]);
        let output = short.sum_inner(input);
        short.set_outputs(vec![output]);
        let short_plan = compile(&short);
        let short_dispatch = &short_plan.dispatches[0];
        assert_eq!(short_dispatch.workgroups, [2, 1, 1]);
        assert_eq!(short_dispatch.reduction().unwrap().rows_per_workgroup, 64);

        let mut wide = Graph::new();
        let input = wide.input("input", &[100, 4096]);
        let output = wide.sum_inner(input);
        wide.set_outputs(vec![output]);
        let wide_plan = compile(&wide);
        let wide_dispatch = &wide_plan.dispatches[0];
        assert_eq!(wide_dispatch.workgroups, [100, 1, 1]);
        assert_eq!(wide_dispatch.reduction().unwrap().rows_per_workgroup, 1);

        let mut product = Graph::new();
        let a = product.input("a", &[100, 9]);
        let b = product.input("b", &[100, 9]);
        let terms = product.mul(a, b);
        let output = product.sum_inner(terms);
        product.set_outputs(vec![output]);
        let product_plan = compile(&product);
        assert_eq!(
            product_plan.dispatches.len(),
            1,
            "narrow reductions should fold their pointwise producer"
        );
        let product_kernel = product_plan.dispatches[0].reduction().unwrap();
        assert_eq!(product_kernel.n_per_elem, 2);
    }

    #[test]
    fn unit_column_matmuls_use_exact_inner_kernels() {
        let mut forward = Graph::new();
        let input = forward.input("input", &[100, 3]);
        let ones = forward.constant(vec![1.0; 3], &[3, 1]);
        let output = forward.matmul(input, ones);
        forward.set_outputs(vec![output]);
        let forward_plan = compile(&forward);
        assert_eq!(forward_plan.dispatches.len(), 1);
        let reduction = &forward_plan.dispatches[0];
        assert!(reduction.reduction().is_some());
        assert_eq!(reduction.params[..2], [100, 3]);
        assert_eq!(reduction.input_buffers.len(), 1);

        let mut backward = Graph::new();
        let row_gradient = backward.input("row_gradient", &[100, 1]);
        let ones = backward.constant(vec![1.0; 3], &[3, 1]);
        let output = backward.matmul_bt(row_gradient, ones);
        backward.set_outputs(vec![output]);
        let backward_plan = compile(&backward);
        assert_eq!(backward_plan.dispatches.len(), 1);
        let broadcast = &backward_plan.dispatches[0];
        assert!(broadcast.is_inner_broadcast());
        assert_eq!(broadcast.params, [300, 3, 1, 0]);
        assert_eq!(broadcast.input_buffers.len(), 1);

        let mut non_unit = Graph::new();
        let input = non_unit.input("input", &[100, 3]);
        let weights = non_unit.constant(vec![1.0, 2.0, 1.0], &[3, 1]);
        let output = non_unit.matmul(input, weights);
        non_unit.set_outputs(vec![output]);
        let non_unit_plan = compile(&non_unit);
        assert_eq!(non_unit_plan.dispatches.len(), 1);
        assert_eq!(non_unit_plan.dispatches[0].shader, ShaderEntry::MatMul);
        assert!(non_unit_plan.dispatches[0].reduction().is_none());
    }

    #[test]
    fn sum_inner_gradient_uses_direct_row_broadcast() {
        let mut graph = Graph::new();
        let input = graph.parameter("input", &[513, 16]);
        let rows = graph.sum_inner(input);
        let loss = graph.sum_all(rows);
        graph.set_outputs(vec![loss]);

        let differentiated = crate::autodiff::differentiate(&graph);
        let plan = compile(&differentiated);
        let broadcast = plan
            .dispatches
            .iter()
            .find(|dispatch| {
                dispatch.is_inner_broadcast() && dispatch.params == [513 * 16, 16, 1, 0]
            })
            .expect("sum_inner backward should emit a direct row broadcast");
        assert_eq!(broadcast.workgroups, [33, 1, 1]);
    }

    #[test]
    fn rms_norm_packs_narrow_rows_only() {
        let mut narrow = Graph::new();
        let x = narrow.input("x", &[100, 3]);
        let weight = narrow.input("weight", &[3]);
        let output = narrow.rms_norm(x, weight, 1.0e-6);
        narrow.set_outputs(vec![output]);
        let narrow_plan = compile(&narrow);
        let forward = &narrow_plan.dispatches[0];
        assert_eq!(forward.workgroups, [2, 1, 1]);
        assert_eq!(forward.reduction().unwrap().rows_per_workgroup, 64);

        let mut narrow_grad = Graph::new();
        let dy = narrow_grad.input("dy", &[100, 3]);
        let x = narrow_grad.input("x", &[100, 3]);
        let weight = narrow_grad.input("weight", &[3]);
        let output = narrow_grad.rms_norm_grad_x(dy, x, weight, 1.0e-6);
        narrow_grad.set_outputs(vec![output]);
        let narrow_grad_plan = compile(&narrow_grad);
        let grad_x = &narrow_grad_plan.dispatches[0];
        assert_eq!(grad_x.workgroups, [2, 1, 1]);
        assert_eq!(grad_x.params[3], 4);

        let mut wide = Graph::new();
        let dy = wide.input("dy", &[100, 33]);
        let x = wide.input("x", &[100, 33]);
        let weight = wide.input("weight", &[33]);
        let output = wide.rms_norm_grad_x(dy, x, weight, 1.0e-6);
        wide.set_outputs(vec![output]);
        let wide_plan = compile(&wide);
        assert_eq!(wide_plan.dispatches[0].workgroups, [100, 1, 1]);
        assert_eq!(wide_plan.dispatches[0].params[3], 0);
    }

    #[test]
    fn embedding_dispatch_covers_only_output_elements() {
        let mut f32_graph = Graph::new();
        let indices = f32_graph.input_u32("indices", &[513]);
        let table = f32_graph.input("table", &[17, 3]);
        let output = f32_graph.embedding(indices, table);
        f32_graph.set_outputs(vec![output]);
        let f32_plan = compile(&f32_graph);
        assert_eq!(f32_plan.dispatches[0].shader, ShaderEntry::Embedding);
        assert_eq!(f32_plan.dispatches[0].workgroups, [7, 1, 1]);

        let mut f16_graph = Graph::new();
        let indices = f16_graph.input_u32("indices", &[513]);
        let table = f16_graph.input("table", &[17, 257]);
        let table = f16_graph.to_f16(table);
        let output = f16_graph.embedding_f16(indices, table);
        f16_graph.set_outputs(vec![output]);
        let f16_plan = compile(&f16_graph);
        let embedding = f16_plan
            .dispatches
            .iter()
            .find(|dispatch| dispatch.shader == ShaderEntry::Embedding)
            .unwrap();
        assert_eq!(embedding.workgroups, [516, 1, 1]);
        assert_eq!(embedding.weight_format, WeightFormat::F16);
    }

    #[test]
    fn scatter_add_uses_atomic_path_only_for_large_workloads() {
        let mut small = Graph::new();
        let small_indices = small.input_u32("indices", &[2]);
        let small_src = small.input("src", &[2, 3]);
        let small_output = small.scatter_add(small_indices, small_src, 4);
        small.set_outputs(vec![small_output]);
        let small_plan = compile(&small);
        assert_eq!(small_plan.dispatches.len(), 1);
        assert_eq!(small_plan.dispatches[0].shader, ShaderEntry::ScatterAdd);

        let mut large = Graph::new();
        let large_indices = large.input_u32("indices", &[256]);
        let large_src = large.input("src", &[256, 3]);
        let large_output = large.scatter_add(large_indices, large_src, 4097);
        large.set_outputs(vec![large_output]);
        let large_plan = compile(&large);
        assert_eq!(large_plan.dispatches.len(), 2);
        assert!(large_plan.dispatches[0].is_zero_fill());
        assert_eq!(
            large_plan.dispatches[1].shader,
            ShaderEntry::ScatterAddAtomic
        );
        assert_eq!(large_plan.dispatches[1].workgroups, [3, 1, 1]);
        assert!(
            large_plan.dispatches[1]
                .input_buffers
                .contains(&large_plan.dispatches[1].output_buffer)
        );
    }

    #[test]
    fn gather_reduction_gradient_fuses_row_scaled_atomic_scatter() {
        const SEQ: usize = 1024;
        const VOCAB: usize = 4097;
        const INNER: usize = 16;

        let mut graph = Graph::new();
        let indices = graph.input_u32("indices", &[SEQ]);
        let table = graph.parameter("table", &[VOCAB, INNER]);
        let factors = graph.input("factors", &[SEQ, INNER]);
        let gathered = graph.embedding(indices, table);
        let terms = graph.mul(gathered, factors);
        let rows = graph.sum_inner(terms);
        let row_scale = graph.input("row_scale", &[SEQ, 1]);
        let weighted = graph.mul(rows, row_scale);
        let loss = graph.sum_all(weighted);
        graph.set_outputs(vec![loss]);

        let (plan, _) = crate::train::compile_training_graph(&graph);
        let fused = plan
            .dispatches
            .iter()
            .find(|dispatch| dispatch.is_row_scaled_atomic_scatter())
            .expect("gathered row reduction should fuse its table gradient");
        assert_eq!(
            fused.params,
            [VOCAB as u32 * INNER as u32, SEQ as u32, INNER as u32, 2]
        );
        assert_eq!(fused.workgroups, [4, 1, 1]);
        assert_eq!(fused.input_buffers.len(), 4);
        assert_eq!(fused.input_buffers[3], fused.output_buffer);
        assert!(!plan.dispatches.iter().any(|dispatch| {
            dispatch.is_inner_broadcast()
                && dispatch.params == [SEQ as u32 * INNER as u32, INNER as u32, 1, 0]
        }));

        let zero = plan
            .dispatches
            .iter()
            .find(|dispatch| {
                dispatch.is_zero_fill() && dispatch.output_buffer == fused.output_buffer
            })
            .expect("fused atomic scatter still needs its zeroing pass");
        assert_eq!(zero.input_buffers[0], fused.input_buffers[1]);
    }

    #[test]
    fn wide_gather_reduction_keeps_scalar_atomic_mapping() {
        const SEQ: usize = 256;
        const VOCAB: usize = 4097;
        const INNER: usize = 32;

        let mut graph = Graph::new();
        let indices = graph.input_u32("indices", &[SEQ]);
        let table = graph.parameter("table", &[VOCAB, INNER]);
        let factors = graph.input("factors", &[SEQ, INNER]);
        let gathered = graph.embedding(indices, table);
        let terms = graph.mul(gathered, factors);
        let rows = graph.sum_inner(terms);
        let row_scale = graph.input("row_scale", &[SEQ, 1]);
        let weighted = graph.mul(rows, row_scale);
        let loss = graph.sum_all(weighted);
        graph.set_outputs(vec![loss]);

        let (plan, _) = crate::train::compile_training_graph(&graph);
        let fused = plan
            .dispatches
            .iter()
            .find(|dispatch| dispatch.is_row_scaled_atomic_scatter())
            .expect("gathered row reduction should fuse its table gradient");
        assert_eq!(fused.params[3], 1);
        assert_eq!(fused.workgroups, [(SEQ * INNER).div_ceil(256) as u32, 1, 1]);
    }

    #[test]
    fn test_compile_softmax() {
        let mut g = Graph::new();
        let x = g.input("x", &[100, 10]);
        let sm = g.softmax(x);
        g.set_outputs(vec![sm]);

        let plan = compile(&g);
        // Softmax compiles to 2 Reduction dispatches (max, then
        // sum/normalize). Check that it has the right batch/features params.
        assert_eq!(plan.dispatches.len(), 2);
        assert_eq!(plan.dispatches[0].params[0], 100); // batch/outer
        assert_eq!(plan.dispatches[0].params[1], 10); // features/inner
        for dispatch in &plan.dispatches {
            assert_eq!(dispatch.workgroups, [7, 1, 1]);
            assert_eq!(dispatch.reduction().unwrap().rows_per_workgroup, 16);
        }
    }

    #[test]
    fn pointwise_into_softmax_updates_reduction_epilogue_arity() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 10]);
        let shifted = g.neg(x);
        let sm = g.softmax(shifted);
        g.set_outputs(vec![sm]);

        let plan = compile(&g);
        assert!(!plan.dispatches.is_empty());
        for dispatch in &plan.dispatches {
            if let Some(reduction) = dispatch.reduction()
                && let Some(epilogue) = reduction.epilogue.as_ref()
            {
                assert_eq!(
                    epilogue.dag.n_inputs,
                    reduction.n_per_elem + reduction.n_per_row + epilogue.n_per_col_inputs + 1
                );
            }
        }
    }

    #[test]
    fn test_compile_cross_entropy() {
        let mut g = Graph::new();
        let logits = g.input("logits", &[4, 10]);
        let labels = g.input("labels", &[4, 10]);
        let loss = g.cross_entropy_loss(logits, labels);
        g.set_outputs(vec![loss]);

        let plan = compile(&g);
        // One partial per row, then their sum into the scalar loss.
        assert_eq!(plan.dispatches.len(), 2);
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::CrossEntropyLoss);
        assert_eq!(plan.dispatches[0].workgroups, [4, 1, 1]);
        assert_eq!(plan.dispatches[0].params[0], 4);
        assert_eq!(plan.dispatches[0].params[1], 10);
        assert_eq!(plan.dispatches[0].params[2], 0);
        assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumAll);
        assert_eq!(plan.loss_buffer, Some(plan.dispatches[1].output_buffer));
    }

    #[test]
    fn training_cross_entropy_reuses_fused_logits_grad() {
        let mut g = Graph::new();
        let logits = g.parameter("logits", &[4, 10]);
        let labels = g.input("labels", &[4, 10]);
        let loss = g.cross_entropy_loss(logits, labels);
        g.set_outputs(vec![loss]);

        let (plan, _) = crate::train::compile_training_graph(&g);
        let ce = plan
            .dispatches
            .iter()
            .find(|d| d.shader == ShaderEntry::CrossEntropyLoss)
            .expect("CE forward");
        assert_eq!(ce.params[2], 1, "training CE must write the fused grad");
        let softmax_dispatches = plan
            .dispatches
            .iter()
            .filter(|d| d.reduction().is_some())
            .count();
        assert_eq!(
            softmax_dispatches, 0,
            "fused CE grad should not rebuild softmax"
        );
    }

    #[test]
    fn test_compile_transpose() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let t = g.transpose(x);
        g.set_outputs(vec![t]);

        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::Transpose);
        assert_eq!(plan.dispatches[0].params[0], 4); // m
        assert_eq!(plan.dispatches[0].params[1], 8); // n
    }

    #[test]
    fn horizontal_fuse_packs_same_a_matmuls() {
        let mut dispatches = vec![
            Dispatch {
                shader: ShaderEntry::MatMul,
                workgroups: [2, 2, 1],
                input_buffers: vec![BufferRef(0), BufferRef(1)],
                output_buffer: BufferRef(2),
                params: vec![32, 32, 32, 0],
                ..Default::default()
            },
            Dispatch {
                shader: ShaderEntry::MatMul,
                workgroups: [2, 2, 1],
                input_buffers: vec![BufferRef(0), BufferRef(3)],
                output_buffer: BufferRef(4),
                params: vec![32, 32, 32, 0],
                ..Default::default()
            },
            Dispatch {
                shader: ShaderEntry::MatMul,
                workgroups: [2, 2, 1],
                input_buffers: vec![BufferRef(0), BufferRef(5)],
                output_buffer: BufferRef(6),
                params: vec![32, 32, 32, 0],
                ..Default::default()
            },
        ];
        let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
        groups.push(0..3);
        fuse_horizontal_matmuls(&mut dispatches, &mut groups);
        assert_eq!(dispatches.len(), 1);
        assert_eq!(dispatches[0].horizontal_batch, 3);
        assert_eq!(dispatches[0].workgroups[2], 3);
        assert_eq!(dispatches[0].input_buffers.len(), 4);
        assert_eq!(dispatches[0].extra_outputs.len(), 2);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0], 0..1);
    }

    fn mm_dispatch(a: u32, b: u32, c: u32, wgz: u32, n: u32) -> Dispatch {
        Dispatch {
            shader: ShaderEntry::MatMul,
            workgroups: [2, 2, wgz],
            input_buffers: vec![BufferRef(a), BufferRef(b)],
            output_buffer: BufferRef(c),
            params: vec![32, 32, n, 0],
            ..Default::default()
        }
    }

    #[test]
    fn horizontal_fusion_preserves_precision() {
        let mut dispatches = vec![mm_dispatch(0, 1, 2, 1, 32), mm_dispatch(0, 3, 4, 1, 32)];
        for d in &mut dispatches {
            d.kernel = crate::compile::Kernel::Cooperative;
        }
        dispatches[1].requires_full_precision = true;
        let mut groups = Vec::new();
        groups.push(0..2);

        fuse_horizontal_matmuls(&mut dispatches, &mut groups);

        assert_eq!(dispatches.len(), 1);
        let packed = &dispatches[0];
        assert_eq!(packed.horizontal_batch, 2);
        assert_eq!(packed.workgroups, [2, 2, 2]);
        assert!(packed.use_coop());
        assert!(packed.requires_full_precision);
        assert_eq!(packed.extra_outputs, [BufferRef(4)]);
    }

    #[test]
    fn horizontal_fuse_skips_mismatched_siblings() {
        let cases: &[(&str, Vec<Dispatch>)] = &[
            (
                "different A",
                vec![mm_dispatch(0, 1, 2, 1, 32), mm_dispatch(7, 3, 4, 1, 32)],
            ),
            (
                "different N",
                vec![mm_dispatch(0, 1, 2, 1, 32), mm_dispatch(0, 3, 4, 1, 64)],
            ),
            (
                "tall-split uses Z",
                vec![mm_dispatch(0, 1, 2, 2, 32), mm_dispatch(0, 3, 4, 2, 32)],
            ),
            (
                "fused add has three inputs",
                vec![
                    Dispatch {
                        shader: ShaderEntry::FusedMatMulAdd,
                        workgroups: [2, 2, 1],
                        input_buffers: vec![BufferRef(0), BufferRef(1), BufferRef(7)],
                        output_buffer: BufferRef(2),
                        params: vec![32, 32, 32, 0],
                        ..Default::default()
                    },
                    Dispatch {
                        shader: ShaderEntry::FusedMatMulAdd,
                        workgroups: [2, 2, 1],
                        input_buffers: vec![BufferRef(0), BufferRef(3), BufferRef(8)],
                        output_buffer: BufferRef(4),
                        params: vec![32, 32, 32, 0],
                        ..Default::default()
                    },
                ],
            ),
        ];
        for &(label, ref dispatches) in cases {
            let mut dispatches = dispatches.clone();
            let n = dispatches.len();
            let mut groups: Vec<std::ops::Range<usize>> = Vec::new();
            groups.push(0..n);
            fuse_horizontal_matmuls(&mut dispatches, &mut groups);
            assert_eq!(dispatches.len(), n, "{label} should not pack");
            assert!(
                dispatches.iter().all(|d| d.horizontal_batch < 2),
                "{label} should leave horizontal_batch unset"
            );
        }
    }

    #[test]
    fn horizontal_fuse_packs_mixed_epilogue_and_bare_siblings() {
        let rope64 = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0)],
                output: 0,
            },
            inputs: vec![],
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 64,
                theta_bits: 10000.0f32.to_bits(),
                position: RoPEPosition::Static { pos_offset: 0 },
                inverse: false,
            }),
            scatter: None,
            paired: None,
        };
        let bias = |buf: u32| StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
                output: 2,
            },
            inputs: vec![SlotInput {
                buf: BufferRef(buf),
                map: IndexMap::axis(Coord::Col),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        };

        // 1. GQA cooperative K(RoPE 64, 64-col tile) + V(bare, 32-col tile) packs
        //    in either input order and inherits the widened 64-col grid.
        for v_first in [false, true] {
            let mut k = Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [3, 4, 1], // ceil(192/64)=3, ceil(128/32)=4
                input_buffers: vec![BufferRef(0), BufferRef(1)],
                output_buffer: BufferRef(2),
                params: vec![128, 576, 192, 0],
                matmul_epilogue: Some(rope64.clone()),
                ..Default::default()
            };
            let v = Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [6, 4, 1], // ceil(192/32)=6, ceil(128/32)=4
                input_buffers: vec![BufferRef(0), BufferRef(3)],
                output_buffer: BufferRef(4),
                params: vec![128, 576, 192, 0],
                ..Default::default()
            };
            k.label = "K".into();
            let mut dispatches = if v_first { vec![v, k] } else { vec![k, v] };
            let mut groups: Vec<_> = std::iter::once(0..2).collect();
            fuse_horizontal_matmuls(&mut dispatches, &mut groups);
            assert_eq!(dispatches.len(), 1, "v_first={v_first}");
            let p = &dispatches[0];
            assert_eq!(p.horizontal_batch, 2);
            assert_eq!(p.horizontal_epilogue_slices, 1);
            assert_eq!(p.workgroups, [3, 4, 2]);
            assert_eq!(p.output_buffer, BufferRef(2));
            assert_eq!(p.extra_outputs, vec![BufferRef(4)]);
            assert!(p.matmul_epilogue.is_some());
            assert!(p.horizontal_epilogue_inputs.is_empty());
        }

        // 2. MHA Q(RoPE) + K(RoPE) + V(bare) packs 3-way with 2 epilogue slices.
        let mut mha = vec![
            Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [6, 4, 1],
                input_buffers: vec![BufferRef(0), BufferRef(1)],
                output_buffer: BufferRef(2),
                params: vec![128, 384, 384, 0],
                matmul_epilogue: Some(rope64.clone()),
                ..Default::default()
            },
            Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [6, 4, 1],
                input_buffers: vec![BufferRef(0), BufferRef(3)],
                output_buffer: BufferRef(4),
                params: vec![128, 384, 384, 0],
                matmul_epilogue: Some(rope64.clone()),
                ..Default::default()
            },
            Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [12, 4, 1],
                input_buffers: vec![BufferRef(0), BufferRef(5)],
                output_buffer: BufferRef(6),
                params: vec![128, 384, 384, 0],
                ..Default::default()
            },
        ];
        let mut groups: Vec<_> = std::iter::once(0..3).collect();
        fuse_horizontal_matmuls(&mut mha, &mut groups);
        assert_eq!(mha.len(), 1);
        assert_eq!(mha[0].horizontal_batch, 3);
        assert_eq!(mha[0].horizontal_epilogue_slices, 2);
        assert_eq!(mha[0].workgroups, [6, 4, 3]);

        // 3. Whisper Q(Bias) + K(bare) + V(Bias): pairs homogeneous Q+V (7 <= 8
        //    bindings) and leaves K bare instead of exceeding MAX_STORAGE_BINDINGS.
        let mut whisper = vec![
            Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [12, 47, 1],
                input_buffers: vec![BufferRef(0), BufferRef(1)],
                output_buffer: BufferRef(2),
                params: vec![1500, 384, 384, 0],
                matmul_epilogue: Some(bias(10)),
                ..Default::default()
            },
            Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [12, 47, 1],
                input_buffers: vec![BufferRef(0), BufferRef(3)],
                output_buffer: BufferRef(4),
                params: vec![1500, 384, 384, 0],
                ..Default::default()
            },
            Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: Kernel::Cooperative,
                workgroups: [12, 47, 1],
                input_buffers: vec![BufferRef(0), BufferRef(5)],
                output_buffer: BufferRef(6),
                params: vec![1500, 384, 384, 0],
                matmul_epilogue: Some(bias(11)),
                ..Default::default()
            },
        ];
        let mut groups: Vec<_> = std::iter::once(0..3).collect();
        fuse_horizontal_matmuls(&mut whisper, &mut groups);
        assert_eq!(whisper.len(), 2);
        assert_eq!(whisper[0].horizontal_batch, 2);
        assert_eq!(whisper[0].horizontal_epilogue_slices, 2);
        assert_eq!(whisper[0].horizontal_epilogue_inputs, vec![BufferRef(11)]);
        assert_eq!(whisper[1].horizontal_batch, 0);
        assert!(whisper[1].matmul_epilogue.is_none());

        // 4. Two distinct non-empty epilogues (Bias vs RoPE) never mix.
        let mut diff = vec![
            Dispatch {
                shader: ShaderEntry::MatMul,
                workgroups: [2, 2, 1],
                input_buffers: vec![BufferRef(0), BufferRef(1)],
                output_buffer: BufferRef(2),
                params: vec![128, 128, 128, 0],
                matmul_epilogue: Some(bias(10)),
                ..Default::default()
            },
            Dispatch {
                shader: ShaderEntry::MatMul,
                workgroups: [2, 2, 1],
                input_buffers: vec![BufferRef(0), BufferRef(3)],
                output_buffer: BufferRef(4),
                params: vec![128, 128, 128, 0],
                matmul_epilogue: Some(rope64),
                ..Default::default()
            },
        ];
        let mut groups: Vec<_> = std::iter::once(0..2).collect();
        fuse_horizontal_matmuls(&mut diff, &mut groups);
        assert_eq!(diff.len(), 2);
    }

    #[test]
    fn test_compile_matmul_workgroups() {
        let mut g = Graph::new();
        let a = g.input("a", &[33, 64]);
        let b = g.input("b", &[64, 17]);
        let y = g.matmul(a, b);
        g.set_outputs(vec![y]);

        let plan = compile(&g);
        let d = &plan.dispatches[0];
        // workgroups = [ceil(N/64), ceil(M/64), 1] = [1, 1, 1] (4×4 register-tiled)
        assert_eq!(d.workgroups, [1, 1, 1]);
        assert_eq!(d.params, vec![33, 64, 17, 0]);
    }

    #[test]
    fn native_f32_gemv_defaults_group_columns() {
        let native = crate::codegen::CoopCaps {
            f32_tile: 16,
            f16_tile: 16,
            f16_attention_rows: 0,
        };
        let groups = |k: usize, n: usize, add: bool, f16: bool, caps| {
            let mut graph = Graph::new();
            let a = graph.input("a", &[1, k]);
            let b = if f16 {
                graph.parameter_f16("b", &[k, n])
            } else {
                graph.parameter("b", &[k, n])
            };
            let y = graph.matmul(a, b);
            if add {
                let bias = graph.input("bias", &[1, n]);
                let node = &mut graph.nodes_mut()[y as usize];
                node.op = Op::FusedMatMulAdd;
                node.inputs.push(bias);
            }
            graph.set_outputs(vec![y]);
            let plan = compile_with_caps(&graph, &CompileOptions::default(), caps, 65536);
            let d = &plan.dispatches[0];
            assert_eq!(
                d.shader,
                if add {
                    ShaderEntry::MatMulGemvAdd
                } else {
                    ShaderEntry::MatMulGemv
                }
            );
            let shape = d.gemv_shape().unwrap();
            assert!(shape.column_groups == 1 || shape.threads * shape.column_groups == 256);
            assert_eq!(d.workgroups, gemv_workgroups(n as u32, shape));
            shape.column_groups
        };
        for add in [false, true] {
            for (k, n, expected) in [
                (576, 512, 2),
                (576, 1536, 2),
                (8192, 2048, 2),
                (960, 2560, 4),
                (2048, 8192, 4),
                (576, 49152, 8),
                // Too few output columns to share a workgroup.
                (16384, 256, 1),
            ] {
                assert_eq!(groups(k, n, add, false, native), expected, "{k}x{n}");
            }
        }
        // Other devices and weight formats keep the generic default.
        assert_eq!(groups(2048, 8192, false, false, Default::default()), 1);
        assert_eq!(groups(2048, 8192, false, true, native), 1);
    }

    #[test]
    fn grouped_gemv_override_preserves_mixed_weight_dispatches() {
        for add in [false, true] {
            let mut graph = Graph::new();
            let a = graph.input("a", &[1, 256]);
            let dense = graph.parameter("dense", &[256, 36]);
            let packed = graph.parameter_q40("packed", &[256, 36]);
            let outputs: Vec<_> = [dense, packed]
                .into_iter()
                .map(|b| {
                    let y = graph.matmul(a, b);
                    if add {
                        let bias = graph.input(&format!("bias_{b}"), &[1, 36]);
                        let node = &mut graph.nodes_mut()[y as usize];
                        node.op = Op::FusedMatMulAdd;
                        node.inputs.push(bias);
                    }
                    y
                })
                .collect();
            graph.set_outputs(outputs);
            let plan = compile_with(
                &graph,
                &CompileOptions {
                    gemv_shape: Some(crate::codegen::GemvShape {
                        threads: 32,
                        reduction: crate::codegen::GemvReduction::Tree,
                        bt_rows: 1,
                        column_groups: 8,
                    }),
                    ..Default::default()
                },
            );
            for dispatch in &plan.dispatches {
                let groups = if dispatch.weight_format.is_quantized() {
                    1
                } else {
                    8
                };
                assert_eq!(dispatch.gemv_shape().unwrap().column_groups, groups);
                assert_eq!(dispatch.workgroups, [9u32.div_ceil(groups), 1, 1]);
            }
            assert_eq!(plan.dispatches.len(), 2);
        }
    }

    #[test]
    fn tall_matmul_splits_portable_dispatch_limit_across_z() {
        let mut graph = Graph::new();
        let rows = 65_536 * 64;
        let a = graph.input("a", &[rows, 1]);
        let b = graph.input("b", &[1, 1]);
        let output = graph.matmul(a, b);
        graph.set_outputs(vec![output]);

        let plan = compile(&graph);
        let dispatch = &plan.dispatches[0];
        assert_eq!(dispatch.shader, ShaderEntry::MatMul);
        assert_eq!(dispatch.workgroups, [1, 32_768, 2]);
        assert!(
            dispatch
                .workgroups
                .iter()
                .all(|&count| count <= MAX_COMPUTE_WORKGROUPS_PER_DIMENSION)
        );
    }

    #[test]
    fn rmsnorm_runtime_fusions_preserve_scheduled_inputs() {
        for unary in [false, true] {
            for consumer in 0..3 {
                let mut graph = Graph::new();
                let rows = if consumer == 2 { 32 } else { 1 };
                let input = graph.input("input", &[rows, 64]);
                let residual = graph.input("residual", &[rows, 64]);
                let source = if unary {
                    graph.silu(input)
                } else {
                    graph.add(input, residual)
                };
                let weight = graph.parameter("weight", &[64]);
                let normalized = graph.rms_norm(source, weight, 1e-5);
                let projection = graph.parameter("projection", &[64, 64]);
                let output = if consumer == 0 {
                    graph.add(normalized, residual)
                } else {
                    graph.matmul(normalized, projection)
                };
                graph.set_outputs(vec![output]);
                let mut plan = compile(&graph);
                let normalized = plan
                    .dispatches
                    .iter()
                    .find(|dispatch| dispatch.reduction().is_some())
                    .expect("scheduled normalization")
                    .clone();
                assert!(normalized.reduction().is_some());
                assert!(!is_plain_rmsnorm(&normalized));
                for dispatch in &mut plan.dispatches {
                    if dispatch.shader == ShaderEntry::MatMul {
                        dispatch.kernel = Kernel::Cooperative;
                    }
                }
                match consumer {
                    0 => fuse_rmsnorm_into_add(&mut plan),
                    1 => fuse_rmsnorm_into_gemv(&mut plan),
                    _ => fuse_rmsnorm_prologues(&mut plan),
                }
                assert!(plan.dispatches.contains(&normalized));
            }
        }
    }

    /// `old = add(cache, relu(x))` beside `cache_write(row, cache, position)`,
    /// with further outputs built from the cache and the write.
    fn cache_graph(outputs: impl FnOnce(&mut Graph, NodeId, NodeId) -> Vec<NodeId>) -> Graph {
        let mut graph = Graph::new();
        let cache = graph.parameter("cache", &[2, 2]);
        let x = graph.input("x", &[2, 2]);
        let activation = graph.relu(x);
        let old = graph.add(cache, activation);
        let row = graph.input("row", &[1, 2]);
        let position = graph.input_u32("position", &[1]);
        let updated = graph.cache_write(row, cache, position);
        let mut all = vec![old, updated];
        all.extend(outputs(&mut graph, cache, updated));
        graph.set_outputs(all);
        graph
    }

    #[test]
    fn cache_write_is_scheduled_behind_the_readers_of_its_cache() {
        let graph = cache_graph(|_, _, _| Vec::new());
        for (fuse_dispatches, prepare) in [(false, false), (true, false), (true, true)] {
            let options = CompileOptions {
                fuse_dispatches,
                ..Default::default()
            };
            let mut plan = compile_with(&graph, &options);
            // Preparing the updated cache takes the readers of the old one along.
            let prepared = if prepare {
                stages::schedule(&mut plan, &[1], false, true).groups
            } else {
                schedule_dispatches(&mut plan, false, true);
                plan.groups.len()
            };
            let group = |index: usize| {
                plan.groups
                    .iter()
                    .position(|range| range.contains(&index))
                    .unwrap()
            };
            let write = plan
                .dispatches
                .iter()
                .position(|dispatch| dispatch.shader == ShaderEntry::CacheWrite)
                .unwrap();
            let cache = plan.dispatches[write].output_buffer;
            let mut readers = (0..plan.dispatches.len())
                .filter(|&index| index != write)
                .filter(|&index| plan.dispatches[index].read_buffers().any(|b| b == cache))
                .peekable();
            assert!(readers.peek().is_some());
            assert!(readers.all(|reader| group(reader) < group(write)));
            assert!(group(write) < prepared);
        }
    }

    #[test]
    fn cache_uses_that_no_order_satisfies_are_refused() {
        let refusals = [
            "also depends on the updated cache",
            "replaces in place",
            "both replace",
        ];
        for (case, expected) in refusals.into_iter().enumerate() {
            let graph = cache_graph(|graph, cache, updated| match case {
                0 => vec![graph.add(cache, updated)],
                1 => vec![cache],
                _ => {
                    let row = graph.input("second_row", &[1, 2]);
                    let position = graph.input_u32("second_position", &[1]);
                    vec![graph.cache_write(row, cache, position)]
                }
            });
            let refusal = std::panic::catch_unwind(|| compile(&graph)).unwrap_err();
            let message = refusal.downcast_ref::<String>().unwrap();
            assert!(message.contains(expected), "{message}");
        }
        // Each of them is in order once the old cache is read through a copy.
        compile(&cache_graph(|graph, cache, updated| {
            let kept = graph.materialize(cache);
            vec![kept, graph.add(kept, updated)]
        }));
    }

    #[test]
    fn rmsnorm_prologue_requires_coop_and_declares_factor_reads() {
        let mut g = Graph::new();
        let x = g.input("x", &[32, 64]);
        let w_norm = g.parameter("w_norm", &[64]);
        let normalized = g.rms_norm(x, w_norm, 1e-5);
        let projection = g.parameter("projection", &[64, 64]);
        let output = g.matmul(normalized, projection);
        g.set_outputs(vec![output]);

        let mut scalar_plan = compile(&g);
        fuse_rmsnorm_prologues(&mut scalar_plan);
        assert!(scalar_plan.dispatches.iter().any(is_plain_rmsnorm));
        assert!(
            scalar_plan
                .dispatches
                .iter()
                .all(|dispatch| dispatch.matmul_prologue.is_none())
        );

        let mut coop_plan = compile(&g);
        let matmul_index = coop_plan
            .dispatches
            .iter()
            .position(|dispatch| dispatch.shader == ShaderEntry::MatMul)
            .expect("matmul dispatch");
        coop_plan.dispatches[matmul_index].kernel = crate::compile::Kernel::Cooperative;
        fuse_rmsnorm_prologues(&mut coop_plan);

        let rsqrt = coop_plan
            .dispatches
            .iter()
            .find(|dispatch| dispatch.shader == ShaderEntry::RmsNormRsqrt)
            .expect("RmsNorm rsqrt dispatch");
        assert_eq!(rsqrt.params[2], 1e-5f32.to_bits());
        let matmul = &coop_plan.dispatches[matmul_index];
        let prologue = matmul.matmul_prologue.as_ref().expect("matmul prologue");
        assert_eq!(prologue.inputs.len(), 2);
        assert_eq!(matmul.input_buffers.len(), 2);
        for inp in &prologue.inputs {
            assert!(!matmul.input_buffers.contains(&inp.buf));
            assert!(matmul.read_buffers().any(|b| b == inp.buf));
        }
    }

    #[test]
    fn fuse_norm_prologues_covers_multi_consumer_rms_layer_and_group_norm() {
        // 1. Multi-consumer RmsNorm -> Q/K/V (mixing Cooperative and CooperativeWorkgroup).
        {
            let mut g = Graph::new();
            let x = g.input("x", &[64, 64]);
            let wn = g.parameter("wn", &[64]);
            let norm = g.rms_norm(x, wn, 1e-5);
            let wq = g.parameter("wq", &[64, 64]);
            let wk = g.parameter("wk", &[64, 64]);
            let wv = g.parameter("wv", &[64, 64]);
            let q = g.matmul(norm, wq);
            let k = g.matmul(norm, wk);
            let v = g.matmul(norm, wv);
            g.set_outputs(vec![q, k, v]);

            let mut plan = compile(&g);
            let mut mm_indices = Vec::new();
            for (i, d) in plan.dispatches.iter_mut().enumerate() {
                if d.shader == ShaderEntry::MatMul {
                    mm_indices.push(i);
                    d.kernel = if mm_indices.len() == 1 {
                        Kernel::CooperativeWorkgroup {
                            shape: crate::codegen::WorkgroupMatmulShape {
                                rows: 64,
                                columns: 64,
                                k_stage: 32,
                                threads: 128,
                                stage_operands: true,
                                subgroup_rows: 2,
                                prefetch: false,
                            },
                            types: None,
                            splits: 1,
                        }
                    } else {
                        Kernel::Cooperative
                    };
                }
            }
            assert_eq!(mm_indices.len(), 3);
            fuse_norm_prologues(&mut plan);
            assert!(
                plan.dispatches
                    .iter()
                    .any(|d| d.shader == ShaderEntry::RmsNormRsqrt)
            );
            assert!(!plan.dispatches.iter().any(is_plain_rmsnorm));
            for i in mm_indices {
                let pro = plan.dispatches[i]
                    .matmul_prologue
                    .as_ref()
                    .expect("RmsNorm prologue on Q/K/V");
                assert_eq!(pro.inputs.len(), 2);
                assert!(pro.dag.is_none());
            }
        }

        // 2. Multi-consumer LayerNorm -> Q/K/V with BiasAdd epilogues (8 storage buffers).
        {
            let mut g = Graph::new();
            let x = g.input("x", &[64, 64]);
            let wn = g.parameter("wn", &[64]);
            let bn = g.parameter("bn", &[64]);
            let norm = g.layer_norm(x, wn, bn, 1e-5);
            let wq = g.parameter("wq", &[64, 64]);
            let bq = g.parameter("bq", &[64]);
            let wk = g.parameter("wk", &[64, 64]);
            let bk = g.parameter("bk", &[64]);
            let wv = g.parameter("wv", &[64, 64]);
            let bv = g.parameter("bv", &[64]);
            let q_mm = g.matmul(norm, wq);
            let q = g.bias_add(q_mm, bq);
            let k_mm = g.matmul(norm, wk);
            let k = g.bias_add(k_mm, bk);
            let v_mm = g.matmul(norm, wv);
            let v = g.bias_add(v_mm, bv);
            g.set_outputs(vec![q, k, v]);

            let mut plan = compile(&g);
            let mut mm_indices = Vec::new();
            for (i, d) in plan.dispatches.iter_mut().enumerate() {
                if d.shader == ShaderEntry::MatMul {
                    mm_indices.push(i);
                    d.kernel = Kernel::Cooperative;
                }
            }
            assert_eq!(mm_indices.len(), 3);
            fuse_norm_prologues(&mut plan);
            let stats = plan
                .dispatches
                .iter()
                .find(|d| d.shader == ShaderEntry::LayerNormStats)
                .expect("LayerNormStats dispatch");
            assert_eq!(stats.extra_outputs.len(), 1);
            assert!(
                !plan
                    .dispatches
                    .iter()
                    .any(|d| d.shader == ShaderEntry::LayerNorm)
            );
            for i in mm_indices {
                let pro = plan.dispatches[i]
                    .matmul_prologue
                    .as_ref()
                    .expect("LayerNorm prologue on Q/K/V");
                assert_eq!(pro.inputs.len(), 4);
                assert!(pro.dag.is_some());
                assert!(plan.dispatches[i].matmul_epilogue.is_some());
            }
        }

        // 3. GroupNormSilu (chunks == 1 and chunks > 1) -> WinogradInputTransform.
        for (hw, expected_stats_shader) in [
            (8usize, ShaderEntry::GroupNormMeanRstd),
            (64usize, ShaderEntry::GroupNormCombineStats),
        ] {
            let mut g = Graph::new();
            let c = 64usize;
            let x = g.input("x", &[c * hw * hw]);
            let w = g.parameter("w", &[c]);
            let b = g.parameter("b", &[c]);
            let gn = g.group_norm(x, w, b, 1, c as u32, (hw * hw) as u32, 16, 1e-5);
            let act = g.silu(gn);
            let filt = g.parameter("filt", &[c * c * 9]);
            let conv = g.conv2d(
                act, filt, 1, c as u32, hw as u32, hw as u32, c as u32, 3, 3, 1, 1,
            );
            g.set_outputs(vec![conv]);
            let mut opt = crate::optimize::optimize(&g);
            let mut fusions = Vec::new();
            crate::optimize::apply_group_norm_silu_fusions(&mut opt, &mut fusions);
            crate::optimize::apply_winograd_conv_fusions(
                &mut opt,
                &mut fusions,
                &Default::default(),
            );
            let mut plan = compile(&opt);
            fuse_norm_prologues(&mut plan);
            let stats = plan
                .dispatches
                .iter()
                .find(|d| d.shader == expected_stats_shader)
                .unwrap_or_else(|| {
                    panic!(
                        "expected {expected_stats_shader:?} for hw={hw}, got: {:?}",
                        plan.dispatches
                            .iter()
                            .map(|d| (&d.shader, &d.kernel, &d.input_buffers, d.output_buffer))
                            .collect::<Vec<_>>()
                    )
                });
            assert_eq!(stats.extra_outputs.len(), 1);
            let wino = plan
                .dispatches
                .iter()
                .find(|d| d.shader == ShaderEntry::WinogradInputTransform)
                .expect("WinogradInputTransform dispatch");
            let pro = wino
                .matmul_prologue
                .as_ref()
                .expect("GroupNormSilu prologue on WinogradInputTransform");
            assert_eq!(pro.inputs.len(), 4);
            assert_eq!(
                pro.inputs[0].map,
                IndexMap::broadcast((c as u32 / 16) * (hw * hw) as u32, 16)
            );
            assert_eq!(pro.inputs[2].map, IndexMap::per_row());
            let dag = pro.dag.as_ref().expect("GroupNormSilu DAG");
            assert!(matches!(
                dag.ops[dag.output as usize],
                crate::schedule::Pw::Silu(_)
            ));
        }
    }

    #[test]
    fn conv1d_emulation_dispatches_flat_spatial_tiles() {
        // Whisper represents its temporal convolutions as H×1 Conv2d. The
        // spatial workgroup axis tiles H*W, rather than tiling W once per H.
        let mut g = Graph::new();
        let x = g.parameter("x", &[80 * 3000]);
        let w = g.parameter("w", &[512 * 80 * 3]);
        let y = g.conv2d_hw(x, w, 1, 80, 3000, 1, 512, 3, 1, 1, 1, 0);
        let loss = g.sum_all(y);
        g.set_outputs(vec![loss]);

        let plan = compile(&g);
        let forward = plan
            .dispatches
            .iter()
            .find(|dispatch| dispatch.shader == ShaderEntry::Conv2dGemm)
            .unwrap();
        assert_eq!(forward.workgroups, [3000u32.div_ceil(64), 8, 1]);

        let differentiated = crate::autodiff::differentiate(&g);
        let training = compile(&differentiated);
        let grad_input = training
            .dispatches
            .iter()
            .find(|dispatch| dispatch.shader == ShaderEntry::Conv2dGradInputGemm)
            .unwrap();
        assert_eq!(grad_input.workgroups, [3000u32.div_ceil(64), 2, 1]);
    }

    #[test]
    fn test_compile_loss_buffer() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let loss = g.mean_all(x);
        g.set_outputs(vec![loss]);

        let plan = compile(&g);
        assert!(plan.loss_buffer.is_some());
    }

    #[test]
    fn test_compile_param_grad_pairs() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 3]);
        let w = g.parameter("w", &[3, 2]);
        let y = g.matmul(x, w);
        let loss = g.mean_all(y);
        g.set_outputs(vec![loss]);

        let diff = crate::autodiff::differentiate(&g);
        let plan = compile(&diff);
        assert_eq!(plan.param_grad_pairs.len(), 1);
        // param buffer and grad buffer should be different
        assert_ne!(plan.param_grad_pairs[0].0, plan.param_grad_pairs[0].1);
    }

    #[test]
    fn frozen_parameter_is_excluded_from_param_grad_pairs() {
        // One element each: no size sets a frozen parameter apart.
        let mut g = Graph::new();
        let trained = g.parameter("trained", &[1]);
        let frozen = g.parameter("frozen", &[1]);
        let frozen = g.stop_gradient(frozen);
        let sum = g.add(trained, frozen);
        let loss = g.mean_all(sum);
        g.set_outputs(vec![loss]);

        let diff = crate::autodiff::differentiate(&g);
        let plan = compile(&diff);
        assert_eq!(plan.param_buffers.len(), 2);
        assert_eq!(plan.param_grad_pairs.len(), 1);
        assert_eq!(plan.param_grad_pairs[0].0, plan.param_buffers[0].1);
    }

    #[test]
    fn test_compile_nop_skipped() {
        use crate::graph::{Op, TensorType};
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let _nop = g.add_raw_node(Op::Nop, vec![], TensorType::f32(vec![1]));
        let r = g.relu(x);
        g.set_outputs(vec![r]);

        let plan = compile(&g);
        // Nop should produce no dispatch
        assert_eq!(plan.dispatches.len(), 1);
        assert!(plan.dispatches[0].pointwise().is_some());
    }

    #[test]
    fn test_compile_matmul_bias_relu_fused() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let w = g.parameter("w", &[8, 4]);
        let b = g.parameter("b", &[4]);
        let mm = g.matmul(x, w);
        let ba = g.bias_add(mm, b);
        let h = g.relu(ba);
        g.set_outputs(vec![h]);

        let opt = crate::optimize::optimize(&g);
        let plan = compile(&opt);
        // The bias add and ReLU fuse directly into the matmul's store epilogue.
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMul);
        let epi = plan.dispatches[0]
            .matmul_epilogue
            .as_ref()
            .expect("fused bias and ReLU epilogue");
        assert_eq!(epi.inputs.len(), 1);
        assert_eq!(epi.inputs[0].map, IndexMap::per_col());
        assert!(epi.dag.ops.iter().any(|op| matches!(op, Pw::Relu(_))));
    }

    #[test]
    fn conv2d_and_matmul_multi_input_epilogues_fuse_safely() {
        // 1. Conv2d(1x1) → AddPerChannel → Add(shortcut computed after conv) → ReLU
        //    must fuse into a single conv dispatch with PerRow + PerElement epilogue
        //    inputs and insert a barrier between shortcut and fused conv.
        let mut g = Graph::new();
        let x = g.input("x", &[2 * 16 * 8 * 8]);
        let w1 = g.parameter("w1", &[16 * 16]);
        let b1 = g.parameter("b1", &[16]);
        let w_sc = g.parameter("w_sc", &[16 * 16]);
        let h = g.conv2d(x, w1, 2, 16, 8, 8, 16, 1, 1, 1, 0);
        let h = g.add_per_channel(h, b1, 16, 64);
        let sc = g.conv2d(x, w_sc, 2, 16, 8, 8, 16, 1, 1, 1, 0);
        let out = g.add(h, sc);
        let out = g.relu(out);
        g.set_outputs(vec![out]);

        let mut plan = compile(&g);
        assert_eq!(
            plan.dispatches.len(),
            2,
            "expected 2 convs with fused epilogue"
        );
        let fused = &plan.dispatches[1];
        let epi = fused
            .matmul_epilogue
            .as_ref()
            .expect("second conv should absorb AddPerChannel + Add + ReLU");
        assert_eq!(epi.inputs.len(), 2);
        assert!(epi.inputs.iter().any(|e| e.map == IndexMap::per_row()));
        assert!(epi.inputs.iter().any(|e| e.map == IndexMap::per_element()));
        // Barrier grouping must separate the two convs because dispatch 1's
        // epilogue reads dispatch 0's output buffer.
        schedule_dispatches(&mut plan, false, false);
        assert_eq!(
            plan.groups.len(),
            2,
            "epilogue read dependency must force a barrier group"
        );

        // 2. BroadcastAdd(other, matmul_out) where matmul_out is the broadcast
        //    operand must NOT absorb into matmul_out (different element count and
        //    broadcast load of the matmul output).
        let mut g = Graph::new();
        let a = g.input("a", &[1, 8]);
        let w = g.parameter("w", &[8, 16]);
        let other = g.input("other", &[4, 16]);
        let mm = g.matmul(a, w);
        let out = g.broadcast_add(other, mm);
        g.set_outputs(vec![out]);
        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 2);
        assert!(plan.dispatches[0].matmul_epilogue.is_none());
    }

    #[test]
    fn output_scatter_fuses_transpose_permute_and_cache_write() {
        // 1. gemm + pointwise + Transpose + post-transpose Add fuses into 1 dispatch.
        let mut g = Graph::new();
        let x = g.input("x", &[16, 32]);
        let w = g.parameter("w", &[32, 24]);
        let b = g.parameter("b", &[24]);
        let pos = g.parameter("pos", &[24, 16]);
        let h = g.matmul(x, w);
        let h = g.bias_add(h, b);
        let h = g.gelu_erf(h);
        let h = g.transpose(h);
        let out = g.add(h, pos);
        g.set_outputs(vec![out]);
        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        let epi = plan.dispatches[0]
            .matmul_epilogue
            .as_ref()
            .expect("gemm + pointwise + transpose + add should fuse");
        assert_eq!(epi.scatter, Some(IndexMap::transpose_2d()));
        assert!(epi.inputs.iter().any(|e| e.map == IndexMap::per_col()));
        assert!(
            epi.inputs
                .iter()
                .any(|e| e.map == IndexMap::per_scattered_element())
        );

        // 2. gemm + Reshape + bijective Permute (head split [16, 4, 64] -> [4, 16, 64]).
        let mut g = Graph::new();
        let x = g.input("x", &[16, 64]);
        let w = g.parameter("w", &[64, 256]);
        let h = g.matmul(x, w);
        let h = g.reshape(h, &[16, 4, 64]);
        let out = g.permute(h, &[1, 0, 2]);
        g.set_outputs(vec![out]);
        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(
            plan.dispatches[0].matmul_epilogue.as_ref().unwrap().scatter,
            Some(IndexMap::permute(&[16, 4, 64], &[64, 1024, 1]))
        );

        // 3. BroadcastTo (non-bijective Permute with stride 0) must NOT fuse.
        let mut g = Graph::new();
        let x = g.input("x", &[4, 16]);
        let w = g.parameter("w", &[16, 16]);
        let h = g.matmul(x, w);
        let h = g.reshape(h, &[4, 1, 16]);
        let out = g.broadcast_to(h, &[4, 4, 16]);
        g.set_outputs(vec![out]);
        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 2);
        assert!(plan.dispatches[0].matmul_epilogue.is_none());
        // Directly verify the zero-stride bijectivity rejection in
        // `invert_bijective_permute` when element counts match (d1=4, s1=0).
        assert!(invert_bijective_permute(&[64, 4, 4, 4, 0, 0, 4, 1], (1, 4, 16)).is_none());

        // 4. GEMV + CacheWrite fuses into CacheWriteRow and pins cache buffer.
        let mut g = Graph::new();
        let x = g.input("x", &[1, 32]);
        let w = g.parameter("w", &[32, 64]);
        let cache = g.parameter("v_cache", &[128, 64]);
        let kv_pos = g.input_u32("kv_pos", &[1]);
        let v = g.matmul(x, w);
        let updated = g.cache_write(v, cache, kv_pos);
        g.set_outputs(vec![updated]);
        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMulGemv);
        assert!(plan.dispatches[0].writes_cache_row());
    }

    #[test]
    fn fused_cache_write_reads_cache_and_distinguishes_cache_identities() {
        // Two graphs identical except for which cache parameter receives the
        // fused CacheWriteRow must produce distinct dataflow digests.
        let build_plan = |write_left: bool| {
            let mut g = Graph::new();
            let x = g.input("x", &[1, 32]);
            let w = g.parameter("w", &[32, 64]);
            let cache_left = g.parameter("cache_left", &[128, 64]);
            let cache_right = g.parameter("cache_right", &[128, 64]);
            let kv_pos = g.input_u32("kv_pos", &[1]);
            let v = g.matmul(x, w);
            let target = if write_left { cache_left } else { cache_right };
            let other = if write_left { cache_right } else { cache_left };
            let updated = g.cache_write(v, target, kv_pos);
            let out = g.add(updated, other);
            g.set_outputs(vec![out]);
            compile(&g)
        };
        let left = build_plan(true);
        let right = build_plan(false);
        assert!(left.dispatches.iter().any(|d| d.writes_cache_row()));
        assert!(right.dispatches.iter().any(|d| d.writes_cache_row()));
        assert_ne!(
            left.dataflow_digest(),
            right.dataflow_digest(),
            "fused CacheWriteRow targeting different caches must have distinct dataflow digests"
        );

        // Chained fused CacheWriteRow dispatches writing the same cache must
        // record the cache in `read_buffers()` and schedule in distinct barrier
        // groups (so the second write is serialized after the first).
        let mut g = Graph::new();
        let x1 = g.input("x1", &[1, 32]);
        let x2 = g.input("x2", &[1, 32]);
        let w = g.parameter("w", &[32, 64]);
        let cache = g.parameter("v_cache", &[128, 64]);
        let p1 = g.input_u32("p1", &[1]);
        let p2 = g.input_u32("p2", &[1]);
        let v1 = g.matmul(x1, w);
        let c1 = g.cache_write(v1, cache, p1);
        let v2 = g.matmul(x2, w);
        let c2 = g.cache_write(v2, c1, p2);
        g.set_outputs(vec![c2]);
        let plan = compile(&g);
        let writers: Vec<_> = plan
            .dispatches
            .iter()
            .filter(|d| d.writes_cache_row())
            .collect();
        assert_eq!(writers.len(), 2);
        for d in &writers {
            assert!(
                d.read_buffers().any(|b| b == d.output_buffer),
                "fused CacheWriteRow must report its cache output buffer in read_buffers()"
            );
        }
        assert_eq!(
            compute_groups(&plan.dispatches).len(),
            2,
            "chained fused CacheWriteRow dispatches on the same cache must not share a barrier group"
        );
    }

    #[test]
    fn relu_gradient_reads_no_constant_tensors() {
        // Autodiff compares against a zeros tensor and scales by a
        // mean-gradient tensor. Both must become literals, which leaves room
        // to fold the mask into the gradient product.
        let mut g = Graph::new();
        let x = g.parameter("x", &[1000]);
        let y = g.relu(x);
        let loss = g.mean_all(y);
        g.set_outputs(vec![loss]);
        let diff = crate::autodiff::differentiate(&g);
        let plan = compile(&diff);
        let constants: std::collections::HashSet<_> = plan
            .constant_buffers
            .iter()
            .map(|entry| entry.0)
            .chain(plan.uniform_constants.iter().map(|entry| entry.0))
            .collect();
        for dispatch in plan.dispatches.iter().filter(|d| d.pointwise().is_some()) {
            assert!(
                dispatch
                    .input_buffers
                    .iter()
                    .all(|b| !constants.contains(b)),
                "{} still reads a constant tensor",
                dispatch.label
            );
        }
        assert!(
            plan.dispatches.iter().all(|d| !d
                .pointwise()
                .is_some_and(|dag| dag.ops.contains(&crate::schedule::Pw::Greater(0, 1)))),
            "the ReLU mask was not fused into its consumer"
        );
    }

    #[test]
    fn per_channel_bias_fuses_into_relu() {
        let mut g = Graph::new();
        let x = g.input("x", &[2 * 8 * 36]);
        let b = g.parameter("b", &[8]);
        let y = g.add_per_channel(x, b, 8, 36);
        let y = g.relu(y);
        g.set_outputs(vec![y]);
        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1, "{:#?}", plan.dispatches);
        let dag = plan.dispatches[0]
            .pointwise()
            .expect("fused pointwise kernel");
        assert!(dag.has_broadcast());
        assert!(dag.ops.contains(&Pw::Relu(2)));
    }

    #[test]
    fn weighted_matmul_fuses_pointwise_epilogue() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 32]);
        let w = g.parameter_q4("w", &[32, 64]);
        let mm = g.matmul(x, w);
        let output = g.sigmoid(mm);
        g.set_outputs(vec![output]);

        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].weight_format, WeightFormat::Q4);
        assert!(plan.dispatches[0].matmul_epilogue.is_some());
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMul);
    }

    #[test]
    fn generated_clamp_keeps_its_exact_matmul_epilogue() {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 32]);
        let w = g.parameter_f16("w", &[20, 32]);
        let mm = g.matmul_bt(x, w);
        let output = g.clamp(mm, -3.25, 4.5);
        g.set_outputs(vec![output]);

        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        let epilogue = plan.dispatches[0]
            .matmul_epilogue
            .as_ref()
            .expect("clamp should fuse into the matmul store");
        assert_eq!(
            epilogue.dag,
            PointwiseDAG {
                n_inputs: 1,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::const_f32(-3.25),
                    Pw::const_f32(4.5),
                    Pw::Max(0, 1),
                    Pw::Min(3, 2),
                ],
                output: 4,
            }
        );
    }

    /// Verify that the EPT/TPQ/BQ values computed in the dispatch functions
    /// match those used by the codegen shader generators. A mismatch means
    /// the compile-time workgroup counts won't match the shader's tile sizes,
    /// producing wrong results for attention kernels.
    #[test]
    fn test_attention_dispatch_matches_codegen_ept() {
        // Dispatch and the corresponding codegen path must agree on
        // EPT/TPQ/BQ. Forward and backward may use different caps.
        let graph = Graph::new();
        let mut compiler = Compiler::new_with_options(
            &graph,
            CompileOptions::default(),
            crate::codegen::CoopCaps::default(),
            0,
            false,
        );
        for hd_log2 in 1..=8 {
            let hd: u32 = 1 << hd_log2;
            let fwd_ept = hd.min(TuningKnobs::default().flash_ept_cap);
            let fwd_tpq = hd / fwd_ept;
            let grad_q_ept = hd.min(TuningKnobs::default().flash_grad_q_ept_cap);
            let grad_q_tpq = hd / grad_q_ept;
            let grad_q_bq: u32 = (256 / grad_q_tpq).max(1);
            let grad_kv_ept = hd.min(TuningKnobs::default().flash_grad_kv_ept_cap);
            let grad_kv_tpq = hd / grad_kv_ept;
            let grad_kv_bq: u32 = (256 / grad_kv_tpq).max(1);

            for threads in [128, 256] {
                compiler.options.knobs.flash.threads = threads;
                let fwd_bq = (threads / fwd_tpq).max(1);
                let (fwd_entry, fwd_wg) = compiler.attention_dispatch(256, hd, 1, false, None);
                if fwd_bq >= 2 {
                    assert_eq!(fwd_entry, ShaderEntry::FlashAttention);
                    assert_eq!(fwd_wg[0], 256u32.div_ceil(fwd_bq));
                }
            }
            let scalar = attention_grad::Target {
                cooperative_f16: false,
                cooperative_f32: false,
                shared_memory_bytes: 0,
                reduced_precision: false,
                prefer: None,
            };
            for (part, ept_cap, bq) in [
                (Part::Q, grad_q_ept, grad_q_bq),
                (Part::KV, grad_kv_ept, grad_kv_bq),
            ] {
                let problem = attention_grad::Problem {
                    part,
                    rows: 256,
                    other_rows: 256,
                    heads: 1,
                    head_dim: hd,
                    ept_cap,
                    pinned: false,
                };
                let kernel = AttentionGrad::select(&problem, &scalar);
                if bq >= 2 {
                    assert_eq!(kernel.path, Path::Flash);
                    assert_eq!(kernel.workgroups(&problem)[0], 256u32.div_ceil(bq));
                }
            }
        }
    }

    /// A 16×16 f16-only capability set is what several NVIDIA Vulkan
    /// drivers expose (and is also used by RDNA3). Keep this plan-time path
    /// covered even when CI has no matching physical adapter.
    #[test]
    fn f16_only_target_keeps_attention_backward_safe_by_default() {
        let mut g = Graph::new();
        let q = g.parameter("q", &[256, 64]);
        let k = g.parameter("k", &[256, 64]);
        let v = g.parameter("v", &[256, 64]);
        let attention = g.causal_attention(q, k, v, 1, 1, 64);
        let loss = g.sum_all(attention);
        g.set_outputs(vec![loss]);
        let differentiated = crate::autodiff::differentiate(&g);

        let f16_only = crate::codegen::CoopCaps {
            f16_tile: 16,
            f32_tile: 0,
            f16_attention_rows: 0,
        };
        let safe = compile_with_caps_policy(
            &differentiated,
            &CompileOptions::default(),
            f16_only,
            49_152,
            false,
        );
        let safe_entries: Vec<_> = safe
            .dispatches
            .iter()
            .map(|dispatch| dispatch.shader.clone())
            .collect();
        assert!(safe_entries.contains(&ShaderEntry::FlashAttentionCoop));
        assert!(!safe_entries.contains(&grad(Part::Q, COOP_F16)));
        assert!(!safe_entries.contains(&grad(Part::KV, COOP_F16)));

        let experimental = compile_with_caps_policy(
            &differentiated,
            &CompileOptions::default(),
            f16_only,
            49_152,
            true,
        );
        let experimental_entries: Vec<_> = experimental
            .dispatches
            .iter()
            .map(|dispatch| dispatch.shader.clone())
            .collect();
        assert!(experimental_entries.contains(&grad(Part::Q, COOP_F16)));
        assert!(experimental_entries.contains(&grad(Part::KV, COOP_F16)));

        g.nodes_mut()[attention as usize].requires_full_precision = true;
        let full =
            compile_with_caps_policy(&g, &CompileOptions::default(), f16_only, 49_152, false);
        assert!(
            full.dispatches
                .iter()
                .any(|d| d.shader == ShaderEntry::FlashAttention)
        );
        assert!(
            full.dispatches
                .iter()
                .all(|d| d.shader != ShaderEntry::FlashAttentionCoop)
        );

        let scalar = compile_with_caps_policy(
            &differentiated,
            &CompileOptions::default(),
            crate::codegen::CoopCaps::default(),
            0,
            false,
        );
        assert!(scalar.dispatches.iter().all(|dispatch| !matches!(
            &dispatch.shader,
            ShaderEntry::FlashAttentionCoop
                | ShaderEntry::AttentionGrad(AttentionGrad { path: COOP_F16, .. })
        )));
    }

    /// `full_attention` and `cross_attention` are `multi_head_attn`'s self
    /// and cross forms, so their forward plans, their backward plans fed
    /// the gradient ops directly (as the GPU oracle does), and full
    /// attention's training plans must be the same dispatches over the same
    /// dataflow on every target. This is what lets the oracle run each shape
    /// sweep through one wrapper only.
    #[test]
    fn attention_wrappers_build_identical_plans() {
        type Build = fn(&mut Graph, [NodeId; 3], [u32; 3]) -> NodeId;
        let full: Build = |g, [q, k, v], [h, kvh, d]| g.full_attention(q, k, v, h, kvh, d);
        let cross: Build = |g, [q, k, v], [h, kvh, d]| g.cross_attention(q, k, v, h, kvh, d);
        let self_mha: Build =
            |g, [q, k, v], [h, kvh, d]| g.multi_head_attn(q, k, v, h, kvh, d, false);
        let cross_mha: Build =
            |g, [q, k, v], [h, kvh, d]| g.multi_head_attn(q, k, v, h, kvh, d, true);
        // (q rows, kv rows, heads, kv heads, head width): every flash and
        // scalar threshold the oracle's self and cross sweeps cross.
        let self_shapes = [
            (1, 1, 2, 1, 64),
            (13, 13, 4, 2, 64),
            (33, 33, 2, 1, 256),
            (64, 64, 4, 1, 128),
            (130, 130, 2, 1, 64),
            (260, 260, 2, 2, 32),
        ];
        let cross_shapes = [
            (1, 7, 2, 1, 64),
            (40, 9, 2, 1, 256),
            (5, 129, 3, 1, 64),
            (7, 300, 2, 2, 32),
            (257, 20, 4, 1, 32),
        ];
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Form {
            Forward,
            Backward,
            Training,
        }
        let graph = |build: Build, (q, kv, h, kvh, d): (usize, usize, u32, u32, u32), form| {
            let train = form == Form::Training;
            let mut g = Graph::new();
            let leaf = |g: &mut Graph, name, shape: &[usize]| {
                if train {
                    g.parameter(name, shape)
                } else {
                    g.input(name, shape)
                }
            };
            let width = |heads: u32| (heads * d) as usize;
            let q = leaf(&mut g, "q", &[q, width(h)]);
            let k = leaf(&mut g, "k", &[kv, width(kvh)]);
            let v = leaf(&mut g, "v", &[kv, width(kvh)]);
            let o = build(&mut g, [q, k, v], [h, kvh, d]);
            match form {
                Form::Forward => {
                    g.set_outputs(vec![o]);
                    g
                }
                Form::Training => {
                    let loss = g.sum_all(o);
                    g.set_outputs(vec![loss]);
                    crate::autodiff::differentiate(&g)
                }
                Form::Backward => {
                    let is_cross = matches!(g.node(o).op, Op::CrossAttention { .. })
                        || matches!(g.node(o).op, Op::MultiHeadAttn { is_cross: true, .. });
                    let d_out = g.input("d_out", &[q_rows(&g, q), width(h)]);
                    let inputs = vec![d_out, q, k, v];
                    let (q_ty, k_ty) = (g.node(q).ty.clone(), g.node(k).ty.clone());
                    let (num_heads, num_kv_heads, head_dim, fwd_node) = (h, kvh, d, o);
                    let grads = [
                        (
                            Op::MultiHeadAttnGradQ {
                                fwd_node,
                                num_heads,
                                num_kv_heads,
                                head_dim,
                                is_cross,
                            },
                            q_ty,
                        ),
                        (
                            Op::MultiHeadAttnGradK {
                                fwd_node,
                                num_heads,
                                num_kv_heads,
                                head_dim,
                                is_cross,
                            },
                            k_ty.clone(),
                        ),
                        (
                            Op::MultiHeadAttnGradV {
                                fwd_node,
                                num_heads,
                                num_kv_heads,
                                head_dim,
                                is_cross,
                            },
                            k_ty,
                        ),
                    ];
                    let mut outputs = vec![o];
                    for (op, ty) in grads {
                        outputs.push(g.add_raw_node(op, inputs.clone(), ty));
                    }
                    g.set_outputs(outputs);
                    g
                }
            }
        };
        fn q_rows(g: &Graph, q: NodeId) -> usize {
            g.node(q).ty.shape[0]
        }
        let targets = [
            (crate::codegen::CoopCaps::default(), 0, false),
            (
                crate::codegen::CoopCaps {
                    f16_tile: 16,
                    f32_tile: 0,
                    f16_attention_rows: 0,
                },
                65_536,
                true,
            ),
            (
                crate::codegen::CoopCaps {
                    f16_tile: 0,
                    f32_tile: 8,
                    f16_attention_rows: 0,
                },
                32_768,
                false,
            ),
        ];
        // Cross attention is inference-only, so it has no training form.
        let all = [Form::Forward, Form::Backward, Form::Training];
        let pairs = [
            (full, self_mha, &self_shapes[..], &all[..]),
            (cross, cross_mha, &cross_shapes[..], &all[..2]),
        ];
        for (wrapper, general, shapes, forms) in pairs {
            for &shape in shapes {
                for &form in forms {
                    for (caps, bytes, reduced) in targets {
                        let plan = |build| {
                            compile_with_caps_policy(
                                &graph(build, shape, form),
                                &CompileOptions::default(),
                                caps,
                                bytes,
                                reduced,
                            )
                        };
                        let (a, b) = (plan(wrapper), plan(general));
                        let context = format!("{shape:?} {form:?} {caps:?}");
                        assert_eq!(a.dispatch_inventory(), b.dispatch_inventory(), "{context}");
                        assert_eq!(a.dataflow_digest(), b.dataflow_digest(), "{context}");
                    }
                }
            }
        }
    }

    #[test]
    fn forward_attention_masks_have_explicit_lengths() {
        fn params(kind: u32) -> AttentionParams {
            let mut g = Graph::new();
            let q = g.input("q", &[33, 16]);
            let kv_rows = if kind == 4 { 29 } else { 33 };
            let k = g.input("k", &[kv_rows, 8]);
            let v = g.input("v", &[kv_rows, 8]);
            let out = match kind {
                0 => g.causal_attention(q, k, v, 2, 1, 8),
                1 => g.sliding_window_attention(q, k, v, 2, 1, 8, 7),
                2 => g.block_causal_attention(q, k, v, 2, 1, 8, 17),
                3 => g.full_attention(q, k, v, 2, 1, 8),
                4 => g.cross_attention(q, k, v, 2, 1, 8),
                _ => unreachable!(),
            };
            g.set_outputs(vec![out]);
            AttentionParams::from_words(&compile(&g).dispatches[0].params).unwrap()
        }

        for (kind, kv_seq, window_size, causal_rows) in [
            (0, 33, 0, 33),
            (1, 33, 7, 33),
            (2, 33, 0, 17),
            (3, 33, 0, 0),
            (4, 29, 0, 0),
        ] {
            assert_eq!(
                params(kind),
                AttentionParams {
                    q_seq: 33,
                    kv_seq,
                    packed_heads: (2 << 16) | 1,
                    head_dim: 8,
                    window_size,
                    causal_rows,
                    _pad1: 0,
                    _pad2: 0,
                }
            );
        }
    }

    #[test]
    fn rope_dispatches_tile_across_portable_grid_dimensions() {
        const SEQ: usize = 8_192;
        const DIM: usize = 4_096;
        const HEAD_DIM: u32 = 128;

        let mut g = Graph::new();
        let x = g.input("x", &[SEQ, DIM]);
        let offset = g.input_u32("offset", &[1]);
        let factors = g.input("factors", &[HEAD_DIM as usize / 2]);
        let positions = g.input_u32("positions", &[SEQ]);
        let axial_positions = g.input("axial_positions", &[SEQ, 3]);
        let mut outputs = vec![
            g.rope(x, 10_000.0, HEAD_DIM),
            g.rope_dynamic_offset(x, 10_000.0, offset, HEAD_DIM),
            g.rope_dynamic_offset_factors(x, 10_000.0, offset, HEAD_DIM, factors),
            g.rope_with_positions(x, 10_000.0, positions, HEAD_DIM),
            g.axial_rope_with_positions(x, 10_000.0, axial_positions, HEAD_DIM, [16, 56, 56]),
        ];
        let x_ty = g.node(x).ty.clone();
        outputs.push(g.add_raw_node(
            Op::RoPEGrad {
                theta: 10_000.0,
                pos_offset: 0,
                head_dim: HEAD_DIM,
            },
            vec![x],
            x_ty.clone(),
        ));
        outputs.push(g.add_raw_node(
            Op::CausalAttentionRoPE {
                num_heads: 32,
                num_kv_heads: 32,
                head_dim: HEAD_DIM,
                rope_theta: 10_000.0,
            },
            vec![x, x, x],
            x_ty,
        ));
        g.set_outputs(outputs);

        let plan = compile(&g);
        let rope_dispatches: Vec<_> = plan
            .dispatches
            .iter()
            .filter(|dispatch| {
                matches!(
                    dispatch.shader,
                    ShaderEntry::RoPE
                        | ShaderEntry::RoPEGrad
                        | ShaderEntry::RoPEDynamic
                        | ShaderEntry::RoPEDynamicFactors
                        | ShaderEntry::RoPEPositions
                        | ShaderEntry::AxialRoPE
                )
            })
            .collect();
        assert_eq!(rope_dispatches.len(), 8);
        for dispatch in rope_dispatches {
            assert_eq!(dispatch.workgroups, [32_768, 2, 1]);
            assert!(workgroups_within_portable_limits(dispatch.workgroups));
            let axes_dim = if dispatch.shader == ShaderEntry::AxialRoPE {
                [16, 56, 56]
            } else {
                [0; 3]
            };
            assert_eq!(
                RoPEParams::from_words(&dispatch.params).unwrap(),
                RoPEParams {
                    axes_dim,
                    ..RoPEParams::new(SEQ as u32, DIM as u32, 10_000.0, HEAD_DIM)
                }
            );
        }
    }

    #[test]
    fn rope_dispatches_preserve_static_offsets() {
        let mut g = Graph::new();
        let x = g.input("x", &[3, 32]);
        let offset = g.input_u32("offset", &[1]);
        let factors = g.input("factors", &[8]);
        let outputs = vec![
            g.rope_with_offset(x, 1234.0, 7, 16),
            g.rope_dynamic_offset(x, 1234.0, offset, 16),
            g.rope_dynamic_offset_factors(x, 1234.0, offset, 16, factors),
            g.rope_grad(x, 1234.0, 7, 16),
        ];
        for &output in &outputs {
            match g.nodes_mut()[output as usize].op {
                Op::RoPE {
                    ref mut pos_offset, ..
                } => *pos_offset = 7,
                Op::RoPEGrad { .. } => {}
                _ => unreachable!(),
            }
        }
        g.set_outputs(outputs);
        let plan = compile(&g);
        assert_eq!(plan.dispatches.len(), 4);
        for dispatch in &plan.dispatches {
            assert_eq!(
                RoPEParams::from_words(&dispatch.params).unwrap(),
                RoPEParams {
                    pos_offset: 7,
                    ..RoPEParams::new(3, 32, 1234.0, 16)
                }
            );
        }
    }

    #[test]
    fn attention_backward_dispatches_encode_full_uniforms() {
        for causal in [false, true] {
            let mut g = Graph::new();
            let q = g.parameter("q", &[7, 32]);
            let k = g.parameter("k", &[7, 16]);
            let v = g.parameter("v", &[7, 16]);
            let y = if causal {
                g.sliding_window_attention(q, k, v, 2, 1, 16, 3)
            } else {
                g.full_attention(q, k, v, 2, 1, 16)
            };
            let loss = g.sum_all(y);
            g.set_outputs(vec![loss]);
            let plan = compile(&crate::autodiff::differentiate(&g));
            let backward: Vec<_> = plan
                .dispatches
                .iter()
                .filter(|d| matches!(d.shader, ShaderEntry::AttentionGrad(_)))
                .collect();
            assert_eq!(backward.len(), 2);
            for dispatch in backward {
                assert_eq!(
                    AttentionParams::from_words(&dispatch.params).unwrap(),
                    AttentionParams {
                        q_seq: 7,
                        kv_seq: if causal { 0 } else { 7 },
                        packed_heads: (2 << 16) | 1,
                        head_dim: 16,
                        window_size: if causal { 3 } else { 0 },
                        causal_rows: 0,
                        _pad1: 0,
                        _pad2: 0,
                    }
                );
            }
        }
    }

    #[test]
    fn short_cross_attention_selects_coop_grad_kv() {
        // The scalar flash heuristic uses BQ=128 at head_dim=64, so a
        // SmolVLA-shaped 16-position KV span selects MultiHeadAttn. The
        // cooperative GradKV kernel has its own BKV=16 geometry and must not
        // inherit that unrelated scalar decision.
        let mut g = Graph::new();
        let q = g.parameter("q", &[50, 15 * 64]);
        let k = g.parameter("k", &[16, 5 * 64]);
        let v = g.parameter("v", &[16, 5 * 64]);
        let attention = g.multi_head_attn(q, k, v, 15, 5, 64, true);
        let loss = g.sum_all(attention);
        g.set_outputs(vec![loss]);
        let differentiated = crate::autodiff::differentiate(&g);

        let plan = compile_with_caps_policy(
            &differentiated,
            &CompileOptions::default(),
            crate::codegen::CoopCaps {
                f16_tile: 16,
                f32_tile: 0,
                f16_attention_rows: 0,
            },
            49_152,
            true,
        );

        assert!(
            plan.dispatches
                .iter()
                .any(|dispatch| dispatch.shader == grad(Part::KV, COOP_F16))
        );
        assert!(
            plan.dispatches
                .iter()
                .all(|dispatch| { dispatch.shader != grad(Part::KV, Path::Rowwise) })
        );
    }

    #[test]
    fn coop_f32_attention_backward_requires_qualified_shape_and_storage() {
        for (tile, head_dim, q_seq, kv_seq, bytes, expected) in [
            (8, 64, 129, 145, 18_624, [true, true]),
            (8, 64, 129, 145, 18_623, [false, false]),
            (0, 64, 129, 145, 32_768, [false, false]),
            (16, 64, 129, 145, 18_624, [false, false]),
            (16, 64, 129, 145, 18_623, [false, false]),
            (8, 128, 129, 145, 32_768, [false, false]),
            (8, 64, 50, 145, 32_768, [false, false]),
            (8, 64, 129, 16, 32_768, [false, false]),
            (8, 64, 16 * 65_535, 128, 32_768, [true, true]),
            (8, 64, 16 * 65_536, 128, 32_768, [false, true]),
            (8, 64, 128, 16 * 65_535, 32_768, [true, true]),
            (8, 64, 128, 16 * 65_536, 32_768, [true, false]),
        ] {
            let mut graph = Graph::new();
            let q = graph.parameter("q", &[q_seq, head_dim]);
            let k = graph.parameter("k", &[kv_seq, head_dim]);
            let v = graph.parameter("v", &[kv_seq, head_dim]);
            let attention = graph.multi_head_attn(q, k, v, 1, 1, head_dim as u32, true);
            let loss = graph.sum_all(attention);
            graph.set_outputs(vec![loss]);
            let backward = crate::autodiff::differentiate(&graph);
            let plan = compile_with_caps(
                &backward,
                &CompileOptions::default(),
                crate::codegen::CoopCaps {
                    f16_tile: 0,
                    f32_tile: tile,
                    f16_attention_rows: 0,
                },
                bytes,
            );
            for (shader, expected) in [
                (grad(Part::Q, COOP_F32), expected[0]),
                (grad(Part::KV, COOP_F32), expected[1]),
            ] {
                assert_eq!(
                    plan.dispatches
                        .iter()
                        .any(|dispatch| dispatch.shader == shader),
                    expected,
                    "{shader:?}",
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "dense matrix products read the left operand as F32, not F16")]
    fn reduced_left_matrix_operands_are_not_read_as_f32() {
        // Only B carries a `WeightFormat`. The ordinary kernels used to bind
        // this F16 operand as F32 and return unrelated values.
        let mut graph = Graph::new();
        let a = graph.parameter_f16("a", &[4, 8]);
        let b = graph.parameter("b", &[8, 4]);
        let y = graph.matmul(a, b);
        graph.set_outputs(vec![y]);
        compile(&graph);
    }

    #[test]
    #[should_panic(expected = "matrix addends are F32, not F16")]
    fn reduced_matrix_addends_are_not_read_as_f32() {
        let mut graph = Graph::new();
        let a = graph.input("a", &[4, 8]);
        let b = graph.parameter_f16("b", &[8, 4]);
        let bias = graph.parameter_f16("bias", &[4, 4]);
        let y = graph.matmul(a, b);
        let node = &mut graph.nodes_mut()[y as usize];
        node.op = Op::FusedMatMulAdd;
        node.inputs.push(bias);
        graph.set_outputs(vec![y]);
        compile(&graph);
    }

    #[test]
    #[should_panic(expected = "selected native-f32 attention is unsupported")]
    fn extracted_native_attention_cannot_silently_fall_back() {
        let mut graph = Graph::new();
        let q = graph.input("q", &[129, 64]);
        let k = graph.input("k", &[129, 64]);
        let v = graph.input("v", &[129, 64]);
        let y = graph.multi_head_attn(q, k, v, 1, 1, 64, true);
        graph.nodes_mut()[y as usize].attention_impl =
            Some(crate::graph::AttentionImpl::CooperativeF32);
        graph.set_outputs(vec![y]);
        // Reusing an extracted native graph with the disabled precision policy
        // must fail at compilation, before a scalar result could be mislabeled.
        compile_with_caps(&graph, &Default::default(), Default::default(), 32768);
    }

    #[test]
    fn coop_f32_attention_backward_respects_independent_scalar_layouts() {
        for (q_cap, kv_cap) in [(Some(4), None), (None, Some(8))] {
            let mut graph = Graph::new();
            let q = graph.parameter("q", &[129, 64]);
            let k = graph.parameter("k", &[145, 64]);
            let v = graph.parameter("v", &[145, 64]);
            let attention = graph.multi_head_attn(q, k, v, 1, 1, 64, true);
            let loss = graph.sum_all(attention);
            graph.set_outputs(vec![loss]);
            let mut backward = crate::autodiff::differentiate(&graph);
            for node in backward.nodes_mut() {
                match node.op {
                    Op::MultiHeadAttnGradQ { .. } => node.attention_ept_cap = q_cap,
                    Op::MultiHeadAttnGradK { .. } => node.attention_ept_cap = kv_cap,
                    _ => {}
                }
            }
            let plan = compile_with_caps(
                &backward,
                &CompileOptions::default(),
                crate::codegen::CoopCaps {
                    f16_tile: 0,
                    f32_tile: 8,
                    f16_attention_rows: 0,
                },
                32_768,
            );
            for (cap, cooperative, scalar) in [
                (q_cap, grad(Part::Q, COOP_F32), grad(Part::Q, Path::Flash)),
                (
                    kv_cap,
                    grad(Part::KV, COOP_F32),
                    grad(Part::KV, Path::Flash),
                ),
            ] {
                let dispatch = plan
                    .dispatches
                    .iter()
                    .find(|dispatch| dispatch.shader == cooperative || dispatch.shader == scalar)
                    .unwrap();
                if let Some(ept_cap) = cap {
                    assert_eq!(dispatch.shader, scalar);
                    assert_eq!(dispatch.kernel, Kernel::AttentionBackward { ept_cap });
                } else {
                    assert_eq!(dispatch.shader, cooperative);
                    assert_eq!(dispatch.kernel, Kernel::Default);
                }
            }
        }
    }

    #[test]
    fn cooperative_attention_respects_shared_memory_limits() {
        let caps = crate::codegen::CoopCaps {
            f16_tile: 16,
            f32_tile: 0,
            f16_attention_rows: 0,
        };
        let options = CompileOptions {
            flash_backward_coop: true,
            ..CompileOptions::default()
        };
        for (head_dim, bytes, expected) in [
            (64, 0, [false, false, false]),
            (64, 26_623, [true, false, false]),
            (64, 26_624, [true, true, false]),
            (64, 27_392, [true, true, true]),
            (128, 47_359, [true, false, false]),
            (128, 47_360, [true, true, false]),
            (128, 48_128, [true, true, true]),
            (128, 49_152, [true, true, true]),
            (256, 89_600, [true, true, true]),
            (512, 65_536, [false, false, false]),
        ] {
            let mut graph = Graph::new();
            let shape = [32, head_dim as usize];
            let q = graph.parameter("q", &shape);
            let k = graph.parameter("k", &shape);
            let v = graph.parameter("v", &shape);
            let attention = graph.causal_attention(q, k, v, 1, 1, head_dim);
            let loss = graph.sum_all(attention);
            graph.set_outputs(vec![loss]);
            let differentiated = crate::autodiff::differentiate(&graph);
            let plan = compile_with_caps(&differentiated, &options, caps, bytes);
            for (shader, wanted) in [
                ShaderEntry::FlashAttentionCoop,
                grad(Part::Q, COOP_F16),
                grad(Part::KV, COOP_F16),
            ]
            .into_iter()
            .zip(expected)
            {
                assert_eq!(
                    plan.dispatches
                        .iter()
                        .any(|dispatch| dispatch.shader == shader),
                    wanted,
                    "{shader:?}, head_dim={head_dim}, shared_memory_bytes={bytes}",
                );
            }
        }
    }

    #[test]
    fn profile_families_cover_representative_kernel_shapes() {
        assert_eq!(ShaderEntry::MatMul.profile_family(), "matrix");
        assert_eq!(ShaderEntry::FlashAttention.profile_family(), "attention");
        assert_eq!(
            ShaderEntry::Conv2dGemmCoopGen(3, 3, 1).profile_family(),
            "convolution_spatial"
        );
        assert_eq!(
            ShaderEntry::LayerNormGradX.profile_family(),
            "normalization_reduction"
        );
        assert_eq!(ShaderEntry::SwiGLUGradGate.profile_family(), "pointwise");
        assert_eq!(ShaderEntry::Transpose.profile_family(), "data_movement");
        assert_eq!(ShaderEntry::AdamUpdate.profile_family(), "optimizer");

        let mut graph = Graph::new();
        let input = graph.input("input", &[4, 8]);
        let output = graph.softmax(input);
        graph.set_outputs(vec![output]);
        let plan = compile(&graph);
        assert!(
            plan.dispatches
                .iter()
                .any(|dispatch| dispatch.reduction().is_some())
        );
        assert!(
            plan.dispatches
                .iter()
                .filter(|dispatch| dispatch.reduction().is_some())
                .all(|dispatch| dispatch.profile_family() == "normalization_reduction")
        );
    }

    #[test]
    fn group_norm_only_splits_when_there_is_parallel_work_to_gain() {
        let make_plan = |spatial: u32| {
            let mut graph = Graph::new();
            let channels = 8;
            let groups = 8;
            let input = graph.input("input", &[(channels * spatial) as usize]);
            let weight = graph.parameter("weight", &[channels as usize]);
            let bias = graph.parameter("bias", &[channels as usize]);
            let output =
                graph.group_norm(input, weight, bias, 1, channels, spatial, groups, 1.0e-5);
            graph.set_outputs(vec![output]);
            compile(&graph)
        };

        let small = make_plan(256);
        assert_eq!(small.dispatches.len(), 1);
        assert_eq!(small.dispatches[0].shader, ShaderEntry::GroupNorm);

        let large = make_plan(8202);
        assert_eq!(large.dispatches.len(), 2);
        assert_eq!(large.dispatches[0].shader, ShaderEntry::GroupNormStats);
        assert_eq!(large.dispatches[1].shader, ShaderEntry::GroupNormApply);
        let chunks = large.dispatches[1].params[5];
        assert_eq!(chunks, 3);
        assert_eq!(8202 % chunks, 0);
        assert_eq!(large.dispatches[0].workgroups[0], 8 * chunks);
        assert_eq!(large.dispatches[0].params, large.dispatches[1].params);
    }

    #[test]
    fn dataflow_digest_reads_every_slice_epilogue_input() {
        let mut g = Graph::new();
        let x = g.input("x", &[64, 64]);
        let mut outputs = Vec::new();
        for name in ["q", "v"] {
            let w = g.parameter(&format!("w{name}"), &[64, 64]);
            outputs.push(g.matmul(x, w));
        }
        let q = g.parameter("bq", &[64]);
        let v = g.parameter("bv", &[64]);
        outputs.extend([q, v]);
        g.set_outputs(outputs);
        let mut plan = compile(&g);
        schedule_dispatches(&mut plan, false, true);
        let batch = plan
            .dispatches
            .iter()
            .position(|d| d.horizontal_batch == 2)
            .expect("the two products share a dispatch");
        let bias = |name: &str| plan.param_buffers.iter().find(|p| p.0 == name).unwrap().1;
        let (q, v) = (bias("bq"), bias("bv"));
        // Slice 1's bias, as fusing `y + b` into both products leaves it.
        plan.dispatches[batch].horizontal_epilogue_inputs = vec![v];
        let before = plan.dataflow_digest();
        plan.dispatches[batch].horizontal_epilogue_inputs = vec![q];
        assert_ne!(plan.dataflow_digest(), before);
    }

    #[test]
    fn dataflow_digest_matches_fill_and_uniform_constant() {
        let mut g_fill = Graph::new();
        let x1 = g_fill.input("x", &[32]);
        let c1 = g_fill.fill(0.25, &[32]);
        let y1 = g_fill.concat(x1, c1, 1, 4, 4, 8);
        g_fill.set_outputs(vec![y1]);

        let mut g_const = Graph::new();
        let x2 = g_const.input("x", &[32]);
        let c2 = g_const.constant(vec![0.25; 32], &[32]);
        let y2 = g_const.concat(x2, c2, 1, 4, 4, 8);
        g_const.set_outputs(vec![y2]);

        let p_fill = compile(&g_fill);
        let p_const = compile(&g_const);
        assert_eq!(
            p_fill.dataflow_digest(),
            p_const.dataflow_digest(),
            "Fill and bit-identical uniform Constant must produce the same dataflow digest"
        );
    }

    #[test]
    fn fuse_prologues_folds_transpose_embedding_and_permute() {
        // 1. Transpose(A) -> MatMul folds into 1 MatMulAT dispatch.
        {
            let mut g = Graph::new();
            let a = g.input("a", &[32, 16]);
            let b = g.parameter("b", &[32, 24]);
            let at = g.transpose(a);
            let out = g.matmul(at, b);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMulAT);
            assert_eq!(plan.dispatches[0].mnk(), Some((16, 24, 32)));
        }

        // 2. Transpose(B) -> MatMul folds into 1 MatMulBT dispatch.
        {
            let mut g = Graph::new();
            let a = g.input("a", &[16, 32]);
            let b = g.parameter("b", &[24, 32]);
            let bt = g.transpose(b);
            let out = g.matmul(a, bt);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMulBT);
            assert_eq!(plan.dispatches[0].mnk(), Some((16, 24, 32)));
        }

        // 3. Embedding -> MatMul -> BiasAdd -> ReLU -> Transpose fuses into 1 single dispatch!
        {
            let mut g = Graph::new();
            let ids = g.input_u32("ids", &[16]);
            let table = g.parameter("table", &[64, 32]);
            let w = g.parameter("w", &[32, 24]);
            let bias = g.parameter("bias", &[24]);
            let emb = g.embedding(ids, table);
            let mm = g.matmul(emb, w);
            let biased = g.bias_add(mm, bias);
            let act = g.relu(biased);
            let out = g.transpose(act);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            let d = &plan.dispatches[0];
            assert_eq!(d.shader, ShaderEntry::MatMul);
            assert!(matches!(
                d.matmul_prologue
                    .as_ref()
                    .and_then(|p| p.gather.as_ref())
                    .and_then(|g| g.map.indirection),
                Some(Indirection {
                    bound: IndexBound::Clamp(64),
                    ..
                })
            ));
            let epi = d.matmul_epilogue.as_ref().expect("fused epilogue");
            assert_eq!(epi.inputs.len(), 1);
            assert_eq!(epi.scatter, Some(IndexMap::transpose_2d()));
        }

        // 4. Permute -> MatMul fuses into 1 MatMul dispatch with affine Permute IndexMap.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[2, 8, 4]);
            let p = g.permute(x, &[0, 2, 1]);
            let p2d = g.reshape(p, &[8, 8]);
            let w = g.parameter("w", &[8, 16]);
            let out = g.matmul(p2d, w);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert!(
                plan.dispatches[0]
                    .matmul_prologue
                    .as_ref()
                    .and_then(|pr| pr.gather.as_ref())
                    .is_some_and(|g| g.paired_offset.is_none() && g.map.indirection.is_none())
            );
        }

        // 5. RmsNorm -> MatMul -> BiasAdd -> ReLU composes prologue + epilogue on coop.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 64]);
            let w_norm = g.parameter("w_norm", &[64]);
            let w = g.parameter("w", &[64, 64]);
            let bias = g.parameter("bias", &[64]);
            let normed = g.rms_norm(x, w_norm, 1e-5);
            let mm = g.matmul(normed, w);
            let biased = g.bias_add(mm, bias);
            let out = g.relu(biased);
            g.set_outputs(vec![out]);
            let mut plan = compile(&g);
            let mm_idx = plan
                .dispatches
                .iter()
                .position(|d| d.shader == ShaderEntry::MatMul)
                .expect("matmul");
            plan.dispatches[mm_idx].kernel = Kernel::Cooperative;
            fuse_rmsnorm_prologues(&mut plan);
            let mm = &plan.dispatches[mm_idx];
            assert!(mm.matmul_prologue.is_some(), "expected RmsNorm prologue");
            assert!(mm.matmul_epilogue.is_some(), "expected Bias+ReLU epilogue");
        }
    }

    #[test]
    fn fuse_epilogues_covers_gemv_and_conv2d_grad_input() {
        // 1. Forward GEMV (M=1, N%4==0) -> BiasAdd -> SiLU fuses into 1 MatMulGemv dispatch.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[1, 64]);
            let w = g.parameter("w", &[64, 128]);
            let b = g.parameter("b", &[128]);
            let h = g.matmul(x, w);
            let h = g.bias_add(h, b);
            let out = g.silu(h);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMulGemv);
            let epi = plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .expect("expected fused GEMV epilogue");
            assert_eq!(epi.inputs.len(), 1);
            assert!(epi.scatter.is_none());
        }

        // 2. BT GEMV (M=1, non-multiple-of-4 N) -> BiasAdd -> SiLU fuses into 1 MatMulGemvBT dispatch.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[1, 64]);
            let w = g.parameter("w", &[19, 64]);
            let b = g.parameter("b", &[19]);
            let h = g.matmul_bt(x, w);
            let h = g.bias_add(h, b);
            let out = g.silu(h);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMulGemvBT);
            let epi = plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .expect("expected fused GEMV BT epilogue");
            assert_eq!(epi.inputs.len(), 1);
        }

        // 3. RmsNorm -> GEMV -> BiasAdd -> CacheWrite composes into 1 dispatch.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[1, 64]);
            let nw = g.parameter("nw", &[64]);
            let w = g.parameter("w", &[64, 128]);
            let b = g.parameter("b", &[128]);
            let cache = g.parameter("cache", &[32, 128]);
            let pos = g.input_u32("pos", &[1]);
            let n = g.rms_norm(x, nw, 1e-5);
            let h = g.matmul(n, w);
            let h = g.bias_add(h, b);
            let out = g.cache_write(h, cache, pos);
            g.set_outputs(vec![out]);
            let mut plan = compile(&g);
            fuse_rmsnorm_into_gemv(&mut plan);
            assert_eq!(plan.dispatches.len(), 1);
            let d = &plan.dispatches[0];
            assert_eq!(d.shader, ShaderEntry::MatMulGemv);
            assert!(d.gemv_rmsnorm.is_some());
            let epi = d
                .matmul_epilogue
                .as_ref()
                .expect("fused epilogue + scatter");
            assert_eq!(epi.inputs.len(), 1);
            assert_eq!(
                epi.scatter.as_ref().and_then(IndexMap::cache_write_rows),
                Some(32)
            );
        }

        // 4. Backward Conv2d -> ReLU -> Conv2d fuses ReluGrad into Conv2dGradInputGemm.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[2 * 8 * 16 * 16]);
            let w1 = g.parameter("w1", &[8 * 8 * 3 * 3]);
            let w2 = g.parameter("w2", &[8 * 8 * 3 * 3]);
            let h = g.conv2d(x, w1, 2, 8, 16, 16, 8, 3, 3, 1, 1);
            let h = g.relu(h);
            let y = g.conv2d(h, w2, 2, 8, 16, 16, 8, 3, 3, 1, 1);
            let loss = g.mean_all(y);
            g.set_outputs(vec![loss]);
            let (plan, _) = crate::train::compile_training_graph(&g);
            let grad_in = plan
                .dispatches
                .iter()
                .find(|d| {
                    matches!(
                        d.shader,
                        ShaderEntry::Conv2dGradInputGemm
                            | ShaderEntry::Conv2dGradInputGemmSmall
                            | ShaderEntry::Conv2dGradInputGemm16
                    )
                })
                .expect("expected Conv2dGradInputGemm dispatch");
            assert!(
                grad_in.matmul_epilogue.is_some(),
                "expected ReluGrad fused into Conv2dGradInputGemm epilogue"
            );
        }
    }

    #[test]
    fn fuse_prologues_covers_paired_slice_and_winograd_input() {
        // 1. SwiGLUConcat -> MatMul (prefill M=16) fuses into 1 MatMul with PairedSlice.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[16, 128]);
            let w = g.parameter("w", &[64, 32]);
            let gated = g.swiglu_concat(x);
            let out = g.matmul(gated, w);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMul);
            let pro = plan.dispatches[0]
                .matmul_prologue
                .as_ref()
                .expect("expected PairedSlice prologue");
            assert!(pro.inputs.is_empty());
            assert_eq!(pro.gather, Some(LoadGather::paired(128, 64)));
            assert!(pro.dag.is_some());
        }

        // 2. GeGLUConcat -> MatMulGemv -> BiasAdd -> SiLU fuses into 1 GEMV with prologue + epilogue.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[1, 128]);
            let w = g.parameter("w", &[64, 32]);
            let b = g.parameter("b", &[32]);
            let gated = g.geglu_concat(x);
            let h = g.matmul(gated, w);
            let h = g.bias_add(h, b);
            let out = g.silu(h);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMulGemv);
            assert_eq!(
                plan.dispatches[0]
                    .matmul_prologue
                    .as_ref()
                    .and_then(|p| p.gather.as_ref()),
                Some(&LoadGather::paired(128, 64))
            );
            assert!(plan.dispatches[0].matmul_epilogue.is_some());
        }

        // 3. Upsample2x -> SiLU -> Conv2d(3x3, stride 1) fuses BOTH Upsample2x and SiLU into WinogradInputTransform.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[64 * 8 * 8]);
            let w = g.parameter("w", &[64 * 64 * 9]);
            let up = g.upsample_2x(x, 1, 64, 8, 8);
            let act = g.silu(up);
            let out = g.conv2d(act, w, 1, 64, 16, 16, 64, 3, 3, 1, 1);
            g.set_outputs(vec![out]);
            crate::optimize::apply_winograd_conv_fusions(
                &mut g,
                &mut Vec::new(),
                &Default::default(),
            );
            let plan = compile(&g);
            assert!(
                !plan
                    .dispatches
                    .iter()
                    .any(|d| d.shader == ShaderEntry::Upsample2x || d.pointwise().is_some()),
                "expected Upsample2x and SiLU both absorbed into WinogradInputTransform"
            );
            let wino_in = plan
                .dispatches
                .iter()
                .find(|d| d.shader == ShaderEntry::WinogradInputTransform)
                .expect("expected WinogradInputTransform");
            let pro = wino_in
                .matmul_prologue
                .as_ref()
                .expect("expected fused Winograd prologue");
            assert_eq!(
                pro.gather,
                Some(LoadGather::new(IndexMap::upsample_2x(8, 8)))
            );
            assert!(pro.dag.is_some());
        }
    }

    #[test]
    fn fuse_epilogues_covers_pairwise_rope_on_gemv_and_matmul() {
        // 1. RmsNorm -> GEMV -> BiasAdd -> RoPEDynamic -> CacheWrite collapses into 1 dispatch.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[1, 64]);
            let nw = g.parameter("nw", &[64]);
            let w = g.parameter("w", &[64, 128]);
            let b = g.parameter("b", &[128]);
            let cache = g.parameter("cache", &[32, 128]);
            let pos = g.input_u32("pos", &[1]);
            let n = g.rms_norm(x, nw, 1e-5);
            let h = g.matmul(n, w);
            let h = g.bias_add(h, b);
            let r = g.rope_dynamic_offset(h, 10000.0, pos, 64);
            let out = g.cache_write(r, cache, pos);
            g.set_outputs(vec![out]);
            let mut plan = compile(&g);
            fuse_rmsnorm_into_gemv(&mut plan);
            assert_eq!(plan.dispatches.len(), 1);
            let d = &plan.dispatches[0];
            assert_eq!(d.shader, ShaderEntry::MatMulGemv);
            assert!(d.gemv_rmsnorm.is_some());
            let epi = d.matmul_epilogue.as_ref().expect("fused RoPE + CacheWrite");
            assert_eq!(epi.inputs.len(), 1);
            assert!(matches!(
                epi.neighbour,
                Some(NeighbourStage::RoPE { head_dim: 64, .. })
            ));
            assert_eq!(
                epi.scatter.as_ref().and_then(IndexMap::cache_write_rows),
                Some(32)
            );
            let cols = d.gemv_shape().map_or(1, |s| s.column_groups.max(1));
            assert_eq!(d.workgroups, [(128u32 / 8).div_ceil(cols), 1, 1]);
        }

        // 2. MatMul -> BiasAdd -> RoPE -> Permute (head split) collapses into 1 dispatch.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 64]);
            let w = g.parameter("w", &[64, 128]);
            let b = g.parameter("b", &[128]);
            let h = g.matmul(x, w);
            let h = g.bias_add(h, b);
            let r = g.rope(h, 10000.0, 64);
            let rs = g.reshape(r, &[32, 2, 64]);
            let out = g.permute(rs, &[1, 0, 2]);
            g.set_outputs(vec![out]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            let epi = plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .expect("fused Bias + RoPE + Permute");
            assert_eq!(epi.inputs.len(), 1);
            assert!(matches!(
                epi.neighbour,
                Some(NeighbourStage::RoPE { head_dim: 64, .. })
            ));
            assert!(
                epi.scatter
                    .as_ref()
                    .is_some_and(|s| s.indirection.is_none())
            );
        }

        // 3. Pinned narrow ScalarMatmul (32-wide) must NOT absorb head_dim=64 RoPE.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 64]);
            let w = g.parameter("w", &[64, 128]);
            let h = g.matmul(x, w);
            g.nodes_mut()[h as usize].matmul_impl = Some(crate::graph::MatmulImpl {
                shape: crate::codegen::ScalarMatmulShape {
                    tile_size: 32,
                    tile_n: 0,
                    k_stage: 16,
                    interleave_columns: false,
                    unroll_k: false,
                    vector_fragments: false,
                },
                splits: 1,
            });
            let r = g.rope(h, 10000.0, 64);
            g.set_outputs(vec![r]);
            let plan = compile(&g);
            assert_eq!(
                plan.dispatches.len(),
                2,
                "pinned 32-wide ScalarMatmul must leave head_dim=64 RoPE materialized"
            );
            assert!(plan.dispatches[0].matmul_epilogue.is_none());
        }
    }

    #[test]
    fn fuse_epilogues_covers_swiglu_geglu_concat_grad_and_rope_grad() {
        // 1. Training backward of MatMul -> SwiGLUConcat -> MatMul fuses SwiGLUConcatGrad
        //    into MatMulBT as a PairedStore + row_strided_col scatter.
        for (is_geglu, forbidden_shader) in [
            (false, ShaderEntry::SwiGLUConcatGrad),
            (true, ShaderEntry::GeGLUConcatGrad),
        ] {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 64]);
            let w1 = g.parameter("w1", &[64, 128]);
            let w2 = g.parameter("w2", &[64, 64]);
            let gu = g.matmul(x, w1);
            let act = if is_geglu {
                g.geglu_concat(gu)
            } else {
                g.swiglu_concat(gu)
            };
            let out = g.matmul(act, w2);
            let sq = g.mul(out, out);
            let loss = g.mean_all(sq);
            g.set_outputs(vec![loss]);

            let train_g = crate::autodiff::differentiate(&g);
            let plan = compile(&train_g);
            assert!(
                !plan.dispatches.iter().any(|d| d.shader == forbidden_shader),
                "expected {forbidden_shader:?} absorbed into MatMulBT StoreSlot"
            );
            let fused = plan
                .dispatches
                .iter()
                .find(|d| {
                    d.shader == ShaderEntry::MatMulBT
                        && d.matmul_epilogue
                            .as_ref()
                            .is_some_and(|e| e.paired.is_some())
                })
                .expect("expected MatMulBT with PairedStore epilogue");
            let epi = fused.matmul_epilogue.as_ref().unwrap();
            assert_eq!(epi.inputs.len(), 2);
            assert_eq!(epi.inputs[0].buf, epi.inputs[1].buf);
            assert_eq!(epi.scatter, Some(IndexMap::row_strided_col(128, 0)));
            assert_eq!(epi.paired.as_ref().unwrap().offset, 64);
            assert!(!fused.unfused_epilogue.is_empty());
            plan.validate()
                .expect("paired-store training plan is valid");
        }

        // 2. MatMul -> RoPEGrad fuses into NeighbourStage::RoPE { inverse: true }.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 64]);
            let w = g.parameter("w", &[64, 64]);
            let h = g.matmul(x, w);
            let r = g.add_raw_node(
                Op::RoPEGrad {
                    theta: 10000.0,
                    pos_offset: 4,
                    head_dim: 32,
                },
                vec![h],
                crate::graph::TensorType::f32(vec![32, 64]),
            );
            g.set_outputs(vec![r]);
            let plan = compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            let epi = plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .expect("expected fused RoPEGrad epilogue");
            assert!(matches!(
                epi.neighbour,
                Some(NeighbourStage::RoPE {
                    head_dim: 32,
                    position: RoPEPosition::Static { pos_offset: 4 },
                    inverse: true,
                    ..
                })
            ));
            plan.validate().expect("RoPEGrad plan is valid");
        }
    }
}
