//! Dense matrix products: `C = A·B`, `Aᵀ·B` and `A·Bᵀ`, each optionally
//! `+ D`.
//!
//! F32 products start with the 64-wide scalar tile kernel. Session
//! construction then picks among the paths here, and tuning challenges the
//! choice by measurement; both ask `cooperative_geometry` whether a
//! cooperative kernel is legal, so the two cannot drift apart.
//! Explicit reduced storage fixes a typed cooperative implementation of the
//! same product; other candidates cannot replace its storage contract.
//!
//! Single-row products (GEMV), block-diagonal and batch-major layouts and
//! convolutions are separate computations with their own kernels.

use super::{Family, Rejection, occupancy};
use crate::codegen::{
    CoopConfig, CooperativeMatmulShape, MatMulOptions, MatMulTile, MatmulKnobs, MatrixTypes,
    ScalarMatmulShape, ShaderGroup, ShaderModule, TypedMatmulLayout, WorkgroupMatmulShape,
};
use crate::compile::{
    BufferRef, Dispatch, EpilogueLoadKind, InputGather, Kernel, MatMulEpilogue, MatMulPrologue,
    OutputScatter, PrologueLoadKind, ShaderEntry, WeightFormat,
};
use crate::schedule::PointwiseDAG;
use serde::{Deserialize, Serialize};

/// Scalar reductions this long use partial sums to limit F32 rounding error.
pub(crate) const LONG_SCALAR_K: u32 = 8192;

/// K partitions for a checked typed product: fill a small 32×32 output grid
/// without making each partition mostly staging work. Storage and
/// multiplication types do not change the partition contract.
pub(crate) fn matrix_splits(m: u32, n: u32, k: u32) -> u32 {
    let groups = m.div_ceil(32).saturating_mul(n.div_ceil(32)).max(1);
    occupancy::TYPED_MATMUL_SPLITS.splits(groups, k)
}

/// K partitions for a scalar product whose grid of 32×32 tiles, the
/// narrowest tuning offers, has fewer workgroups than
/// [`occupancy::SCALAR_OCCUPIED`]: aim for 128 workgroups with at least eight
/// 16-deep K stages each. A 64×1024 by 1024×256 product has 16 workgroups and
/// gets 8 partitions; on RTX 5070 and Arc B570 that takes 0.4 of the unsplit
/// time, SumRows included. A 64×256 by 256×1024 product already has 64 and
/// stays whole.
pub(crate) fn scalar_partitions(m: u32, n: u32, k: u32) -> Option<u32> {
    let groups = m.div_ceil(32).saturating_mul(n.div_ceil(32)).max(1);
    occupancy::SCALAR_MATMUL_SPLITS.multi_splits(groups, k)
}

/// Which product a dispatch computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Layout {
    /// `A·B`.
    Plain,
    /// `A·B + D`.
    PlainAdd,
    /// `Aᵀ·B`.
    TransposedA,
    /// `Aᵀ·B + D`.
    TransposedAAdd,
    /// `A·Bᵀ`.
    TransposedB,
    /// `A·Bᵀ + D`.
    TransposedBAdd,
}

impl Layout {
    pub(crate) fn from_entry(entry: &ShaderEntry) -> Option<Self> {
        Some(match *entry {
            ShaderEntry::MatMul => Self::Plain,
            ShaderEntry::FusedMatMulAdd => Self::PlainAdd,
            ShaderEntry::MatMulAT => Self::TransposedA,
            ShaderEntry::FusedMatMulATAdd => Self::TransposedAAdd,
            ShaderEntry::MatMulBT => Self::TransposedB,
            ShaderEntry::FusedMatMulBTAdd => Self::TransposedBAdd,
            _ => return None,
        })
    }

    pub(crate) fn entry_ref(self) -> &'static ShaderEntry {
        match self {
            Self::Plain => &ShaderEntry::MatMul,
            Self::PlainAdd => &ShaderEntry::FusedMatMulAdd,
            Self::TransposedA => &ShaderEntry::MatMulAT,
            Self::TransposedAAdd => &ShaderEntry::FusedMatMulATAdd,
            Self::TransposedB => &ShaderEntry::MatMulBT,
            Self::TransposedBAdd => &ShaderEntry::FusedMatMulBTAdd,
        }
    }

    pub(crate) fn group(self) -> ShaderGroup {
        match self {
            Self::Plain => ShaderGroup::MatMul,
            Self::PlainAdd => ShaderGroup::MatMulAdd,
            Self::TransposedA => ShaderGroup::MatMulAT,
            Self::TransposedAAdd => ShaderGroup::MatMulATAdd,
            Self::TransposedB => ShaderGroup::MatMulBT,
            Self::TransposedBAdd => ShaderGroup::MatMulBTAdd,
        }
    }

    pub(crate) fn of(group: ShaderGroup) -> Option<Self> {
        Some(match group {
            ShaderGroup::MatMul => Self::Plain,
            ShaderGroup::MatMulAdd => Self::PlainAdd,
            ShaderGroup::MatMulAT => Self::TransposedA,
            ShaderGroup::MatMulATAdd => Self::TransposedAAdd,
            ShaderGroup::MatMulBT => Self::TransposedB,
            ShaderGroup::MatMulBTAdd => Self::TransposedBAdd,
            _ => return None,
        })
    }

    pub(crate) fn has_addend(self) -> bool {
        matches!(
            self,
            Self::PlainAdd | Self::TransposedAAdd | Self::TransposedBAdd
        )
    }

    /// Transposed products with an addend have no 32-wide scalar kernel.
    fn transposed_with_addend(self) -> bool {
        matches!(self, Self::TransposedAAdd | Self::TransposedBAdd)
    }

    /// Encode `(m, n, k)` into the `Dispatch::params` order expected by this
    /// layout's shader entry (`[m, k, n, 0]` for plain, `[m, n, k, 0]` for
    /// transposed A/B).
    pub(crate) fn params_words(self, m: u32, n: u32, k: u32) -> Vec<u32> {
        match self {
            Self::Plain | Self::PlainAdd => vec![m, k, n, 0],
            Self::TransposedA | Self::TransposedAAdd | Self::TransposedB | Self::TransposedBAdd => {
                vec![m, n, k, 0]
            }
        }
    }
}

/// What a dense matrix product computes.
///
/// Single decoder for the six dense matmul entries (`MatMul`, `MatMulAT`,
/// `MatMulBT`, and their `Fused*Add` forms).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Product {
    pub layout: Layout,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// Storage format of B (`WeightFormat::F32` when explicit `types` govern storage).
    pub weights: WeightFormat,
    /// Explicit operand, multiplication and output types when fixed by a typed
    /// or workgroup cooperative kernel.
    pub types: Option<MatrixTypes>,
}

/// How a dense matrix product runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Variant {
    /// Compiled 64×64 scalar tiled kernel (uses session `MatmulKnobs`).
    DefaultScalar,
    /// Demoted 32×32 scalar tiled kernel (uses session `MatmulKnobs`).
    SmallScalar,
    /// Measured/specialized scalar tile shape (overrides `MatmulKnobs`).
    Scalar(ScalarMatmulShape),
    /// K-partitioned scalar tile shape (`k_partitions >= 2`).
    SplitScalar(ScalarMatmulShape),
    /// Device-configured cooperative matmul (`Kernel::Cooperative`).
    Cooperative(CoopConfig),
    /// Shared-tile native-f32 16×16 cooperative matmul.
    CooperativeTiled(CooperativeMatmulShape),
    /// Checked typed cooperative matmul.
    CooperativeTyped { specialize: bool },
    /// Workgroup/subgroup-tiled cooperative matmul.
    CooperativeWorkgroup(WorkgroupMatmulShape),
}

/// Launch geometry and uniform words for one dense product dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Launch {
    pub workgroups: [u32; 3],
    /// `[m, n, k, _pad]` bound as `MatMulParams`.
    pub params: [u32; 4],
}

impl Variant {
    /// Decode `(Variant, k_partitions)` from a dense product's [`Kernel`].
    pub(crate) fn from_kernel(
        kernel: &Kernel,
        coop_config: Option<&CoopConfig>,
    ) -> Option<(Self, u32)> {
        Some(match *kernel {
            Kernel::Default => (Self::DefaultScalar, 1),
            Kernel::SmallTile => (Self::SmallScalar, 1),
            Kernel::ScalarMatmul(shape) => (Self::Scalar(shape), 1),
            Kernel::SplitMatmul { shape, splits } => (Self::SplitScalar(shape), splits),
            Kernel::Cooperative => (Self::Cooperative(*coop_config?), 1),
            Kernel::CooperativeTiled { shape, splits } => (Self::CooperativeTiled(shape), splits),
            Kernel::CooperativeTyped {
                splits, specialize, ..
            } => (Self::CooperativeTyped { specialize }, splits),
            Kernel::CooperativeWorkgroup { shape, splits, .. } => {
                (Self::CooperativeWorkgroup(shape), splits)
            }
            _ => return None,
        })
    }
}

impl Product {
    /// Decode the dense product carried by `dispatch`, if its shader entry is
    /// one of the six dense matmul forms and its dimensions are present.
    pub(crate) fn of(dispatch: &Dispatch) -> Option<Self> {
        let layout = Layout::from_entry(&dispatch.shader)?;
        let p = &dispatch.params;
        let (a, b, c) = (p.first().copied()?, p.get(1).copied()?, p.get(2).copied()?);
        let (m, n, k) = match layout {
            Layout::Plain | Layout::PlainAdd => (a, c, b),
            Layout::TransposedA
            | Layout::TransposedAAdd
            | Layout::TransposedB
            | Layout::TransposedBAdd => (a, b, c),
        };
        let types = match dispatch.kernel {
            Kernel::CooperativeTyped { types, .. } => Some(types),
            Kernel::CooperativeWorkgroup { types, .. } => types,
            _ => None,
        };
        Some(Self {
            layout,
            m,
            n,
            k,
            weights: dispatch.weight_format,
            types,
        })
    }

    /// Compute the launch workgroup grid and uniform words for `variant` with
    /// `k_partitions` K slices (1 for unsplit products).
    pub(crate) fn launch(self, variant: Variant, k_partitions: u32) -> Launch {
        let workgroups = match variant {
            Variant::DefaultScalar => crate::compile::matmul_workgroups(self.m, self.n, 64),
            Variant::SmallScalar => crate::compile::matmul_workgroups(self.m, self.n, 32),
            Variant::Scalar(shape) => {
                crate::compile::matmul_workgroups_rect(self.m, self.n, shape.rows(), shape.cols())
            }
            Variant::SplitScalar(shape) => [
                self.n.div_ceil(shape.cols()),
                self.m.div_ceil(shape.rows()),
                k_partitions,
            ],
            Variant::Cooperative(config) => {
                let tile = config.matmul_output_tile();
                [self.m.div_ceil(tile), self.n.div_ceil(tile), 1]
            }
            Variant::CooperativeTiled(shape) => [
                self.m / CooperativeMatmulShape::ROWS,
                self.n / shape.columns,
                k_partitions,
            ],
            Variant::CooperativeTyped { .. } => {
                [self.m.div_ceil(32), self.n.div_ceil(32), k_partitions]
            }
            Variant::CooperativeWorkgroup(shape) => [
                self.m.div_ceil(shape.rows),
                self.n / shape.columns,
                k_partitions,
            ],
        };
        let pad = match variant {
            Variant::CooperativeTyped { .. } | Variant::CooperativeWorkgroup(_) => k_partitions,
            _ => workgroups[1],
        };
        Launch {
            workgroups,
            params: [self.m, self.n, self.k, pad],
        }
    }

    /// Uniform `[m, n, k, _pad]` words for a dispatch whose workgroups are
    /// already installed.
    pub(crate) fn uniform_params(self, kernel: &Kernel, workgroups: [u32; 3]) -> [u32; 4] {
        let pad = match *kernel {
            Kernel::CooperativeTyped { splits, .. }
            | Kernel::CooperativeWorkgroup { splits, .. } => splits,
            _ => workgroups[1],
        };
        [self.m, self.n, self.k, pad]
    }
}

/// Output scatter description without buffer handles: everything that affects WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum OutputScatterCode {
    Transpose2D,
    Permute {
        in_dims: Vec<u32>,
        dst_strides: Vec<u32>,
    },
    CacheWriteRow {
        cache_rows: u32,
    },
}

impl OutputScatterCode {
    pub(crate) fn from_compile(scatter: &OutputScatter) -> Self {
        match *scatter {
            OutputScatter::Transpose2D => Self::Transpose2D,
            OutputScatter::Permute {
                ref in_dims,
                ref dst_strides,
            } => Self::Permute {
                in_dims: in_dims.clone(),
                dst_strides: dst_strides.clone(),
            },
            OutputScatter::CacheWriteRow { cache_rows, .. } => Self::CacheWriteRow { cache_rows },
        }
    }

    pub(crate) fn to_compile(&self) -> OutputScatter {
        match *self {
            Self::Transpose2D => OutputScatter::Transpose2D,
            Self::Permute {
                ref in_dims,
                ref dst_strides,
            } => OutputScatter::Permute {
                in_dims: in_dims.clone(),
                dst_strides: dst_strides.clone(),
            },
            Self::CacheWriteRow { cache_rows } => OutputScatter::CacheWriteRow {
                pos_buf: BufferRef(0),
                cache_rows,
            },
        }
    }
}

/// Pairwise-stage position source without buffer handles.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RoPEPositionCode {
    Static { pos_offset: u32 },
    DynamicOffset { pos_offset: u32 },
    PerRow,
}

/// Pairwise epilogue stage without buffer handles: everything that affects WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PairwiseStageCode {
    RoPE {
        head_dim: u32,
        theta_bits: u32,
        position: RoPEPositionCode,
    },
}

impl PairwiseStageCode {
    pub(crate) fn from_compile(stage: &crate::compile::PairwiseStage) -> Self {
        use crate::compile::{PairwiseStage, RoPEPositionSource};
        match *stage {
            PairwiseStage::RoPE {
                head_dim,
                theta_bits,
                ref position,
            } => Self::RoPE {
                head_dim,
                theta_bits,
                position: match *position {
                    RoPEPositionSource::Static { pos_offset } => {
                        RoPEPositionCode::Static { pos_offset }
                    }
                    RoPEPositionSource::DynamicOffset { pos_offset, .. } => {
                        RoPEPositionCode::DynamicOffset { pos_offset }
                    }
                    RoPEPositionSource::PerRow { .. } => RoPEPositionCode::PerRow,
                },
            },
        }
    }

    pub(crate) fn to_compile(&self) -> crate::compile::PairwiseStage {
        use crate::compile::{PairwiseStage, RoPEPositionSource};
        match *self {
            Self::RoPE {
                head_dim,
                theta_bits,
                ref position,
            } => PairwiseStage::RoPE {
                head_dim,
                theta_bits,
                position: match *position {
                    RoPEPositionCode::Static { pos_offset } => {
                        RoPEPositionSource::Static { pos_offset }
                    }
                    RoPEPositionCode::DynamicOffset { pos_offset } => {
                        RoPEPositionSource::DynamicOffset {
                            pos_buf: BufferRef(0),
                            pos_offset,
                        }
                    }
                    RoPEPositionCode::PerRow => RoPEPositionSource::PerRow {
                        pos_buf: BufferRef(0),
                    },
                },
            },
        }
    }

    pub(crate) fn has_pos_buf(&self) -> bool {
        match *self {
            Self::RoPE { ref position, .. } => {
                !matches!(*position, RoPEPositionCode::Static { .. })
            }
        }
    }
}

/// Epilogue description without buffer handles: everything that affects WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct EpilogueCode {
    pub dag: PointwiseDAG,
    pub input_kinds: Vec<EpilogueLoadKind>,
    pub pairwise: Option<PairwiseStageCode>,
    pub scatter: Option<OutputScatterCode>,
}

impl EpilogueCode {
    pub(crate) fn from_compile(epi: &MatMulEpilogue) -> Self {
        Self {
            dag: epi.dag.clone(),
            input_kinds: epi.inputs.iter().map(|entry| entry.1.clone()).collect(),
            pairwise: epi.pairwise.as_ref().map(PairwiseStageCode::from_compile),
            scatter: epi.scatter.as_ref().map(OutputScatterCode::from_compile),
        }
    }

    pub(crate) fn to_compile(&self) -> MatMulEpilogue {
        MatMulEpilogue {
            dag: self.dag.clone(),
            inputs: self
                .input_kinds
                .iter()
                .map(|kind| (BufferRef(0), kind.clone()))
                .collect(),
            pairwise: self.pairwise.as_ref().map(PairwiseStageCode::to_compile),
            scatter: self.scatter.as_ref().map(OutputScatterCode::to_compile),
        }
    }
}

/// Input-gather description without buffer handles: everything that affects WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum InputGatherCode {
    Permute {
        /// Inner dimensions `[dims[1], dims[2], dims[3]]`; `dims[0]` does not
        /// appear in the generated WGSL.
        inner_dims: [u32; 3],
        in_strides: [u32; 4],
    },
    Embedding {
        table_rows: u32,
    },
    PairedSlice {
        stride: u32,
        offset: u32,
    },
    Upsample2x {
        in_h: u32,
        in_w: u32,
    },
}

impl InputGatherCode {
    pub(crate) fn from_compile(gather: &InputGather) -> Self {
        match *gather {
            InputGather::Permute { dims, in_strides } => Self::Permute {
                inner_dims: [dims[1], dims[2], dims[3]],
                in_strides,
            },
            InputGather::Embedding { table_rows, .. } => Self::Embedding { table_rows },
            InputGather::PairedSlice { stride, offset } => Self::PairedSlice { stride, offset },
            InputGather::Upsample2x { in_h, in_w } => Self::Upsample2x { in_h, in_w },
        }
    }

    pub(crate) fn to_compile(&self) -> InputGather {
        match *self {
            Self::Permute {
                inner_dims: [d1, d2, d3],
                in_strides,
            } => InputGather::Permute {
                dims: [1, d1, d2, d3],
                in_strides,
            },
            Self::Embedding { table_rows } => InputGather::Embedding {
                indices_buf: BufferRef(0),
                table_rows,
            },
            Self::PairedSlice { stride, offset } => InputGather::PairedSlice { stride, offset },
            Self::Upsample2x { in_h, in_w } => InputGather::Upsample2x { in_h, in_w },
        }
    }
}

/// Prologue description without buffer handles: everything that affects WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PrologueCode {
    pub factor_kinds: Vec<PrologueLoadKind>,
    pub dag: Option<PointwiseDAG>,
    pub gather: Option<InputGatherCode>,
}

impl PrologueCode {
    pub(crate) fn from_compile(pro: &MatMulPrologue) -> Self {
        Self {
            factor_kinds: pro.factors.iter().map(|entry| entry.1.clone()).collect(),
            dag: pro.dag.clone(),
            gather: pro.gather.as_ref().map(InputGatherCode::from_compile),
        }
    }

    pub(crate) fn to_compile(&self) -> MatMulPrologue {
        MatMulPrologue {
            factors: self
                .factor_kinds
                .iter()
                .map(|kind| (BufferRef(0), kind.clone()))
                .collect(),
            dag: self.dag.clone(),
            gather: self.gather.as_ref().map(InputGatherCode::to_compile),
        }
    }
}

/// Implementation-specific fields that determine a dense product's WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CodeImpl {
    DefaultScalar,
    SmallScalar,
    Scalar(ScalarMatmulShape),
    Register {
        mnk: [u32; 3],
        tile: RegisterTile,
    },
    SplitScalar {
        shape: ScalarMatmulShape,
        splits: u32,
    },
    Cooperative,
    CooperativeTiled {
        shape: CooperativeMatmulShape,
        splits: u32,
    },
    CooperativeTyped {
        types: MatrixTypes,
        staging: TypedMatmulLayout,
    },
    CooperativeWorkgroup {
        shape: WorkgroupMatmulShape,
        types: MatrixTypes,
        row_bounds: bool,
    },
}

/// Everything that determines a dense matrix product's compiled pipeline.
///
/// `Code` is both the pipeline-map key and the sole per-dispatch input to
/// [`module`]. Code generation receives no `&Dispatch`, so a field cannot
/// influence the generated shader without belonging to the key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Code {
    pub layout: Layout,
    pub weights: WeightFormat,
    pub implementation: CodeImpl,
    pub epilogue: Option<EpilogueCode>,
    pub prologue: Option<PrologueCode>,
}

/// Device and session context needed to lower a [`Code`] into WGSL.
pub(crate) struct CodeTarget<'a> {
    pub capabilities: &'a blade_graphics::Capabilities,
    pub knobs: MatmulKnobs,
    pub cooperative: Option<CoopConfig>,
}

/// The cooperative M×N×K shapes a device lists for `multiply` operands with an
/// F32 accumulator.
pub(crate) fn cooperative_shapes(
    capabilities: &blade_graphics::CooperativeMatrix,
    multiply: crate::DType,
) -> &[[u32; 3]] {
    match multiply {
        crate::DType::BF16 => &capabilities.bf16_f32_shapes,
        crate::DType::F16 => &capabilities.f16_f32_shapes,
        crate::DType::F32 => &capabilities.f32_shapes,
        _ => &[],
    }
}

pub(crate) fn checked_matrix_unsupported(multiply: crate::DType) -> String {
    format!(
        "{multiply:?} matrix products require native 16x16x16, 8x16x16 or 8x8x8 {multiply:?}/F32 cooperative matrices"
    )
}

/// Resolve the native cooperative tile shape for `multiply`, or return the
/// standard unsupported-device error message.
pub(crate) fn checked_cooperative_shape_for(
    caps: &blade_graphics::Capabilities,
    multiply: crate::DType,
) -> Result<[u32; 3], String> {
    crate::codegen::checked_cooperative_shape(cooperative_shapes(
        &caps.cooperative_matrix,
        multiply,
    ))
    .ok_or_else(|| checked_matrix_unsupported(multiply))
}

/// Extend a contraction's base `ShaderDataLayout` with storage bindings for
/// any attached [`PrologueCode`] and/or [`EpilogueCode`].
pub(crate) fn layout_for_modifiers(
    base: blade_graphics::ShaderDataLayout,
    prologue: Option<&PrologueCode>,
    epilogue: Option<&EpilogueCode>,
) -> blade_graphics::ShaderDataLayout {
    let n_prologue = prologue.map_or(0, |p| p.factor_kinds.len());
    let has_gather_idx =
        prologue.is_some_and(|p| matches!(p.gather, Some(InputGatherCode::Embedding { .. })));
    let n_epilogue = epilogue.map_or(0, |e| e.input_kinds.len());
    let has_pairwise_pos = epilogue.is_some_and(|e| {
        e.pairwise
            .as_ref()
            .is_some_and(PairwiseStageCode::has_pos_buf)
    });
    let has_scatter_pos = epilogue
        .is_some_and(|e| matches!(e.scatter, Some(OutputScatterCode::CacheWriteRow { .. })));
    if n_prologue > 0 || has_gather_idx || n_epilogue > 0 || has_pairwise_pos || has_scatter_pos {
        crate::runtime::layout_with_modifiers(
            base,
            n_prologue,
            has_gather_idx,
            n_epilogue,
            has_pairwise_pos,
            has_scatter_pos,
        )
    } else {
        base
    }
}

/// Shared workgroup-cooperative tile resolution used by [`module`].
pub(crate) fn workgroup_shape_and_subgroup(
    shape: WorkgroupMatmulShape,
    types: MatrixTypes,
    caps: &blade_graphics::Capabilities,
) -> Option<([u32; 3], u32)> {
    if shape.subgroup_rows != 0 {
        crate::codegen::native_subgroup_shape(caps, types.multiply)
    } else {
        Some(([16, 16, 16], 32))
    }
}

pub(crate) fn tiled_coop_shared_bytes_for(
    prologue: Option<&PrologueCode>,
    shape: CooperativeMatmulShape,
) -> u64 {
    let row_factors = prologue.map_or(0, |p| {
        p.factor_kinds
            .iter()
            .filter(|kind| **kind == PrologueLoadKind::PerRow)
            .count()
    });
    u64::from(shape.shared_bytes()) + row_factors as u64 * 64 * 4
}

impl Code {
    /// Project a dense product `dispatch` onto its pipeline key, or `None` if
    /// `dispatch` is not one of the six dense matmul entries (or is a
    /// horizontal multi-weight pack).
    pub(crate) fn from_dispatch(
        dispatch: &Dispatch,
        caps: &blade_graphics::Capabilities,
    ) -> Option<Self> {
        let layout = Layout::from_entry(&dispatch.shader)?;
        if dispatch.horizontal_batch >= 2 {
            return None;
        }
        let dims = dispatch.product().map(|p| [p.m, p.n, p.k]);
        let epilogue = dispatch
            .matmul_epilogue
            .as_ref()
            .map(EpilogueCode::from_compile);
        let prologue = dispatch
            .matmul_prologue
            .as_ref()
            .map(PrologueCode::from_compile);
        let (implementation, weights) = match dispatch.kernel {
            Kernel::RegisterMatmul(tile) => {
                let mnk = dims.expect("dense register product dimensions");
                (CodeImpl::Register { mnk, tile }, WeightFormat::F32)
            }
            Kernel::CooperativeWorkgroup { shape, types, .. } => {
                let types = types.unwrap_or(MatrixTypes::F32_AS_F16);
                let row_bounds = dims.is_some_and(|[m, _, _]| shape.ragged_rows(m));
                (
                    CodeImpl::CooperativeWorkgroup {
                        shape,
                        types,
                        row_bounds,
                    },
                    WeightFormat::F32,
                )
            }
            Kernel::CooperativeTyped {
                types, specialize, ..
            } => {
                let raw_layout = match dims {
                    Some(dims) => TypedMatmulLayout {
                        dimensions: specialize.then_some(dims),
                        ..TypedMatmulLayout::for_product(types, layout.has_addend(), dims)
                    },
                    None => TypedMatmulLayout::default(),
                };
                // The stored kernel does not read direct_inputs. Normalize it
                // before any pipeline lookup, including tuning reuse.
                let stored = crate::codegen::checked_cooperative_shape(cooperative_shapes(
                    &caps.cooperative_matrix,
                    types.multiply,
                ))
                .is_some_and(|shape| raw_layout.uses_stored_kernel(shape));
                let staging = TypedMatmulLayout {
                    direct_inputs: raw_layout.direct_inputs && !stored,
                    ..raw_layout
                };
                (
                    CodeImpl::CooperativeTyped { types, staging },
                    WeightFormat::F32,
                )
            }
            Kernel::CooperativeTiled { shape, splits } => (
                CodeImpl::CooperativeTiled { shape, splits },
                WeightFormat::F32,
            ),
            Kernel::SplitMatmul { shape, splits } => (
                CodeImpl::SplitScalar { shape, splits },
                dispatch.weight_format,
            ),
            Kernel::Cooperative if !dispatch.weight_format.is_quantized() => {
                (CodeImpl::Cooperative, dispatch.weight_format)
            }
            Kernel::ScalarMatmul(shape) => (CodeImpl::Scalar(shape), dispatch.weight_format),
            Kernel::SmallTile => (CodeImpl::SmallScalar, dispatch.weight_format),
            _ => (CodeImpl::DefaultScalar, dispatch.weight_format),
        };
        Some(Self {
            layout,
            weights,
            implementation,
            epilogue,
            prologue,
        })
    }

    /// Name used by the profiler and by pipeline-statistics dumps.
    pub(crate) fn label(&self) -> String {
        use std::hash::{Hash, Hasher};
        let e = self.layout.entry_ref();
        let has_mod = self.epilogue.is_some() || self.prologue.is_some();
        let hash_suffix = || {
            let mut hasher = std::hash::DefaultHasher::new();
            self.hash(&mut hasher);
            format!("{:016x}", hasher.finish())
        };
        match self.implementation {
            CodeImpl::CooperativeWorkgroup {
                shape,
                types,
                row_bounds,
            } => {
                let suffix = if row_bounds { "-row-bounds" } else { "" };
                let pro = if self.prologue.is_some() {
                    "-prologue"
                } else {
                    ""
                };
                let epi = if self.epilogue.is_some() {
                    "-epilogue"
                } else {
                    ""
                };
                format!("{e:?}:workgroup-{shape:?}-{types:?}{suffix}{pro}{epi}")
            }
            CodeImpl::CooperativeTyped { types, staging } => {
                let multiply = MatrixTypes::name(types.multiply);
                let operands = if types.a == types.multiply && types.b == types.multiply {
                    multiply.to_owned()
                } else {
                    let (a, b) = (MatrixTypes::name(types.a), MatrixTypes::name(types.b));
                    format!("{a}-{b}-as-{multiply}")
                };
                let output = MatrixTypes::name(types.output);
                format!("{e:?}:cooperative-{operands}-{output}-output:{staging:?}")
            }
            CodeImpl::CooperativeTiled { shape, splits } => {
                format!(
                    "{e:?}:native-f32-tiled-{shape:?}-split-k-{splits}:{:?}",
                    self.prologue
                )
            }
            CodeImpl::SplitScalar { shape, splits } => {
                if self.prologue.is_some() {
                    format!(
                        "{e:?}:split-k-{:?}-{splits}-{shape:?}:prologue:{}",
                        self.weights,
                        hash_suffix()
                    )
                } else {
                    format!("{e:?}:split-k-{:?}-{splits}-{shape:?}", self.weights)
                }
            }
            CodeImpl::Cooperative => {
                if self.epilogue.is_some() {
                    format!("{e:?}:cooperative-epilogue:{}", hash_suffix())
                } else if let Some(ref pro) = self.prologue {
                    if pro.dag.is_none() && pro.gather.is_none() {
                        if self.weights == WeightFormat::F32 {
                            format!("{e:?}:cooperative-prologue:{:?}", pro.factor_kinds)
                        } else {
                            format!(
                                "{e:?}:cooperative-prologue-{:?}-weights:{:?}",
                                self.weights, pro.factor_kinds
                            )
                        }
                    } else {
                        format!("{e:?}:cooperative-prologue:{}", hash_suffix())
                    }
                } else if self.weights == WeightFormat::F32 {
                    format!("{e:?}:cooperative")
                } else {
                    format!("{e:?}:cooperative-{:?}-weights", self.weights)
                }
            }
            CodeImpl::Scalar(shape) => {
                if has_mod {
                    format!("{e:?}:scalar-fused:{}", hash_suffix())
                } else {
                    format!("{e:?}:scalar-{:?}-{shape:?}", self.weights)
                }
            }
            CodeImpl::Register { mnk, tile } => {
                let base = format!("{e:?}:register-r{}-t{}-{mnk:?}", tile.rows, tile.threads);
                if has_mod {
                    format!("{base}:epilogue:{}", hash_suffix())
                } else {
                    base
                }
            }
            CodeImpl::SmallScalar => {
                if has_mod {
                    format!("{e:?}:scalar-fused:{}", hash_suffix())
                } else if self.weights.uses_reduced_storage() {
                    format!("{e:?}:weight-{:?}-small-tile", self.weights)
                } else {
                    format!("{e:?}:small-tile")
                }
            }
            CodeImpl::DefaultScalar => {
                if has_mod {
                    format!("{e:?}:scalar-fused:{}", hash_suffix())
                } else if self.weights.uses_reduced_storage() {
                    format!("{e:?}:weight-{:?}", self.weights)
                } else {
                    format!("{e:?}:scalar")
                }
            }
        }
    }
}

/// Validate that a dense-matmul [`Code`] carries only attachments its
/// [`CodeImpl`] actually implements (enforced in both plan validation and
/// pipeline codegen in all build profiles).
pub(crate) fn validate_code(code: &Code) -> Result<(), String> {
    let has_pro = code.prologue.is_some();
    let has_epi = code.epilogue.is_some();
    let pairwise_hd = code
        .epilogue
        .as_ref()
        .and_then(|e| e.pairwise.as_ref())
        .map(|p| match *p {
            PairwiseStageCode::RoPE { head_dim, .. } => head_dim,
        });
    let pro_has_gather = code.prologue.as_ref().is_some_and(|p| p.gather.is_some());
    let pro_simple_mul = code
        .prologue
        .as_ref()
        .is_some_and(|p| p.dag.is_none() && p.gather.is_none());
    let transposed_a = matches!(code.layout, Layout::TransposedA | Layout::TransposedAAdd);
    match code.implementation {
        CodeImpl::Register { .. } => {
            if has_pro {
                return Err(format!(
                    "{:?}: RegisterMatmul does not support matmul_prologue",
                    code.layout.entry_ref()
                ));
            }
            if pairwise_hd.is_some() {
                return Err(format!(
                    "{:?}: RegisterMatmul does not support pairwise epilogues",
                    code.layout.entry_ref()
                ));
            }
        }
        CodeImpl::CooperativeTyped { .. } => {
            if has_pro || has_epi {
                return Err(format!(
                    "{:?}: CooperativeTyped does not support prologue/epilogue attachments",
                    code.layout.entry_ref()
                ));
            }
        }
        CodeImpl::CooperativeTiled { .. } => {
            if has_epi {
                return Err(format!(
                    "{:?}: CooperativeTiled does not support matmul_epilogue",
                    code.layout.entry_ref()
                ));
            }
            if has_pro && (!pro_simple_mul || code.layout.has_addend()) {
                return Err(format!(
                    "{:?}: CooperativeTiled only supports simple multiplicative prologues without addend",
                    code.layout.entry_ref()
                ));
            }
        }
        CodeImpl::SplitScalar { .. } => {
            if has_epi {
                return Err(format!(
                    "{:?}: SplitMatmul does not support matmul_epilogue",
                    code.layout.entry_ref()
                ));
            }
            if pro_has_gather && transposed_a {
                return Err(format!(
                    "{:?}: SplitMatmul gather prologue requires non-transposed A",
                    code.layout.entry_ref()
                ));
            }
        }
        CodeImpl::CooperativeWorkgroup { shape, types, .. } => {
            if has_pro && (shape.subgroup_rows == 0 || types.a != crate::DType::F32 || transposed_a)
            {
                return Err(format!(
                    "{:?}: CooperativeWorkgroup shape {shape:?} does not support this matmul_prologue",
                    code.layout.entry_ref()
                ));
            }
            if has_epi && shape.subgroup_rows == 0 {
                return Err(format!(
                    "{:?}: CooperativeWorkgroup with subgroup_rows==0 does not support matmul_epilogue",
                    code.layout.entry_ref()
                ));
            }
            if let Some(hd) = pairwise_hd
                && (shape.columns < hd || !shape.columns.is_multiple_of(hd))
            {
                return Err(format!(
                    "{:?}: CooperativeWorkgroup columns {} incompatible with pairwise head_dim {hd}",
                    code.layout.entry_ref(),
                    shape.columns
                ));
            }
        }
        CodeImpl::Scalar(shape) => {
            if let Some(hd) = pairwise_hd
                && (shape.cols() < hd || !shape.cols().is_multiple_of(hd))
            {
                return Err(format!(
                    "{:?}: ScalarMatmul tile cols {} incompatible with pairwise head_dim {hd}",
                    code.layout.entry_ref(),
                    shape.cols()
                ));
            }
        }
        CodeImpl::SmallScalar => {
            if let Some(hd) = pairwise_hd
                && (32 < hd || !32u32.is_multiple_of(hd))
            {
                return Err(format!(
                    "{:?}: SmallTile (32 cols) incompatible with pairwise head_dim {hd}",
                    code.layout.entry_ref()
                ));
            }
        }
        CodeImpl::DefaultScalar => {
            if let Some(hd) = pairwise_hd
                && (64 < hd || !64u32.is_multiple_of(hd))
            {
                return Err(format!(
                    "{:?}: Default 64-col matmul incompatible with pairwise head_dim {hd}",
                    code.layout.entry_ref()
                ));
            }
        }
        CodeImpl::Cooperative => {
            if pro_has_gather && transposed_a {
                return Err(format!(
                    "{:?}: Cooperative gather prologue requires non-transposed A",
                    code.layout.entry_ref()
                ));
            }
        }
    }
    Ok(())
}

/// Check per-dispatch dimension and attachment legality that is not encoded in
/// [`Code`] (because valid shapes share one pipeline across compatible dimensions).
pub(crate) fn validate_dispatch(
    dispatch: &Dispatch,
    code: &Code,
    caps: &blade_graphics::Capabilities,
) -> Result<(), String> {
    if dispatch.gemv_rmsnorm.is_some() {
        return Err(format!(
            "{:?}: gemv_rmsnorm is only valid on GEMV dispatches",
            dispatch.shader
        ));
    }
    validate_code(code)?;
    match code.implementation {
        CodeImpl::CooperativeWorkgroup { shape, types, .. }
            if !dispatch.product().is_some_and(|p| {
                shape.supports_layout(caps, types, Some(code.layout.group()), p.m, p.n, p.k)
            }) =>
        {
            return Err("unsupported workgroup cooperative product".to_owned());
        }
        CodeImpl::CooperativeTiled { shape, .. }
            if !dispatch
                .product()
                .is_some_and(|p| shape.fits_dimensions(p.m, p.n, p.k)) =>
        {
            return Err("tiled cooperative matmul requires complete aligned tiles".to_owned());
        }
        _ => {}
    }
    Ok(())
}

/// Sole codegen entry point for dense matrix products.
///
/// Takes only [`Code`] and [`CodeTarget`] — never `&Dispatch` — so the
/// pipeline key is guaranteed to determine the generated WGSL, layout, and
/// entry point.
pub(crate) fn module(
    code: &Code,
    target: &CodeTarget<'_>,
) -> Result<(ShaderModule, blade_graphics::ShaderDataLayout, &'static str), String> {
    validate_code(code)?;
    let group = code.layout.group();
    let entry = code.layout.entry_ref();
    let entry_point = entry.entry_point();
    let base = crate::runtime::shader_data_layout(entry);
    let layout = layout_for_modifiers(base, code.prologue.as_ref(), code.epilogue.as_ref());
    let epi = code.epilogue.as_ref().map(EpilogueCode::to_compile);
    let pro = code.prologue.as_ref().map(PrologueCode::to_compile);
    let cooperative = || {
        target
            .cooperative
            .expect("cooperative dispatch needs a qualified device configuration")
    };
    let shader_module = match code.implementation {
        CodeImpl::DefaultScalar => crate::codegen::generate_matmul_with_modifiers(
            group,
            pro.as_ref(),
            epi.as_ref(),
            MatMulOptions {
                format: code.weights,
                tile: MatMulTile::Large,
                knobs: target.knobs,
            },
        ),
        CodeImpl::SmallScalar => {
            let tile = if epi.is_none() && pro.is_none() && code.layout.transposed_with_addend() {
                MatMulTile::Large
            } else {
                MatMulTile::Small
            };
            crate::codegen::generate_matmul_with_modifiers(
                group,
                pro.as_ref(),
                epi.as_ref(),
                MatMulOptions {
                    format: code.weights,
                    tile,
                    knobs: target.knobs,
                },
            )
        }
        CodeImpl::Scalar(shape) => {
            let limit = target.capabilities.max_compute_shared_memory_size;
            if limit != 0 && shape.shared_bytes() > limit {
                return Err(format!(
                    "scalar tile requires {} shared bytes, device limit is {limit}",
                    shape.shared_bytes()
                ));
            }
            let knobs = MatmulKnobs {
                k_stage: shape.k_stage,
                interleave_columns: shape.interleave_columns,
                unroll_k: shape.unroll_k,
                vector_fragments: shape.vector_fragments,
                ..target.knobs
            };
            crate::codegen::generate_matmul_with_modifiers(
                group,
                pro.as_ref(),
                epi.as_ref(),
                MatMulOptions {
                    format: code.weights,
                    tile: shape.geometry(),
                    knobs,
                },
            )
        }
        CodeImpl::Register { mnk, tile } => crate::codegen::generate_register_matmul(
            mnk,
            tile,
            crate::codegen::ProductBindings::Matmul,
            epi.as_ref(),
        ),
        CodeImpl::SplitScalar { shape, splits } => crate::codegen::generate_split_matmul(
            group,
            shape,
            splits,
            code.weights,
            pro.as_ref(),
            target.knobs,
        ),
        CodeImpl::Cooperative => {
            let config = cooperative();
            let subgroup = target.capabilities.subgroup_size;
            if pro.is_some() || epi.is_some() {
                let (add, variant) =
                    crate::codegen::coop_shape(group).expect("cooperative matrix group");
                crate::codegen::gen_matmul_coop_with_modifiers(
                    add,
                    variant,
                    &config,
                    pro.as_ref(),
                    epi.as_ref(),
                    code.weights,
                    subgroup,
                )
            } else {
                crate::codegen::generate_module_coop_weighted(
                    group,
                    &config,
                    code.weights,
                    subgroup,
                )
            }
        }
        CodeImpl::CooperativeTiled { shape, splits } => {
            let config = cooperative();
            if config.tile_size != 16 || config.use_f16_input {
                return Err("tiled cooperative matmul requires native 16x16 f32".to_owned());
            }
            let shared_limit = target.capabilities.max_compute_shared_memory_size;
            if shared_limit != 0
                && tiled_coop_shared_bytes_for(code.prologue.as_ref(), shape)
                    > u64::from(shared_limit)
            {
                return Err("tiled cooperative matmul exceeds device shared memory".to_owned());
            }
            crate::codegen::generate_tiled_coop_matmul(
                group,
                shape,
                splits,
                pro.as_ref(),
                target.capabilities.subgroup_size,
            )
        }
        CodeImpl::CooperativeTyped { types, staging } => {
            let native = crate::codegen::checked_cooperative_shape(cooperative_shapes(
                &target.capabilities.cooperative_matrix,
                types.multiply,
            ))
            .ok_or_else(|| checked_matrix_unsupported(types.multiply))?;
            crate::codegen::generate_module_coop_typed_with_subgroup(
                group,
                types,
                native,
                staging,
                target.capabilities.subgroup_size,
            )
        }
        CodeImpl::CooperativeWorkgroup {
            shape,
            types,
            row_bounds,
        } => {
            if (epi.is_some() || pro.is_some()) && shape.subgroup_rows == 0 {
                return Err(
                    "unsupported prologue/epilogue on workgroup cooperative product".to_owned(),
                );
            }
            let (native, subgroup) =
                workgroup_shape_and_subgroup(shape, types, target.capabilities)
                    .ok_or_else(|| checked_matrix_unsupported(types.multiply))?;
            crate::codegen::generate_workgroup_matmul_for_device(
                group,
                shape,
                types,
                native,
                subgroup,
                row_bounds,
                pro.as_ref(),
                epi.as_ref(),
            )
        }
    };
    Ok((shader_module, layout, entry_point))
}

/// One dispatch's product.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Problem {
    pub layout: Layout,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// Packed or f16 weights, which need a storage-aware kernel.
    pub reduced_storage: bool,
    /// f16 weights, which f16-input cooperative tiles also read.
    pub f16_weights: bool,
    /// Autodiff's mark on derivative work that must keep f32 operands.
    pub requires_full_precision: bool,
    /// A measured schedule or explicit storage policy fixed the kernel.
    pub pinned: bool,
    /// Head dimension of a fused `PairwiseStage::RoPE`, which must divide the
    /// column tile width.
    pub pairwise_head_dim: Option<u32>,
    /// Any fused prologue or input gather, which only the tiled kernels apply.
    pub prologue: bool,
    /// Input gather on A (`InputGather`), which requires non-transposed A.
    pub prologue_gather: bool,
    /// The compiler fixed the schedule (`Dispatch::schedule_locked`).
    pub locked: bool,
    /// Workgroups of the compiled 64-wide tiling.
    pub compiled_workgroups: u32,
}

impl Problem {
    /// A product with nothing pinned or fused, as tuning measures it.
    pub(crate) fn plain(layout: Layout, [m, n, k]: [u32; 3], reduced_storage: bool) -> Self {
        Self {
            layout,
            m,
            n,
            k,
            reduced_storage,
            f16_weights: false,
            requires_full_precision: false,
            pinned: false,
            pairwise_head_dim: None,
            prologue: false,
            prologue_gather: false,
            locked: false,
            compiled_workgroups: m.div_ceil(64) * n.div_ceil(64),
        }
    }

    /// The product `dispatch` computes, if it is a dense one.
    pub(crate) fn of(dispatch: &Dispatch) -> Option<Self> {
        let product = dispatch.product()?;
        Some(Self {
            layout: product.layout,
            m: product.m,
            n: product.n,
            k: product.k,
            reduced_storage: product.weights.uses_reduced_storage(),
            f16_weights: product.weights == WeightFormat::F16,
            requires_full_precision: dispatch.full_precision(),
            pinned: dispatch.scalar_matmul().is_some()
                || matches!(
                    dispatch.kernel,
                    Kernel::SplitMatmul { .. }
                        | Kernel::CooperativeTiled { .. }
                        | Kernel::CooperativeTyped { .. }
                        | Kernel::CooperativeWorkgroup { .. }
                ),
            pairwise_head_dim: dispatch
                .matmul_epilogue
                .as_ref()
                .and_then(|e| e.pairwise.as_ref())
                .map(crate::compile::PairwiseStage::head_dim),
            prologue: dispatch.matmul_prologue.is_some(),
            prologue_gather: dispatch
                .matmul_prologue
                .as_ref()
                .is_some_and(|p| p.gather.is_some()),
            locked: dispatch.schedule_locked,
            compiled_workgroups: dispatch.workgroups.iter().product(),
        })
    }
}

/// What the device and session allow.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    pub cooperative: Option<CoopConfig>,
    /// Cooperative-matrix hardware reported before applying the session policy.
    pub matrix_hardware: bool,
    /// [`CoopPolicy::AllowF16`](crate::CoopPolicy): f16 operands even for
    /// work that requires full precision.
    pub allow_raw_f16: bool,
    /// [`TuningKnobs::prefer_matmul`](crate::TuningKnobs).
    pub prefer: Option<Path>,
}

/// How a dispatch computes its product, most preferred first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Path {
    /// Cooperative-matrix tiles in the device's configuration.
    Cooperative,
    /// The direct register kernel ([`RegisterTile`]). Selected by default
    /// on eligible products on devices without cooperative matrices.
    Register,
    /// 32-wide scalar tiles, for products too small to occupy the device
    /// with 64-wide ones.
    SmallTile,
    /// 128-row by 64-column scalar tiles, for products large enough to
    /// occupy the device with them.
    WideTile,
    /// The kernel the compiler emitted: 64-wide scalar tiles, or the
    /// schedule a measurement pinned. The fallback.
    Compiled,
}

/// 128 rows by 64 columns: an 8×4 register tile per thread, against 4×4
/// for the compiled 64×64 kernel, reads shared memory 1.5 times less often
/// per multiply-add. Products with at least [`occupancy::SCALAR_OCCUPIED`]
/// such tiles take 0.60–0.97 of the 64×64 time on Arc B570 and 0.85–0.92 on
/// RTX 5070 (4096³: 26.4 against 44.1 ms, and 12.4 against 14.6); with 16 or
/// fewer they run slower on both. Interleaved columns suit the B570 (2048³:
/// 4.7 TFLOP/s against 3.4) and cost the RTX 5070 a little (12.4 against
/// 13.5).
pub(crate) const WIDE_TILE: ScalarMatmulShape = ScalarMatmulShape {
    tile_size: 128,
    tile_n: 64,
    k_stage: 16,
    interleave_columns: true,
    unroll_k: false,
    vector_fragments: false,
};

impl Family for Path {
    type Problem = Problem;
    type Target = Target;
    const PREFERENCE: &'static [Self] = &[
        Path::Cooperative,
        Path::Register,
        Path::SmallTile,
        Path::WideTile,
        Path::Compiled,
    ];

    fn preferred(target: &Target) -> Option<Self> {
        target.prefer
    }

    fn tile(self, problem: &Problem, target: &Target) -> Option<[u32; 2]> {
        Some(match self {
            Path::Cooperative => {
                let c = target.cooperative?;
                [
                    c.matmul_output_tile(),
                    c.matmul_output_tile_cols(problem.pairwise_head_dim),
                ]
            }
            Path::Register => [REGISTER_TILE.rows, 4],
            Path::SmallTile => [32; 2],
            Path::WideTile => [WIDE_TILE.rows(), WIDE_TILE.cols()],
            Path::Compiled => [64; 2],
        })
    }

    fn admits(self, problem: &Problem, target: &Target) -> Result<(), Rejection> {
        match self {
            Path::Cooperative => {
                let Some(ref config) = target.cooperative else {
                    return Err("no cooperative matrices");
                };
                let tile_cols = config.matmul_output_tile_cols(problem.pairwise_head_dim);
                if problem.pinned {
                    Err("the kernel is fixed by a schedule or storage policy")
                } else if problem.prologue_gather
                    && matches!(problem.layout, Layout::TransposedA | Layout::TransposedAAdd)
                {
                    Err("cooperative input gather requires non-transposed A")
                } else if let Some(hd) = problem.pairwise_head_dim
                    && (tile_cols < hd || !tile_cols.is_multiple_of(hd))
                {
                    Err("pairwise epilogue head_dim exceeds cooperative column tile")
                } else if problem.layout.transposed_with_addend() && config.use_f16_input {
                    Err("f16 transposed addends are not qualified for automatic promotion")
                } else if config.use_f16_input
                    && problem.requires_full_precision
                    && !target.allow_raw_f16
                {
                    // A hi/lo f16 split improves the mantissa but not f16's
                    // exponent range: values below its smallest subnormal
                    // vanish in both halves.
                    Err("f16 operands would lose required precision")
                } else {
                    let geometry = cooperative_geometry(problem, config)?;
                    let workgroups: u64 = geometry.grid.into_iter().map(u64::from).product();
                    let minimum = if config.use_f16_input {
                        occupancy::MIN_F16_COOP_WORKGROUPS
                    } else {
                        occupancy::MIN_F32_COOP_WORKGROUPS
                    };
                    if workgroups < minimum {
                        // Policy, not legality: tuning may still measure it.
                        Err("too few tiles to amortize staging")
                    } else {
                        Ok(())
                    }
                }
            }
            Path::Register => register_admits(problem, target),
            Path::SmallTile => {
                if problem.pinned {
                    Err("the kernel is fixed by a schedule or storage policy")
                } else if problem.reduced_storage {
                    Err("packed weights keep their compiled kernel")
                } else if problem.layout.transposed_with_addend() {
                    Err("no 32-wide kernel for transposed products with an addend")
                } else if let Some(hd) = problem.pairwise_head_dim
                    && (32 < hd || !32u32.is_multiple_of(hd))
                {
                    Err("pairwise epilogue head_dim exceeds 32-wide column tile")
                } else if problem.compiled_workgroups >= occupancy::SMALL_TILE_BELOW_WORKGROUPS {
                    Err("64-wide tiles already occupy the device")
                } else {
                    Ok(())
                }
            }
            Path::WideTile => {
                let [columns, rows, _] = wide_workgroups(problem);
                if problem.pinned {
                    Err("the kernel is fixed by a schedule or storage policy")
                } else if problem.reduced_storage {
                    Err("packed weights keep their compiled kernel")
                } else if u64::from(columns) * u64::from(rows)
                    < u64::from(occupancy::SCALAR_OCCUPIED)
                {
                    Err("too few 128x64 tiles to occupy the device")
                } else if !crate::compile::workgroups_within_portable_limits(wide_workgroups(
                    problem,
                )) {
                    Err("grid exceeds the portable dispatch limit")
                } else {
                    Ok(())
                }
            }
            Path::Compiled => Ok(()),
        }
    }
}

/// Register grids below this many workgroups leave the product to the
/// tiled kernels, which split K to occupy the device; the register kernel
/// walks the whole reduction in each thread.
const MIN_REGISTER_WORKGROUPS: u32 = 4;

/// Whether the register kernel computes `[m, n, k]` over `batch` products
/// on `target`, the rules [`Path::Register`] and batch-major products share.
pub(crate) fn register_admits_product(
    [m, n, k]: [u32; 3],
    batch: u32,
    target: &Target,
) -> Result<RegisterTile, Rejection> {
    // Adreno 740 benefits from this default. On matrix-capable devices
    // leave register tiles to measured tuning or an explicit preference.
    if target.matrix_hardware && target.prefer != Some(Path::Register) {
        return Err("register tiles need measurement or an explicit preference on matrix hardware");
    }
    if target.prefer.is_some_and(|path| path != Path::Register) {
        return Err("another path is preferred");
    }
    register_product_tile([m, n, k], batch)
}

/// Register tile whose vector loads and dispatch grid fit this product.
/// Dense matmul and pointwise convolution select it under their own policies.
pub(crate) fn register_product_tile(
    [m, n, k]: [u32; 3],
    batch: u32,
) -> Result<RegisterTile, Rejection> {
    let tile = register_tile(m, n, k).ok_or("vec4 loads need N and K multiples of four")?;
    let grid = register_workgroups(tile, m, n, batch);
    if !crate::compile::workgroups_within_portable_limits(grid) {
        Err("grid exceeds the portable dispatch limit")
    } else if grid.iter().map(|&g| u64::from(g)).product::<u64>()
        < u64::from(MIN_REGISTER_WORKGROUPS)
    {
        Err("too few workgroups; split K instead")
    } else {
        Ok(tile)
    }
}

fn register_admits(problem: &Problem, target: &Target) -> Result<(), Rejection> {
    if problem.layout != Layout::Plain {
        Err("the register kernel computes plain products only")
    } else if problem.k >= LONG_SCALAR_K {
        Err("long scalar reductions need partial sums")
    } else if problem.pinned || problem.locked {
        Err("the kernel is fixed by a schedule or storage policy")
    } else if problem.reduced_storage {
        Err("packed weights keep their compiled kernel")
    } else if problem.prologue {
        Err("the register kernel has no prologue")
    } else if problem.pairwise_head_dim.is_some() {
        Err("the register kernel has no pairwise epilogue")
    } else {
        register_admits_product([problem.m, problem.n, problem.k], 1, target).map(|_| ())
    }
}

/// The preferred path for `problem` on `target`.
pub(crate) fn select(problem: &Problem, target: &Target) -> Path {
    super::select::<Path>(problem, target).chosen
}

/// Where a cooperative kernel writes and what it needs allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CooperativeGeometry {
    /// Workgroups: rows of output tiles on X, columns on Y.
    pub grid: [u32; 3],
    /// Bytes of output (and of a padded addend) covering whole tiles.
    pub output_bytes: usize,
    /// Whether the addend is read without bounds checks and so needs the
    /// same padding as the output.
    pub pad_addend: bool,
}

/// Whether a cooperative kernel in `config` computes `problem`, and its
/// geometry if so. Legality only: whether it pays off is
/// [`Family::admits`]'s question, or measurement's.
pub(crate) fn cooperative_geometry(
    problem: &Problem,
    config: &CoopConfig,
) -> Result<CooperativeGeometry, Rejection> {
    let tile_rows = config.matmul_output_tile();
    let tile_cols = config.matmul_output_tile_cols(problem.pairwise_head_dim);
    let grid = [
        problem.m.div_ceil(tile_rows),
        problem.n.div_ceil(tile_cols),
        1,
    ];
    // Direct stores write whole sub-tiles, so N must stay aligned for
    // stores never to straddle rows. The bottom edge is safe: the output
    // allocation rounds M up to whole tiles.
    let f16_tiles_read_f16 = problem.f16_weights && config.use_f16_input;
    if problem.reduced_storage && !f16_tiles_read_f16 {
        Err("packed weights have no cooperative kernel")
    } else if !problem.n.is_multiple_of(16) {
        Err("N is not a multiple of 16")
    } else if matches!(problem.layout, Layout::Plain | Layout::PlainAdd) && problem.k < 4 {
        Err("K is below one vec4 load")
    } else if !crate::compile::workgroups_within_portable_limits(grid) {
        Err("grid exceeds the portable dispatch limit")
    } else {
        let output_bytes =
            crate::compile::cooperative_output_bytes(problem.m, problem.n, 1, tile_rows)
                .ok_or("padded output exceeds the address space")?;
        // The dense f32 8x8 kernel stages its addend through checked loads.
        let checked_addend = config.tile_size == 8 && !config.use_f16_input;
        Ok(CooperativeGeometry {
            grid,
            output_bytes,
            pad_addend: problem.layout.has_addend() && !checked_addend,
        })
    }
}

/// Workgroups of [`WIDE_TILE`]: columns on X, rows on Y.
pub(crate) fn wide_workgroups(problem: &Problem) -> [u32; 3] {
    [
        problem.n.div_ceil(WIDE_TILE.cols()),
        problem.m.div_ceil(WIDE_TILE.rows()),
        1,
    ]
}

/// Register tile of the direct product ([`crate::compile::Kernel::RegisterMatmul`]):
/// each thread accumulates `rows` rows of C by four columns, read and
/// written as one vec4, from A rows read as vec4 along K and B rows read as
/// vec4 along N. Threads enumerate (row block, column) pairs with columns
/// fastest, so a narrow output still fills the workgroup and adjacent
/// threads read adjacent columns of B. No workgroup memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegisterTile {
    pub rows: u32,
    pub threads: u32,
}

/// The register tile for a plain or batch-major `m × n` product over `k`,
/// if it applies: vec4 loads need `n` and `k` to be multiples of four.
///
/// Four rows and 64 threads, measured on Adreno 740 (Quest 3S) over
/// D-FINE-N's products: 0.88 ms for its seven distinct shapes against about
/// 3.7 ms on the shared-memory tiles. Other tiles won single shapes by up
/// to 1.3× and lost others by more.
pub(crate) fn register_tile(m: u32, n: u32, k: u32) -> Option<RegisterTile> {
    let aligned = m != 0 && n.is_multiple_of(4) && n != 0 && k.is_multiple_of(4) && k != 0;
    aligned.then_some(REGISTER_TILE)
}

/// The tile [`register_tile`] picks.
const REGISTER_TILE: RegisterTile = RegisterTile {
    rows: 4,
    threads: 64,
};

/// The grid of a [`RegisterTile`] over `batch` products of `m × n`.
pub(crate) fn register_workgroups(tile: RegisterTile, m: u32, n: u32, batch: u32) -> [u32; 3] {
    let threads = (n / 4).saturating_mul(m.div_ceil(tile.rows));
    [threads.div_ceil(tile.threads), 1, batch]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_tiles_need_vec4_columns_and_depth() {
        // D-FINE-N's attention product: 8 heads of 300x16 over K = 300.
        let tile = register_tile(300, 16, 300).expect("aligned");
        assert_eq!(register_workgroups(tile, 300, 16, 8), [5, 1, 8]);
        // Rows round up to whole tiles.
        assert_eq!(register_workgroups(tile, 301, 128, 1), [38, 1, 1]);
        assert!(register_tile(1200, 1, 33).is_none());
        assert!(register_tile(300, 64, 6).is_none());
    }

    #[test]
    fn register_path_states_why_it_declines() {
        let bare = Target {
            cooperative: None,
            matrix_hardware: false,
            allow_raw_f16: false,
            prefer: None,
        };
        let plain = Problem::plain(Layout::Plain, [300, 128, 512], false);
        assert_eq!(select(&plain, &bare), Path::Register);
        let coop = Target {
            matrix_hardware: true,
            ..bare
        };
        let preferred = Target {
            prefer: Some(Path::SmallTile),
            ..bare
        };
        for (problem, target, reason) in [
            (
                plain,
                coop,
                "register tiles need measurement or an explicit preference on matrix hardware",
            ),
            (plain, preferred, "another path is preferred"),
            (
                Problem::plain(Layout::TransposedB, [300, 128, 512], false),
                bare,
                "the register kernel computes plain products only",
            ),
            (
                Problem::plain(Layout::Plain, [300, 130, 512], false),
                bare,
                "vec4 loads need N and K multiples of four",
            ),
            (
                Problem {
                    locked: true,
                    ..plain
                },
                bare,
                "the kernel is fixed by a schedule or storage policy",
            ),
            (
                // Two workgroups walking K = 1024: split K instead.
                Problem::plain(Layout::Plain, [6, 256, 1024], false),
                bare,
                "too few workgroups; split K instead",
            ),
        ] {
            assert_eq!(Path::Register.admits(&problem, &target), Err(reason));
        }
        assert_eq!(
            register_admits_product([300, 16, 300], 70_000, &bare),
            Err("grid exceeds the portable dispatch limit")
        );
    }

    #[test]
    fn matrix_partitions_keep_short_and_occupied_products_unsplit() {
        for (m, n, k, expected) in [
            (8, 256, 1023, 1),
            (8, 256, 1024, 4),
            (8, 256, 2048, 8),
            (8, 256, 4096, 16),
            (8, 256, 65536, 16),
            (128, 256, 2560, 4),
            (512, 256, 2560, 1),
            (33, 65, 1031, 4),
            (u32::MAX, u32::MAX, 2048, 1),
        ] {
            assert_eq!(matrix_splits(m, n, k), expected, "{m}x{n}x{k}");
        }
    }

    fn product(m: u32, n: u32, k: u32) -> Problem {
        Problem::plain(Layout::Plain, [m, n, k], false)
    }

    const F16: CoopConfig = CoopConfig::square(16, true);
    const F32: CoopConfig = CoopConfig::square(8, false);

    fn target(config: &CoopConfig) -> Target {
        Target {
            cooperative: Some(*config),
            matrix_hardware: true,
            allow_raw_f16: false,
            prefer: None,
        }
    }

    #[test]
    fn compiled_admits_everything() {
        let bare = Target {
            cooperative: None,
            matrix_hardware: false,
            allow_raw_f16: false,
            prefer: None,
        };
        for problem in [product(1, 1, 1), product(4096, 4096, 4096)] {
            assert_eq!(Path::Compiled.admits(&problem, &bare), Ok(()));
        }
        // Without cooperative matrices, aligned products take registers.
        assert_eq!(select(&product(4096, 4096, 64), &bare), Path::Register);
        // Among the scalar tiles:
        let scalar = |problem: &Problem| {
            [Path::SmallTile, Path::WideTile, Path::Compiled]
                .into_iter()
                .find(|path| path.admits(problem, &bare).is_ok())
                .unwrap()
        };
        assert_eq!(scalar(&product(4096, 4096, 64)), Path::WideTile);
        // 32 tiles of 128x64 are too few; 64 are enough.
        assert_eq!(scalar(&product(512, 512, 64)), Path::Compiled);
        assert_eq!(scalar(&product(1024, 512, 64)), Path::WideTile);
        assert_eq!(scalar(&product(64, 64, 64)), Path::SmallTile);
        // Past 65535 rows of tiles, only the compiled kernel wraps rows.
        assert_eq!(select(&product(128 * 65536, 64, 64), &bare), Path::Compiled);
    }

    #[test]
    fn stored_f16_requires_plain_f16_cooperative_tiles() {
        let problem = Problem::of(&Dispatch {
            shader: crate::compile::ShaderEntry::MatMul,
            params: vec![257, 65, 512, 0],
            workgroups: [8, 5, 1],
            weight_format: crate::compile::WeightFormat::F16,
            ..Default::default()
        })
        .unwrap();
        assert!(problem.reduced_storage && problem.f16_weights);
        assert_eq!(select(&problem, &target(&F16)), Path::Cooperative);
        assert_eq!(select(&problem, &target(&F32)), Path::Compiled);
        let quantized = Problem {
            f16_weights: false,
            ..problem
        };
        assert_eq!(select(&quantized, &target(&F16)), Path::Compiled);
    }

    #[test]
    fn cooperative_states_why_it_declines() {
        let big = product(1024, 1024, 256);
        assert_eq!(select(&big, &target(&F16)), Path::Cooperative);
        for (problem, config, reason) in [
            (
                Problem {
                    requires_full_precision: true,
                    ..big
                },
                F16,
                "f16 operands would lose required precision",
            ),
            (
                Problem {
                    pinned: true,
                    ..big
                },
                F32,
                "the kernel is fixed by a schedule or storage policy",
            ),
            (product(1024, 1000, 256), F32, "N is not a multiple of 16"),
            (product(1024, 1024, 3), F32, "K is below one vec4 load"),
            (
                product(256, 256, 64),
                F16,
                "too few tiles to amortize staging",
            ),
        ] {
            assert_eq!(
                Path::Cooperative.admits(&problem, &target(&config)),
                Err(reason)
            );
        }
        // Full precision stays eligible on f32 tiles, and on f16 tiles when
        // the session allows it.
        let derivative = Problem {
            requires_full_precision: true,
            ..big
        };
        assert_eq!(select(&derivative, &target(&F32)), Path::Cooperative);
        let allowed = Target {
            allow_raw_f16: true,
            ..target(&F16)
        };
        assert_eq!(select(&derivative, &allowed), Path::Cooperative);
    }

    #[test]
    fn transposed_addends_promote_on_f32_tiles() {
        for layout in [Layout::TransposedAAdd, Layout::TransposedBAdd] {
            let large = Problem {
                requires_full_precision: true,
                ..Problem::plain(layout, [1024, 1024, 256], false)
            };
            assert_eq!(select(&large, &target(&F32)), Path::Cooperative);
            // F16 stays out even when a session explicitly allows it.
            assert_eq!(select(&large, &target(&F16)), Path::WideTile);
            let allowed = Target {
                allow_raw_f16: true,
                ..target(&F16)
            };
            assert_eq!(select(&large, &allowed), Path::WideTile);
            // The shared occupancy floor still applies.
            let small = Problem::plain(layout, [32, 32, 32], false);
            assert_eq!(select(&small, &target(&F32)), Path::Compiled);
        }
    }

    impl crate::kernels::sweep::Swept for Path {
        type Kind = Layout;
        const KINDS: &'static [Layout] = &[
            Layout::Plain,
            Layout::PlainAdd,
            Layout::TransposedA,
            Layout::TransposedAAdd,
            Layout::TransposedB,
            Layout::TransposedBAdd,
        ];

        fn graph(layout: Layout, extents: [u32; 3]) -> crate::Graph {
            use crate::graph::Op;
            let [m, n, k] = extents.map(|extent| extent as usize);
            let mut g = crate::Graph::new();
            let addend = layout.has_addend().then(|| g.parameter("d", &[m, n]));
            let (product, fused) = match layout {
                Layout::Plain | Layout::PlainAdd => {
                    let (a, b) = (g.parameter("a", &[m, k]), g.parameter("b", &[k, n]));
                    (g.matmul(a, b), Op::FusedMatMulAdd)
                }
                Layout::TransposedA | Layout::TransposedAAdd => {
                    let (a, b) = (g.parameter("a", &[k, m]), g.parameter("b", &[k, n]));
                    (g.matmul_at(a, b), Op::FusedMatMulATAdd)
                }
                Layout::TransposedB | Layout::TransposedBAdd => {
                    let (a, b) = (g.parameter("a", &[m, k]), g.parameter("b", &[n, k]));
                    (g.matmul_bt(a, b), Op::FusedMatMulBTAdd)
                }
            };
            if let Some(addend) = addend {
                // The fused forms have no builder: the optimizer makes them.
                let node = &mut g.nodes_mut()[product as usize];
                node.op = fused;
                node.inputs.push(addend);
            }
            g.set_outputs(vec![product]);
            g
        }

        fn problem(layout: Layout, extents: [u32; 3]) -> Problem {
            Problem::plain(layout, extents, false)
        }

        fn prefer(self, options: &mut crate::reference::gpu::Options) {
            options.compile.knobs.prefer_matmul = Some(self);
        }

        fn target(
            self,
            session: &crate::Session,
            options: &crate::reference::gpu::Options,
        ) -> Target {
            Target {
                cooperative: session.coop_config(),
                matrix_hardware: session
                    .context()
                    .capabilities()
                    .cooperative_matrix
                    .is_supported(),
                allow_raw_f16: options.coop == crate::CoopPolicy::AllowF16,
                prefer: Some(self),
            }
        }

        fn ran(dispatch: &Dispatch) -> Option<Option<Self>> {
            Layout::of(dispatch.shader.shader_group())?;
            Some(match dispatch.kernel {
                Kernel::Cooperative => Some(Path::Cooperative),
                Kernel::SmallTile => Some(Path::SmallTile),
                Kernel::RegisterMatmul(_) => Some(Path::Register),
                Kernel::ScalarMatmul(shape) if shape == WIDE_TILE => Some(Path::WideTile),
                Kernel::Default => Some(Path::Compiled),
                _ => None,
            })
        }
    }

    /// Every path the device has, preferred in turn, in every layout.
    #[test]
    fn every_path_against_the_reference() {
        crate::kernels::sweep::run::<Path>();
    }

    #[derive(Clone, Copy, Debug)]
    enum FusedKind {
        /// Epilogue: `PerCol` bias + unary ReLU.
        BiasRelu,
        /// Epilogue: multi-input `PerCol` bias + `PerElement` scale.
        BiasScaleElem,
        /// Epilogue: `PerCol` bias + `OutputScatter::Transpose2D`.
        BiasTranspose2D,
        /// Epilogue: `PairwiseStage::RoPE` (`head_dim = 32`).
        Rope32,
        /// Epilogue: `PairwiseStage::RoPE` (`head_dim = 64`).
        Rope64,
        /// Prologue: `InputGather::Embedding`.
        EmbeddingPrologue,
        /// Prologue + Epilogue: `InputGather::PairedSlice` (`SwiGLUConcat`) + `PerCol` bias.
        PairedSliceBias,
        /// Prologue + Epilogue: `InputGather::Permute` + `OutputScatter::Permute`.
        PermuteGatherScatter,
        /// Late 2-phase norm prologue: `RmsNorm` -> `RmsNormRsqrt` + `PerRow`/`PerKCol` factors
        /// (fused on cooperative paths; scalar paths keep RmsNorm materialized by design).
        RmsNormPrologue,
    }

    struct FusedSweep;

    impl crate::kernels::sweep::Case<Path> for FusedSweep {
        type Kind = FusedKind;
        const KINDS: &'static [FusedKind] = &[
            FusedKind::BiasRelu,
            FusedKind::BiasScaleElem,
            FusedKind::BiasTranspose2D,
            FusedKind::Rope32,
            FusedKind::Rope64,
            FusedKind::EmbeddingPrologue,
            FusedKind::PairedSliceBias,
            FusedKind::PermuteGatherScatter,
            FusedKind::RmsNormPrologue,
        ];

        fn admits_variant(variant: Path, kind: FusedKind) -> Result<(), &'static str> {
            match kind {
                FusedKind::RmsNormPrologue if variant != Path::Cooperative => {
                    Err("late RmsNorm prologue fuses only into cooperative matmuls")
                }
                _ => Ok(()),
            }
        }

        fn admits_extents(kind: FusedKind, [_m, n, k]: [u32; 3]) -> Result<(), &'static str> {
            match kind {
                FusedKind::Rope32 if !n.is_multiple_of(32) => {
                    Err("N is not a multiple of RoPE head_dim=32")
                }
                FusedKind::Rope64 if !n.is_multiple_of(64) => {
                    Err("N is not a multiple of RoPE head_dim=64")
                }
                FusedKind::PermuteGatherScatter if !k.is_multiple_of(2) || !n.is_multiple_of(2) => {
                    Err("K and N must be even for 3D Permute gather/scatter")
                }
                _ => Ok(()),
            }
        }

        fn test_tail(variant: Path, kind: FusedKind) -> bool {
            // WideTile's occupancy floor requires 1024x512 (524K outputs per
            // dispatch), so run ragged tails on representative epilogue,
            // scatter, and prologue kinds to keep software Vulkan CI fast.
            if variant == Path::WideTile {
                matches!(
                    kind,
                    FusedKind::BiasRelu | FusedKind::BiasTranspose2D | FusedKind::PairedSliceBias
                )
            } else {
                true
            }
        }

        fn graph(kind: FusedKind, extents: [u32; 3]) -> crate::Graph {
            let [m, n, k] = extents.map(|extent| extent as usize);
            let mut g = crate::Graph::new();
            let out = match kind {
                FusedKind::BiasRelu => {
                    let a = g.parameter("a", &[m, k]);
                    let b = g.parameter("b", &[k, n]);
                    let bias = g.parameter("bias", &[n]);
                    let mm = g.matmul(a, b);
                    let biased = g.bias_add(mm, bias);
                    g.relu(biased)
                }
                FusedKind::BiasScaleElem => {
                    let a = g.parameter("a", &[m, k]);
                    let b = g.parameter("b", &[k, n]);
                    let bias = g.parameter("bias", &[n]);
                    let scale = g.parameter("scale", &[m, n]);
                    let mm = g.matmul(a, b);
                    let biased = g.bias_add(mm, bias);
                    g.mul(biased, scale)
                }
                FusedKind::BiasTranspose2D => {
                    let a = g.parameter("a", &[m, k]);
                    let b = g.parameter("b", &[k, n]);
                    let bias = g.parameter("bias", &[n]);
                    let mm = g.matmul(a, b);
                    let biased = g.bias_add(mm, bias);
                    g.transpose(biased)
                }
                FusedKind::Rope32 => {
                    let a = g.parameter("a", &[m, k]);
                    let b = g.parameter("b", &[k, n]);
                    let mm = g.matmul(a, b);
                    g.rope(mm, 10_000.0, 32)
                }
                FusedKind::Rope64 => {
                    let a = g.parameter("a", &[m, k]);
                    let b = g.parameter("b", &[k, n]);
                    let mm = g.matmul(a, b);
                    g.rope(mm, 10_000.0, 64)
                }
                FusedKind::EmbeddingPrologue => {
                    let idx = g.input_u32("idx", &[m]);
                    let table = g.parameter("table", &[16, k]);
                    let b = g.parameter("b", &[k, n]);
                    let emb = g.embedding(idx, table);
                    g.matmul(emb, b)
                }
                FusedKind::PairedSliceBias => {
                    let gate_up = g.parameter("gate_up", &[m, 2 * k]);
                    let b = g.parameter("b", &[k, n]);
                    let bias = g.parameter("bias", &[n]);
                    let act = g.swiglu_concat(gate_up);
                    let mm = g.matmul(act, b);
                    g.bias_add(mm, bias)
                }
                FusedKind::PermuteGatherScatter => {
                    let a3 = g.parameter("a3", &[m, 2, k / 2]);
                    let a_perm = g.permute(a3, &[0, 2, 1]);
                    let a = g.reshape(a_perm, &[m, k]);
                    let b = g.parameter("b", &[k, n]);
                    let mm = g.matmul(a, b);
                    let mm3 = g.reshape(mm, &[m, 2, n / 2]);
                    g.permute(mm3, &[0, 2, 1])
                }
                FusedKind::RmsNormPrologue => {
                    let x = g.parameter("x", &[m, k]);
                    let wn = g.parameter("wn", &[k]);
                    let b = g.parameter("b", &[k, n]);
                    let norm = g.rms_norm(x, wn, 1e-5);
                    g.matmul(norm, b)
                }
            };
            g.set_outputs(vec![out]);
            g
        }

        fn problem(kind: FusedKind, extents: [u32; 3]) -> Problem {
            let mut problem = Problem::plain(Layout::Plain, extents, false);
            match kind {
                FusedKind::BiasRelu | FusedKind::BiasScaleElem | FusedKind::BiasTranspose2D => {}
                FusedKind::Rope32 => problem.pairwise_head_dim = Some(32),
                FusedKind::Rope64 => problem.pairwise_head_dim = Some(64),
                FusedKind::EmbeddingPrologue
                | FusedKind::PairedSliceBias
                | FusedKind::PermuteGatherScatter => {
                    problem.prologue = true;
                    problem.prologue_gather = true;
                }
                FusedKind::RmsNormPrologue => {
                    // Late RmsNorm prologue fusion runs after path selection.
                }
            }
            problem
        }

        fn prefer(variant: Path, options: &mut crate::reference::gpu::Options) {
            <Path as crate::kernels::sweep::Swept>::prefer(variant, options);
        }

        fn target(
            variant: Path,
            session: &crate::Session,
            options: &crate::reference::gpu::Options,
        ) -> Target {
            <Path as crate::kernels::sweep::Swept>::target(variant, session, options)
        }

        fn ran(dispatch: &Dispatch) -> Option<Option<Path>> {
            <Path as crate::kernels::sweep::Swept>::ran(dispatch)
        }

        fn adjust_options(
            variant: Path,
            kind: FusedKind,
            target: &Target,
            options: &mut crate::reference::gpu::Options,
        ) {
            // F16 cooperative staging rounds the non-exact f32 output of a
            // transcendental prologue (SiLU / RmsNorm) to f16 (~5e-4 ULP).
            if variant == Path::Cooperative
                && target.cooperative.is_some_and(|c| c.use_f16_input)
                && matches!(
                    kind,
                    FusedKind::PairedSliceBias | FusedKind::RmsNormPrologue
                )
            {
                options.tolerance.rtol = 2e-3;
            }
        }

        fn feeds(kind: FusedKind, graph: &crate::Graph) -> crate::reference::Feeds {
            let mut feeds = crate::kernels::sweep::default_feeds(graph);
            if matches!(kind, FusedKind::RmsNormPrologue) {
                // Keep per-row RMS exact powers of two (0.25, 0.5, 1.0) with
                // varying signs so `rsqrt` varies across rows while the
                // normalized outputs stay exact in f16 cooperative staging.
                if let Some(node) = graph.nodes().iter().find(
                    |n| matches!(n.op, crate::graph::Op::Parameter { ref name } if name == "x"),
                ) {
                    let rows = node.ty.shape[0];
                    let cols = node.ty.shape[1];
                    let mut values = Vec::with_capacity(rows * cols);
                    for r in 0..rows {
                        let mag = match r % 3 {
                            0 => 0.25f32,
                            1 => 0.5f32,
                            _ => 1.0f32,
                        };
                        for c in 0..cols {
                            let sign = if (r * 13 + c * 7) % 2 == 0 { 1.0 } else { -1.0 };
                            values.push(sign * mag);
                        }
                    }
                    feeds.set("x", &values);
                }
            }
            feeds
        }

        fn verify_dispatch(
            variant: Path,
            kind: FusedKind,
            dispatch: &Dispatch,
            plan: &crate::compile::ExecutionPlan,
        ) -> Result<(), String> {
            use crate::compile::{InputGather, OutputScatter, PairwiseStage};
            use crate::schedule::Pw;
            let expected_dispatches = match kind {
                // RmsNormPrologue emits one RmsNormStats dispatch + one fused MatMul.
                FusedKind::RmsNormPrologue => 2,
                _ => 1,
            };
            if plan.dispatches.len() != expected_dispatches {
                let shaders: Vec<_> = plan.dispatches.iter().map(|d| &d.shader).collect();
                return Err(format!(
                    "expected {expected_dispatches} dispatch(es) for {kind:?}, got {}: {shaders:?}",
                    plan.dispatches.len()
                ));
            }
            match kind {
                FusedKind::BiasRelu => {
                    let epi = dispatch
                        .matmul_epilogue
                        .as_ref()
                        .ok_or("expected fused Bias+ReLU epilogue")?;
                    if epi.inputs.len() != 1 || epi.scatter.is_some() || epi.pairwise.is_some() {
                        return Err(format!("unexpected BiasRelu epilogue: {epi:?}"));
                    }
                    let has_add = epi.dag.ops.iter().any(|op| matches!(op, Pw::Add(_, _)));
                    let has_relu = epi.dag.ops.iter().any(|op| matches!(op, Pw::Relu(_)));
                    if !has_add || !has_relu {
                        return Err(format!(
                            "expected Add + Relu in BiasRelu epilogue DAG, got {:?}",
                            epi.dag.ops
                        ));
                    }
                }
                FusedKind::BiasScaleElem => {
                    let epi = dispatch
                        .matmul_epilogue
                        .as_ref()
                        .ok_or("expected fused Bias+ScaleElem epilogue")?;
                    if epi.inputs.len() != 2 {
                        return Err(format!(
                            "expected 2 epilogue inputs, got {}",
                            epi.inputs.len()
                        ));
                    }
                    let has_add = epi.dag.ops.iter().any(|op| matches!(op, Pw::Add(_, _)));
                    let has_mul = epi.dag.ops.iter().any(|op| matches!(op, Pw::Mul(_, _)));
                    if !has_add || !has_mul {
                        return Err(format!(
                            "expected Add + Mul in BiasScaleElem epilogue DAG, got {:?}",
                            epi.dag.ops
                        ));
                    }
                }
                FusedKind::BiasTranspose2D => {
                    let epi = dispatch
                        .matmul_epilogue
                        .as_ref()
                        .ok_or("expected fused Bias+Transpose2D epilogue")?;
                    if !matches!(epi.scatter, Some(OutputScatter::Transpose2D)) {
                        return Err(format!(
                            "expected Transpose2D scatter, got {:?}",
                            epi.scatter
                        ));
                    }
                    if epi.inputs.len() != 1
                        || !epi.dag.ops.iter().any(|op| matches!(op, Pw::Add(_, _)))
                    {
                        return Err(format!(
                            "expected fused BiasAdd alongside Transpose2D, got {epi:?}"
                        ));
                    }
                }
                FusedKind::Rope32 => {
                    let epi = dispatch
                        .matmul_epilogue
                        .as_ref()
                        .ok_or("expected fused RoPE-32 epilogue")?;
                    if !matches!(epi.pairwise, Some(PairwiseStage::RoPE { head_dim: 32, .. })) {
                        return Err(format!("expected RoPE-32 pairwise, got {:?}", epi.pairwise));
                    }
                }
                FusedKind::Rope64 => {
                    let epi = dispatch
                        .matmul_epilogue
                        .as_ref()
                        .ok_or("expected fused RoPE-64 epilogue")?;
                    if !matches!(epi.pairwise, Some(PairwiseStage::RoPE { head_dim: 64, .. })) {
                        return Err(format!("expected RoPE-64 pairwise, got {:?}", epi.pairwise));
                    }
                }
                FusedKind::EmbeddingPrologue => {
                    let pro = dispatch
                        .matmul_prologue
                        .as_ref()
                        .ok_or("expected fused Embedding prologue")?;
                    if !matches!(pro.gather, Some(InputGather::Embedding { .. })) {
                        return Err(format!("expected Embedding gather, got {:?}", pro.gather));
                    }
                }
                FusedKind::PairedSliceBias => {
                    let pro = dispatch
                        .matmul_prologue
                        .as_ref()
                        .ok_or("expected fused PairedSlice prologue")?;
                    if !matches!(pro.gather, Some(InputGather::PairedSlice { .. })) {
                        return Err(format!("expected PairedSlice gather, got {:?}", pro.gather));
                    }
                    let has_swiglu = pro.dag.as_ref().is_some_and(|dag| {
                        dag.ops.iter().any(|op| matches!(op, Pw::Silu(_)))
                            && dag.ops.iter().any(|op| matches!(op, Pw::Mul(_, _)))
                    });
                    if !has_swiglu {
                        return Err(format!(
                            "expected Silu + Mul in PairedSlice prologue DAG, got {:?}",
                            pro.dag
                        ));
                    }
                    let epi = dispatch
                        .matmul_epilogue
                        .as_ref()
                        .ok_or("expected BiasAdd epilogue alongside PairedSlice prologue")?;
                    if epi.inputs.len() != 1
                        || !epi.dag.ops.iter().any(|op| matches!(op, Pw::Add(_, _)))
                    {
                        return Err(format!("expected BiasAdd epilogue, got {epi:?}"));
                    }
                }
                FusedKind::PermuteGatherScatter => {
                    let pro = dispatch
                        .matmul_prologue
                        .as_ref()
                        .ok_or("expected fused Permute prologue")?;
                    if !matches!(pro.gather, Some(InputGather::Permute { .. })) {
                        return Err(format!("expected Permute gather, got {:?}", pro.gather));
                    }
                    let epi = dispatch
                        .matmul_epilogue
                        .as_ref()
                        .ok_or("expected fused Permute scatter epilogue")?;
                    if !matches!(epi.scatter, Some(OutputScatter::Permute { .. })) {
                        return Err(format!("expected Permute scatter, got {:?}", epi.scatter));
                    }
                }
                FusedKind::RmsNormPrologue => {
                    if variant == Path::Cooperative {
                        let pro = dispatch
                            .matmul_prologue
                            .as_ref()
                            .ok_or("expected late RmsNorm prologue on Cooperative matmul")?;
                        if pro.factors.len() != 2 {
                            return Err(format!(
                                "expected 2 RmsNorm prologue factors (weight + rsqrt), got {}",
                                pro.factors.len()
                            ));
                        }
                    }
                }
            }
            Ok(())
        }
    }

    /// Every matmul path the device has, preferred in turn, across fused
    /// epilogue, scatter, pairwise RoPE, gather prologue, and norm prologue
    /// slots, asserting both reference parity and that the fused path ran.
    #[test]
    fn every_fused_path_against_the_reference() {
        crate::kernels::sweep::run_cases::<Path, FusedSweep>();
    }

    #[test]
    fn only_unchecked_addends_are_padded() {
        let add = Problem {
            layout: Layout::PlainAdd,
            ..product(100, 64, 64)
        };
        assert!(!cooperative_geometry(&add, &F32).unwrap().pad_addend);
        assert!(cooperative_geometry(&add, &F16).unwrap().pad_addend);
        let geometry = cooperative_geometry(&add, &F32).unwrap();
        assert_eq!(geometry.grid, [4, 2, 1]);
        assert_eq!(geometry.output_bytes, 128 * 64 * 4);
    }

    #[test]
    fn product_decode_launch_and_code_agree_across_layouts() {
        for layout in [
            Layout::Plain,
            Layout::PlainAdd,
            Layout::TransposedA,
            Layout::TransposedAAdd,
            Layout::TransposedB,
            Layout::TransposedBAdd,
        ] {
            let (m, n, k) = (96, 128, 256);
            let dispatch = Dispatch {
                shader: layout.entry_ref().clone(),
                params: layout.params_words(m, n, k),
                ..Default::default()
            };
            let decoded = dispatch.product().expect("dense product");
            assert_eq!(
                (decoded.layout, decoded.m, decoded.n, decoded.k),
                (layout, m, n, k)
            );
            assert_eq!(dispatch.mnk(), Some((m, n, k)));

            let default_launch = decoded.launch(Variant::DefaultScalar, 1);
            assert_eq!(default_launch.workgroups, [2, 2, 1]);
            assert_eq!(default_launch.params, [m, n, k, 2]);
            assert_eq!(
                decoded.uniform_params(&Kernel::Default, default_launch.workgroups),
                default_launch.params
            );

            let typed_launch = decoded.launch(Variant::CooperativeTyped { specialize: false }, 4);
            assert_eq!(typed_launch.workgroups, [3, 4, 4]);
            assert_eq!(typed_launch.params, [m, n, k, 4]);
            assert_eq!(
                decoded.uniform_params(
                    &Kernel::CooperativeTyped {
                        types: MatrixTypes::F32_AS_F16,
                        splits: 4,
                        specialize: false,
                    },
                    typed_launch.workgroups
                ),
                typed_launch.params
            );

            let caps = blade_graphics::Capabilities::default();
            let code = Code::from_dispatch(&dispatch, &caps).expect("dense product code");
            assert_eq!(code.layout, layout);
            assert_eq!(code.implementation, CodeImpl::DefaultScalar);
            let (shader, _, entry_point) = module(
                &code,
                &CodeTarget {
                    capabilities: &caps,
                    knobs: MatmulKnobs::default(),
                    cooperative: None,
                },
            )
            .expect("default scalar module");
            assert!(!shader.source.is_empty());
            assert_eq!(entry_point, layout.entry_ref().entry_point());
        }
    }
}
