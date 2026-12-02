//! Winograd F(2,3) convolution transform and batched-product kernel family:
//! `Code` is both the pipeline cache key and the sole input to [`module`].

use crate::DType;
use crate::codegen::{MatMulOptions, MatmulKnobs, ScalarMatmulShape, ShaderModule};
use crate::compile::{Dispatch, Kernel, ShaderEntry, WeightFormat};
use crate::kernels::matmul::{CodeTarget, EpilogueCode, PrologueCode, layout_for_modifiers};

/// Complete codegen input and pipeline key for every Winograd transform and
/// batched-product dispatch.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Code {
    InputTransform {
        storage: DType,
        prologue: Option<PrologueCode>,
    },
    WeightTransform {
        storage: DType,
    },
    OutputTransform {
        fused_add: bool,
        epilogue: Option<EpilogueCode>,
    },
    BatchedMatMulCoop {
        storage: DType,
        tile: [u32; 2],
    },
    BatchedMatMulScalar {
        weights: WeightFormat,
        shape: Option<ScalarMatmulShape>,
    },
}

impl Code {
    /// Project a Winograd `dispatch` onto its pipeline key, or `None` if
    /// `dispatch` is not a Winograd entry.
    pub(crate) fn from_dispatch(dispatch: &Dispatch) -> Option<Self> {
        let storage = match dispatch.kernel {
            Kernel::WinogradTransform(storage) => storage,
            _ => DType::F32,
        };
        match dispatch.shader {
            ShaderEntry::WinogradInputTransform => Some(Self::InputTransform {
                storage,
                prologue: dispatch
                    .matmul_prologue
                    .as_ref()
                    .map(PrologueCode::from_compile),
            }),
            ShaderEntry::WinogradWeightTransform => Some(Self::WeightTransform { storage }),
            ShaderEntry::WinogradOutputTransform { fused } => Some(Self::OutputTransform {
                fused_add: fused,
                epilogue: dispatch
                    .matmul_epilogue
                    .as_ref()
                    .map(EpilogueCode::from_compile),
            }),
            ShaderEntry::WinogradBatchedMatMul => match dispatch.kernel {
                Kernel::WinogradMatmul { storage, tile } => {
                    Some(Self::BatchedMatMulCoop { storage, tile })
                }
                Kernel::ScalarMatmul(shape) => Some(Self::BatchedMatMulScalar {
                    weights: dispatch.weight_format,
                    shape: Some(shape),
                }),
                _ => Some(Self::BatchedMatMulScalar {
                    weights: dispatch.weight_format,
                    shape: None,
                }),
            },
            _ => None,
        }
    }

    pub(crate) fn entry(&self) -> ShaderEntry {
        match *self {
            Self::InputTransform { .. } => ShaderEntry::WinogradInputTransform,
            Self::WeightTransform { .. } => ShaderEntry::WinogradWeightTransform,
            Self::OutputTransform { fused_add, .. } => {
                ShaderEntry::WinogradOutputTransform { fused: fused_add }
            }
            Self::BatchedMatMulCoop { .. } | Self::BatchedMatMulScalar { .. } => {
                ShaderEntry::WinogradBatchedMatMul
            }
        }
    }

    pub(crate) fn label(&self) -> String {
        use std::hash::{Hash, Hasher};
        let suffix = |code: &Self| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            code.hash(&mut h);
            format!("{:016x}", h.finish())
        };
        match *self {
            Self::InputTransform {
                storage,
                ref prologue,
            } => {
                if prologue.is_some() {
                    format!(
                        "WinogradInputTransform:{storage:?}:prologue:{}",
                        suffix(self)
                    )
                } else {
                    format!("WinogradInputTransform:{storage:?}")
                }
            }
            Self::WeightTransform { storage } => format!("WinogradWeightTransform:{storage:?}"),
            Self::OutputTransform {
                fused_add,
                ref epilogue,
            } => {
                let entry = ShaderEntry::WinogradOutputTransform { fused: fused_add };
                if epilogue.is_some() {
                    format!("{entry:?}:epilogue:{}", suffix(self))
                } else {
                    format!("{entry:?}:scalar")
                }
            }
            Self::BatchedMatMulCoop { storage, tile } => {
                format!("WinogradBatchedMatMul:{storage:?}-{tile:?}")
            }
            Self::BatchedMatMulScalar {
                weights,
                shape: Some(shape),
            } => format!("WinogradBatchedMatMul:scalar-{weights:?}-{shape:?}"),
            Self::BatchedMatMulScalar {
                weights,
                shape: None,
            } => {
                if weights.uses_reduced_storage() {
                    format!("WinogradBatchedMatMul:weight-{weights:?}")
                } else {
                    "WinogradBatchedMatMul:scalar".to_owned()
                }
            }
        }
    }
}

/// Validate that a Winograd dispatch and [`Code`] carry only supported
/// attachments (enforced in both plan validation and pipeline codegen).
pub(crate) fn validate_dispatch(dispatch: &Dispatch, code: &Code) -> Result<(), String> {
    let has_pro = dispatch.matmul_prologue.is_some();
    let has_epi = dispatch.matmul_epilogue.is_some();
    let has_rms = dispatch.gemv_rmsnorm.is_some();
    let has_pairwise = dispatch
        .matmul_epilogue
        .as_ref()
        .is_some_and(|e| e.pairwise.is_some());
    match *code {
        Code::InputTransform { ref prologue, .. } => {
            if has_epi || has_rms {
                return Err(
                    "WinogradInputTransform: does not support epilogue or gemv_rmsnorm".to_owned(),
                );
            }
            if prologue.is_some() != has_pro {
                return Err(
                    "WinogradInputTransform: winograd::Code dropped matmul_prologue".to_owned(),
                );
            }
            if let Some(ref pro) = dispatch.matmul_prologue
                && let Some(ref gather) = pro.gather
                && !matches!(
                    gather,
                    crate::compile::InputGather::Upsample2x { .. }
                        | crate::compile::InputGather::Permute { .. }
                )
            {
                return Err(format!(
                    "WinogradInputTransform: unsupported input gather {gather:?}"
                ));
            }
        }
        Code::OutputTransform { ref epilogue, .. } => {
            if has_pro || has_rms || has_pairwise {
                return Err(format!(
                    "{:?}: does not support prologue, gemv_rmsnorm, or pairwise epilogue",
                    dispatch.shader
                ));
            }
            if epilogue.is_some() != has_epi {
                return Err(format!(
                    "{:?}: winograd::Code dropped matmul_epilogue",
                    dispatch.shader
                ));
            }
        }
        _ => {
            if has_pro || has_epi || has_rms {
                return Err(format!(
                    "{:?}: unsupported contraction attachment on Winograd stage",
                    dispatch.shader
                ));
            }
        }
    }
    Ok(())
}

/// Sole codegen entry point for Winograd transform and batched-product
/// dispatches. Takes only [`Code`] and [`CodeTarget`] — never `&Dispatch`.
pub(crate) fn module(
    code: &Code,
    target: &CodeTarget<'_>,
) -> Result<(ShaderModule, blade_graphics::ShaderDataLayout, &'static str), String> {
    let entry = code.entry();
    let group = entry.shader_group();
    let entry_point = entry.entry_point();
    let base = crate::runtime::shader_data_layout(&entry);
    match *code {
        Code::InputTransform {
            storage,
            ref prologue,
        } => {
            let layout = layout_for_modifiers(base, prologue.as_ref(), None);
            let pro = prologue.as_ref().map(PrologueCode::to_compile);
            let sm = if pro.is_some() {
                crate::codegen::winograd::transform_with_prologue(group, storage, pro.as_ref())
            } else {
                crate::codegen::winograd::transform(group, storage)
            };
            Ok((sm, layout, entry_point))
        }
        Code::WeightTransform { storage } => Ok((
            crate::codegen::winograd::transform(group, storage),
            base,
            entry_point,
        )),
        Code::OutputTransform {
            fused_add,
            ref epilogue,
        } => {
            if epilogue.as_ref().is_some_and(|e| e.pairwise.is_some()) {
                return Err(format!("{entry:?}: does not support pairwise epilogue"));
            }
            let layout = layout_for_modifiers(base, None, epilogue.as_ref());
            let epi = epilogue.as_ref().map(EpilogueCode::to_compile);
            let sm =
                crate::codegen::generate_winograd_output_with_epilogue(fused_add, epi.as_ref());
            Ok((sm, layout, entry_point))
        }
        Code::BatchedMatMulCoop { storage, tile } => {
            let native = crate::kernels::matmul::checked_cooperative_shape_for(
                target.capabilities,
                storage,
            )?;
            let sm = crate::codegen::winograd::matmul(
                storage,
                native,
                tile,
                target.capabilities.subgroup_size,
            );
            Ok((sm, base, entry_point))
        }
        Code::BatchedMatMulScalar { weights, shape } => {
            let sm = if let Some(shape) = shape {
                let limit = target.capabilities.max_compute_shared_memory_size;
                if limit != 0 && shape.shared_bytes() > limit {
                    return Err(format!(
                        "scalar tile requires {} shared bytes, device limit is {limit}",
                        shape.shared_bytes()
                    ));
                }
                let options = MatMulOptions {
                    format: weights,
                    tile: shape.geometry(),
                    knobs: MatmulKnobs {
                        k_stage: shape.k_stage,
                        interleave_columns: shape.interleave_columns,
                        unroll_k: shape.unroll_k,
                        vector_fragments: shape.vector_fragments,
                        ..target.knobs
                    },
                };
                crate::codegen::gen_block_matmul(group, options)
            } else if weights.uses_reduced_storage() {
                crate::codegen::generate_module_weighted(group, weights, target.knobs)
            } else {
                crate::codegen::generate_module(group, target.knobs)
            };
            Ok((sm, base, entry_point))
        }
    }
}
