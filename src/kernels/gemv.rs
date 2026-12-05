//! K-split GEMV (`M = 1`) kernel family: `Code` is both the pipeline cache
//! key and the sole input to [`module`].

use crate::codegen::{GemvShape, ShaderModule};
use crate::compile::{Dispatch, LoadSlot, ShaderEntry, StoreSlot, WeightFormat};
use crate::kernels::matmul::layout_for_modifiers;

/// Complete codegen input and pipeline key for every K-split GEMV dispatch
/// (forward, transposed B, fused addend, quantized/f16 weights, integer-dot
/// Q8_1 activations, folded RmsNorm, prologues, epilogues, pairwise RoPE, and
/// `CacheWriteRow` scatter).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Code {
    pub entry: ShaderEntry,
    pub weights: WeightFormat,
    pub shape: GemvShape,
    pub int_dot: bool,
    pub rmsnorm: bool,
    pub prologue: Option<LoadSlot<()>>,
    pub epilogue: Option<StoreSlot<()>>,
}

impl Code {
    /// Project a GEMV `dispatch` onto its pipeline key, or `None` if `dispatch`
    /// is not a GEMV entry.
    pub(crate) fn from_dispatch(dispatch: &Dispatch) -> Option<Self> {
        if !matches!(
            dispatch.shader,
            ShaderEntry::MatMulGemv
                | ShaderEntry::MatMulGemvAdd
                | ShaderEntry::MatMulGemvBT
                | ShaderEntry::MatMulGemvBTAdd
        ) {
            return None;
        }
        let shape = dispatch
            .gemv_shape()
            .unwrap_or_else(|| GemvShape::initial(dispatch.shader.shader_group()));
        Some(Self {
            entry: dispatch.shader.clone(),
            weights: dispatch.weight_format,
            shape,
            int_dot: dispatch.gemv_int_dot(),
            rmsnorm: dispatch.gemv_rmsnorm.is_some(),
            prologue: dispatch.matmul_prologue.as_ref().map(LoadSlot::key),
            epilogue: dispatch.matmul_epilogue.as_ref().map(StoreSlot::key),
        })
    }

    /// Name used by the profiler and pipeline-statistics dumps.
    pub(crate) fn label(&self) -> String {
        use std::hash::{Hash, Hasher};
        let e = &self.entry;
        let base = match (self.rmsnorm, self.int_dot) {
            (true, true) => format!(
                "{e:?}:gemv-rmsnorm-intdot-{:?}-{:?}",
                self.weights, self.shape
            ),
            (false, true) => format!("{e:?}:gemv-intdot-{:?}-{:?}", self.weights, self.shape),
            (true, false) => format!("{e:?}:rmsnorm-{:?}-{:?}", self.weights, self.shape),
            (false, false) => format!("{e:?}:gemv-{:?}-{:?}", self.weights, self.shape),
        };
        if self.prologue.is_some() || self.epilogue.is_some() {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.prologue.hash(&mut hasher);
            self.epilogue.hash(&mut hasher);
            let tag = match (self.prologue.is_some(), self.epilogue.is_some()) {
                (true, true) => "pro-epi",
                (true, false) => "prologue",
                (false, true) => "epilogue",
                (false, false) => unreachable!(),
            };
            format!("{base}:{tag}:{:016x}", hasher.finish())
        } else {
            base
        }
    }

    /// Binding layout for this GEMV pipeline, matching `runtime::binding`.
    pub(crate) fn layout(&self) -> blade_graphics::ShaderDataLayout {
        let base = if self.rmsnorm {
            crate::runtime::rmsnorm_gemv_data_layout()
        } else {
            crate::runtime::shader_data_layout(&self.entry)
        };
        layout_for_modifiers(base, self.prologue.as_ref(), self.epilogue.as_ref())
    }
}

/// Validate that a GEMV [`Code`] key carries only mutually compatible
/// attachments (enforced in both plan validation and pipeline codegen).
pub(crate) fn validate_code(code: &Code) -> Result<(), String> {
    let has_pro = code.prologue.is_some();
    let has_neighbour = code
        .epilogue
        .as_ref()
        .is_some_and(|e| e.neighbour.is_some());
    let has_paired = code.epilogue.as_ref().is_some_and(|e| e.paired.is_some());
    if has_paired {
        return Err(format!(
            "{:?}: GEMV does not support paired store epilogues",
            code.entry
        ));
    }
    if let Some(ref epi) = code.epilogue
        && let Some(ref scatter) = epi.scatter
        && scatter.cache_write_rows().is_none()
    {
        return Err(format!(
            "{:?}: GEMV only supports canonical CacheWriteRow output scatter",
            code.entry
        ));
    }
    if code.rmsnorm && has_pro {
        return Err(format!(
            "{:?}: GEMV cannot combine gemv_rmsnorm with matmul_prologue",
            code.entry
        ));
    }
    if has_neighbour && has_pro {
        return Err(format!(
            "{:?}: GEMV pairwise epilogue cannot combine with matmul_prologue",
            code.entry
        ));
    }
    if code.int_dot && has_neighbour {
        return Err(format!(
            "{:?}: GEMV integer-dot quantized activations do not support pairwise RoPE epilogue",
            code.entry
        ));
    }
    Ok(())
}

/// Sole codegen entry point for K-split GEMV dispatches.
///
/// Takes only [`Code`] and the device's `integer_dot` capability — never
/// `&Dispatch` — so the pipeline key is guaranteed to determine the generated
/// WGSL, binding layout, and entry point.
pub(crate) fn module(
    code: &Code,
    integer_dot: bool,
) -> Result<(ShaderModule, blade_graphics::ShaderDataLayout, &'static str), String> {
    validate_code(code)?;
    let group = code.entry.shader_group();
    let layout = code.layout();
    let entry_point = code.entry.entry_point();
    let pro = code.prologue.as_ref().map(LoadSlot::to_placeholder);
    let epi = code.epilogue.as_ref().map(StoreSlot::to_placeholder);

    let shader_module = if let Some(ref epi_stage) = epi
        && epi_stage.neighbour.is_some()
    {
        crate::codegen::generate_gemv_rope(group, code.weights, code.shape, code.rmsnorm, epi_stage)
    } else if code.int_dot {
        crate::codegen::generate_module_gemv_int_dot_with_modifiers(
            group,
            code.weights,
            code.shape,
            integer_dot,
            code.rmsnorm,
            pro.as_ref(),
            epi.as_ref(),
        )
    } else if code.rmsnorm {
        crate::codegen::generate_module_gemv_rmsnorm_with_modifiers(
            group,
            code.shape,
            code.weights,
            pro.as_ref(),
            epi.as_ref(),
        )
    } else {
        crate::codegen::generate_module_gemv_with_modifiers(
            group,
            code.weights,
            code.shape,
            pro.as_ref(),
            epi.as_ref(),
        )
    };
    Ok((shader_module, layout, entry_point))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::GemvReduction;
    use crate::compile::{
        BufferRef, GemvRmsNorm, IndexMap, Kernel, LoadGather, LoadSlot, NeighbourStage,
        RoPEPosition, SlotInput, StoreSlot,
    };
    use crate::schedule::{PointwiseDAG, Pw};

    fn validate_wgsl(source: &str, label: &str) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{label}: WGSL parse error: {}", e.emit_to_string(source)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all() ^ naga::valid::ValidationFlags::BINDINGS,
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: WGSL validation error: {e}"));
    }

    #[test]
    fn code_only_gemv_modules_validate_across_hooks_and_variants() {
        let bias_epi = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
                output: 2,
            },
            inputs: vec![SlotInput {
                buf: BufferRef(0),
                map: IndexMap::per_col(),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let rope_epi = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0)],
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 64,
                theta_bits: 10_000.0f32.to_bits(),
                position: RoPEPosition::DynamicOffset {
                    pos_buf: BufferRef(0),
                    pos_offset: 0,
                },
                inverse: false,
            }),
            scatter: Some(IndexMap::cache_write_row(BufferRef(0), 128)),
            paired: None,
        };
        let paired_pro = LoadSlot {
            inputs: Vec::new(),
            dag: Some(PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Silu(0),
                    Pw::Mul(2, 1),
                ],
                output: 3,
            }),
            gather: Some(LoadGather::paired(128, 64)),
        };
        let bt4_shape = GemvShape {
            threads: 32,
            reduction: GemvReduction::Tree,
            bt_rows: 4,
            column_groups: 1,
        };
        let fwd_shape = GemvShape::initial(crate::codegen::ShaderGroup::MatMulGemv);

        let cases = vec![
            (
                "bt4_add_bias",
                Dispatch {
                    shader: ShaderEntry::MatMulGemvBTAdd,
                    kernel: Kernel::Gemv {
                        shape: bt4_shape,
                        integer_dot: false,
                    },
                    matmul_epilogue: Some(bias_epi.clone()),
                    ..Default::default()
                },
                5usize, // A, B, C, src, epi_buf_0
            ),
            (
                "fwd_paired_pro_bias_epi",
                Dispatch {
                    shader: ShaderEntry::MatMulGemv,
                    kernel: Kernel::Gemv {
                        shape: fwd_shape,
                        integer_dot: false,
                    },
                    matmul_prologue: Some(paired_pro),
                    matmul_epilogue: Some(bias_epi.clone()),
                    ..Default::default()
                },
                4usize, // A, B, C, epi_buf_0
            ),
            (
                "int_dot_q40_rmsnorm_bias",
                Dispatch {
                    shader: ShaderEntry::MatMulGemv,
                    weight_format: WeightFormat::Q40,
                    kernel: Kernel::Gemv {
                        shape: fwd_shape,
                        integer_dot: true,
                    },
                    gemv_rmsnorm: Some(GemvRmsNorm {
                        weight: BufferRef(0),
                        eps_bits: 1e-5f32.to_bits(),
                    }),
                    matmul_epilogue: Some(bias_epi),
                    ..Default::default()
                },
                5usize, // A, norm_w, B, C, epi_buf_0
            ),
            (
                "fwd_rmsnorm_rope_cache",
                Dispatch {
                    shader: ShaderEntry::MatMulGemv,
                    kernel: Kernel::Gemv {
                        shape: fwd_shape,
                        integer_dot: false,
                    },
                    gemv_rmsnorm: Some(GemvRmsNorm {
                        weight: BufferRef(0),
                        eps_bits: 1e-5f32.to_bits(),
                    }),
                    matmul_epilogue: Some(rope_epi),
                    ..Default::default()
                },
                6usize, // A, norm_w, B, C, pairwise_pos, scatter_pos
            ),
        ];

        for (name, dispatch, expected_storage_bindings) in cases {
            let code = Code::from_dispatch(&dispatch).expect("GEMV code");
            let (sm, layout, entry) = module(&code, false).expect("valid GEMV code");
            assert_eq!(entry, "main");
            let storage_count = layout
                .bindings
                .iter()
                .filter(|b| matches!(b.1, blade_graphics::ShaderBinding::Buffer))
                .count();
            assert_eq!(
                storage_count, expected_storage_bindings,
                "{name}: unexpected storage binding count"
            );
            validate_wgsl(&sm.source, name);
        }
    }

    #[test]
    fn rejects_int_dot_with_pairwise_rope_epilogue() {
        let fwd_shape = GemvShape::initial(crate::codegen::ShaderGroup::MatMulGemv);
        let dispatch = Dispatch {
            shader: ShaderEntry::MatMulGemv,
            weight_format: WeightFormat::Q40,
            kernel: Kernel::Gemv {
                shape: fwd_shape,
                integer_dot: true,
            },
            matmul_epilogue: Some(StoreSlot {
                dag: PointwiseDAG {
                    n_inputs: 1,
                    ops: vec![Pw::LoadInput(0)],
                    output: 0,
                },
                inputs: Vec::new(),
                neighbour: Some(NeighbourStage::RoPE {
                    head_dim: 64,
                    theta_bits: 10_000.0f32.to_bits(),
                    position: RoPEPosition::Static { pos_offset: 0 },
                    inverse: false,
                }),
                scatter: None,
                paired: None,
            }),
            ..Default::default()
        };
        let code = Code::from_dispatch(&dispatch).expect("GEMV code");
        let err = module(&code, true)
            .err()
            .expect("expected int-dot + RoPE rejection");
        assert!(
            err.contains("integer-dot") && err.contains("RoPE"),
            "expected int-dot + RoPE rejection, got: {err}"
        );
    }
}
