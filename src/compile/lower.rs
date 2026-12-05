//! Target-aware plan lowering: kernel-family path selection, cooperative tile
//! padding, split-K, late RmsNorm prologue fusion, workgroup cooperative
//! selection, attention precision/shared-memory fitting, and dispatch
//! scheduling.
//!
//! Moving these passes into a single explicit lowering stage keeps compilation
//! target-aware and gives `Session` one finalized [`ExecutionPlan`] rather than
//! re-compiling inside runtime initialization.

use super::{
    AttentionParams, BufferRef, Dispatch, DispatchParams, ExecutionPlan, Kernel, ShaderEntry,
    WeightFormat, fuse_rmsnorm_into_add, fuse_rmsnorm_into_gemv, fuse_rmsnorm_prologues,
    schedule_dispatches, stages,
};
use crate::codegen::{
    CoopCaps, CoopConfig, CooperativeMatmulShape, MatrixTypes, WorkgroupMatmulShape,
};
use crate::kernels::matmul;

/// Cooperative-matrix precision policy for session construction and target
/// lowering.
///
/// Explicit typed F16/BF16 products require their native implementation and
/// are not widened or disabled by this policy. Native F32 accumulators do not
/// promise scalar IEEE FMA semantics; see [`crate::reference::native_matrix`].
/// To avoid native matrix arithmetic, use F32 operands with [`Self::Disabled`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoopPolicy {
    /// Prefer f32 operands and accumulators. On f16-only devices, enable f16 tiles for
    /// work that permits reduced input precision; explicitly pinned and ordinary
    /// derivative dispatches retain scalar f32 operands. Measured search may select
    /// f16 staging for scalar flash attention: forward Q/K and backward Q/K/V, with
    /// forward V, backward dO and dot arithmetic kept f32. Search also considers
    /// device-qualified F16/BF16 forward products, mixed-precision cooperative
    /// attention derivatives, AT/BT derivative products and pointwise convolution
    /// input gradients, subject to the caller's whole-program accuracy and timing
    /// gates. Explicit precision pins are never bypassed.
    #[default]
    Auto,
    /// Allow only f32 cooperative operands and accumulators, without f16
    /// staging or compensation. This is a precision policy, not a vendor
    /// restriction. Devices with only reduced-input cooperative tiles retain
    /// scalar f32 implementations.
    NativeF32,
    /// Disable cooperative selection for ordinary products, using scalar paths.
    /// Explicit typed products still require native cooperative matrices.
    Disabled,
    /// Use f16 tiles without residual compensation, including for
    /// derivative work. Faster than [`Self::Auto`] on f16-only devices,
    /// and can overflow or lose gradient range. Measured search also considers
    /// device-qualified typed F16/BF16 candidates for eligible forward products,
    /// AT/BT derivatives and pointwise convolution input gradients,
    /// subject to the caller's whole-program accuracy and timing gates.
    AllowF16,
}

impl CoopPolicy {
    pub(crate) fn filter_caps(self, mut caps: CoopCaps) -> CoopCaps {
        match self {
            Self::Disabled => caps = CoopCaps::default(),
            Self::NativeF32 => {
                caps.f16_tile = 0;
                caps.f16_attention_rows = 0;
            }
            Self::AllowF16 | Self::Auto => {}
        }
        caps
    }
}

/// Target hardware and policy parameters for [`ExecutionPlan::finalize_for_target`].
pub(crate) struct LowerTarget<'a> {
    pub coop_config: Option<&'a CoopConfig>,
    pub capabilities: &'a blade_graphics::Capabilities,
    pub coop_policy: CoopPolicy,
    pub workgroup_matmul: Option<WorkgroupMatmulShape>,
    pub serial_dispatch: bool,
    pub debug: bool,
    pub prepare_outputs: &'a [usize],
}

impl ExecutionPlan {
    /// Lower a compiled plan into its finalized target-ready form in one pass:
    /// attention tile precision, cooperative/scalar path selection and padding,
    /// scalar split-K, late RmsNorm fusions, native-f32 tiling, workgroup
    /// cooperative selection, flash shared-memory fitting, and barrier-group
    /// scheduling (including horizontal matmul fusion).
    pub(crate) fn finalize_for_target(
        &mut self,
        target: &LowerTarget<'_>,
    ) -> Option<stages::Preparation> {
        apply_attention_precision(self, target.coop_policy);
        let matmul = matmul::Target {
            cooperative: target.coop_config.copied(),
            matrix_hardware: target.capabilities.cooperative_matrix.is_supported(),
            allow_raw_f16: target.coop_policy == CoopPolicy::AllowF16,
            prefer: self.knobs.prefer_matmul,
        };
        let workgroup_ctx = target
            .workgroup_matmul
            .filter(|_| target.coop_policy == CoopPolicy::AllowF16)
            .map(|shape| (shape, target.capabilities));
        select_target_variants(
            self,
            &matmul,
            !self.skip_late_fusion && !target.debug,
            workgroup_ctx,
        );
        select_workgroup_matmuls(
            self,
            target.capabilities,
            target.workgroup_matmul,
            target.coop_policy,
        );
        if !self.skip_late_fusion && !target.debug {
            fuse_rmsnorm_prologues(self);
        }
        if let Some(head_dim) = self
            .dispatches
            .iter()
            .filter(|dispatch| dispatch.shader == ShaderEntry::FlashAttention)
            .map(|dispatch| {
                AttentionParams::from_words(&dispatch.params)
                    .expect("invalid attention parameters")
                    .head_dim
            })
            .max()
        {
            self.knobs
                .flash
                .fit_shared_memory(head_dim, target.capabilities.max_compute_shared_memory_size);
        }

        if target.serial_dispatch {
            log::info!("MEGANEURA_SERIAL_DISPATCH: forcing one dispatch per pass");
        }
        let fuse = !target.serial_dispatch && !target.debug;
        if target.prepare_outputs.is_empty() {
            schedule_dispatches(self, target.serial_dispatch, fuse);
            self.debug_validate("finalize_for_target");
            None
        } else {
            let prep = stages::schedule(self, target.prepare_outputs, target.serial_dispatch, fuse);
            self.debug_validate_prepared(&prep, "finalize_for_target(prepared)");
            Some(prep)
        }
    }
}

pub(crate) fn tiled_coop_shared_bytes(dispatch: &Dispatch, shape: CooperativeMatmulShape) -> u64 {
    let per_row = super::IndexMap::<()>::per_row();
    let row_factors = dispatch.matmul_prologue.as_ref().map_or(0, |p| {
        p.inputs.iter().filter(|inp| inp.map == per_row).count()
    });
    u64::from(shape.shared_bytes()) + row_factors as u64 * 64 * 4
}

/// Honor [`CoopPolicy`] and explicit pins on scalar flash f16 tiles.
///
/// Compile requests f16 staging only through
/// [`crate::CompileOptions::flash_f16_tiles`]. `NativeF32` and `Disabled`
/// clear every request, `AllowF16` enables staging, and `Auto` preserves the
/// compile request. A full-precision pin always clears the bit.
pub(crate) fn apply_attention_precision(plan: &mut ExecutionPlan, coop: CoopPolicy) {
    for dispatch in &mut plan.dispatches {
        let flash = match dispatch.shader {
            ShaderEntry::FlashAttention => true,
            ShaderEntry::AttentionGrad(kernel) => {
                kernel.path == crate::kernels::attention_grad::Path::Flash
            }
            _ => false,
        };
        if !flash || dispatch.requires_full_precision || dispatch.kernel == Kernel::BlockAttention {
            dispatch.attention_f16_tiles = false;
            continue;
        }
        dispatch.attention_f16_tiles = match coop {
            CoopPolicy::NativeF32 | CoopPolicy::Disabled => false,
            CoopPolicy::AllowF16 => true,
            CoopPolicy::Auto => dispatch.attention_f16_tiles,
        };
    }
}

/// Reset any prior workgroup-cooperative kernel selection back to its
/// device-independent base so a reloaded plan can be re-selected for the active
/// adapter.
pub(crate) fn reset_workgroup_matmuls(plan: &mut ExecutionPlan) {
    for dispatch in &mut plan.dispatches {
        if let Kernel::CooperativeWorkgroup { types, splits, .. } = dispatch.kernel {
            let product = dispatch.product().expect("workgroup product dimensions");
            if let Some(types) = types {
                dispatch.kernel = Kernel::CooperativeTyped {
                    types,
                    splits,
                    specialize: false,
                };
                dispatch.workgroups = product
                    .launch(
                        crate::kernels::matmul::Variant::CooperativeTyped { specialize: false },
                        splits,
                    )
                    .workgroups;
            } else {
                dispatch.kernel = Kernel::Default;
                dispatch.workgroups = product
                    .launch(crate::kernels::matmul::Variant::DefaultScalar, 1)
                    .workgroups;
            }
        }
    }
}

/// Select an opt-in workgroup-cooperative matmul shape for eligible F16/BF16
/// products when `coop_policy == CoopPolicy::AllowF16`.
pub(crate) fn select_workgroup_matmuls(
    plan: &mut ExecutionPlan,
    caps: &blade_graphics::Capabilities,
    workgroup_matmul: Option<WorkgroupMatmulShape>,
    coop_policy: CoopPolicy,
) {
    let Some(shape) = workgroup_matmul.filter(|_| coop_policy == CoopPolicy::AllowF16) else {
        return;
    };
    for dispatch in &mut plan.dispatches {
        let attachments = super::AttachmentSummary::of(dispatch);
        if !workgroup_shape_admits(
            dispatch,
            &attachments,
            dispatch.full_precision(),
            shape,
            caps,
        ) {
            continue;
        }
        let (types, splits) = match dispatch.kernel {
            Kernel::CooperativeTyped { types, splits, .. } => (Some(types), splits),
            _ => (None, 1),
        };
        let product = dispatch.product().expect("checked product");
        dispatch.kernel = Kernel::CooperativeWorkgroup {
            shape,
            types,
            splits,
        };
        dispatch.workgroups = product
            .launch(
                crate::kernels::matmul::Variant::CooperativeWorkgroup(shape),
                splits,
            )
            .workgroups;
    }
}

fn workgroup_shape_admits(
    dispatch: &Dispatch,
    attachments: &super::AttachmentSummary,
    requires_full_precision: bool,
    shape: WorkgroupMatmulShape,
    caps: &blade_graphics::Capabilities,
) -> bool {
    let (types, splits) = match dispatch.kernel {
        Kernel::CooperativeTyped { types, splits, .. } => (Some(types), splits),
        _ => (None, 1),
    };
    let f32 = matches!(
        dispatch.kernel,
        Kernel::Default | Kernel::SmallTile | Kernel::Cooperative
    );
    let transposed_a = matches!(
        dispatch.shader,
        ShaderEntry::MatMulAT | ShaderEntry::FusedMatMulATAdd
    );
    // K partitions write partial sums; a slot would act on each of them.
    let slots = shape.subgroup_rows > 0 && splits == 1;
    let loads = slots && types.is_none_or(|t| t.a == crate::DType::F32) && !transposed_a;
    let wg_caps = super::SlotCapabilities {
        load_prologue: loads,
        load_dag: loads,
        load_gather: loads,
        load_simple_multiplicative_only: false,
        store_epilogue: slots,
        store_scatter: slots,
        store_neighbour: slots
            && (shape.columns <= 64 || caps.max_compute_shared_memory_size >= 48 * 1024),
        store_paired: slots,
    };
    if !matches!(
        dispatch.shader,
        ShaderEntry::MatMul
            | ShaderEntry::MatMulAT
            | ShaderEntry::MatMulBT
            | ShaderEntry::FusedMatMulAdd
            | ShaderEntry::FusedMatMulATAdd
            | ShaderEntry::FusedMatMulBTAdd
    ) || dispatch.horizontal_batch > 1
        || wg_caps
            .check(attachments, Some([shape.rows, shape.columns]))
            .is_err()
        || requires_full_precision
        || dispatch.weight_format != WeightFormat::F32
        || (types.is_none() && dispatch.schedule_locked)
        || !(types.is_some() || f32)
    {
        return false;
    }
    dispatch.product().is_some_and(|product| {
        shape.supports_layout(
            caps,
            types.unwrap_or(MatrixTypes::F32_AS_F16),
            Some(product.layout.group()),
            product.m,
            product.n,
            product.k,
        ) && splits > 0
            && splits <= shape.k_blocks(product.k)
    })
}

impl Dispatch {
    /// Restore the consumers absorbed after the retained epilogue prefix.
    /// The outermost consumer still supplies the contraction's current output.
    pub(crate) fn pop_epilogues(&mut self, keep: usize) -> Vec<Dispatch> {
        let outer_output = self.output_buffer;
        let mut stages = Vec::new();
        while self.unfused_epilogue.len() > keep {
            let stage = self.unfused_epilogue.pop().unwrap();
            self.matmul_epilogue = stage.prev_epilogue;
            self.output_buffer = stage.orig_output_buffer;
            stages.push(stage.displaced);
        }
        stages.reverse();
        if let Some(last) = stages.last_mut() {
            last.output_buffer = outer_output;
        }
        stages
    }
}

/// Decide candidate load/store slot fusions jointly with target kernel
/// selection before locking in paths.
///
/// For each contraction carrying reversible fusion rollback stages
/// (`unfused_prologue` / `unfused_epilogue`), compares every reachable
/// `(kept_prologues, kept_epilogues)` prefix under the active target's
/// kernel family (`matmul::select` / `conv::select` + optional workgroup
/// cooperative shape) and hard precision-split constraints (`K >= LONG_SCALAR_K`).
/// Prefers the best achievable kernel tier (never downgrading Cooperative or
/// Register to tiled scalar just to keep an unsupported attachment), maximizing
/// fused stages within that tier. Any popped stages are materialized back into
/// `plan.dispatches`, and all rollback metadata is cleared on exit.
fn resolve_fusion_with_kernel_selection(
    plan: &mut ExecutionPlan,
    target: &matmul::Target,
    workgroup_ctx: Option<(WorkgroupMatmulShape, &blade_graphics::Capabilities)>,
) {
    use crate::kernels::conv;
    use std::collections::HashSet;

    let mut written_buffers: HashSet<BufferRef> = plan
        .dispatches
        .iter()
        .flat_map(Dispatch::write_buffers)
        .collect();

    fn prologue_at(d: &Dispatch, kept_p: usize) -> Option<&super::MatMulPrologue> {
        if kept_p == d.unfused_prologue.len() {
            d.matmul_prologue.as_ref()
        } else {
            d.unfused_prologue[kept_p].prev_prologue.as_ref()
        }
    }
    fn epilogue_at(d: &Dispatch, kept_e: usize) -> Option<&super::MatMulEpilogue> {
        if kept_e == d.unfused_epilogue.len() {
            d.matmul_epilogue.as_ref()
        } else {
            d.unfused_epilogue[kept_e].prev_epilogue.as_ref()
        }
    }
    fn precision_at(d: &Dispatch, kept_p: usize, kept_e: usize) -> (bool, bool) {
        let (base_fp, base_deriv) = if let Some(first_e) = d.unfused_epilogue.first() {
            (
                first_e.orig_requires_full_precision,
                first_e.orig_is_derivative,
            )
        } else if let Some(first_p) = d.unfused_prologue.first() {
            (
                first_p.orig_requires_full_precision,
                first_p.orig_is_derivative,
            )
        } else {
            (d.requires_full_precision, d.is_derivative)
        };
        // Preserve any precision/derivative requirement attached after fusion
        // (for instance by a layout flip or caller override) rather than
        // dropping it when an unrelated stage is popped.
        let extra_fp = d.requires_full_precision
            && !base_fp
            && !d
                .unfused_prologue
                .iter()
                .any(|s| s.displaced.requires_full_precision)
            && !d
                .unfused_epilogue
                .iter()
                .any(|s| s.displaced.requires_full_precision);
        let extra_deriv = d.is_derivative
            && !base_deriv
            && !d.unfused_prologue.iter().any(|s| s.displaced.is_derivative)
            && !d.unfused_epilogue.iter().any(|s| s.displaced.is_derivative);
        let fp = base_fp
            || extra_fp
            || d.unfused_prologue[..kept_p]
                .iter()
                .any(|s| s.displaced.requires_full_precision)
            || d.unfused_epilogue[..kept_e]
                .iter()
                .any(|s| s.displaced.requires_full_precision);
        let deriv = base_deriv
            || extra_deriv
            || d.unfused_prologue[..kept_p]
                .iter()
                .any(|s| s.displaced.is_derivative)
            || d.unfused_epilogue[..kept_e]
                .iter()
                .any(|s| s.displaced.is_derivative);
        (fp, deriv)
    }

    let conv_target = conv::Target {
        cooperative: target.cooperative,
        allow_raw_f16: target.allow_raw_f16,
    };

    for index in (0..plan.dispatches.len()).rev() {
        let d = &plan.dispatches[index];
        let max_p = d.unfused_prologue.len();
        let max_e = d.unfused_epilogue.len();
        if max_p == 0 && max_e == 0 {
            continue;
        }

        let best: Option<(usize, usize)> = if let Some(base_problem) = matmul::Problem::of(d) {
            // Kernel tier, then a stage the kernel runs badly (repeated load
            // arithmetic, or erf on the wide scalar tile), then stages popped.
            type Score = (u8, bool, usize);
            let mut best_choice: Option<(Score, (usize, usize))> = None;
            for kept_p in 0..=max_p {
                let pro = prologue_at(d, kept_p);
                for kept_e in 0..=max_e {
                    let epi = epilogue_at(d, kept_e);
                    let (req_fp, is_deriv) = precision_at(d, kept_p, kept_e);
                    let attachments =
                        super::AttachmentSummary::from_slots(pro, epi, d.gemv_rmsnorm.is_some());
                    let cand_problem = matmul::Problem {
                        requires_full_precision: req_fp || is_deriv,
                        attachments,
                        ..base_problem
                    };
                    let dispatch_target = matmul::Target {
                        allow_raw_f16: target.allow_raw_f16 && !req_fp,
                        ..*target
                    };
                    let path = matmul::select(&cand_problem, &dispatch_target);
                    let wg_ok = workgroup_ctx.is_some_and(|(shape, caps)| {
                        workgroup_shape_admits(d, &attachments, req_fp || is_deriv, shape, caps)
                    });
                    let hard_split_blocked = cand_problem.k >= matmul::LONG_SCALAR_K
                        && matches!(d.weight_format, WeightFormat::F32 | WeightFormat::F16)
                        && !wg_ok
                        && matches!(
                            path,
                            matmul::Path::SmallTile
                                | matmul::Path::WideTile
                                | matmul::Path::Compiled
                        )
                        && !super::split_k::epilogue_fits_sum_rows(epi, cand_problem.n);
                    let tier = if hard_split_blocked {
                        u8::MAX
                    } else if target.prefer == Some(path) || (wg_ok && target.prefer.is_none()) {
                        0
                    } else {
                        let base = match path {
                            matmul::Path::Cooperative => 1,
                            matmul::Path::Register => 2,
                            matmul::Path::SmallTile
                            | matmul::Path::WideTile
                            | matmul::Path::Compiled => 3,
                        };
                        base + u8::from(target.prefer.is_some())
                    };
                    // A pointwise load stage runs once per column tile that
                    // reads the element, where the pass it replaces ran once.
                    // From the second tile on that is a loss: a SwiGLU gate
                    // into 512x1536x576 takes a cooperative product from 47.0
                    // to 66.9 us on RTX 5070 and from 92.6 to 142.1 us on Arc
                    // B570, to save a pass of 7 and 15 us. A grid too small to
                    // occupy the device does not hide it either: SmolLM2-135M's
                    // down projection at prefill (128x576x1536, 18 workgroups)
                    // with the gate fused makes the GPU step 5% slower on Arc
                    // B570 and 25% on Radeon RX 7900 XT, and SmolVLA's split
                    // one (50x720x2048) 2.5% on RTX 5070.
                    let tile = if wg_ok {
                        workgroup_ctx.map(|(shape, _)| [shape.rows, shape.columns])
                    } else {
                        <matmul::Path as crate::kernels::Family>::tile(
                            path,
                            &cand_problem,
                            &dispatch_target,
                        )
                    };
                    let column_tiles =
                        tile.map_or(1, |[_, columns]| cand_problem.n.div_ceil(columns.max(1)));
                    let repeats_load_arithmetic = attachments.has_load_dag
                        && column_tiles > 1
                        && !d.unfused_prologue[..kept_p].iter().any(|s| s.requested);
                    // An erf stage in the store of the 128x64 scalar tile can slow the
                    // whole product: Whisper-tiny's fc1 input gradient (1500x1536x384)
                    // takes 313 us with the GELU derivative fused against 152 + 18 us
                    // apart on RTX 5070. Arc B570 (449 against 425 + 90 us) and Radeon
                    // RX 7900 XT (129 against 116 + 35 us) run it faster fused; they give
                    // that up here and keep the two passes they ran before fusion.
                    let erf_on_wide_tile =
                        path == matmul::Path::WideTile && epi.is_some_and(|e| e.dag.uses_erf());
                    let popped = (max_p - kept_p) + (max_e - kept_e);
                    let score = (tier, repeats_load_arithmetic || erf_on_wide_tile, popped);
                    if best_choice.is_none_or(|(best_score, _)| score < best_score) {
                        best_choice = Some((score, (kept_p, kept_e)));
                    }
                }
            }
            best_choice.map(|(_, choice)| choice)
        } else if let Some(base_problem) = conv::Problem::of(d) {
            let mut best_choice: Option<((u8, usize), (usize, usize))> = None;
            for kept_p in 0..=max_p {
                let pro = prologue_at(d, kept_p);
                for kept_e in 0..=max_e {
                    let epi = epilogue_at(d, kept_e);
                    let (req_fp, is_deriv) = precision_at(d, kept_p, kept_e);
                    let attachments =
                        super::AttachmentSummary::from_slots(pro, epi, d.gemv_rmsnorm.is_some());
                    let cand_problem = conv::Problem {
                        requires_full_precision: req_fp || is_deriv,
                        attachments,
                        ..base_problem
                    };
                    let dispatch_target = conv::Target {
                        allow_raw_f16: conv_target.allow_raw_f16 && !req_fp,
                        ..conv_target
                    };
                    let path = conv::select(&cand_problem, &dispatch_target);
                    let tier = match path {
                        conv::Path::Cooperative => 0,
                        conv::Path::Product | conv::Path::Register => 1,
                        conv::Path::Compiled => 2,
                    };
                    let popped = (max_p - kept_p) + (max_e - kept_e);
                    let score = (tier, popped);
                    if best_choice.is_none_or(|(best_score, _)| score < best_score) {
                        best_choice = Some((score, (kept_p, kept_e)));
                    }
                }
            }
            best_choice.map(|(_, choice)| choice)
        } else {
            None
        };

        let Some((kept_p, kept_e)) = best else {
            continue;
        };
        if kept_p == max_p && kept_e == max_e {
            continue;
        }

        let (new_fp, new_deriv) = precision_at(&plan.dispatches[index], kept_p, kept_e);
        let d = &mut plan.dispatches[index];
        let popped_epi = d.pop_epilogues(kept_e);
        if !popped_epi.is_empty() {
            for restored in &popped_epi {
                written_buffers.insert(restored.output_buffer);
            }
            written_buffers.insert(d.output_buffer);
        }

        let mut popped_pro = Vec::with_capacity(max_p - kept_p);
        if kept_p < max_p {
            while d.unfused_prologue.len() > kept_p {
                let stage = d.unfused_prologue.pop().expect("checked length");
                d.matmul_prologue = stage.prev_prologue;
                d.input_buffers[0] = stage.orig_input_a;
                if written_buffers.insert(stage.displaced.output_buffer) {
                    popped_pro.push(stage.displaced);
                }
            }
        }
        d.requires_full_precision = new_fp;
        d.is_derivative = new_deriv;
        d.unfused_epilogue.clear();
        d.unfused_prologue.clear();

        if !popped_epi.is_empty() {
            plan.dispatches.splice(index + 1..index + 1, popped_epi);
        }
        if !popped_pro.is_empty() {
            plan.dispatches.splice(index..index, popped_pro);
        }
    }

    for dispatch in &mut plan.dispatches {
        dispatch.unfused_epilogue.clear();
        dispatch.unfused_prologue.clear();
    }
    plan.debug_validate("resolve_fusion_with_kernel_selection");
}

/// Per-dispatch kernel-variant selection: resolves candidate slot fusions
/// jointly with target kernel selection, promotes each convolution and dense
/// product to the path its kernel family selects (cooperative tiles with their
/// padding, register kernels, or 32-wide / wide scalar tiles), then runs scalar
/// split-K and the RmsNorm→matmul prologue fusions that depend on selected
/// paths. Mutates the plan in place. Tuning may replace these initial choices
/// by measurement, asking the same families what is legal.
fn select_target_variants(
    plan: &mut ExecutionPlan,
    target: &matmul::Target,
    fuse_prologues: bool,
    workgroup_ctx: Option<(WorkgroupMatmulShape, &blade_graphics::Capabilities)>,
) {
    // Lowering may insert split-K dispatches or delete fused norms,
    // invalidating any barrier groups computed before lowering.
    plan.groups.clear();
    let coop_config = target.cooperative.as_ref();
    reset_workgroup_matmuls(plan);
    resolve_fusion_with_kernel_selection(plan, target, workgroup_ctx);
    select_conv_paths(plan, coop_config, target.allow_raw_f16);
    select_matmul_paths(plan, target);
    select_batch_register_matmuls(plan, target);
    let wg = crate::schedule::GridShape::default().workgroup_size;
    for dispatch in &mut plan.dispatches {
        if let Some(dag) = dispatch.pointwise() {
            let len = dispatch.params.first().copied().unwrap_or(0);
            let work_items = if dag.can_vectorize(dispatch.pointwise_storage, len) {
                len / 4
            } else {
                len
            };
            dispatch.workgroups = [work_items.div_ceil(wg), 1, 1];
        }
    }

    plan.split_long_scalar_products();
    plan.split_low_occupancy_scalar_products();
    plan.debug_validate("select_target_variants(split_k)");

    // Apply RmsNorm+MatMul prologue fusion only after per-dispatch coop
    // selection. A coop-capable device can still route small matmuls to a
    // scalar pipeline, which has no prologue implementation. The fusion
    // pass filters for kernels that support prologues and attaches factor
    // buffers on `matmul_prologue` (`Dispatch::read_buffers` reports them
    // to scheduling and memory planning). Debug sessions skip it —
    // dispatch-level fusion is numerics-neutral, and keeping the RmsNorm
    // output materialized is the point of debug mode.
    if fuse_prologues {
        fuse_rmsnorm_prologues(plan);
        fuse_rmsnorm_into_add(plan);
        fuse_rmsnorm_into_gemv(plan);
    }
    // Aligned native-f32 products share 64-row tiles between four subgroups.
    // Up to 16 K partitions of at least 128 each raise small outputs toward
    // 512 workgroups; 128 columns are used when partitions can still reach
    // that target, 64 otherwise. Ragged, pinned and fused-epilogue products
    // keep their kernel; tuning can challenge unsplit choices.
    if coop_config.is_some_and(|c| c.tile_size == 16 && !c.use_f16_input) {
        for index in (0..plan.dispatches.len()).rev() {
            let dispatch = &plan.dispatches[index];
            let Some((m, n, k)) = dispatch.mnk() else {
                continue;
            };
            let max_splits = crate::kernels::occupancy::NATIVE_F32_TILED_SPLITS.max_splits(k);
            let groups = |columns: u32| u64::from(m / 64) * u64::from(n / columns);
            let wide = n.is_multiple_of(128) && groups(128) * u64::from(max_splits) >= 512;
            let shape = CooperativeMatmulShape {
                columns: if wide { 128 } else { 64 },
                k_stage: 16,
                prefetch: false,
            };
            if !shape.fits_dimensions(m, n, k)
                || tiled_coop_shared_bytes(dispatch, shape) > 16 * 1024
            {
                continue;
            }
            let output_groups = u32::try_from(groups(shape.columns)).unwrap_or(u32::MAX);
            let splits =
                crate::kernels::occupancy::NATIVE_F32_TILED_SPLITS.splits(output_groups, k);
            // Fused, pinned and aliased forms keep their kernel.
            let _ = plan.tile_native_f32_matmul(index, shape, splits, 32 * 1024 * 1024);
        }
    }
    plan.debug_validate("select_target_variants");
}

/// Promote each 64-wide convolution its kernel family admits to a
/// generated cooperative kernel, and size its workgroups and output.
fn select_conv_paths(
    plan: &mut ExecutionPlan,
    coop_config: Option<&CoopConfig>,
    allow_raw_f16: bool,
) {
    use crate::kernels::conv;
    let target = conv::Target {
        cooperative: coop_config.copied(),
        allow_raw_f16,
    };
    for index in 0..plan.dispatches.len() {
        let Some(problem) = conv::Problem::of(&plan.dispatches[index]) else {
            continue;
        };
        let target = conv::Target {
            allow_raw_f16: target.allow_raw_f16 && !plan.dispatches[index].requires_full_precision,
            ..target
        };
        match conv::select(&problem, &target) {
            conv::Path::Compiled => continue,
            // The tiles stage an im2col slab through workgroup memory, which
            // costs more than it saves where no cooperative matrices consume
            // it: on Adreno 740 the register kernel ran D-FINE-N's
            // convolutions 3–22× faster, and about 2× on an RTX 3050 without
            // cooperative matrices.
            conv::Path::Register => {
                let dispatch = &mut plan.dispatches[index];
                dispatch.kernel = Kernel::RegisterConv(problem.register_block());
                dispatch.workgroups = problem.register_workgroups();
                continue;
            }
            conv::Path::Product => {
                let tile = conv::product_admits(&problem, &target)
                    .expect("an admitted 1x1 product is legal");
                let dispatch = &mut plan.dispatches[index];
                dispatch.kernel = Kernel::RegisterMatmul(tile);
                dispatch.workgroups = crate::kernels::matmul::register_workgroups(
                    tile,
                    problem.m,
                    problem.n,
                    problem.batch,
                );
                continue;
            }
            conv::Path::Cooperative => {}
        }
        let config = coop_config.expect("cooperative paths need a configuration");
        let geometry = conv::cooperative_geometry(&problem, config)
            .expect("an admitted cooperative convolution is legal");
        let dispatch = &mut plan.dispatches[index];
        dispatch.kernel = Kernel::Cooperative;
        dispatch.shader = problem.cooperative_entry();
        dispatch.workgroups = geometry.grid;
        let output = dispatch.output_buffer;
        let extra = dispatch.input_buffers.get(2).copied();
        let has_scatter = dispatch
            .matmul_epilogue
            .as_ref()
            .is_some_and(|e| e.scatter.is_some());
        // Direct cooperative stores cover complete sub-tiles; scattered
        // outputs always stage through bounds-checked shared memory.
        if !has_scatter {
            pad_buffer(plan, output, geometry.output_bytes);
        }
        if let Some(extra) = extra {
            pad_buffer(plan, extra, geometry.output_bytes);
        }
    }
}

/// Pick each dense product's path from its kernel family, and size its
/// workgroups and buffers for it.
fn select_matmul_paths(plan: &mut ExecutionPlan, target: &matmul::Target) {
    for index in 0..plan.dispatches.len() {
        let Some(problem) = matmul::Problem::of(&plan.dispatches[index]) else {
            continue;
        };
        let target = matmul::Target {
            allow_raw_f16: target.allow_raw_f16 && !plan.dispatches[index].requires_full_precision,
            ..*target
        };
        match matmul::select(&problem, &target) {
            matmul::Path::Cooperative => {
                let config = target
                    .cooperative
                    .as_ref()
                    .expect("cooperative paths need a configuration");
                let geometry = matmul::cooperative_geometry(&problem, config)
                    .expect("an admitted cooperative product is legal");
                let dispatch = &mut plan.dispatches[index];
                dispatch.kernel = Kernel::Cooperative;
                dispatch.workgroups = geometry.grid;
                let output = dispatch.output_buffer;
                let addend = geometry.pad_addend.then(|| dispatch.input_buffers[2]);
                let has_scatter = dispatch
                    .matmul_epilogue
                    .as_ref()
                    .is_some_and(|e| e.scatter.is_some());
                if !has_scatter {
                    pad_buffer(plan, output, geometry.output_bytes);
                }
                if let Some(addend) = addend {
                    pad_buffer(plan, addend, geometry.output_bytes);
                }
            }
            // The tiles stage A and B through workgroup memory; without
            // cooperative matrices to consume it, registers are faster: on
            // Adreno 740 D-FINE-N's products ran about 4× faster.
            matmul::Path::Register => {
                let tile = matmul::register_tile(problem.m, problem.n, problem.k)
                    .expect("an admitted register product is aligned");
                let dispatch = &mut plan.dispatches[index];
                dispatch.kernel = Kernel::RegisterMatmul(tile);
                dispatch.workgroups = matmul::register_workgroups(tile, problem.m, problem.n, 1);
            }
            matmul::Path::SmallTile => {
                let dispatch = &mut plan.dispatches[index];
                let product = dispatch.product().expect("dense product");
                dispatch.kernel = Kernel::SmallTile;
                dispatch.workgroups = product.launch(matmul::Variant::SmallScalar, 1).workgroups;
            }
            matmul::Path::WideTile => {
                let dispatch = &mut plan.dispatches[index];
                let product = dispatch.product().expect("dense product");
                dispatch.kernel = Kernel::ScalarMatmul(matmul::WIDE_TILE);
                dispatch.workgroups = product
                    .launch(matmul::Variant::Scalar(matmul::WIDE_TILE), 1)
                    .workgroups;
            }
            matmul::Path::Compiled => {}
        }
    }
}

/// Batch-major products are not in the matmul family; give them the
/// register kernel by the same rules as [`matmul::Path::Register`]. Runs
/// before split-K and horizontal packing, which leave the register kernel
/// alone.
fn select_batch_register_matmuls(plan: &mut ExecutionPlan, target: &matmul::Target) {
    for dispatch in &mut plan.dispatches {
        if dispatch.shader != ShaderEntry::BatchMatMul
            || !matches!(dispatch.kernel, Kernel::Default | Kernel::SmallTile)
            || dispatch.schedule_locked
            || dispatch.matmul_epilogue.is_some()
            || dispatch.matmul_prologue.is_some()
            || dispatch.weight_format != WeightFormat::F32
        {
            continue;
        }
        let Some((m, n, k)) = dispatch.mnk() else {
            continue;
        };
        let batch = dispatch.params[3];
        if let Ok(tile) = matmul::register_admits_product([m, n, k], batch, target) {
            dispatch.kernel = Kernel::RegisterMatmul(tile);
            dispatch.workgroups = matmul::register_workgroups(tile, m, n, batch);
        }
    }
}

/// Grow physical capacity of `buffer` to at least `bytes` while preserving its
/// original logical byte length in `plan.logical_buffers`.
fn pad_buffer(plan: &mut ExecutionPlan, buffer: BufferRef, bytes: usize) {
    let idx = buffer.0 as usize;
    if bytes <= plan.buffers[idx] {
        return;
    }
    if plan.logical_buffers.is_empty() {
        plan.logical_buffers = plan.buffers.clone();
    } else if plan.logical_buffers.len() < plan.buffers.len() {
        let start = plan.logical_buffers.len();
        plan.logical_buffers
            .extend_from_slice(&plan.buffers[start..]);
    }
    plan.buffers[idx] = bytes;
}

#[cfg(test)]
pub(crate) fn select_variants(
    plan: &mut ExecutionPlan,
    config: Option<&CoopConfig>,
    fuse_prologues: bool,
    allow_raw_f16: bool,
) {
    let target = matmul::Target {
        cooperative: config.copied(),
        matrix_hardware: config.is_some(),
        allow_raw_f16,
        prefer: plan.knobs.prefer_matmul,
    };
    select_target_variants(plan, &target, fuse_prologues, None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Graph, compile};

    const TILE: WorkgroupMatmulShape = WorkgroupMatmulShape {
        rows: 64,
        columns: 64,
        k_stage: 32,
        threads: 64,
        stage_operands: false,
        subgroup_rows: 0,
        prefetch: false,
    };

    fn caps() -> blade_graphics::Capabilities {
        let mut caps = blade_graphics::Capabilities {
            max_compute_shared_memory_size: 32768,
            shader_float16: true,
            shader_bfloat16: true,
            ..Default::default()
        };
        caps.cooperative_matrix.workgroup = blade_graphics::WorkgroupCooperativeMatrix {
            granularities: vec![blade_graphics::CooperativeMatrixGranularity {
                operand: blade_graphics::CooperativeMatrixOperand::F16,
                size: [16, 16, 16],
                invocations: 64,
            }],
            max_workgroup_size: 256,
            max_dimension: 1024,
            reserved_shared_memory: 8192,
        };
        caps
    }

    fn matmul_plan(m: usize, n: usize, k: usize) -> ExecutionPlan {
        let mut g = Graph::new();
        let a = g.input("a", &[m, k]);
        let b = g.input("b", &[k, n]);
        let y = g.matmul(a, b);
        g.set_outputs(vec![y]);
        compile::compile(&g)
    }

    #[test]
    fn scalar_splits_survive_register_selection() {
        for matrix_hardware in [false, true] {
            let target = matmul::Target {
                cooperative: None,
                matrix_hardware,
                allow_raw_f16: false,
                prefer: None,
            };
            for (m, n, k, splits) in [
                (256, 1024, 8192, 8),
                (64, 576, 49152, 48),
                (32, 1024, 4096, 4),
            ] {
                let mut plan = matmul_plan(m, n, k);
                select_target_variants(&mut plan, &target, false, None);
                if !matrix_hardware && k == 4096 {
                    assert!(matches!(
                        plan.dispatches[0].kernel,
                        Kernel::RegisterMatmul(_)
                    ));
                } else {
                    assert!(
                        matches!(plan.dispatches[0].kernel, Kernel::SplitMatmul { splits: count, .. } if count == splits)
                    );
                    assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumRows);
                }
            }
        }
    }

    #[test]
    fn small_block_shapes_preserve_nvidia_scalar_geometry() {
        let coop = CoopConfig::square(16, true);
        for rows in [6, 16] {
            for (inner, columns) in [(1024, 256), (256, 768)] {
                let mut serial = Graph::new();
                let a = serial.input("a", &[rows, inner]);
                let b = serial.parameter("b", &[inner, columns]);
                let y = serial.matmul(a, b);
                serial.set_outputs(vec![y]);
                let mut serial = compile::compile(&serial);
                select_variants(&mut serial, Some(&coop), false, false);

                let mut grouped = Graph::new();
                let a = grouped.input("a", &[rows, 8 * inner]);
                let b = grouped.parameter("b", &[8, inner, columns]);
                let y = grouped.block_matmul(a, b);
                grouped.set_outputs(vec![y]);
                let mut grouped = compile::compile(&grouped);
                select_variants(&mut grouped, Some(&coop), false, false);
                let serial = &serial.dispatches[0];
                let grouped = &grouped.dispatches[0];
                assert!(!serial.use_coop() && !grouped.use_coop());
                let Kernel::SplitMatmul { shape, .. } = serial.kernel else {
                    panic!("{rows}x{inner}x{columns} is not split: {:?}", serial.kernel);
                };
                assert_eq!(shape.tile_size == 32, grouped.use_small_tiles());
                assert_eq!(serial.workgroups[..2], grouped.workgroups[..2]);
                assert_eq!(grouped.workgroups[2], 8);
            }
        }
    }

    #[test]
    fn flash_f16_tiles_follow_the_session_policy() {
        use crate::compile::CompileOptions;
        use crate::kernels::attention_grad::Path;

        let training_plan = |full_precision: bool, backward_tiles: bool| {
            let mut graph = Graph::new();
            let q = graph.parameter("q", &[128, 64]);
            let k = graph.parameter("k", &[128, 64]);
            let v = graph.parameter("v", &[128, 64]);
            if full_precision {
                graph.begin_full_precision_region();
            }
            let y = graph.full_attention(q, k, v, 1, 1, 64);
            let loss = graph.sum_all(y);
            graph.set_outputs(vec![loss]);
            let graph = crate::autodiff::differentiate(&graph);
            let options = CompileOptions {
                flash_f16_tiles: backward_tiles,
                flash_forward_coop: false,
                ..CompileOptions::default()
            };
            compile::compile_with_caps(&graph, &options, CoopCaps::default(), 65_536)
        };
        let tiles = |plan: &ExecutionPlan, forward: bool| -> bool {
            let flags: Vec<bool> = plan
                .dispatches
                .iter()
                .filter(|dispatch| match dispatch.shader {
                    ShaderEntry::FlashAttention => forward,
                    ShaderEntry::AttentionGrad(kernel) => !forward && kernel.path == Path::Flash,
                    _ => false,
                })
                .map(|dispatch| dispatch.attention_f16_tiles)
                .collect();
            assert!(
                !flags.is_empty(),
                "missing flash dispatch, forward={forward}"
            );
            assert!(flags.iter().all(|tiles| *tiles == flags[0]));
            flags[0]
        };

        let ordinary = training_plan(false, false);
        assert!(!tiles(&ordinary, true));
        assert!(!tiles(&ordinary, false));
        let requested = training_plan(false, true);
        assert!(tiles(&requested, true));
        assert!(tiles(&requested, false));

        for (policy, want) in [
            (CoopPolicy::NativeF32, false),
            (CoopPolicy::Disabled, false),
            (CoopPolicy::Auto, true),
            (CoopPolicy::AllowF16, true),
        ] {
            let mut plan = requested.clone();
            apply_attention_precision(&mut plan, policy);
            assert_eq!(tiles(&plan, true), want);
            assert_eq!(tiles(&plan, false), want);
        }

        let mut blocked = requested.clone();
        for d in &mut blocked.dispatches {
            if matches!(d.shader, ShaderEntry::AttentionGrad(_)) {
                d.kernel = Kernel::BlockAttention;
            }
        }
        apply_attention_precision(&mut blocked, CoopPolicy::AllowF16);
        assert!(!tiles(&blocked, false));
        assert!(tiles(&blocked, true));

        let mut pinned = training_plan(true, true);
        apply_attention_precision(&mut pinned, CoopPolicy::AllowF16);
        assert!(!tiles(&pinned, true));
        assert!(!tiles(&pinned, false));
    }

    #[test]
    fn large_workgroup_tiles_respect_device_memory_and_dimensions() {
        let mut device = caps();
        device.max_compute_shared_memory_size = 49152;
        device.cooperative_matrix.workgroup.granularities = [
            blade_graphics::CooperativeMatrixOperand::F16,
            blade_graphics::CooperativeMatrixOperand::Bf16,
        ]
        .map(|operand| blade_graphics::CooperativeMatrixGranularity {
            operand,
            size: [16, 16, 16],
            invocations: 256,
        })
        .to_vec();
        let tile = WorkgroupMatmulShape {
            rows: 128,
            columns: 256,
            k_stage: 32,
            threads: 256,
            stage_operands: false,
            subgroup_rows: 0,
            prefetch: false,
        };
        assert!(tile.supports(&device, MatrixTypes::F32_AS_F16, 1536, 512, 384));
        let deeper = WorkgroupMatmulShape {
            k_stage: 64,
            ..tile
        };
        assert!(!deeper.supports(&device, MatrixTypes::F32_AS_F16, 1536, 512, 384));
        assert!(deeper.supports(&device, MatrixTypes::BF16, 1536, 512, 384));
        assert!(
            !WorkgroupMatmulShape {
                stage_operands: true,
                ..deeper
            }
            .supports(&device, MatrixTypes::BF16, 1536, 512, 384)
        );
        device.cooperative_matrix.workgroup.max_dimension = 128;
        assert!(!tile.supports(&device, MatrixTypes::BF16, 1536, 512, 384));
        assert!(!tile.supports(&device, MatrixTypes::F32_AS_F16, 1536, 512, 384));

        let overflow = WorkgroupMatmulShape {
            rows: u32::MAX - 3,
            columns: 256,
            ..tile
        };
        device.cooperative_matrix.workgroup.max_dimension = u32::MAX;
        assert_eq!(overflow.shared_bytes(MatrixTypes::F32_AS_F16, false), None);
        assert!(!overflow.supports(&device, MatrixTypes::F32_AS_F16, 1536, 512, 384));
    }

    #[test]
    fn workgroup_selection_respects_precision_device_and_shape() {
        for (dims, policy, device, expected) in [
            ((128, 256, 128), CoopPolicy::AllowF16, caps(), true),
            ((129, 256, 128), CoopPolicy::AllowF16, caps(), true),
            ((128, 257, 128), CoopPolicy::AllowF16, caps(), false),
            ((128, 256, 129), CoopPolicy::AllowF16, caps(), false),
            ((128, 256, 128), CoopPolicy::NativeF32, caps(), false),
            ((128, 256, 128), CoopPolicy::Auto, caps(), false),
            ((128, 256, 128), CoopPolicy::Disabled, caps(), false),
            (
                (128, 256, 128),
                CoopPolicy::AllowF16,
                blade_graphics::Capabilities::default(),
                false,
            ),
        ] {
            let mut plan = matmul_plan(dims.0, dims.1, dims.2);
            select_workgroup_matmuls(&mut plan, &device, Some(TILE), policy);
            assert_eq!(
                plan.dispatches
                    .iter()
                    .any(|d| matches!(d.kernel, Kernel::CooperativeWorkgroup { .. })),
                expected
            );
        }
        let mut plan = matmul_plan(128, 256, 128);
        let matrix = plan
            .dispatches
            .iter_mut()
            .find(|d| d.mnk().is_some())
            .unwrap();
        matrix.requires_full_precision = true;
        select_workgroup_matmuls(&mut plan, &caps(), Some(TILE), CoopPolicy::AllowF16);
        assert!(
            !plan
                .dispatches
                .iter()
                .any(|d| matches!(d.kernel, Kernel::CooperativeWorkgroup { .. }))
        );
    }

    #[test]
    fn saved_workgroup_choice_is_reset_before_device_selection() {
        for bf16 in [false, true] {
            let mut plan = matmul_plan(128, 256, 128);
            let matrix = plan
                .dispatches
                .iter_mut()
                .find(|d| d.mnk().is_some())
                .unwrap();
            matrix.kernel = Kernel::CooperativeWorkgroup {
                shape: TILE,
                types: bf16.then_some(MatrixTypes::BF16),
                splits: 1,
            };
            matrix.workgroups = [2, 4, 1];
            let encoded = ron::to_string(&plan).unwrap();
            let mut decoded: ExecutionPlan = ron::from_str(&encoded).unwrap();
            reset_workgroup_matmuls(&mut decoded);
            let matrix = decoded
                .dispatches
                .iter()
                .find(|d| d.mnk().is_some())
                .unwrap();
            if bf16 {
                assert_eq!(
                    matrix.kernel,
                    Kernel::CooperativeTyped {
                        types: MatrixTypes::BF16,
                        splits: 1,
                        specialize: false,
                    }
                );
                assert_eq!(matrix.workgroups, [4, 8, 1]);
            } else {
                assert_eq!(matrix.kernel, Kernel::Default);
                assert_eq!(matrix.workgroups, [4, 2, 1]);
            }
        }
    }

    #[test]
    fn unfused_programs_keep_their_norms_after_workgroup_selection() {
        let mut g = Graph::new();
        let x = g.input("x", &[1024, 256]);
        let gamma = g.parameter("gamma", &[256]);
        let w = g.parameter("w", &[256, 256]);
        let h = g.rms_norm(x, gamma, 1e-5);
        let y = g.matmul(h, w);
        g.set_outputs(vec![y]);
        let mut device = caps();
        device.subgroup_size = 32;
        device.cooperative_matrix.f16_f32_shapes = vec![[16, 16, 16]];
        for fuse_dispatches in [true, false] {
            let mut plan = compile::compile_with(
                &g,
                &compile::CompileOptions {
                    fuse_dispatches,
                    ..Default::default()
                },
            );
            plan.finalize_for_target(&LowerTarget {
                coop_config: None,
                capabilities: &device,
                coop_policy: CoopPolicy::AllowF16,
                workgroup_matmul: Some(WorkgroupMatmulShape {
                    subgroup_rows: 2,
                    ..TILE
                }),
                serial_dispatch: false,
                debug: false,
                prepare_outputs: &[],
            });
            let workgroup = plan
                .dispatches
                .iter()
                .find(|d| matches!(d.kernel, Kernel::CooperativeWorkgroup { .. }))
                .expect("a workgroup product");
            assert_eq!(workgroup.matmul_prologue.is_some(), fuse_dispatches);
        }
    }

    #[test]
    fn finalize_for_target_preserves_logical_buffer_sizes_when_padding() {
        // 385x384 output requires cooperative tile padding on M (385 -> 416)
        // when lowered to F16 cooperative tiles, while its logical byte size
        // remains exact.
        let mut plan = matmul_plan(385, 384, 64);
        let out_buf = plan.output_buffers[0];
        let logical = plan.buffers[out_buf.0 as usize];
        assert_eq!(logical, 385 * 384 * 4);

        let coop = CoopConfig::square(16, true);
        let device = caps();
        plan.finalize_for_target(&LowerTarget {
            coop_config: Some(&coop),
            capabilities: &device,
            coop_policy: CoopPolicy::AllowF16,
            workgroup_matmul: None,
            serial_dispatch: false,
            debug: false,
            prepare_outputs: &[],
        });

        assert!(plan.buffers[out_buf.0 as usize] > logical);
        assert_eq!(plan.logical_buffer_bytes(out_buf), logical);
        assert!(!plan.groups.is_empty());
    }

    #[test]
    fn joint_fusion_selection_peels_unsupported_stage_to_keep_faster_kernel() {
        let mut g = Graph::new();
        let a = g.input("a", &[1024, 256]);
        let b = g.parameter("b", &[256, 1024]);
        let bias = g.parameter("bias", &[1024]);
        let mm = g.matmul(a, b);
        let biased = g.bias_add(mm, bias);
        let out = g.rope(biased, 10000.0, 64);
        g.set_outputs(vec![out]);

        let compiled = compile::compile(&g);
        assert_eq!(compiled.dispatches.len(), 1);
        assert_eq!(compiled.dispatches[0].unfused_epilogue.len(), 2);

        // 1. F16 16x16 coop widens to 32x64 for RoPE head_dim=64 -> keeps both fused on Cooperative.
        let mut f16_plan = compiled.clone();
        let f16 = CoopConfig::square(16, true);
        select_variants(&mut f16_plan, Some(&f16), false, false);
        f16_plan.validate().expect("f16 coop plan is valid");
        assert_eq!(f16_plan.dispatches.len(), 1);
        assert_eq!(f16_plan.dispatches[0].kernel, Kernel::Cooperative);
        assert!(
            f16_plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.neighbour.is_some())
        );

        // 2. Apple 8x8 F32 coop has 32x32 tiles (cannot fit head_dim=64): peels off ONLY RoPE,
        //    keeping BiasAdd fused on Cooperative instead of downgrading to scalar WideTile!
        let mut f32_plan = compiled.clone();
        let f32_8 = CoopConfig::square(8, false);
        select_variants(&mut f32_plan, Some(&f32_8), false, false);
        f32_plan.validate().expect("f32 8x8 coop plan is valid");
        assert_eq!(f32_plan.dispatches.len(), 2);
        assert_eq!(f32_plan.dispatches[0].kernel, Kernel::Cooperative);
        assert!(
            f32_plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.neighbour.is_none() && e.inputs.len() == 1)
        );
        assert_eq!(f32_plan.dispatches[1].shader, ShaderEntry::RoPE);

        // 3. Non-coop GPU prefers Register (Tier 2) over WideTile (Tier 3): peels off ONLY RoPE,
        //    keeping BiasAdd fused on RegisterMatmul!
        let mut reg_plan = compiled.clone();
        let bare = matmul::Target {
            cooperative: None,
            matrix_hardware: false,
            allow_raw_f16: false,
            prefer: None,
        };
        select_target_variants(&mut reg_plan, &bare, false, None);
        reg_plan
            .validate()
            .expect("non-coop register plan is valid");
        assert_eq!(reg_plan.dispatches.len(), 2);
        assert!(matches!(
            reg_plan.dispatches[0].kernel,
            Kernel::RegisterMatmul(_)
        ));
        assert!(
            reg_plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.neighbour.is_none() && e.inputs.len() == 1)
        );
        assert_eq!(reg_plan.dispatches[1].shader, ShaderEntry::RoPE);
    }

    #[test]
    fn joint_fusion_selection_preserves_long_k_split_k_with_epilogue_on_sum_rows() {
        let mut g = Graph::new();
        let a = g.input("a", &[64, 16_384]);
        let b = g.parameter("b", &[16_384, 576]);
        let bias = g.parameter("bias", &[576]);
        let mm = g.matmul(a, b);
        let biased = g.bias_add(mm, bias);
        let out = g.rope(biased, 10000.0, 64);
        g.set_outputs(vec![out]);

        let mut plan = compile::compile(&g);
        let scalar_target = matmul::Target {
            cooperative: None,
            matrix_hardware: true,
            allow_raw_f16: false,
            prefer: None,
        };
        select_target_variants(&mut plan, &scalar_target, false, None);
        plan.validate().expect("long-K split plan is valid");
        // The hard precision split keeps the whole epilogue: MatMul becomes
        // SplitMatmul + SumRows, and the SumRows adds the bias and rotates.
        assert_eq!(plan.dispatches.len(), 2);
        assert!(matches!(
            plan.dispatches[0].kernel,
            Kernel::SplitMatmul { .. }
        ));
        assert!(plan.dispatches[0].matmul_epilogue.is_none());
        assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumRows);
        assert!(
            plan.dispatches[1]
                .matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.neighbour.is_some() && e.inputs.len() == 1)
        );
    }

    #[test]
    fn pointwise_load_stage_fuses_where_it_runs_once() {
        let scalar_target = matmul::Target {
            cooperative: None,
            matrix_hardware: true,
            allow_raw_f16: false,
            prefer: None,
        };
        // SwiGLU gate into `m x 1536 x n`, optionally asked for by the graph.
        let lowered = |m: usize, n: usize, asked: bool| {
            let mut g = Graph::new();
            let x = g.input("x", &[m, 3072]);
            let w = g.parameter("w", &[1536, n]);
            let gate = g.swiglu_concat(x);
            let y = g.matmul(gate, w);
            g.set_outputs(vec![y]);
            g.nodes_mut()[y as usize]
                .contraction_fusion
                .fuse_pointwise_prologue = asked;
            let mut plan = compile::compile(&g);
            select_target_variants(&mut plan, &scalar_target, false, None);
            plan.validate().expect("lowered plan is valid");
            plan
        };
        let gates = |plan: &ExecutionPlan| {
            plan.dispatches
                .iter()
                .filter(|d| d.shader == ShaderEntry::SwiGLUConcat)
                .count()
        };
        let fused = |plan: &ExecutionPlan| {
            plan.dispatches
                .iter()
                .any(|d| d.matmul_prologue.as_ref().is_some_and(|p| p.dag.is_some()))
        };

        // 72 tiles of 128x64 occupy the device, and the gate would run nine
        // times per element: it stays a pass of its own.
        let occupied = lowered(1024, 576, false);
        assert_eq!(gates(&occupied), 1);
        assert!(!fused(&occupied));

        // The same product keeps the gate when the graph asks for it.
        let asked = lowered(1024, 576, true);
        assert_eq!(gates(&asked), 0);
        assert!(fused(&asked));

        // 18 tiles leave the device idle, but the gate would still run nine
        // times per element on each one's longer K walk: it stays apart.
        let idle = lowered(128, 576, false);
        assert_eq!(gates(&idle), 1);
        assert!(!fused(&idle));

        // So does the gate of a grid that splits K for want of workgroups.
        let split = lowered(128, 256, false);
        assert_eq!(gates(&split), 1);
        assert!(!fused(&split));
        assert!(
            split
                .dispatches
                .iter()
                .any(|d| matches!(d.kernel, Kernel::SplitMatmul { .. }))
        );

        // One 32-column tile reads each element once.
        let narrow = lowered(256, 32, false);
        assert_eq!(gates(&narrow), 0);
        assert!(fused(&narrow));
    }

    #[test]
    fn register_matmul_keeps_load_prologue_and_store_epilogue() {
        let mut g = Graph::new();
        let idx = g.input_u32("idx", &[512]);
        let table = g.parameter("table", &[128, 64]);
        let w = g.parameter("w", &[64, 512]);
        let bias = g.parameter("bias", &[512]);
        let emb = g.embedding(idx, table);
        let mm = g.matmul(emb, w);
        let biased = g.bias_add(mm, bias);
        let out = g.relu(biased);
        g.set_outputs(vec![out]);

        let mut plan = compile::compile(&g);
        let bare = matmul::Target {
            cooperative: None,
            matrix_hardware: false,
            allow_raw_f16: false,
            prefer: None,
        };
        select_target_variants(&mut plan, &bare, false, None);
        plan.validate()
            .expect("register prologue+epilogue plan is valid");
        assert_eq!(plan.dispatches.len(), 1);
        assert!(matches!(
            plan.dispatches[0].kernel,
            Kernel::RegisterMatmul(_)
        ));
        assert!(plan.dispatches[0].matmul_prologue.is_some());
        assert!(plan.dispatches[0].matmul_epilogue.is_some());
    }

    #[test]
    fn register_pops_pointwise_dag_prologue_and_preserves_post_fusion_precision() {
        // 1. SwiGLUConcat -> MatMul on a bare (non-coop) target pops its
        //    UnfusedPrologueStage so RegisterMatmul runs without per-column SiLU recomputation.
        let mut g = Graph::new();
        let x = g.input("x", &[128, 128]);
        let act = g.swiglu_concat(x);
        let w = g.parameter("w", &[64, 128]);
        let y = g.matmul(act, w);
        g.set_outputs(vec![y]);
        let mut plan = compile::compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert!(plan.dispatches[0].matmul_prologue.is_some());
        let bare = matmul::Target {
            cooperative: None,
            matrix_hardware: false,
            allow_raw_f16: false,
            prefer: None,
        };
        select_target_variants(&mut plan, &bare, false, None);
        plan.validate().expect("popped prologue plan is valid");
        assert_eq!(
            plan.dispatches.len(),
            2,
            "SwiGLUConcat should be materialized before RegisterMatmul"
        );
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::SwiGLUConcat);
        assert!(matches!(
            plan.dispatches[1].kernel,
            Kernel::RegisterMatmul(_)
        ));
        assert!(plan.dispatches[1].matmul_prologue.is_none());

        // 2. Post-fusion requires_full_precision survives when an unrelated epilogue stage is popped.
        let mut g2 = Graph::new();
        let x2 = g2.input("x", &[64, 64]);
        let w2 = g2.parameter("w", &[64, 64]);
        let h = g2.matmul(x2, w2);
        let r = g2.rope(h, 10000.0, 64);
        g2.set_outputs(vec![r]);
        let mut plan2 = compile::compile(&g2);
        assert_eq!(plan2.dispatches.len(), 1);
        plan2.dispatches[0].requires_full_precision = true;
        let coop16 = matmul::Target {
            cooperative: Some(crate::codegen::CoopConfig::square(16, true)),
            matrix_hardware: true,
            allow_raw_f16: true,
            prefer: None,
        };
        select_target_variants(&mut plan2, &coop16, false, None);
        plan2
            .validate()
            .expect("precision-preserving plan is valid");
        assert!(
            plan2.dispatches[0].requires_full_precision,
            "post-fusion requires_full_precision must not be dropped when RoPE is popped"
        );
    }
}
