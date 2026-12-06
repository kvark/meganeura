//! Structural invariant checker for [`ExecutionPlan`].
//!
//! Runs after fusion and lowering passes in tests and debug builds to turn
//! silent plan corruption (dangling reads of deleted dispatches, out-of-order
//! prepared stages, storage-binding overflow, or kernel `Code` silently
//! dropping an attachment) into an immediate failure.

use super::{
    BufferRef, Dispatch, ExecutionPlan, Kernel, MAX_EPILOGUE_INPUTS, MAX_PROLOGUE_INPUTS,
    MatMulEpilogue, MatMulPrologue, stages,
};
use crate::kernels::matmul::{self, Layout};
use std::collections::{BTreeMap, HashSet};

/// WebGPU's default per-stage storage-buffer binding limit (Vulkan's
/// guaranteed minimum is 4).
pub const MAX_STORAGE_BINDINGS: usize = 8;

/// Coarse kernel-family bucket for plan-level census reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelFamily {
    Cooperative,
    CooperativeWorkgroup,
    CooperativeTyped,
    CooperativeTiled,
    RegisterMatmul,
    RegisterConv,
    SplitMatmul,
    SmallTile,
    WideTile,
    ScalarMatmul,
    Gemv,
    Pointwise,
    Reduction,
    WinogradMatmul,
    WinogradTransform,
    SpecializedConv,
    BlockAttention,
    AttentionBackward,
    Default,
}

impl Dispatch {
    /// Total storage-buffer bindings this dispatch binds at runtime, matching
    /// `runtime::binding::bind_dispatch` and `runtime::layout_with_modifiers`.
    pub(crate) fn storage_binding_count(&self) -> usize {
        if self.horizontal_batch >= 2 {
            // 1 shared A + N weights + N outputs + shared prologue + per-slice
            // epilogue inputs + shared epilogue position buffers.
            let count = self.horizontal_batch as usize;
            let epi_slices = self.effective_horizontal_epilogue_slices() as usize;
            let pro = self
                .matmul_prologue
                .as_ref()
                .map_or(0, MatMulPrologue::storage_buffer_count);
            let (epi_inputs, epi_pos) = self.matmul_epilogue.as_ref().map_or((0, 0), |e| {
                (
                    e.inputs.len(),
                    usize::from(e.neighbour_pos_buf().is_some())
                        + usize::from(e.scatter_pos_buf().is_some()),
                )
            });
            return 1 + 2 * count + pro + epi_slices * epi_inputs + epi_pos;
        }
        if self.pointwise().is_some() || self.reduction().is_some() {
            return self.input_buffers.len() + 1;
        }
        let base = crate::runtime::shader_data_layout(&self.shader)
            .bindings
            .iter()
            .filter(|binding| matches!(binding.1, blade_graphics::ShaderBinding::Buffer))
            .count();
        let rms = usize::from(self.gemv_rmsnorm.is_some());
        let pro = self
            .matmul_prologue
            .as_ref()
            .map_or(0, MatMulPrologue::storage_buffer_count);
        let epi = self
            .matmul_epilogue
            .as_ref()
            .map_or(0, MatMulEpilogue::storage_buffer_count);
        base + rms + pro + epi
    }

    /// Coarse kernel-family bucket for plan-level census reporting.
    pub fn kernel_family(&self) -> KernelFamily {
        match self.kernel {
            Kernel::Cooperative => KernelFamily::Cooperative,
            Kernel::CooperativeWorkgroup { .. } => KernelFamily::CooperativeWorkgroup,
            Kernel::CooperativeTyped { .. } => KernelFamily::CooperativeTyped,
            Kernel::CooperativeTiled { .. } => KernelFamily::CooperativeTiled,
            Kernel::RegisterMatmul(_) => KernelFamily::RegisterMatmul,
            Kernel::RegisterConv(_) => KernelFamily::RegisterConv,
            Kernel::SplitMatmul { .. } => KernelFamily::SplitMatmul,
            Kernel::SmallTile => KernelFamily::SmallTile,
            Kernel::ScalarMatmul(shape) if shape == matmul::WIDE_TILE => KernelFamily::WideTile,
            Kernel::ScalarMatmul(_) => KernelFamily::ScalarMatmul,
            Kernel::Gemv { .. } => KernelFamily::Gemv,
            Kernel::Pointwise(_) => KernelFamily::Pointwise,
            Kernel::Reduction(_) => KernelFamily::Reduction,
            Kernel::WinogradMatmul { .. } => KernelFamily::WinogradMatmul,
            Kernel::WinogradTransform(_) => KernelFamily::WinogradTransform,
            Kernel::SpecializedConv { .. } => KernelFamily::SpecializedConv,
            Kernel::BlockAttention => KernelFamily::BlockAttention,
            Kernel::AttentionBackward { .. } => KernelFamily::AttentionBackward,
            Kernel::Default => KernelFamily::Default,
        }
    }
}

impl ExecutionPlan {
    /// Count dispatches by kernel family for benchmark / non-coop regression
    /// census checks.
    pub fn kernel_census(&self) -> BTreeMap<KernelFamily, usize> {
        let mut counts = BTreeMap::new();
        for d in &self.dispatches {
            *counts.entry(d.kernel_family()).or_insert(0) += 1;
        }
        counts
    }

    /// Validate structural invariants of this execution plan:
    ///
    /// 1. Every referenced [`BufferRef`] is within `self.buffers`.
    /// 2. Every buffer read by a dispatch (including prologue, epilogue,
    ///    gather/scatter, and RmsNorm attachments via [`Dispatch::read_buffers`])
    ///    is either a pre-step leaf buffer or written by an earlier dispatch,
    ///    and every plan output is produced.
    /// 3. Barrier groups (when populated) partition `self.dispatches` without
    ///    same-group RAW or WAR hazards.
    /// 4. Every dispatch binds at most [`MAX_STORAGE_BINDINGS`] (8) storage
    ///    buffers and stays within pointwise/prologue/epilogue arity limits.
    /// 5. Every kernel and dense-matmul [`matmul::Code`] faithfully carries
    ///    every attached prologue, epilogue, pairwise stage, scatter, and
    ///    folded RmsNorm without silent drops.
    pub fn validate(&self) -> Result<(), String> {
        let n_bufs = self.buffers.len();
        let check_ref = |b: BufferRef, what: &str| -> Result<(), String> {
            if (b.0 as usize) < n_bufs {
                Ok(())
            } else {
                Err(format!(
                    "{what}: buffer {} out of bounds (plan has {n_bufs} buffers)",
                    b.0
                ))
            }
        };

        let mut available: HashSet<BufferRef> = HashSet::new();
        for &(ref name, b) in &self.param_buffers {
            check_ref(b, &format!("param '{name}'"))?;
            available.insert(b);
        }
        for &(ref name, b) in &self.input_buffers {
            check_ref(b, &format!("input '{name}'"))?;
            available.insert(b);
        }
        for &(b, _) in &self.constant_buffers {
            check_ref(b, "constant buffer")?;
            available.insert(b);
        }
        for &(b, _) in &self.uniform_constants {
            check_ref(b, "uniform constant buffer")?;
            available.insert(b);
        }
        for &(b, _, _) in &self.derived_params {
            check_ref(b, "derived param buffer")?;
            available.insert(b);
        }
        for &b in self.weight_buffers.keys() {
            check_ref(b, "weight buffer")?;
            available.insert(b);
        }
        for &(p, g) in &self.param_grad_pairs {
            check_ref(p, "param_grad_pairs param")?;
            check_ref(g, "param_grad_pairs grad")?;
        }
        for &(_, b) in &self.lse_buffers {
            check_ref(b, "lse buffer")?;
        }

        for (i, d) in self.dispatches.iter().enumerate() {
            for b in d.read_buffers() {
                check_ref(b, &format!("dispatch {i} ({:?}) read", d.shader))?;
                if !available.contains(&b) {
                    return Err(format!(
                        "dispatch {i} ({:?}, kernel {:?}) reads buffer {} before any producer writes it",
                        d.shader, d.kernel, b.0
                    ));
                }
            }
            for w in d.write_buffers() {
                check_ref(w, &format!("dispatch {i} ({:?}) write", d.shader))?;
            }
            for w in d.write_buffers() {
                available.insert(w);
            }

            validate_bindings(i, d)?;
            validate_attachments(i, d)?;
        }

        for (idx, &out) in self.output_buffers.iter().enumerate() {
            check_ref(out, &format!("output[{idx}]"))?;
            if !available.contains(&out) {
                return Err(format!(
                    "output[{idx}] (buffer {}) is never produced",
                    out.0
                ));
            }
        }
        if let Some(loss) = self.loss_buffer {
            check_ref(loss, "loss_buffer")?;
            if !available.contains(&loss) {
                return Err(format!("loss_buffer (buffer {}) is never produced", loss.0));
            }
        }
        // An optimizer reads each gradient after the step.
        for &(param, grad) in &self.param_grad_pairs {
            if !available.contains(&grad) {
                return Err(format!(
                    "gradient of param buffer {} (buffer {}) is never produced",
                    param.0, grad.0
                ));
            }
        }

        if !self.groups.is_empty() {
            validate_groups(&self.dispatches, &self.groups)?;
        }

        Ok(())
    }

    /// Validate a plan with prepared-stage partitioning: in addition to
    /// [`Self::validate`], every prefix dispatch must depend only on leaf
    /// buffers (with any graph inputs listed in `prep.inputs`) or earlier
    /// prefix dispatches, and every buffer in `prep.ready` must be available
    /// after the prefix.
    #[cfg_attr(not(any(test, debug_assertions)), allow(dead_code))]
    pub(crate) fn validate_prepared(&self, prep: &stages::Preparation) -> Result<(), String> {
        self.validate()?;
        if prep.groups > self.groups.len() {
            return Err(format!(
                "prepared prefix groups ({}) exceeds total groups ({})",
                prep.groups,
                self.groups.len()
            ));
        }
        let prefix_end = if prep.groups == 0 {
            0
        } else {
            self.groups[prep.groups - 1].end
        };
        let graph_inputs: HashSet<BufferRef> =
            self.input_buffers.iter().map(|entry| entry.1).collect();

        let mut available: HashSet<BufferRef> = HashSet::new();
        for &(_, b) in &self.param_buffers {
            available.insert(b);
        }
        for &b in &prep.inputs {
            available.insert(b);
        }
        for &(b, _) in &self.constant_buffers {
            available.insert(b);
        }
        for &(b, _) in &self.uniform_constants {
            available.insert(b);
        }
        for &(b, _, _) in &self.derived_params {
            available.insert(b);
        }
        for &b in self.weight_buffers.keys() {
            available.insert(b);
        }

        for (i, d) in self.dispatches[..prefix_end].iter().enumerate() {
            for b in d.read_buffers() {
                if !available.contains(&b) {
                    if graph_inputs.contains(&b) && !prep.inputs.contains(&b) {
                        return Err(format!(
                            "prepared prefix dispatch {i} ({:?}) reads late input buffer {}",
                            d.shader, b.0
                        ));
                    }
                    return Err(format!(
                        "prepared prefix dispatch {i} ({:?}) reads buffer {} not available in prefix",
                        d.shader, b.0
                    ));
                }
            }
            for w in d.write_buffers() {
                available.insert(w);
            }
        }
        for &b in &prep.ready {
            if !available.contains(&b) {
                return Err(format!(
                    "prepared ready buffer {} is not produced by the prefix",
                    b.0
                ));
            }
        }
        Ok(())
    }

    /// Run [`Self::validate`] in tests and debug builds, panicking with the
    /// pass name on failure.
    #[inline]
    pub(crate) fn debug_validate(&self, pass: &str) {
        #[cfg(any(test, debug_assertions))]
        if let Err(err) = self.validate() {
            panic!("ExecutionPlan::validate failed after {pass}: {err}");
        }
        #[cfg(not(any(test, debug_assertions)))]
        let _ = pass;
    }

    /// Run [`Self::validate_prepared`] in tests and debug builds, panicking
    /// with the pass name on failure.
    #[inline]
    pub(crate) fn debug_validate_prepared(&self, prep: &stages::Preparation, pass: &str) {
        #[cfg(any(test, debug_assertions))]
        if let Err(err) = self.validate_prepared(prep) {
            panic!("ExecutionPlan::validate_prepared failed after {pass}: {err}");
        }
        #[cfg(not(any(test, debug_assertions)))]
        let _ = (prep, pass);
    }
}

fn validate_groups(
    dispatches: &[Dispatch],
    groups: &[std::ops::Range<usize>],
) -> Result<(), String> {
    let mut cursor = 0usize;
    for (gi, range) in groups.iter().enumerate() {
        if range.start != cursor || range.end < range.start || range.end > dispatches.len() {
            return Err(format!(
                "group {gi} range {range:?} does not contiguously partition 0..{} (expected start {cursor})",
                dispatches.len()
            ));
        }
        let mut written = HashSet::<BufferRef>::new();
        let mut read = HashSet::<BufferRef>::new();
        for i in range.clone() {
            let d = &dispatches[i];
            for b in d.read_buffers() {
                if written.contains(&b) {
                    return Err(format!(
                        "group {gi}: RAW hazard — dispatch {i} ({:?}) reads buffer {} written earlier in same group",
                        d.shader, b.0
                    ));
                }
            }
            for w in d.write_buffers() {
                if written.contains(&w) {
                    return Err(format!(
                        "group {gi}: WAW hazard — dispatch {i} ({:?}) writes buffer {} written earlier in same group",
                        d.shader, w.0
                    ));
                }
                if read.contains(&w) {
                    return Err(format!(
                        "group {gi}: WAR hazard — dispatch {i} ({:?}) writes buffer {} read earlier in same group",
                        d.shader, w.0
                    ));
                }
            }
            written.extend(d.write_buffers());
            read.extend(d.read_buffers());
        }
        cursor = range.end;
    }
    if cursor != dispatches.len() {
        return Err(format!(
            "groups cover 0..{cursor}, expected 0..{}",
            dispatches.len()
        ));
    }
    Ok(())
}

fn validate_bindings(index: usize, d: &Dispatch) -> Result<(), String> {
    if d.pointwise().is_some()
        && d.input_buffers.len() > crate::schedule::MAX_POINTWISE_INPUTS as usize
    {
        return Err(format!(
            "dispatch {index} (pointwise) has {} inputs (max {})",
            d.input_buffers.len(),
            crate::schedule::MAX_POINTWISE_INPUTS
        ));
    }
    if let Some(ref pro) = d.matmul_prologue
        && pro.inputs.len() > MAX_PROLOGUE_INPUTS
    {
        return Err(format!(
            "dispatch {index} ({:?}) has {} load-slot inputs (max {MAX_PROLOGUE_INPUTS})",
            d.shader,
            pro.inputs.len()
        ));
    }
    if let Some(ref epi) = d.matmul_epilogue
        && epi.inputs.len() > MAX_EPILOGUE_INPUTS
    {
        return Err(format!(
            "dispatch {index} ({:?}) has {} epilogue inputs (max {MAX_EPILOGUE_INPUTS})",
            d.shader,
            epi.inputs.len()
        ));
    }
    let count = d.storage_binding_count();
    if count > MAX_STORAGE_BINDINGS {
        return Err(format!(
            "dispatch {index} ({:?}, kernel {:?}) requires {count} storage bindings (max {MAX_STORAGE_BINDINGS})",
            d.shader, d.kernel
        ));
    }
    Ok(())
}

fn validate_slot_index_maps(index: usize, d: &Dispatch) -> Result<(), String> {
    use super::Coord;
    const MATMUL_LOAD_COORDS: &[Coord] = &[
        Coord::Batch,
        Coord::Row,
        Coord::K,
        Coord::Flat,
        Coord::BatchRow,
    ];
    const WINOGRAD_LOAD_COORDS: &[Coord] = &[
        Coord::Batch,
        Coord::Row,
        Coord::K,
        Coord::Flat,
        Coord::BatchRow,
        Coord::InH,
        Coord::InW,
    ];
    const STORE_INPUT_COORDS: &[Coord] = &[
        Coord::Batch,
        Coord::Row,
        Coord::Col,
        Coord::Flat,
        Coord::ScatteredFlat,
        Coord::BatchRow,
        Coord::PlaneBase,
    ];
    const STORE_SCATTER_COORDS: &[Coord] = &[
        Coord::Batch,
        Coord::Row,
        Coord::Col,
        Coord::Flat,
        Coord::BatchRow,
        Coord::PlaneBase,
    ];

    if let Some(ref pro) = d.matmul_prologue {
        let allowed = if d.shader == super::ShaderEntry::WinogradInputTransform {
            WINOGRAD_LOAD_COORDS
        } else {
            MATMUL_LOAD_COORDS
        };
        for (i, inp) in pro.inputs.iter().enumerate() {
            inp.map
                .validate_coords(allowed)
                .map_err(|e| format!("dispatch {index} prologue input {i}: {e}"))?;
        }
        if let Some(ref g) = pro.gather {
            g.map
                .validate_coords(allowed)
                .map_err(|e| format!("dispatch {index} prologue gather: {e}"))?;
        }
    }
    if let Some(ref epi) = d.matmul_epilogue {
        for (i, inp) in epi.inputs.iter().enumerate() {
            inp.map
                .validate_coords(STORE_INPUT_COORDS)
                .map_err(|e| format!("dispatch {index} epilogue input {i}: {e}"))?;
        }
        if let Some(ref scatter) = epi.scatter {
            scatter
                .validate_coords(STORE_SCATTER_COORDS)
                .map_err(|e| format!("dispatch {index} epilogue scatter: {e}"))?;
        }
    }
    Ok(())
}

fn validate_attachments(index: usize, d: &Dispatch) -> Result<(), String> {
    validate_slot_index_maps(index, d)?;
    let has_pro = d.matmul_prologue.is_some();
    let has_epi = d.matmul_epilogue.is_some();
    let has_rms = d.gemv_rmsnorm.is_some();

    if d.horizontal_batch >= 2 {
        if has_rms {
            return Err(format!(
                "dispatch {index} ({:?}): horizontal batch cannot carry gemv_rmsnorm",
                d.shader
            ));
        }
        if d.matmul_epilogue
            .as_ref()
            .is_some_and(|e| e.paired.is_some())
            || d.writes_cache_row()
        {
            return Err(format!(
                "dispatch {index} ({:?}): horizontal batch does not support paired or cache-row store epilogue",
                d.shader
            ));
        }
        let epi_slices = d.effective_horizontal_epilogue_slices();
        if d.matmul_epilogue.is_none() && d.horizontal_epilogue_slices != 0 {
            return Err(format!(
                "dispatch {index} ({:?}): horizontal_epilogue_slices {} set without matmul_epilogue",
                d.shader, d.horizontal_epilogue_slices
            ));
        }
        if epi_slices > d.horizontal_batch {
            return Err(format!(
                "dispatch {index} ({:?}): horizontal_epilogue_slices {epi_slices} exceeds horizontal_batch {}",
                d.shader, d.horizontal_batch
            ));
        }
        let expected_extra = d
            .matmul_epilogue
            .as_ref()
            .map_or(0, |e| (epi_slices as usize - 1) * e.inputs.len());
        if d.horizontal_epilogue_inputs.len() != expected_extra {
            return Err(format!(
                "dispatch {index} ({:?}): horizontal_epilogue_inputs len {} != expected {expected_extra}",
                d.shader,
                d.horizontal_epilogue_inputs.len()
            ));
        }
        let implementation = match d.kernel {
            Kernel::Default => matmul::CodeImpl::DefaultScalar,
            Kernel::SmallTile => matmul::CodeImpl::SmallScalar,
            Kernel::Cooperative => matmul::CodeImpl::Cooperative,
            _ => {
                return Err(format!(
                    "dispatch {index} ({:?}): unsupported kernel {:?} for horizontal batch",
                    d.shader, d.kernel
                ));
            }
        };
        // Each slice runs the kernel's own slots.
        let layout = Layout::from_entry(&d.shader).ok_or_else(|| {
            format!(
                "dispatch {index} ({:?}): horizontal batch of a non-product",
                d.shader
            )
        })?;
        let (caps, tile) = implementation.capabilities(layout);
        return caps
            .check(&super::AttachmentSummary::of(d), tile)
            .map_err(|reason| format!("dispatch {index} ({:?}): {reason}", d.shader));
    }

    // 1. Dense matmuls: validate kernel capabilities and verify matmul::Code
    //    carries every attachment without silent drops.
    if Layout::from_entry(&d.shader).is_some() {
        if has_rms {
            return Err(format!(
                "dispatch {index} ({:?}): gemv_rmsnorm is only valid on GEMV dispatches",
                d.shader
            ));
        }
        let code = matmul::Code::from_dispatch(d, &Default::default()).ok_or_else(|| {
            format!(
                "dispatch {index} ({:?}, kernel {:?}): matmul::Code::from_dispatch returned None",
                d.shader, d.kernel
            )
        })?;
        if code.epilogue.is_some() != has_epi {
            return Err(format!(
                "dispatch {index} ({:?}, kernel {:?}): matmul::Code dropped matmul_epilogue",
                d.shader, d.kernel
            ));
        }
        if code.prologue.is_some() != has_pro {
            return Err(format!(
                "dispatch {index} ({:?}, kernel {:?}): matmul::Code dropped matmul_prologue",
                d.shader, d.kernel
            ));
        }
        matmul::validate_code(&code).map_err(|err| format!("dispatch {index}: {err}"))?;
        return Ok(());
    }

    // 2. GEMV entries: verify gemv::Code carries every attachment and rejects
    //    incompatible combinations (including int-dot + RoPE).
    if let Some(code) = crate::kernels::gemv::Code::from_dispatch(d) {
        if code.prologue.is_some() != has_pro
            || code.epilogue.is_some() != has_epi
            || code.rmsnorm != has_rms
        {
            return Err(format!(
                "dispatch {index} ({:?}): gemv::Code dropped an attachment",
                d.shader
            ));
        }
        crate::kernels::gemv::validate_code(&code)
            .map_err(|err| format!("dispatch {index}: {err}"))?;
        return Ok(());
    }

    // 3. Implicit-GEMM convolutions: verify conv::Code carries every attachment
    //    and rejects unsupported grad-weight / typed / BF16 epilogues.
    if let Some(code) = crate::kernels::conv::Code::from_dispatch(d) {
        crate::kernels::conv::validate_dispatch(d, &code)
            .map_err(|err| format!("dispatch {index}: {err}"))?;
        return Ok(());
    }

    // 4. Winograd transforms and batched products: verify winograd::Code carries
    //    every attachment and rejects unsupported combinations.
    if let Some(code) = crate::kernels::winograd::Code::from_dispatch(d) {
        crate::kernels::winograd::validate_dispatch(d, &code)
            .map_err(|err| format!("dispatch {index}: {err}"))?;
        return Ok(());
    }

    // 5. Split-K SumRows partial reduction: admits store epilogue + scatter
    //    (no load prologue, no gemv_rmsnorm).
    if d.shader == super::ShaderEntry::SumRows && has_epi {
        if has_pro || has_rms {
            return Err(format!(
                "dispatch {index} (SumRows): does not support prologue or gemv_rmsnorm attachments"
            ));
        }
        let epi = d.matmul_epilogue.as_ref().expect("has_epi");
        // The partials cover whole [m, n] images: one for a product, one per
        // batch image for a convolution.
        let valid_dims = d.params.len() == 4
            && d.params[1] > 0
            && d.params[2]
                .checked_mul(d.params[3])
                .is_some_and(|image| image > 0 && d.params[1].is_multiple_of(image));
        if !valid_dims {
            return Err(format!(
                "dispatch {index} (SumRows): epilogue requires params = [splits, images*m*n, m, n], got {:?}",
                d.params
            ));
        }
        if !super::split_k::epilogue_fits_sum_rows(Some(epi), d.params[3]) {
            return Err(format!(
                "dispatch {index} (SumRows): store epilogue exceeds the binding budget, or its neighbour stage does not pair whole column groups of n = {}",
                d.params[3]
            ));
        }
        return Ok(());
    }

    // 6. All other shaders carry no contraction fusion attachments.
    if has_pro || has_epi || has_rms {
        return Err(format!(
            "dispatch {index} ({:?}, kernel {:?}): unsupported contraction attachment (prologue={has_pro}, epilogue={has_epi}, rmsnorm={has_rms})",
            d.shader, d.kernel
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Graph;
    use crate::codegen::{CooperativeMatmulShape, MatrixTypes, ScalarMatmulShape};
    use crate::compile::{
        GemvRmsNorm, IndexMap, LoadGather, LoadSlot, NeighbourStage, RoPEPosition, ShaderEntry,
        SlotInput, StoreSlot, WeightFormat, compile, schedule_dispatches, stages,
    };
    use crate::schedule::{PointwiseDAG, Pw};

    fn simple_matmul_plan() -> ExecutionPlan {
        let mut g = Graph::new();
        let x = g.input("x", &[32, 32]);
        let w = g.parameter("w", &[32, 32]);
        let y = g.matmul(x, w);
        g.set_outputs(vec![y]);
        compile(&g)
    }

    fn identity_epilogue() -> MatMulEpilogue {
        StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::Relu(0)],
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: None,
            scatter: None,
            paired: None,
        }
    }

    #[test]
    fn rejects_a_gradient_no_dispatch_produces() {
        let mut g = Graph::new();
        let a = g.parameter("a", &[16]);
        let b = g.parameter("b", &[16]);
        let y = g.mul(a, b);
        let loss = g.mean_all(y);
        g.set_outputs(vec![loss]);
        let mut plan = compile(&crate::autodiff::differentiate(&g));
        plan.validate().expect("compiled plan is valid");
        let grad = plan.param_grad_pairs[0].1;
        let unused = BufferRef(plan.buffers.len() as u32);
        plan.buffers.push(plan.buffers[grad.0 as usize]);
        plan.param_grad_pairs[0].1 = unused;
        let err = plan.validate().unwrap_err();
        assert!(err.contains("never produced"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_out_of_bounds_buffer_ref() {
        let mut plan = simple_matmul_plan();
        plan.validate().expect("baseline plan is valid");
        let oob = BufferRef(plan.buffers.len() as u32 + 5);
        plan.dispatches[0].input_buffers[0] = oob;
        let err = plan.validate().unwrap_err();
        assert!(err.contains("out of bounds"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_dangling_read_of_deleted_dispatch() {
        // Reproduces the #405 bug: an RmsNorm dispatch is removed while a later
        // dispatch's epilogue still reads its output buffer.
        let mut g = Graph::new();
        let x = g.input("x", &[1, 64]);
        let wn = g.parameter("wn", &[64]);
        let w = g.parameter("w", &[64, 64]);
        let normed = g.rms_norm(x, wn, 1e-5);
        let proj = g.matmul(normed, w);
        let y = g.mul(proj, normed);
        g.set_outputs(vec![y]);
        let mut plan = compile(&g);
        plan.validate().expect("compiled plan is valid");
        let norm_idx = plan
            .dispatches
            .iter()
            .position(|d| d.output_buffer != plan.output_buffers[0])
            .expect("norm dispatch");
        // Corrupt the plan by deleting the norm dispatch while keeping the
        // epilogue's read of its output buffer.
        let norm_out = plan.dispatches[norm_idx].output_buffer;
        plan.dispatches.remove(norm_idx);
        let err = plan.validate().unwrap_err();
        assert!(
            err.contains(&format!("reads buffer {}", norm_out.0)),
            "expected dangling-read error for buffer {}, got: {err}",
            norm_out.0
        );
    }

    #[test]
    fn rejects_out_of_order_epilogue_read_and_unproduced_output() {
        // Reproduces #401: fused matmul scheduled before its epilogue input producer.
        let mut g = Graph::new();
        let x1 = g.input("x1", &[32, 32]);
        let w1 = g.parameter("w1", &[32, 32]);
        let x2 = g.input("x2", &[32, 32]);
        let w2 = g.parameter("w2", &[32, 32]);
        let mm1 = g.matmul(x1, w1);
        let mm2 = g.matmul(x2, w2);
        let y = g.add(mm1, mm2);
        g.set_outputs(vec![y]);
        let mut plan = compile(&g);
        plan.validate().expect("valid plan");
        assert_eq!(plan.dispatches.len(), 2);
        plan.dispatches.swap(0, 1);
        let err = plan.validate().unwrap_err();
        assert!(
            err.contains("before any producer writes it"),
            "expected RAW error, got: {err}"
        );

        // Restoring order and deleting the final producer must fail on output check.
        plan.dispatches.swap(0, 1);
        plan.dispatches.pop();
        let err = plan.validate().unwrap_err();
        assert!(err.contains("never produced"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_same_group_raw_war_and_waw_hazards() {
        let mut g = Graph::new();
        let x = g.input("x", &[32, 32]);
        let w1 = g.parameter("w1", &[32, 32]);
        let w2 = g.parameter("w2", &[32, 32]);
        let y1 = g.matmul(x, w1);
        let y2 = g.matmul(y1, w2);
        g.set_outputs(vec![y2]);
        let mut plan = compile(&g);
        schedule_dispatches(&mut plan, false, false);
        plan.validate().expect("properly grouped plan is valid");
        // Merge both dependent dispatches into one barrier group -> RAW hazard.
        let len = plan.dispatches.len();
        plan.groups.clear();
        plan.groups.push(0..len);
        let err = plan.validate().unwrap_err();
        assert!(err.contains("RAW hazard"), "unexpected error: {err}");

        // Two independent dispatches writing the same buffer in one barrier
        // group -> WAW hazard (and schedule_dispatches must split them).
        let mut g_waw = Graph::new();
        let a = g_waw.input("a", &[16]);
        let b = g_waw.input("b", &[16]);
        let r = g_waw.relu(a);
        let s = g_waw.silu(b);
        g_waw.set_outputs(vec![r, s]);
        let mut waw_plan = compile(&g_waw);
        assert_eq!(waw_plan.dispatches.len(), 2);
        let shared = waw_plan.dispatches[0].output_buffer;
        waw_plan.dispatches[1].output_buffer = shared;
        waw_plan.output_buffers = vec![shared];
        schedule_dispatches(&mut waw_plan, false, false);
        assert_eq!(
            waw_plan.groups.len(),
            2,
            "compute_groups must split WAW writers into separate barrier groups"
        );
        waw_plan.validate().expect("split WAW groups are valid");
        waw_plan.groups.clear();
        waw_plan.groups.push(0..2);
        let err = waw_plan.validate().unwrap_err();
        assert!(err.contains("WAW hazard"), "unexpected error: {err}");

        // Dispatch 0 reads buffer `shared`, dispatch 1 overwrites `shared` in
        // the same group -> WAR hazard.
        let mut war_plan = simple_matmul_plan();
        let read_buf = war_plan.dispatches[0].input_buffers[0];
        let mut writer = war_plan.dispatches[0].clone();
        writer.output_buffer = read_buf;
        war_plan.dispatches.push(writer);
        war_plan.groups.clear();
        war_plan.groups.push(0..2);
        let err = war_plan.validate().unwrap_err();
        assert!(err.contains("WAR hazard"), "unexpected error: {err}");
    }

    #[test]
    fn lowering_after_scheduling_clears_stale_groups() {
        let mut g = Graph::new();
        let x = g.input("x", &[1, 64]);
        let wn = g.parameter("wn", &[64]);
        let w = g.parameter("w", &[64, 64]);
        let normed = g.rms_norm(x, wn, 1e-5);
        let y = g.matmul(normed, w);
        g.set_outputs(vec![y]);
        let mut plan = compile(&g);
        schedule_dispatches(&mut plan, false, false);
        assert!(!plan.groups.is_empty());
        // Lowering may fuse the RmsNorm into GEMV and shrink `dispatches`; it
        // must clear stale barrier groups rather than panicking in validation.
        crate::compile::lower::select_variants(&mut plan, None, true, false);
        assert!(plan.groups.is_empty());
        plan.validate().expect("re-lowered plan is valid");
    }

    #[test]
    fn rejects_prepared_prefix_reading_late_input() {
        let mut g = Graph::new();
        let x = g.input("x", &[32, 32]);
        let late = g.input("late", &[32, 32]);
        let w = g.parameter("w", &[32, 32]);
        let y = g.matmul(x, w);
        let z = g.add(y, late);
        g.set_outputs(vec![y, z]);
        let mut plan = compile(&g);
        let mut prep = stages::schedule(&mut plan, &[0], false, true);
        plan.validate_prepared(&prep)
            .expect("valid prepared stages");
        // Drop the early input from `prep.inputs`: prefix now reads an
        // undeclared (late) input.
        prep.inputs.clear();
        let err = plan.validate_prepared(&prep).unwrap_err();
        assert!(err.contains("late input"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_storage_binding_overflow() {
        let mut plan = simple_matmul_plan();
        let extra = plan.input_buffers[0].1;
        // Plain MatMul already has 3 base storage bindings (A, B, C).
        // Adding 4 prologue factors + 2 epilogue inputs = 9 > 8 bindings.
        plan.dispatches[0].matmul_prologue = Some(LoadSlot {
            inputs: vec![
                SlotInput {
                    buf: extra,
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: extra,
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: extra,
                    map: IndexMap::per_k_col(),
                },
                SlotInput {
                    buf: extra,
                    map: IndexMap::per_k_col(),
                },
            ],
            dag: None,
            gather: None,
        });
        plan.dispatches[0].matmul_epilogue = Some(StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 3,
                ops: vec![Pw::Add(0, 1), Pw::Add(3, 2)],
                output: 4,
            },
            inputs: vec![
                SlotInput {
                    buf: extra,
                    map: IndexMap::per_col(),
                },
                SlotInput {
                    buf: extra,
                    map: IndexMap::per_col(),
                },
            ],
            neighbour: None,
            scatter: None,
            paired: None,
        });
        let err = plan.validate().unwrap_err();
        assert!(
            err.contains("storage bindings"),
            "expected storage-binding overflow, got: {err}"
        );
    }

    #[test]
    fn rejects_silent_code_and_kernel_attachment_drops() {
        let base = simple_matmul_plan();
        let extra = base.input_buffers[0].1;

        // 1. CooperativeTyped with epilogue.
        let mut p = base.clone();
        p.dispatches[0].kernel = Kernel::CooperativeTyped {
            types: MatrixTypes::F32_AS_F16,
            splits: 1,
            specialize: false,
        };
        p.dispatches[0].matmul_epilogue = Some(identity_epilogue());
        assert!(p.validate().unwrap_err().contains("CooperativeTyped"));

        // 2. CooperativeTyped with prologue.
        let mut p = base.clone();
        p.dispatches[0].kernel = Kernel::CooperativeTyped {
            types: MatrixTypes::F32_AS_F16,
            splits: 1,
            specialize: false,
        };
        p.dispatches[0].matmul_prologue = Some(LoadSlot {
            inputs: vec![SlotInput {
                buf: extra,
                map: IndexMap::per_row(),
            }],
            dag: None,
            gather: None,
        });
        assert!(p.validate().unwrap_err().contains("CooperativeTyped"));

        // 3. CooperativeTiled with epilogue.
        let mut p = base.clone();
        p.dispatches[0].kernel = Kernel::CooperativeTiled {
            shape: CooperativeMatmulShape {
                columns: 64,
                k_stage: 16,
                prefetch: false,
            },
            splits: 1,
        };
        p.dispatches[0].matmul_epilogue = Some(identity_epilogue());
        assert!(p.validate().unwrap_err().contains("CooperativeTiled"));

        // 4. SplitMatmul with epilogue.
        let mut p = base.clone();
        p.dispatches[0].kernel = Kernel::SplitMatmul {
            shape: ScalarMatmulShape {
                tile_size: 64,
                tile_n: 64,
                k_stage: 16,
                interleave_columns: false,
                unroll_k: false,
                vector_fragments: false,
            },
            splits: 2,
        };
        p.dispatches[0].matmul_epilogue = Some(identity_epilogue());
        assert!(p.validate().unwrap_err().contains("SplitScalar"));

        // 5. RegisterMatmul accepts a load prologue, but rejects a neighbour stage.
        let mut p = base.clone();
        p.dispatches[0].kernel = Kernel::RegisterMatmul(matmul::RegisterTile {
            rows: 4,
            threads: 64,
        });
        p.dispatches[0].matmul_prologue = Some(LoadSlot {
            inputs: vec![SlotInput {
                buf: extra,
                map: IndexMap::per_row(),
            }],
            dag: None,
            gather: None,
        });
        p.validate()
            .expect("RegisterMatmul accepts a load prologue");
        p.dispatches[0].matmul_epilogue = Some(StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: Vec::new(),
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 32,
                theta_bits: 10000.0f32.to_bits(),
                position: RoPEPosition::Static { pos_offset: 0 },
                inverse: false,
            }),
            scatter: None,
            paired: None,
        });
        assert!(p.validate().unwrap_err().contains("Register"));

        // 6. Narrow pinned ScalarMatmul(tile_n=32) with head_dim=64 RoPE (#407 bug).
        let mut p = base.clone();
        p.dispatches[0].kernel = Kernel::ScalarMatmul(ScalarMatmulShape {
            tile_size: 32,
            tile_n: 32,
            k_stage: 16,
            interleave_columns: false,
            unroll_k: false,
            vector_fragments: false,
        });
        p.dispatches[0].matmul_epilogue = Some(StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: Vec::new(),
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 64,
                theta_bits: 10000.0f32.to_bits(),
                position: RoPEPosition::Static { pos_offset: 0 },
                inverse: false,
            }),
            scatter: None,
            paired: None,
        });
        assert!(p.validate().unwrap_err().contains("footprint"));

        // 7. GEMV combining pairwise RoPE with matmul_prologue (#407 gated-RoPE bug).
        let mut p = base.clone();
        p.dispatches[0].shader = ShaderEntry::MatMulGemv;
        p.dispatches[0].matmul_prologue = Some(LoadSlot {
            inputs: Vec::new(),
            dag: None,
            gather: Some(LoadGather::paired(64, 32)),
        });
        p.dispatches[0].matmul_epilogue = Some(StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: Vec::new(),
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 32,
                theta_bits: 10000.0f32.to_bits(),
                position: RoPEPosition::Static { pos_offset: 0 },
                inverse: false,
            }),
            scatter: None,
            paired: None,
        });
        assert!(p.validate().unwrap_err().contains("pairwise epilogue"));

        // 7b. Scalar tiles cannot gather rows of a transposed A.
        let mut p = base.clone();
        p.dispatches[0].shader = ShaderEntry::MatMulAT;
        p.dispatches[0].matmul_prologue = Some(LoadSlot {
            inputs: Vec::new(),
            dag: None,
            gather: Some(LoadGather::paired(64, 32)),
        });
        for kernel in [Kernel::Default, Kernel::SmallTile] {
            p.dispatches[0].kernel = kernel;
            assert!(p.validate().unwrap_err().contains("gather"));
        }

        // 8. GEMV combining gemv_rmsnorm with matmul_prologue.
        let mut p = base.clone();
        p.dispatches[0].shader = ShaderEntry::MatMulGemv;
        p.dispatches[0].gemv_rmsnorm = Some(GemvRmsNorm {
            weight: extra,
            eps_bits: 1e-5f32.to_bits(),
        });
        p.dispatches[0].matmul_prologue = Some(LoadSlot {
            inputs: Vec::new(),
            dag: None,
            gather: Some(LoadGather::paired(64, 32)),
        });
        assert!(p.validate().unwrap_err().contains("gemv_rmsnorm"));

        // 9. GEMV integer-dot quantized activations with pairwise RoPE epilogue.
        let mut p = base.clone();
        p.dispatches[0].shader = ShaderEntry::MatMulGemv;
        p.dispatches[0].weight_format = WeightFormat::Q40;
        p.dispatches[0].kernel = Kernel::Gemv {
            shape: crate::codegen::GemvShape::initial(crate::codegen::ShaderGroup::MatMulGemv),
            integer_dot: true,
        };
        p.dispatches[0].matmul_epilogue = Some(StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: Vec::new(),
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 64,
                theta_bits: 10000.0f32.to_bits(),
                position: RoPEPosition::Static { pos_offset: 0 },
                inverse: false,
            }),
            scatter: None,
            paired: None,
        });
        assert!(p.validate().unwrap_err().contains("integer-dot"));

        // 10. Grad-weight, typed cooperative, and BF16 convolutions with epilogue.
        for (shader, kernel) in [
            (ShaderEntry::Conv2dGradWeightGemm, Kernel::Default),
            (
                ShaderEntry::Conv2dGemm,
                Kernel::CooperativeTyped {
                    types: MatrixTypes::F32_AS_F16,
                    splits: 1,
                    specialize: false,
                },
            ),
            (
                ShaderEntry::Conv2dBF16 {
                    kernel_h: 1,
                    kernel_w: 1,
                    output_bf16: false,
                    stride: 1,
                },
                Kernel::Default,
            ),
        ] {
            let mut p = base.clone();
            p.dispatches[0].shader = shader;
            p.dispatches[0].kernel = kernel;
            p.dispatches[0].params = vec![1, 16, 8, 8, 16, 1, 1, 1, 0, 8, 8, 1];
            p.dispatches[0].matmul_epilogue = Some(identity_epilogue());
            assert!(
                p.validate().is_err(),
                "expected conv attachment rejection for {:?}",
                p.dispatches[0].shader
            );
            let code =
                crate::kernels::conv::Code::from_dispatch(&p.dispatches[0]).expect("conv code");
            assert!(
                crate::kernels::conv::validate_code(&code).is_err(),
                "expected conv::validate_code rejection for {:?}",
                code.entry
            );
        }

        // 11. Winograd scalar batched matmul exceeding shared memory limit.
        let oversized = ScalarMatmulShape {
            tile_size: 128,
            tile_n: 128,
            k_stage: 32,
            interleave_columns: false,
            unroll_k: false,
            vector_fragments: false,
        };
        let wino_code = crate::kernels::winograd::Code::BatchedMatMulScalar {
            weights: WeightFormat::F32,
            shape: Some(oversized),
        };
        let small_caps = blade_graphics::Capabilities {
            max_compute_shared_memory_size: 16 * 1024,
            ..Default::default()
        };
        let wino_target = matmul::CodeTarget {
            capabilities: &small_caps,
            knobs: crate::codegen::MatmulKnobs::default(),
            cooperative: None,
        };
        assert!(
            crate::kernels::winograd::module(&wino_code, &wino_target)
                .err()
                .is_some_and(|e| e.contains("shared bytes"))
        );

        // 12. Horizontal batch accepts unary epilogue, rejects gemv_rmsnorm and paired store.
        let mut p = base.clone();
        p.dispatches[0].horizontal_batch = 2;
        p.dispatches[0].matmul_epilogue = Some(identity_epilogue());
        p.validate()
            .expect("horizontal batch with unary epilogue is valid");
        let mut p_paired = p.clone();
        p_paired.dispatches[0]
            .matmul_epilogue
            .as_mut()
            .unwrap()
            .paired = Some(crate::compile::PairedStore {
            dag: identity_epilogue().dag,
            offset: 32,
        });
        assert!(
            p_paired
                .validate()
                .unwrap_err()
                .contains("horizontal batch")
        );
        // Slices keep their kernel's limits: a 32-wide tile holds no RoPE
        // pair of a 64-wide head.
        let mut p_rope = p.clone();
        p_rope.dispatches[0].kernel = Kernel::SmallTile;
        p_rope.dispatches[0]
            .matmul_epilogue
            .as_mut()
            .unwrap()
            .neighbour = Some(NeighbourStage::RoPE {
            head_dim: 64,
            theta_bits: 10000.0f32.to_bits(),
            position: RoPEPosition::Static { pos_offset: 0 },
            inverse: false,
        });
        assert!(p_rope.validate().unwrap_err().contains("footprint"));
        let mut p_rms = base;
        p_rms.dispatches[0].horizontal_batch = 2;
        p_rms.dispatches[0].gemv_rmsnorm = Some(GemvRmsNorm {
            weight: BufferRef(0),
            eps_bits: 1e-5f32.to_bits(),
        });
        assert!(p_rms.validate().unwrap_err().contains("horizontal batch"));
    }

    #[test]
    fn non_coop_quest_proxy_retains_register_kernels_on_fused_workload() {
        // Non-coop (Quest / Adreno 740 proxy) kernel census: fused Conv2d + Bias +
        // ReLU, 1x1 Conv2d + Bias + Residual, and MatMul + Bias + Transpose must
        // retain RegisterConv and RegisterMatmul rather than falling back to
        // slow shared-memory scalar tiles.
        let mut g = Graph::new();
        let img = g.input("img", &[32 * 16 * 16]);
        let w_conv3 = g.parameter("w_conv3", &[64 * 32 * 9]);
        let b_conv3 = g.parameter("b_conv3", &[64]);
        let c1 = g.conv2d(img, w_conv3, 1, 32, 16, 16, 64, 3, 3, 2, 1);
        let c1_b = g.add_per_channel(c1, b_conv3, 64, 64);
        let c1_act = g.relu(c1_b);

        let w_conv1 = g.parameter("w_conv1", &[64 * 64]);
        let b_conv1 = g.parameter("b_conv1", &[64]);
        let c2 = g.conv2d(c1_act, w_conv1, 1, 64, 8, 8, 64, 1, 1, 1, 0);
        let c2_b = g.add_per_channel(c2, b_conv1, 64, 64);
        let c2_res = g.add(c2_b, c1_act);

        let flat = g.reshape(c2_res, &[64, 64]);
        let w_mm = g.parameter("w_mm", &[64, 64]);
        let b_mm = g.parameter("b_mm", &[64]);
        let mm = g.matmul(flat, w_mm);
        let mm_b = g.bias_add(mm, b_mm);
        let out = g.transpose(mm_b);
        g.set_outputs(vec![out]);

        let mut plan = compile(&g);
        // Simulate a GPU without cooperative matrices (e.g. Adreno 740 / Quest).
        crate::compile::lower::select_variants(&mut plan, None, true, false);
        plan.validate().expect("non-coop lowered plan is valid");

        let census = plan.kernel_census();
        assert_eq!(
            plan.dispatches.len(),
            3,
            "expected all bias/relu/residual/transpose ops fused into 3 contractions, got {} dispatches: census={census:?}",
            plan.dispatches.len()
        );
        assert_eq!(
            census
                .get(&KernelFamily::RegisterConv)
                .copied()
                .unwrap_or(0),
            1,
            "expected RegisterConv retained for fused 3x3 Conv+Bias+ReLU, census={census:?}"
        );
        assert_eq!(
            census
                .get(&KernelFamily::RegisterMatmul)
                .copied()
                .unwrap_or(0),
            2,
            "expected RegisterMatmul retained for fused 1x1 Conv+Bias+Add and MatMul+Bias+Transpose, census={census:?}"
        );
        assert_eq!(
            census.get(&KernelFamily::Pointwise).copied().unwrap_or(0)
                + census.get(&KernelFamily::Default).copied().unwrap_or(0)
                + census.get(&KernelFamily::SmallTile).copied().unwrap_or(0),
            0,
            "fused contractions fell back or left unfused pointwise dispatches: census={census:?}"
        );
        for (i, d) in plan.dispatches.iter().enumerate() {
            assert!(
                d.matmul_epilogue.is_some(),
                "dispatch {i} ({:?}) lost its fused epilogue",
                d.kernel
            );
        }
        assert!(
            plan.dispatches[2]
                .matmul_epilogue
                .as_ref()
                .and_then(|e| e.scatter.as_ref())
                .is_some_and(IndexMap::is_row_contiguous_transpose)
        );
    }

    #[test]
    fn rejects_gemv_int_dot_with_rope_epilogue() {
        // Reproduces #412 inline finding: GEMV integer-dot quantized activations
        // must be rejected when paired with a RoPE neighbour epilogue at both
        // plan validation and gemv::module boundaries.
        let mut g = Graph::new();
        let x = g.input("x", &[1, 64]);
        let w = g.parameter("w", &[64, 64]);
        let pos = g.input_u32("pos", &[1]);
        let proj = g.matmul(x, w);
        let y = g.rope_dynamic_offset(proj, 10000.0, pos, 64);
        g.set_outputs(vec![y]);
        let mut plan = compile(&g);
        plan.validate().expect("baseline GEMV+RoPE plan is valid");
        let gemv_idx = plan
            .dispatches
            .iter()
            .position(|d| {
                d.shader == ShaderEntry::MatMulGemv
                    && d.matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.neighbour.is_some())
            })
            .expect("fused GEMV + RoPE dispatch");
        plan.dispatches[gemv_idx].weight_format = WeightFormat::Q40;
        plan.dispatches[gemv_idx].kernel = Kernel::Gemv {
            shape: crate::codegen::GemvShape::initial(crate::codegen::ShaderGroup::MatMulGemv),
            integer_dot: true,
        };
        let err = plan
            .validate()
            .expect_err("int_dot + RoPE GEMV must fail plan validation");
        assert!(
            err.contains("integer-dot") && err.contains("RoPE"),
            "unexpected validation error: {err}"
        );
        let code = crate::kernels::gemv::Code::from_dispatch(&plan.dispatches[gemv_idx])
            .expect("gemv::Code");
        let mod_err = match crate::kernels::gemv::module(&code, true) {
            Err(err) => err,
            Ok(_) => panic!("int_dot + RoPE GEMV must fail codegen"),
        };
        assert!(
            mod_err.contains("integer-dot") && mod_err.contains("RoPE"),
            "unexpected module error: {mod_err}"
        );
    }

    #[test]
    fn rejects_out_of_site_index_map_coords_and_non_canonical_gemv_scatter() {
        use crate::compile::Coord;

        // 1. StoreSlot input referencing Coord::K (load-only) fails validation.
        let mut plan = simple_matmul_plan();
        let extra = BufferRef(plan.buffers.len() as u32);
        plan.buffers.push(64 * 4);
        plan.constant_buffers.push((extra, vec![1.0; 64]));
        plan.dispatches[0].matmul_epilogue = Some(StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
                output: 2,
            },
            inputs: vec![SlotInput {
                buf: extra,
                map: IndexMap::axis(Coord::K),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        });
        let err = plan
            .validate()
            .expect_err("store slot referencing Coord::K must fail validation");
        assert!(err.contains("Coord::K") || err.contains("K"), "got: {err}");

        // 2. Non-canonical GEMV CacheWriteRow (base = 4) fails both plan validation and gemv::module.
        let mut g = Graph::new();
        let x = g.input("x", &[1, 64]);
        let w = g.parameter("w", &[64, 64]);
        let cache = g.parameter("cache", &[16, 64]);
        let pos = g.input_u32("pos", &[1]);
        let proj = g.matmul(x, w);
        let out = g.cache_write(proj, cache, pos);
        g.set_outputs(vec![out]);
        let mut gemv_plan = compile(&g);
        let gi = gemv_plan
            .dispatches
            .iter()
            .position(|d| d.shader == ShaderEntry::MatMulGemv)
            .expect("GEMV dispatch");
        gemv_plan.dispatches[gi]
            .matmul_epilogue
            .as_mut()
            .unwrap()
            .scatter
            .as_mut()
            .unwrap()
            .base = 4;
        let err = gemv_plan
            .validate()
            .expect_err("shifted GEMV CacheWriteRow must fail validation");
        assert!(err.contains("CacheWriteRow"), "got: {err}");
    }
}
