pub use crate::compile::CoopPolicy;
#[cfg(test)]
pub(crate) use crate::compile::lower::select_variants;
use crate::compile::{
    AttentionParams, BufferRef, CachedBlockAttentionParams, Dispatch, DispatchParams,
    ExecutionPlan, RoPEParams, ShaderEntry, WinogradInputParams, WinogradOutputParams,
    WinogradWeightParams,
};
use crate::kernels::attention_grad::Part as AttentionGradPart;
use crate::kernels::conv::Params as Conv2dParams;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

mod calibration;
mod checkpoint;
mod optimizer;
pub(crate) mod search_state;
mod tuning;
pub use crate::tune::TuneOutcome;
pub(crate) use calibration::machine_profile;
pub use tuning::KernelMemo;

type Gpu = blade_graphics::Context;

/// Wait for a command encoder and harvest the submission's timestamps.
///
/// Blade resolves on demand: `last_timing` describes the submission that was
/// just waited on, and borrows its pass names from the encoder, so they are
/// copied out before the next submission reuses that storage.
///
/// `timing` must say whether this context was created with
/// [`blade_graphics::ContextDesc::timing`]. Asking an encoder for timings it
/// was not set up to collect panics, and `Capabilities::timing` reports only
/// what the device *can* do, not what this context enabled — so the answer
/// has to travel with the context rather than be inferred from it. See
/// [`SessionOptions::gpu_timing`].
///
/// Temporary transfer encoders used during model loading go through here too,
/// so their spans reach the trace before they are destroyed.
pub(super) fn wait_for_timed_encoder(
    gpu: &Gpu,
    sync: &blade_graphics::SyncPoint,
    encoder: &mut blade_graphics::CommandEncoder,
    timing: bool,
) -> Result<Option<crate::profiler::GpuTimings>, blade_graphics::DeviceError> {
    let result = gpu.wait_for(sync, !0);
    if !result? {
        return Ok(None);
    }
    Ok(resolved_timings(gpu, encoder, timing))
}

/// The answer of a GPU wait as an error unless the work finished. `what`
/// names the work. After a backend error, and after a wait that returned
/// early, nothing the work was to write may be read as its result.
pub(super) fn completed(
    result: Result<bool, blade_graphics::DeviceError>,
    what: &str,
) -> Result<(), String> {
    match result {
        Ok(true) => Ok(()),
        Ok(false) => Err(format!("{what} GPU wait did not complete")),
        Err(error) => Err(format!("{what} GPU wait failed: {error}")),
    }
}

/// The timings of the submission `encoder` last recorded, once a wait has
/// seen it finish. See [`wait_for_timed_encoder`] for `timing`.
pub(super) fn resolved_timings(
    gpu: &Gpu,
    encoder: &mut blade_graphics::CommandEncoder,
    timing: bool,
) -> Option<crate::profiler::GpuTimings> {
    if !timing || !gpu.capabilities().timing {
        return None;
    }
    let borrowed = encoder.last_timing();
    let timings = crate::profiler::GpuTimings {
        passes: borrowed
            .passes
            .iter()
            .map(|&(name, at)| (name.to_owned(), at))
            .collect(),
        done: Some(borrowed.done),
    };
    tracing::debug!(passes = timings.passes.len(), "GPU timestamps resolved");
    crate::profiler::record_gpu_timings(&timings);
    Some(timings)
}

/// Leave room for pipelines, command buffers, and driver-owned allocations
/// that are not represented by the execution plan's buffer sizes.
const DEVICE_MEMORY_SAFE_PERCENT: u64 = 90;
const DEVICE_MEMORY_RESERVE_PERCENT: u64 = 100 - DEVICE_MEMORY_SAFE_PERCENT;

/// One compute pass of a profiled [`Session::step`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ProfilePass {
    /// A single dispatch, timestamped under its own label.
    Timed(usize),
    /// Dispatches outside the timing window, batched into one pass. Each
    /// range is the part of one barrier group that falls in this pass; a
    /// barrier separates consecutive ranges, exactly as in normal execution.
    Untimed(Vec<std::ops::Range<usize>>),
}

/// Clip `groups` to `span`, dropping the groups that fall outside it.
fn clip_groups(
    groups: &[std::ops::Range<usize>],
    span: std::ops::Range<usize>,
) -> Vec<std::ops::Range<usize>> {
    groups
        .iter()
        .filter_map(|group| {
            let start = group.start.max(span.start);
            let end = group.end.min(span.end);
            (start < end).then_some(start..end)
        })
        .collect()
}

/// Lay out the compute passes for one profiled step.
///
/// Dispatches inside `window` get a pass each, so Blade timestamps them
/// individually. The rest keep the plan's barrier structure but collapse into
/// a single pass on either side: Blade stops writing timestamps once a
/// submission reaches `limits::PASS_COUNT`, and a pass per barrier group
/// outside the window would spend that budget on dispatches nobody is
/// measuring. Every dispatch still runs exactly once, in plan order.
pub(crate) fn profile_pass_plan(
    groups: &[std::ops::Range<usize>],
    dispatch_count: usize,
    window: std::ops::Range<usize>,
) -> Vec<ProfilePass> {
    let start = window.start.min(dispatch_count);
    let end = window.end.clamp(start, dispatch_count);

    let mut passes = Vec::with_capacity(end - start + 2);
    let head = clip_groups(groups, 0..start);
    if !head.is_empty() {
        passes.push(ProfilePass::Untimed(head));
    }
    passes.extend((start..end).map(ProfilePass::Timed));
    let tail = clip_groups(groups, end..dispatch_count);
    if !tail.is_empty() {
        passes.push(ProfilePass::Untimed(tail));
    }
    passes
}

fn safe_device_memory_remaining(usage: u64, budget: u64) -> u64 {
    let safe_limit = ((budget as u128 * DEVICE_MEMORY_SAFE_PERCENT as u128) / 100u128) as u64;
    safe_limit.saturating_sub(usage)
}

fn ensure_device_memory_budget(gpu: &Gpu, requested: usize, allocation: &str) {
    let stats = gpu.memory_stats();
    if stats.budget == 0 {
        return;
    }
    let requested = u64::try_from(requested).expect("GPU allocation request exceeds u64");
    let remaining = safe_device_memory_remaining(stats.usage, stats.budget);
    assert!(
        requested <= remaining,
        "refusing to oversubscribe GPU memory for {allocation}: requested {:.2} GB with {:.2} GB already used, but the device reports a {:.2} GB budget and Meganeura reserves {DEVICE_MEMORY_RESERVE_PERCENT}% for pipelines and the driver ({:.2} GB safely available); reduce the model, sequence, batch, or microbatch geometry",
        requested as f64 / 1e9,
        stats.usage as f64 / 1e9,
        stats.budget as f64 / 1e9,
        remaining as f64 / 1e9,
    );
    log::debug!(
        "device-memory preflight for {allocation}: {:.1} MB requested, {:.1} MB used, {:.1} MB budget",
        requested as f64 / 1e6,
        stats.usage as f64 / 1e6,
        stats.budget as f64 / 1e6,
    );
}

/// Physical allocation size in bytes used consistently across spillover
/// accounting, preflight checks, and buffer creation (whole vec4s).
fn aligned_allocation_bytes(size: usize) -> usize {
    size.max(16).next_multiple_of(16)
}

/// Probe once per GPU context whether `Memory::Upload` lands outside the
/// device-local heaps reported by `gpu.memory_stats()`.
///
/// Discrete GPUs expose a separate host-RAM heap for `Upload`, so a 32 MiB
/// probe leaves device-local usage nearly unchanged. Unified-memory GPUs
/// share one heap, so `Upload` consumes the budgeted heap and we retain
/// conservative device-heap accounting.
fn upload_leaves_device_heap(gpu: &Gpu) -> bool {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    let stats = gpu.memory_stats();
    if stats.budget == 0 {
        return false;
    }
    let info = gpu.device_information();
    let key = format!(
        "{}|{}|{}|{}",
        info.device_name, info.driver_name, info.driver_info, info.is_software_emulated
    );
    static CACHE: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&cached) = cache.lock().unwrap().get(&key) {
        return cached;
    }

    const PROBE_BYTES: u64 = 32 * 1024 * 1024;
    let before = gpu.memory_stats().usage;
    let buf = gpu.create_buffer(blade_graphics::BufferDesc {
        name: "spill_heap_probe",
        size: PROBE_BYTES,
        memory: blade_graphics::Memory::Upload,
    });
    let after = gpu.memory_stats().usage;
    gpu.destroy_buffer(buf);
    let off_heap = after.saturating_sub(before) < PROBE_BYTES / 2;
    cache.lock().unwrap().insert(key, off_heap);
    off_heap
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SpillBudgetPlan {
    spill_target: Option<u64>,
    explicit_cap: Option<u64>,
    preflight_device_only: bool,
}

fn plan_spill_budget(
    spill_weights_to_host: bool,
    explicit_limit: Option<u64>,
    reserve_bytes: u64,
    hw_usage: u64,
    hw_budget: u64,
    off_heap_upload: bool,
) -> SpillBudgetPlan {
    if !spill_weights_to_host {
        return SpillBudgetPlan {
            spill_target: None,
            explicit_cap: None,
            preflight_device_only: false,
        };
    }
    let hw_remaining = if hw_budget == 0 {
        u64::MAX
    } else {
        safe_device_memory_remaining(hw_usage, hw_budget)
    };
    // On a unified-memory / single-heap GPU (`hw_budget > 0 && !off_heap_upload`),
    // `Memory::Upload` still consumes the budgeted heap, so only an explicit
    // cap triggers spilling while hardware preflight stays conservative.
    let raw_limit = if hw_budget > 0 && !off_heap_upload {
        explicit_limit
    } else {
        let combined = explicit_limit.map_or(hw_remaining, |cap| cap.min(hw_remaining));
        (combined < u64::MAX).then_some(combined)
    };
    SpillBudgetPlan {
        spill_target: raw_limit.map(|limit| limit.saturating_sub(reserve_bytes)),
        explicit_cap: explicit_limit,
        preflight_device_only: off_heap_upload,
    }
}

fn ensure_explicit_device_memory_limit(requested: usize, allocation: &str, cap: u64) {
    let requested = u64::try_from(requested).expect("GPU allocation request exceeds u64");
    assert!(
        requested <= cap,
        "refusing to exceed explicit device memory limit for {allocation}: requested {:.2} MB exceeds limit {:.2} MB even after spilling eligible weights",
        requested as f64 / 1e6,
        cap as f64 / 1e6,
    );
}

/// Move eligible immutable read-only parameter allocations from device-local
/// VRAM to host-RAM `Memory::Upload` until device-local allocations fit within
/// `vram_limit`.
///
/// Mutable parameters (such as KV caches written by `CacheWrite`/`CacheWritePrefix`),
/// trained parameters (`param_grad_pairs` and parameter arenas), donated
/// allocations, and step-local activations remain pinned in VRAM. Among
/// eligible read-only weights, buffers read only in part per step spill first
/// (tier 0: gather-only `Embedding` tables; tier 1: sparse `IndexedMatMul` MoE
/// expert tables; tier 2: dense full-read weights), then largest first, then
/// later first dispatch use.
fn spill_overflow_weights(
    plan: &ExecutionPlan,
    alias: &mut crate::memplan::AliasPlan,
    parameter_memory: &mut [Option<blade_graphics::Memory>],
    provided_physical: &[Option<Arc<PhysicalBuffer>>],
    extra_device_bytes: usize,
    vram_limit: u64,
) -> (usize, usize) {
    let mut device_bytes = extra_device_bytes as u64;
    for (phys, &size) in alias.sizes.iter().enumerate() {
        if provided_physical[phys].is_none() && alias.device_local[phys] {
            device_bytes = device_bytes.saturating_add(aligned_allocation_bytes(size) as u64);
        }
    }
    if device_bytes <= vram_limit {
        return (0, 0);
    }

    let mut pinned_logical = std::collections::HashSet::new();
    for d in &plan.dispatches {
        pinned_logical.insert(d.output_buffer);
        for &b in &d.extra_outputs {
            pinned_logical.insert(b);
        }
    }
    for &(param, _) in &plan.param_grad_pairs {
        pinned_logical.insert(param);
    }
    let arena_physical: std::collections::HashSet<usize> =
        alias.arena.iter().map(|chunk| chunk.params).collect();

    let mut first_use: std::collections::HashMap<BufferRef, usize> =
        std::collections::HashMap::new();
    // Spill priority tier per buffer: max across all consumers so a tied table
    // read by both Embedding and MatMulGemv stays in tier 2 (dense full-read).
    let mut read_tier: std::collections::HashMap<BufferRef, u8> = std::collections::HashMap::new();
    for (di, d) in plan.dispatches.iter().enumerate() {
        let tier = match d.shader {
            ShaderEntry::Embedding => 0u8,
            ShaderEntry::IndexedMatMul => 1u8,
            _ => 2u8,
        };
        for &b in &d.input_buffers {
            first_use.entry(b).or_insert(di);
            let entry = read_tier.entry(b).or_insert(0);
            *entry = (*entry).max(tier);
        }
    }

    let mut seen_phys = std::collections::HashSet::new();
    let mut candidates: Vec<(u8, usize, usize, usize)> = Vec::new();
    for buf in plan
        .param_buffers
        .iter()
        .map(|entry| entry.1)
        .chain(plan.derived_params.iter().map(|entry| entry.0))
    {
        if pinned_logical.contains(&buf) {
            continue;
        }
        let phys = alias.map[buf.0 as usize];
        if provided_physical[phys].is_some()
            || !alias.device_local[phys]
            || arena_physical.contains(&phys)
            || !seen_phys.insert(phys)
        {
            continue;
        }
        // Only spill dedicated unaliased parameter allocations.
        let unaliased = alias
            .map
            .iter()
            .enumerate()
            .all(|(i, &p)| p != phys || i == buf.0 as usize);
        if !unaliased {
            continue;
        }
        let tier = read_tier.get(&buf).copied().unwrap_or(0);
        let use_order = first_use.get(&buf).copied().unwrap_or(usize::MAX);
        candidates.push((
            tier,
            aligned_allocation_bytes(alias.sizes[phys]),
            use_order,
            phys,
        ));
    }

    // Spill partial-read buffers first (gather-only, then MoE experts, then
    // dense weights), largest first, then later-used layers first.
    candidates.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| b.3.cmp(&a.3))
    });

    let mut spilled_count = 0usize;
    let mut spilled_bytes = 0usize;
    for (_, bytes, _, phys) in candidates {
        if device_bytes <= vram_limit {
            break;
        }
        alias.device_local[phys] = false;
        parameter_memory[phys] = Some(blade_graphics::Memory::Upload);
        device_bytes = device_bytes.saturating_sub(bytes as u64);
        spilled_count += 1;
        spilled_bytes += bytes;
    }
    (spilled_count, spilled_bytes)
}

// scatter_add: var indices (u32), src, dst, params
#[derive(blade_macros::ShaderData)]
struct ScatterAddData {
    indices: blade_graphics::BufferPiece,
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: ScatterAddParams,
}

// The ordinary and zeroing entries bind `src` again for their unused row
// scale so every entry point can share one reflected layout.
#[derive(blade_macros::ShaderData)]
struct ScatterAddAtomicData {
    indices: blade_graphics::BufferPiece,
    src: blade_graphics::BufferPiece,
    row_scale: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: ScatterAddParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct ScatterAddParams {
    total: u32,
    seq_len: u32,
    embed_dim: u32,
    _pad: u32,
}

/// Summary of GPU memory allocation for a session.
#[derive(Clone, Debug)]
pub struct MemorySummary {
    /// Sum of plan buffer capacities before aliasing, including runtime padding.
    pub total_buffer_bytes: usize,
    /// Resident Adam/LaProp moments; zero until configuration, write or restore.
    pub adam_state_bytes: usize,
    pub grad_accumulator_bytes: usize,
    /// Clip scalar and optional grouped-gradient diagnostic storage.
    pub optimizer_aux_bytes: usize,
    pub num_buffers: usize,
    pub largest_buffer_bytes: usize,
    /// Bytes actually allocated on the GPU after lifetime-based buffer
    /// aliasing, excluding optimizer state and staging.
    pub allocated_buffer_bytes: usize,
    /// Number of physical allocations backing the logical buffers.
    pub num_allocations: usize,
    /// Physical-slot bytes requested with device-local policy.
    /// This is not a query of backend-selected memory types; allocations
    /// may fall back to a different heap.
    pub device_local_bytes: usize,
}

impl MemorySummary {
    /// Resident tensor/optimizer allocation requests, excluding driver objects
    /// and staging. Not a peak or device-budget measurement.
    pub fn total_allocated_bytes(&self) -> usize {
        self.allocated_buffer_bytes
            + self.adam_state_bytes
            + self.grad_accumulator_bytes
            + self.optimizer_aux_bytes
    }
}

/// Per-process GPU memory usage as reported by the graphics API.
///
/// This is the only memory figure that is directly comparable against
/// another engine: unlike [`MemorySummary`], which describes what the
/// execution plan asked for, this includes driver allocations, pipeline
/// objects, and staging that the plan does not account for.
///
/// The value is scoped to the calling process on both backends, so an
/// unrelated workload sharing the GPU does not contaminate it.
#[derive(Clone, Copy, Debug)]
pub struct DeviceMemoryStats {
    /// Bytes currently allocated on the device by this process.
    ///
    /// Vulkan sums `VK_EXT_memory_budget` heap usage over device-local
    /// heaps; Metal reports `MTLDevice.currentAllocatedSize`.
    pub usage_bytes: u64,
    /// Device-local memory available to this process, per the same query.
    pub budget_bytes: u64,
}

impl std::fmt::Display for MemorySummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} graph buffers in {} allocations, {:.1} MB resident ({:.1} MB graph, {:.1} MB device-local, {:.1} MB logical, {:.1} MB adam, {:.1} MB accumulators), largest {:.1} MB",
            self.num_buffers,
            self.num_allocations,
            self.total_allocated_bytes() as f64 / 1e6,
            self.allocated_buffer_bytes as f64 / 1e6,
            self.device_local_bytes as f64 / 1e6,
            self.total_buffer_bytes as f64 / 1e6,
            self.adam_state_bytes as f64 / 1e6,
            self.grad_accumulator_bytes as f64 / 1e6,
            self.largest_buffer_bytes as f64 / 1e6,
        )
    }
}

// ---- ShaderData structs matching codegen global variable names ----

// matmul: var matrix_a, matrix_b, matrix_c, params
#[derive(blade_macros::ShaderData)]
struct MatMulData {
    matrix_a: blade_graphics::BufferPiece,
    matrix_b: blade_graphics::BufferPiece,
    matrix_c: blade_graphics::BufferPiece,
    params: MatMulParams,
}

// MatMul coop with 2-factor prologue — bindings match `matmul_prologue_to_wgsl`
// generated names (`prologue_buf_0`, `prologue_buf_1`).
#[derive(blade_macros::ShaderData)]
struct MatMulPrologue2Data {
    matrix_a: blade_graphics::BufferPiece,
    matrix_b: blade_graphics::BufferPiece,
    matrix_c: blade_graphics::BufferPiece,
    prologue_buf_0: blade_graphics::BufferPiece,
    prologue_buf_1: blade_graphics::BufferPiece,
    params: MatMulParams,
}

// fused_matmul_add: var matrix_a, matrix_b, matrix_c, src (addend), params
#[derive(blade_macros::ShaderData)]
struct FusedMatMulAddData {
    matrix_a: blade_graphics::BufferPiece,
    matrix_b: blade_graphics::BufferPiece,
    matrix_c: blade_graphics::BufferPiece,
    src: blade_graphics::BufferPiece, // addend buffer (named "src" to match codegen)
    params: MatMulParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct MatMulParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

// unary: var src, dst, params
#[derive(blade_macros::ShaderData)]
struct UnaryData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: UnaryParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct UnaryParams {
    len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// permute: var src, dst, params (eight words)
#[derive(blade_macros::ShaderData)]
pub(crate) struct PermuteData {
    pub(crate) src: blade_graphics::BufferPiece,
    pub(crate) dst: blade_graphics::BufferPiece,
    pub(crate) params: PermuteParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
pub(crate) struct PermuteParams {
    pub(crate) total: u32,
    pub(crate) dims: [u32; 3],
    pub(crate) strides: [u32; 4],
}

// biased attention: q, k, v, bias, kv_pos, dst, params (eight words)
#[derive(blade_macros::ShaderData)]
pub(crate) struct BiasedAttentionData {
    pub(crate) q: blade_graphics::BufferPiece,
    pub(crate) k: blade_graphics::BufferPiece,
    pub(crate) v: blade_graphics::BufferPiece,
    pub(crate) bias: blade_graphics::BufferPiece,
    pub(crate) kv_pos: blade_graphics::BufferPiece,
    pub(crate) dst: blade_graphics::BufferPiece,
    pub(crate) params: [u32; 8],
}

// binary: var src_a, src_b, dst, params
#[derive(blade_macros::ShaderData)]
struct BinaryData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: UnaryParams, // same layout: len + padding
}

// ternary (swiglu_grad_gate): var src_a, src_b, src_c, dst, params
#[derive(blade_macros::ShaderData)]
struct TernaryData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    src_c: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: UnaryParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct BiasAddParams {
    len: u32,
    bias_len: u32,
    _pad0: u32,
    _pad1: u32,
}

// mul_per_channel: var src, gate, dst, params
#[derive(blade_macros::ShaderData)]
struct MulPerChannelData {
    src: blade_graphics::BufferPiece,
    gate: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: MulPerChannelParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct MulPerChannelParams {
    len: u32,
    spatial: u32,
    _pad0: u32,
    _pad1: u32,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct AddPerChannelParams {
    len: u32,
    spatial: u32,
    channels: u32,
    _pad0: u32,
}

// reduce: var src, dst, params (same layout as UnaryData)

// Schedule-template reduction params: { outer, inner, round_one_bits, _pad1 }.
// 16 bytes; same layout as BiasAddParams with a different name for
// clarity at the call site.
#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct ReductionParams {
    outer: u32,
    inner: u32,
    round_one_bits: u32,
    table_rows: u32,
}

// Schedule-template reduction bindings — arity 1 (pure): var src, dst, params.
#[derive(blade_macros::ShaderData)]
struct ReductionPass1Data {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: ReductionParams,
}

// Schedule-template reduction bindings — arity 2 with 1 per-elem + 1 per-row.
// Used e.g. for softmax pass 2 (src + row_max).
#[derive(blade_macros::ShaderData)]
struct ReductionPass2RowData {
    src: blade_graphics::BufferPiece,
    per_row_src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: ReductionParams,
}

// rms_norm: var src, bias (weight), dst, params
#[derive(blade_macros::ShaderData)]
struct RmsNormData {
    src: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece, // weight, named "bias" to match binding
    dst: blade_graphics::BufferPiece,
    params: BiasAddParams, // reuse: rows=len, cols=bias_len, _pad x2
}

// split-K combine: var partials, dst, params
#[derive(blade_macros::ShaderData)]
struct CachedBlockAttentionCombineData {
    partials: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: CachedBlockAttentionParams,
}

// rms_norm_add: var src, bias (weight), residual, dst, params
#[derive(blade_macros::ShaderData)]
struct RmsNormAddData {
    src: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    residual: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: BiasAddParams,
}

// embedding: var indices (u32), src (table), dst, params
#[derive(blade_macros::ShaderData)]
struct EmbeddingData {
    indices: blade_graphics::BufferPiece,
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: UnaryParams, // seq in len field
}

// rope: var src, dst, params
#[derive(blade_macros::ShaderData)]
struct RoPEData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: RoPEParams,
}

// 4-buffer ops: src_a, src_b, bias, dst, params (rms_norm_grad, fused_rms_norm_matmul, etc.)
#[derive(blade_macros::ShaderData)]
struct FourBufData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: MatMulParams,
}

// rope_dynamic: var src, dst, pos_offset_buf, params
#[derive(blade_macros::ShaderData)]
struct RoPEDynamicData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    pos_offset_buf: blade_graphics::BufferPiece,
    params: RoPEParams,
}

// rope_dynamic with per-pair divisors: the same four, plus the factors.
#[derive(blade_macros::ShaderData)]
struct RoPEDynamicFactorsData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    pos_offset_buf: blade_graphics::BufferPiece,
    factors: blade_graphics::BufferPiece,
    params: RoPEParams,
}

// cache_write: var src, dst (read_write), kv_pos_buf, params
#[derive(blade_macros::ShaderData)]
struct CacheWriteData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    kv_pos_buf: blade_graphics::BufferPiece,
    params: UnaryParams, // dim, _pad x3
}

#[derive(blade_macros::ShaderData)]
struct CacheWritePrefixData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    kv_pos_buf: blade_graphics::BufferPiece,
    valid_len_buf: blade_graphics::BufferPiece,
    params: MatMulParams, // dim, block_len, max_seq, _pad
}

// group_norm: var src, src_b (weight), bias, dst, params
#[derive(blade_macros::ShaderData)]
struct GroupNormData {
    src: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: GroupNormParams,
}

/// Statistics pass: reads the tensor, writes (sum, M2) per slice.
#[derive(blade_macros::ShaderData)]
struct GroupNormStatsData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: GroupNormParams,
}

/// Normalisation pass: reads the tensor and the partials, writes the result.
#[derive(blade_macros::ShaderData)]
struct GroupNormApplyData {
    src: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    partials: blade_graphics::BufferPiece,
    params: GroupNormParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct GroupNormParams {
    batch: u32,
    channels: u32,
    spatial: u32,
    num_groups: u32,
    eps_bits: u32,
    /// Slices each group is split into, so the parallelism follows the image
    /// rather than the batch. One for the legacy single-pass kernels.
    chunks: u32,
    apply_silu: u32,
    _pad2: u32,
}

// group_norm_grad: var src_a (grad_out), src_b (input), bias (weight), dst, params
// GroupNorm backward: every entry point of the module binds the same set.
// grad_stats reads src_b and writes dst; the gradients read the statistics.
#[derive(blade_macros::ShaderData)]
struct GroupNormGradData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    stats: blade_graphics::BufferPiece,
    params: GroupNormParams,
}

// concat: var src_a, src_b, dst, params
// (reuses BinaryData layout with UnaryParams → batch, ca, cb, spatial)

// split: var src, dst, params (reuses UnaryData layout)

// upsample: var src, dst, params (reuses UnaryData layout)

#[derive(blade_macros::ShaderData)]
struct WinogradInputData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: WinogradInputParams,
}

#[derive(blade_macros::ShaderData)]
struct WinogradOutputData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: WinogradOutputParams,
}

#[derive(blade_macros::ShaderData)]
struct WinogradOutputAddData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: WinogradOutputParams,
    residual: blade_graphics::BufferPiece,
}

#[derive(blade_macros::ShaderData)]
struct WinogradWeightData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: WinogradWeightParams,
}

// conv2d: var src, weight, dst, params (12 u32s = 3 uniform vec4s)
#[derive(blade_macros::ShaderData)]
struct Conv2dData {
    src: blade_graphics::BufferPiece,
    weight: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: Conv2dParams,
}

// conv2d_grad_input: var grad_out, weight, dst, params
#[derive(blade_macros::ShaderData)]
struct Conv2dGradInputData {
    grad_out: blade_graphics::BufferPiece,
    weight: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: Conv2dParams,
}

// conv2d_grad_weight: var grad_out, src, dst, params
#[derive(blade_macros::ShaderData)]
struct Conv2dGradWeightData {
    grad_out: blade_graphics::BufferPiece,
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: Conv2dParams,
}

// conv2d_dw: var src, weight, dst, params (depthwise, no in/out channels split)
#[derive(blade_macros::ShaderData)]
struct Conv2dDwData {
    src: blade_graphics::BufferPiece,
    weight: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: Conv2dDwParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct Conv2dDwParams {
    batch: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    kernel_h: u32,
    kernel_w: u32,
    stride: u32,
    padding_h: u32,
    out_h: u32,
    out_w: u32,
    padding_w: u32,
    _pad: u32,
}

// max_pool_2d: var src, dst, params
#[derive(blade_macros::ShaderData)]
struct MaxPool2dData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: MaxPool2dParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct MaxPool2dParams {
    batch: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    kernel_h: u32,
    kernel_w: u32,
    stride: u32,
    padding: u32,
    out_h: u32,
    out_w: u32,
    _pad0: u32,
    _pad1: u32,
}

// max_pool_2d_grad: var grad_out, src, dst, params
#[derive(blade_macros::ShaderData)]
struct MaxPool2dGradData {
    grad_out: blade_graphics::BufferPiece,
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: MaxPool2dParams,
}

// global_avg_pool: var src, dst, params
#[derive(blade_macros::ShaderData)]
struct GlobalAvgPoolData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: GlobalAvgPoolParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct GlobalAvgPoolParams {
    channels: u32,
    spatial: u32,
    total_out: u32,
    _pad: u32,
}

// cached_attention: var src_a (q), src_b (k_cache), bias (v_cache), kv_pos_buf, dst, params
#[derive(blade_macros::ShaderData)]
struct CachedAttentionData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    kv_pos_buf: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: CachedAttentionParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct CachedAttentionParams {
    queries: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    _pad: [u32; 3],
}

#[derive(blade_macros::ShaderData)]
struct CachedBlockAttentionData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    kv_pos_buf: blade_graphics::BufferPiece,
    valid_len_buf: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: CachedBlockAttentionParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct ChunkedRelativeAttentionParams {
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    left_context: u32,
    softcap_bits: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[derive(blade_macros::ShaderData)]
struct ChunkedRelativeAttentionData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    relative_k: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: ChunkedRelativeAttentionParams,
}

#[derive(blade_macros::ShaderData)]
struct PrefixLastData {
    src: blade_graphics::BufferPiece,
    valid_len_buf: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: MatMulParams, // cols, rows, _pad0, _pad1
}

#[derive(blade_macros::ShaderData)]
struct TopKData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: MatMulParams, // m, n, k, _pad
}

#[derive(blade_macros::ShaderData)]
struct IndexedMatMulData {
    matrix_a: blade_graphics::BufferPiece,
    matrix_b: blade_graphics::BufferPiece,
    ids: blade_graphics::BufferPiece,
    matrix_c: blade_graphics::BufferPiece,
    params: MatMulParams, // rows, slice columns, k, rows per A row
}

// layer_norm: var src, src_b (weight), bias, dst, params
#[derive(blade_macros::ShaderData)]
struct LayerNormData {
    src: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece, // weight
    bias: blade_graphics::BufferPiece,  // bias
    dst: blade_graphics::BufferPiece,
    params: MatMulParams, // rows, cols, eps_bits, _pad
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct SoftmaxParams {
    batch: u32,
    features: u32,
    _pad0: u32,
    _pad1: u32,
}

// cross_entropy: var logits, labels, grad_out, loss_out, params
#[derive(blade_macros::ShaderData)]
struct CrossEntropyData {
    logits: blade_graphics::BufferPiece,
    labels: blade_graphics::BufferPiece,
    grad_out: blade_graphics::BufferPiece,
    loss_out: blade_graphics::BufferPiece,
    params: SoftmaxParams,
}

// bce: var pred, labels, loss_out, params
#[derive(blade_macros::ShaderData)]
struct BceData {
    pred: blade_graphics::BufferPiece,
    labels: blade_graphics::BufferPiece,
    loss_out: blade_graphics::BufferPiece,
    params: UnaryParams, // len, _pad x3
}

// transpose: var src, dst, params
#[derive(blade_macros::ShaderData)]
struct TransposeData {
    src: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: TransposeParams,
}

#[derive(Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
#[repr(C)]
struct TransposeParams {
    m: u32,
    n: u32,
    _pad0: u32,
    _pad1: u32,
}

// multi_head_attn: var src_a (Q), src_b (K), bias (V), dst, lse, params
#[derive(blade_macros::ShaderData)]
struct MultiHeadAttnData {
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    lse: blade_graphics::BufferPiece,
    params: AttentionParams,
}

// multi_head_attn_grad: var d_out (dO), src_a (Q), src_b (K), bias (V), lse, fwd_dst (O), dst (dQ/dK/dV), params
#[derive(blade_macros::ShaderData)]
struct MultiHeadAttnGradData {
    d_out: blade_graphics::BufferPiece,
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    lse: blade_graphics::BufferPiece,
    fwd_dst: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    params: AttentionParams,
}

// Fused GradK+GradV: outputs dK (dst) and dV (dst2)
#[derive(blade_macros::ShaderData)]
struct MultiHeadAttnGradKVData {
    d_out: blade_graphics::BufferPiece,
    src_a: blade_graphics::BufferPiece,
    src_b: blade_graphics::BufferPiece,
    bias: blade_graphics::BufferPiece,
    lse: blade_graphics::BufferPiece,
    fwd_dst: blade_graphics::BufferPiece,
    dst: blade_graphics::BufferPiece,
    dst2: blade_graphics::BufferPiece,
    params: AttentionParams,
}

// ---- Pipeline collection ----

/// Identifies one compiled pipeline.
///
/// A dispatch names a `ShaderEntry`, but the pipeline it actually runs
/// also depends on the modifiers the plan attached to it - weight format,
/// tiling, a fused epilogue, and so on. [`Pipelines::key`] resolves that
/// implementation once; preparation builds exactly the selected pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Variant {
    /// Dense matrix product (`MatMul*` / `FusedMatMul*Add`), keyed by its
    /// codegen input [`crate::kernels::matmul::Code`].
    Product(crate::kernels::matmul::Code),
    StoredGate(ShaderEntry, crate::DType),
    WinogradTransform(ShaderEntry, crate::DType),
    WinogradMatmul(ShaderEntry, crate::DType, [u32; 2]),
    /// Entry, types, parameters, whether a forward/pointwise convolution splits
    /// K over workgroup Z, and whether a phased input gradient reads transposed weights.
    CoopConv(
        ShaderEntry,
        crate::codegen::MatrixTypes,
        Conv2dParams,
        bool,
        bool,
    ),
    SpecializedConv(ShaderEntry, Vec<u32>, u32, bool),
    RegisterConv(ShaderEntry, Vec<u32>, crate::kernels::conv::RegisterBlock),
    RegisterMatmul(ShaderEntry, [u32; 3], crate::kernels::matmul::RegisterTile),
    ScalarMatmul(
        ShaderEntry,
        crate::compile::WeightFormat,
        crate::codegen::ScalarMatmulShape,
    ),
    /// Schedule-template kernels, keyed by kernel content hash plus codegen
    /// flags. These are generated from a DAG rather than a shader group, so no
    /// `ShaderEntry` identifies them.
    Reduction {
        hash: u64,
        use_subgroups: bool,
        vec4: bool,
    },
    Pointwise {
        hash: u64,
        vec4: bool,
    },
    /// Attention specialization includes the head width and the scalar
    /// backward EPT cap. Both can differ between dispatches in one plan.
    /// For flash attention, the last flag permits storing Q and K tiles as
    /// f16 (V stays f32: a one-key row reproduces V, and an f16 value misses
    /// the strict bound; causal and unmasked forward share that rule). For
    /// `CachedBlockAttention` / `CachedBlockAttentionSplit`, the fourth flag
    /// selects packed-u32 F16 K/V cache reads and the fifth selects ring-buffer
    /// indexing.
    Attention(ShaderEntry, u32, Option<u32>, bool, bool),
    BlockAttention(ShaderEntry, AttentionParams),
    /// GEMV with a RmsNorm folded into its A operand, at a weight format
    /// and measured shape. Packing and width are part of the key so a Q4_0
    /// winner cannot be installed on an f32 fused GEMV of the same extents.
    GemvRmsNorm(
        ShaderEntry,
        crate::compile::WeightFormat,
        crate::codegen::GemvShape,
    ),
    /// The Q8_1-activation, integer-dot K-split GEMV at a measured shape,
    /// with the weight format selecting between the GGML Q4_0 and Meganeura
    /// Q8 kernels, and the trailing flag selecting fused Gate+Up SwiGLU.
    GemvIntDot(
        ShaderEntry,
        crate::compile::WeightFormat,
        crate::codegen::GemvShape,
        bool,
    ),
    /// Same, with the source RmsNorm folded into the prologue.
    GemvRmsNormIntDot(
        ShaderEntry,
        crate::compile::WeightFormat,
        crate::codegen::GemvShape,
        bool,
    ),
    /// Small-batch (`M` in `2..=8`) Q8_1-activation integer-dot matmul against
    /// GGML Q4_0 or Meganeura Q8 weights.
    SmallBatchIntDot(ShaderEntry, crate::compile::WeightFormat),
    /// A K-split GEMV at a measured workgroup width and reduction, for the
    /// weight format it reads. Every other axis of the GEMV family — fused
    /// add, transposed B, f16, block-packed — is already in the entry and
    /// the format, so the shape is the only thing this adds.
    Gemv(
        ShaderEntry,
        crate::compile::WeightFormat,
        crate::codegen::GemvShape,
    ),
    /// Non-f32 weight storage (f16, Q4, Q8) on non-product kernels (GEMV).
    Weight(ShaderEntry, crate::compile::WeightFormat),
    /// Cooperative-matrix implementation for non-product kernels (convolutions).
    Coop(ShaderEntry, crate::compile::WeightFormat),
    /// Same-A matmul pack (D1). The kind is part of the key so packs of the
    /// same arity on different tiles cannot share a pipeline.
    Horizontal(ShaderEntry, u32, HorizMatMulKind),
    SmallTile(ShaderEntry),
    /// The unmodified pipeline.
    Scalar(ShaderEntry),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum HorizMatMulKind {
    Scalar,
    /// The 32-wide scalar tile. A pack keeps its members' grid, so members
    /// that lowering sized for 32-wide tiles need the 32-wide kernel.
    SmallScalar,
    Coop,
}

fn horiz_kind(dispatch: &Dispatch) -> HorizMatMulKind {
    if dispatch.use_coop() {
        HorizMatMulKind::Coop
    } else if dispatch.use_small_tiles() {
        HorizMatMulKind::SmallScalar
    } else {
        HorizMatMulKind::Scalar
    }
}

impl Variant {
    /// The shader entry this pipeline was generated from. `None` for the
    /// schedule-template kernels, which have no entry of their own.
    fn entry(&self) -> Option<&ShaderEntry> {
        match *self {
            Variant::Reduction { .. } | Variant::Pointwise { .. } => None,
            Variant::Product(ref code) => Some(code.layout.entry_ref()),
            Variant::StoredGate(ref e, _)
            | Variant::WinogradTransform(ref e, _)
            | Variant::WinogradMatmul(ref e, _, _)
            | Variant::BlockAttention(ref e, _)
            | Variant::Attention(ref e, _, _, _, _)
            | Variant::CoopConv(ref e, _, _, _, _)
            | Variant::SpecializedConv(ref e, _, _, _)
            | Variant::RegisterConv(ref e, _, _)
            | Variant::RegisterMatmul(ref e, _, _)
            | Variant::ScalarMatmul(ref e, _, _)
            | Variant::GemvRmsNorm(ref e, _, _)
            | Variant::Gemv(ref e, _, _)
            | Variant::GemvIntDot(ref e, _, _, _)
            | Variant::SmallBatchIntDot(ref e, _)
            | Variant::GemvRmsNormIntDot(ref e, _, _, _)
            | Variant::Weight(ref e, _)
            | Variant::Coop(ref e, _)
            | Variant::Horizontal(ref e, _, _)
            | Variant::SmallTile(ref e)
            | Variant::Scalar(ref e) => Some(e),
        }
    }

    /// Name used by the profiler and by pipeline-statistics dumps.
    fn label(&self) -> String {
        match *self {
            Variant::Product(ref code) => code.label(),
            Variant::CoopConv(ref e, types, ref params, split, transposed) => {
                let split = if split { ":split-k" } else { "" };
                let wt = if transposed { ":wt" } else { "" };
                format!("{e:?}:checked-{types:?}-fixed-{params:?}{split}{wt}")
            }
            Variant::StoredGate(ref entry, storage) => format!("{entry:?}:store-{storage:?}"),
            Variant::WinogradTransform(ref entry, storage) => format!("{entry:?}:{storage:?}"),
            Variant::WinogradMatmul(ref entry, storage, tile) => {
                format!("{entry:?}:{storage:?}-{tile:?}")
            }
            Variant::ScalarMatmul(ref e, format, shape) => {
                format!("{e:?}:scalar-{format:?}-{shape:?}")
            }
            Variant::SpecializedConv(ref e, ref params, k_tile, interleave) => {
                format!("{e:?}:fixed-native-div-k{k_tile}-interleave{interleave}-{params:?}")
            }
            Variant::RegisterMatmul(ref e, mnk, tile) => {
                format!("{e:?}:register-r{}-t{}-{mnk:?}", tile.rows, tile.threads)
            }
            Variant::RegisterConv(ref e, ref params, block) => {
                format!(
                    "{e:?}:register-c{}-p{}-t{}-{params:?}",
                    block.channels, block.pixels, block.threads
                )
            }
            Variant::Reduction {
                hash,
                use_subgroups,
                vec4,
            } => {
                let sg = if use_subgroups { ":sg" } else { "" };
                let v4 = if vec4 { ":v4" } else { "" };
                format!("generated-reduction:{hash:016x}{sg}{v4}")
            }
            Variant::Pointwise { hash, vec4 } => {
                let v4 = if vec4 { ":v4" } else { "" };
                format!("generated-pointwise:{hash:016x}{v4}")
            }
            Variant::BlockAttention(ref e, p) => format!("{e:?}:block-{p:?}"),
            Variant::Attention(ref e, head_dim, ept, f16_flag, ring) => {
                let suffix = if f16_flag {
                    if matches!(
                        e,
                        ShaderEntry::CachedBlockAttention | ShaderEntry::CachedBlockAttentionSplit
                    ) {
                        ":f16-kv"
                    } else {
                        ":f16-tiles"
                    }
                } else {
                    ""
                };
                let ring_suffix = if ring { ":ring" } else { "" };
                format!("{e:?}:head-dim-{head_dim}:ept-{ept:?}{suffix}{ring_suffix}")
            }
            Variant::GemvRmsNorm(ref e, format, shape) => {
                format!("{e:?}:rmsnorm-{format:?}-{shape:?}")
            }
            Variant::GemvIntDot(ref e, format, shape, swiglu) => {
                let glu = if swiglu { "-swiglu" } else { "" };
                format!("{e:?}:gemv-intdot{glu}-{format:?}-{shape:?}")
            }
            Variant::SmallBatchIntDot(ref e, format) => {
                format!("{e:?}:small-batch-intdot-{format:?}")
            }
            Variant::GemvRmsNormIntDot(ref e, format, shape, swiglu) => {
                let glu = if swiglu { "-swiglu" } else { "" };
                format!("{e:?}:gemv-rmsnorm-intdot{glu}-{format:?}-{shape:?}")
            }
            Variant::Gemv(ref e, format, shape) => format!("{e:?}:gemv-{format:?}-{shape:?}"),
            Variant::Weight(ref e, format) => format!("{e:?}:weight-{format:?}"),
            Variant::Coop(ref e, crate::compile::WeightFormat::F32) => format!("{e:?}:cooperative"),
            Variant::Coop(ref e, format) => format!("{e:?}:cooperative-{format:?}-weights"),
            Variant::Horizontal(ref e, n, kind) => format!("{e:?}:horizontal-{n}-{kind:?}"),
            Variant::SmallTile(ref e) => format!("{e:?}:small-tile"),
            Variant::Scalar(ref e) => format!("{e:?}:scalar"),
        }
    }
}

/// A compiled pipeline, shared by the sessions on its context that need the
/// same generated code. The last user destroys it.
struct SharedPipeline {
    gpu: Arc<Gpu>,
    raw: blade_graphics::ComputePipeline,
    /// The code it was compiled from and the cooperative configuration that
    /// generated it, for [`Pipelines::assert_key_determines_code`].
    #[cfg(debug_assertions)]
    generated: (SharedPipelineKey, Option<crate::codegen::CoopConfig>),
}

impl Drop for SharedPipeline {
    fn drop(&mut self) {
        self.gpu.destroy_compute_pipeline(&mut self.raw);
    }
}

/// Exactly what compilation consumes, so a shared pipeline is the one
/// compiling this module would create. A live pipeline holds its context,
/// so the context address cannot be reused while an entry can upgrade.
#[derive(Clone, PartialEq, Eq, Hash)]
struct SharedPipelineKey {
    context: usize,
    entry_point: &'static str,
    layout: String,
    source: String,
}

impl SharedPipelineKey {
    /// The code `module` compiles to on `gpu` when it is entered at
    /// `entry_point`, bound through `layout` and held to
    /// `full_subgroup_size`.
    fn new(
        gpu: &Gpu,
        module: &crate::codegen::ShaderModule,
        layout: &blade_graphics::ShaderDataLayout,
        entry_point: &'static str,
        full_subgroup_size: Option<u32>,
    ) -> Self {
        Self {
            context: std::ptr::from_ref(gpu) as usize,
            entry_point,
            layout: format!("{:?}:sg={:?}", layout.bindings, full_subgroup_size),
            source: module.source.clone(),
        }
    }

    /// Where `other` first departs from this code, or `None` when a pipeline
    /// compiled from one runs the other.
    #[cfg(debug_assertions)]
    fn difference(&self, other: &Self) -> Option<String> {
        if self.context != other.context {
            return Some("they belong to different contexts".into());
        }
        if self.entry_point != other.entry_point {
            return Some(format!(
                "entry point `{}` became `{}`",
                self.entry_point, other.entry_point
            ));
        }
        if self.layout != other.layout {
            return Some(format!(
                "binding layout\n  {}\nbecame\n  {}",
                self.layout, other.layout
            ));
        }
        if self.source == other.source {
            return None;
        }
        let (mut mapped, mut reusing) = (self.source.lines(), other.source.lines());
        for line in 1.. {
            match (mapped.next(), reusing.next()) {
                (None, None) => break,
                (mapped, reusing) if mapped == reusing => {}
                (mapped, reusing) => {
                    return Some(format!(
                        "source line {line}\n  {}\nbecame\n  {}",
                        mapped.unwrap_or("<end of source>"),
                        reusing.unwrap_or("<end of source>"),
                    ));
                }
            }
        }
        Some("the source differs only in its line breaks".into())
    }
}

/// Live pipelines by generated code. Candidate sessions in a measured search
/// differ in a few dispatches, so most of their pipelines are already live in
/// the incumbent. Weak entries never extend a pipeline's lifetime.
#[derive(Default)]
struct SharedPipelines {
    live: HashMap<SharedPipelineKey, std::sync::Weak<SharedPipeline>>,
    prune_at: usize,
}

static SHARED_PIPELINES: std::sync::LazyLock<std::sync::Mutex<SharedPipelines>> =
    std::sync::LazyLock::new(Default::default);

impl SharedPipelines {
    fn get(key: &SharedPipelineKey) -> Option<Arc<SharedPipeline>> {
        let shared = SHARED_PIPELINES.lock().unwrap();
        shared.live.get(key).and_then(std::sync::Weak::upgrade)
    }

    fn insert(key: SharedPipelineKey, pipeline: &Arc<SharedPipeline>) {
        let mut shared = SHARED_PIPELINES.lock().unwrap();
        shared.live.insert(key, Arc::downgrade(pipeline));
        if shared.live.len() >= shared.prune_at {
            shared
                .live
                .retain(|_, pipeline| pipeline.strong_count() != 0);
            shared.prune_at = (2 * shared.live.len()).max(256);
        }
    }
}

struct Pipelines {
    map: HashMap<Variant, Arc<SharedPipeline>>,
    /// Resolved after compilation or tuning, never while recording a step.
    selected: Vec<(Variant, Arc<SharedPipeline>)>,
    /// Codegen knobs the plan was compiled with.
    knobs: crate::compile::TuningKnobs,
    /// Where to write every WGSL the pipeline layer compiles — [`SessionOptions::wgsl_dump_dir`].
    dump_dir: Option<String>,
    /// The dispatches behind `selected`, as [`Pipelines::select`] last
    /// checked them against their pipelines.
    #[cfg(debug_assertions)]
    checked: Vec<Dispatch>,
}

/// Types of checked dense and convolution kernels, including explicit BF16
/// convolution storage.
fn checked_matrix_types(dispatch: &Dispatch) -> Option<crate::codegen::MatrixTypes> {
    use crate::codegen::MatrixTypes;
    match (&dispatch.kernel, &dispatch.shader) {
        (&crate::compile::Kernel::WinogradMatmul { storage, .. }, _) => {
            Some(MatrixTypes::reduced(storage))
        }
        (&crate::compile::Kernel::CooperativeTyped { types, .. }, _) => Some(types),
        (
            &crate::compile::Kernel::CooperativeWorkgroup {
                types: Some(types), ..
            },
            _,
        ) => Some(types),
        (_, &ShaderEntry::Conv2dBF16 { output_bf16, .. }) => Some(MatrixTypes {
            output: if output_bf16 {
                crate::DType::BF16
            } else {
                crate::DType::F32
            },
            ..MatrixTypes::BF16
        }),
        _ => None,
    }
}

/// Reduced storage types, and the multiplication types of checked
/// cooperative products, that a plan needs from the device.
fn precision_requirements(dispatches: &[Dispatch]) -> (Vec<crate::DType>, Vec<crate::DType>) {
    use crate::DType;
    fn add(list: &mut Vec<DType>, ty: DType) {
        if ty != DType::F32 && !list.contains(&ty) {
            list.push(ty);
        }
    }
    let mut storage = Vec::new();
    let mut multiply = Vec::new();
    for dispatch in dispatches {
        if let Some(types) = checked_matrix_types(dispatch) {
            for ty in [types.a, types.b, types.multiply, types.output] {
                add(&mut storage, ty);
            }
            // An F32 multiplication still needs F32 cooperative matrices.
            if !multiply.contains(&types.multiply) {
                multiply.push(types.multiply);
            }
        }
        if let crate::compile::Kernel::WinogradTransform(ty) = dispatch.kernel {
            add(&mut storage, ty);
        }
        if matches!(
            &dispatch.shader,
            ShaderEntry::ToBF16 | ShaderEntry::FromBF16
        ) || dispatch.pointwise_storage.bf16_inputs != 0
            || dispatch.pointwise_storage.bf16_output
        {
            add(&mut storage, DType::BF16);
        }
        if dispatch.pointwise_storage.f16_output {
            add(&mut storage, DType::F16);
        }
    }
    (storage, multiply)
}

use crate::kernels::matmul::{checked_matrix_unsupported, cooperative_shapes};

const F16_SUBNORMALS_LOST: &str = "F16 matrix products require F16/F32 cooperative matrices that keep subnormal F16 operands; this device flushes them";

/// Whether `gpu` runs explicit checked cooperative products that multiply in
/// `multiply`: native storage, an implemented tile shape and, for F16, kept
/// subnormal operands. Session construction rejects such plans otherwise.
/// Native arithmetic uses implementation-dependent internal precision, not
/// bit-exact scalar F32 FMA semantics. See [`crate::reference::native_matrix`]
/// for the validation budget; this capability probe is not an exhaustive
/// numerical qualification for arbitrary inputs.
pub fn typed_matrix_supported(gpu: &Arc<Gpu>, multiply: crate::DType) -> bool {
    let capabilities = gpu.capabilities();
    let storage = match multiply {
        crate::DType::BF16 => capabilities.shader_bfloat16,
        crate::DType::F16 => capabilities.shader_float16,
        _ => true,
    };
    storage
        && crate::codegen::checked_cooperative_shape(cooperative_shapes(
            &capabilities.cooperative_matrix,
            multiply,
        ))
        .is_some()
        && (multiply != crate::DType::F16 || f16_subnormals_qualified(gpu))
}

/// Whether the checked F16 product keeps subnormal operands on this device,
/// once per context. The F16 storage contract includes them (2^-24 to 2^-14),
/// but a listed tile shape does not promise them: some drivers flush them in
/// cooperative products unless the shader requests denormal preservation.
fn f16_subnormals_qualified(gpu: &Arc<Gpu>) -> bool {
    static PROBES: ContextProbes<()> = std::sync::Mutex::new(Vec::new());
    qualified_once(&PROBES, gpu, (), || test_f16_subnormal_products(gpu))
}

/// Answers of one qualification probe, per live context and probe key.
/// A listed `Weak` keeps its context address from being reused.
type ContextProbes<K> = std::sync::Mutex<Vec<(std::sync::Weak<Gpu>, K, bool)>>;

/// The recorded answer for `gpu` and `key`, or the answer of `run`, recorded
/// for later calls. Entries of dropped contexts are pruned first.
fn qualified_once<K: Copy + PartialEq>(
    probes: &ContextProbes<K>,
    gpu: &Arc<Gpu>,
    key: K,
    run: impl FnOnce() -> bool,
) -> bool {
    let mut probes = probes.lock().unwrap();
    probes.retain(|entry| entry.0.strong_count() != 0);
    if let Some(entry) = probes
        .iter()
        .find(|entry| std::ptr::eq(entry.0.as_ptr(), Arc::as_ptr(gpu)) && entry.1 == key)
    {
        return entry.2;
    }
    let qualified = run();
    probes.push((Arc::downgrade(gpu), key, qualified));
    qualified
}

/// One dispatch of a MatMul-layout kernel on scratch buffers, run by a
/// qualification probe.
struct MatMulProbe<'a> {
    /// Pipeline label.
    pipeline: &'static str,
    /// Command encoder and compute pass label.
    pass: &'static str,
    /// Labels of the A, B and C buffers.
    buffers: [&'static str; 3],
    /// Raw contents of A and B.
    a: &'a [u8],
    b: &'a [u8],
    /// Initial value of every element of C, which holds `m * n` F32 values.
    c_fill: f32,
    params: MatMulParams,
    groups: [u32; 3],
}

/// Compile `module`, run `probe` once and read C back. `None` if the shader
/// is rejected, which is logged as "`kind` shader rejected", or if the device
/// does not report the run finished.
fn run_matmul_probe(
    gpu: &Gpu,
    module: crate::codegen::ShaderModule,
    kind: &str,
    probe: MatMulProbe<'_>,
) -> Option<Vec<f32>> {
    use blade_graphics as bg;

    let full_subgroup_size = match required_full_subgroup_size(&gpu.capabilities(), module.subgroup)
    {
        Ok(size) => size,
        Err(error) => {
            log::warn!("{kind} shader rejected: {error}");
            return None;
        }
    };
    let shader = match create_gen_shader(gpu, module) {
        Ok(shader) => shader,
        Err(error) => {
            log::warn!("{kind} shader rejected: {error}");
            return None;
        }
    };
    let layout = shader_data_layout(&ShaderEntry::MatMul);
    let mut pipeline = create_profiled_pipeline_with_subgroup(
        gpu,
        probe.pipeline.to_string(),
        &layout,
        shader.at("main"),
        full_subgroup_size,
    );
    let len = (probe.params.m * probe.params.n) as usize;
    let buffer = |name, bytes: usize| {
        gpu.create_buffer(bg::BufferDesc {
            name,
            size: bytes as u64,
            memory: bg::Memory::Shared,
        })
    };
    let a_buf = buffer(probe.buffers[0], probe.a.len());
    let b_buf = buffer(probe.buffers[1], probe.b.len());
    let c_buf = buffer(probe.buffers[2], len * 4);
    // Shared memory can be uncached or write-combined for the host, which
    // makes every read slow: fill the inputs, never read them back.
    unsafe {
        std::slice::from_raw_parts_mut(a_buf.data(), probe.a.len()).copy_from_slice(probe.a);
        std::slice::from_raw_parts_mut(b_buf.data(), probe.b.len()).copy_from_slice(probe.b);
        std::slice::from_raw_parts_mut(c_buf.data() as *mut f32, len).fill(probe.c_fill);
    }
    let mut encoder = gpu.create_command_encoder(bg::CommandEncoderDesc {
        name: probe.pass,
        buffer_count: 2,
        manual_barriers: false,
    });
    encoder.start();
    {
        let mut pass = encoder.compute(probe.pass);
        let mut pc = pass.with(&pipeline);
        pc.bind(
            0,
            &MatMulData {
                matrix_a: a_buf.at(0),
                matrix_b: b_buf.at(0),
                matrix_c: c_buf.at(0),
                params: probe.params,
            },
        );
        pc.dispatch(probe.groups);
    }
    let sync = gpu.submit(&mut encoder);
    // A standalone scratch submission with no session behind it: nothing
    // is profiling it, so it asks for no timestamps. C is the kernel's
    // answer only if the submission finished.
    let result = match completed(gpu.wait_for(&sync, !0), kind) {
        Ok(()) => {
            Some(unsafe { std::slice::from_raw_parts(c_buf.data() as *const f32, len).to_vec() })
        }
        Err(error) => {
            log::warn!("{error}");
            None
        }
    };
    gpu.destroy_command_encoder(&mut encoder);
    gpu.destroy_compute_pipeline(&mut pipeline);
    gpu.destroy_buffer(a_buf);
    gpu.destroy_buffer(b_buf);
    gpu.destroy_buffer(c_buf);
    result
}

/// The first element of a probe's `result` that is not within `tolerance`
/// of `expected`. An element that is NaN or infinite is never within it.
fn first_probe_mismatch(result: &[f32], expected: &[f32], tolerance: f32) -> Option<usize> {
    let compared = result.len().min(expected.len());
    result
        .iter()
        .zip(expected)
        .position(|(got, want)| {
            // NaN compares false to everything, so ask what passes.
            let agrees = (got - want).abs() <= tolerance;
            !agrees
        })
        // A result of another length has an element with nothing to agree with.
        .or((result.len() != expected.len()).then_some(compared))
}

/// One 32x32 output block over two K steps. A mixes subnormal (2^-15 and
/// 3 * 2^-24) and normal (2^-10) F16 values, B holds small integers, and
/// every product and partial sum is exact in F32, so any accumulation order
/// must reproduce `expected` exactly. Returns (m, n, k), A, B and `expected`.
fn f16_subnormal_probe() -> ([usize; 3], Vec<f32>, Vec<f32>, Vec<f32>) {
    let (m, n, k) = (32, 32, 64);
    let values = [2.0f32.powi(-15), 3.0 * 2.0f32.powi(-24), 2.0f32.powi(-10)];
    let a: Vec<f32> = (0..m * k)
        .map(|i| values[(i / k * 7 + i % k) % 3])
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| ((i / n + 2 * (i % n)) % 4 + 1) as f32)
        .collect();
    let expected = (0..m * n)
        .map(|index| {
            let (row, col) = (index / n, index % n);
            (0..k)
                .map(|p| f64::from(a[row * k + p]) * f64::from(b[p * n + col]))
                .sum::<f64>() as f32
        })
        .collect();
    ([m, n, k], a, b, expected)
}

fn test_f16_subnormal_products(gpu: &Gpu) -> bool {
    use crate::codegen::{MatrixTypes, ShaderGroup};

    let Some(shape) = crate::codegen::checked_cooperative_shape(
        &gpu.capabilities().cooperative_matrix.f16_f32_shapes,
    ) else {
        return false;
    };
    let ([m, n, k], a, b, expected) = f16_subnormal_probe();
    let types = MatrixTypes::reduced(crate::DType::F16);
    let module = crate::codegen::generate_module_coop_typed_with_layout(
        ShaderGroup::MatMul,
        types,
        shape,
        crate::codegen::TypedMatmulLayout::for_product(
            types,
            false,
            [m as u32, n as u32, k as u32],
        ),
    );
    let half = |values: &[f32]| -> Vec<u16> {
        values
            .iter()
            .map(|&value| half::f16::from_f32(value).to_bits())
            .collect()
    };
    let (a, b) = (half(&a), half(&b));
    let probe = MatMulProbe {
        pipeline: "typed_f16_probe",
        pass: "typed_f16_probe",
        buffers: ["typed_probe_a", "typed_probe_b", "typed_probe_c"],
        a: bytemuck::cast_slice(&a),
        b: bytemuck::cast_slice(&b),
        // NaN outputs expose a kernel that did not store.
        c_fill: f32::NAN,
        // The fourth word is the K partition count.
        params: MatMulParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            _pad: 1,
        },
        groups: [1, 1, 1],
    };
    let Some(result) = run_matmul_probe(gpu, module, "typed F16 matmul", probe) else {
        return false;
    };
    let qualified = result == expected;
    if !qualified {
        log::warn!(
            "typed F16 matmul lost subnormal operands: {} instead of {}",
            result[0],
            expected[0]
        );
    }
    qualified
}

fn validate_precision_plan(gpu: &Arc<Gpu>, plan: &ExecutionPlan) {
    let (storage, multiply) = precision_requirements(&plan.dispatches);
    let capabilities = gpu.capabilities();
    for ty in storage {
        let supported = match ty {
            crate::DType::BF16 => capabilities.shader_bfloat16,
            crate::DType::F16 => capabilities.shader_float16,
            _ => true,
        };
        assert!(
            supported,
            "selected plan requires native {ty:?} shader support, but this device does not expose it"
        );
    }
    for ty in multiply {
        assert!(
            crate::codegen::checked_cooperative_shape(cooperative_shapes(
                &capabilities.cooperative_matrix,
                ty
            ))
            .is_some(),
            "{}",
            checked_matrix_unsupported(ty)
        );
        // A tile shape does not promise the F16 contract's subnormal operands.
        if ty == crate::DType::F16 {
            assert!(f16_subnormals_qualified(gpu), "{F16_SUBNORMALS_LOST}");
        }
    }
}

#[cfg(test)]
mod precision_requirement_tests {
    use super::{Dispatch, ShaderEntry, precision_requirements, select_variants};
    use crate::{
        DType, Graph,
        codegen::{CoopConfig, MatrixTypes},
        compile::{self, Kernel},
    };

    /// An observation the device did not deliver is not a result. A probe
    /// lane that is NaN or infinite fails like one that is too far off, and
    /// a wait confirms its work only when the device reports it finished.
    #[test]
    fn failed_observations_do_not_pass() {
        let expected = [1.0f32, -2.0, 3.0, 0.5];
        assert_eq!(super::first_probe_mismatch(&expected, &expected, 0.1), None);
        assert_eq!(
            super::first_probe_mismatch(&expected[..3], &expected, 0.1),
            Some(3)
        );
        assert_eq!(
            super::first_probe_mismatch(&[1.05, -2.0, 3.0, 0.45], &expected, 0.1),
            None
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 3.5] {
            let mut result = expected;
            result[2] = bad;
            assert_eq!(
                super::first_probe_mismatch(&result, &expected, 0.1),
                Some(2),
                "{bad}"
            );
        }

        assert_eq!(super::completed(Ok(true), "step"), Ok(()));
        assert_eq!(
            super::completed(Ok(false), "step").unwrap_err(),
            "step GPU wait did not complete"
        );
        for error in [
            blade_graphics::DeviceError::DeviceLost,
            blade_graphics::DeviceError::OutOfMemory,
        ] {
            let message = super::completed(Err(error), "step").unwrap_err();
            assert!(message.starts_with("step GPU wait failed"), "{message}");
        }
    }

    #[test]
    fn f16_subnormal_probe_is_exact_and_sensitive() {
        let ([m, n, k], a, b, expected) = super::f16_subnormal_probe();
        assert_eq!(expected.len(), m * n);
        let smallest_normal = 2.0f32.powi(-14);
        for &value in a.iter().chain(&b) {
            assert_eq!(half::f16::from_f32(value).to_f32(), value);
        }
        for (index, &want) in expected.iter().enumerate() {
            let (row, col) = (index / n, index % n);
            let term = |p: usize| a[row * k + p] * b[p * n + col];
            // Any F32 accumulation order reproduces the exact result...
            assert_eq!((0..k).map(term).sum::<f32>(), want);
            assert_eq!((0..k).rev().map(term).sum::<f32>(), want);
            // ...and flushing the subnormal operands changes every output.
            let flushed: f32 = (0..k)
                .filter(|&p| a[row * k + p] >= smallest_normal)
                .map(term)
                .sum();
            assert_ne!(flushed, want);
        }
    }

    #[test]
    fn distinguishes_storage_from_cooperative_products() {
        let typed = |types| Dispatch {
            shader: ShaderEntry::MatMul,
            kernel: Kernel::CooperativeTyped {
                types,
                splits: 1,
                specialize: false,
            },
            ..Default::default()
        };
        assert_eq!(
            precision_requirements(&[Dispatch::default()]),
            (vec![], vec![])
        );
        assert_eq!(
            precision_requirements(&[Dispatch {
                shader: ShaderEntry::ToBF16,
                ..Default::default()
            }]),
            (vec![DType::BF16], vec![])
        );
        assert_eq!(
            precision_requirements(&[typed(MatrixTypes::BF16)]),
            (vec![DType::BF16], vec![DType::BF16])
        );
        assert_eq!(
            precision_requirements(&[typed(MatrixTypes {
                output: DType::BF16,
                ..MatrixTypes::reduced(DType::F16)
            })]),
            (vec![DType::F16, DType::BF16], vec![DType::F16])
        );
        // F32 storage still needs F32 cooperative matrices.
        assert_eq!(
            precision_requirements(&[typed(MatrixTypes::reduced(DType::F32))]),
            (vec![], vec![DType::F32])
        );
        assert_eq!(
            precision_requirements(&[Dispatch {
                shader: ShaderEntry::Conv2dBF16 {
                    kernel_h: 3,
                    kernel_w: 3,
                    stride: 1,
                    output_bf16: false,
                },
                ..Default::default()
            }]),
            (vec![DType::BF16], vec![DType::BF16])
        );
        let mut pointwise = Dispatch::default();
        pointwise.pointwise_storage.f16_output = true;
        assert_eq!(
            precision_requirements(&[pointwise]),
            (vec![DType::F16], vec![])
        );
        let mut pointwise = Dispatch::default();
        pointwise.pointwise_storage.bf16_output = true;
        assert_eq!(
            precision_requirements(&[pointwise]),
            (vec![DType::BF16], vec![])
        );
    }

    #[test]
    fn bf16_storage_survives_matrix_selection_and_tuning() {
        for [m, n, k] in [[3, 7, 5], [128, 256, 2560], [1024, 1024, 64]] {
            let mut graph = Graph::new();
            let a = graph.input("a", &[m, k]);
            let b = graph.parameter("b", &[k, n]);
            let a = graph.to_bf16(a);
            let b = graph.to_bf16(b);
            let product = graph.matmul(a, b);
            let rounded = graph.to_bf16(product);
            let output = graph.from_bf16(rounded);
            graph.set_outputs(vec![output]);
            // Storage, not a schedule lock, keeps the typed kernel.
            let plan = compile::compile(&graph);
            assert!(plan.dispatches.iter().all(|d| !d.schedule_locked));
            let product = plan
                .dispatches
                .iter()
                .find(|d| matches!(d.kernel, Kernel::CooperativeTyped { .. }))
                .unwrap();
            let Kernel::CooperativeTyped {
                types,
                splits,
                specialize: false,
            } = product.kernel
            else {
                unreachable!()
            };
            assert!(product.use_coop());
            assert_eq!(product.shader, ShaderEntry::MatMul);
            assert_eq!(
                precision_requirements(&plan.dispatches),
                (vec![DType::BF16], vec![DType::BF16])
            );
            for config in [
                None,
                Some(CoopConfig::square(8, false)),
                Some(CoopConfig::square(16, false)),
                Some(CoopConfig::square(16, true)),
            ] {
                for allow_raw_f16 in [false, true] {
                    let mut selected = plan.clone();
                    select_variants(&mut selected, config.as_ref(), true, allow_raw_f16);
                    assert_eq!(
                        selected, plan,
                        "BF16 buffers and kernels must retain their precision"
                    );
                    // Tuning keeps the types in the class key while varying
                    // tile geometry and the K partition count.
                    let class = crate::tune::TuneClass::from_dispatch(product, config.as_ref())
                        .expect("typed products are tunable");
                    assert_eq!(class.matrix_types, Some(types));
                    let initial =
                        crate::tune::MatmulTile::selected(product, config.as_ref()).unwrap();
                    assert_eq!(
                        initial,
                        crate::tune::MatmulTile::CooperativeChecked {
                            splits,
                            specialize: false
                        }
                    );
                    let mut class = class;
                    class.binding_bytes = initial.buffer_sizes(&class).unwrap();
                    assert!(class.challengers(initial, config.as_ref(), &[]).iter().all(
                        |tile| matches!(
                            tile,
                            crate::tune::MatmulTile::CooperativeChecked { .. }
                                | crate::tune::MatmulTile::CooperativeWorkgroup { .. }
                        )
                    ));
                }
            }
        }
    }
}

/// Turn generated WGSL into a Blade shader.
fn create_gen_shader(
    gpu: &Gpu,
    module: crate::codegen::ShaderModule,
) -> Result<blade_graphics::Shader, String> {
    let _span = tracing::info_span!("naga_parse", source_bytes = module.source.len()).entered();
    gpu.try_create_shader(blade_graphics::ShaderDesc {
        source: &module.source,
        naga_module: None,
    })
    .map_err(|error| error.to_string())
}

/// Resolve the explicit subgroup requirement carried by a generated
/// [`crate::codegen::ShaderModule`] against the device's full-subgroup
/// capabilities.
///
/// Shaders with `req.size > 0` hardcode that exact subgroup width in WGSL
/// (for example `subgroup-matmul`) and always pin `required_full_subgroup_size`
/// when the device supports it; if the device cannot pin `req.size` and is not
/// fixed at `req.size`, this returns `Err` rather than launching a kernel built
/// for another subgroup width. Shaders with `req.size == 0` adapt to
/// `@builtin(subgroup_size)` dynamically: they pin `caps.subgroup_size` on
/// fixed-width devices (`min_size == max_size`, such as NVIDIA/Metal) so every
/// subgroup is full, but return `Ok(None)` on variable-width devices
/// (`min_size != max_size`, such as Intel Xe2 `[16, 32]`) because Vulkan's
/// `requiredSubgroupSize` overrides the driver's register-pressure heuristic
/// and can force SIMD32 spilling on register-heavy kernels like FlashAttention
/// backward.
fn required_full_subgroup_size(
    caps: &blade_graphics::Capabilities,
    req: Option<crate::codegen::SubgroupRequirement>,
) -> Result<Option<u32>, String> {
    let Some(req) = req else {
        return Ok(None);
    };
    if req.size == 0 {
        let Some(fs) = caps.full_subgroups else {
            return Ok(None);
        };
        if fs.min_size != fs.max_size || caps.subgroup_size == 0 {
            return Ok(None);
        }
        return Ok(fs
            .supports(caps.subgroup_size, req.workgroup_size)
            .then_some(caps.subgroup_size));
    }
    if let Some(fs) = caps.full_subgroups
        && fs.supports(req.size, req.workgroup_size)
    {
        return Ok(Some(req.size));
    }
    // Backends that report neither `subgroup_size` nor `full_subgroups` (for
    // example Metal on GPUs before Apple7, which still run 32-lane
    // simdgroups) rely on `checked_subgroup_kernel_width(0) == 32`. Apple7
    // and later report both, as 32.
    if (caps.subgroup_size == req.size
        || (caps.subgroup_size == 0 && caps.full_subgroups.is_none()))
        && caps
            .full_subgroups
            .is_none_or(|fs| fs.min_size == fs.max_size)
    {
        return Ok(None);
    }
    Err(format!(
        "shader requires exact subgroup width {}, but device reports subgroup_size={} and full_subgroups={:?}",
        req.size, caps.subgroup_size, caps.full_subgroups
    ))
}

fn create_profiled_pipeline(
    gpu: &Gpu,
    name: String,
    layout: &blade_graphics::ShaderDataLayout,
    compute: blade_graphics::ShaderFunction<'_>,
) -> blade_graphics::ComputePipeline {
    create_profiled_pipeline_with_subgroup(gpu, name, layout, compute, None)
}

fn create_profiled_pipeline_with_subgroup(
    gpu: &Gpu,
    name: String,
    layout: &blade_graphics::ShaderDataLayout,
    compute: blade_graphics::ShaderFunction<'_>,
    full_subgroup_size: Option<u32>,
) -> blade_graphics::ComputePipeline {
    let _span = tracing::info_span!(
        "pipeline",
        name = %name,
        trace_min_duration_us = 1_000u64,
    )
    .entered();
    gpu.create_compute_pipeline(blade_graphics::ComputePipelineDesc {
        name: &name,
        data_layouts: &[layout],
        compute,
        full_subgroup_size,
    })
}

impl Pipelines {
    fn new(
        gpu: &Arc<Gpu>,
        plan: &ExecutionPlan,
        coop_config: Option<&crate::codegen::CoopConfig>,
        wgsl_dump_dir: Option<&str>,
    ) -> Self {
        validate_precision_plan(gpu, plan);
        let capabilities = gpu.capabilities();
        let mut pipelines = Self {
            map: HashMap::new(),
            selected: Vec::new(),
            knobs: plan.knobs,
            dump_dir: wgsl_dump_dir.map(str::to_string),
            #[cfg(debug_assertions)]
            checked: Vec::new(),
        };
        let optimizer: Vec<Dispatch> = if plan.param_grad_pairs.is_empty() {
            Vec::new()
        } else {
            [
                ShaderEntry::SgdUpdate,
                ShaderEntry::AdamUpdate,
                ShaderEntry::GradClipNormSq,
                ShaderEntry::GradClipScale,
                ShaderEntry::AdaptiveGradClip,
                ShaderEntry::GradAccum,
            ]
            .into_iter()
            .map(|shader| Dispatch {
                shader,
                ..Default::default()
            })
            .collect()
        };
        // One job per distinct implementation, in plan order.
        let mut jobs = Vec::new();
        let mut keys = std::collections::HashSet::new();
        for (dispatch, coop) in plan
            .dispatches
            .iter()
            .map(|dispatch| (dispatch, coop_config))
            .chain(optimizer.iter().map(|dispatch| (dispatch, None)))
        {
            let key = Self::key(dispatch, &capabilities);
            if keys.insert(key.clone()) {
                jobs.push((key, dispatch, coop));
            }
        }
        let compiled = Self::compile_all(gpu, plan.knobs, wgsl_dump_dir, &jobs, None);
        for ((key, dispatch, _), pipeline) in jobs.into_iter().zip(compiled) {
            let pipeline = pipeline
                .expect("unbounded compilation runs every job")
                .unwrap_or_else(|error| {
                    if optimizer.iter().any(|d| std::ptr::eq(d, dispatch)) {
                        panic!("optimizer shader was rejected: {error}")
                    } else {
                        panic!("selected shader was rejected: {error}")
                    }
                });
            pipelines.map.insert(key, pipeline);
        }
        pipelines.select(&plan.dispatches, gpu);
        pipelines
    }

    /// Compile on worker threads. A driver can spend tens of milliseconds on
    /// one pipeline and a plan has hundreds; Blade's context is thread-safe.
    /// With a search budget, unstarted jobs return None after it expires.
    /// Already-running driver calls (at most one per worker) must finish.
    #[allow(clippy::type_complexity)]
    fn compile_all(
        gpu: &Arc<Gpu>,
        knobs: crate::compile::TuningKnobs,
        dump_dir: Option<&str>,
        jobs: &[(Variant, &Dispatch, Option<&crate::codegen::CoopConfig>)],
        budget: Option<(std::time::Instant, std::time::Duration)>,
    ) -> Vec<Option<Result<Arc<SharedPipeline>, String>>> {
        let compile = |&(ref key, dispatch, coop): &(Variant, &Dispatch, _)| {
            if budget.is_some_and(|(start, limit)| start.elapsed() >= limit) {
                None
            } else {
                Some(Self::compile(gpu, knobs, dump_dir, dispatch, key, coop))
            }
        };
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(8)
            .min(jobs.len());
        if workers <= 1 {
            return jobs.iter().map(compile).collect();
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let span = tracing::Span::current();
        let mut results: Vec<_> = jobs.iter().map(|_| None).collect();
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let _span = span.enter();
                        let mut compiled = Vec::new();
                        loop {
                            let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(job) = jobs.get(index) else {
                                break compiled;
                            };
                            compiled.push((index, compile(job)));
                        }
                    })
                })
                .collect();
            for worker in workers {
                let compiled = worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                for (index, result) in compiled {
                    results[index] = result;
                }
            }
        });
        results
    }

    fn prepare(
        &mut self,
        gpu: &Arc<Gpu>,
        dispatch: &Dispatch,
        coop_config: Option<&crate::codegen::CoopConfig>,
    ) -> Result<(), String> {
        let key = Self::key(dispatch, &gpu.capabilities());
        if self.map.contains_key(&key) {
            #[cfg(debug_assertions)]
            Self::assert_key_determines_code(
                gpu,
                self.knobs,
                dispatch,
                &key,
                coop_config,
                &self.map[&key],
            );
            return Ok(());
        }
        let pipeline = Self::compile(
            gpu,
            self.knobs,
            self.dump_dir.as_deref(),
            dispatch,
            &key,
            coop_config,
        )?;
        self.map.insert(key, pipeline);
        Ok(())
    }

    /// Generate `dispatch`'s implementation `key` and return its pipeline,
    /// shared with any live session on `gpu` that generated the same code.
    fn compile(
        gpu: &Arc<Gpu>,
        knobs: crate::compile::TuningKnobs,
        dump_dir: Option<&str>,
        dispatch: &Dispatch,
        key: &Variant,
        coop_config: Option<&crate::codegen::CoopConfig>,
    ) -> Result<Arc<SharedPipeline>, String> {
        let (module, layout, entry_point) = Self::generate(gpu, knobs, dispatch, key, coop_config)?;
        // Every module a session compiles — the standard, coop, weighted,
        // epilogue-fused and scheduled forms alike — passes through here, so
        // the dump sees exactly what a plan would run, shared or not.
        if let Some(dir) = dump_dir {
            module.dump(dir);
        }
        let full_subgroup_size = required_full_subgroup_size(&gpu.capabilities(), module.subgroup)?;
        let shared_key =
            SharedPipelineKey::new(gpu, &module, &layout, entry_point, full_subgroup_size);
        if let Some(pipeline) = SharedPipelines::get(&shared_key) {
            return Ok(pipeline);
        }
        let shader = create_gen_shader(gpu, module)?;
        let pipeline = Arc::new(SharedPipeline {
            gpu: Arc::clone(gpu),
            raw: create_profiled_pipeline_with_subgroup(
                gpu,
                key.label(),
                &layout,
                shader.at(entry_point),
                full_subgroup_size,
            ),
            #[cfg(debug_assertions)]
            generated: (shared_key.clone(), coop_config.copied()),
        });
        SharedPipelines::insert(shared_key, &pipeline);
        Ok(pipeline)
    }

    /// The module of `dispatch`'s implementation `key`, with the entry point
    /// and the layout it is bound through.
    fn generate(
        gpu: &Gpu,
        knobs: crate::compile::TuningKnobs,
        dispatch: &Dispatch,
        key: &Variant,
        coop_config: Option<&crate::codegen::CoopConfig>,
    ) -> Result<
        (
            crate::codegen::ShaderModule,
            blade_graphics::ShaderDataLayout,
            &'static str,
        ),
        String,
    > {
        use crate::codegen::ShaderGroup;
        let capabilities = gpu.capabilities();
        let base_matmul_knobs = crate::codegen::MatmulKnobs {
            k_stage: knobs.matmul_k_stage,
            interleave_columns: knobs.matmul_interleave_columns,
            integer_dot: capabilities.shader_integer_dot_product,
            unroll_k: false,
            vector_fragments: false,
        };
        if let Variant::Product(ref code) = *key {
            crate::kernels::matmul::validate_dispatch(dispatch, code, &capabilities)?;
            return crate::kernels::matmul::module(
                code,
                &crate::kernels::matmul::CodeTarget {
                    capabilities: &capabilities,
                    knobs: base_matmul_knobs,
                    cooperative: coop_config.copied(),
                },
            );
        }
        let mut matmul_knobs = base_matmul_knobs;
        if let Some(shape) = dispatch.scalar_matmul() {
            let limit = capabilities.max_compute_shared_memory_size;
            if limit != 0 && shape.shared_bytes() > limit {
                return Err(format!(
                    "scalar tile requires {} shared bytes, device limit is {limit}",
                    shape.shared_bytes()
                ));
            }
            matmul_knobs.k_stage = shape.k_stage;
            matmul_knobs.interleave_columns = shape.interleave_columns;
            matmul_knobs.unroll_k = shape.unroll_k;
            matmul_knobs.vector_fragments = shape.vector_fragments;
        }
        let group = dispatch.shader.shader_group();
        let typed_shape = |multiply| {
            crate::codegen::checked_cooperative_shape(cooperative_shapes(
                &capabilities.cooperative_matrix,
                multiply,
            ))
            .ok_or_else(|| checked_matrix_unsupported(multiply))
        };
        let mut layout = shader_data_layout(&dispatch.shader);
        let mut entry_point = dispatch.shader.entry_point();
        let cooperative =
            || *coop_config.expect("cooperative dispatch needs a qualified device configuration");
        let module = match *key {
            Variant::Product(_) => unreachable!(),
            Variant::StoredGate(_, output) => crate::codegen::generate_gated_module(output),
            Variant::WinogradTransform(_, storage) => {
                crate::codegen::winograd::transform(group, storage)
            }
            Variant::WinogradMatmul(_, storage, tile) => crate::codegen::winograd::matmul(
                storage,
                typed_shape(storage)?,
                tile,
                capabilities.subgroup_size,
            ),
            Variant::CoopConv(
                ShaderEntry::Conv2dGradWeightGemm | ShaderEntry::Conv2dGradWeightGemmSplit,
                types,
                ref params,
                _,
                _,
            ) => crate::codegen::generate_subgroup_weight_grad(
                types,
                typed_shape(types.multiply)?,
                capabilities.subgroup_size,
                params,
            )
            .ok_or("subgroup-tiled weight gradients need supported cooperative matrices")?,
            Variant::CoopConv(
                ShaderEntry::Conv2dGradInputGemmCoopGen(_, _, stride),
                types,
                ref params,
                _,
                transposed,
            ) if stride > 1 => crate::codegen::generate_subgroup_phased_grad_input(
                types,
                typed_shape(types.multiply)?,
                capabilities.subgroup_size,
                params,
                transposed,
            )
            .ok_or("phased input gradients need supported cooperative matrices and whole phases")?,
            Variant::CoopConv(ref entry, types, ref params, split, _) => {
                let group = match *entry {
                    ShaderEntry::Conv2dGemmCoopGen(kernel_h, kernel_w, stride) => {
                        ShaderGroup::Conv2dChecked {
                            kernel_h,
                            kernel_w,
                            stride,
                        }
                    }
                    ShaderEntry::Conv2dGradInputGemmCoopGen(1, 1, 1) => {
                        ShaderGroup::Conv2dPointwiseGradInput
                    }
                    _ => unreachable!(),
                };
                crate::codegen::generate_checked_conv(
                    group,
                    types,
                    typed_shape(types.multiply)?,
                    params,
                    capabilities.subgroup_size,
                    split,
                )
            }
            Variant::Scalar(_) => match group {
                ShaderGroup::Conv2dBF16 { .. } => {
                    let types = checked_matrix_types(dispatch).expect("BF16 convolution types");
                    crate::codegen::generate_module_coop_typed_with_subgroup(
                        group,
                        types,
                        typed_shape(types.multiply)?,
                        Default::default(),
                        capabilities.subgroup_size,
                    )
                }
                // Subgroup sums where the device has subgroups: two barriers
                // a reduction where the shared-memory tree takes eight.
                crate::codegen::ShaderGroup::LayerNorm if capabilities.subgroup_size > 0 => {
                    crate::codegen::generate_layer_norm_subgroup()
                }
                _ => crate::codegen::generate_module(group, matmul_knobs),
            },
            Variant::SmallTile(_) => crate::codegen::generate_module_small(group, matmul_knobs),
            Variant::Weight(_, format) => {
                crate::codegen::generate_module_weighted(group, format, matmul_knobs)
            }
            Variant::ScalarMatmul(_, _, shape) => tuning::tile_module(
                dispatch,
                crate::tune::MatmulTile::Scalar(shape),
                matmul_knobs,
                &capabilities,
            ),
            Variant::RegisterConv(_, ref params, block) => {
                crate::codegen::generate_register_conv(params, block)
            }
            Variant::RegisterMatmul(ref entry, mnk, tile) => {
                let layout =
                    crate::kernels::matmul::Layout::from_entry(entry).unwrap_or(match *entry {
                        ShaderEntry::BatchMatMulAdd => crate::kernels::matmul::Layout::PlainAdd,
                        ShaderEntry::BatchMatMulAT => crate::kernels::matmul::Layout::TransposedA,
                        ShaderEntry::BatchMatMulATAdd => {
                            crate::kernels::matmul::Layout::TransposedAAdd
                        }
                        ShaderEntry::BatchMatMulBT => crate::kernels::matmul::Layout::TransposedB,
                        ShaderEntry::BatchMatMulBTAdd => {
                            crate::kernels::matmul::Layout::TransposedBAdd
                        }
                        _ => crate::kernels::matmul::Layout::Plain,
                    });
                let bindings = if matches!(
                    entry.shader_group(),
                    crate::codegen::ShaderGroup::MatMul
                        | crate::codegen::ShaderGroup::MatMulAdd
                        | crate::codegen::ShaderGroup::MatMulAT
                        | crate::codegen::ShaderGroup::MatMulATAdd
                        | crate::codegen::ShaderGroup::MatMulBT
                        | crate::codegen::ShaderGroup::MatMulBTAdd
                        | crate::codegen::ShaderGroup::BatchMatMul
                        | crate::codegen::ShaderGroup::BatchMatMulAdd
                        | crate::codegen::ShaderGroup::BatchMatMulAT
                        | crate::codegen::ShaderGroup::BatchMatMulATAdd
                        | crate::codegen::ShaderGroup::BatchMatMulBT
                        | crate::codegen::ShaderGroup::BatchMatMulBTAdd
                ) {
                    crate::codegen::ProductBindings::Matmul
                } else {
                    crate::codegen::ProductBindings::Conv
                };
                crate::codegen::generate_register_matmul(mnk, tile, layout, bindings)
            }
            Variant::SpecializedConv(..) => {
                let tile = crate::tune::MatmulTile::selected(dispatch, None)
                    .expect("specialized convolution");
                tuning::tile_module(dispatch, tile, matmul_knobs, &capabilities)
            }
            Variant::SmallBatchIntDot(ref entry, format) => {
                crate::codegen::generate_module_small_batch_int_dot(
                    entry.shader_group(),
                    format,
                    matmul_knobs.integer_dot,
                )
            }
            Variant::Gemv(_, _, shape)
            | Variant::GemvIntDot(_, _, shape, _)
            | Variant::GemvRmsNorm(_, _, shape)
            | Variant::GemvRmsNormIntDot(_, _, shape, _) => {
                if dispatch.gemv_rmsnorm.is_some() {
                    layout = <MatMulRmsNormData as blade_graphics::ShaderData>::layout();
                }
                tuning::tile_module(
                    dispatch,
                    crate::tune::MatmulTile::Gemv(shape),
                    matmul_knobs,
                    &capabilities,
                )
            }
            Variant::Coop(..) => {
                let config = cooperative();
                use crate::codegen::Conv2dCoopDirection;
                match dispatch.shader {
                    ShaderEntry::Conv2dGemmCoopGen(kh, kw, stride) => {
                        crate::codegen::generate_conv2d_coop_module(
                            kh,
                            kw,
                            stride,
                            Conv2dCoopDirection::Forward,
                            &config,
                            gpu.capabilities().subgroup_size,
                        )
                    }
                    ShaderEntry::Conv2dGradInputGemmCoopGen(kh, kw, stride) => {
                        crate::codegen::generate_conv2d_coop_module(
                            kh,
                            kw,
                            stride,
                            Conv2dCoopDirection::GradInput,
                            &config,
                            gpu.capabilities().subgroup_size,
                        )
                    }
                    _ => unreachable!("dense products route through Variant::Product"),
                }
            }
            Variant::BlockAttention(ref entry, p) => {
                let caps = gpu.capabilities();
                if crate::kernels::attention::block_grid(
                    dispatch,
                    caps.max_compute_shared_memory_size,
                    crate::kernels::attention::block_cooperative(
                        &caps,
                        auto_tune(gpu, 0).coop_caps,
                    ),
                ) != Some(dispatch.workgroups)
                {
                    return Err("unsupported attention block".into());
                }
                crate::codegen::block_attention(entry, p)
            }
            Variant::Attention(_, hd, ept, f16_tiles, ring) => match group {
                ShaderGroup::FlashAttention => {
                    // V stays f32. A one-key row, including unmasked attention
                    // with a peaked softmax, reproduces V, and an f16 tile then
                    // misses the strict oracle by about half an f16 ulp.
                    crate::codegen::generate_flash_attention_module_for_device(
                        hd,
                        knobs.flash_ept_cap,
                        knobs.flash,
                        f16_tiles,
                        knobs.flash_subgroup_tiles,
                    )
                }
                ShaderGroup::FlashAttentionCoop => {
                    crate::codegen::generate_flash_attention_coop_module(hd)
                }
                ShaderGroup::FlashAttentionProducts => {
                    let caps = gpu.capabilities();
                    let native = auto_tune(gpu, 0).coop_caps;
                    let params = AttentionParams::from_words(&dispatch.params)
                        .ok_or("invalid attention product parameters")?;
                    if !crate::kernels::attention::admits_products(
                        params.q_seq,
                        hd,
                        params.packed_heads >> 16,
                        native,
                        caps.max_compute_shared_memory_size,
                        caps.subgroup_size,
                    ) {
                        return Err("attention products exceed device tile, subgroup or shared-memory support".into());
                    }
                    crate::codegen::generate_flash_attention_product_module(
                        hd,
                        native.f16_attention_rows,
                    )
                }
                ShaderGroup::FlashAttentionCoopF32 => {
                    let config = cooperative();
                    if config.tile_size != 16 || config.use_f16_input {
                        return Err(
                            "native16 attention requires qualified 16x16 f32 matrices".into()
                        );
                    }
                    crate::codegen::generate_flash_attention_coop_f32_module(hd)
                }
                ShaderGroup::AttentionGrad(kernel)
                    if kernel.path
                        == crate::kernels::attention_grad::Path::Cooperative(
                            crate::kernels::attention_grad::Operands::F16,
                        ) =>
                {
                    let rows = auto_tune(gpu, 0).coop_caps.f16_attention_rows;
                    if rows == 0 {
                        return Err("scaled attention requires native F16 matrices".into());
                    }
                    crate::codegen::generate_flash_grad_f16_module(kernel.part, hd, rows)
                }
                ShaderGroup::AttentionGrad(kernel) => {
                    let tile = if kernel.path
                        == crate::kernels::attention_grad::Path::Cooperative(
                            crate::kernels::attention_grad::Operands::F32,
                        ) {
                        let config = cooperative();
                        if config.use_f16_input {
                            return Err(
                                "native-f32 attention gradients require qualified f32 matrices"
                                    .into(),
                            );
                        }
                        config.tile_size
                    } else {
                        8 // Unused by the other paths.
                    };
                    kernel.generate_with_f32_tile(
                        hd,
                        ept,
                        &knobs,
                        tile,
                        gpu.capabilities().subgroup_size,
                        f16_tiles,
                    )
                }
                ShaderGroup::MultiHeadAttn => crate::codegen::generate_attention_module(hd),
                ShaderGroup::CachedQueryAttention => {
                    crate::codegen::generate_cached_query_attention_module(hd)
                }
                ShaderGroup::CachedBlockAttention
                | ShaderGroup::CachedBlockAttentionSplit
                | ShaderGroup::CachedBlockAttentionCombine => {
                    crate::codegen::generate_cached_attention_module(
                        group,
                        Some(hd),
                        f16_tiles,
                        ring,
                    )
                }
                _ => unreachable!("non-parameterized attention group {group:?}"),
            },
            Variant::Pointwise { vec4, .. } => {
                let dag = dispatch.pointwise().expect("pointwise implementation");
                layout = pointwise_data_layout(dag.n_inputs);
                entry_point = crate::schedule::POINTWISE_ENTRY;
                if vec4 {
                    let len = dispatch.params.first().copied().unwrap_or(0);
                    let kinds = dag
                        .vec4_input_kinds(dispatch.pointwise_storage, len)
                        .expect("vec4 pointwise inputs validated by key");
                    crate::schedule::lower_pointwise_vec4(
                        dag,
                        crate::schedule::GridShape::default(),
                        &kinds,
                    )
                } else {
                    crate::schedule::lower_pointwise_storage(
                        dag,
                        crate::schedule::GridShape::default(),
                        dispatch.pointwise_storage,
                    )
                }
            }
            Variant::Reduction {
                use_subgroups,
                vec4,
                ..
            } => {
                let kernel = dispatch.reduction().expect("reduction implementation");
                layout = reduction_data_layout(kernel);
                entry_point = crate::schedule::REDUCTION_ENTRY;
                kernel.lower_with_options(dispatch.pointwise_storage, use_subgroups, vec4)
            }
            Variant::Horizontal(_, count, kind) => {
                let (coop, tile) = match kind {
                    HorizMatMulKind::Scalar => (None, crate::codegen::MatMulTile::Large),
                    HorizMatMulKind::SmallScalar => (None, crate::codegen::MatMulTile::Small),
                    HorizMatMulKind::Coop => {
                        (Some(cooperative()), crate::codegen::MatMulTile::Large)
                    }
                };
                layout = horizontal_matmul_layout(count);
                entry_point = "main";
                crate::codegen::generate_horizontal_matmul(
                    group,
                    count,
                    coop.as_ref(),
                    tile,
                    gpu.capabilities().subgroup_size,
                )
            }
        };
        Ok((module, layout, entry_point))
    }

    /// Hold [`Pipelines::key`] to its contract in debug builds. `dispatch` is
    /// about to run `mapped`, which may have been compiled from another
    /// dispatch with the same `key`, so generating its own module has to give
    /// the code `mapped` was compiled from. [`Pipelines::generate`] reads the
    /// dispatch as well as the key. A field it reads that the key leaves out
    /// would hand this dispatch a shader built for another geometry or
    /// arithmetic, and nothing else would say so.
    #[cfg(debug_assertions)]
    fn assert_key_determines_code(
        gpu: &Gpu,
        knobs: crate::compile::TuningKnobs,
        dispatch: &Dispatch,
        key: &Variant,
        coop_config: Option<&crate::codegen::CoopConfig>,
        mapped: &SharedPipeline,
    ) {
        let (module, layout, entry_point) = Self::generate(gpu, knobs, dispatch, key, coop_config)
            .unwrap_or_else(|error| {
                panic!(
                    "pipeline key {key:?} is compiled, yet {dispatch:?} cannot generate it: {error}"
                )
            });
        let full_subgroup_size = required_full_subgroup_size(&gpu.capabilities(), module.subgroup)
            .unwrap_or_else(|error| {
                panic!(
                    "pipeline key {key:?} is compiled, yet its subgroup requirement fails: {error}"
                )
            });
        let code = SharedPipelineKey::new(gpu, &module, &layout, entry_point, full_subgroup_size);
        if let Some(difference) = mapped.generated.0.difference(&code) {
            panic!(
                "pipeline key {key:?} does not determine its code: {difference}\nfor {dispatch:?}"
            );
        }
    }

    fn attention_head_dim(dispatch: &Dispatch) -> Option<u32> {
        use crate::codegen::ShaderGroup;
        match dispatch.shader.shader_group() {
            ShaderGroup::CachedBlockAttention
            | ShaderGroup::CachedBlockAttentionSplit
            | ShaderGroup::CachedBlockAttentionCombine => {
                CachedBlockAttentionParams::from_words(&dispatch.params).map(|p| p.head_dim)
            }
            ShaderGroup::MultiHeadAttn
            | ShaderGroup::FlashAttention
            | ShaderGroup::FlashAttentionCoop
            | ShaderGroup::FlashAttentionProducts
            | ShaderGroup::FlashAttentionCoopF32 => {
                AttentionParams::from_words(&dispatch.params).map(|p| p.head_dim)
            }
            ShaderGroup::CachedQueryAttention => dispatch.params.get(3).copied(),
            ShaderGroup::AttentionGrad(kernel) if kernel.specializes_head_dim() => {
                AttentionParams::from_words(&dispatch.params).map(|p| p.head_dim)
            }
            _ => None,
        }
    }

    /// Resolve one implementation. Geometry and arithmetic must not depend on
    /// which unrelated pipelines happen to have been compiled.
    fn key(dispatch: &Dispatch, caps: &blade_graphics::Capabilities) -> Variant {
        let entry = dispatch.shader.clone();
        if matches!(entry, ShaderEntry::SwiGLUConcat | ShaderEntry::GeGLUConcat) {
            let storage = dispatch.pointwise_storage;
            if storage.bf16_output || storage.f16_output {
                assert!(!(storage.bf16_output && storage.f16_output));
                return Variant::StoredGate(
                    entry,
                    if storage.bf16_output {
                        crate::DType::BF16
                    } else {
                        crate::DType::F16
                    },
                );
            }
        }
        match dispatch.kernel {
            crate::compile::Kernel::WinogradTransform(storage) => {
                return Variant::WinogradTransform(entry, storage);
            }
            crate::compile::Kernel::WinogradMatmul { storage, tile } => {
                return Variant::WinogradMatmul(entry, storage, tile);
            }
            _ => {}
        }
        if let Some(code) = crate::kernels::matmul::Code::from_dispatch(dispatch, caps) {
            return Variant::Product(code);
        }
        if let crate::compile::Kernel::CooperativeTyped { types, splits, .. } = dispatch.kernel {
            let split = matches!(
                entry,
                ShaderEntry::Conv2dGemmCoopGen(..)
                    | ShaderEntry::Conv2dGradInputGemmCoopGen(1, 1, 1)
            ) && splits > 1;
            return Variant::CoopConv(
                entry,
                types,
                Conv2dParams::from(dispatch),
                split,
                dispatch.conv_transposed_weights,
            );
        }
        // Register kernels ignore the scalar tile size, so the Small and 16
        // forward entries name the same code; key them as `Conv2dGemm`.
        let entry = match dispatch.kernel {
            crate::compile::Kernel::RegisterConv(_) | crate::compile::Kernel::RegisterMatmul(_)
                if matches!(
                    entry,
                    ShaderEntry::Conv2dGemmSmall | ShaderEntry::Conv2dGemm16
                ) =>
            {
                ShaderEntry::Conv2dGemm
            }
            _ => entry,
        };
        if let crate::compile::Kernel::RegisterMatmul(tile) = dispatch.kernel {
            // A 1×1 convolution's product: Co rows over Ci, one column per pixel.
            let (m, n, k) = dispatch.mnk().unwrap_or_else(|| {
                let p = crate::kernels::conv::Params::from(dispatch);
                (p.out_channels, p.out_h * p.out_w, p.in_channels)
            });
            return Variant::RegisterMatmul(entry, [m, n, k], tile);
        }
        if let crate::compile::Kernel::RegisterConv(block) = dispatch.kernel {
            // The image comes from the grid, so the batch is not baked in and
            // convolutions differing only in it share a pipeline.
            let mut params = dispatch.params.clone();
            params[0] = 0;
            return Variant::RegisterConv(entry, params, block);
        }
        if let Some(k_tile) = dispatch.conv_k_tile() {
            return Variant::SpecializedConv(
                entry,
                dispatch.params.clone(),
                k_tile,
                dispatch.conv_interleave_columns(),
            );
        }
        if dispatch.horizontal_batch >= 2 {
            return Variant::Horizontal(entry, dispatch.horizontal_batch, horiz_kind(dispatch));
        }
        if let Some(shape) = dispatch.scalar_matmul() {
            return Variant::ScalarMatmul(entry, dispatch.weight_format, shape);
        }
        if dispatch.is_small_batch_int_dot() {
            return Variant::SmallBatchIntDot(entry, dispatch.weight_format);
        }
        if dispatch.gemv_int_dot() || dispatch.gemv_rmsnorm.is_some() {
            let shape = dispatch
                .gemv_shape()
                .unwrap_or_else(|| crate::codegen::GemvShape::initial(entry.shader_group()));
            return if dispatch.gemv_int_dot() {
                if dispatch.gemv_rmsnorm.is_some() {
                    Variant::GemvRmsNormIntDot(
                        entry,
                        dispatch.weight_format,
                        shape,
                        dispatch.gemv_swiglu,
                    )
                } else {
                    Variant::GemvIntDot(entry, dispatch.weight_format, shape, dispatch.gemv_swiglu)
                }
            } else {
                Variant::GemvRmsNorm(entry, dispatch.weight_format, shape)
            };
        }
        if let Some(kernel) = dispatch.reduction() {
            let use_subgroups = kernel.can_use_subgroups(caps.subgroup_size);
            let inner = dispatch.params.get(1).copied().unwrap_or(0);
            let vec4 = kernel.can_vectorize(dispatch.pointwise_storage, inner);
            let hash = if dispatch.pointwise_storage == crate::schedule::PointwiseStorage::default()
            {
                kernel.hash_key()
            } else {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                kernel.hash(&mut h);
                dispatch.pointwise_storage.hash(&mut h);
                h.finish()
            };
            return Variant::Reduction {
                hash,
                use_subgroups,
                vec4,
            };
        }
        if let Some(dag) = dispatch.pointwise() {
            let len = dispatch.params.first().copied().unwrap_or(0);
            let vec4 = dag.can_vectorize(dispatch.pointwise_storage, len);
            let hash = if dispatch.pointwise_storage == crate::schedule::PointwiseStorage::default()
            {
                dag.hash_key()
            } else {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                dag.hash(&mut h);
                dispatch.pointwise_storage.hash(&mut h);
                h.finish()
            };
            return Variant::Pointwise { hash, vec4 };
        }
        if let Some(dim) = Self::attention_head_dim(dispatch) {
            if dispatch.kernel == crate::compile::Kernel::BlockAttention {
                return Variant::BlockAttention(
                    entry,
                    AttentionParams::from_words(&dispatch.params).expect("attention parameters"),
                );
            }
            let ept = match dispatch.kernel {
                crate::compile::Kernel::AttentionBackward { ept_cap } => Some(ept_cap),
                _ => None,
            };
            // Policy and pins are already on the dispatch. The device flag
            // only says whether the generated source can use f16 tiles.
            // Cached block attention reuses this slot for packed-u32 f16 KV
            // storage (which uses standard unpack2x16float, no f16 extension).
            let f16_tiles = if matches!(
                entry,
                ShaderEntry::CachedBlockAttention | ShaderEntry::CachedBlockAttentionSplit
            ) {
                dispatch.weight_format == crate::compile::WeightFormat::F16
            } else {
                dispatch.attention_f16_tiles && caps.shader_float16
            };
            let ring = matches!(
                entry,
                ShaderEntry::CachedBlockAttention | ShaderEntry::CachedBlockAttentionSplit
            ) && dispatch.params.get(7).copied().unwrap_or(0) != 0;
            return Variant::Attention(entry, dim, ept, f16_tiles, ring);
        }
        if let Some(shape) = dispatch.gemv_shape() {
            return Variant::Gemv(entry, dispatch.weight_format, shape);
        }
        if dispatch.weight_format.uses_reduced_storage() {
            return Variant::Weight(entry, dispatch.weight_format);
        }
        if dispatch.use_coop() {
            return Variant::Coop(entry, dispatch.weight_format);
        }
        if dispatch.use_small_tiles() {
            return Variant::SmallTile(entry);
        }
        Variant::Scalar(entry)
    }

    /// The unmodified pipeline for an entry, for the fixed passes -
    /// optimizer step, grad clip, grad accumulate - that are issued
    /// directly rather than through a `Dispatch`, and so never carry a
    /// modifier.
    fn scalar(&self, entry: ShaderEntry) -> &blade_graphics::ComputePipeline {
        &self.map[&Variant::Scalar(entry)].raw
    }

    fn select(&mut self, dispatches: &[Dispatch], gpu: &Gpu) {
        let capabilities = gpu.capabilities();
        let selected: Vec<_> = dispatches
            .iter()
            .map(|dispatch| {
                let key = Self::key(dispatch, &capabilities);
                let pipeline = Arc::clone(
                    self.map
                        .get(&key)
                        .unwrap_or_else(|| panic!("no pipeline was compiled for {dispatch:?}")),
                );
                (key, pipeline)
            })
            .collect();
        // A tuned class compiles its winner from one member and installs it
        // on all of them, so this is where most dispatches meet a pipeline
        // another one was compiled from.
        #[cfg(debug_assertions)]
        {
            for (index, (dispatch, entry)) in dispatches.iter().zip(&selected).enumerate() {
                let (ref key, ref pipeline) = *entry;
                let passed_before = self.checked.get(index) == Some(dispatch)
                    && self
                        .selected
                        .get(index)
                        .is_some_and(|old| old.0 == *key && Arc::ptr_eq(&old.1, pipeline));
                if !passed_before {
                    let coop = pipeline.generated.1.as_ref();
                    Self::assert_key_determines_code(
                        gpu, self.knobs, dispatch, key, coop, pipeline,
                    );
                }
            }
            self.checked = dispatches.to_vec();
        }
        self.selected = selected;
    }

    fn get(&self, dispatch_index: usize) -> &blade_graphics::ComputePipeline {
        &self.selected[dispatch_index].1.raw
    }

    fn all_pipelines(&self) -> Vec<(&str, &blade_graphics::ComputePipeline)> {
        self.map
            .iter()
            .filter_map(|(variant, pipeline)| {
                variant.entry().map(|e| (e.entry_point(), &pipeline.raw))
            })
            .collect()
    }

    fn all_profile_pipelines(&self) -> Vec<(String, &blade_graphics::ComputePipeline)> {
        self.map
            .iter()
            .map(|(variant, pipeline)| (variant.label(), &pipeline.raw))
            .collect()
    }
}

fn horizontal_matmul_layout(count: u32) -> blade_graphics::ShaderDataLayout {
    let mut bindings: Vec<(&'static str, blade_graphics::ShaderBinding)> =
        vec![("matrix_a", blade_graphics::ShaderBinding::Buffer)];
    for i in 0..count {
        bindings.push((
            match i {
                0 => "matrix_b0",
                1 => "matrix_b1",
                _ => "matrix_b2",
            },
            blade_graphics::ShaderBinding::Buffer,
        ));
    }
    for i in 0..count {
        bindings.push((
            match i {
                0 => "matrix_c0",
                1 => "matrix_c1",
                _ => "matrix_c2",
            },
            blade_graphics::ShaderBinding::Buffer,
        ));
    }
    bindings.push((
        "params",
        blade_graphics::ShaderBinding::Plain {
            size: std::mem::size_of::<MatMulParams>() as u32,
        },
    ));
    blade_graphics::ShaderDataLayout { bindings }
}

/// Ordered storage-buffer binding names for a reduction kernel's input
/// streams: each per-element stream, with its `_idx` indices buffer right
/// after it when that stream is a gather; then per-row; then per-col.
/// Excludes `dst` / `params`. Names are `'static` (bounded vocabulary) and
/// match the globals emitted by `schedule::lower_reduction`, so they slot
/// directly into a dynamically-built `ShaderDataLayout` and the matching
/// `DynReductionData::fill` order.
fn reduction_input_binding_names(k: &crate::schedule::ReductionKernel) -> Vec<&'static str> {
    let per_elem: &[&str] = match k.n_per_elem {
        1 => &["src"],
        2 => &["src_a", "src_b"],
        3 => &["src_a", "src_b", "src_c"],
        n => panic!("reduction n_per_elem {n} unsupported"),
    };
    let idx: &[&str] = match k.n_per_elem {
        1 => &["src_idx"],
        2 => &["src_a_idx", "src_b_idx"],
        3 => &["src_a_idx", "src_b_idx", "src_c_idx"],
        _ => &[],
    };
    let per_row: &[&str] = match k.n_per_row {
        0 => &[],
        1 => &["per_row_src"],
        2 => &["per_row_src_a", "per_row_src_b"],
        n => panic!("reduction n_per_row {n} unsupported"),
    };
    let n_per_col = k.epilogue.as_ref().map_or(0, |e| e.n_per_col_inputs);
    let per_col: &[&str] = match n_per_col {
        0 => &[],
        1 => &["bias"],
        2 => &["bias_a", "bias_b"],
        n => panic!("reduction n_per_col {n} unsupported"),
    };
    let mut names = Vec::new();
    for i in 0..k.n_per_elem as usize {
        names.push(per_elem[i]);
        if k.gather_elem.get(i).copied().unwrap_or(false) {
            names.push(idx[i]);
        }
    }
    names.extend_from_slice(per_row);
    names.extend_from_slice(per_col);
    names
}

/// Whether a reduction kernel needs the dynamic binding path (gather
/// streams, or an arity not covered by the three fixed layout structs).
fn reduction_is_dynamic(k: &crate::schedule::ReductionKernel) -> bool {
    let n_per_col = k.epilogue.as_ref().map_or(0, |e| e.n_per_col_inputs);
    let known = matches!(
        (k.n_per_elem, k.n_per_row, n_per_col),
        (1, 0, 0) | (1, 1, 0) | (1, 0, 1)
    );
    !k.gather_elem.iter().all(|&g| !g) || !known
}

/// Dynamically-built reduction bind data: storage buffers (per the
/// `reduction_input_binding_names` order, plus `dst`) followed by the
/// Bindings for a GEMV with its input RmsNorm folded in.
#[derive(blade_macros::ShaderData)]
struct MatMulRmsNormData {
    matrix_a: blade_graphics::BufferPiece,
    norm_w: blade_graphics::BufferPiece,
    matrix_b: blade_graphics::BufferPiece,
    matrix_c: blade_graphics::BufferPiece,
    params: MatMulRmsNormParams,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct MatMulRmsNormParams {
    m: u32,
    n: u32,
    k: u32,
    eps_bits: u32,
}

/// A run of storage buffers followed by one params uniform.
///
/// Binds a variable number of buffers because the shaders these serve take
/// their operand count as a parameter: a horizontal matmul binds one input
/// per matrix in the pack, and a dynamic reduction binds one per gathered
/// stream. Neither has a fixed arity, so neither can use a `ShaderData`
/// struct with named fields — `bind<D>` ignores `D::layout()` and uses the
/// pipeline's own, which is what makes a single generic shape work for both.
///
/// `layout()` is therefore a placeholder that is never consulted; the
/// pipelines these bind against carry the real layout.
struct BufferListData<P> {
    buffers: Vec<blade_graphics::BufferPiece>,
    params: P,
}

impl<P: blade_graphics::ShaderBindable + Copy> blade_graphics::ShaderData for BufferListData<P> {
    fn layout() -> blade_graphics::ShaderDataLayout {
        blade_graphics::ShaderDataLayout::default()
    }
    fn fill(&self, mut context: blade_graphics::PipelineContext) {
        use blade_graphics::ShaderBindable;
        let mut index = 0u32;
        for b in &self.buffers {
            b.bind_to(&mut context, index);
            index += 1;
        }
        self.params.bind_to(&mut context, index);
    }
}

/// Horizontal matmul bindings: every matrix in the pack, then `params`.
type HorizMatMulData = BufferListData<MatMulParams>;

/// Gather-reduction bindings: one buffer per gathered stream, then `params`.
type DynReductionData = BufferListData<ReductionParams>;

/// Stack-backed dynamic pointwise bindings: `1..=MAX_POINTWISE_INPUTS` inputs,
/// `dst`, then `params`. Avoids per-dispatch heap allocation while keeping one
/// general layout for every fused pointwise arity.
struct DynPointwiseData {
    buffers: [blade_graphics::BufferPiece; crate::schedule::MAX_POINTWISE_INPUTS as usize + 1],
    count: usize,
    params: UnaryParams,
}

impl blade_graphics::ShaderData for DynPointwiseData {
    fn layout() -> blade_graphics::ShaderDataLayout {
        blade_graphics::ShaderDataLayout::default()
    }
    fn fill(&self, mut context: blade_graphics::PipelineContext) {
        use blade_graphics::ShaderBindable;
        for (index, b) in self.buffers[..self.count].iter().enumerate() {
            b.bind_to(&mut context, index as u32);
        }
        self.params.bind_to(&mut context, self.count as u32);
    }
}

/// ShaderDataLayout for a schedule-template reduction pipeline, chosen
/// by (n_per_elem, n_per_row, n_per_col), or built from
/// [`reduction_input_binding_names`] when [`reduction_is_dynamic`]. Names
/// align with the bindings emitted by `schedule::lower` for reductions.
fn reduction_data_layout(
    kernel: &crate::schedule::ReductionKernel,
) -> blade_graphics::ShaderDataLayout {
    use blade_graphics::ShaderData;
    if reduction_is_dynamic(kernel) {
        let mut bindings: Vec<(&'static str, blade_graphics::ShaderBinding)> =
            reduction_input_binding_names(kernel)
                .into_iter()
                .map(|n| (n, blade_graphics::ShaderBinding::Buffer))
                .collect();
        bindings.push(("dst", blade_graphics::ShaderBinding::Buffer));
        bindings.push((
            "params",
            blade_graphics::ShaderBinding::Plain {
                size: std::mem::size_of::<ReductionParams>() as u32,
            },
        ));
        return blade_graphics::ShaderDataLayout { bindings };
    }
    let n_per_col = kernel.epilogue.as_ref().map_or(0, |e| e.n_per_col_inputs);
    match (kernel.n_per_elem, kernel.n_per_row, n_per_col) {
        (1, 0, 0) => ReductionPass1Data::layout(),
        (1, 1, 0) => ReductionPass2RowData::layout(),
        (1, 0, 1) => RmsNormData::layout(),
        other => panic!(
            "reduction kernel with (per_elem, per_row, per_col) = {:?} has no runtime layout",
            other
        ),
    }
}

/// ShaderDataLayout for a schedule-template pointwise pipeline, built from
/// `schedule::pointwise_input_binding_names(n_inputs)` plus `dst` and `params`.
fn pointwise_data_layout(n_inputs: u8) -> blade_graphics::ShaderDataLayout {
    let mut bindings: Vec<(&'static str, blade_graphics::ShaderBinding)> =
        crate::schedule::pointwise_input_binding_names(n_inputs)
            .into_iter()
            .map(|name| (name, blade_graphics::ShaderBinding::Buffer))
            .collect();
    bindings.push(("dst", blade_graphics::ShaderBinding::Buffer));
    bindings.push((
        "params",
        blade_graphics::ShaderBinding::Plain {
            size: std::mem::size_of::<UnaryParams>() as u32,
        },
    ));
    blade_graphics::ShaderDataLayout { bindings }
}

/// Get the ShaderDataLayout for a coop matmul with an N-factor prologue.
pub fn matmul_with_prologue_layout(n_factors: usize) -> blade_graphics::ShaderDataLayout {
    use blade_graphics::ShaderData;
    match n_factors {
        2 => MatMulPrologue2Data::layout(),
        n => panic!("matmul prologue arity {} has no runtime data layout", n),
    }
}

/// Get the ShaderDataLayout for a given shader entry.
pub fn shader_data_layout(entry: &ShaderEntry) -> blade_graphics::ShaderDataLayout {
    use blade_graphics::ShaderData;
    match *entry {
        // Generated kernels take their layout from their kernel.
        ShaderEntry::Generated => blade_graphics::ShaderDataLayout {
            bindings: Vec::new(),
        },
        ShaderEntry::MatMul
        | ShaderEntry::MatMulAT
        | ShaderEntry::MatMulBT
        | ShaderEntry::MatMulGemv
        | ShaderEntry::MatMulGemvBT => MatMulData::layout(),
        ShaderEntry::BlockMatMul
        | ShaderEntry::BlockMatMulAT
        | ShaderEntry::BlockMatMulBT
        | ShaderEntry::BatchMatMul
        | ShaderEntry::BatchMatMulAT
        | ShaderEntry::BatchMatMulBT => MatMulData::layout(),
        ShaderEntry::FusedMatMulAdd
        | ShaderEntry::FusedMatMulATAdd
        | ShaderEntry::FusedMatMulBTAdd
        | ShaderEntry::BlockMatMulAdd
        | ShaderEntry::BlockMatMulATAdd
        | ShaderEntry::BlockMatMulBTAdd
        | ShaderEntry::BatchMatMulAdd
        | ShaderEntry::BatchMatMulATAdd
        | ShaderEntry::BatchMatMulBTAdd
        | ShaderEntry::MatMulGemvBTAdd
        | ShaderEntry::MatMulGemvAdd => FusedMatMulAddData::layout(),
        ShaderEntry::PairwiseGrad => TernaryData::layout(),
        ShaderEntry::SgdUpdate => optimizer::SgdData::layout(),
        ShaderEntry::AdamUpdate => optimizer::AdamData::layout(),
        ShaderEntry::ScatterAdd => ScatterAddData::layout(),
        ShaderEntry::ScatterAddAtomic => ScatterAddAtomicData::layout(),
        ShaderEntry::SwiGLUConcat
        | ShaderEntry::SwiGLUConcatGrad
        | ShaderEntry::GeGLUConcat
        | ShaderEntry::GeGLUConcatGrad => BinaryData::layout(),
        ShaderEntry::SumAll
        | ShaderEntry::MeanAll
        | ShaderEntry::ArgMaxSplit
        | ShaderEntry::SumRows => UnaryData::layout(),
        ShaderEntry::CrossEntropyLoss | ShaderEntry::CrossEntropyLossIndices => {
            CrossEntropyData::layout()
        }
        ShaderEntry::BceLoss => BceData::layout(),
        ShaderEntry::Transpose => TransposeData::layout(),
        ShaderEntry::Embedding => EmbeddingData::layout(),
        ShaderEntry::ToF16 | ShaderEntry::ToBF16 | ShaderEntry::FromBF16 => UnaryData::layout(),
        ShaderEntry::RoPE | ShaderEntry::RoPEGrad => RoPEData::layout(),
        ShaderEntry::LayerNorm => LayerNormData::layout(),
        ShaderEntry::RmsNormAdd => RmsNormAddData::layout(),
        ShaderEntry::MultiHeadAttn
        | ShaderEntry::FlashAttention
        | ShaderEntry::FlashAttentionCoop
        | ShaderEntry::FlashAttentionProducts
        | ShaderEntry::FlashAttentionCoopF32 => MultiHeadAttnData::layout(),
        ShaderEntry::AttentionGrad(kernel) => match kernel.part {
            AttentionGradPart::Q => MultiHeadAttnGradData::layout(),
            AttentionGradPart::KV => MultiHeadAttnGradKVData::layout(),
        },
        ShaderEntry::SwiGLUGradGate => TernaryData::layout(),
        ShaderEntry::SwiGLUGradUp | ShaderEntry::SiluGrad => BinaryData::layout(),
        ShaderEntry::RmsNormGradW | ShaderEntry::RmsNormGradWRowPar | ShaderEntry::RmsNormGradX => {
            FourBufData::layout()
        }
        ShaderEntry::LayerNormGradWB | ShaderEntry::LayerNormGradX => FourBufData::layout(),
        ShaderEntry::RmsNormRsqrt => UnaryData::layout(),
        ShaderEntry::GroupNorm | ShaderEntry::GroupNormSilu => GroupNormData::layout(),
        ShaderEntry::GroupNormApply => GroupNormApplyData::layout(),
        ShaderEntry::GroupNormStats => GroupNormStatsData::layout(),
        ShaderEntry::GroupNormGradInput
        | ShaderEntry::GroupNormGradWeightBias
        | ShaderEntry::GroupNormGradStats => GroupNormGradData::layout(),
        ShaderEntry::Concat => BinaryData::layout(),
        ShaderEntry::SplitA | ShaderEntry::SplitB => UnaryData::layout(),
        ShaderEntry::Permute => PermuteData::layout(),
        ShaderEntry::BiasedAttention => BiasedAttentionData::layout(),
        ShaderEntry::Upsample2x | ShaderEntry::Upsample2xGrad => UnaryData::layout(),
        ShaderEntry::Conv2dDw => Conv2dDwData::layout(),
        ShaderEntry::MulPerChannel => MulPerChannelData::layout(),
        ShaderEntry::Conv2dGemm
        | ShaderEntry::Conv2dBF16 { .. }
        | ShaderEntry::Conv2dGemmSmall
        | ShaderEntry::Conv2dGemm16
        | ShaderEntry::Conv2dGemmCoopGen(..) => Conv2dData::layout(),
        ShaderEntry::Conv2dGradInputGemm
        | ShaderEntry::Conv2dGradInputGemmSmall
        | ShaderEntry::Conv2dGradInputGemm16
        | ShaderEntry::Conv2dGradInputGemmCoopGen(..) => Conv2dGradInputData::layout(),
        ShaderEntry::Conv2dGradWeightGemm
        | ShaderEntry::Conv2dGradWeightGemmSmall
        | ShaderEntry::Conv2dGradWeightGemm16
        | ShaderEntry::Conv2dGradWeightGemmSplit
        | ShaderEntry::Conv2dGradWeightGemmSplitSmall
        | ShaderEntry::Conv2dGradWeightGemmSplit16 => Conv2dGradWeightData::layout(),
        ShaderEntry::RoPEDynamic | ShaderEntry::RoPEPositions | ShaderEntry::AxialRoPE => {
            RoPEDynamicData::layout()
        }
        ShaderEntry::RoPEDynamicFactors => RoPEDynamicFactorsData::layout(),
        ShaderEntry::CacheWrite => CacheWriteData::layout(),
        ShaderEntry::CacheWritePrefix => CacheWritePrefixData::layout(),
        ShaderEntry::CachedAttention | ShaderEntry::CachedQueryAttention => {
            CachedAttentionData::layout()
        }
        ShaderEntry::CachedBlockAttention | ShaderEntry::CachedBlockAttentionSplit => {
            CachedBlockAttentionData::layout()
        }
        ShaderEntry::CachedBlockAttentionCombine => CachedBlockAttentionCombineData::layout(),
        ShaderEntry::ChunkedRelativeAttention => ChunkedRelativeAttentionData::layout(),
        ShaderEntry::PrefixLast => PrefixLastData::layout(),
        ShaderEntry::TopK => TopKData::layout(),
        ShaderEntry::IndexedMatMul => IndexedMatMulData::layout(),
        ShaderEntry::MaxPool2d => MaxPool2dData::layout(),
        ShaderEntry::MaxPool2dGrad => MaxPool2dGradData::layout(),
        ShaderEntry::GlobalAvgPool => GlobalAvgPoolData::layout(),
        ShaderEntry::GlobalAvgPoolGrad => UnaryData::layout(),
        ShaderEntry::WinogradInputTransform => WinogradInputData::layout(),
        ShaderEntry::WinogradOutputTransform { fused: false } => WinogradOutputData::layout(),
        ShaderEntry::WinogradOutputTransform { fused: true } => WinogradOutputAddData::layout(),
        ShaderEntry::WinogradWeightTransform => WinogradWeightData::layout(),
        ShaderEntry::WinogradBatchedMatMul => MatMulData::layout(),
        ShaderEntry::GradClipNormSq | ShaderEntry::GradClipScale | ShaderEntry::GradAccum => {
            optimizer::GradPassData::layout()
        }
        ShaderEntry::AdaptiveGradClip => optimizer::AdaptiveGradClipData::layout(),
    }
}

// ---- Dispatch recording ----
//
// Ordering the dispatches and partitioning them into barrier groups is the
// compiler's job (`compile::schedule_dispatches`): horizontal fusion changes
// how many dispatches a plan has, so the groups cannot be computed apart from
// it. Recording them is all that is left here.

/// Record the compiled graph, leaving the last chunk open for appended work.
fn record_groups(
    gpu: &Gpu,
    encoder: &mut blade_graphics::CommandEncoder,
    sync_point: &mut Option<blade_graphics::SyncPoint>,
    plan: &ExecutionPlan,
    groups: &[std::ops::Range<usize>],
    pipelines: &Pipelines,
    buffers: &[blade_graphics::BufferPiece],
    chunks: usize,
    timing: bool,
    skip_invariants: bool,
) {
    let total = groups.len();
    let per_chunk = total.div_ceil(chunks.min(total).max(1));
    let chunk_count = if total == 0 {
        0
    } else {
        total.div_ceil(per_chunk)
    };
    let mut start = 0;
    let mut chunk_index = 0;
    while start < total {
        let end = (start + per_chunk).min(total);
        {
            let label = format!("step {}/{}", chunk_index + 1, chunk_count);
            let mut pass = encoder.compute(&label);
            for (gi, group) in groups.iter().enumerate().take(end).skip(start) {
                if gi > start {
                    pass.barrier();
                }
                for i in group.clone() {
                    let dispatch = &plan.dispatches[i];
                    if skip_invariants && dispatch.parameter_invariant {
                        continue;
                    }
                    let pipeline = pipelines.get(i);
                    let mut pc = pass.with(pipeline);
                    Session::bind_dispatch(buffers, dispatch, &mut pc);
                    pc.dispatch(dispatch.workgroups);
                }
            }
        }
        start = end;
        chunk_index += 1;
        if start < total {
            log::debug!(target: "meganeura::submission", "submit chunk {chunk_index}/{chunk_count}, groups {}..{end}", end - per_chunk);
            let sync = gpu.submit(encoder);
            if timing {
                // The next start reuses the timestamp queries. Harvest them
                // first; these extra waits make timed chunking diagnostic,
                // not an unchanged measurement of ordinary submission overlap.
                wait_for_timed_encoder(gpu, &sync, encoder, true).expect("GPU chunk timing failed");
            }
            *sync_point = Some(sync);
            encoder.start();
        }
    }
}

// ---- Session ----
// Target-aware plan lowering (variant selection, tile padding, split-K, late
// RmsNorm fusions, workgroup cooperative selection, and scheduling) lives in
// `crate::compile::lower`.

#[cfg(test)]
mod tiled_cooperative_policy_tests {
    use super::select_variants;
    use crate::{
        Graph,
        codegen::CoopConfig,
        compile::{self, Kernel},
    };

    #[test]
    fn measured_aligned_products_select_bounded_tiles_and_keep_fallbacks() {
        let config = CoopConfig::square(16, false);
        // M, N, K and the expected (columns, splits), measured on MI300X.
        for (m, n, k, expected) in [
            (128, 2048, 2048, Some((128, 16))),
            (128, 2048, 8192, Some((128, 16))),
            (128, 16384, 2048, Some((128, 2))),
            (2048, 2048, 2048, Some((128, 1))),
            (4096, 4096, 1024, Some((128, 1))),
            (256, 2048, 2048, Some((128, 8))),
            (1024, 1536, 576, Some((128, 4))),
            // 128 columns could not reach 512 workgroups with 16 partitions.
            (64, 2048, 4096, Some((64, 16))),
            (64, 256, 2048, Some((64, 16))),
            (256, 576, 1536, Some((64, 8))),
            // Short K stays in one partition.
            (512, 512, 128, Some((64, 1))),
            (128, 2048, 2044, None),
            (96, 2048, 2048, None),
            (128, 2080, 2048, None),
        ] {
            let mut graph = Graph::new();
            let a = graph.input("a", &[m, k]);
            let b = graph.input("b", &[k, n]);
            let y = graph.matmul(a, b);
            graph.set_outputs(vec![y]);
            let mut plan = compile::compile(&graph);
            let original = plan.clone();
            select_variants(&mut plan, Some(&config), false, false);
            let tiled = plan.dispatches.iter().find_map(|d| match d.kernel {
                Kernel::CooperativeTiled { shape, splits } => {
                    assert_eq!(
                        d.workgroups,
                        [m as u32 / 64, n as u32 / shape.columns, splits]
                    );
                    assert_eq!((shape.k_stage, shape.prefetch), (16, false));
                    Some((shape.columns, splits))
                }
                _ => None,
            });
            assert_eq!(tiled, expected, "{m}x{n}x{k}");
            assert_eq!(plan.output_buffers, original.output_buffers);
            if let Some((_, splits)) = expected {
                assert_eq!(plan.dispatches.len(), if splits == 1 { 1 } else { 2 });
                assert_eq!(
                    plan.buffers.len(),
                    original.buffers.len() + usize::from(splits > 1)
                );
                if splits > 1 {
                    assert!(*plan.buffers.last().unwrap() <= 32 * 1024 * 1024);
                }
            }
        }
    }
}

#[cfg(test)]
mod coop_precision_tests {
    use crate::codegen::CoopConfig;

    // Which work keeps f32 operands is the kernel families' admission rule,
    // tested with them; these check whole plans.

    #[test]
    fn coop_f32_matmul_selects_gqa_and_vocabulary_projections() {
        let config = CoopConfig::square(8, false);
        for n in [192, 49_152] {
            let mut graph = crate::Graph::new();
            let x = graph.input("x", &[128, 576]);
            let w = graph.parameter("w", &[576, n]);
            let y = graph.matmul(x, w);
            graph.set_outputs(vec![y]);
            let mut plan = crate::compile::compile_with(&graph, &Default::default());
            super::select_variants(&mut plan, Some(&config), false, false);
            assert_eq!(plan.dispatches.len(), 1);
            let dispatch = &plan.dispatches[0];
            assert!(dispatch.use_coop());
            assert_eq!(dispatch.workgroups, [4, n as u32 / 32, 1]);
        }
    }

    #[test]
    fn coop_f32_promotion_and_tuning_agree_at_launch_boundaries() {
        let config = CoopConfig::square(8, false);
        let candidate = crate::tune::MatmulTile::CooperativeF32 { tile_size: 8 };
        for groups in [65_535, 65_536] {
            for (m, n) in [(groups * 32, 16), (16, groups * 32)] {
                // Only compile metadata: even the review's 128 MiB output
                // requires no tensor or GPU allocation in this regression.
                let mut graph = crate::Graph::new();
                let a = graph.input("a", &[m, 4]);
                let b = graph.input("b", &[4, n]);
                let y = graph.matmul(a, b);
                graph.set_outputs(vec![y]);
                let mut plan = crate::compile::compile(&graph);
                let before = plan.dispatches[0].clone();
                let buffers = plan.buffers.clone();
                let legal = groups == 65_535;
                let tuning_legal = crate::tune::TuneClass::from_dispatch(&before, Some(&config))
                    .and_then(|class| candidate.buffer_sizes(&class))
                    .is_some();
                assert_eq!(tuning_legal, legal);
                super::select_variants(&mut plan, Some(&config), false, false);
                let after = &plan.dispatches[0];
                assert_eq!(after.use_coop(), legal, "{m}x{n}x4");
                if legal {
                    assert_eq!(
                        after.workgroups,
                        [(m as u32).div_ceil(32), (n as u32).div_ceil(32), 1]
                    );
                } else {
                    // The scalar 128x64 tile takes over without padding.
                    let wide = crate::kernels::matmul::WIDE_TILE;
                    assert_eq!(
                        after.workgroups,
                        [
                            (n as u32).div_ceil(wide.cols()),
                            (m as u32).div_ceil(wide.rows()),
                            1
                        ]
                    );
                    assert_eq!(after.kernel, crate::compile::Kernel::ScalarMatmul(wide));
                    assert_ne!(before.kernel, after.kernel);
                    assert_eq!(
                        plan.buffers, buffers,
                        "rejected promotion must not pad buffers"
                    );
                }
            }
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn coop_f32_padding_does_not_wrap_at_four_gib() {
        let config = CoopConfig::square(8, false);
        let mut graph = crate::Graph::new();
        let a = graph.input("a", &[32_767, 4]);
        let b = graph.input("b", &[4, 32_768]);
        let y = graph.matmul(a, b);
        graph.set_outputs(vec![y]);
        let mut plan = crate::compile::compile(&graph);
        super::select_variants(&mut plan, Some(&config), false, false);
        let dispatch = &plan.dispatches[0];
        assert!(dispatch.use_coop());
        assert_eq!(
            plan.buffers[dispatch.output_buffer.0 as usize],
            1_usize << 32
        );
    }
}

/// How [`Session::wait`] waits for a submitted step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WaitPolicy {
    /// Sleep until the device reports the step complete. The thread uses no
    /// processor time meanwhile. On an otherwise idle machine the processor
    /// then drops into its idle and low-frequency states between steps, and
    /// recording the next step runs several times slower.
    #[default]
    Block,
    /// Ask the device again and again without sleeping. This keeps one core
    /// busy for as long as the step runs, and the processor awake for the
    /// next one. Meant for a caller that waits on each step, such as a
    /// benchmark or a latency-bound loop on mains power.
    Poll,
}

/// Options for session construction beyond the plan itself.
#[derive(Clone, Debug, Default)]
pub struct SessionOptions {
    /// Graph outputs whose dependencies may run before late inputs arrive.
    /// Enables [`Session::prepare_step`]/[`Session::finish_prepared_step`];
    /// allocation lifetimes span both stages. Empty keeps ordinary
    /// scheduling unchanged.
    pub prepare_outputs: Vec<usize>,
    /// Debug session: disable buffer aliasing and device-local placement so
    /// materialized values stay host-visible and readable via
    /// [`Session::read_node`] after a completed step. `build` also disables
    /// dispatch fusion; graph rewrites are a separate option, and an already
    /// fused plan cannot be unfused here. Costs memory and bandwidth.
    pub debug: bool,
    /// Cooperative-matrix policy (see [`CoopPolicy`]).
    pub coop: CoopPolicy,
    /// Diagnostic override for a complete workgroup matrix tile. This forces
    /// an eligible tile without a speed or model gate. Leave unset for normal
    /// measured selection through `Session::tune_with` or build search.
    pub workgroup_matmul: Option<crate::codegen::WorkgroupMatmulShape>,
    /// The GPU context was created with
    /// [`blade_graphics::ContextDesc::timing`], so its encoders collect pass
    /// timestamps.
    ///
    /// This has to be stated rather than inferred. Asking an encoder for
    /// timings it was not set up to collect panics, and
    /// `Capabilities::timing` reports what the device *can* do, not what a
    /// given context enabled — Blade exposes no way to ask. Set it alongside
    /// [`GpuOptions::timing`]; [`SessionOptions::from_env`] does so from
    /// `MEGANEURA_GPU_TIMING`, which is read before the context exists.
    ///
    /// Leaving it false where the context does collect timestamps is safe:
    /// no timings are harvested, and a profile capture reports
    /// `MissingGpuTimings` rather than misbehaving.
    pub gpu_timing: bool,
    /// Disable buffer lifetime aliasing (independent of `debug`).
    pub no_alias: bool,
    /// Keep every buffer host-visible instead of device-local.
    pub no_device_local: bool,
    /// Fill every allocation that holds no parameter with NaN (all bits set)
    /// instead of zero at session build. Constants are still uploaded, and
    /// inputs are whatever the caller writes. A kernel that reads memory no
    /// dispatch wrote — padding beyond a logical extent, a buffer another
    /// tenant of its allocation left behind, a fused-away producer — then
    /// yields NaN instead of a plausible zero. Testing aid.
    pub poison: bool,
    /// Skip zeroing named parameter buffers during session construction.
    ///
    /// This is disabled by default so an unset parameter has deterministic
    /// zero contents. Checkpoint loaders which guarantee that every parameter
    /// is written before the first step can enable it to avoid touching the
    /// complete model allocation twice.
    pub skip_parameter_zero: bool,
    /// One compute pass per dispatch — serial execution for bisection.
    pub serial_dispatch: bool,
    /// How [`Session::wait`] waits for a step. [`SessionOptions::from_env`]
    /// reads it from `MEGANEURA_WAIT`.
    pub wait: WaitPolicy,
    /// Dump dispatch order, provenance, accesses, and the alias map at
    /// session build.
    pub dump_plan: bool,
    /// Force-pin logical buffers by id/range, e.g. `"3,17,25-40"` — the
    /// aliasing-corruption bisection aid.
    pub pin_buffers: Option<String>,
    /// Largest parameter-arena chunk in bytes (default
    /// [`crate::memplan::ARENA_CHUNK_BYTES`]); smaller values spread the
    /// optimizer over more dispatches, for testing.
    pub arena_chunk_bytes: Option<usize>,
    /// Release the upload staging buffer after every upload to a
    /// device-local buffer instead of keeping one for the session. Keeping
    /// it is the default: a model with hundreds of parameters otherwise
    /// allocates and frees a staging buffer per parameter, which made
    /// Qwen3-0.6B take 5.7 s instead of 1.4 s to prepare on an RTX 5070.
    pub release_upload_staging: bool,
    /// Placement of parameter buffers that stay unaliased. `None` puts them
    /// in device-local memory (`Memory::DeviceTransient`) and uploads them
    /// through a staging buffer; `Some(Memory::Shared)` keeps them
    /// host-visible, and `Some(Memory::Device)` selects the other
    /// device-local allocator. Debug sessions and `no_device_local` keep
    /// every buffer host-visible.
    ///
    /// Host-visible VRAM is not all of VRAM: NVIDIA's driver serves about
    /// 4.5 GB of it on a 12 GB RTX 5070 even with resizable BAR, and the
    /// allocator then silently falls back to host-visible system memory,
    /// which the GPU reads over PCIe. Gemma 4 E4B's packed gate/up weights
    /// landed there and took 6x longer per decode token.
    pub device_parameters: Option<blade_graphics::Memory>,
    /// Automatically spill overflow read-only parameter allocations to host RAM
    /// (`Memory::Upload`) when device-local allocations would exceed the VRAM
    /// budget (or [`Self::device_memory_limit_bytes`]). KV caches (parameters
    /// written by dispatches), step-local activations, and trained parameters
    /// remain pinned in VRAM. On unified-memory GPUs where `Memory::Upload`
    /// shares the device-local heap, conservative hardware accounting is kept.
    pub spill_weights_to_host: bool,
    /// Optional explicit cap in bytes on device-local session allocations when
    /// [`Self::spill_weights_to_host`] is enabled; `None` uses the GPU's
    /// reported safe remaining VRAM budget.
    pub device_memory_limit_bytes: Option<u64>,
    /// Headroom (in bytes) subtracted from the spillover target so sibling
    /// sessions constructed afterwards (such as `Generator`'s decode session)
    /// still fit within the remaining VRAM budget.
    pub device_memory_reserve_bytes: u64,
    /// Directory to write every WGSL shader the session's pipeline layer
    /// compiles into, up front and during tuning. Debug hook: each file
    /// names the shader (or its entry point) and a content hash. Nothing
    /// is written when unset.
    pub wgsl_dump_dir: Option<String>,
}

/// Why [`Session::read_node`] could not return a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadNodeError {
    /// The node id has no buffer in the plan (out of range, or the plan
    /// predates provenance recording).
    UnknownNode,
    /// No node carries this name. Contains the names that do exist.
    UnknownName(Vec<String>),
    /// The value was eliminated by fusion: its buffer is never written.
    /// Rebuild with `build_session_unoptimized` / `MEGANEURA_OPTIMIZER=off`
    /// or mark the node as an output to keep it.
    FusedAway,
    /// The buffer shares a physical allocation with other values
    /// (lifetime aliasing), so its content after a step may belong to a
    /// later tenant. Build the session with [`SessionOptions::debug`] to
    /// pin everything.
    Aliased,
}

impl std::fmt::Display for ReadNodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            ReadNodeError::UnknownNode => write!(f, "node id has no buffer in the plan"),
            ReadNodeError::UnknownName(ref names) => {
                write!(f, "no node with this name; named nodes: {names:?}")
            }
            ReadNodeError::FusedAway => write!(
                f,
                "value was fused into a neighboring kernel and never materialized; \
                 rebuild unoptimized or mark it as an output"
            ),
            ReadNodeError::Aliased => write!(
                f,
                "buffer is lifetime-aliased and may hold a later value; \
                 use a debug session (SessionOptions {{ debug: true }})"
            ),
        }
    }
}

impl std::error::Error for ReadNodeError {}

/// One suspicious dispatch output found by [`Session::step_debug`].
#[derive(Clone, Debug)]
pub struct DispatchAnomaly {
    /// Index into `plan.dispatches`.
    pub dispatch: usize,
    /// Human-readable label (includes the graph-node name when present).
    pub label: String,
    /// Graph node ids this dispatch implements.
    pub origin: Vec<u32>,
    pub has_nan: bool,
    pub has_inf: bool,
    pub max_abs: f32,
}

/// Result of [`Session::step_debug`]: the per-dispatch numeric health scan.
#[derive(Clone, Debug, Default)]
pub struct DebugStepReport {
    /// Dispatches whose scanned primary-output prefix contains NaN/Inf,
    /// listed in plan order. Post-step scanning does not establish root cause.
    pub anomalies: Vec<DispatchAnomaly>,
    /// Dispatches skipped because their output buffer is aliased (only in
    /// non-debug sessions).
    pub skipped_aliased: usize,
}

/// A GPU allocation shared by one or more sessions. The final reference owns
/// destruction, which lets separately compiled execution shapes reuse model
/// parameters and state without duplicate uploads or double-free hazards.
struct PhysicalBuffer {
    gpu: Arc<Gpu>,
    handle: blade_graphics::Buffer,
}

impl Drop for PhysicalBuffer {
    fn drop(&mut self) {
        self.gpu.destroy_buffer(self.handle);
    }
}

struct UploadStaging {
    buffer: blade_graphics::Buffer,
    size: usize,
}

#[derive(Default)]
struct Readback {
    staging: Option<UploadStaging>,
    encoder: Option<blade_graphics::CommandEncoder>,
    // Mapped address and byte count: imported buffers may use a different heap.
    staged: HashMap<(usize, usize), bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShareParameterError {
    DifferentContext,
    UnknownTarget,
    UnknownSource,
    Incompatible { target: usize, source: usize },
}

impl std::fmt::Display for ShareParameterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::DifferentContext => write!(f, "sessions use different GPU contexts"),
            Self::UnknownTarget => write!(f, "target session has no parameter by that name"),
            Self::UnknownSource => write!(f, "source session has no parameter by that name"),
            Self::Incompatible { target, source } => write!(
                f,
                "parameter storage sizes differ: target needs {target} bytes, source has {source}"
            ),
        }
    }
}

impl std::error::Error for ShareParameterError {}

/// A compiled plan lowered for one device, as a session with the same
/// options would run it before tuning.
pub(crate) struct Lowered {
    /// The barrier groups are moved out into `groups`.
    pub plan: ExecutionPlan,
    pub groups: Vec<std::ops::Range<usize>>,
    pub preparation: Option<crate::compile::stages::Preparation>,
    /// The cooperative configuration that passed this device's probe.
    pub coop_config: Option<crate::codegen::CoopConfig>,
}

/// Lower `plan` for `gpu` under `opts`, as session construction does: probe
/// the cooperative configuration, then
/// [`ExecutionPlan::finalize_for_target`]. Builds no session. The probe runs
/// a small qualification kernel once per context.
pub(crate) fn lower(mut plan: ExecutionPlan, gpu: &Arc<Gpu>, opts: &SessionOptions) -> Lowered {
    let coop_caps = auto_tune(gpu, 0).coop_caps;
    let coop_config = {
        let _span = tracing::info_span!("coop_probe").entered();
        Session::select_coop_config(&coop_caps, opts.coop)
            .filter(|config| Session::coop_matmul_qualified(gpu, config))
    };
    if let Some(ref config) = coop_config {
        log::info!(
            "cooperative matrix enabled (tile={}×{}, {}, f32_tile={}, f16_shape={:?})",
            config.tile_rows(),
            config.tile_size,
            if config.use_f16_input {
                "f16→f32"
            } else {
                "f32"
            },
            coop_caps.f32_tile,
            coop_caps.f16_shape(),
        );
    } else {
        let info = gpu.device_information();
        log::info!(
            "no ordinary cooperative path on {} ({}) (f32_tile={}, f16_shape={:?}); checked typed paths remain device-qualified",
            info.device_name,
            info.driver_name,
            coop_caps.f32_tile,
            coop_caps.f16_shape(),
        );
    }

    let _span = tracing::info_span!("schedule").entered();
    let capabilities = gpu.capabilities();
    let preparation = plan.finalize_for_target(&crate::compile::lower::LowerTarget {
        coop_config: coop_config.as_ref(),
        capabilities: &capabilities,
        coop_policy: opts.coop,
        workgroup_matmul: opts.workgroup_matmul,
        serial_dispatch: opts.serial_dispatch,
        debug: opts.debug,
        prepare_outputs: &opts.prepare_outputs,
    });
    let groups = std::mem::take(&mut plan.groups);
    log::info!(
        "{} dispatches → {} barrier groups",
        plan.dispatches.len(),
        groups.len()
    );
    Lowered {
        plan,
        groups,
        preparation,
        coop_config,
    }
}

impl DebugStepReport {
    /// The first reported nonfinite primary-output prefix, if any.
    pub fn first_bad(&self) -> Option<&DispatchAnomaly> {
        self.anomalies.first()
    }
}

/// A compiled, ready-to-execute GPU session.
///
/// Holds all blade-graphics resources: context, buffers, pipelines.
/// Calling `step()` replays the pre-compiled dispatch sequence.
pub struct Session {
    gpu: Arc<Gpu>,
    /// Per-logical-buffer view: `buffers[i]` backs `BufferRef(i)`, at its
    /// offset within its physical allocation. Aliased logical buffers share
    /// a handle; the deduplicated owning handles live in `physical_buffers`.
    buffers: Vec<blade_graphics::BufferPiece>,
    /// One handle per physical allocation (what actually gets destroyed).
    physical_buffers: Vec<Arc<PhysicalBuffer>>,
    /// Logical-to-physical mapping, allocation sizes, and per-allocation
    /// device-local placement.
    alias: crate::memplan::AliasPlan,
    pipelines: Pipelines,
    /// Built on first use by [`Session::blend_parameters_from`].
    blend_pipeline: Option<blade_graphics::ComputePipeline>,
    /// Session policy/capabilities after the cooperative smoke test. Tuning
    /// must not re-enable a rejected or explicitly disabled implementation.
    coop_config: Option<crate::codegen::CoopConfig>,
    plan: ExecutionPlan,
    /// Pre-computed barrier groups: each range of dispatch indices shares one
    /// compute pass. Pass boundaries in blade emit ALL_COMMANDS barriers.
    groups: Vec<std::ops::Range<usize>>,
    /// Prefix of `groups` run by [`Session::prepare_step`], when
    /// [`SessionOptions::prepare_outputs`] is set.
    preparation: Option<crate::compile::stages::Preparation>,
    /// A prepared step awaits [`Session::finish_prepared_step`].
    step_prepared: bool,
    encoder: blade_graphics::CommandEncoder,
    /// Caller-selected upper bound on the submissions used by `step()`.
    /// See [`Session::set_submission_chunks`]. Always at least 1.
    submission_chunks: usize,
    sync_point: Option<blade_graphics::SyncPoint>,
    /// Latest caller submission carrying work from [`Session::record`], as
    /// reported through [`Session::track_submission`]. Waited on alongside
    /// `sync_point`; it has no timings to harvest from `encoder`.
    external_sync_point: Option<blade_graphics::SyncPoint>,
    /// Calibrated timings harvested when the most recent submission completed.
    last_gpu_timings: Option<crate::profiler::GpuTimings>,
    /// This session's context collects pass timestamps. See
    /// [`SessionOptions::gpu_timing`]; asking an encoder for timings it was
    /// not set up to collect panics, so this gates every harvest.
    gpu_timing: bool,
    /// See [`SessionOptions::wait`].
    wait_policy: WaitPolicy,
    /// When set, run in multi-pass mode over this range of dispatch indices:
    /// one compute pass with an individual GPU timestamp per dispatch inside
    /// the range, ordinary grouped passes outside it. Enables
    /// `dump_gpu_timings()`. See [`Session::set_profiling_window`].
    profile_window: Option<std::ops::Range<usize>>,
    /// Plan dispatch behind each compute pass the last profiled `step()`
    /// encoded, in pass order. `None` marks a grouped pass that batched many
    /// dispatches under one timestamp.
    profiled_pass_map: Vec<Option<usize>>,
    /// Debug session: aliasing off, every buffer host-visible, all node
    /// values readable via [`Session::read_node`].
    debug: bool,
    /// Optimizer / gradient scratch (Adam m/v, clip acc, grad-accum) live
    /// in device-local memory. False when `debug` or `no_device_local`.
    optimizer_device: bool,
    /// Per logical buffer: written by any dispatch or session setup.
    written: Vec<bool>,
    /// Active SGD learning rate. When set, every `step()` appends SGD
    /// updates to the same GPU submission (avoiding a separate submit/wait
    /// cycle). Persistent: stays in effect across `step()` calls until
    /// overridden by another `set_learning_rate` / `set_adam` call or
    /// cleared via `clear_optimizer()`.
    pending_lr: Option<f32>,
    /// Adam/LaProp moments `(m, v)` with the optimizer chunks' layout,
    /// absent until configured or restored.
    adam_state: Option<(optimizer::ChunkBuffers, optimizer::ChunkBuffers)>,
    /// Layout of the trainable pairs for the optimizer passes.
    optimizer_chunks: Vec<optimizer::Chunk>,
    /// Host-visible segment table the optimizer passes read.
    optimizer_segments: Option<blade_graphics::Buffer>,
    /// Contents last written to `optimizer_segments`. The table is only
    /// rewritten when it changes, so a step recorded while an earlier one is
    /// in flight does not touch memory the GPU may be reading.
    optimizer_table: Vec<optimizer::Segment>,
    /// Optional exact temporal sum of grouped gradient L2 norms for one
    /// parameter. Adam already visits every scalar gradient, so collecting
    /// this diagnostic does not require another dispatch or shader variant.
    adam_grouped_grad_norm: Option<AdamGroupedGradNorm>,
    /// Single-element f32 holding the sum of squares of all gradient
    /// buffers in the current step(). Written by the final GradClipNormSq
    /// dispatch, consumed by GradClipScale. `None` when the plan has no
    /// trainable parameters.
    grad_clip_acc: Option<blade_graphics::Buffer>,
    /// Two f32 per clip workgroup (see [`grad_clip_workgroups`]): global
    /// clipping uses the first half as squared partial sums for
    /// `grad_clip_acc`, adaptive clipping stores (param², grad²) pairs.
    /// `None` without trainable parameters.
    grad_clip_partials: Option<blade_graphics::Buffer>,
    /// One adaptive-clip scale per parameter.
    agc_scales: Option<blade_graphics::Buffer>,
    /// Persistent per-parameter gradient accumulators (parallel to
    /// `plan.param_grad_pairs`). When `grad_accum_scale` is `Some`, each
    /// `step()` adds `grad * scale` into these instead of letting the
    /// optimizer read the single-step grad — giving PyTorch-style
    /// temporal accumulation. Allocated lazily on first
    /// `set_grad_accumulate`; cleared by `zero_grad`.
    grad_accum: Option<optimizer::ChunkBuffers>,
    /// `Some(scale)` enables temporal accumulation (`scale` = 1/micro so
    /// the accumulator holds the mean grad); `None` = direct optimizer
    /// reads of the per-step grad (default).
    grad_accum_scale: Option<f32>,
    /// Adam step counter.
    adam_step: u32,
    /// Active adaptive optimizer parameters. Adam and LaProp share the same
    /// two moment buffers but differ in whether momentum is accumulated
    /// before or after RMS normalization.
    pending_adam: Option<(f32, f32, f32, f32, AdaptiveOptimizer)>,
    /// Decoupled weight-decay coefficient (AdamW). 0.0 = plain Adam.
    adam_wd: f32,
    /// Maximum L2 norm of the per-step concatenated gradient. When set,
    /// `step()` splits its submission so it can read all gradient buffers
    /// to CPU between backward and optimizer, scale them by
    /// `min(1, max_norm / total_norm)`, and submit the optimizer pass
    /// with bounded gradients. Persists across calls (set once at agent
    /// build, not per-step). `None` (default) is the unclipped fast path.
    pending_grad_clip: Option<f32>,
    /// Per-parameter adaptive gradient clipping `(clip, minimum_param_norm)`.
    pending_agc: Option<(f32, f32)>,
    /// Clip cadence: when grad clipping is enabled, only compute the clip
    /// every N `step()` calls. N=1 (default) clips every step (PyTorch
    /// semantics). N>1 amortizes the extra submit/readback cost — the
    /// NaN-collapse failure mode accumulates over thousands of steps so
    /// clipping every ~5-10 steps still bounds the runaway. Internal
    /// counter `grad_clip_tick` advances each step.
    grad_clip_every: u32,
    grad_clip_tick: u32,
    /// Per-parameter learning rate multipliers, keyed by name prefix.
    /// When the SGD/Adam update applies to a parameter whose name starts
    /// with one of these prefixes, the effective LR is `base_lr * mul`.
    /// Longest-prefix-match wins; default multiplier is 1.0. Empty by
    /// default (preserves base LR for all params).
    lr_multipliers: Vec<(String, f32)>,
    /// Packed HorizontalConcat restage: source uploads write a column
    /// range into this host copy, which is then uploaded as a whole.
    packed_concat_staging: HashMap<crate::compile::BufferRef, Vec<u8>>,
    upload_staging: RefCell<Option<UploadStaging>>,
    readback: RefCell<Readback>,
    release_upload_staging: bool,
    /// Parameter-invariant dispatches may be skipped at all: the session
    /// has no gradients, and none of their inputs is shared with or
    /// imported from storage this session cannot watch.
    invariants_cacheable: bool,
    /// Their outputs hold for the current parameters. Set once a step the
    /// session submits itself has run them; a host write to one of their
    /// inputs clears it. A step recorded for the caller neither reads nor
    /// sets it, because the session cannot tell when that recording runs,
    /// or whether it does.
    invariants_valid: std::cell::Cell<bool>,
}

// SAFETY: a session owns or reference-counts every GPU object it contains.
// Blade's Vulkan encoder is not auto-Send only because its persistently mapped
// scratch allocation is represented by a raw pointer; moving the encoder does
// not move or invalidate that allocation. Metal and Vulkan permit their
// command objects to be used from another host thread when externally
// synchronized. Session's mutating/submit/read methods require `&mut self`, so
// transferring ownership is safe; Session intentionally remains !Sync.
unsafe impl Send for Session {}

#[cfg(test)]
mod session_thread_traits {
    use super::Session;

    #[test]
    fn session_can_transfer_between_serial_workers() {
        fn assert_send<T: Send>() {}
        assert_send::<Session>();
    }
}

struct AdamGroupedGradNorm {
    param_index: usize,
    group_size: u32,
    len: usize,
    buffer: blade_graphics::Buffer,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
enum AdaptiveOptimizer {
    Adam = 0,
    LaProp = 1,
}

/// Identifies a graph-facing slot that can be backed by an imported
/// external buffer. See [`Session::bind_external_buffer`].
#[derive(Clone, Copy, Debug)]
pub enum ExternalSlot<'a> {
    /// Graph input declared by `Graph::input(name, ...)`.
    Input(&'a str),
    /// Graph parameter declared by `Graph::parameter(name, ...)`.
    Parameter(&'a str),
    /// Graph output, by index. Index 0 is the primary output.
    Output(usize),
}

/// Error returned by [`Session::bind_external_buffer`].
#[derive(Debug)]
pub enum ExternalBindError {
    /// No input/parameter of that name, or output index out of range.
    UnknownSlot,
    /// The external handle's backing memory is smaller than the slot.
    TooSmall { required: u64, got: u64 },
}

impl std::fmt::Display for ExternalBindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::UnknownSlot => write!(f, "no graph slot with the given name/index"),
            Self::TooSmall { required, got } => write!(
                f,
                "external buffer too small: got {got} bytes, need at least {required}"
            ),
        }
    }
}

impl std::error::Error for ExternalBindError {}

/// Error returned by [`Session::record`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordError {
    /// Temporal gradient accumulation is enabled. Its step needs a
    /// submission boundary between accumulating and applying the update,
    /// which a caller-owned encoder cannot provide.
    GradAccumulation,
}

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::GradAccumulation => write!(
                f,
                "a step with gradient accumulation cannot be recorded into a caller's encoder"
            ),
        }
    }
}

impl std::error::Error for RecordError {}

/// Workgroups the global gradient-norm pass gives one parameter.
///
/// About 16 elements per lane, so small tensors keep one workgroup and the
/// embedding tables that dominate a language model spread across the device
/// instead of streaming through a single workgroup.
/// `piece` advanced by `offset` bytes.
fn piece_at(piece: blade_graphics::BufferPiece, offset: u64) -> blade_graphics::BufferPiece {
    blade_graphics::BufferPiece {
        buffer: piece.buffer,
        offset: piece.offset + offset,
    }
}

fn create_optimizer_buffer(
    gpu: &Gpu,
    name: &str,
    size: u64,
    device_local: bool,
    device_bufs: &mut Vec<(blade_graphics::Buffer, u64)>,
) -> blade_graphics::Buffer {
    let buf = gpu.create_buffer(blade_graphics::BufferDesc {
        name,
        size,
        memory: if device_local {
            blade_graphics::Memory::DeviceTransient
        } else {
            blade_graphics::Memory::Shared
        },
    });
    if device_local {
        device_bufs.push((buf, size));
    } else {
        unsafe {
            std::ptr::write_bytes(buf.data(), 0, size as usize);
        }
    }
    buf
}

/// Equal allocation sizes alone do not make fused parameter contents equal.
fn parameter_storage_matches(
    target_plan: &ExecutionPlan,
    target: BufferRef,
    source_plan: &ExecutionPlan,
    source: BufferRef,
) -> bool {
    let target_recipe = target_plan
        .derived_params
        .iter()
        .find(|derived| derived.0 == target)
        .map(|derived| (&derived.1, &derived.2));
    let source_recipe = source_plan
        .derived_params
        .iter()
        .find(|derived| derived.0 == source)
        .map(|derived| (&derived.1, &derived.2));
    target_plan.buffers[target.0 as usize] == source_plan.buffers[source.0 as usize]
        && target_plan.weight_buffers.get(&target) == source_plan.weight_buffers.get(&source)
        && target_plan.param_types.get(&target) == source_plan.param_types.get(&source)
        && target_recipe == source_recipe
}

/// Parameter bindings reused at construction, also used to budget search plans.
pub(crate) fn shared_parameters(
    plan: &ExecutionPlan,
    source: &ExecutionPlan,
    immutable_only: bool,
) -> Vec<(BufferRef, BufferRef)> {
    let writes = |plan: &ExecutionPlan| -> std::collections::HashSet<BufferRef> {
        if !immutable_only {
            return Default::default();
        }
        plan.dispatches
            .iter()
            .flat_map(|d| std::iter::once(d.output_buffer).chain(d.extra_outputs.iter().copied()))
            .collect()
    };
    let (target_writes, source_writes) = (writes(plan), writes(source));
    plan.param_buffers
        .iter()
        .filter_map(|&(ref name, target)| {
            let source_buffer = source
                .param_buffers
                .iter()
                .find(|entry| entry.0 == *name)?
                .1;
            if target_writes.contains(&target) || source_writes.contains(&source_buffer) {
                return None;
            }
            if !parameter_storage_matches(plan, target, source, source_buffer) {
                return None;
            }
            Some((target, source_buffer))
        })
        .collect()
}

impl Session {
    /// Select the safest cooperative matrix config from GPU capabilities.
    /// Prefers f32 operands for training correctness. The f16-input path
    /// remains opt-in because rounding compounds across deep training graphs.
    fn select_coop_config(
        caps: &crate::codegen::CoopCaps,
        policy: CoopPolicy,
    ) -> Option<crate::codegen::CoopConfig> {
        use crate::codegen::CoopConfig;
        // Escape hatch for diagnosing coop-matrix numerical bugs.
        if policy == CoopPolicy::Disabled {
            log::warn!("cooperative matrices disabled by policy — forcing scalar matmul");
            return None;
        }
        let caps = policy.filter_caps(*caps);
        log::info!(
            "coop caps: f16_shape={:?}, f32_tile={}",
            caps.f16_shape(),
            caps.f32_tile
        );
        // Prefer f32 cooperative tiles. f16-only devices (including rectangular
        // 8×16×16 XMX hardware) enable the f16 path for precision-insensitive
        // work; `select_variants` keeps derivative work scalar unless the
        // caller explicitly opts into raw f16 via `CoopPolicy::AllowF16`.
        if caps.f32_tile > 0 {
            Some(CoopConfig::square(caps.f32_tile, false))
        } else {
            caps.f16_shape()
                .map(|shape| CoopConfig::from_shape(shape, true))
        }
    }

    /// [`Self::test_coop_matmul`], once per context and configuration.
    /// The test compiles and runs a kernel, and its answer does not change
    /// for a context, so later sessions on it reuse the result.
    fn coop_matmul_qualified(gpu: &Arc<Gpu>, config: &crate::codegen::CoopConfig) -> bool {
        static PROBES: ContextProbes<crate::codegen::CoopConfig> =
            std::sync::Mutex::new(Vec::new());
        qualified_once(&PROBES, gpu, *config, || {
            Self::test_coop_matmul(gpu, config)
        })
    }

    /// Run a tiny cooperative matmul and check the result.
    /// Returns false if the GPU doesn't support the required cooperative
    /// matrix types (e.g. AMD RADV advertises the extension but rejects
    /// the specific f32 matrix shapes).
    fn test_coop_matmul(gpu: &Gpu, config: &crate::codegen::CoopConfig) -> bool {
        use crate::codegen::ShaderGroup;

        let subgroup = gpu.capabilities().subgroup_size;
        if !(config.tile_size == 8 && !config.use_f16_input)
            && subgroup != 0
            && !crate::codegen::subgroup_kernel_width(subgroup)
        {
            log::warn!("skipping cooperative matmul probe: unsupported subgroup width {subgroup}");
            return false;
        }
        let sm = crate::codegen::generate_module_coop_weighted(
            ShaderGroup::MatMul,
            config,
            crate::compile::WeightFormat::F32,
            subgroup,
        );
        // Test with a multi-tile matmul using varying values. A uniform
        // pattern like A[i,j]=i+1, B[i,j]=j+1 misses bugs where the shader
        // loses index dependence (e.g. coop-load layout mismatches that
        // only surface when neighboring K-indices carry different weights).
        let ot = config.matmul_output_tile() as usize;
        let m: usize = ot * 2; // 2 row tiles
        let inner: usize = ot * 2; // 2 K-tiles (exercises K-loop accumulation)
        let n_out: usize = ot * 2; // 2 column tiles
        // Deterministic varying values that depend on both row and column.
        // Keep magnitudes modest so f16 coop paths don't overflow.
        let fill =
            |idx: usize, dim: usize| -> f32 { (((idx * 31 + dim * 7) % 17) as f32 - 8.0) * 0.125 };
        let a: Vec<f32> = (0..m * inner)
            .map(|index| fill(index / inner, index % inner))
            .collect();
        let b: Vec<f32> = (0..inner * n_out)
            .map(|index| fill(index / n_out + 100, index % n_out + 200))
            .collect();
        let mut expected = vec![0.0f32; m * n_out];
        for i in 0..m {
            for j in 0..n_out {
                let mut acc = 0.0f32;
                for p in 0..inner {
                    acc += a[i * inner + p] * b[p * n_out + j];
                }
                expected[i * n_out + j] = acc;
            }
        }
        let tile = config.matmul_output_tile();
        let probe = MatMulProbe {
            pipeline: "coop_probe",
            pass: "coop_test",
            buffers: ["test_a", "test_b", "test_c"],
            a: bytemuck::cast_slice(&a),
            b: bytemuck::cast_slice(&b),
            // NaN outputs expose a kernel that did not store.
            c_fill: f32::NAN,
            params: MatMulParams {
                m: m as u32,
                n: n_out as u32,
                k: inner as u32,
                _pad: 0,
            },
            groups: [(m as u32).div_ceil(tile), (n_out as u32).div_ceil(tile), 1],
        };
        let Some(result) = run_matmul_probe(gpu, sm, "cooperative matmul", probe) else {
            return false;
        };

        // Compare against CPU-computed reference. f16 coop paths accumulate
        // in f32 but the inputs are truncated, so leave ~5% slack per term.
        let tol = 0.05 * (inner as f32);
        let Some(lane) = first_probe_mismatch(&result, &expected, tol) else {
            return true;
        };
        log::warn!(
            "coop self-test FAILED (m={m}, n={n_out}, k={inner}, tile={}, tol={tol:.3}): \
             element {lane} is {} instead of {}",
            config.tile_size,
            result[lane],
            expected[lane],
        );
        log::warn!("  got row 0: {:?}", &result[..n_out.min(8)]);
        log::warn!("  want row 0: {:?}", &expected[..n_out.min(8)]);
        false
    }

    /// Create a session from a compiled execution plan.
    ///
    /// Reuses the process-default GPU context. Use [`Session::with_context`]
    /// to share a context with an existing Blade-based renderer instead.
    pub fn new(plan: ExecutionPlan) -> Self {
        Self::with_context(plan, default_gpu_context())
    }

    /// Create a session that reuses an externally-owned Blade GPU context,
    /// with explicit session options. [`Session::with_context`] is the
    /// defaults-taking shorthand.
    pub fn with_context_opts(plan: ExecutionPlan, gpu: Arc<Gpu>, opts: SessionOptions) -> Self {
        Self::build_session_impl(plan, gpu, opts, None, false)
    }

    pub(crate) fn with_context_opts_sharing(
        plan: ExecutionPlan,
        gpu: Arc<Gpu>,
        opts: SessionOptions,
        parameter_source: Option<&mut Session>,
    ) -> Self {
        Self::build_session_impl(plan, gpu, opts, parameter_source, false)
    }

    /// A measured-search challenger, constructed on the idle incumbent's
    /// identically stored parameters that neither program writes. Written
    /// parameters are search state, reset between trials, so they stay private.
    pub(crate) fn with_context_opts_inheriting(
        plan: ExecutionPlan,
        gpu: Arc<Gpu>,
        opts: SessionOptions,
        incumbent: &mut Session,
    ) -> Self {
        Self::build_session_impl(plan, gpu, opts, Some(incumbent), true)
    }

    /// Create a session that reuses an externally-owned Blade GPU context.
    ///
    /// Intended for embedding: a host application (renderer, game) creates
    /// the `blade_graphics::Context`, wraps it in `Arc`, and hands a clone
    /// to meganeura. Both sides share the same device and queue. The
    /// session destroys only the resources it allocated — buffers,
    /// pipelines, the command encoder — on drop; the context is released
    /// once the last `Arc` clone is dropped.
    pub fn with_context(plan: ExecutionPlan, gpu: Arc<Gpu>) -> Self {
        Self::build_session_impl(plan, gpu, SessionOptions::default(), None, false)
    }

    fn build_session_impl(
        plan: ExecutionPlan,
        gpu: Arc<Gpu>,
        opts: SessionOptions,
        mut parameter_source: Option<&mut Session>,
        immutable_only: bool,
    ) -> Self {
        if let Some(source) = parameter_source.as_deref_mut() {
            assert!(
                Arc::ptr_eq(&gpu, &source.gpu),
                "parameter source uses a different GPU context"
            );
            source.wait();
            // Either session may now change the other's parameters.
            source.invariants_cacheable = false;
        }
        let invariants_cacheable = parameter_source.is_none()
            && plan.param_grad_pairs.is_empty()
            && plan.dispatches.iter().any(|d| d.parameter_invariant);
        log::debug!(target: "meganeura::submission", "session build begin, {} dispatches", plan.dispatches.len());
        let _session_span = tracing::info_span!(
            "session_init",
            dispatches = plan.dispatches.len(),
            buffers = plan.buffers.len()
        )
        .entered();
        let Lowered {
            plan,
            groups,
            preparation,
            coop_config,
        } = lower(plan, &gpu, &opts);

        // Lifetime-based buffer aliasing: step-local intermediates with
        // disjoint live ranges (at barrier-group granularity) share one
        // physical allocation. See `memplan` for the safety argument.
        // Debug sessions keep every logical buffer distinct and
        // host-visible so any node's value can be read back after a step.
        let memory_plan_span = tracing::info_span!("memory_plan").entered();
        let mut alias = if opts.debug || opts.no_alias {
            if opts.debug {
                log::info!("debug session: buffer aliasing disabled");
            } else {
                log::info!("MEGANEURA_NO_ALIAS: buffer aliasing disabled");
            }
            crate::memplan::plan_no_alias(&plan, &groups, opts.pin_buffers.as_deref())
        } else {
            crate::memplan::plan_buffer_aliasing(&plan, &groups, opts.pin_buffers.as_deref())
        };
        alias.pack_arena(
            &plan,
            opts.arena_chunk_bytes
                .unwrap_or(crate::memplan::ARENA_CHUNK_BYTES),
        );
        let device_parameters = match opts.device_parameters {
            None => Some(blade_graphics::Memory::DeviceTransient),
            Some(blade_graphics::Memory::Shared) => None,
            explicit => explicit,
        };
        // Only a parameter-bearing physical allocation may be
        // relocated, and it must be on its own physical buffer.
        let mut parameter_memory = vec![None; alias.sizes.len()];
        if let Some(memory) = device_parameters {
            for buffer in plan
                .param_buffers
                .iter()
                .map(|entry| entry.1)
                .chain(plan.derived_params.iter().map(|entry| entry.0))
            {
                if plan.input_buffers.iter().any(|entry| entry.1 == buffer)
                    || plan.constant_buffers.iter().any(|entry| entry.0 == buffer)
                    || plan.uniform_constants.iter().any(|entry| entry.0 == buffer)
                    || plan.loss_buffer == Some(buffer)
                    || !plan.buffers[buffer.0 as usize].is_multiple_of(4)
                    || plan
                        .param_types
                        .get(&buffer)
                        .is_some_and(|ty| !ty.size_bytes().is_multiple_of(4))
                {
                    continue;
                }
                let physical = alias.map[buffer.0 as usize];
                // Its own pinned allocation, or a parameter arena.
                assert!(
                    alias.arena.iter().any(|chunk| chunk.params == physical)
                        || alias
                            .map
                            .iter()
                            .enumerate()
                            .all(|(i, &p)| p != physical || i == buffer.0 as usize),
                    "device parameter must have its own pinned allocation"
                );
                alias.device_local[physical] = true;
                parameter_memory[physical] = Some(memory);
            }
        }
        // Step-local intermediates default to device-local memory on the
        // theory that host-visible (ReBAR) traffic is slower on discrete
        // boards; kill switch for measurement and UMA debugging.
        if opts.debug || opts.no_device_local {
            if !opts.debug {
                log::info!("MEGANEURA_NO_DEVICE_LOCAL: all buffers host-visible");
            }
            alias.device_local.fill(false);
            parameter_memory.fill(None);
        }
        // Install compatible donor bindings before budgeting or allocating.
        // A parameter in an arena leaves that arena as an individual piece;
        // this preserves the donor's offset and lets the optimizer treat the
        // rebound parameter exactly like a post-construction share.
        let mut provided_physical = vec![None; alias.sizes.len()];
        let mut provided_parameters = 0usize;
        if let Some(source) = parameter_source.as_deref() {
            for (target, source_buffer) in shared_parameters(&plan, &source.plan, immutable_only) {
                let target_index = target.0 as usize;
                let source_index = source_buffer.0 as usize;
                let source_physical = source.alias.map[source_index];
                let physical = alias.rebind(
                    target_index,
                    plan.buffers[target_index],
                    source.alias.offsets[source_index],
                    source.alias.device_local[source_physical],
                );
                provided_physical.resize(alias.sizes.len(), None);
                provided_physical[physical] =
                    Some(Arc::clone(&source.physical_buffers[source_physical]));
                provided_parameters += 1;
            }
        }
        // A fully donated parameter arena no longer has logical tenants. Keep
        // a harmless minimum-sized backing slot because optimizer metadata
        // retains its physical index, but do not reserve the arena's capacity.
        parameter_memory.resize(alias.sizes.len(), None);
        for physical in 0..alias.sizes.len() {
            if provided_physical[physical].is_none() && !alias.map.contains(&physical) {
                alias.sizes[physical] = 0;
                alias.device_local[physical] = false;
                parameter_memory[physical] = None;
            }
        }
        if provided_parameters != 0 {
            log::info!("reused {provided_parameters} parameter allocations from donor session");
        }
        let extra_device_bytes = usize::from(!plan.param_grad_pairs.is_empty()) * 4;
        let off_heap_upload = if opts.spill_weights_to_host {
            upload_leaves_device_heap(&gpu)
        } else {
            false
        };
        let stats = if opts.spill_weights_to_host {
            gpu.memory_stats()
        } else {
            blade_graphics::MemoryStats::default()
        };
        let spill_budget = plan_spill_budget(
            opts.spill_weights_to_host,
            opts.device_memory_limit_bytes,
            opts.device_memory_reserve_bytes,
            stats.usage,
            stats.budget,
            off_heap_upload,
        );
        if let Some(spill_target) = spill_budget.spill_target {
            let (spilled_count, spilled_bytes) = spill_overflow_weights(
                &plan,
                &mut alias,
                &mut parameter_memory,
                &provided_physical,
                extra_device_bytes,
                spill_target,
            );
            if spilled_count > 0 {
                log::info!(
                    "VRAM spillover: moved {spilled_count} read-only weights ({:.1} MB) to host Memory::Upload (target {:.1} MB, off_heap={off_heap_upload}); KV caches and activations remain pinned in VRAM",
                    spilled_bytes as f64 / 1e6,
                    spill_target as f64 / 1e6,
                );
            }
        }
        let alias = alias;
        let optimizer_chunks = optimizer::chunks(&plan, &alias);
        // Debug aid: dump dispatch order, declared accesses, and the
        // alias map for corruption bisection (see MEGANEURA_PIN_BUFS).
        if opts.dump_plan {
            for (gi, range) in groups.iter().enumerate() {
                for i in range.clone() {
                    let d = &plan.dispatches[i];
                    eprintln!(
                        "g{gi:03} d{i:03} {} nodes={:?} coop={} epilogue={} in={:?} out={} wg={:?} params={:?}",
                        if d.label.is_empty() {
                            format!("{:?}", d.shader)
                        } else {
                            d.label.clone()
                        },
                        d.origin,
                        d.use_coop(),
                        d.matmul_epilogue.is_some(),
                        d.input_buffers.iter().map(|b| b.0).collect::<Vec<_>>(),
                        d.output_buffer.0,
                        d.workgroups,
                        d.params
                    );
                }
            }
            for (i, &phys) in alias.map.iter().enumerate() {
                eprintln!(
                    "buf {i:03} ({} B) -> phys {phys} ({} B)",
                    plan.buffers[i], alias.sizes[phys]
                );
            }
        }
        log::info!(
            "buffer aliasing: {} logical buffers ({:.1} MB) -> {} allocations ({:.1} MB, {:.1} MB device-local)",
            plan.buffers.len(),
            alias.logical_bytes(&plan.buffers) as f64 / 1e6,
            alias.sizes.len(),
            alias.physical_bytes() as f64 / 1e6,
            alias.device_local_bytes() as f64 / 1e6,
        );
        let physical_allocation_bytes = alias
            .sizes
            .iter()
            .zip(&provided_physical)
            .try_fold(0usize, |sum, (&size, provided)| {
                sum.checked_add(if provided.is_none() {
                    aligned_allocation_bytes(size)
                } else {
                    0
                })
            })
            .expect("session allocation size overflow");
        let planned_allocation_bytes = physical_allocation_bytes
            .checked_add(extra_device_bytes)
            .expect("session allocation size overflow");
        let device_allocation_bytes = alias
            .sizes
            .iter()
            .zip(&alias.device_local)
            .zip(&provided_physical)
            .try_fold(extra_device_bytes, |sum, ((&size, &device), provided)| {
                sum.checked_add(if device && provided.is_none() {
                    aligned_allocation_bytes(size)
                } else {
                    0
                })
            })
            .expect("session device allocation size overflow");
        if let Some(cap) = spill_budget.explicit_cap {
            ensure_explicit_device_memory_limit(
                device_allocation_bytes,
                "session device-local buffers",
                cap,
            );
        }
        if spill_budget.preflight_device_only {
            ensure_device_memory_budget(
                &gpu,
                device_allocation_bytes,
                "session device-local buffers",
            );
        } else {
            ensure_device_memory_budget(&gpu, planned_allocation_bytes, "session buffers");
        }
        drop(memory_plan_span);
        let parameter_allocations = {
            let mut allocations = vec![false; alias.sizes.len()];
            for &(_, buffer) in &plan.param_buffers {
                allocations[alias.map[buffer.0 as usize]] = true;
            }
            allocations
        };
        let shared_allocations = alias
            .device_local
            .iter()
            .zip(&provided_physical)
            .filter(|&(device, provided)| !*device && provided.is_none())
            .count();
        let device_allocations = alias
            .device_local
            .iter()
            .zip(&provided_physical)
            .filter(|&(device, provided)| *device && provided.is_none())
            .count();
        let shared_bytes = alias
            .sizes
            .iter()
            .zip(&alias.device_local)
            .zip(&provided_physical)
            .filter_map(|((&size, &device), provided)| {
                (!device && provided.is_none()).then_some(aligned_allocation_bytes(size))
            })
            .sum::<usize>();
        let device_bytes = physical_allocation_bytes - shared_bytes;
        let zero_on_init: Vec<bool> = alias
            .device_local
            .iter()
            .enumerate()
            .map(|(index, _)| {
                provided_physical[index].is_none()
                    && (!opts.skip_parameter_zero || !parameter_allocations[index])
            })
            .collect();
        let fill_byte: Vec<u8> = parameter_allocations
            .iter()
            .map(|&parameter| if opts.poison && !parameter { 0xFF } else { 0 })
            .collect();
        let shared_zero_allocations = alias
            .device_local
            .iter()
            .zip(&zero_on_init)
            .filter(|&(device, zero)| !*device && *zero)
            .count();
        let shared_zero_bytes = alias
            .sizes
            .iter()
            .zip(&alias.device_local)
            .zip(&zero_on_init)
            .filter_map(|((&size, &device), &zero)| {
                (!device && zero).then_some(aligned_allocation_bytes(size))
            })
            .sum::<usize>();
        let buffer_alloc_span = tracing::info_span!(
            "buffer_alloc",
            allocations = alias.sizes.len(),
            bytes = planned_allocation_bytes,
            shared_bytes,
            device_bytes,
        )
        .entered();
        let physical_buffers: Vec<Arc<PhysicalBuffer>> = {
            let _span = tracing::info_span!(
                "buffer_create",
                shared_allocations,
                shared_bytes,
                device_allocations,
                device_bytes,
                trace_min_duration_us = 1_000u64,
            )
            .entered();
            let mut slots = provided_physical;
            let mut create_class = |device_local: bool| {
                for (i, &size) in alias.sizes.iter().enumerate() {
                    if slots[i].is_some() || alias.device_local[i] != device_local {
                        continue;
                    }
                    // Whole vec4s: kernels that read a tensor as
                    // `array<vec4<f32>>` reach its last elements only when
                    // the binding covers the vec4 that holds them.
                    let size = aligned_allocation_bytes(size);
                    let handle = gpu.create_buffer(blade_graphics::BufferDesc {
                        name: &format!("buf_{}", i),
                        size: size as u64,
                        memory: if device_local {
                            parameter_memory[i].unwrap_or(blade_graphics::Memory::DeviceTransient)
                        } else {
                            let mem = parameter_memory[i].unwrap_or(blade_graphics::Memory::Shared);
                            debug_assert!(
                                matches!(
                                    mem,
                                    blade_graphics::Memory::Shared | blade_graphics::Memory::Upload
                                ),
                                "host-visible buffer must use Shared or Upload memory, got {mem:?}"
                            );
                            mem
                        },
                    });
                    slots[i] = Some(Arc::new(PhysicalBuffer {
                        gpu: Arc::clone(&gpu),
                        handle,
                    }));
                }
            };
            {
                let _span = tracing::info_span!(
                    "buffer_create_shared",
                    allocations = shared_allocations,
                    bytes = shared_bytes,
                    trace_min_duration_us = 1_000u64,
                )
                .entered();
                create_class(false);
            }
            {
                let _span = tracing::info_span!(
                    "buffer_create_device",
                    allocations = device_allocations,
                    bytes = device_bytes,
                    trace_min_duration_us = 1_000u64,
                )
                .entered();
                create_class(true);
            }
            slots
                .into_iter()
                .map(|slot| slot.expect("every physical allocation was created"))
                .collect()
        };
        // Zero-fill to prevent NaN from uninitialized padding regions (coop
        // tiles read/write full tiles beyond logical dimensions). A caller
        // which promises to initialize all parameters may skip those buffers;
        // every other host-visible allocation remains deterministic.
        {
            let _span = tracing::info_span!(
                "buffer_zero_host",
                allocations = shared_zero_allocations,
                bytes = shared_zero_bytes,
                trace_min_duration_us = 1_000u64,
            )
            .entered();
            for (index, buffer) in physical_buffers.iter().enumerate() {
                if !alias.device_local[index] && zero_on_init[index] {
                    unsafe {
                        std::ptr::write_bytes(
                            buffer.handle.data(),
                            fill_byte[index],
                            alias.sizes[index].max(4),
                        );
                    }
                }
            }
        }
        let buffers: Vec<blade_graphics::BufferPiece> = alias
            .map
            .iter()
            .zip(&alias.offsets)
            .map(|(&p, &offset)| physical_buffers[p].handle.at(offset as u64))
            .collect();

        // Upload constant buffer data (gradient constants, scale factors, etc.)
        {
            let _span = tracing::info_span!(
                "buffer_constants",
                buffers = plan.constant_buffers.len() + plan.uniform_constants.len(),
                trace_min_duration_us = 1_000u64,
            )
            .entered();
            for &(buf_ref, ref data) in &plan.constant_buffers {
                let buffer = &buffers[buf_ref.0 as usize];
                unsafe {
                    let ptr = buffer.data() as *mut f32;
                    std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
                }
            }
            for &(buf_ref, value) in &plan.uniform_constants {
                let buffer = &buffers[buf_ref.0 as usize];
                let logical_bytes = plan.logical_buffer_bytes(buf_ref);
                let physical_bytes = plan.buffers[buf_ref.0 as usize];
                let elems = logical_bytes / std::mem::size_of::<f32>();
                unsafe {
                    let ptr = buffer.data() as *mut f32;
                    std::slice::from_raw_parts_mut(ptr, elems).fill(value);
                    if physical_bytes > logical_bytes {
                        std::ptr::write_bytes(
                            buffer.data().add(logical_bytes),
                            0,
                            physical_bytes - logical_bytes,
                        );
                    }
                }
            }
        }
        drop(buffer_alloc_span);

        let pipelines = {
            let _span = tracing::info_span!("pipeline_set").entered();
            Pipelines::new(
                &gpu,
                &plan,
                coop_config.as_ref(),
                opts.wgsl_dump_dir.as_deref(),
            )
        };
        let mut encoder = {
            let _span = tracing::info_span!("encoder_create").entered();
            gpu.create_command_encoder(blade_graphics::CommandEncoderDesc {
                name: "meganeura",
                buffer_count: 2,
                manual_barriers: false,
            })
        };

        // Zero-fill device-local allocations on the GPU (no host pointer).
        // One submission at build time; the wait below orders it before
        // the first step()'s reads.
        let device_zero_allocations = alias
            .device_local
            .iter()
            .zip(&zero_on_init)
            .filter(|&(device, zero)| *device && *zero)
            .count();
        let device_zero_bytes = alias
            .sizes
            .iter()
            .zip(&alias.device_local)
            .zip(&zero_on_init)
            .filter_map(|((&size, &device), &zero)| {
                (device && zero).then_some(size.max(4).next_multiple_of(4))
            })
            .sum::<usize>();
        if device_zero_allocations != 0 {
            let _span = tracing::info_span!(
                "buffer_zero_gpu",
                allocations = device_zero_allocations,
                bytes = device_zero_bytes,
                trace_min_duration_us = 1_000u64,
            )
            .entered();
            encoder.start();
            {
                let mut transfer = encoder.transfer("zero_device_local");
                for (i, &device_local) in alias.device_local.iter().enumerate() {
                    if device_local && zero_on_init[i] {
                        // Allocations are vec4-padded, but 16-bit tensors can
                        // have an odd logical length. Vulkan fills whole words.
                        let size = alias.sizes[i].max(4).next_multiple_of(4) as u64;
                        transfer.fill_buffer(physical_buffers[i].handle.at(0), size, fill_byte[i]);
                    }
                }
            }
            let sp = gpu.submit(&mut encoder);
            let _ = wait_for_timed_encoder(&gpu, &sp, &mut encoder, opts.gpu_timing);
        }

        // Both halves matter: the device has to be able to timestamp, and
        // this context has to have asked for it. Blade reports only the first.
        let gpu_timing = opts.gpu_timing && gpu.capabilities().timing;

        let optimizer_device = !opts.no_device_local && !opts.debug;
        let mut optimizer_device_bufs: Vec<(blade_graphics::Buffer, u64)> = Vec::new();
        // Grad-clip accumulator: a single f32. GPU-only after the
        // barriered clip path landed; host-visible only in debug.
        let grad_clip_acc = if !plan.param_grad_pairs.is_empty() {
            Some(create_optimizer_buffer(
                &gpu,
                "grad_clip_acc",
                4,
                optimizer_device,
                &mut optimizer_device_bufs,
            ))
        } else {
            None
        };
        let grad_clip_partials = if !plan.param_grad_pairs.is_empty() {
            // One (param², grad²) pair per optimizer workgroup.
            Some(create_optimizer_buffer(
                &gpu,
                "grad_clip_partials",
                optimizer::clip_slots(&plan) * 8,
                optimizer_device,
                &mut optimizer_device_bufs,
            ))
        } else {
            None
        };
        let agc_scales = if !plan.param_grad_pairs.is_empty() {
            Some(create_optimizer_buffer(
                &gpu,
                "agc_scales",
                plan.param_grad_pairs.len() as u64 * 4,
                optimizer_device,
                &mut optimizer_device_bufs,
            ))
        } else {
            None
        };
        if !optimizer_device_bufs.is_empty() {
            encoder.start();
            {
                let mut transfer = encoder.transfer("zero_optimizer");
                for &(buf, size) in &optimizer_device_bufs {
                    transfer.fill_buffer(buf.at(0), size, 0);
                }
            }
            let sp = gpu.submit(&mut encoder);
            let _ = wait_for_timed_encoder(&gpu, &sp, &mut encoder, opts.gpu_timing);
        }

        // Buffers that some dispatch (or session setup) actually writes.
        // Values whose producer was fused away have allocated-but-never-
        // written buffers; `read_node` reports those instead of returning
        // zeros that look like data.
        let mut written = vec![false; plan.buffers.len()];
        for d in &plan.dispatches {
            written[d.output_buffer.0 as usize] = true;
            for b in &d.extra_outputs {
                written[b.0 as usize] = true;
            }
        }
        for &(_, b) in &plan.param_buffers {
            written[b.0 as usize] = true;
        }
        for &(_, b) in &plan.input_buffers {
            written[b.0 as usize] = true;
        }
        for &(b, _) in &plan.constant_buffers {
            written[b.0 as usize] = true;
        }
        for &(b, _) in &plan.uniform_constants {
            written[b.0 as usize] = true;
        }
        for d in &plan.derived_params {
            written[d.0.0 as usize] = true;
        }
        for &(_, b) in &plan.lse_buffers {
            written[b.0 as usize] = true;
        }

        Self {
            gpu,
            buffers,
            physical_buffers,
            alias,
            pipelines,
            blend_pipeline: None,
            coop_config,
            plan,
            groups,
            preparation,
            step_prepared: false,
            encoder,
            submission_chunks: 1,
            sync_point: None,
            external_sync_point: None,
            gpu_timing,
            wait_policy: opts.wait,
            last_gpu_timings: None,
            profile_window: None,
            profiled_pass_map: Vec::new(),
            debug: opts.debug,
            optimizer_device,
            written,
            pending_lr: None,
            pending_grad_clip: None,
            pending_agc: None,
            grad_clip_every: 1,
            grad_clip_tick: 0,
            grad_clip_acc,
            grad_clip_partials,
            agc_scales,
            grad_accum: None,
            grad_accum_scale: None,
            lr_multipliers: Vec::new(),
            adam_state: None,
            optimizer_chunks,
            optimizer_segments: None,
            optimizer_table: Vec::new(),
            adam_grouped_grad_norm: None,
            adam_step: 0,
            pending_adam: None,
            adam_wd: 0.0,
            packed_concat_staging: HashMap::new(),
            upload_staging: RefCell::new(None),
            readback: RefCell::new(Readback::default()),
            release_upload_staging: opts.release_upload_staging,
            invariants_cacheable,
            invariants_valid: std::cell::Cell::new(false),
        }
    }

    /// Import an externally-allocated buffer into a graph slot.
    ///
    /// This is true cross-context interop: a producer — a game engine,
    /// renderer, video decoder, other ML framework — allocates the
    /// buffer in *its own* Blade context using `Memory::External(...)`,
    /// then queries the OS handle via the producer context's
    /// `get_external_buffer_source(...)`. Passing that
    /// `ExternalMemorySource` here tells meganeura's context to
    /// re-import the same underlying memory. Both contexts then see
    /// identical bytes without any CPU roundtrip and without sharing a
    /// `blade_graphics::Context`.
    ///
    /// The import replaces the session's internal allocation for
    /// `slot`. After this call, dispatches that read from / write to
    /// that slot operate directly on the shared memory.
    ///
    /// # Handle types
    ///
    /// See [`blade_graphics::ExternalMemorySource`]:
    /// * `Fd(Some(fd))` — Linux/Unix opaque FD (VK_KHR_external_memory_fd).
    /// * `Dma(Some(fd))` — Linux DMA-BUF (VK_EXT_external_memory_dma_buf),
    ///   the usual channel to share with GStreamer / V4L2 / EGL / Wayland.
    /// * `Win32(Some(handle))` / `Win32KMT(Some(handle))` — Windows
    ///   (VK_KHR_external_memory_win32).
    /// * `HostAllocation(ptr)` — a host malloc'd pointer imported by
    ///   both contexts (VK_EXT_external_memory_host). Useful when the
    ///   producer is a CPU-resident tensor, e.g. during a PyTorch
    ///   migration: allocate page-aligned host memory, memcpy the
    ///   tensor in, import on both sides.
    ///
    /// # Ownership & lifetime
    ///
    /// Once imported, the resulting buffer is owned by meganeura's
    /// context — `Session::drop` will destroy it, releasing
    /// meganeura's reference to the shared memory. The producer's
    /// original buffer remains independently owned and must be
    /// destroyed by the producer separately. The underlying allocation
    /// is refcounted by the driver (Vulkan memory objects) or OS
    /// (malloc'd page), so it stays live until both sides release.
    ///
    /// FD/HANDLE ownership follows Vulkan's rules: on a successful
    /// import, the importing driver takes ownership of the handle and
    /// the caller must not close it. On failure the handle is
    /// untouched. For `HostAllocation(ptr)` the caller retains the
    /// pointer and must keep the memory live for the lifetime of the
    /// session.
    ///
    /// # Errors
    ///
    /// * [`ExternalBindError::UnknownSlot`] — no slot with that
    ///   name/index.
    /// * [`ExternalBindError::TooSmall`] — the declared `size` is below
    ///   the slot's requirement.
    ///
    /// # Platform support
    ///
    /// Vulkan only. Blade's Metal and GLES backends currently
    /// `unimplemented!()` for external memory — on those backends the
    /// import call will panic inside Blade.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use blade_graphics as bg;
    /// # use meganeura::{ExternalSlot, Graph, build_inference_session};
    /// # fn doc(producer: &bg::Context, shared_handle: bg::Buffer, size: u64) {
    /// # let mut g = Graph::new();
    /// # let _ = g.input("x", &[4, 3]);
    /// let handle = producer
    ///     .get_external_buffer_source(shared_handle)
    ///     .expect("buffer was allocated with Memory::External");
    ///
    /// let mut session = build_inference_session(&g); // its own context
    /// session
    ///     .bind_external_buffer(ExternalSlot::Input("x"), handle, size)
    ///     .unwrap();
    /// // session.step() reads x from the shared memory
    /// # }
    /// ```
    pub fn bind_external_buffer(
        &mut self,
        slot: ExternalSlot<'_>,
        source: blade_graphics::ExternalMemorySource,
        size: u64,
    ) -> Result<(), ExternalBindError> {
        let buf_ref = self.resolve_slot(slot)?;
        let required = self.plan.buffers[buf_ref.0 as usize] as u64;
        if size < required {
            return Err(ExternalBindError::TooSmall {
                required,
                got: size,
            });
        }

        // Finish any outstanding GPU work that might still reference the
        // internal buffer, then release it before swapping in the import.
        self.wait();

        let imported = self.gpu.create_buffer(blade_graphics::BufferDesc {
            name: "meganeura_imported",
            size,
            memory: blade_graphics::Memory::External(source),
        });

        let device_local = !blade_graphics::Memory::External(source).is_host_visible();
        let physical = Arc::new(PhysicalBuffer {
            gpu: Arc::clone(&self.gpu),
            handle: imported,
        });
        self.rebind_logical(buf_ref.0 as usize, physical, 0, device_local);
        Ok(())
    }

    /// Make this session's named parameter use the same allocation as a
    /// parameter in another idle session on the same GPU context.
    ///
    /// This is useful when one model needs separately compiled execution
    /// shapes (for example, batched prefill and single-row decode). The
    /// allocation is reference-counted and remains alive until every sharing
    /// session is dropped. Both sessions observe writes to the parameter, so
    /// callers must serialize their execution when the parameter is mutable.
    pub fn share_parameter_from(
        &mut self,
        source: &mut Session,
        name: &str,
    ) -> Result<(), ShareParameterError> {
        if !Arc::ptr_eq(&self.gpu, &source.gpu) {
            return Err(ShareParameterError::DifferentContext);
        }
        self.wait();
        source.wait();
        let target = self
            .plan
            .param_buffers
            .iter()
            .find(|entry| entry.0 == name)
            .map(|entry| entry.1)
            .ok_or(ShareParameterError::UnknownTarget)?;
        let source_buffer = source
            .plan
            .param_buffers
            .iter()
            .find(|entry| entry.0 == name)
            .map(|entry| entry.1)
            .ok_or(ShareParameterError::UnknownSource)?;
        let target_size = self.plan.buffers[target.0 as usize];
        let source_size = source.plan.buffers[source_buffer.0 as usize];
        if target_size != source_size {
            return Err(ShareParameterError::Incompatible {
                target: target_size,
                source: source_size,
            });
        }
        let source_physical = source.alias.map[source_buffer.0 as usize];
        // This session may now change the source's parameter.
        source.invariants_cacheable = false;
        self.rebind_logical(
            target.0 as usize,
            Arc::clone(&source.physical_buffers[source_physical]),
            source.alias.offsets[source_buffer.0 as usize],
            source.alias.device_local[source_physical],
        );
        Ok(())
    }

    /// Whether a parameter-invariant dispatch reads `buffer`.
    fn is_invariant_input(&self, buffer: BufferRef) -> bool {
        self.plan
            .dispatches
            .iter()
            .any(|d| d.parameter_invariant && d.input_buffers.contains(&buffer))
    }

    /// Note a host write of `bytes` at `destination`: a write that touches
    /// any input of a parameter-invariant dispatch makes the next step run
    /// those dispatches again.
    pub(super) fn note_host_write(&self, destination: blade_graphics::BufferPiece, bytes: usize) {
        if !self.invariants_cacheable || !self.invariants_valid.get() {
            return;
        }
        let (start, end) = (destination.offset, destination.offset + bytes as u64);
        let touched = self
            .plan
            .dispatches
            .iter()
            .filter(|d| d.parameter_invariant)
            .flat_map(|d| &d.input_buffers)
            .any(|&input| {
                let piece = self.buffers[input.0 as usize];
                let size = self.plan.buffers[input.0 as usize] as u64;
                piece.buffer == destination.buffer
                    && piece.offset < end
                    && start < piece.offset + size
            });
        if touched {
            self.invariants_valid.set(false);
        }
    }

    /// Back logical buffer `index` with `physical` at byte `offset`. Its old
    /// allocation is replaced when it was the only tenant, and otherwise
    /// kept for the others (an arena, for instance); the optimizer then
    /// updates this parameter on its own.
    fn rebind_logical(
        &mut self,
        index: usize,
        physical: Arc<PhysicalBuffer>,
        offset: usize,
        device_local: bool,
    ) {
        assert!(!self.step_prepared, "cannot rebind during a prepared step");
        if self.is_invariant_input(BufferRef(index as u32)) {
            // The new storage may change without a write this session sees.
            self.invariants_cacheable = false;
        }
        self.buffers[index] = physical.handle.at(offset as u64);
        let target = self
            .alias
            .rebind(index, self.plan.buffers[index], offset, device_local);
        if target == self.physical_buffers.len() {
            self.physical_buffers.push(physical);
        } else {
            self.physical_buffers[target] = physical;
        }
    }

    /// Whether this session's parameter `name` is the same storage as
    /// `other`'s: shared with [`Session::share_parameter_from`] or
    /// [`crate::SessionConfig::share_parameters_from`].
    pub fn shares_parameter(&self, other: &Session, name: &str) -> bool {
        let (Some(mine), Some(theirs)) = (self.param_buffer(name), other.param_buffer(name)) else {
            return false;
        };
        let (mine, theirs) = (mine.0 as usize, theirs.0 as usize);
        Arc::ptr_eq(
            &self.physical_buffers[self.alias.map[mine]],
            &other.physical_buffers[other.alias.map[theirs]],
        ) && self.alias.offsets[mine] == other.alias.offsets[theirs]
    }

    /// Whether parameter `name` and every parameter derived from it already
    /// hold `donor`'s storage, so an initializer need not upload it.
    ///
    /// [`crate::train::build_measured`] constructs each challenger on the
    /// incumbent's identically stored parameters that neither program writes.
    /// Writing such a parameter writes the incumbent's copy too; an
    /// initializer that does upload it must write the same values.
    pub fn inherits_parameter(&self, donor: &Session, name: &str) -> bool {
        // An upload also fills the fused weights derived from `name`. They are
        // named parameters too, and must be the donor's identical derivations.
        let inherits = |name: &str| {
            self.shares_parameter(donor, name)
                && self.param_buffer(name).is_some_and(|mine| {
                    donor.param_buffer(name).is_some_and(|theirs| {
                        parameter_storage_matches(&self.plan, mine, &donor.plan, theirs)
                    })
                })
        };
        inherits(name)
            && self
                .plan
                .derived_params
                .iter()
                .filter(|derived| derived.1.iter().any(|source| source.0 == name))
                .all(|derived| {
                    self.plan
                        .param_buffers
                        .iter()
                        .find(|entry| entry.1 == derived.0)
                        .is_some_and(|entry| inherits(&entry.0))
                })
    }

    /// Size in bytes of the GPU buffer backing the given slot.
    ///
    /// Useful for sizing a shared allocation on the producer side
    /// before calling [`Session::bind_external_buffer`]. Returns `None`
    /// if the slot is not known to the graph.
    pub fn slot_size(&self, slot: ExternalSlot<'_>) -> Option<usize> {
        let buf_ref = self.resolve_slot(slot).ok()?;
        Some(self.plan.buffers[buf_ref.0 as usize])
    }

    /// Device view of the GPU buffer backing the given slot, for a sibling
    /// pipeline on the same [`blade_graphics::Context`]. Inputs and outputs
    /// follow the ordering rules of [`Session::input_buffer`] and
    /// [`Session::output_buffer`]; parameter storage stays live for the whole
    /// session. Returns `None` if the slot is not known to the graph.
    pub fn slot_buffer(&self, slot: ExternalSlot<'_>) -> Option<blade_graphics::BufferPiece> {
        let buf_ref = self.resolve_slot(slot).ok()?;
        Some(self.buffers[buf_ref.0 as usize])
    }

    fn resolve_slot(&self, slot: ExternalSlot<'_>) -> Result<BufferRef, ExternalBindError> {
        match slot {
            ExternalSlot::Input(name) => self
                .plan
                .input_buffers
                .iter()
                .find(|e| e.0 == name)
                .map(|e| e.1)
                .ok_or(ExternalBindError::UnknownSlot),
            ExternalSlot::Parameter(name) => self
                .plan
                .param_buffers
                .iter()
                .find(|e| e.0 == name)
                .map(|e| e.1)
                .ok_or(ExternalBindError::UnknownSlot),
            ExternalSlot::Output(idx) => self
                .plan
                .output_buffers
                .get(idx)
                .copied()
                .ok_or(ExternalBindError::UnknownSlot),
        }
    }

    /// Set an upper bound on the submissions used by `step()`.
    ///
    /// By default the whole plan goes into a single command buffer. When the
    /// queue is shared with another workload, such as a renderer, splitting
    /// the plan lets that work interleave between submissions without
    /// dividing the model into independently compiled graphs.
    ///
    /// This is a caller-selected scheduling policy, not an automatic tuner.
    /// Meganeura partitions the compiled plan's ordered barrier groups as
    /// evenly as possible by group count; it does not estimate their duration
    /// or observe the latency of other queue users. The requested value is an
    /// upper bound, since a short plan can produce fewer chunks. Profile the
    /// end-to-end workload on the target device: extra submissions have CPU
    /// and driver overhead and can make either workload slower.
    /// [`crate::train::build_measured`] can measure this choice on initialized inputs
    /// when optimizing this graph's latency without competing queue users.
    ///
    /// Correctness across the resulting submission boundaries does not need
    /// extra synchronization. Blade ends every command buffer with a
    /// conservative global memory barrier and opens each new one assuming an
    /// unknown prior producer, and a Vulkan pipeline barrier's scopes cover
    /// commands submitted to the same queue before and after it — not merely
    /// those in the same command buffer.
    ///
    /// GPU timing adds waits between chunks to harvest each submission before
    /// its timestamp queries are reused. Traced chunking therefore changes
    /// CPU/GPU overlap; use timing-disabled runs for ordinary latency.
    ///
    /// Reallocates the command encoder so that no command buffer is re-recorded
    /// while still in flight. Call it once during setup rather than per step.
    /// `chunks` is clamped to at least 1; 1 restores the single-submission
    /// default.
    pub fn set_submission_chunks(&mut self, chunks: usize) {
        let chunks = chunks.max(1);
        if chunks == self.submission_chunks {
            return;
        }
        // The encoder rotates through a fixed ring of command buffers with no
        // internal wait, so recording chunk N+1 while chunk N-1 is still
        // executing would re-record a live buffer. One spare beyond the
        // number in flight keeps that from happening.
        self.wait();
        self.gpu.destroy_command_encoder(&mut self.encoder);
        self.encoder = self
            .gpu
            .create_command_encoder(blade_graphics::CommandEncoderDesc {
                name: "meganeura",
                buffer_count: chunks as u32 + 1,
                manual_barriers: false,
            });
        self.submission_chunks = chunks;
        log::info!("submission chunks: {chunks}");
    }

    /// Enable or disable per-dispatch GPU profiling.
    ///
    /// When enabled, `step()` runs one compute pass per dispatch with
    /// individual GPU timestamps. Call `wait()` and then
    /// `dump_gpu_timings()` to see per-pass timings from the profiled run.
    ///
    /// Blade writes at most [`blade_graphics::limits::PASS_COUNT`] timestamps
    /// per submission and silently drops the rest, so plans larger than that
    /// need [`Session::set_profiling_window`] to be measured in slices.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profile_window = enabled.then_some(0..self.plan.dispatches.len());
    }

    /// Timestamp only `window`, a range of plan dispatch indices.
    ///
    /// Each dispatch inside the window gets its own compute pass and
    /// timestamp. The dispatches outside it still execute — the step remains
    /// a complete, correct replay — but they collapse into one grouped pass
    /// on either side of the window, keeping the plan's barriers between
    /// barrier groups. That costs at most two of the submission's timestamp
    /// slots regardless of how many dispatches lie outside the window, so a
    /// plan with more dispatches than Blade's per-submission timestamp limit
    /// can be measured by replaying it once per window and stitching the
    /// results together. [`crate::profiler::capture_session_profile`] does
    /// exactly that; prefer it over driving windows by hand.
    ///
    /// `None` restores unprofiled execution. The window is clamped to the
    /// plan, so an over-long range simply times every remaining dispatch.
    pub fn set_profiling_window(&mut self, window: Option<std::ops::Range<usize>>) {
        self.profile_window = window;
    }

    /// Does this session's context collect GPU pass timestamps?
    pub(crate) fn gpu_timing(&self) -> bool {
        self.gpu_timing
    }

    /// The range of dispatch indices `step()` will timestamp individually,
    /// or `None` when it runs in ordinary grouped-pass mode.
    pub fn profiling_window(&self) -> Option<std::ops::Range<usize>> {
        self.profile_window.clone()
    }

    /// Copy the GPU pass timings most recently resolved by Blade.
    ///
    /// The values become available as soon as [`Session::wait`] completes;
    /// callers should normally use [`crate::profiler::capture_session_profile`]
    /// rather than managing timestamp collection directly.
    pub fn gpu_timings(&self) -> Vec<(String, std::time::Duration)> {
        self.last_gpu_timings
            .as_ref()
            .map(|timings| {
                timings
                    .pass_durations()
                    .map(|(name, duration)| (name.to_owned(), duration))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Per-dispatch timings from the most recent profiled [`Session::step`].
    ///
    /// Yields `(plan dispatch index, pass label, duration)` for every dispatch
    /// the active profiling window timestamped on its own, in pass order. The
    /// grouped passes carrying the dispatches outside the window are dropped:
    /// their timestamps cover many dispatches at once and attributing them to
    /// any single one would be a lie.
    ///
    /// Empty when the resolved pass count does not match what the step
    /// encoded, which is how runtime-appended optimizer, gradient-accumulation
    /// and gradient-clipping passes show up. Their timestamps would shift
    /// every following entry, so no attribution is preferable to a wrong one.
    ///
    pub fn profiled_dispatch_timings(&self) -> Vec<(usize, String, std::time::Duration)> {
        let timings = self.gpu_timings();
        if timings.len() != self.profiled_pass_map.len() {
            return Vec::new();
        }
        self.profiled_pass_map
            .iter()
            .zip(timings)
            .filter_map(|(dispatch, (label, duration))| {
                dispatch.map(|index| (index, label, duration))
            })
            .collect()
    }

    /// Stable descriptive key for the pipeline selected by each plan
    /// dispatch, in dispatch order.
    ///
    /// One key per internal pipeline variant, so the key names what will
    /// actually run: scalar, cooperative, small-tile, reduced-weight,
    /// fused RmsNorm, fused epilogue or prologue, attention width, or a
    /// generated pointwise/reduction kernel.
    pub fn dispatch_pipeline_keys(&self) -> Vec<String> {
        self.pipelines
            .selected
            .iter()
            .map(|selected| selected.0.label())
            .collect()
    }

    /// Shared handle to the underlying Blade GPU context.
    ///
    /// Cheap to clone — the context stays alive as long as any `Arc`
    /// reference remains. Useful for wiring a renderer onto the same
    /// device after meganeura has created the context via [`Session::new`].
    pub fn context(&self) -> Arc<blade_graphics::Context> {
        self.gpu.clone()
    }

    /// Query GPU pipeline statistics for all compiled compute pipelines.
    ///
    /// Returns the compiler-reported statistics (subgroup size, shared memory,
    /// register counts, spills, etc.) of each pipeline that has a report.
    /// Reports need a context created with capture enabled, and individual
    /// metrics are `None` where the driver doesn't report them:
    /// - NVIDIA/Vulkan: registers per invocation, subgroup size, shared memory
    /// - AMD/Vulkan: allocated and spilled SGPRs/VGPRs
    /// - Metal: max threads per threadgroup, SIMD width, shared memory
    pub fn get_pipeline_statistics(
        &self,
    ) -> Vec<(String, blade_graphics::ComputePipelineStatistics)> {
        self.pipelines
            .all_pipelines()
            .into_iter()
            .filter_map(|(name, pipeline)| {
                let stats = self.gpu.get_pipeline_statistics(pipeline)?;
                Some((name.to_string(), stats))
            })
            .collect()
    }

    pub(crate) fn get_profile_pipeline_statistics(
        &self,
    ) -> Vec<(String, blade_graphics::ComputePipelineStatistics)> {
        let mut result: Vec<_> = self
            .pipelines
            .all_profile_pipelines()
            .into_iter()
            .filter_map(|(name, pipeline)| {
                let stats = self.gpu.get_pipeline_statistics(pipeline)?;
                Some((name, stats))
            })
            .collect();
        result.sort_by(|a, b| a.0.cmp(&b.0));
        result
    }
}

// Adapter selection and context creation live in `runtime/context.rs`.
mod context;
pub use context::*;

/// A context to own when the caller did not bring one.
///
/// Deliberately no process-global cache: a session that asked for the
/// default context owns it, and a caller that wants sharing passes its
/// context through [`Session::with_context`] / [`SessionConfig::gpu`] —
/// nothing here decides that for them.
pub(crate) fn default_gpu_context() -> Arc<Gpu> {
    Arc::new(init_gpu_context().expect("failed to initialize blade GPU context"))
}

pub(crate) fn parse_device_id(value: &str) -> Option<u32> {
    let value = value.trim();
    value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .map_or_else(
            || value.parse().ok(),
            |hex| u32::from_str_radix(hex, 16).ok(),
        )
}

#[cfg(test)]
mod parameter_sharing_tests {
    use super::{BufferRef, ExecutionPlan, parameter_storage_matches};
    use crate::graph::{ParamTransform, TensorType};

    fn plan(buffer: BufferRef) -> ExecutionPlan {
        let mut plan = crate::compile::compile(&crate::Graph::new());
        plan.buffers = vec![32; 2];
        plan.param_buffers.push(("packed".into(), buffer));
        plan.param_types.insert(buffer, TensorType::f32(vec![2, 4]));
        plan.derived_params.push((
            buffer,
            vec![("left".into(), 2), ("right".into(), 2)],
            ParamTransform::HorizontalConcat,
        ));
        plan
    }

    #[test]
    fn derived_parameters_require_the_same_recipe() {
        let (target, source) = (BufferRef(0), BufferRef(1));
        let target_plan = plan(target);
        let source_plan = plan(source);
        // Buffer numbering does not affect the values stored in the parameter.
        assert!(parameter_storage_matches(
            &target_plan,
            target,
            &source_plan,
            source
        ));
        for change in 0..4 {
            let mut changed = source_plan.clone();
            match change {
                0 => changed.derived_params[0].2 = ParamTransform::VerticalConcat,
                1 => changed.derived_params[0].1.reverse(),
                2 => changed.derived_params[0].1[0].1 += 1,
                _ => changed.derived_params.clear(),
            }
            assert!(
                !parameter_storage_matches(&target_plan, target, &changed, source),
                "different recipe {change} must stay private"
            );
            assert!(!parameter_storage_matches(
                &changed,
                source,
                &target_plan,
                target
            ));
        }
    }

    #[test]
    fn ordinary_parameters_still_require_matching_storage() {
        let (target, source) = (BufferRef(0), BufferRef(1));
        let mut target_plan = plan(target);
        let mut source_plan = plan(source);
        target_plan.derived_params.clear();
        source_plan.derived_params.clear();
        assert!(parameter_storage_matches(
            &target_plan,
            target,
            &source_plan,
            source
        ));
        for change in 0..3 {
            let mut changed = source_plan.clone();
            match change {
                0 => changed.buffers[source.0 as usize] += 4,
                1 => {
                    changed
                        .param_types
                        .insert(source, TensorType::f32(vec![4, 2]));
                }
                _ => {
                    changed
                        .weight_buffers
                        .insert(source, (crate::compile::WeightFormat::F16, 2, 4));
                }
            }
            assert!(!parameter_storage_matches(
                &target_plan,
                target,
                &changed,
                source
            ));
        }
    }
}

#[cfg(test)]
mod variant_tests {
    fn test_key(dispatch: &super::Dispatch) -> super::Variant {
        super::Pipelines::key(dispatch, &blade_graphics::Capabilities::default())
    }

    use super::{Dispatch, HorizMatMulKind, Pipelines, ShaderEntry, Variant, select_variants};

    #[test]
    fn native16_ignores_direct_input_layout_in_pipeline_keys() {
        let make = |m| Dispatch {
            shader: ShaderEntry::MatMul,
            kernel: crate::compile::Kernel::CooperativeTyped {
                types: crate::codegen::MatrixTypes::reduced(crate::DType::F16),
                splits: 1,
                specialize: false,
            },
            params: vec![m, 64, 64, 0],
            ..Default::default()
        };
        let mut caps = blade_graphics::Capabilities::default();
        caps.cooperative_matrix.f16_f32_shapes = vec![[16, 16, 16]];
        assert_eq!(
            Pipelines::key(&make(64), &caps),
            Pipelines::key(&make(48), &caps)
        );
        caps.cooperative_matrix.f16_f32_shapes = vec![[8, 16, 16]];
        assert_ne!(
            Pipelines::key(&make(64), &caps),
            Pipelines::key(&make(48), &caps)
        );
    }

    #[test]
    fn specialized_dimensions_and_generic_kernels_have_distinct_pipelines() {
        use crate::compile::Kernel;
        let make = |m, splits, specialize| Dispatch {
            shader: ShaderEntry::MatMul,
            kernel: Kernel::CooperativeTyped {
                types: crate::codegen::MatrixTypes::reduced(crate::DType::F16),
                splits,
                specialize,
            },
            params: vec![m, 256, 64, 0],
            ..Default::default()
        };
        for native in [[16, 16, 16], [8, 16, 16]] {
            let mut caps = blade_graphics::Capabilities::default();
            caps.cooperative_matrix.f16_f32_shapes = vec![native];
            let key = |m, splits, specialize| Pipelines::key(&make(m, splits, specialize), &caps);
            assert_eq!(key(64, 1, false), key(96, 1, false));
            assert_ne!(key(64, 1, true), key(96, 1, true));
            assert_ne!(key(64, 1, true), key(64, 1, false));
            assert_eq!(key(64, 1, true), key(64, 4, true));
        }
    }

    #[test]
    fn ragged_workgroup_rows_have_a_distinct_pipeline() {
        let shape = crate::codegen::WorkgroupMatmulShape {
            rows: 32,
            columns: 64,
            k_stage: 32,
            threads: 64,
            stage_operands: false,
            subgroup_rows: 0,
            prefetch: false,
        };
        let make = |m| Dispatch {
            shader: ShaderEntry::MatMul,
            params: vec![m, 384, 384, 0],
            kernel: crate::compile::Kernel::CooperativeWorkgroup {
                shape,
                splits: 1,
                types: Some(crate::codegen::MatrixTypes::F32_AS_F16),
            },
            ..Default::default()
        };
        assert_ne!(test_key(&make(1500)), test_key(&make(1536)));
        assert_eq!(test_key(&make(1500)), test_key(&make(1476)));
    }

    fn relu_epilogue() -> crate::compile::MatMulEpilogue {
        crate::compile::MatMulEpilogue {
            dag: crate::schedule::PointwiseDAG {
                n_inputs: 1,
                ops: vec![
                    crate::schedule::Pw::LoadInput(0),
                    crate::schedule::Pw::Relu(0),
                ],
                output: 1,
            },
            inputs: Vec::new(),
        }
    }

    fn matmul(f: impl FnOnce(&mut Dispatch)) -> Variant {
        let mut d = Dispatch {
            shader: ShaderEntry::MatMul,
            ..Default::default()
        };
        f(&mut d);
        test_key(&d)
    }

    /// The order here is what makes a modifier win over a less specific
    /// one. Reordering it silently changes which kernel every affected
    /// dispatch runs, so it is pinned rather than left to review.
    #[test]
    fn modifiers_outrank_the_scalar_base() {
        use crate::compile::WeightFormat;
        use crate::kernels::matmul::CodeImpl;

        assert!(matches!(
            matmul(|_| {}),
            Variant::Product(code)
                if code.implementation == CodeImpl::DefaultScalar
                    && code.weights == WeightFormat::F32
                    && code.epilogue.is_none()
        ));

        assert!(matches!(
            matmul(|d| {
                d.kernel = crate::compile::Kernel::SmallTile;
                d.weight_format = WeightFormat::F16;
            }),
            Variant::Product(code)
                if code.implementation == CodeImpl::SmallScalar
                    && code.weights == WeightFormat::F16
        ));
        assert!(matches!(
            matmul(|d| d.kernel = crate::compile::Kernel::Cooperative),
            Variant::Product(code)
                if code.implementation == CodeImpl::Cooperative
                    && code.weights == WeightFormat::F32
        ));
        assert!(matches!(
            matmul(|d| {
                d.kernel = crate::compile::Kernel::Cooperative;
                d.weight_format = WeightFormat::F16;
            }),
            Variant::Product(code)
                if code.implementation == CodeImpl::Cooperative
                    && code.weights == WeightFormat::F16
        ));
    }

    #[test]
    fn cooperative_prologues_keep_weight_storage_in_the_key() {
        use crate::compile::{BufferRef, Kernel, MatMulPrologue, PrologueLoadKind, WeightFormat};
        use crate::kernels::matmul::CodeImpl;

        let key = |format| {
            matmul(|dispatch| {
                dispatch.kernel = Kernel::Cooperative;
                dispatch.weight_format = format;
                dispatch.matmul_prologue = Some(MatMulPrologue {
                    factors: vec![
                        (BufferRef(3), PrologueLoadKind::PerRow),
                        (BufferRef(4), PrologueLoadKind::PerKCol),
                    ],
                });
            })
        };
        let (f32, f16) = (key(WeightFormat::F32), key(WeightFormat::F16));
        assert!(matches!(
            f32,
            Variant::Product(ref code)
                if code.implementation == CodeImpl::Cooperative && code.prologue.len() == 2
        ));
        assert!(matches!(
            f16,
            Variant::Product(ref code)
                if code.implementation == CodeImpl::Cooperative && code.prologue.len() == 2
        ));
        assert_ne!(f32, f16, "mixed-storage prologues must not reuse a shader");
        assert_ne!(f32.label(), f16.label());
    }

    #[test]
    fn typed_matmul_pipeline_keys_distinguish_operand_and_output_storage() {
        use crate::codegen::MatrixTypes;
        use crate::compile::{Kernel, WeightFormat};
        let mut keys = std::collections::HashSet::new();
        for entry in [
            ShaderEntry::MatMul,
            ShaderEntry::MatMulAT,
            ShaderEntry::MatMulBT,
            ShaderEntry::FusedMatMulAdd,
            ShaderEntry::FusedMatMulATAdd,
            ShaderEntry::FusedMatMulBTAdd,
        ] {
            for (kernel, weight_format) in [
                (Kernel::Default, WeightFormat::F32),
                (Kernel::Cooperative, WeightFormat::F32),
                (Kernel::Cooperative, WeightFormat::F16),
                (
                    Kernel::CooperativeTyped {
                        types: MatrixTypes::BF16,
                        splits: 1,
                        specialize: false,
                    },
                    WeightFormat::F32,
                ),
                (
                    Kernel::CooperativeTyped {
                        specialize: false,
                        types: MatrixTypes {
                            output: crate::DType::BF16,
                            ..MatrixTypes::BF16
                        },
                        splits: 1,
                    },
                    WeightFormat::F32,
                ),
                (
                    Kernel::CooperativeTyped {
                        types: MatrixTypes::reduced(crate::DType::F16),
                        splits: 1,
                        specialize: false,
                    },
                    WeightFormat::F32,
                ),
            ] {
                let mut dispatch = Dispatch {
                    shader: entry.clone(),
                    kernel,
                    weight_format,
                    params: vec![32, 32, 32, 0],
                    ..Default::default()
                };
                let key = test_key(&dispatch);
                assert!(
                    keys.insert(key.clone()),
                    "different storage must not share a pipeline"
                );
                if let Kernel::CooperativeTyped { ref mut splits, .. } = dispatch.kernel {
                    *splits = 4;
                    assert_eq!(test_key(&dispatch), key, "K partitions are uniform data");
                }
            }
        }
    }

    #[test]
    fn typed_pipeline_keys_distinguish_staging_and_output_layouts() {
        let key = |m, n, k| {
            test_key(&Dispatch {
                shader: ShaderEntry::MatMul,
                kernel: crate::compile::Kernel::CooperativeTyped {
                    types: crate::codegen::MatrixTypes::BF16,
                    splits: 1,
                    specialize: false,
                },
                params: vec![m, k, n, 0],
                ..Default::default()
            })
        };
        assert_eq!(key(32, 32, 32), key(64, 64, 1024));
        assert_ne!(key(32, 32, 32), key(33, 64, 32));
        assert_ne!(key(33, 64, 32), key(33, 65, 1031));
        // Odd K is vectorizable when the full binding is a whole vector,
        // but needs shared staging instead of the aligned native load path.
        assert_ne!(key(32, 32, 32), key(32, 32, 31));
        assert_eq!(key(32, 32, 31), key(32, 32, 33));
    }

    /// A dispatch whose epilogue ops were folded into the matmul has no
    /// standalone dispatch left to run them, so it must not be allowed to
    /// fall back to the unfused kernel.
    #[test]
    fn epilogue_fusion_has_no_fallback() {
        use crate::compile::WeightFormat;
        use crate::kernels::matmul::CodeImpl;

        let candidates = matmul(|d| {
            d.matmul_epilogue = Some(relu_epilogue());
        });
        assert!(matches!(
            candidates,
            Variant::Product(ref code)
                if code.implementation == CodeImpl::DefaultScalar && code.epilogue.is_some()
        ));

        let coop = matmul(|d| {
            d.matmul_epilogue = Some(relu_epilogue());
            d.kernel = crate::compile::Kernel::Cooperative;
        });
        assert!(matches!(
            coop,
            Variant::Product(ref code)
                if code.implementation == CodeImpl::Cooperative && code.epilogue.is_some()
        ));

        let q4 = matmul(|d| {
            d.matmul_epilogue = Some(relu_epilogue());
            d.weight_format = WeightFormat::Q4;
        });
        assert!(matches!(
            q4,
            Variant::Product(ref code)
                if code.implementation == CodeImpl::DefaultScalar
                    && code.weights == WeightFormat::Q4
                    && code.epilogue.is_some()
        ));
        assert_ne!(
            q4, candidates,
            "Q4 and F32 epilogue pipelines must not share a key"
        );
    }

    /// `select_variants` demotes low-occupancy matmuls to 32×32 tiles and
    /// recomputes `workgroups` for them. The epilogue pipeline has to be
    /// generated for the same geometry, so the tile belongs in the key.
    #[test]
    fn small_tile_epilogue_gets_its_own_pipeline() {
        use crate::kernels::matmul::CodeImpl;

        let large = Dispatch {
            shader: ShaderEntry::MatMul,
            matmul_epilogue: Some(relu_epilogue()),
            ..Default::default()
        };
        let small = Dispatch {
            kernel: crate::compile::Kernel::SmallTile,
            ..large.clone()
        };
        assert_ne!(
            test_key(&small),
            test_key(&large),
            "32×32 and 64×64 epilogue pipelines must not share a key"
        );
        let mut keys = std::collections::HashSet::new();
        for tile_n in [32, 64] {
            for k_stage in [8, 16, 32] {
                for interleave_columns in [false, true] {
                    let shape = crate::codegen::ScalarMatmulShape {
                        tile_size: 64,
                        tile_n,
                        k_stage,
                        interleave_columns,
                        unroll_k: true,
                        vector_fragments: false,
                    };
                    let dispatch = Dispatch {
                        kernel: crate::compile::Kernel::ScalarMatmul(shape),
                        ..large.clone()
                    };
                    assert!(matches!(
                        test_key(&dispatch),
                        Variant::Product(code)
                            if code.implementation == CodeImpl::Scalar(shape)
                                && code.epilogue.is_some()
                    ));
                    assert!(keys.insert(test_key(&dispatch)), "{shape:?}");
                    let split = Dispatch {
                        kernel: crate::compile::Kernel::SplitMatmul { shape, splits: 4 },
                        matmul_epilogue: None,
                        ..dispatch
                    };
                    let half = Dispatch {
                        weight_format: crate::compile::WeightFormat::F16,
                        ..split.clone()
                    };
                    assert_ne!(test_key(&split), test_key(&half));
                }
            }
        }
    }

    /// An epilogue dispatch resolves to its epilogue pipeline and never
    /// selects `SmallTile` or `Weight`, so it must not be what pulls those
    /// into the compile set. A plain dispatch sharing the group still has
    /// to get them, which is why the guard is per-dispatch and not a
    /// group-wide veto.
    #[test]
    fn epilogue_dispatch_does_not_request_unreachable_variants() {
        use crate::compile::WeightFormat;
        use crate::kernels::matmul::CodeImpl;

        let epilogue_small = matmul(|d| {
            d.matmul_epilogue = Some(relu_epilogue());
            d.kernel = crate::compile::Kernel::SmallTile;
            d.weight_format = WeightFormat::Q4;
        });
        assert!(matches!(
            epilogue_small,
            Variant::Product(ref code)
                if code.implementation == CodeImpl::SmallScalar
                    && code.weights == WeightFormat::Q4
                    && code.epilogue.is_some()
        ));

        // Removing the epilogue still preserves both tile and storage format.
        let plain_small = matmul(|d| {
            d.kernel = crate::compile::Kernel::SmallTile;
            d.weight_format = WeightFormat::Q4;
        });
        assert!(matches!(
            plain_small,
            Variant::Product(ref code)
                if code.implementation == CodeImpl::SmallScalar
                    && code.weights == WeightFormat::Q4
                    && code.epilogue.is_none()
        ));
        assert_ne!(epilogue_small, plain_small);
    }

    /// Sessions on one context share the pipelines of identical generated
    /// code, and the last of them destroys each pipeline. Another context
    /// compiles its own.
    #[test]
    fn sessions_share_pipelines_on_one_context() {
        use std::sync::Arc;
        let plan = {
            let mut g = crate::graph::Graph::new();
            let x = g.input("x", &[8, 64]);
            let w = g.parameter("w", &[64, 32]);
            let mm = g.matmul(x, w);
            let out = g.relu(mm);
            g.set_outputs(vec![out]);
            crate::compile::compile(&g)
        };
        let gpu = Arc::new(crate::init_gpu_context().unwrap());
        let first = super::Session::with_context(plan.clone(), gpu.clone());
        let second = super::Session::with_context(plan.clone(), gpu.clone());
        assert!(!first.pipelines.map.is_empty());
        for (variant, pipeline) in &first.pipelines.map {
            assert!(Arc::ptr_eq(pipeline, &second.pipelines.map[variant]));
        }
        let pipelines: Vec<_> = first.pipelines.map.values().map(Arc::downgrade).collect();
        drop(first);
        assert!(pipelines.iter().all(|p| p.strong_count() != 0));
        drop(second);
        assert!(pipelines.iter().all(|p| p.strong_count() == 0));
        let other = super::Session::with_context(
            plan.clone(),
            Arc::new(crate::init_gpu_context().unwrap()),
        );
        let third = super::Session::with_context(plan, gpu);
        for (variant, pipeline) in &other.pipelines.map {
            assert!(!Arc::ptr_eq(pipeline, &third.pipelines.map[variant]));
        }
    }

    /// Preparation and execution use the same key. Check this through
    /// `Pipelines::new`: a variant absent from the map is a kernel that was
    /// never compiled.
    #[test]
    fn epilogue_dispatch_compiles_no_unreachable_pipeline() {
        let gpu = std::sync::Arc::new(crate::init_gpu_context().unwrap());

        // 64×64 f32 matmul: demoted to 32×32 by the occupancy pass.
        let mut demoted = {
            let mut g = crate::graph::Graph::new();
            let x = g.input("x", &[64, 64]);
            let w = g.parameter("w", &[64, 64]);
            let mm = g.matmul(x, w);
            let out = g.relu(mm);
            g.set_outputs(vec![out]);
            crate::compile::compile(&g)
        };
        select_variants(&mut demoted, None, false, false);
        assert!(demoted.dispatches[0].use_small_tiles());
        let pipelines = Pipelines::new(&gpu, &demoted, None, None);
        assert!(
            pipelines
                .map
                .keys()
                .any(|v| matches!(v, Variant::Product(code) if code.epilogue.is_some())),
            "the epilogue pipeline itself must be compiled"
        );
        assert!(
            !pipelines.map.keys().any(|v| matches!(
                v,
                Variant::Product(code)
                    if code.implementation == crate::kernels::matmul::CodeImpl::SmallScalar
                        && code.epilogue.is_none()
            )),
            "no dispatch can select plain SmallScalar here, so it must not be built"
        );
        drop(pipelines);

        // Q4 matmul + relu: reduced-storage weights, now fused.
        let mut weighted = {
            let mut g = crate::graph::Graph::new();
            let x = g.input("x", &[8, 64]);
            let w = g.parameter_q4("w", &[64, 128]);
            let mm = g.matmul(x, w);
            let out = g.relu(mm);
            g.set_outputs(vec![out]);
            crate::compile::compile(&g)
        };
        select_variants(&mut weighted, None, false, false);
        assert_eq!(
            weighted.dispatches[0].weight_format,
            crate::compile::WeightFormat::Q4
        );
        let pipelines = Pipelines::new(&gpu, &weighted, None, None);
        assert!(
            !pipelines.map.keys().any(|v| matches!(
                v,
                Variant::Product(code)
                    if code.weights == crate::compile::WeightFormat::Q4
                        && code.epilogue.is_none()
            )),
            "no dispatch can select the plain weighted kernel here"
        );
        drop(pipelines);
    }

    /// A fused epilogue must not keep a matmul on 64×64 geometry once the
    /// occupancy pass has demoted it: the workgroup count is rewritten for
    /// 32×32, and a 64×64 shader over that grid leaves three quarters of
    /// its workgroups writing nothing.
    #[test]
    fn small_tile_demotion_survives_epilogue_fusion() {
        let mut plan = {
            let mut g = crate::graph::Graph::new();
            let x = g.input("x", &[64, 64]);
            let w = g.parameter("w", &[64, 64]);
            let mm = g.matmul(x, w);
            let out = g.relu(mm);
            g.set_outputs(vec![out]);
            crate::compile::compile(&g)
        };
        assert!(
            plan.dispatches[0].matmul_epilogue.is_some(),
            "expected the relu to fuse into the matmul"
        );
        select_variants(&mut plan, None, false, false);
        let d = &plan.dispatches[0];
        assert!(d.use_small_tiles(), "64×64 matmul should demote to 32×32");
        assert_eq!(
            d.workgroups,
            [2, 2, 1],
            "workgroups must cover the 64×64 output in 32×32 tiles"
        );
        assert!(
            matches!(
                test_key(d),
                Variant::Product(code)
                    if code.implementation == crate::kernels::matmul::CodeImpl::SmallScalar
                        && code.epilogue.is_some()
            ),
            "the epilogue shader must be generated for the demoted tile"
        );

        let gpu = std::sync::Arc::new(crate::init_gpu_context().unwrap());
        let (m, k, n) = (35, 67, 69);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.21).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.13).cos()).collect();
        let expected: Vec<f64> = (0..m * n)
            .map(|i| {
                (0..k)
                    .map(|j| f64::from(a[i / n * k + j]) * f64::from(b[j * n + i % n]))
                    .sum::<f64>()
                    .max(0.0)
            })
            .collect();
        // (rows, columns, K stage, unroll, interleave, vec4 fragments)
        for (tile_size, tile_n, k_stage, unroll_k, interleave_columns, vector_fragments) in [
            (64, 32, 8, true, true, false),
            (32, 64, 16, false, true, false),
            (16, 64, 32, true, true, false),
            (64, 64, 32, false, true, false),
            (32, 32, 8, true, true, false),
            (64, 128, 16, false, true, false),
            (128, 128, 32, false, true, false),
            (128, 64, 8, false, true, false),
            (128, 128, 8, false, true, false),
            (64, 64, 32, false, false, true),
            (64, 64, 8, true, false, true),
            (128, 64, 16, false, false, true),
            (64, 128, 32, false, false, true),
            (128, 128, 8, false, false, true),
        ] {
            let shape = crate::codegen::ScalarMatmulShape {
                tile_size,
                tile_n,
                k_stage,
                interleave_columns,
                unroll_k,
                vector_fragments,
            };
            let limit = gpu.capabilities().max_compute_shared_memory_size;
            if limit != 0 && shape.shared_bytes() > limit {
                continue;
            }
            let mut graph = crate::Graph::new();
            let x = graph.input("x", &[m, k]);
            let w = graph.parameter("w", &[k, n]);
            let product = graph.matmul(x, w);
            graph.nodes_mut()[product as usize].matmul_impl =
                Some(crate::graph::MatmulImpl { shape, splits: 1 });
            let y = graph.relu(product);
            graph.set_outputs(vec![y]);
            let plan = crate::compile::compile(&graph);
            assert_eq!(plan.dispatches.len(), 1);
            let mut session = crate::Session::with_context_opts(
                plan,
                gpu.clone(),
                crate::SessionOptions {
                    coop: crate::CoopPolicy::Disabled,
                    ..Default::default()
                },
            );
            session.set_input("x", &a);
            session.set_parameter("w", &b);
            session.step();
            session.wait();
            for (actual, expected) in session.read_output(m * n).into_iter().zip(&expected) {
                assert!(
                    actual.is_finite()
                        && (f64::from(actual) - expected).abs() < 2e-5 + 2e-4 * expected.abs(),
                    "{shape:?}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn horizontal_pack_keys_include_precision() {
        let scalar = matmul(|d| d.horizontal_batch = 3);
        let coop = matmul(|d| {
            d.horizontal_batch = 3;
            d.kernel = crate::compile::Kernel::Cooperative;
        });
        assert_eq!(
            scalar,
            Variant::Horizontal(ShaderEntry::MatMul, 3, HorizMatMulKind::Scalar)
        );
        assert_eq!(
            coop,
            Variant::Horizontal(ShaderEntry::MatMul, 3, HorizMatMulKind::Coop)
        );
        // A pack keeps its members' grid, so the tile that grid was sized
        // for is part of the key.
        let small = matmul(|d| {
            d.horizontal_batch = 3;
            d.kernel = crate::compile::Kernel::SmallTile;
        });
        assert_eq!(
            small,
            Variant::Horizontal(ShaderEntry::MatMul, 3, HorizMatMulKind::SmallScalar)
        );
    }

    /// A key that leaves out something the generated code depends on gives a
    /// second dispatch the first one's pipeline. Handing a negation the key
    /// and the pipeline of a ReLU stands in for such a key here, and the
    /// debug check on reused pipelines has to name the difference.
    #[cfg(debug_assertions)]
    #[test]
    fn a_key_that_omits_what_the_code_reads_is_caught() {
        use crate::schedule::{PointwiseDAG, Pw};
        let gpu = crate::reference::gpu::shared_context();
        let knobs = crate::compile::TuningKnobs::default();
        let unary = |op: fn(u16) -> Pw| Dispatch {
            shader: ShaderEntry::Generated,
            params: vec![16, 0, 0, 0],
            kernel: crate::compile::Kernel::Pointwise(PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0), op(0)],
                output: 1,
            }),
            ..Default::default()
        };
        let (relu, negation) = (unary(Pw::Relu), unary(Pw::Neg));
        let key = Pipelines::key(&relu, &gpu.capabilities());
        let mapped = Pipelines::compile(&gpu, knobs, None, &relu, &key, None).unwrap();
        // The dispatch the pipeline was compiled from agrees with it.
        Pipelines::assert_key_determines_code(&gpu, knobs, &relu, &key, None, &mapped);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Pipelines::assert_key_determines_code(&gpu, knobs, &negation, &key, None, &mapped);
        }));
        let message = *caught.unwrap_err().downcast::<String>().unwrap();
        assert!(
            message.contains("does not determine its code: source line"),
            "{message}"
        );
    }
}

#[cfg(test)]
mod spillover_budget_tests {
    use super::{SpillBudgetPlan, plan_spill_budget, safe_device_memory_remaining};

    #[test]
    fn disabled_spillover_keeps_full_preflight() {
        let plan = plan_spill_budget(false, Some(1024), 128, 0, 10_000, true);
        assert_eq!(
            plan,
            SpillBudgetPlan {
                spill_target: None,
                explicit_cap: None,
                preflight_device_only: false,
            }
        );
    }

    #[test]
    fn discrete_gpu_uses_off_heap_accounting_and_reserves_headroom() {
        let hw_budget = 8 * 1024 * 1024 * 1024u64;
        let hw_usage = 2 * 1024 * 1024 * 1024u64;
        let hw_rem = safe_device_memory_remaining(hw_usage, hw_budget);
        let reserve = 256 * 1024 * 1024u64;

        let auto = plan_spill_budget(true, None, reserve, hw_usage, hw_budget, true);
        assert_eq!(
            auto,
            SpillBudgetPlan {
                spill_target: Some(hw_rem - reserve),
                explicit_cap: None,
                preflight_device_only: true,
            }
        );

        let cap = 3 * 1024 * 1024 * 1024u64;
        let capped = plan_spill_budget(true, Some(cap), reserve, hw_usage, hw_budget, true);
        assert_eq!(
            capped,
            SpillBudgetPlan {
                spill_target: Some(cap - reserve),
                explicit_cap: Some(cap),
                preflight_device_only: true,
            }
        );
    }

    #[test]
    fn unified_memory_single_heap_fallback_stays_conservative() {
        let hw_budget = 16 * 1024 * 1024 * 1024u64;
        let hw_usage = 12 * 1024 * 1024 * 1024u64;

        // Without an explicit cap, Upload still consumes the single budgeted heap,
        // so do not spill pointlessly and keep full-allocation preflight.
        let auto = plan_spill_budget(true, None, 0, hw_usage, hw_budget, false);
        assert_eq!(
            auto,
            SpillBudgetPlan {
                spill_target: None,
                explicit_cap: None,
                preflight_device_only: false,
            }
        );

        // With an explicit cap, still honor the explicit device cap while
        // keeping conservative hardware preflight on the shared heap.
        let cap = 2 * 1024 * 1024 * 1024u64;
        let reserve = 128 * 1024 * 1024u64;
        let capped = plan_spill_budget(true, Some(cap), reserve, hw_usage, hw_budget, false);
        assert_eq!(
            capped,
            SpillBudgetPlan {
                spill_target: Some(cap - reserve),
                explicit_cap: Some(cap),
                preflight_device_only: false,
            }
        );
    }

    #[test]
    fn zero_budget_backend_enforces_explicit_cap() {
        let plan = plan_spill_budget(true, Some(100_000), 20_000, 0, 0, false);
        assert_eq!(
            plan,
            SpillBudgetPlan {
                spill_target: Some(80_000),
                explicit_cap: Some(100_000),
                preflight_device_only: false,
            }
        );
    }
}

#[cfg(test)]
mod split_k_tests {
    use super::{BufferRef, Dispatch, ShaderEntry};

    #[test]
    fn split_sequences_get_barriers_and_reuse_nonoverlapping_partials() {
        let mut plan = crate::compile::compile(&crate::Graph::new());
        let bytes = 33 * 33 * 4;
        plan.buffers = vec![bytes; 4];
        plan.input_buffers = vec![
            ("upstream".into(), BufferRef(0)),
            ("input".into(), BufferRef(1)),
        ];
        plan.output_buffers = vec![BufferRef(2), BufferRef(3)];
        let first = Dispatch {
            shader: ShaderEntry::Conv2dGradWeightGemmSmall,
            workgroups: [2, 2, 1],
            input_buffers: vec![BufferRef(0), BufferRef(1)],
            output_buffer: BufferRef(2),
            params: vec![1, 33, 1, 33, 33, 1, 1, 1, 0, 1, 33, 0],
            requires_full_precision: true,
            ..Default::default()
        };
        let mut second = first.clone();
        second.input_buffers[1] = BufferRef(2);
        second.output_buffer = BufferRef(3);
        plan.dispatches = vec![first, second];
        assert_eq!(
            plan.split_conv_weight_gradients(&[(0, 2), (1, 2)], bytes * 4),
            Ok(bytes * 4)
        );
        crate::compile::schedule_dispatches(&mut plan, false, false);
        let groups = plan.groups.clone();
        assert_eq!(groups, [0..1, 1..2, 2..3, 3..4]);
        let alias = crate::memplan::plan_buffer_aliasing(&plan, &groups, None);
        assert_eq!(alias.map[4], alias.map[5]);
        assert_eq!(alias.sizes[alias.map[4]], bytes * 2);
        assert!(alias.device_local[alias.map[4]]);
        for i in 0..4 {
            assert_ne!(alias.map[i], alias.map[4]);
        }
        let no_alias = crate::memplan::plan_no_alias(&plan, &groups, None);
        assert_eq!(
            no_alias.physical_bytes() - alias.physical_bytes(),
            bytes * 2
        );
    }
}

#[cfg(test)]
mod profile_pass_tests {
    use super::{ProfilePass, profile_pass_plan};

    /// Six barrier groups over sixteen dispatches, including two groups of
    /// one so that windows can land on a group boundary and inside a group.
    fn groups() -> Vec<std::ops::Range<usize>> {
        vec![0..3, 3..4, 4..9, 9..10, 10..14, 14..16]
    }

    /// Whatever the window, the plan must still run every dispatch exactly
    /// once and in order, and must not spend more than two passes on the
    /// dispatches outside the window.
    #[test]
    fn every_window_replays_the_whole_plan_in_order() {
        let groups = groups();
        for start in 0..=16 {
            for end in start..=16 {
                let passes = profile_pass_plan(&groups, 16, start..end);
                let mut order = Vec::new();
                let mut timed = Vec::new();
                let mut untimed = 0;
                for pass in passes {
                    match pass {
                        ProfilePass::Timed(index) => {
                            order.push(index);
                            timed.push(index);
                        }
                        ProfilePass::Untimed(spans) => {
                            untimed += 1;
                            order.extend(spans.into_iter().flatten());
                        }
                    }
                }
                assert_eq!(
                    order,
                    (0..16).collect::<Vec<_>>(),
                    "window {start}..{end} did not replay the plan in order"
                );
                assert_eq!(
                    timed,
                    (start..end).collect::<Vec<_>>(),
                    "window {start}..{end} timed the wrong dispatches"
                );
                assert!(
                    untimed <= 2,
                    "window {start}..{end} spent {untimed} passes outside the window"
                );
            }
        }
    }

    #[test]
    fn boundary_plans_preserve_groups_and_clamp_ranges() {
        let passes = profile_pass_plan(&groups(), 16, 5..11);
        assert_eq!(
            passes.first(),
            Some(&ProfilePass::Untimed(vec![0..3, 3..4, 4..5])),
            "the head must keep its group seams and stop at the window"
        );
        assert_eq!(
            passes.last(),
            Some(&ProfilePass::Untimed(vec![11..14, 14..16])),
            "the tail must resume mid-group and keep the remaining seams"
        );
        assert!(
            profile_pass_plan(&groups(), 16, 0..99)
                .iter()
                .all(|pass| matches!(pass, ProfilePass::Timed(_)))
        );
        assert_eq!(
            profile_pass_plan(&groups(), 16, 99..99),
            vec![ProfilePass::Untimed(vec![
                0..3,
                3..4,
                4..9,
                9..10,
                10..14,
                14..16
            ])]
        );
        let inverted = std::ops::Range { start: 9, end: 4 };
        assert_eq!(
            profile_pass_plan(&groups(), 16, inverted),
            vec![
                ProfilePass::Untimed(vec![0..3, 3..4, 4..9]),
                ProfilePass::Untimed(vec![9..10, 10..14, 14..16]),
            ]
        );
        assert!(profile_pass_plan(&[], 0, 0..0).is_empty());
    }
}

#[cfg(test)]
mod device_id_tests {
    use super::parse_device_id;

    #[test]
    fn parses_decimal_and_hex_device_ids() {
        assert_eq!(parse_device_id("29772"), Some(0x744c));
        assert_eq!(parse_device_id("0x744c"), Some(0x744c));
        assert_eq!(parse_device_id("  0X744C  "), Some(0x744c));
        assert_eq!(parse_device_id("not-a-device"), None);
        assert_eq!(parse_device_id("0x"), None);
    }
}

#[cfg(test)]
mod device_memory_budget_tests {
    use super::safe_device_memory_remaining;

    #[test]
    fn reserves_ten_percent_of_the_reported_budget() {
        assert_eq!(safe_device_memory_remaining(100, 1_000), 800);
        assert_eq!(safe_device_memory_remaining(900, 1_000), 0);
        assert_eq!(safe_device_memory_remaining(950, 1_000), 0);
    }

    #[test]
    fn budget_math_does_not_overflow() {
        let safe_limit = ((u64::MAX as u128 * 9) / 10) as u64;
        assert_eq!(safe_device_memory_remaining(0, u64::MAX), safe_limit);
        assert_eq!(safe_device_memory_remaining(safe_limit - 1, u64::MAX), 1);
    }
}

/// Quantize f32 data to Q4_1 format (asymmetric 4-bit, 32-element blocks).
///
/// The data represents a matrix of shape `[rows, cols]` stored row-major.
/// Q4 blocks are formed column-wise: 32 consecutive elements along the row
/// dimension within each column, matching the matmul KTILE=32.
///
/// Per block: d = (max - min) / 15, m = min. Nibble = round((val - m) / d).
/// Returns packed buffer: `[d_f16|m_f16 per block][nibble data]`.
// Host-side Q4/Q8 packing lives in `runtime/quantize.rs`.
mod quantize;
pub use quantize::*;

/// Scatter one source's packed columns into a HorizontalConcat destination.
///
/// Block formats pack along K per column, so a source occupies a column
/// range. Q4 splits headers and nibbles into two regions, so that range is
/// not a single byte span; Q6_K's word padding belongs at the end of the
/// concatenated superblocks, not after each source.
fn scatter_packed_concat_columns(
    dest: &mut [u8],
    src: &[u8],
    fmt: crate::compile::WeightFormat,
    rows: usize,
    src_cols: usize,
    total_cols: usize,
    col_offset: usize,
) {
    assert!(col_offset + src_cols <= total_cols);
    match fmt {
        crate::compile::WeightFormat::F32 | crate::compile::WeightFormat::F16 => {
            let e = if fmt == crate::compile::WeightFormat::F32 {
                4
            } else {
                2
            };
            assert_eq!(src.len(), rows * src_cols * e);
            assert_eq!(dest.len(), rows * total_cols * e);
            for r in 0..rows {
                let s = r * src_cols * e;
                let d = (r * total_cols + col_offset) * e;
                dest[d..d + src_cols * e].copy_from_slice(&src[s..s + src_cols * e]);
            }
        }
        crate::compile::WeightFormat::Q8 => {
            assert!(rows.is_multiple_of(32));
            let bpc = rows / 32;
            let nbytes = bpc * src_cols * 36;
            assert_eq!(src.len(), nbytes);
            let off = col_offset * bpc * 36;
            dest[off..off + nbytes].copy_from_slice(src);
        }
        // The native K-quants differ only in superblock stride. Each
        // source arrives padded to a word, but that tail belongs at the
        // end of the whole parameter, not between two sources' blocks —
        // so only the unpadded span is copied. Q4_K (144) and Q5_K (176)
        // have no tail to strip; Q4_0 (18), Q6_K (210) and Q3_K (110) do.
        fmt @ (crate::compile::WeightFormat::Q40
        | crate::compile::WeightFormat::Q4K
        | crate::compile::WeightFormat::Q5K
        | crate::compile::WeightFormat::Q6K
        | crate::compile::WeightFormat::Q3K) => {
            // Q4_0 blocks 32 elements where the K-quants take 256; the
            // copy is otherwise identical, so the block size joins the
            // stride rather than earning a second arm. The numbers come from
            // `DType::block_geometry`, which `TensorType::size_bytes` and the
            // `Graph::parameter_q*k` asserts also read, so the three cannot
            // drift apart.
            let (block, stride) = fmt
                .dtype()
                .and_then(|d| d.block_geometry())
                .expect("a block-quantized weight format has block geometry");
            assert!(rows.is_multiple_of(block));
            let bpc = rows / block;
            let unpadded = bpc * src_cols * stride;
            assert_eq!(
                src.len(),
                unpadded.next_multiple_of(4),
                "{fmt:?} source should be its superblocks padded to a word"
            );
            let off = col_offset * bpc * stride;
            dest[off..off + unpadded].copy_from_slice(&src[..unpadded]);
        }
        crate::compile::WeightFormat::Q4 => {
            assert!(rows.is_multiple_of(32));
            let bpc = rows / 32;
            let src_blocks = bpc * src_cols;
            let dest_blocks = bpc * total_cols;
            let src_hdr = src_blocks * 4;
            let src_nib = src_blocks * 16;
            assert_eq!(src.len(), src_hdr + src_nib);
            let dest_hdr = dest_blocks * 4;
            let col_blocks = col_offset * bpc;
            dest[col_blocks * 4..col_blocks * 4 + src_hdr].copy_from_slice(&src[..src_hdr]);
            dest[dest_hdr + col_blocks * 16..dest_hdr + col_blocks * 16 + src_nib]
                .copy_from_slice(&src[src_hdr..]);
        }
    }
}

#[cfg(test)]
mod q4_tests {
    use super::*;

    #[test]
    fn q4_roundtrip_identity() {
        // 32x1 column: values from -1.6 to 1.5 in steps of 0.1
        let rows = 32;
        let cols = 1;
        let data: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.1).collect();

        let packed = quantize_q4_0(&data, rows, cols);
        let decoded = dequantize_q4_0(&packed, rows, cols);

        for i in 0..32 {
            let err = (data[i] - decoded[i]).abs();
            assert!(
                err < 0.3,
                "Q4 roundtrip elem[{}]: orig={:.3}, decoded={:.3}, err={:.3}",
                i,
                data[i],
                decoded[i],
                err,
            );
        }
    }

    #[test]
    fn q4_roundtrip_matrix() {
        // 32x4 matrix
        let rows = 32;
        let cols = 4;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();

        let packed = quantize_q4_0(&data, rows, cols);
        let decoded = dequantize_q4_0(&packed, rows, cols);

        let max_err = data
            .iter()
            .zip(decoded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.3,
            "Q4 roundtrip max error {:.4} exceeds 0.3",
            max_err,
        );
    }

    #[test]
    fn q4_packed_concat_matches_quantizing_the_wide_matrix() {
        let rows = 32;
        let left_cols = 2;
        let right_cols = 2;
        let total = left_cols + right_cols;
        let left: Vec<f32> = (0..rows * left_cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let right: Vec<f32> = (0..rows * right_cols)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.07)
            .collect();
        let mut wide = vec![0.0f32; rows * total];
        for r in 0..rows {
            for c in 0..left_cols {
                wide[r * total + c] = left[r * left_cols + c];
            }
            for c in 0..right_cols {
                wide[r * total + left_cols + c] = right[r * right_cols + c];
            }
        }
        let mut dest = vec![0u8; quantize_q4_0(&wide, rows, total).len()];
        scatter_packed_concat_columns(
            &mut dest,
            &quantize_q4_0(&left, rows, left_cols),
            crate::compile::WeightFormat::Q4,
            rows,
            left_cols,
            total,
            0,
        );
        scatter_packed_concat_columns(
            &mut dest,
            &quantize_q4_0(&right, rows, right_cols),
            crate::compile::WeightFormat::Q4,
            rows,
            right_cols,
            total,
            left_cols,
        );
        assert_eq!(dest, quantize_q4_0(&wide, rows, total));
    }

    #[test]
    fn q6k_packed_concat_strips_per_source_padding() {
        // One superblock is 210 bytes, so each N=1 source pads to 212.
        // Concatenating the padded blobs would insert two zeros in the
        // middle of the superblock stream.
        let left = vec![1u8; 210];
        let right = vec![2u8; 210];
        let pad = |src: &[u8]| {
            let mut v = src.to_vec();
            v.resize(src.len().next_multiple_of(4), 0);
            v
        };
        let mut dest = vec![0u8; 420];
        scatter_packed_concat_columns(
            &mut dest,
            &pad(&left),
            crate::compile::WeightFormat::Q6K,
            256,
            1,
            2,
            0,
        );
        scatter_packed_concat_columns(
            &mut dest,
            &pad(&right),
            crate::compile::WeightFormat::Q6K,
            256,
            1,
            2,
            1,
        );
        assert_eq!(&dest[..210], &left[..]);
        assert_eq!(&dest[210..], &right[..]);
    }

    /// Q3_K's stride is 110, so two `[256, 1]` sources pad to 112 each but
    /// the combined `[256, 2]` parameter is 220 bytes, not 224. Upload
    /// order must not matter, and replacing one source must leave the
    /// other intact.
    #[test]
    fn q3k_packed_concat_sizes_the_pair_without_inner_padding() {
        use crate::compile::WeightFormat;
        use crate::graph::{DType, TensorType};

        let combined = TensorType::new(vec![256, 2], DType::Q3K).size_bytes();
        assert_eq!(combined, 220, "two 110-byte superblocks, already a word");
        assert_eq!(
            TensorType::new(vec![256, 1], DType::Q3K).size_bytes(),
            112,
            "a lone superblock pads to a word"
        );

        let left = vec![1u8; 110];
        let right = vec![2u8; 110];
        let pad = |src: &[u8]| {
            let mut v = src.to_vec();
            v.resize(src.len().next_multiple_of(4), 0);
            v
        };

        // Right first, then left: order must not matter.
        let mut dest = vec![0u8; combined];
        for (src, col) in [(&right, 1usize), (&left, 0usize)] {
            scatter_packed_concat_columns(&mut dest, &pad(src), WeightFormat::Q3K, 256, 1, 2, col);
        }
        assert_eq!(&dest[..110], &left[..]);
        assert_eq!(&dest[110..], &right[..]);

        // Replacing one source leaves the other alone.
        let replacement = vec![3u8; 110];
        scatter_packed_concat_columns(
            &mut dest,
            &pad(&replacement),
            WeightFormat::Q3K,
            256,
            1,
            2,
            0,
        );
        assert_eq!(&dest[..110], &replacement[..]);
        assert_eq!(&dest[110..], &right[..], "the other column must survive");
    }

    /// Q5_K's 176-byte stride is already a word, so its sources carry no
    /// tail and concatenate seamlessly.
    #[test]
    fn q5k_packed_concat_has_no_padding_seam() {
        use crate::compile::WeightFormat;
        use crate::graph::{DType, TensorType};

        assert_eq!(TensorType::new(vec![256, 2], DType::Q5K).size_bytes(), 352);
        let left = vec![4u8; 176];
        let right = vec![5u8; 176];
        let mut dest = vec![0u8; 352];
        for (src, col) in [(&left, 0usize), (&right, 1usize)] {
            scatter_packed_concat_columns(&mut dest, src, WeightFormat::Q5K, 256, 1, 2, col);
        }
        assert_eq!(&dest[..176], &left[..]);
        assert_eq!(&dest[176..], &right[..]);
    }
}

/// Result of [`auto_tune`] — capability snapshot from the connected GPU,
/// suitable for reporting or as the capabilities argument of a
/// capabilities-taking compile call.
#[derive(Clone, Debug)]
pub struct AutoTuneResult {
    /// Cooperative-matrix capabilities. Compile-time decisions
    /// (e.g. flash-attention-coop forward) gate on this.
    pub coop_caps: crate::codegen::CoopCaps,
}

/// Probe the GPU for cooperative_matrix capabilities. The result is a
/// capability description the caller compiles for or reports; there is
/// no shared global to install — everything that reaches the compiler
/// or the pipeline layer takes it as a parameter.
///
/// The second argument is unused; it is kept for API compatibility.
pub fn auto_tune(gpu: &blade_graphics::Context, _head_dim: u32) -> AutoTuneResult {
    let capabilities = gpu.capabilities();
    let cm = &capabilities.cooperative_matrix;
    let square = |shapes: &[[u32; 3]]| {
        [8, 16]
            .into_iter()
            .find(|&tile| shapes.contains(&[tile; 3]))
            .unwrap_or(0)
    };
    AutoTuneResult {
        coop_caps: crate::codegen::CoopCaps {
            f16_tile: square(&cm.f16_f32_shapes),
            f32_tile: square(&cm.f32_shapes),
            f16_attention_rows: if capabilities.shader_float16 {
                [16, 8]
                    .into_iter()
                    .find(|&rows| cm.f16_f32_shapes.contains(&[rows, 16, 16]))
                    .unwrap_or(0)
            } else {
                0
            },
        },
    }
}

// Host-side transfers — parameters, inputs, reads, dumps — live in
// `runtime/transfer.rs`. The methods are `pub(super)` because they are
// still `Session` methods; only the grouping is separate.
mod transfer;

// Turning a dispatch into bound shader data lives in `runtime/binding.rs`.
mod binding;
mod parameter_blend;
pub use parameter_blend::BlendParameterError;

// The execution half of `Session` continues here: waiting, stepping,
// recording, dispatch binding and the optimizer entry points.
impl Session {
    /// Measure a whole-program search sample without profiling waits.
    /// Timestamp harvesting between chunks serializes recording and GPU work;
    /// private kernel tuning and explicit profiles keep their timing settings.
    ///
    /// An error means a wait did not see the step finish, and the sample
    /// would time something else.
    pub(crate) fn measure_step(&mut self) -> Result<std::time::Duration, String> {
        self.wait_checked()?;
        let timing = std::mem::replace(&mut self.gpu_timing, false);
        let start = std::time::Instant::now();
        self.step();
        let waited = self.wait_checked();
        let elapsed = start.elapsed();
        self.gpu_timing = timing;
        waited.map(|()| elapsed)
    }

    /// Wait for any pending GPU work, including a caller submission reported
    /// through [`Session::track_submission`].
    ///
    /// A wait the device fails or cuts short is logged as an error and
    /// otherwise passes like a finished one, as it always has: this call
    /// has no way to report it. What the session reads back afterwards is
    /// then not the step's result.
    pub fn wait(&mut self) {
        if let Err(error) = self.wait_checked() {
            log::error!("{error}");
        }
    }

    /// [`Session::wait`] for a caller that must not read a result the device
    /// did not finish, such as program search, checkpoint saving, and a
    /// caller that times the step or hands its outputs on. Both waits are
    /// attempted, and the first failure is returned: the device failed the
    /// wait, or returned before the work was done. After an error nothing
    /// the step was to write may be read as its result.
    pub fn wait_checked(&mut self) -> Result<(), String> {
        let external = match self.external_sync_point.take() {
            Some(sp) => {
                let _span = tracing::info_span!("wait_external").entered();
                completed(self.gpu.wait_for(&sp, !0), "external submission")
            }
            None => Ok(()),
        };
        let Some(sp) = self.sync_point.take() else {
            return external;
        };
        log::debug!(target: "meganeura::submission", "wait begin");
        let _span = tracing::info_span!("wait").entered();
        let waited = match self.wait_policy {
            WaitPolicy::Block => self.gpu.wait_for(&sp, !0),
            WaitPolicy::Poll => loop {
                match self.gpu.wait_for(&sp, 0) {
                    Ok(false) => std::hint::spin_loop(),
                    finished => break finished,
                }
            },
        };
        let step = completed(waited, "step");
        self.last_gpu_timings = match step {
            Ok(()) => resolved_timings(&self.gpu, &mut self.encoder, self.gpu_timing),
            Err(_) => None,
        };
        log::debug!(target: "meganeura::submission", "wait complete");
        external.and(step)
    }

    /// Execute the full dispatch sequence (forward + backward + update).
    ///
    /// A prepared step must be completed with
    /// [`Session::finish_prepared_step`] instead.
    pub fn step(&mut self) {
        assert!(
            !self.step_prepared,
            "finish the prepared step before another full step"
        );
        let _span = tracing::info_span!(
            "step",
            dispatches = self.plan.dispatches.len(),
            groups = self.groups.len(),
            chunks = self.submission_chunks,
        )
        .entered();
        self.wait();

        self.encoder.start();
        self.profiled_pass_map.clear();
        let skip_invariants = self.invariants_cacheable && self.invariants_valid.get();
        self.encode_step(
            self.submission_chunks,
            self.profile_window.clone(),
            skip_invariants,
        );
        log::debug!(target: "meganeura::submission", "submit final chunk, {} dispatches", self.plan.dispatches.len());
        self.sync_point = Some(self.gpu.submit(&mut self.encoder));
        if self.invariants_cacheable {
            self.invariants_valid.set(true);
        }
    }

    /// Submit only the dependencies of [`SessionOptions::prepare_outputs`].
    ///
    /// Those outputs become readable once the submission completes. Late
    /// inputs, which the prepared outputs do not depend on, may then be set
    /// before [`Session::finish_prepared_step`] runs the rest of the step,
    /// gradient clipping and the optimizer. Until then parameters, optimizer
    /// state and early inputs must not change; direct GPU-buffer users must
    /// honor the same immutability and submission ordering as host uploads.
    pub fn prepare_step(&mut self) {
        assert!(!self.step_prepared, "step already prepared");
        assert!(
            self.grad_accum_scale.is_none(),
            "prepared steps do not support temporal accumulation"
        );
        assert!(
            self.profile_window.is_none(),
            "prepared steps do not support dispatch profiling"
        );
        let end = self
            .preparation
            .as_ref()
            .expect("no preparation outputs configured")
            .groups;
        self.wait();
        self.encoder.start();
        self.profiled_pass_map.clear();
        let chunks = self.preparation_chunks(end);
        // Parameters cannot change until the step finishes, so both halves
        // make the same choice about parameter-invariant dispatches.
        let skip_invariants = self.invariants_cacheable && self.invariants_valid.get();
        record_groups(
            &self.gpu,
            &mut self.encoder,
            &mut self.sync_point,
            &self.plan,
            &self.groups[..end],
            &self.pipelines,
            &self.buffers,
            chunks,
            self.gpu_timing,
            skip_invariants,
        );
        self.sync_point = Some(self.gpu.submit(&mut self.encoder));
        self.step_prepared = true;
    }

    /// Run the remainder of a step begun by [`Session::prepare_step`],
    /// followed by gradient clipping and the optimizer, exactly once.
    pub fn finish_prepared_step(&mut self) {
        assert!(self.step_prepared, "no prepared step to finish");
        let start = self.preparation.as_ref().unwrap().groups;
        self.wait();
        self.encoder.start();
        let chunks = self.preparation_chunks(self.groups.len() - start);
        let skip_invariants = self.invariants_cacheable && self.invariants_valid.get();
        record_groups(
            &self.gpu,
            &mut self.encoder,
            &mut self.sync_point,
            &self.plan,
            &self.groups[start..],
            &self.pipelines,
            &self.buffers,
            chunks,
            self.gpu_timing,
            skip_invariants,
        );
        if self.invariants_cacheable {
            self.invariants_valid.set(true);
        }
        self.encode_training_update();
        self.sync_point = Some(self.gpu.submit(&mut self.encoder));
        self.step_prepared = false;
    }

    /// The share of [`Session::set_submission_chunks`] for `groups` groups.
    fn preparation_chunks(&self, groups: usize) -> usize {
        groups
            .saturating_mul(self.submission_chunks)
            .div_ceil(self.groups.len().max(1))
            .max(1)
    }

    /// Record one step — the same work as [`Session::step`] — into a
    /// caller's command encoder instead of submitting it, so a host
    /// application can put inference or training in its own submissions
    /// next to its other passes (rendering, simulation, video processing).
    ///
    /// The encoder must belong to this session's context (build the session
    /// with [`crate::SessionConfig::gpu`] or [`Session::with_context`] set to
    /// the application's context) and be started. Nothing is submitted: the
    /// work runs when the caller submits the encoder.
    ///
    /// The encoder must use automatic barriers (`manual_barriers: false`).
    /// Blade then orders every pass after the ones recorded before it, which
    /// is what orders the step's passes among themselves and against the
    /// caller's passes on either side.
    ///
    /// # Data flow
    ///
    /// [`Session::input_buffer`] and [`Session::output_buffer`] name the
    /// session's storage, so the caller's own passes can write inputs and
    /// consume outputs in the same encoder, with no host round trip. Parameter updates of a training
    /// session happen on the GPU as part of the recorded step.
    ///
    /// # Synchronization
    ///
    /// The session cannot see the caller's submission. Host-side access that
    /// needs the GPU idle — [`Session::set_input`], readbacks,
    /// [`Session::wait`], dropping the session — only waits for it after
    /// [`Session::track_submission`] reports the returned sync point.
    /// Without that, the caller must wait before such calls. Recording
    /// several steps before a submission, or recording while earlier
    /// recorded work is in flight, is fine; the recorded steps execute in
    /// queue order.
    ///
    /// A recording carries all of a step's work, including what
    /// [`Session::step`] runs once and keeps while the parameters hold, such
    /// as a convolution's Winograd weight transform. The session cannot tell
    /// when a recording runs, so dropping one, or submitting it after a
    /// later step, leaves every other step correct.
    ///
    /// Settings baked into the recording (learning rate, Adam step count)
    /// are those current at the call. A parameter layout change, such as
    /// [`Session::share_parameter_from`], rewrites optimizer metadata on the
    /// host at the next recording and requires the GPU to be idle.
    ///
    /// # Limitations
    ///
    /// - Temporal gradient accumulation
    ///   ([`Session::set_grad_accumulate`]) needs a submission boundary
    ///   inside the step and is rejected with
    ///   [`RecordError::GradAccumulation`].
    /// - [`Session::set_submission_chunks`] and the profiling window apply to
    ///   [`Session::step`] only; the caller decides how to split submissions.
    pub fn record(
        &mut self,
        encoder: &mut blade_graphics::CommandEncoder,
    ) -> Result<(), RecordError> {
        assert!(
            !self.step_prepared,
            "finish the prepared step before recording"
        );
        if self.grad_accum_scale.is_some() {
            return Err(RecordError::GradAccumulation);
        }
        let _span = tracing::info_span!(
            "record",
            dispatches = self.plan.dispatches.len(),
            groups = self.groups.len(),
        )
        .entered();
        // The recording code writes into `self.encoder`. Lending the
        // caller's encoder in its place keeps a single code path for both.
        std::mem::swap(&mut self.encoder, encoder);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.encode_step(1, None, false);
        }));
        std::mem::swap(&mut self.encoder, encoder);
        if let Err(panic) = result {
            std::panic::resume_unwind(panic);
        }
        Ok(())
    }

    /// Report the sync point of a caller submission that carries work
    /// recorded by [`Session::record`], so that [`Session::wait`], the
    /// host-side uploads and readbacks, and dropping the session wait for
    /// it. Only the latest submission needs reporting: submissions to one
    /// queue complete in order.
    pub fn track_submission(&mut self, sync_point: blade_graphics::SyncPoint) {
        self.external_sync_point = Some(sync_point);
    }

    /// Record forward, backward and the optimizer into `self.encoder`, which
    /// must be started. `chunks` above one submits all but the last chunk;
    /// with a `profile_window`, the dispatches in it get passes of their own.
    /// `skip_invariants` leaves out the parameter-invariant dispatches, whose
    /// outputs an earlier submission of the session has already written.
    fn encode_step(
        &mut self,
        chunks: usize,
        profile_window: Option<std::ops::Range<usize>>,
        skip_invariants: bool,
    ) {
        if let Some(window) = profile_window {
            // Multi-pass mode: one compute pass per dispatch in the window,
            // with per-pass barriers and GPU timestamps. Enables
            // dump_gpu_timings() and profiled_dispatch_timings() after wait().
            //
            // A timed dispatch runs even where an ordinary step would reuse
            // its cached output: the capture expects one timing per dispatch
            // of the window, and running it again writes the same values.
            let passes = profile_pass_plan(&self.groups, self.plan.dispatches.len(), window);
            for encoded in passes {
                match encoded {
                    ProfilePass::Timed(i) => {
                        let dispatch = &self.plan.dispatches[i];
                        let pipeline = self.pipelines.get(i);
                        let mut pass = self.encoder.compute(&dispatch.label);
                        let mut pc = pass.with(pipeline);
                        Self::bind_dispatch(&self.buffers, dispatch, &mut pc);
                        pc.dispatch(dispatch.workgroups);
                        self.profiled_pass_map.push(Some(i));
                    }
                    ProfilePass::Untimed(spans) => {
                        let label =
                            format!("untimed {}..{}", spans[0].start, spans[spans.len() - 1].end);
                        let mut pass = self.encoder.compute(&label);
                        for (position, span) in spans.into_iter().enumerate() {
                            if position > 0 {
                                pass.barrier();
                            }
                            for i in span {
                                let dispatch = &self.plan.dispatches[i];
                                if skip_invariants && dispatch.parameter_invariant {
                                    continue;
                                }
                                let pipeline = self.pipelines.get(i);
                                let mut pc = pass.with(pipeline);
                                Self::bind_dispatch(&self.buffers, dispatch, &mut pc);
                                pc.dispatch(dispatch.workgroups);
                            }
                        }
                        self.profiled_pass_map.push(None);
                    }
                }
            }
        } else {
            // Inline-barrier mode: dispatches share one compute pass with
            // lightweight compute-to-compute barriers between groups. Avoids
            // the per-pass overhead of begin_pass/end_pass (timestamps, debug
            // labels) while maintaining correct memory ordering.
            //
            // With `set_submission_chunks`, the groups are spread over
            // several submissions so a co-tenant on the queue (a renderer,
            // typically) can slot its own work between them. The chunk
            // boundary needs no explicit barrier: blade closes each command
            // buffer with a conservative global one.
            record_groups(
                &self.gpu,
                &mut self.encoder,
                &mut self.sync_point,
                &self.plan,
                &self.groups,
                &self.pipelines,
                &self.buffers,
                chunks,
                self.gpu_timing,
                skip_invariants,
            );
        }
        self.encode_training_update();
    }

    /// Record gradient clipping and the pending optimizer update.
    fn encode_training_update(&mut self) {
        // Gradient clipping runs after backward and before the optimizer in
        // the same GPU submission. Global clipping measures the concatenated
        // gradient; AGC measures each parameter and its gradient separately.
        let update = if let Some(lr) = self.pending_lr {
            Some(optimizer::Update::Sgd { lr })
        } else {
            self.pending_adam.map(
                |(lr, beta1, beta2, eps, algorithm)| optimizer::Update::Adam {
                    lr,
                    beta1,
                    beta2,
                    eps,
                    algorithm,
                },
            )
        };
        let needs_clip =
            (self.pending_grad_clip.is_some() || self.pending_agc.is_some()) && update.is_some();
        // Cadence: skip the clip on (every-1)/every fraction of steps
        // when grad_clip_every > 1. Default 1 = every step.
        let clip = needs_clip && {
            self.grad_clip_tick = self.grad_clip_tick.wrapping_add(1);
            self.grad_clip_tick.is_multiple_of(self.grad_clip_every)
        };
        self.encode_optimizer(update, clip);
    }

    fn optimizer_len(plan: &ExecutionPlan, param: BufferRef) -> u32 {
        let len = match plan.param_types.get(&param) {
            Some(ty) => {
                assert_eq!(
                    ty.dtype,
                    crate::graph::DType::F32,
                    "optimizer/clip/accumulation requires F32 trainable parameter storage"
                );
                ty.num_elements()
            }
            None => plan.buffers[param.0 as usize] / 4,
        };
        u32::try_from(len).expect("optimizer parameter exceeds u32 element limit")
    }

    // Dispatch binding lives in `runtime/binding.rs`. The methods are
    // `pub(super)` because they are still `Session` methods.
}

impl Session {
    /// Apply SGD updates to all parameters on the GPU.
    pub fn sgd_step(&mut self, learning_rate: f32) {
        let _span = tracing::info_span!("sgd_step").entered();
        self.run_optimizer(optimizer::Update::Sgd { lr: learning_rate });
    }

    /// Configure SGD updates to run after each `step()`.
    ///
    /// `step()` appends all SGD parameter updates to the same GPU
    /// submission as forward+backward — eliminating the submit/wait
    /// overhead of a separate `sgd_step()` call. Persistent: once set,
    /// every subsequent `step()` runs the SGD update at the current
    /// learning rate. Call again to change the rate, switch to Adam via
    /// [`set_adam`](Self::set_adam), or stop optimizer updates via
    /// [`clear_optimizer`](Self::clear_optimizer).
    pub fn set_learning_rate(&mut self, lr: f32) {
        self.pending_lr = Some(lr);
        // Switching optimizers: SGD wins, Adam state stops applying.
        self.pending_adam = None;
    }

    /// Enable global gradient-norm clipping for `step()`. When set,
    /// `step()` reads all `param_grad_pairs` to CPU after backward,
    /// computes the concatenated L2 norm, and scales every gradient
    /// buffer by `min(1, max_norm / total_norm)` before the SGD/Adam
    /// optimizer pass runs. Mirrors PyTorch's
    /// `clip_grad_norm_(parameters, max_norm)`.
    ///
    /// Cost: one extra CPU readback + upload of all gradient buffers
    /// per `step()` (~1-10 ms typical, depending on parameter count).
    /// Use this on tasks where Adam's per-parameter variance estimate
    /// drives the per-step update unbounded — sparse-reward visual
    /// training (Atari) without it eventually NaN-collapses.
    ///
    /// Pass `0.0` or call `disable_grad_clip()` to disable.
    /// Persistent: stays on across `step()` calls until cleared.
    pub fn set_grad_clip_norm(&mut self, max_norm: f32) {
        self.pending_grad_clip = if max_norm > 0.0 { Some(max_norm) } else { None };
        self.pending_agc = None;
    }

    /// Enable adaptive gradient clipping for every trainable parameter.
    ///
    /// Each gradient is scaled to at most
    /// `clip * max(min_param_norm, ||parameter||)`. This matches the
    /// per-parameter transformation used by DreamerV3.
    pub fn set_adaptive_grad_clip(&mut self, clip: f32, min_param_norm: f32) {
        assert!(
            clip >= 0.0 && clip.is_finite(),
            "AGC clip must be finite and non-negative"
        );
        assert!(
            min_param_norm >= 0.0 && min_param_norm.is_finite(),
            "AGC minimum parameter norm must be finite and non-negative"
        );
        self.pending_agc = if clip > 0.0 {
            Some((clip, min_param_norm))
        } else {
            None
        };
        self.pending_grad_clip = None;
    }

    /// Disable gradient clipping for subsequent `step()` calls.
    pub fn disable_grad_clip(&mut self) {
        self.pending_grad_clip = None;
        self.pending_agc = None;
    }

    /// Set clip cadence. `every=1` clips every step (PyTorch default).
    /// `every=5` clips every 5th step and amortizes the extra
    /// submit/readback overhead 5x. The NaN-collapse failure mode
    /// accumulates over thousands of steps, so values up to ~10 are
    /// usually fine; higher cadences trade away clipping precision.
    pub fn set_grad_clip_every(&mut self, every: u32) {
        self.grad_clip_every = every.max(1);
        self.grad_clip_tick = 0;
    }

    /// CPU-side gradient clipping helper. Reads all grad buffers,
    /// computes the L2 norm of the concatenation, and if it exceeds
    /// `max_norm`, scales every buffer in place by `max_norm / norm`.
    /// Returns `(pre_clip_norm, did_clip)`.
    ///
    /// Diagnostic/fallback helper; `step()` uses GPU clipping instead.
    pub fn clip_grad_norm_cpu(&mut self, max_norm: f32) -> (f32, bool) {
        if max_norm <= 0.0 {
            return (0.0, false);
        }
        self.wait();
        // Sum of squares across all gradient buffers.
        let mut total_sq: f64 = 0.0;
        let mut buffers: Vec<(BufferRef, Vec<f32>)> =
            Vec::with_capacity(self.plan.param_grad_pairs.len());
        for &(param_buf, grad_buf) in &self.plan.param_grad_pairs {
            let n = Self::optimizer_len(&self.plan, param_buf) as usize;
            let mut data = vec![0.0f32; n];
            self.read_buffer(grad_buf, &mut data);
            for &v in &data {
                if v.is_finite() {
                    total_sq += (v as f64) * (v as f64);
                }
            }
            buffers.push((grad_buf, data));
        }
        let total_norm = (total_sq as f32).sqrt();
        if !total_norm.is_finite() || total_norm <= max_norm {
            return (total_norm, false);
        }
        let scale = max_norm / total_norm;
        for (grad_buf, mut data) in buffers {
            for v in &mut data {
                *v *= scale;
            }
            self.write_raw_buffer(
                self.buffers[grad_buf.0 as usize],
                bytemuck::cast_slice(&data),
                self.logical_host_visible(grad_buf),
            );
        }
        (total_norm, true)
    }

    /// Set a per-parameter learning rate multiplier, keyed by name
    /// prefix. The effective LR for a parameter is `base_lr * mul`
    /// where `mul` is the multiplier of the LONGEST matching prefix
    /// (default 1.0 if no prefix matches). Applies to both SGD and
    /// Adam updates. Persists across calls; pass `1.0` to clear.
    ///
    /// Use case: a single shared session with mixed-rate training,
    /// e.g. boost the policy head's LR relative to the encoder when
    /// the encoder receives more gradient flow than is healthy. From
    /// kindle's gradient-inspection findings on LunarLander, the
    /// encoder's obs_proj receives 50-100× the gradient of the
    /// policy.fc layers; setting `set_lr_multiplier("policy.", 5.0)`
    /// rebalances this without splitting the session.
    pub fn set_lr_multiplier(&mut self, name_prefix: &str, mul: f32) {
        // Replace existing entry for this prefix, or push new.
        if let Some(pos) = self
            .lr_multipliers
            .iter()
            .position(|entry| entry.0 == name_prefix)
        {
            self.lr_multipliers[pos].1 = mul;
        } else {
            self.lr_multipliers.push((name_prefix.to_string(), mul));
        }
    }

    /// Clear all per-parameter LR multipliers (returns all params to
    /// the base learning rate).
    pub fn clear_lr_multipliers(&mut self) {
        self.lr_multipliers.clear();
    }

    /// Internal: longest-prefix-match lookup. Static helper so it can
    /// be called from inside the SGD/Adam loops without holding `&self`
    /// across the buffer borrow.
    fn lr_multiplier_for_buf(
        param_buffers: &[(String, BufferRef)],
        multipliers: &[(String, f32)],
        buf: BufferRef,
    ) -> f32 {
        if multipliers.is_empty() {
            return 1.0;
        }
        let Some(entry) = param_buffers.iter().find(|e| e.1 == buf) else {
            return 1.0;
        };
        let name = &entry.0;
        let mut best: (usize, f32) = (0, 1.0);
        for m in multipliers {
            let (prefix, mul) = (&m.0, m.1);
            if name.starts_with(prefix.as_str()) && prefix.len() >= best.0 {
                best = (prefix.len(), mul);
            }
        }
        best.1
    }

    /// CPU-fallback SGD update.
    pub fn sgd_step_cpu(&mut self, learning_rate: f32) {
        assert!(
            !self.step_prepared,
            "cannot update parameters during a prepared step"
        );
        let _span = tracing::info_span!("sgd_step_cpu").entered();
        self.wait();
        for &(param_buf, grad_buf) in &self.plan.param_grad_pairs {
            let size = Self::optimizer_len(&self.plan, param_buf) as usize;
            let mut param = vec![0.0f32; size];
            let mut grad = vec![0.0f32; size];
            self.read_buffer(param_buf, &mut param);
            self.read_buffer(grad_buf, &mut grad);
            for i in 0..size {
                param[i] -= learning_rate * grad[i];
            }
            self.write_raw_buffer(
                self.buffers[param_buf.0 as usize],
                bytemuck::cast_slice(&param),
                self.logical_host_visible(param_buf),
            );
        }
    }

    /// Apply Adam optimizer updates to all parameters on the GPU.
    pub fn adam_step(&mut self, lr: f32, beta1: f32, beta2: f32, eps: f32) {
        let _span = tracing::info_span!("adam_step").entered();
        self.run_optimizer(optimizer::Update::Adam {
            lr,
            beta1,
            beta2,
            eps,
            algorithm: AdaptiveOptimizer::Adam,
        });
    }

    /// Configure Adam updates to run after each `step()`.
    ///
    /// Analogous to [`set_learning_rate`](Self::set_learning_rate) for
    /// SGD: persistent until reconfigured or cleared. Call again to
    /// change hyperparameters (LR schedule, warmup), switch to SGD via
    /// [`set_learning_rate`](Self::set_learning_rate), or stop optimizer
    /// updates via [`clear_optimizer`](Self::clear_optimizer).
    pub fn set_adam(&mut self, lr: f32, beta1: f32, beta2: f32, eps: f32) {
        self.ensure_adam_state();
        self.pending_adam = Some((lr, beta1, beta2, eps, AdaptiveOptimizer::Adam));
        // Switching optimizers: Adam wins, SGD stops applying.
        self.pending_lr = None;
    }

    /// Configure LaProp updates to run after each `step()`.
    ///
    /// LaProp updates the RMS estimate from the clipped raw gradient,
    /// normalizes that gradient, and only then accumulates momentum. This is
    /// the optimizer ordering used by DreamerV3. Its two state tensors are
    /// checkpoint-compatible with Adam's `m` and `v` buffers.
    pub fn set_laprop(&mut self, lr: f32, beta1: f32, beta2: f32, eps: f32) {
        self.ensure_adam_state();
        self.pending_adam = Some((lr, beta1, beta2, eps, AdaptiveOptimizer::LaProp));
        self.pending_lr = None;
    }

    /// Accumulate the L2 norm of each consecutive gradient group for one
    /// parameter on every Adam update.
    ///
    /// For a `[N, 3]` position parameter, `group_size = 3` produces `N`
    /// values containing the exact temporal sum of each point's gradient
    /// magnitude. Collection is folded into the existing Adam dispatch and
    /// adds no synchronization. Configuring another parameter replaces and
    /// zeroes the previous accumulator.
    pub fn set_adam_grouped_grad_norm(&mut self, name: &str, group_size: usize) {
        assert!(group_size > 0, "gradient group size must be non-zero");
        let group_size = u32::try_from(group_size).expect("gradient group size exceeds u32");
        let param_index = self
            .adam_state_index(name)
            .unwrap_or_else(|| panic!("no Adam state for param: {name}"));
        let param_len = self.param_size(name).expect("parameter exists");
        assert_eq!(
            param_len % group_size as usize,
            0,
            "parameter {name:?} has {param_len} elements, not divisible by group size {group_size}",
        );
        let len = param_len / group_size as usize;
        let byte_len = len * std::mem::size_of::<f32>();

        self.wait();
        if let Some(previous) = self.adam_grouped_grad_norm.take() {
            self.gpu.destroy_buffer(previous.buffer);
        }
        let buffer = self.gpu.create_buffer(blade_graphics::BufferDesc {
            name: "adam_grouped_grad_norm",
            size: (byte_len as u64).max(4),
            memory: blade_graphics::Memory::Shared,
        });
        unsafe {
            std::ptr::write_bytes(buffer.data(), 0, byte_len.max(4));
        }
        self.adam_grouped_grad_norm = Some(AdamGroupedGradNorm {
            param_index,
            group_size,
            len,
            buffer,
        });
    }

    /// Read the grouped gradient-norm totals configured by
    /// [`Session::set_adam_grouped_grad_norm`].
    pub fn read_adam_grouped_grad_norm(&self, name: &str) -> Vec<f32> {
        let accumulator = self
            .adam_grouped_grad_norm
            .as_ref()
            .expect("Adam grouped gradient norm is not configured");
        assert_eq!(
            self.adam_state_index(name),
            Some(accumulator.param_index),
            "Adam grouped gradient norm is configured for another parameter",
        );
        self.read_f32_buffers(
            &[(
                accumulator.buffer.at(0),
                accumulator.len * std::mem::size_of::<f32>(),
            )],
            "adam_grouped_grad_norm_readback",
        )
        .pop()
        .unwrap()
    }

    /// Set the decoupled weight-decay coefficient for the Adam update,
    /// turning it into AdamW: each step also applies `param -= lr * wd * param`,
    /// independent of the gradient. 0.0 (the default) is plain Adam. Persists
    /// across steps until changed; unaffected by [`Self::set_adam`].
    pub fn set_weight_decay(&mut self, wd: f32) {
        self.adam_wd = wd;
    }

    /// Stop running optimizer updates after `step()`.
    ///
    /// Forward+backward still runs (gradients are computed) but no SGD
    /// or Adam pass is appended. Useful when freezing parameters for
    /// evaluation or pinning the model after a warmup phase.
    /// Retains allocated moments and counters so reconfiguration can resume.
    pub fn clear_optimizer(&mut self) {
        self.pending_lr = None;
        self.pending_adam = None;
    }

    /// Enable temporal gradient accumulation over `micro_batches` steps.
    ///
    /// meganeura's static-graph backward *overwrites* each param's grad
    /// buffer every `step()` (it sums contributions within one backward,
    /// not across calls). With accumulation enabled, each `step()`
    /// instead adds `grad / micro_batches` into a persistent accumulator,
    /// and the optimizer (clip + Adam/SGD) reads that accumulator — so
    /// `step()` K times then one optimizer-bearing step trains on the
    /// mean gradient of K micro-batches at single-batch GPU memory.
    ///
    /// Call [`Session::zero_grad`] before each K-step window. Pass
    /// `micro_batches = 1` (or [`Session::clear_grad_accumulate`]) to
    /// restore direct single-step optimizer reads.
    pub fn set_grad_accumulate(&mut self, micro_batches: u32) {
        assert!(
            !self.step_prepared,
            "cannot change accumulation during a prepared step"
        );
        assert!(micro_batches >= 1);
        if micro_batches == 1 {
            self.grad_accum_scale = None;
            return;
        }
        if self.grad_accum.is_none() {
            ensure_device_memory_budget(
                &self.gpu,
                optimizer::ChunkBuffers::bytes(self),
                "gradient accumulation buffers",
            );
            let mut device_bufs = Vec::new();
            let accumulators = optimizer::ChunkBuffers::new(self, "grad_accum", &mut device_bufs);
            self.grad_accum = Some(accumulators);
            self.zero_optimizer_buffers(&device_bufs, "zero_grad_accum");
        }
        self.grad_accum_scale = Some(1.0 / micro_batches as f32);
    }

    pub fn clear_grad_accumulate(&mut self) {
        self.grad_accum_scale = None;
    }

    /// Zero the gradient accumulators (PyTorch `optimizer.zero_grad()`).
    /// No-op unless [`Session::set_grad_accumulate`] is active.
    pub fn zero_grad(&mut self) {
        if self.grad_accum.is_none() {
            return;
        }
        self.wait();
        let buffers: Vec<_> = self
            .grad_accum
            .as_ref()
            .expect("gradient accumulators")
            .buffers
            .iter()
            .zip(&self.optimizer_chunks)
            .map(|(&buffer, chunk)| (buffer, chunk.bytes as u64))
            .collect();
        if self.optimizer_device {
            self.zero_optimizer_buffers(&buffers, "zero_grad");
        } else {
            for (buffer, size) in buffers {
                unsafe {
                    std::ptr::write_bytes(buffer.data(), 0, size as usize);
                }
            }
        }
    }

    pub fn memory_summary(&self) -> MemorySummary {
        let total: usize = self.plan.buffers.iter().sum();
        let largest = self.plan.buffers.iter().copied().max().unwrap_or(0);
        let chunk_bytes = optimizer::ChunkBuffers::bytes(self);
        let adam_bytes = usize::from(self.adam_state.is_some()) * chunk_bytes * 2;
        let grad_accumulator_bytes = usize::from(self.grad_accum.is_some()) * chunk_bytes;
        let clip_partial_bytes = if self.grad_clip_partials.is_some() {
            optimizer::clip_slots(&self.plan) as usize * 8
        } else {
            0
        };
        let clip_partial_bytes = clip_partial_bytes
            + usize::from(self.agc_scales.is_some()) * self.plan.param_grad_pairs.len() * 4;
        let clip_bytes = usize::from(self.grad_clip_acc.is_some()) * 4 + clip_partial_bytes;
        let optimizer_aux_bytes = clip_bytes
            + self
                .adam_grouped_grad_norm
                .as_ref()
                .map_or(0, |state| (state.len * 4).max(4));
        MemorySummary {
            total_buffer_bytes: total,
            adam_state_bytes: adam_bytes,
            grad_accumulator_bytes,
            optimizer_aux_bytes,
            num_buffers: self.plan.buffers.len(),
            largest_buffer_bytes: largest,
            allocated_buffer_bytes: self
                .alias
                .sizes
                .iter()
                .map(|&size| aligned_allocation_bytes(size))
                .sum(),
            num_allocations: self.alias.sizes.len(),
            device_local_bytes: self
                .alias
                .sizes
                .iter()
                .zip(&self.alias.device_local)
                .filter_map(|(&size, &device)| device.then_some(aligned_allocation_bytes(size)))
                .sum::<usize>()
                + if self.optimizer_device {
                    adam_bytes + grad_accumulator_bytes + clip_bytes
                } else {
                    0
                },
        }
    }

    /// Per-process GPU memory usage, or `None` when the backend cannot
    /// report it.
    ///
    /// Vulkan requires `VK_EXT_memory_budget`; a device without it reports
    /// a zero budget, which is returned as `None` rather than as zero bytes
    /// so that "unsupported" is never recorded as a measurement.
    pub fn device_memory_stats(&self) -> Option<DeviceMemoryStats> {
        let stats = self.gpu.memory_stats();
        // A supported query always reports a non-zero budget; usage alone
        // cannot distinguish "nothing allocated" from "not implemented".
        if stats.budget == 0 {
            return None;
        }
        Some(DeviceMemoryStats {
            usage_bytes: stats.usage,
            budget_bytes: stats.budget,
        })
    }

    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    /// The cooperative configuration this session settled on, after its
    /// policy and the device's qualification.
    #[cfg(test)]
    pub(crate) fn coop_config(&self) -> Option<crate::codegen::CoopConfig> {
        self.coop_config
    }

    /// The barrier groups, which [`Self::plan`] leaves out.
    pub(crate) fn groups(&self) -> &[std::ops::Range<usize>] {
        &self.groups
    }

    /// Number of barrier groups (compute passes) in the dispatch sequence.
    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    /// GPU device and driver name.
    pub fn device_information(&self) -> &blade_graphics::DeviceInformation {
        self.gpu.device_information()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.wait();
        if let Some(mut pipeline) = self.blend_pipeline.take() {
            self.gpu.destroy_compute_pipeline(&mut pipeline);
        }
        self.gpu.destroy_command_encoder(&mut self.encoder);
        if let Some(staging) = self.upload_staging.get_mut().take() {
            self.gpu.destroy_buffer(staging.buffer);
        }
        if let Some(mut encoder) = self.readback.get_mut().encoder.take() {
            self.gpu.destroy_command_encoder(&mut encoder);
        }
        if let Some(staging) = self.readback.get_mut().staging.take() {
            self.gpu.destroy_buffer(staging.buffer);
        }
        self.pipelines.selected.clear();
        self.pipelines.map.clear();
        // `buffers` holds aliased copies of these handles; destroy each
        // physical allocation exactly once.
        if let Some((ref m, ref v)) = self.adam_state {
            for &buffer in m.buffers.iter().chain(&v.buffers) {
                self.gpu.destroy_buffer(buffer);
            }
        }
        if let Some(buffer) = self.optimizer_segments {
            self.gpu.destroy_buffer(buffer);
        }
        if let Some(buffer) = self.grad_clip_acc {
            self.gpu.destroy_buffer(buffer);
        }
        if let Some(buffer) = self.grad_clip_partials {
            self.gpu.destroy_buffer(buffer);
        }
        if let Some(buffer) = self.agc_scales {
            self.gpu.destroy_buffer(buffer);
        }
        if let Some(ref accumulator) = self.adam_grouped_grad_norm {
            self.gpu.destroy_buffer(accumulator.buffer);
        }
        if let Some(ref accumulators) = self.grad_accum {
            for &buffer in &accumulators.buffers {
                self.gpu.destroy_buffer(buffer);
            }
        }
    }
}
