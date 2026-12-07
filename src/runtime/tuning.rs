use super::{Gpu, Pipelines, Session, Variant, ensure_device_memory_budget};
use crate::compile::{BufferRef, Dispatch, ShaderEntry};
use crate::tune::{
    MachineProfile, MatmulTile, TileFamily, TuneCalibration, TuneClass, TuneDecision, TuneError,
    TuneOptions, TuneOutcome, TunePreparationTimes, TuneQualificationTimes, TuneReport,
    TuneScratchStats, TuneScratchUsage, TuneStrategy, decide, measure_pairs,
};
use blade_graphics as bg;
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

mod race;

/// Uniform scratch reserved by each single-buffer encoder in the pinned Blade
/// Vulkan backend (4845d65). Reserve it on every backend, conservatively, until
/// Blade exposes encoder allocation sizes. Pipelines and opaque driver command
/// and descriptor allocations are outside this buffer budget.
/// `TuneOptions::max_scratch_bytes` limits buffers only; these allowances
/// come on top and are checked against device headroom.
pub(super) const ENCODER_SCRATCH_BYTES: usize = 1 << 20;

/// Qualified private-scratch kernel comparisons, resumable by later tuning.
///
/// Each decision is keyed by class key, initial tile, and modeled weight reuse,
/// and records the selected winner plus the set of challengers already decided
/// against it. A different reuse count cannot inherit the decision, while
/// adding, removing, or reordering challengers reuses prior decisions and
/// probes only undecided challengers.
/// Later searches on the same engine, device, driver and decision policy install
/// the recorded winner and probe only the challengers it has not decided.
/// [`crate::train::build_measured`] still requires whole-program qualification
/// and paired timing before a memoized winner can replace its incumbent; the
/// private-scratch result alone does not establish a whole-program speedup.
/// A memo used on another engine version, device, driver or policy starts over instead of
/// transferring decisions. Share one between searches through
/// [`crate::train::BuildSearchOptions::kernel_memo`], and between processes
/// with [`Self::save`] and [`Self::load`].
pub struct KernelMemo {
    scope: Option<MemoScope>,
    progress: HashMap<MemoKey, Vec<KernelProgress>>,
    /// Challengers a fused class skipped because its plain product's winner
    /// beat them (see [`TuneClass::plain`]), with the process that skipped
    /// them. The shortcut saves search time where it runs; a later process
    /// with the memo measures them for the fused class itself.
    deferred: HashMap<MemoKey, Vec<(MatmulTile, u64)>>,
    /// This process, as recorded in `deferred`.
    process: u64,
}

impl Default for KernelMemo {
    fn default() -> Self {
        Self {
            scope: None,
            progress: HashMap::new(),
            deferred: HashMap::new(),
            process: process_token(),
        }
    }
}

/// A random number fixed for the life of this process.
fn process_token() -> u64 {
    use std::hash::{BuildHasher as _, Hasher as _};
    static TOKEN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TOKEN.get_or_init(|| {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.finish()
    })
}

// Bump when kernel generation, qualification or decision semantics change,
// including changes between package releases. This also versions the memo schema.
const KERNEL_MEMO_REVISION: u32 = 19;

/// Undecided classes predicted to total less than this share of the plan are
/// not probed. Kernel winners are accepted together, so classes well below
/// the whole-step improvement bar still add up, and predictions can be off by
/// several times: only dust is dropped. Visiting the largest classes first
/// already leaves the tail to the deadline when the budget is short.
const NEGLIGIBLE_PLAN_SHARE: f64 = 0.001;

/// What a recorded decision depends on besides its class key.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct MemoScope {
    // Unversioned files deserialize but cannot match the current scope.
    #[serde(default)]
    revision: u32,
    #[serde(default)]
    engine_version: String,
    device: String,
    driver: String,
    driver_info: String,
    /// Bits, so that a saved memo compares exactly.
    min_improvement: u64,
    warmup_runs: u32,
    sample_pairs: usize,
    dispatches_per_sample: u32,
    target_sample_time: Option<Duration>,
    /// Races decide from shared rounds; keep their decisions apart.
    #[serde(default)]
    strategy: TuneStrategy,
    /// GPU and host timings measure different costs and cannot share decisions.
    #[serde(default)]
    gpu_timestamps: bool,
}

impl MemoScope {
    fn new(info: &bg::DeviceInformation, options: &TuneOptions) -> Self {
        Self {
            revision: KERNEL_MEMO_REVISION,
            engine_version: env!("CARGO_PKG_VERSION").into(),
            device: info.device_name.clone(),
            driver: info.driver_name.clone(),
            driver_info: info.driver_info.clone(),
            min_improvement: options.min_improvement.to_bits(),
            warmup_runs: options.warmup_runs,
            sample_pairs: options.sample_pairs,
            dispatches_per_sample: options.dispatches_per_sample,
            target_sample_time: options.target_sample_time,
            strategy: options.strategy,
            gpu_timestamps: false,
        }
    }
}

#[derive(serde::Deserialize)]
struct MemoHeader {
    scope: Option<MemoScope>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct MemoFile {
    scope: Option<MemoScope>,
    progress: Vec<(MemoKey, Vec<KernelProgress>)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    deferred: Vec<(MemoKey, Vec<(MatmulTile, u64)>)>,
}

impl KernelMemo {
    /// Resume only decisions made on this engine, device and driver under the
    /// decision policy of `options`; budgets and scope do not change a decision.
    pub(crate) fn bind(&mut self, gpu: &Gpu, options: &TuneOptions, gpu_timing: bool) {
        let mut scope = MemoScope::new(gpu.device_information(), options);
        scope.gpu_timestamps =
            options.strategy == TuneStrategy::Race && gpu_timing && gpu.capabilities().timing;
        self.bind_scope(scope);
    }

    fn bind_scope(&mut self, scope: MemoScope) {
        if self.scope.as_ref() != Some(&scope) {
            if !self.progress.is_empty() {
                log::info!(
                    "kernel memo: discarding {} decisions from another engine, device or policy",
                    self.progress.len()
                );
            }
            self.progress.clear();
            self.deferred.clear();
            self.scope = Some(scope);
        }
    }

    /// Classes with recorded progress.
    pub fn len(&self) -> usize {
        self.progress.len()
    }

    pub fn is_empty(&self) -> bool {
        self.progress.is_empty()
    }

    /// Best recorded progress entry whose winner is still admissible for `class`.
    fn find_progress(&self, key: &MemoKey, class: &SearchClass) -> Option<&KernelProgress> {
        self.progress
            .get(key)?
            .iter()
            .filter(|progress| progress.applies_to(class))
            .max_by_key(|progress| {
                let complete = progress.is_complete(class);
                let covered = class
                    .challengers
                    .iter()
                    .filter(|tile| **tile == progress.selected || progress.decided.contains(tile))
                    .count();
                (complete, covered)
            })
    }

    /// Best progress recorded for the plain product behind a fused class (see
    /// [`TuneClass::plain`]) whose winner `class` can take. The plain class
    /// may have started from another initial tile.
    fn plain_progress(&self, key: &MemoKey, class: &SearchClass) -> Option<&KernelProgress> {
        let plain = key.2.plain()?;
        // After coverage, prefer the class's own initial tile and then earlier
        // candidates, so that hash order never picks the entry.
        let rank = |tile: &MatmulTile| {
            std::iter::once(&class.initial)
                .chain(&class.challengers)
                .position(|candidate| candidate == tile)
                .map_or(0, |position| usize::MAX - position)
        };
        self.progress
            .iter()
            .filter(|&(k, _)| k.0 == key.0 && k.1 == key.1 && k.2 == plain && k.4 == key.4)
            .flat_map(|(k, entries)| entries.iter().map(move |progress| (k, progress)))
            .filter(|&(_, progress)| progress.applies_to(class))
            .max_by_key(|&(k, progress)| {
                let covered = class
                    .challengers
                    .iter()
                    .filter(|tile| **tile == progress.selected || progress.decided.contains(tile))
                    .count();
                (covered, rank(&k.3), rank(&progress.selected))
            })
            .map(|(_, progress)| progress)
    }

    /// Record or merge progress for `key` while keeping one entry per distinct
    /// winner so superset programs never overwrite a subset program's winner.
    fn record_progress(&mut self, key: MemoKey, mut updated: KernelProgress) {
        let entries = self.progress.entry(key.clone()).or_default();
        // Copy transitive coverage from any beaten sibling winners without
        // deleting their entries (smaller challenger subsets still need them).
        let mut extra = Vec::new();
        for p in entries.iter() {
            if p.selected != updated.selected && updated.decided.contains(&p.selected) {
                extra.extend_from_slice(&p.decided);
            }
        }
        for tile in extra {
            record_decided(&mut updated.decided, tile);
        }
        // A decided challenger is no longer deferred.
        if let Some(deferred) = self.deferred.get_mut(&key) {
            deferred
                .retain(|&(tile, _)| tile != updated.selected && !updated.decided.contains(&tile));
            if deferred.is_empty() {
                self.deferred.remove(&key);
            }
        }
        if let Some(existing) = entries.iter_mut().find(|p| p.selected == updated.selected) {
            for &tile in &existing.decided {
                record_decided(&mut updated.decided, tile);
            }
            *existing = updated;
        } else {
            entries.push(updated);
        }
    }

    /// Whether the plain product's winner `plain` lets this process skip
    /// `tile` for the fused class `key`: it beat the tile, and no earlier
    /// process skipped the tile for this class already.
    fn plain_skips(&self, key: &MemoKey, plain: &KernelProgress, tile: &MatmulTile) -> bool {
        plain.beat(tile)
            && !self.deferred.get(key).is_some_and(|deferred| {
                deferred
                    .iter()
                    .any(|&(deferred, process)| deferred == *tile && process != self.process)
            })
    }

    /// Record that this process skipped `tiles` for the fused class `key`.
    fn defer(&mut self, key: &MemoKey, tiles: &[MatmulTile]) {
        if tiles.is_empty() {
            return;
        }
        let deferred = self.deferred.entry(key.clone()).or_default();
        for &tile in tiles {
            if !deferred.iter().any(|&(deferred, _)| deferred == tile) {
                deferred.push((tile, self.process));
            }
        }
    }

    /// Read a memo written by [`Self::save`]. Incompatible revisions are
    /// discarded before decoding version-specific entries; corrupt files of the
    /// current revision still return `Err(InvalidData)`.
    pub fn load(path: impl AsRef<std::path::Path>) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let header: MemoHeader = serde_json::from_slice(&bytes)?;
        if header
            .scope
            .as_ref()
            .is_some_and(|scope| scope.revision != KERNEL_MEMO_REVISION)
        {
            log::info!(
                "kernel memo: discarding decisions from incompatible revision {} (expected {KERNEL_MEMO_REVISION})",
                header.scope.as_ref().unwrap().revision
            );
            return Ok(Self {
                scope: header.scope,
                ..Self::default()
            });
        }
        let file: MemoFile = serde_json::from_slice(&bytes)?;
        Ok(Self {
            scope: file.scope,
            progress: file.progress.into_iter().collect(),
            deferred: file.deferred.into_iter().collect(),
            ..Self::default()
        })
    }

    /// Write the memo, replacing `path` only once the whole file is written.
    /// Concurrent saves are independent; the last successful rename wins.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> std::io::Result<()> {
        use std::io::Write as _;
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_SAVE: AtomicU64 = AtomicU64::new(0);

        let path = path.as_ref();
        let file = MemoFile {
            scope: self.scope.clone(),
            progress: self
                .progress
                .iter()
                .map(|(key, progress)| (key.clone(), progress.clone()))
                .collect(),
            deferred: self
                .deferred
                .iter()
                .map(|(key, deferred)| (key.clone(), deferred.clone()))
                .collect(),
        };
        let contents = serde_json::to_vec(&file)?;
        let file_name = path.file_name().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "memo path needs a file name",
            )
        })?;
        // Keep the temporary beside the destination for an atomic rename, but
        // never truncate a sibling file or another writer's in-flight save.
        let (partial, mut output) = loop {
            let mut name = file_name.to_os_string();
            name.push(format!(
                ".{}-{}.partial",
                std::process::id(),
                NEXT_SAVE.fetch_add(1, Ordering::Relaxed)
            ));
            let partial = path.with_file_name(name);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&partial)
            {
                Ok(output) => break (partial, output),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        };
        let result = output.write_all(&contents);
        drop(output);
        let result = result.and_then(|()| std::fs::rename(&partial, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
        result
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct KernelProgress {
    selected: MatmulTile,
    /// Challengers already decided against `selected`, stored as a set-like
    /// list so reordering or extending a class's candidate list preserves prior
    /// decisions and probes only newly added challengers.
    decided: Vec<MatmulTile>,
}

impl KernelProgress {
    /// Whether the recorded winner is still an admissible tile for `class`.
    fn applies_to(&self, class: &SearchClass) -> bool {
        self.selected == class.initial || class.challengers.contains(&self.selected)
    }

    /// Challengers of `class` that have not yet been decided against `selected`.
    fn undecided(&self, class: &SearchClass) -> Vec<MatmulTile> {
        class
            .challengers
            .iter()
            .copied()
            .filter(|tile| *tile != self.selected && !self.decided.contains(tile))
            .collect()
    }

    /// Whether `tile` lost to the recorded winner.
    fn beat(&self, tile: &MatmulTile) -> bool {
        *tile != self.selected && self.decided.contains(tile)
    }

    /// Every challenger of `class` is already decided under an admissible winner.
    fn is_complete(&self, class: &SearchClass) -> bool {
        self.applies_to(class)
            && class
                .challengers
                .iter()
                .all(|tile| *tile == self.selected || self.decided.contains(tile))
    }
}

fn record_decided(decided: &mut Vec<MatmulTile>, tile: MatmulTile) {
    if !decided.contains(&tile) {
        decided.push(tile);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct MemoKey(
    u32,
    bool,
    TuneClass,
    MatmulTile,
    #[serde(default = "one_copy")] u32,
);

fn one_copy() -> u32 {
    1
}

fn memo_key(plan: &crate::compile::ExecutionPlan, class: &SearchClass) -> MemoKey {
    MemoKey(
        plan.knobs.matmul_k_stage,
        plan.knobs.matmul_interleave_columns,
        class.key.clone(),
        class.initial,
        class.input_b_copies,
    )
}

/// Every challenger of `class` already has a recorded decision.
fn decided(
    memo: Option<&KernelMemo>,
    plan: &crate::compile::ExecutionPlan,
    class: &SearchClass,
) -> bool {
    let Some(memo) = memo else {
        return false;
    };
    let key = memo_key(plan, class);
    let own = memo.find_progress(&key, class);
    if own.is_some_and(|progress| progress.is_complete(class)) {
        return true;
    }
    // As in `tune_with_memo`: a fused class does not measure what its plain
    // product's winner beat, so a partial record of its own can be enough.
    let Some(plain) = memo.plain_progress(&key, class) else {
        return false;
    };
    let skips = |tile: &MatmulTile| memo.plain_skips(&key, plain, tile);
    match own {
        Some(progress) => progress.undecided(class).iter().all(skips),
        None => class.challengers.iter().all(skips),
    }
}

/// Predicted milliseconds of all of `class`'s dispatches with their initial tile.
fn class_ms(profile: &MachineProfile, class: &SearchClass, correction: f64) -> Option<f64> {
    class
        .key
        .predict_ms(profile, class.initial, correction)
        .map(|ms| ms * class.members.len() as f64)
}

/// Predicted milliseconds of one plan execution: class members from their
/// class prediction, other dispatches from their own shape and bindings.
fn predicted_plan_ms(
    plan: &crate::compile::ExecutionPlan,
    classes: &[SearchClass],
    profile: &MachineProfile,
) -> Option<f64> {
    let mut member_ms = vec![None; plan.dispatches.len()];
    for class in classes {
        let ms = class.key.predict_ms(profile, class.initial, 1.0)?;
        for &member in &class.members {
            member_ms[member] = Some(ms);
        }
    }
    plan.dispatches
        .iter()
        .zip(member_ms)
        .map(|(dispatch, ms)| {
            ms.or_else(|| {
                let mut seen_reads = std::collections::HashSet::new();
                let read_bytes: usize = dispatch
                    .read_buffers()
                    .filter(|buffer| seen_reads.insert(*buffer))
                    .filter_map(|buffer| plan.buffers.get(buffer.0 as usize))
                    .sum();
                let mut seen_writes = std::collections::HashSet::new();
                let write_bytes: usize = dispatch
                    .write_buffers()
                    .filter(|buffer| seen_writes.insert(*buffer))
                    .filter_map(|buffer| plan.buffers.get(buffer.0 as usize))
                    .sum();
                let bytes = read_bytes + write_bytes;
                let flops = dispatch.mnk().map_or(0.0, |(m, n, k)| {
                    2.0 * f64::from(m) * f64::from(n) * f64::from(k)
                });
                let workgroups = dispatch
                    .workgroups
                    .iter()
                    .map(|&count| u64::from(count))
                    .product();
                profile.predict_ms(flops, bytes as f64, workgroups, None)
            })
        })
        .sum()
}

struct PhaseTimer<'a> {
    start: Instant,
    elapsed: &'a mut Option<Duration>,
}

impl<'a> PhaseTimer<'a> {
    fn new(elapsed: &'a mut Option<Duration>) -> Self {
        Self {
            start: Instant::now(),
            elapsed,
        }
    }
}

impl Drop for PhaseTimer<'_> {
    fn drop(&mut self) {
        *self.elapsed.get_or_insert(Duration::ZERO) += self.start.elapsed();
    }
}

impl Pipelines {
    pub(super) fn ensure_tune_tile(
        &mut self,
        gpu: &std::sync::Arc<Gpu>,
        dispatch: &Dispatch,
        tile: MatmulTile,
    ) -> Result<(), String> {
        let mut selected = dispatch.clone();
        tile.configure(&mut selected);
        self.prepare(gpu, &selected, tile.coop_config().as_ref())
    }

    fn discard_unused_convolutions(&mut self, plan: &crate::compile::ExecutionPlan, gpu: &Gpu) {
        let capabilities = gpu.capabilities();
        let used: std::collections::HashSet<_> = plan
            .dispatches
            .iter()
            .map(|d| Self::key(d, &capabilities))
            .collect();
        self.map.retain(|key, _| {
            let convolution = key.entry().is_some_and(|entry| {
                matches!(
                    entry,
                    ShaderEntry::Conv2dGemm
                        | ShaderEntry::Conv2dGemmSmall
                        | ShaderEntry::Conv2dGemm16
                        | ShaderEntry::Conv2dGradInputGemm
                        | ShaderEntry::Conv2dGradInputGemmSmall
                        | ShaderEntry::Conv2dGradInputGemm16
                        | ShaderEntry::Conv2dGradWeightGemm
                        | ShaderEntry::Conv2dGradWeightGemmSmall
                        | ShaderEntry::Conv2dGradWeightGemm16
                )
            });
            !convolution || used.contains(key)
        });
    }
}

#[cfg(test)]
pub(super) fn tile_module(
    dispatch: &Dispatch,
    tile: MatmulTile,
    knobs: crate::codegen::MatmulKnobs,
    caps: &bg::Capabilities,
) -> crate::codegen::ShaderModule {
    let mut selected = dispatch.clone();
    tile.configure(&mut selected);
    let target = crate::kernels::matmul::CodeTarget {
        capabilities: caps,
        knobs,
        cooperative: tile.coop_config(),
    };
    if let Some(code) = crate::kernels::matmul::Code::from_dispatch(&selected, caps) {
        return crate::kernels::matmul::module(&code, &target)
            .expect("legal dense product tile")
            .0;
    }
    if let Some(code) = crate::kernels::gemv::Code::from_dispatch(&selected) {
        return crate::kernels::gemv::module(&code, knobs.integer_dot)
            .expect("legal GEMV tile")
            .0;
    }
    if let Some(code) = crate::kernels::conv::Code::from_dispatch(&selected) {
        return crate::kernels::conv::module(&code, &target)
            .expect("legal convolution tile")
            .0;
    }
    if let Some(code) = crate::kernels::winograd::Code::from_dispatch(&selected) {
        return crate::kernels::winograd::module(&code, &target)
            .expect("legal winograd tile")
            .0;
    }
    if let MatmulTile::Register(tile) = tile {
        let (m, n, k) = selected.mnk().expect("batch register product dimensions");
        return crate::codegen::generate_register_matmul(
            [m, n, k],
            tile,
            crate::kernels::matmul::Layout::Plain,
            crate::codegen::ProductBindings::Matmul,
            selected.matmul_prologue.as_ref(),
            selected.matmul_epilogue.as_ref(),
        );
    }
    unreachable!(
        "unexpected tuning candidate {tile:?} for {:?}",
        selected.shader
    )
}

pub(super) fn tile_variant(
    dispatch: &Dispatch,
    tile: MatmulTile,
    caps: &bg::Capabilities,
) -> Variant {
    let mut selected = dispatch.clone();
    tile.configure(&mut selected);
    Pipelines::key(&selected, caps)
}

struct SearchClass {
    key: TuneClass,
    initial: MatmulTile,
    members: Vec<usize>,
    /// The SumRows of each split member, in member order.
    reductions: Vec<usize>,
    challengers: Vec<MatmulTile>,
    /// Distinct weight addresses in a private timed sample (including B itself).
    input_b_copies: u32,
}

impl SearchClass {
    /// Install `tile` on every member, with each split member's SumRows
    /// adding exactly the partitions the tile writes.
    fn install(&self, dispatches: &mut [Dispatch], tile: MatmulTile) {
        for &index in &self.members {
            tile.apply(&mut dispatches[index], &self.key);
        }
        if let Some(splits) = tile.partitions() {
            for &index in &self.reductions {
                dispatches[index].params[0] = splits;
            }
        }
    }
}

/// Keep the classes tuning can visit: in scope, with at least one challenger
/// that fits the device's shared memory. A class with nothing to compare can
/// only keep its incumbent, which is also all a memoized decision for it can
/// hold, so it must not take a class-limit slot or report pending work, as an
/// unsplit typed product would. Returns the dispatches left out.
fn retain_tunable_classes(
    classes: &mut Vec<SearchClass>,
    scope: &crate::tune::TuneScope,
    capabilities: &bg::Capabilities,
) -> usize {
    let shared_limit = capabilities.max_compute_shared_memory_size;
    for class in classes.iter_mut() {
        class.challengers.retain(|tile| match *tile {
            MatmulTile::Scalar(shape) => shared_limit == 0 || shape.shared_bytes() <= shared_limit,
            MatmulTile::CooperativeTiled { shape, .. } => {
                shared_limit == 0 || shape.shared_bytes() <= shared_limit
            }
            MatmulTile::CooperativeWorkgroup { shape, .. } => {
                class.key.effective_matrix_types().is_some_and(|types| {
                    shape.supports_layout(
                        capabilities,
                        types,
                        Some(class.key.shader.shader_group()),
                        class.key.m,
                        class.key.n,
                        class.key.k,
                    )
                })
            }
            _ => true,
        });
    }
    let mut left_out = 0;
    classes.retain(|class| {
        let tunable = !class.challengers.is_empty() && scope.includes(&class.key);
        if !tunable {
            left_out += class.members.len();
        }
        tunable
    });
    left_out
}

struct SelectionSwap {
    index: usize,
    class: TuneClass,
    left: MatmulTile,
    right: MatmulTile,
}

fn selection_swaps(
    left: &[Dispatch],
    right: &[Dispatch],
    left_classes: &[SearchClass],
    right_classes: &[SearchClass],
) -> Result<Vec<SelectionSwap>, TuneError> {
    if left.len() != right.len() {
        return Err(TuneError("tuning swap requires matching dispatch layouts"));
    }
    let by_index = |classes: &[SearchClass]| {
        let mut indices = vec![None; left.len()];
        for (class_index, class) in classes.iter().enumerate() {
            for &index in &class.members {
                indices[index] = Some(class_index);
            }
        }
        indices
    };
    let left_indices = by_index(left_classes);
    let right_indices = by_index(right_classes);
    let mut swaps = Vec::new();
    for (index, (a, b)) in left.iter().zip(right).enumerate() {
        if a == b {
            continue;
        }
        let (Some(ai), Some(bi)) = (left_indices[index], right_indices[index]) else {
            return Err(TuneError(
                "tuning swap only permits eligible kernel changes",
            ));
        };
        let (ac, bc) = (&left_classes[ai], &right_classes[bi]);
        if ac.key != bc.key || !ac.initial.fits(&bc.key) || !bc.initial.fits(&ac.key) {
            return Err(TuneError("tuning swap requires identical legal classes"));
        }
        let (mut normalized_a, mut normalized_b) = (a.clone(), b.clone());
        ac.initial.apply(&mut normalized_a, &ac.key);
        ac.initial.apply(&mut normalized_b, &bc.key);
        if normalized_a != normalized_b {
            return Err(TuneError(
                "tuning swap cannot change bindings, fusion or provenance",
            ));
        }
        swaps.push(SelectionSwap {
            index,
            class: ac.key.clone(),
            left: ac.initial,
            right: bc.initial,
        });
    }
    Ok(swaps)
}

/// Enumerate a tunable dispatch's storage bindings in canonical order, with
/// `output_buffer` strictly last. Base inputs (`input_buffers` + optional
/// `gemv_rmsnorm.weight`) are preserved without deduplication so aliasing
/// between primary operands is still rejected; extra modifier bindings
/// deduplicate against earlier inputs (e.g. shared `kv_pos` between RoPE and
/// `CacheWriteRow`, or a residual epilogue reading `A`). Returns `None` if an
/// input aliases `output_buffer`.
fn dispatch_tune_bindings(dispatch: &Dispatch) -> Option<Vec<BufferRef>> {
    let mut bindings = Vec::new();
    for &b in &dispatch.input_buffers {
        if b == dispatch.output_buffer {
            return None;
        }
        bindings.push(b);
    }
    if let Some(ref rn) = dispatch.gemv_rmsnorm {
        if rn.weight == dispatch.output_buffer {
            return None;
        }
        bindings.push(rn.weight);
    }
    let mut push_extra = |buf: BufferRef| -> bool {
        if buf == dispatch.output_buffer {
            return false;
        }
        if !bindings.contains(&buf) {
            bindings.push(buf);
        }
        true
    };
    if let Some(ref pro) = dispatch.matmul_prologue {
        if let Some(idx) = pro.gather_indices_buf()
            && !push_extra(idx)
        {
            return None;
        }
        for inp in &pro.inputs {
            if !push_extra(inp.buf) {
                return None;
            }
        }
    }
    if let Some(ref epi) = dispatch.matmul_epilogue {
        for inp in &epi.inputs {
            if !push_extra(inp.buf) {
                return None;
            }
        }
        if let Some(pos) = epi.neighbour_pos_buf()
            && !push_extra(pos)
        {
            return None;
        }
        if let Some(pos) = epi.scatter_pos_buf()
            && !push_extra(pos)
        {
            return None;
        }
    }
    bindings.push(dispatch.output_buffer);
    Some(bindings)
}

/// Rewire `dispatch` onto synthetic tuning buffers `0..=output_index`, matching
/// [`dispatch_tune_bindings`], and return every `(binding_index, upper_bound)`
/// pair that carries `u32` gather/position indices.
fn rewire_tune_bindings(dispatch: &mut Dispatch, output_index: usize) -> Vec<(usize, u32)> {
    use crate::compile::IndexBound;

    let original = dispatch_tune_bindings(dispatch).expect("collected class bindings");
    assert_eq!(original.len(), output_index + 1);
    let mut map = HashMap::<BufferRef, BufferRef>::with_capacity(original.len());
    for (i, &buf) in original.iter().enumerate() {
        map.entry(buf).or_insert(BufferRef(i as u32));
    }
    let remap = |b: BufferRef| map[&b];
    for b in &mut dispatch.input_buffers {
        *b = remap(*b);
    }
    if let Some(ref mut norm) = dispatch.gemv_rmsnorm {
        norm.weight = remap(norm.weight);
    }
    let mut u32_bounds = HashMap::<usize, u32>::new();
    let mut record_u32 = |buf: BufferRef, bound: u32| {
        let idx = buf.0 as usize;
        let bound = bound.max(1);
        u32_bounds
            .entry(idx)
            .and_modify(|cur| *cur = (*cur).min(bound))
            .or_insert(bound);
    };
    if let Some(ref mut pro) = dispatch.matmul_prologue {
        if let Some(ref mut gather) = pro.gather {
            let bound = gather.map.indirection.as_ref().map(|ind| match ind.bound {
                IndexBound::Clamp(n) | IndexBound::Guard(n) => n,
            });
            *gather = gather.map_buf(|&b| remap(b));
            if let (Some(buf), Some(bound)) = (gather.map.indirect_buf(), bound) {
                record_u32(*buf, bound);
            }
        }
        for inp in &mut pro.inputs {
            inp.buf = remap(inp.buf);
        }
    }
    if let Some(ref mut epi) = dispatch.matmul_epilogue {
        for inp in &mut epi.inputs {
            inp.buf = remap(inp.buf);
        }
        if let Some(ref mut neighbour) = epi.neighbour {
            *neighbour = neighbour.map_buf(|&b| remap(b));
            if let Some(buf) = neighbour.pos_buf() {
                record_u32(buf, 16);
            }
        }
        if let Some(ref mut scatter) = epi.scatter {
            let bound = scatter.indirection.as_ref().map(|ind| match ind.bound {
                IndexBound::Clamp(n) | IndexBound::Guard(n) => n,
            });
            *scatter = scatter.map_buf(|&b| remap(b));
            if let (Some(buf), Some(bound)) = (scatter.indirect_buf(), bound) {
                record_u32(*buf, bound);
            }
        }
    }
    dispatch.output_buffer = BufferRef(output_index as u32);
    let mut out: Vec<(usize, u32)> = u32_bounds.into_iter().collect();
    out.sort_unstable_by_key(|&(idx, _)| idx);
    out
}

fn collect_classes(
    plan: &crate::compile::ExecutionPlan,
    alias: &crate::memplan::AliasPlan,
    coop_config: Option<&crate::codegen::CoopConfig>,
    capabilities: &bg::Capabilities,
) -> (Vec<SearchClass>, usize) {
    let mut classes: Vec<SearchClass> = Vec::new();
    let mut indices = HashMap::new();
    let mut excluded = 0;
    for (index, dispatch) in plan.dispatches.iter().enumerate() {
        let Some(mut key) = TuneClass::from_dispatch(dispatch, coop_config) else {
            excluded += 1;
            continue;
        };
        let Some(binding_refs) = dispatch_tune_bindings(dispatch) else {
            excluded += 1;
            continue;
        };
        let bindings: Vec<_> = binding_refs.iter().collect();
        let physical: Vec<_> = bindings.iter().map(|b| alias.map[b.0 as usize]).collect();
        // Do not transfer isolated timings to overlapping bindings, even if
        // readonly input aliasing is legal. It changes the cache working set.
        if bindings.iter().enumerate().any(|(i, a)| {
            bindings[..i]
                .iter()
                .any(|b| alias.overlap(&plan.buffers, a.0 as usize, b.0 as usize))
        }) {
            excluded += 1;
            continue;
        }
        key.extra_device_local.clear();
        for (i, &p) in physical.iter().enumerate() {
            let is_local = alias.device_local[p];
            if i + 1 == physical.len() {
                key.device_local[3] = is_local;
            } else if i < 3 {
                key.device_local[i] = is_local;
            } else {
                key.extra_device_local.push(is_local);
            }
        }
        key.binding_bytes = bindings
            .iter()
            .map(|b| plan.buffers[b.0 as usize])
            .collect();
        let initial = MatmulTile::selected(dispatch, coop_config).expect("checked class geometry");
        let equivalent = if key.conv2d.is_none() && !key.weight_format.is_quantized() {
            match initial {
                MatmulTile::Tile32 | MatmulTile::Tile64 => {
                    Some(MatmulTile::Scalar(crate::codegen::ScalarMatmulShape {
                        tile_size: if initial == MatmulTile::Tile32 {
                            32
                        } else {
                            64
                        },
                        tile_n: 0,
                        k_stage: plan.knobs.matmul_k_stage,
                        interleave_columns: plan.knobs.matmul_interleave_columns,
                        unroll_k: false,
                        vector_fragments: false,
                    }))
                }
                _ => None,
            }
        } else {
            None
        };
        if !initial.fits(&key) {
            excluded += 1;
            continue;
        }
        // A split product is tunable together with the SumRows of its partials.
        let reduction = match initial.partitions() {
            Some(splits) if key.split_k => {
                let Some(reduction) = plan.dispatches.iter().position(|d| {
                    d.shader == ShaderEntry::SumRows
                        && d.input_buffers == [dispatch.output_buffer]
                        && d.params.first() == Some(&splits)
                        && d.params.get(1).copied() == key.m.checked_mul(key.n)
                }) else {
                    excluded += 1;
                    continue;
                };
                Some(reduction)
            }
            _ => None,
        };
        let native_shapes = key.effective_matrix_types().map_or(&[][..], |types| {
            super::cooperative_shapes(&capabilities.cooperative_matrix, types.multiply)
        });
        let challengers = key
            .challengers_for_device(
                initial,
                coop_config,
                native_shapes,
                capabilities.subgroup_size,
            )
            .into_iter()
            .filter(|candidate| Some(*candidate) != equivalent)
            .collect();
        let next_index = classes.len();
        let class_index = *indices.entry((key.clone(), initial)).or_insert(next_index);
        if class_index == next_index {
            classes.push(SearchClass {
                key,
                initial,
                members: Vec::new(),
                reductions: Vec::new(),
                challengers,
                input_b_copies: 1,
            });
        }
        classes[class_index].members.push(index);
        classes[class_index].reductions.extend(reduction);
    }
    // A structural prior, not a predicted runtime: favor repeated, large
    // contractions. Stable ties keep the source dispatch order deterministic.
    classes.sort_by_key(|c| {
        std::cmp::Reverse(
            c.members.len() as u128
                * c.key.m as u128
                * c.key.n as u128
                * c.key.k as u128
                * c.key.batch_dispatches() as u128,
        )
    });
    (classes, excluded)
}

impl Session {
    /// Exchange eligible kernel choices without exchanging tensor state.
    ///
    /// This supports controlled crossover experiments, not automatic confirmation,
    /// arbitrary report application, or persistent/cross-device winner reuse.
    /// Sessions must share the exact GPU context, cooperative policy after smoke
    /// tests, allocation layout, generator knobs and scheduling groups. Dispatches
    /// may differ only in complete legal tile selection. Callers remain
    /// responsible for matching inputs, weights, optimizer settings and training age.
    ///
    /// Preflights the entire swap, prepares missing pipelines, then waits for both
    /// sessions before installing choices. No step, upload, readback or optimizer
    /// update occurs. On error choices and tensors remain unchanged; successfully
    /// prepared pipelines can remain cached. Preparation and waits belong outside
    /// whole-step timers. Returns the changed dispatch count per session.
    pub fn swap_tuning_with(&mut self, other: &mut Self) -> Result<usize, TuneError> {
        if !std::sync::Arc::ptr_eq(&self.gpu, &other.gpu)
            || self.coop_config != other.coop_config
            || self.plan.buffers != other.plan.buffers
            || self.plan.knobs != other.plan.knobs
            || self.alias.map != other.alias.map
            || self.alias.offsets != other.alias.offsets
            || self.alias.sizes != other.alias.sizes
            || self.alias.device_local != other.alias.device_local
            || self.groups != other.groups
        {
            return Err(TuneError(
                "tuning swap requires compatible sessions on one context",
            ));
        }
        let left_classes = collect_classes(
            &self.plan,
            &self.alias,
            self.coop_config.as_ref(),
            &self.gpu.capabilities(),
        )
        .0;
        let right_classes = collect_classes(
            &other.plan,
            &other.alias,
            other.coop_config.as_ref(),
            &other.gpu.capabilities(),
        )
        .0;
        let swaps = selection_swaps(
            &self.plan.dispatches,
            &other.plan.dispatches,
            &left_classes,
            &right_classes,
        )?;
        for swap in &swaps {
            for (session, tile) in [(&mut *self, swap.right), (&mut *other, swap.left)] {
                if let Err(error) = session.pipelines.ensure_tune_tile(
                    &session.gpu,
                    &session.plan.dispatches[swap.index],
                    tile,
                ) {
                    log::warn!("tuning swap pipeline preparation: {error}");
                    return Err(TuneError(
                        "tuning swap pipeline preparation failed; see log",
                    ));
                }
            }
        }
        self.wait();
        other.wait();
        for swap in &swaps {
            swap.right
                .apply(&mut self.plan.dispatches[swap.index], &swap.class);
            swap.left
                .apply(&mut other.plan.dispatches[swap.index], &swap.class);
        }
        self.pipelines.select(&self.plan.dispatches, &self.gpu);
        other.pipelines.select(&other.plan.dispatches, &other.gpu);
        Ok(swaps.len())
    }

    /// Bounded kernel search with default options; logs skips and returns
    /// matrix/convolution evidence for compatibility. Use [`Self::tune_with`]
    /// for budgets and the complete report, including attention choices.
    ///
    /// Unlike the former family-wide tuner, this never calls `step()` and
    /// never reads or writes live tensor, optimizer, accumulator, or KV state.
    /// It is opt-in GPU work; do not call it while another workload is timing.
    pub fn tune(&mut self) -> Vec<TuneOutcome> {
        self.tune_with(TuneOptions::default())
            .expect("default tuning options are valid")
            .outcomes
    }

    /// Search scalar and cooperative matrix tiles, typed K partitions, scalar
    /// convolution and GEMV shapes, and cached-attention split counts.
    /// Candidates keep the incumbent's storage and multiplication precision;
    /// overlapping bindings and unsupported prologues, epilogues or packs are
    /// excluded. Split products are tuned together with their SumRows.
    ///
    /// Each class runs in private scratch with matching memory placement, so
    /// no live tensor, optimizer or KV state is read or written. Candidates
    /// must agree with the incumbent, and unpacked matrices with sampled f64
    /// reference dots, on two deterministic input patterns. Sequential tuning
    /// qualifies every pair before timing it against the latest winner; races
    /// time all candidates against the original incumbent in shared rounds
    /// and qualify only finalists.
    ///
    /// The winners are isolated-kernel choices held by this session, not the
    /// plan cache, and not an end-to-end speed claim: use
    /// [`crate::train::build_measured`] for whole-program qualification and
    /// paired timing. `max_time` is a soft deadline; an incomplete comparison
    /// always retains its incumbent.
    pub fn tune_with(&mut self, options: TuneOptions) -> Result<TuneReport, TuneError> {
        self.tune_with_memo(options, None)
    }

    /// Eligible classes in search order, and the dispatches outside them.
    fn tune_classes(&self, options: &TuneOptions) -> (Vec<SearchClass>, usize) {
        let capabilities = self.gpu.capabilities();
        let (mut classes, excluded_dispatches) = collect_classes(
            &self.plan,
            &self.alias,
            self.coop_config.as_ref(),
            &capabilities,
        );
        let left_out = retain_tunable_classes(&mut classes, &options.scope, &capabilities);
        if options.strategy == TuneStrategy::Race {
            for class in &mut classes {
                if !matches!(class.initial, MatmulTile::Gemv(_))
                    || class.key.weight_format.is_quantized()
                {
                    continue;
                }
                // Count physical weight regions, so aliases and repeated uses of
                // one parameter do not pretend to be distinct model weights.
                let weights: std::collections::HashSet<_> = class
                    .members
                    .iter()
                    .map(|&index| {
                        let logical = self.plan.dispatches[index].input_buffers[1].0 as usize;
                        (
                            std::sync::Arc::as_ptr(&self.physical_buffers[self.alias.map[logical]]),
                            self.alias.offsets[logical],
                        )
                    })
                    .collect();
                class.input_b_copies = race::weight_copies(class, options, weights.len());
            }
        }
        (classes, excluded_dispatches + left_out)
    }

    /// Whether tuning can probe or reuse any eligible kernel choices.
    pub(crate) fn has_tunable_kernels(&self, options: &TuneOptions) -> bool {
        // Every retained class has a challenger.
        !options.max_time.is_zero()
            && options.max_classes != 0
            && !self.tune_classes(options).0.is_empty()
    }

    /// Whether [`Self::tune_with_memo`] under `options` would measure a
    /// challenger that `memo` has not already decided. Memoized classes only
    /// install their recorded winners, which is cheap next to probing, and
    /// take no class slot. With a machine profile, undecided classes that
    /// together are predicted below [`NEGLIGIBLE_PLAN_SHARE`] of the plan are
    /// not worth probing either.
    pub(crate) fn kernel_probes_pending(
        &self,
        options: &TuneOptions,
        memo: Option<&KernelMemo>,
    ) -> bool {
        let (classes, _) = self.tune_classes(options);
        let undecided: Vec<&SearchClass> = classes
            .iter()
            .filter(|class| !decided(memo, &self.plan, class))
            .collect();
        if undecided.is_empty() || options.max_classes == 0 || options.max_time.is_zero() {
            return false;
        }
        let Some(profile) = self.search_profile(options) else {
            return true;
        };
        let Some(plan_ms) = predicted_plan_ms(&self.plan, &classes, &profile) else {
            return true;
        };
        let left: f64 = undecided
            .iter()
            .filter_map(|class| class_ms(&profile, class, 1.0))
            .sum();
        left >= NEGLIGIBLE_PLAN_SHARE * plan_ms
    }

    /// Read-only lookup. In particular, kernel_probes_pending must not calibrate
    /// before build_measured has reserved its remaining comparison budget.
    fn search_profile(&self, options: &TuneOptions) -> Option<MachineProfile> {
        match options.calibration {
            TuneCalibration::Off => None,
            TuneCalibration::Profile(ref profile) => Some(profile.clone()),
            TuneCalibration::Measure => {
                super::calibration::cached_profile(&self.gpu, self.gpu_timing)
            }
        }
    }

    pub(crate) fn tune_with_memo(
        &mut self,
        options: TuneOptions,
        mut memo: Option<&mut KernelMemo>,
    ) -> Result<TuneReport, TuneError> {
        options.validate()?;
        let start = Instant::now();
        let capabilities = self.gpu.capabilities();
        if let Some(memo) = memo.as_deref_mut() {
            memo.bind(&self.gpu, &options, self.gpu_timing);
        }
        let (classes, excluded_dispatches) = self.tune_classes(&options);
        let mut report = TuneReport {
            options: options.clone(),
            eligible_classes: classes.len(),
            excluded_dispatches,
            ..Default::default()
        };
        let gpu = std::sync::Arc::clone(&self.gpu);
        // Restore ALL recorded winners before spending probe slots or applying
        // the time-share cutoff. A low-ranked cached class must not be lost just
        // because an earlier undecided class hits a limit.
        let mut pending = Vec::new();
        for (index, class) in classes.iter().enumerate() {
            let mut incumbent = class.initial;
            let mut decided_tiles: Vec<MatmulTile> = Vec::new();
            let mut undecided = class.challengers.clone();
            if let Some(progress) = memo
                    .as_ref()
                    .and_then(|m| m.find_progress(&memo_key(&self.plan, class), class))
                // A pipeline already held by this session needs neither a
                // probe budget nor compilation to restore its recorded tile.
                && (self.pipelines.map.contains_key(&tile_variant(
                    &self.plan.dispatches[class.members[0]],
                    progress.selected,
                    &capabilities,
                )) || (start.elapsed() < options.max_time
                    && self
                        .pipelines
                        .ensure_tune_tile(
                            &gpu,
                            &self.plan.dispatches[class.members[0]],
                            progress.selected,
                        )
                        .is_ok()))
            {
                class.install(&mut self.plan.dispatches, progress.selected);
                report
                    .reused_classes
                    .push((class.key.clone(), progress.selected));
                incumbent = progress.selected;
                decided_tiles = progress.decided.clone();
                undecided = progress.undecided(class);
            }
            // A pointwise epilogue seldom changes which tile suits a product,
            // so a fused class races the plain product's winner and skips the
            // challengers that winner beat. Its own record keeps only what it
            // measured, and `decided` reads the two records the same way, so a
            // later program does not qualify for probes it will not run.
            // Whisper-tiny training on Arc B570 fuses the bias that
            // inference fused with GELU: racing four such classes again cost
            // 1.8 s of a 15 s search. The skipped challengers are deferred to
            // a later process with this memo, which races them for the fused
            // class itself.
            if let Some(memo) = memo.as_deref_mut() {
                let key = memo_key(&self.plan, class);
                let mut skipped = Vec::new();
                if let Some(plain) = memo.plain_progress(&key, class) {
                    undecided.retain(|tile| {
                        let skip = memo.plain_skips(&key, plain, tile);
                        if skip {
                            skipped.push(*tile);
                        }
                        !skip
                    });
                }
                memo.defer(&key, &skipped);
            }
            if undecided.is_empty() {
                report.visited_classes += 1;
            } else {
                pending.push((index, incumbent, decided_tiles, undecided));
            }
        }
        let mut profile = self.search_profile(&options);
        let budget = (options.max_time / 10)
            .min(Duration::from_millis(250))
            .min(options.max_time.saturating_sub(start.elapsed()));
        if options.calibration == TuneCalibration::Measure
            && !pending.is_empty()
            && options.max_classes != 0
            && options.max_scratch_bytes != 0
            && !budget.is_zero()
        {
            let (measured, elapsed) = super::calibration::machine_profile(
                &gpu,
                self.gpu_timing,
                budget,
                options.max_scratch_bytes,
            );
            profile = Some(measured);
            report.calibration_time = elapsed;
        }
        report.predicted_plan_ms = profile
            .as_ref()
            .and_then(|profile| predicted_plan_ms(&self.plan, &classes, profile));
        report.machine_profile = profile.clone();
        let mut staging = Staging::new(&gpu);
        // Measured over predicted time per kernel family: log-ratio sum and count.
        let mut ratios: HashMap<TileFamily, (f64, u32)> = HashMap::new();
        let predict = |class: &SearchClass, ratios: &HashMap<TileFamily, (f64, u32)>| {
            let correction = ratios
                .get(&class.initial.family())
                .map_or(1.0, |&(sum, count)| (sum / f64::from(count)).exp());
            class_ms(profile.as_ref()?, class, correction)
        };
        let mut probed = 0;
        while !pending.is_empty() {
            if start.elapsed() >= options.max_time {
                report.time_budget_exhausted = true;
                break;
            }
            if probed == options.max_classes {
                report.class_limit_reached = true;
                break;
            }
            // The largest predicted class next; structural order without a profile.
            let position = if profile.is_some() {
                let size = |index: usize| predict(&classes[index], &ratios).unwrap_or(0.0);
                (0..pending.len())
                    .rev()
                    .max_by(|&a, &b| size(pending[a].0).total_cmp(&size(pending[b].0)))
                    .unwrap_or(0)
            } else {
                0
            };
            let (index, mut incumbent, mut decided_tiles, undecided) = pending.remove(position);
            let class = &classes[index];
            let memo_key = memo_key(&self.plan, class);
            if let (Some(plan_ms), Some(profile)) = (report.predicted_plan_ms, profile.as_ref()) {
                // Even removing every undecided class left would hardly change
                // the plan. Shares compare uncorrected predictions on both
                // sides; corrections only reorder classes.
                let left: f64 = std::iter::once(index)
                    .chain(pending.iter().map(|entry| entry.0))
                    .filter_map(|i| class_ms(profile, &classes[i], 1.0))
                    .sum();
                if left < NEGLIGIBLE_PLAN_SHARE * plan_ms {
                    report.share_cutoff = true;
                    break;
                }
            }
            probed += 1;
            report.visited_classes += 1;
            let measured_tile = incumbent;
            let measured_ms = match options.strategy {
                TuneStrategy::Race => {
                    let predicted_ms = profile
                        .as_ref()
                        .and_then(|profile| class.key.predict_ms(profile, incumbent, 1.0));
                    let result = self.race_class(
                        class,
                        incumbent,
                        &undecided,
                        &options,
                        start,
                        &mut staging,
                        profile.as_ref(),
                        predicted_ms,
                    );
                    if result.selected != incumbent {
                        class.install(&mut self.plan.dispatches, result.selected);
                    }
                    log::info!(
                        "tune: {:?} {}x{}x{} ({} dispatches): race of {} over {} rounds, {:?} -> {:?}, incumbent {:?} ms, {:.3}s",
                        class.key.shader,
                        class.key.m,
                        class.key.n,
                        class.key.k,
                        class.members.len(),
                        result.race.candidates,
                        result.race.rounds,
                        incumbent,
                        result.selected,
                        result.race.incumbent_ms,
                        result.race.elapsed.as_secs_f64(),
                    );
                    if result.race.complete
                        && let Some(ref mut memo) = memo
                    {
                        // Every raced challenger is decided, failures included.
                        if result.selected != incumbent && incumbent != class.initial {
                            record_decided(&mut decided_tiles, incumbent);
                        }
                        for &tile in &undecided {
                            record_decided(&mut decided_tiles, tile);
                        }
                        memo.record_progress(
                            memo_key,
                            KernelProgress {
                                selected: result.selected,
                                decided: decided_tiles,
                            },
                        );
                    }
                    let measured = result.race.incumbent_ms;
                    report.outcomes.extend(result.outcomes);
                    report.races.push(result.race);
                    measured
                }
                TuneStrategy::Sequential => {
                    let first_outcome = report.outcomes.len();
                    for &candidate in &undecided {
                        if start.elapsed() >= options.max_time {
                            report.time_budget_exhausted = true;
                            break;
                        }
                        let mut outcome = TuneOutcome::new(
                            class.key.clone(),
                            class.members.len(),
                            incumbent,
                            candidate,
                        );
                        let class_start = Instant::now();
                        self.measure_candidate(class, &options, start, &mut outcome, &mut staging);
                        outcome.elapsed = class_start.elapsed();
                        if outcome.selected != outcome.initial {
                            class.install(&mut self.plan.dispatches, outcome.selected);
                            incumbent = outcome.selected;
                        }
                        log::info!(
                            "tune: {:?} {}x{}x{} ({} dispatches): {:?} vs {:?} -> {:?}, {:?}, medians {:?}/{:?} ms",
                            class.key.shader,
                            class.key.m,
                            class.key.n,
                            class.key.k,
                            class.members.len(),
                            outcome.initial,
                            outcome.candidate,
                            outcome.selected,
                            outcome.decision,
                            outcome.baseline_median_ms,
                            outcome.candidate_median_ms
                        );
                        if let Some(ref failure) = outcome.failure {
                            log::warn!("tune: {failure}");
                        }
                        if outcome.qualified
                            && matches!(
                                outcome.decision,
                                TuneDecision::FasterCandidate | TuneDecision::KeepBaseline
                            )
                        {
                            record_decided(&mut decided_tiles, candidate);
                            if let Some(ref mut memo) = memo {
                                memo.record_progress(
                                    memo_key.clone(),
                                    KernelProgress {
                                        selected: incumbent,
                                        decided: decided_tiles.clone(),
                                    },
                                );
                            }
                        }
                        report.outcomes.push(outcome);
                    }
                    report.outcomes[first_outcome..]
                        .first()
                        .and_then(|outcome| outcome.baseline_median_ms)
                }
            };
            // Correct this family's predictions for the classes not yet visited.
            if let (Some(measured), Some(predicted)) = (
                measured_ms,
                profile
                    .as_ref()
                    .and_then(|profile| class.key.predict_ms(profile, measured_tile, 1.0)),
            ) && measured > 0.0
                && predicted > 0.0
            {
                let entry = ratios.entry(measured_tile.family()).or_insert((0.0, 0));
                entry.0 += (measured / predicted).ln();
                entry.1 += 1;
            }
        }
        if staging.retained_bytes() != 0
            || staging.baseline.is_some()
            || report
                .outcomes
                .iter()
                .any(|o| o.class.conv2d.is_some() && !o.compile_time.is_zero())
            || report.races.iter().any(|race| race.class.conv2d.is_some())
        {
            let _timer = PhaseTimer::new(&mut report.final_cleanup);
            staging.clear();
            self.wait();
            self.pipelines
                .discard_unused_convolutions(&self.plan, &self.gpu);
        }
        self.pipelines.select(&self.plan.dispatches, &self.gpu);
        report.scratch = Some(staging.stats);
        report.elapsed = start.elapsed();
        report.time_budget_exhausted |= report.elapsed >= options.max_time;
        log::info!(
            "tune: {}/{} classes visited, {} comparisons; {} dispatches excluded; {:.3}s; class limit={}, time limit={}, share cutoff={}",
            report.visited_classes,
            report.eligible_classes,
            report.outcomes.len(),
            report.excluded_dispatches,
            report.elapsed.as_secs_f64(),
            report.class_limit_reached,
            report.time_budget_exhausted,
            report.share_cutoff,
        );
        Ok(report)
    }

    fn measure_candidate(
        &mut self,
        class: &SearchClass,
        options: &TuneOptions,
        start: Instant,
        outcome: &mut TuneOutcome,
        staging: &mut Staging<'_>,
    ) {
        let capabilities = self.gpu.capabilities();
        let phases = outcome
            .phase_times
            .as_mut()
            .expect("new outcome has phase timers");
        let preparation = PhaseTimer::new(&mut phases.preparation);
        phases.preparation_breakdown = Some(Default::default());
        let prep = phases.preparation_breakdown.as_mut().unwrap();
        let checks = PhaseTimer::new(&mut prep.checks);
        let PreparedComparison {
            logical_sizes,
            sizes,
            output_index,
            device_local,
            u32_bindings,
            sequences: variants,
        } = prepare_comparison(
            class,
            &self.plan.dispatches[class.members[0]],
            &[outcome.initial, outcome.candidate],
        );
        let Some(bytes) = limited_scratch_bytes(&sizes, 0, options.max_scratch_bytes) else {
            outcome.decision = TuneDecision::ScratchLimit;
            return;
        };
        drop(checks);
        {
            let _timer = PhaseTimer::new(&mut prep.staging);
            staging.discard_unmatched(*sizes.iter().max().unwrap());
            staging.discard_input_b(&class.key, sizes[1]);
        }
        let checks = PhaseTimer::new(&mut prep.checks);
        if staging.exceeds_device_memory(bytes) {
            outcome.decision = TuneDecision::DeviceMemoryBudget;
            return;
        }
        drop(checks);
        for tile in [outcome.initial, outcome.candidate] {
            if start.elapsed() >= options.max_time {
                outcome.decision = TuneDecision::TimeBudget;
                return;
            }
            let compiled = {
                let _timer = PhaseTimer::new(&mut prep.pipelines);
                self.pipelines
                    .ensure_tune_tile(&self.gpu, &variants[0][0], tile)
            };
            outcome.compile_time = prep.pipelines.unwrap();
            if let Err(error) = compiled {
                outcome.decision = TuneDecision::ShaderRejected;
                outcome.failure = Some(format!("{tile:?}: {error}"));
                return;
            }
        }
        // Split sequences carry a pipeline no tile names: the SumRows.
        for dispatch in variants.iter().flat_map(|sequence| &sequence[1..]) {
            if start.elapsed() >= options.max_time {
                outcome.decision = TuneDecision::TimeBudget;
                return;
            }
            let compiled = {
                let _timer = PhaseTimer::new(&mut prep.pipelines);
                self.pipelines.prepare(&self.gpu, dispatch, None)
            };
            outcome.compile_time = prep.pipelines.unwrap();
            if let Err(error) = compiled {
                outcome.decision = TuneDecision::ShaderRejected;
                outcome.failure = Some(error);
                return;
            }
        }
        if start.elapsed() >= options.max_time {
            outcome.decision = TuneDecision::TimeBudget;
            return;
        }
        let cached_baseline = staging.baseline.take().filter(|baseline| {
            baseline.class == class.key
                && baseline.tile == outcome.initial
                && baseline.binding_bytes == sizes
        });
        let baseline_reused = cached_baseline.is_some();
        let mut baseline_outputs = cached_baseline
            .map(|baseline| baseline.outputs)
            .unwrap_or_default();
        let mut candidate_outputs: [Vec<f32>; 2] = Default::default();
        let mut scratch = Scratch::new(
            &device_local,
            &sizes,
            (&class.key, output_index),
            bytes,
            staging,
            prep,
            &mut phases.cleanup,
        );
        outcome.scratch = Some(TuneScratchUsage {
            binding_bytes: sizes.clone(),
            staging_bytes: scratch.staging.stats.retained_staging_bytes,
            staging_reused: scratch.staging_reused,
            input_b_reused: scratch.input_b_reused,
            baseline_reused,
        });
        let bindings = PhaseTimer::new(&mut prep.bindings);
        let sequences: Vec<Vec<_>> = variants
            .iter()
            .enumerate()
            .map(|(i, sequence)| {
                sequence
                    .iter()
                    .enumerate()
                    .map(|(position, dispatch)| {
                        let key = if position > 0 {
                            Pipelines::key(dispatch, &capabilities)
                        } else {
                            tile_variant(
                                dispatch,
                                [outcome.initial, outcome.candidate][i],
                                &capabilities,
                            )
                        };
                        (&self.pipelines.map[&key].raw, dispatch)
                    })
                    .collect()
            })
            .collect();
        drop(bindings);
        drop(preparation);
        phases.qualification_breakdown = Some(Default::default());
        let details = phases.qualification_breakdown.as_mut().unwrap();
        let qualification = PhaseTimer::new(&mut phases.qualification);
        let mut inputs = Vec::new();
        // Finish on ordinary inputs so warmup can use the qualified buffers.
        for pattern in [1, 0] {
            if start.elapsed() >= options.max_time {
                outcome.decision = TuneDecision::TimeBudget;
                return;
            }
            {
                let _timer = PhaseTimer::new(&mut details.input_preparation);
                class_inputs(
                    &mut inputs,
                    class,
                    &logical_sizes,
                    &sizes,
                    &u32_bindings,
                    pattern as u32,
                );
            }
            for (index, data) in inputs.iter().enumerate() {
                // B is identical across this class, both patterns and warmup.
                if index != 1 || (pattern == 1 && !scratch.input_b_reused) {
                    scratch.upload(index, data, Some(&mut *details));
                }
            }
            scratch.input_b_uploaded = true;
            for variant in 0..2 {
                if variant == 0 && baseline_reused {
                    continue;
                }
                if start.elapsed() >= options.max_time {
                    outcome.decision = TuneDecision::TimeBudget;
                    return;
                }
                scratch.poison_outputs(&sizes, details);
                {
                    let _timer = PhaseTimer::new(&mut details.dispatch);
                    scratch.run(&sequences[variant], 1);
                }
                let output = scratch.read_output(details);
                // The incumbent output has already passed the reference,
                // finiteness and extent checks for this exact input pattern.
                let reference = (variant == 1).then_some(&baseline_outputs[pattern][..]);
                let valid = {
                    let _timer = PhaseTimer::new(&mut details.validation);
                    output_qualifies(&class.key, &inputs, &output, reference, pattern as u32)
                };
                if !valid {
                    outcome.decision = TuneDecision::InvalidOutput;
                    outcome.failure = Some(format!(
                        "variant {variant}, {:?}, input pattern {pattern}: reference or cross-variant mismatch",
                        [outcome.initial, outcome.candidate][variant]
                    ));
                    return;
                }
                if variant == 0 {
                    baseline_outputs[pattern] = output;
                } else {
                    candidate_outputs[pattern] = output;
                }
            }
        }
        outcome.qualified = true;
        drop(qualification);
        let warmup = PhaseTimer::new(&mut phases.warmup);
        drop(inputs);
        let mut warmup_ms = [f64::INFINITY; 2];
        for _ in 0..options.warmup_runs {
            for variant in 0..2 {
                if start.elapsed() >= options.max_time {
                    outcome.decision = TuneDecision::TimeBudget;
                    return;
                }
                let ms = scratch.run(&sequences[variant], 1);
                warmup_ms[variant] = warmup_ms[variant].min(ms);
            }
        }
        drop(warmup);
        let repetitions = options.sample_repetitions(warmup_ms);
        outcome.sample_repetitions = Some(repetitions);
        let sampling = PhaseTimer::new(&mut phases.sampling);
        (outcome.baseline_ms, outcome.candidate_ms) =
            measure_pairs(options.sample_pairs, |alternative| {
                if start.elapsed() >= options.max_time {
                    return None;
                }
                let index = usize::from(alternative);
                let ms = scratch.run(&sequences[index], repetitions);
                // Do not accept a last pair that only finished after the deadline.
                (start.elapsed() < options.max_time).then_some(ms / repetitions as f64)
            });
        drop(sampling);
        drop(scratch);
        decide(outcome, options);
        if matches!(
            outcome.decision,
            TuneDecision::FasterCandidate | TuneDecision::KeepBaseline
        ) {
            staging.baseline = Some(QualifiedBaseline {
                class: class.key.clone(),
                tile: outcome.selected,
                binding_bytes: sizes,
                outputs: if outcome.selected == outcome.candidate {
                    candidate_outputs
                } else {
                    baseline_outputs
                },
            });
        }
    }
}

struct PreparedComparison {
    logical_sizes: Vec<usize>,
    sizes: Vec<usize>,
    output_index: usize,
    /// Scratch placement per binding; split partials are device-local.
    device_local: Vec<bool>,
    /// Synthetic input binding indices that carry `u32` gather/position indices
    /// along with their exclusive upper bound.
    u32_bindings: Vec<(usize, u32)>,
    sequences: Vec<Vec<Dispatch>>,
}

/// Private bindings cover the largest tile, including split-product reductions.
/// Halfword extents stay logical in the class; private transfers are padded
/// to whole words.
fn prepare_comparison(
    class: &SearchClass,
    template: &Dispatch,
    tiles: &[MatmulTile],
) -> PreparedComparison {
    let logical_sizes = class
        .key
        .buffer_sizes()
        .expect("class collection checked extents");
    let mut sizes: Vec<usize> = Vec::new();
    for &tile in tiles {
        let tile_sizes = tile.buffer_sizes(&class.key).expect("legal candidate");
        sizes.resize(tile_sizes.len(), 0);
        for (size, tile_size) in sizes.iter_mut().zip(tile_sizes) {
            *size = (*size).max(tile_size.next_multiple_of(4));
        }
    }
    let output_index = sizes.len() - 1;
    let mut template = template.clone();
    let u32_bindings = rewire_tune_bindings(&mut template, output_index);
    let mut sequences: Vec<Vec<Dispatch>> = tiles
        .iter()
        .map(|&tile| {
            let mut dispatch = template.clone();
            tile.apply(&mut dispatch, &class.key);
            vec![dispatch]
        })
        .collect();
    if class.key.split_k {
        // Every candidate writes partitions into a partial buffer of the
        // live size, and a SumRows adds them into the output.
        let partial = BufferRef(sizes.len() as u32);
        let columns = class.key.m * class.key.n;
        sizes[output_index] = logical_sizes[output_index].next_multiple_of(4);
        sizes.push(class.key.binding_bytes[output_index]);
        for (sequence, tile) in sequences.iter_mut().zip(tiles) {
            let splits = tile
                .partitions()
                .expect("split products only take partitioned candidates");
            let sum =
                sequence[0].partial_sum(partial, sequence[0].output_buffer, columns, splits, true);
            sequence[0].output_buffer = partial;
            sequence.push(sum);
        }
    }
    let device_local = (0..sizes.len())
        .map(|i| i > output_index || class.key.binding_device_local(i, output_index))
        .collect();
    PreparedComparison {
        logical_sizes,
        sizes,
        output_index,
        device_local,
        u32_bindings,
        sequences,
    }
}

/// Set `inputs` to the deterministic inputs for one pattern, in the class's
/// storage types. Unpacked inputs left by another pattern are rewritten in
/// place, since B does not depend on the pattern.
fn class_inputs(
    inputs: &mut Vec<Vec<f32>>,
    class: &SearchClass,
    logical_sizes: &[usize],
    sizes: &[usize],
    u32_bindings: &[(usize, u32)],
    pattern: u32,
) {
    if let Some(types) = class.key.effective_matrix_types() {
        *inputs = typed_inputs(&class.key, types, pattern, sizes);
    } else if inputs.is_empty() {
        *inputs = prepared_inputs(logical_sizes, sizes, pattern, class.key.weight_format);
    } else {
        update_input_pattern(inputs, logical_sizes, pattern);
    }
    for &(operand, bound) in u32_bindings {
        if let Some(words) = inputs.get_mut(operand) {
            let bound = bound.max(1);
            for (i, slot) in words.iter_mut().enumerate() {
                let idx = (i as u32).wrapping_add(pattern) % bound;
                *slot = f32::from_bits(idx);
            }
        }
    }
}

/// Whether `output` qualifies on input `pattern`: it reproduces the qualified
/// `reference` bit for bit, or it passes the reference checks and agrees with
/// any `reference` within the class's bound.
fn output_qualifies(
    class: &TuneClass,
    inputs: &[Vec<f32>],
    output: &[f32],
    reference: Option<&[f32]>,
    pattern: u32,
) -> bool {
    let scale = if pattern == 0 {
        1.0
    } else {
        small_pattern_scale(class)
    };
    let identical = reference.is_some_and(|reference| {
        bytemuck::cast_slice::<f32, u8>(reference) == bytemuck::cast_slice::<f32, u8>(output)
    });
    let agree = if class.split_k {
        reordered_outputs_agree
    } else {
        outputs_agree
    };
    identical
        || (qualify_output(class, inputs, output, scale)
            && reference.is_none_or(|reference| agree(reference, output, scale)))
}

fn weight_reference_dot(class: &TuneClass, inputs: &[Vec<f32>], row: usize, col: usize) -> f64 {
    let s = class.conv2d.expect("weight-gradient reference");
    let [ci, h, w, co, kh, kw, stride, ph, oh, ow, pw] = [
        s.in_channels,
        s.in_h,
        s.in_w,
        s.out_channels,
        s.kernel_h,
        s.kernel_w,
        s.stride,
        s.padding_h,
        s.out_h,
        s.out_w,
        s.padding_w,
    ]
    .map(|v| v as usize);
    let channel = col / (kh * kw);
    let (y, x) = (col / kw % kh, col % kw);
    let mut value = 0.0;
    for k in 0..class.k as usize {
        let (batch, oy, ox) = (k / (oh * ow), k / ow % oh, k % ow);
        let Some(iy) = (oy * stride + y).checked_sub(ph) else {
            continue;
        };
        let Some(ix) = (ox * stride + x).checked_sub(pw) else {
            continue;
        };
        if iy >= h || ix >= w {
            continue;
        }
        let a = ((batch * co + row) * oh + oy) * ow + ox;
        let b = ((batch * ci + channel) * h + iy) * w + ix;
        value += inputs[0][a] as f64 * inputs[1][b] as f64;
    }
    value
}

/// Bindings plus the staging buffer for the largest of them: the bytes that
/// `max_scratch_bytes` limits.
fn buffer_bytes(sizes: &[usize]) -> Option<usize> {
    sizes
        .iter()
        .try_fold(*sizes.iter().max()?, |sum, size| sum.checked_add(*size))
}

/// Buffers plus the shared encoder's allowance, which device headroom bounds.
fn scratch_bytes(sizes: &[usize]) -> Option<usize> {
    buffer_bytes(sizes)?.checked_add(ENCODER_SCRATCH_BYTES)
}

/// Scratch for `sizes` and additional weight buffers if all buffers fit `limit`.
/// Staging already covers the largest binding. Encoder allowances sit outside
/// the limit, so a class whose buffers fit is not rejected for them.
fn limited_scratch_bytes(sizes: &[usize], extra_buffers: usize, limit: usize) -> Option<usize> {
    buffer_bytes(sizes)?
        .checked_add(extra_buffers)
        .filter(|&bytes| bytes <= limit)?;
    scratch_bytes(sizes)?.checked_add(extra_buffers)
}

fn reuse_staging(retained: usize, requested: usize) -> bool {
    retained != 0 && retained == requested
}

/// Private resources one tuning call keeps between comparisons, never kernel
/// bindings. The host-read-optimized staging buffer serves uploads as well as
/// readbacks. It is kept at its exact size, released on a size change and
/// before the call returns, and never retains extra capacity.
struct Staging<'gpu> {
    gpu: &'gpu Gpu,
    buffer: Option<bg::Buffer>,
    input_b: Option<RetainedInput>,
    baseline: Option<QualifiedBaseline>,
    stats: TuneScratchStats,
}

struct RetainedInput {
    class: TuneClass,
    buffer: bg::Buffer,
    uploaded: bool,
}

struct QualifiedBaseline {
    class: TuneClass,
    tile: MatmulTile,
    binding_bytes: Vec<usize>,
    outputs: [Vec<f32>; 2],
}

impl<'gpu> Staging<'gpu> {
    fn new(gpu: &'gpu Gpu) -> Self {
        Self {
            gpu,
            buffer: None,
            input_b: None,
            baseline: None,
            stats: Default::default(),
        }
    }

    fn clear(&mut self) {
        self.baseline = None;
        self.clear_staging();
        self.clear_input_b();
    }

    fn clear_staging(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.gpu.destroy_buffer(buffer);
            self.stats.staging_releases += 1;
            self.stats.retained_staging_bytes = 0;
        }
    }

    fn discard_unmatched(&mut self, bytes: usize) {
        if !reuse_staging(self.stats.retained_staging_bytes, bytes) {
            self.clear_staging();
        }
    }

    fn retained_bytes(&self) -> usize {
        self.stats.retained_staging_bytes + self.stats.retained_input_bytes
    }

    /// Whether `bytes` of scratch, beyond what is already retained, exceed
    /// the device memory that is safe to use.
    fn exceeds_device_memory(&self, bytes: usize) -> bool {
        let memory = self.gpu.memory_stats();
        memory.budget != 0
            && (bytes - self.retained_bytes()) as u64
                > super::safe_device_memory_remaining(memory.usage, memory.budget)
    }

    fn clear_input_b(&mut self) {
        if let Some(input) = self.input_b.take() {
            self.gpu.destroy_buffer(input.buffer);
            self.stats.input_b_releases += 1;
            self.stats.retained_input_bytes = 0;
        }
    }

    fn discard_input_b(&mut self, class: &TuneClass, bytes: usize) {
        if self
            .input_b
            .as_ref()
            .is_some_and(|input| input.class != *class || self.stats.retained_input_bytes != bytes)
        {
            self.clear_input_b();
        }
    }

    fn acquire(&mut self, bytes: usize) -> bool {
        if self.buffer.is_some() {
            assert!(reuse_staging(self.stats.retained_staging_bytes, bytes));
            self.stats.staging_reuses += 1;
            return true;
        }
        self.buffer = Some(self.gpu.create_buffer(bg::BufferDesc {
            name: "tune_staging",
            size: bytes as u64,
            memory: bg::Memory::Download,
        }));
        self.stats.staging_allocations += 1;
        self.stats.retained_staging_bytes = bytes;
        false
    }

    fn buffer(&self) -> bg::Buffer {
        self.buffer.expect("comparison owns initialized staging")
    }
}

impl Drop for Staging<'_> {
    fn drop(&mut self) {
        self.clear();
    }
}

struct Scratch<'gpu, 'trial> {
    gpu: &'gpu Gpu,
    buffers: Vec<bg::Buffer>,
    input_b_copies: Vec<bg::Buffer>,
    staging: &'trial mut Staging<'gpu>,
    staging_reused: bool,
    class: &'trial TuneClass,
    input_b_reused: bool,
    input_b_uploaded: bool,
    output_index: usize,
    output_elements: usize,
    encoder: bg::CommandEncoder,
    cleanup: &'trial mut Option<Duration>,
}

impl<'gpu, 'trial> Scratch<'gpu, 'trial> {
    fn new(
        device_local: &[bool],
        sizes: &[usize],
        output: (&'trial TuneClass, usize),
        bytes: usize,
        staging: &'trial mut Staging<'gpu>,
        preparation: &mut TunePreparationTimes,
        cleanup: &'trial mut Option<Duration>,
    ) -> Self {
        let (class, output_index) = output;
        let gpu = staging.gpu;
        assert!(
            staging.buffer.is_none()
                || reuse_staging(
                    staging.stats.retained_staging_bytes,
                    *sizes.iter().max().unwrap()
                )
        );
        let checks = PhaseTimer::new(&mut preparation.checks);
        ensure_device_memory_budget(
            gpu,
            bytes - staging.retained_bytes(),
            "kernel tuning scratch",
        );
        drop(checks);
        let buffers_time = PhaseTimer::new(&mut preparation.buffers);
        let retained_input = staging.input_b.take();
        let input_b_reused = retained_input.as_ref().is_some_and(|input| input.uploaded);
        let buffers: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| {
                if i == 1 {
                    if let Some(ref input) = retained_input {
                        assert_eq!(size, staging.stats.retained_input_bytes);
                        return input.buffer;
                    }
                }
                gpu.create_buffer(bg::BufferDesc {
                    name: "tune_scratch",
                    size: size as u64,
                    memory: if device_local[i] {
                        bg::Memory::DeviceTransient
                    } else {
                        bg::Memory::Shared
                    },
                })
            })
            .collect();
        if retained_input.is_some() {
            staging.stats.input_b_reuses += 1;
        } else {
            staging.stats.input_b_allocations += 1;
            staging.stats.retained_input_bytes = sizes[1];
        }
        drop(buffers_time);
        let staging_time = PhaseTimer::new(&mut preparation.staging);
        let staging_reused = staging.acquire(*sizes.iter().max().unwrap());
        staging.stats.peak_bytes = staging.stats.peak_bytes.max(bytes);
        drop(staging_time);
        let encoder_time = PhaseTimer::new(&mut preparation.encoder);
        let encoder = gpu.create_command_encoder(bg::CommandEncoderDesc {
            name: "kernel_tune",
            buffer_count: 1,
            manual_barriers: false,
        });
        drop(encoder_time);
        Self {
            gpu,
            buffers,
            input_b_copies: Vec::new(),
            staging,
            staging_reused,
            class,
            input_b_reused,
            input_b_uploaded: input_b_reused,
            output_index,
            output_elements: class.output_elements(),
            encoder,
            cleanup,
        }
    }

    fn upload(&mut self, index: usize, data: &[f32], times: Option<&mut TuneQualificationTimes>) {
        let (host, transfer) = times
            .map(|t| (&mut t.upload_host_copy, &mut t.upload_transfer))
            .unzip();
        let host = host.map(PhaseTimer::new);
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.staging.buffer().data().cast(),
                data.len(),
            );
        }
        drop(host);
        let _transfer = transfer.map(PhaseTimer::new);
        self.encoder.start();
        self.encoder.transfer("tune_upload").copy_buffer_to_buffer(
            self.staging.buffer().at(0),
            self.buffers[index].into(),
            std::mem::size_of_val(data) as u64,
        );
        self.submit_wait();
    }

    /// Timed samples cycle identical weights at distinct addresses. Numerical
    /// qualification still runs on the original B buffer, without this pool.
    fn replicate_input_b(&mut self, copies: u32, device_local: bool) {
        for _ in 1..copies {
            self.input_b_copies
                .push(self.gpu.create_buffer(bg::BufferDesc {
                    name: "tune_weight_copy",
                    size: self.buffers[1].size(),
                    memory: if device_local {
                        bg::Memory::DeviceTransient
                    } else {
                        bg::Memory::Shared
                    },
                }));
        }
        if self.input_b_copies.is_empty() {
            return;
        }
        self.encoder.start();
        {
            let mut transfer = self.encoder.transfer("tune_weight_copies");
            for &buffer in &self.input_b_copies {
                transfer.copy_buffer_to_buffer(
                    self.buffers[1].into(),
                    buffer.into(),
                    buffer.size(),
                );
            }
        }
        self.submit_wait();
    }

    fn read_output(&mut self, times: &mut TuneQualificationTimes) -> Vec<f32> {
        if let Some(types) = self.class.matrix_types {
            let bytes = crate::codegen::MatrixTypes::bytes(types.output);
            let words = self.read_buffer(
                self.output_index,
                (self.output_elements * bytes).div_ceil(4),
                times,
            );
            return (0..self.output_elements)
                .map(|index| read_typed(&words, index, types.output))
                .collect();
        }
        self.read_buffer(self.output_index, self.output_elements, times)
    }

    fn poison_outputs(&mut self, sizes: &[usize], times: &mut TuneQualificationTimes) {
        let _timer = PhaseTimer::new(&mut times.output_clear);
        // Partial-write scatters (CacheWriteRow) leave untouched cache rows in
        // place, so fill them with a deterministic finite sentinel instead of
        // NaN; full-write outputs still use 0xff (NaN) to catch unwritten lanes.
        let fill = if self.class.writes_partial_output() {
            0x3e
        } else {
            0xff
        };
        self.encoder.start();
        {
            let mut transfer = self.encoder.transfer("tune_poison");
            for (index, &bytes) in sizes.iter().enumerate().skip(self.output_index) {
                transfer.fill_buffer(self.buffers[index].into(), bytes as u64, fill);
            }
        }
        self.submit_wait();
    }

    fn read_buffer(
        &mut self,
        index: usize,
        elements: usize,
        times: &mut TuneQualificationTimes,
    ) -> Vec<f32> {
        let transfer = PhaseTimer::new(&mut times.readback_transfer);
        self.encoder.start();
        self.encoder
            .transfer("tune_readback")
            .copy_buffer_to_buffer(
                self.buffers[index].into(),
                self.staging.buffer().at(0),
                (elements * 4) as u64,
            );
        self.submit_wait();
        drop(transfer);
        let _host = PhaseTimer::new(&mut times.readback_host_copy);
        unsafe {
            std::slice::from_raw_parts(self.staging.buffer().data().cast::<f32>(), elements)
                .to_vec()
        }
    }

    fn submit_wait(&mut self) {
        let sync = self.gpu.submit(&mut self.encoder);
        let _ = super::wait_for_timed_encoder(self.gpu, &sync, &mut self.encoder, false);
    }

    fn run(&mut self, sequence: &[(&bg::ComputePipeline, &Dispatch)], repeats: u32) -> f64 {
        Self::run_on(
            self.gpu,
            &self.buffers,
            &[],
            &mut self.encoder,
            sequence,
            repeats,
        )
    }

    /// Host timing with an explicitly owned encoder. Races keep one per
    /// candidate so cycling through layouts does not evict descriptor caches.
    fn run_on(
        gpu: &Gpu,
        buffers: &[bg::Buffer],
        input_b_copies: &[bg::Buffer],
        encoder: &mut bg::CommandEncoder,
        sequence: &[(&bg::ComputePipeline, &Dispatch)],
        repeats: u32,
    ) -> f64 {
        let mut pieces: Vec<bg::BufferPiece> = buffers.iter().map(|&b| b.into()).collect();
        let start = Instant::now();
        encoder.start();
        encode_repetitions(
            &mut encoder.compute("tune_kernel"),
            &mut pieces,
            buffers,
            input_b_copies,
            sequence,
            repeats,
        );
        let sync = gpu.submit(encoder);
        let _ = super::wait_for_timed_encoder(gpu, &sync, encoder, false);
        start.elapsed().as_secs_f64() * 1e3
    }
}

fn timed_input_b(original: bg::Buffer, copies: &[bg::Buffer], repetition: u32) -> bg::Buffer {
    let index = repetition as usize % (copies.len() + 1);
    if index == 0 {
        original
    } else {
        copies[index - 1]
    }
}

/// Record `reps` repetitions of `sequence` in one pass, cycling B through its
/// timed copies. Explicit barriers order every dispatch after the first, as
/// live inline-barrier execution does: split reductions and repeated output
/// writes need synchronization too, even for identical data.
fn encode_repetitions(
    pass: &mut bg::ComputeCommandEncoder<'_>,
    pieces: &mut [bg::BufferPiece],
    buffers: &[bg::Buffer],
    input_b_copies: &[bg::Buffer],
    sequence: &[(&bg::ComputePipeline, &Dispatch)],
    reps: u32,
) {
    for repetition in 0..reps {
        pieces[1] = timed_input_b(buffers[1], input_b_copies, repetition).into();
        for (position, &(pipeline, dispatch)) in sequence.iter().enumerate() {
            if repetition != 0 || position != 0 {
                pass.barrier();
            }
            let mut pc = pass.with(pipeline);
            Session::bind_dispatch(pieces, dispatch, &mut pc);
            pc.dispatch(dispatch.workgroups);
        }
    }
}

impl Drop for Scratch<'_, '_> {
    fn drop(&mut self) {
        let _timer = PhaseTimer::new(self.cleanup);
        self.gpu.destroy_command_encoder(&mut self.encoder);
        self.staging.input_b = Some(RetainedInput {
            class: self.class.clone(),
            buffer: self.buffers.swap_remove(1),
            uploaded: self.input_b_uploaded,
        });
        for buffer in self.buffers.drain(..).chain(self.input_b_copies.drain(..)) {
            self.gpu.destroy_buffer(buffer);
        }
    }
}

/// Synthetic operands for one input pattern, sized to the scratch buffers
/// and made comparable where the weight is packed.
///
/// Qualification and timing both go through here. They must see identical
/// bytes: a candidate qualified on tamed block scales and then timed on wild
/// ones was not measured on the workload it was checked against.
fn prepared_inputs(
    logical_sizes: &[usize],
    sizes: &[usize],
    pattern: u32,
    weight_format: crate::compile::WeightFormat,
) -> Vec<Vec<f32>> {
    let mut inputs = test_inputs(logical_sizes, pattern);
    for (index, data) in inputs.iter_mut().enumerate() {
        data.resize(sizes[index] / 4, 0.0);
    }
    if weight_format.uses_reduced_storage() {
        tame_block_scales(&mut inputs[1]);
    }
    inputs
}

fn pattern_scale(pattern: u32, operand: usize) -> f32 {
    if pattern == 1 && operand != 1 {
        1.0e-12
    } else {
        1.0
    }
}

fn test_inputs(sizes: &[usize], pattern: u32) -> Vec<Vec<f32>> {
    (0..sizes.len() - 1)
        .map(|operand| {
            let scale = pattern_scale(pattern, operand);
            (0..sizes[operand] / 4)
                .map(|index| test_input_value(index, operand) * scale)
                .collect()
        })
        .collect()
}

fn test_input_value(index: usize, operand: usize) -> f32 {
    let mut bits = (index as u32).wrapping_add(0x9e37_79b9u32.wrapping_mul(operand as u32 + 1));
    bits ^= bits >> 16;
    bits = bits.wrapping_mul(0x85eb_ca6b);
    bits ^= bits >> 13;
    // Distinct operands and full mantissas, including the addend.
    (bits >> 8) as f32 / 16_777_216.0 - 0.5
}

/// Magnitude of the small-input pattern's left operand and addend. F16
/// multiplication cannot represent the ordinary 1e-12 probe.
fn small_pattern_scale(class: &TuneClass) -> f64 {
    if class
        .effective_matrix_types()
        .is_some_and(|types| types.multiply == crate::DType::F16)
    {
        1.0 / 1024.0
    } else {
        1.0e-12
    }
}

/// `value` rounded to `dtype`, as the checked kernel stages it.
fn round_operand(value: f32, dtype: crate::DType) -> f32 {
    match dtype {
        crate::DType::F16 => half::f16::from_f32(value).to_f32(),
        crate::DType::BF16 => half::bf16::from_f32(value).to_f32(),
        crate::DType::F32 => value,
        _ => unreachable!("floating matrix type"),
    }
}

/// Element `index` of a buffer of `dtype` values, transferred as words.
fn read_typed(words: &[f32], index: usize, dtype: crate::DType) -> f32 {
    if dtype == crate::DType::F32 {
        return words[index];
    }
    let bits = (words[index / 2].to_bits() >> (16 * (index % 2))) as u16;
    match dtype {
        crate::DType::F16 => half::f16::from_bits(bits).to_f32(),
        crate::DType::BF16 => half::bf16::from_bits(bits).to_f32(),
        _ => unreachable!("floating matrix type"),
    }
}

/// Synthetic operands of a typed product in its storage types, packed into
/// words sized to the scratch buffers. The addend is always F32.
fn typed_inputs(
    class: &TuneClass,
    types: crate::codegen::MatrixTypes,
    pattern: u32,
    sizes: &[usize],
) -> Vec<Vec<f32>> {
    let (m, n, k) = (class.m as usize, class.n as usize, class.k as usize);
    let a_elements = if class.has_load_gather() {
        sizes[0] / crate::codegen::MatrixTypes::bytes(types.a)
    } else {
        m * k
    };
    let elements = [a_elements, k * n, m * n];
    let base_count = if class.has_addend() { 3 } else { 2 };
    let mut out: Vec<Vec<f32>> = [types.a, types.b, crate::DType::F32]
        .into_iter()
        .take(base_count)
        .enumerate()
        .map(|(operand, ty)| {
            let scale = if operand == 1 || pattern == 0 {
                1.0
            } else {
                small_pattern_scale(class) as f32
            };
            let mut words = vec![0.0f32; sizes[operand] / 4];
            for index in 0..elements[operand] {
                let value = test_input_value(index, operand) * scale;
                let bits = match ty {
                    crate::DType::F32 => {
                        words[index] = value;
                        continue;
                    }
                    crate::DType::F16 => half::f16::from_f32(value).to_bits(),
                    crate::DType::BF16 => half::bf16::from_f32(value).to_bits(),
                    _ => unreachable!("floating matrix type"),
                };
                let word = &mut words[index / 2];
                *word = f32::from_bits(word.to_bits() | u32::from(bits) << (16 * (index % 2)));
            }
            words
        })
        .collect();
    // Extra fused modifier inputs (norm factors, bias, residual, etc.) are F32.
    let extra_scale = if pattern == 0 {
        1.0
    } else {
        small_pattern_scale(class) as f32
    };
    for (operand, &bytes) in sizes
        .iter()
        .enumerate()
        .skip(base_count)
        .take(sizes.len().saturating_sub(base_count + 1))
    {
        out.push(
            (0..bytes / 4)
                .map(|index| test_input_value(index, operand) * extra_scale)
                .collect(),
        );
    }
    out
}

fn update_input_pattern(inputs: &mut [Vec<f32>], logical_sizes: &[usize], pattern: u32) {
    for (operand, data) in inputs.iter_mut().enumerate() {
        if operand == 1 {
            continue;
        }
        let scale = pattern_scale(pattern, operand);
        let elements = logical_sizes[operand] / 4;
        for (index, value) in data[..elements].iter_mut().enumerate() {
            *value = test_input_value(index, operand) * scale;
        }
        data[elements..].fill(0.0);
    }
}

fn close(reference: f64, actual: f32, scale: f64) -> bool {
    actual.is_finite()
        && (reference - actual as f64).abs() <= scale * 1.0e-5 + reference.abs() * 2.0e-4
}

fn outputs_agree(reference: &[f32], actual: &[f32], scale: f64) -> bool {
    reference.len() == actual.len()
        && reference
            .iter()
            .zip(actual)
            .all(|(&a, &b)| close(a as f64, b, scale))
}

/// Agreement between alternatives that add the same products in another
/// order, as different K partitions do. An element whose terms cancel can
/// move by more than its own magnitude allows, so the bound follows the
/// largest output instead.
fn reordered_outputs_agree(reference: &[f32], actual: &[f32], scale: f64) -> bool {
    let largest = reference
        .iter()
        .fold(0.0f64, |largest, &v| largest.max(f64::from(v).abs()));
    reference.len() == actual.len()
        && reference.iter().zip(actual).all(|(&a, &b)| {
            b.is_finite()
                && (f64::from(a) - f64::from(b)).abs() <= scale * 1.0e-5 + largest * 2.0e-4
        })
}

fn reference_dot(class: &TuneClass, inputs: &[Vec<f32>], row: usize, col: usize) -> f64 {
    if let Some(s) = class.conv2d {
        let [ci, w, co, kh, kw, stride, ph, oh, ow, pw] = [
            s.in_channels,
            s.in_w,
            s.out_channels,
            s.kernel_h,
            s.kernel_w,
            s.stride,
            s.padding_h,
            s.out_h,
            s.out_w,
            s.padding_w,
        ]
        .map(|v| v as usize);
        let mut value = 0.0;
        if class.shader == ShaderEntry::Conv2dGemm {
            let (batch, channel_out) = (row / co, row % co);
            let h = s.in_h as usize;
            for channel_in in 0..ci {
                for y in 0..kh {
                    for x in 0..kw {
                        let Some(iy) = (col / ow * stride + y).checked_sub(ph) else {
                            continue;
                        };
                        let Some(ix) = (col % ow * stride + x).checked_sub(pw) else {
                            continue;
                        };
                        if iy >= h || ix >= w {
                            continue;
                        }
                        let a = ((batch * ci + channel_in) * h + iy) * w + ix;
                        let b = ((channel_out * ci + channel_in) * kh + y) * kw + x;
                        value += inputs[0][a] as f64 * inputs[1][b] as f64;
                    }
                }
            }
        } else if class.shader == ShaderEntry::Conv2dGradInputGemm {
            // Flatten batch and channel into the reference row, never into K.
            let (batch, channel) = (row / ci, row % ci);
            for out_channel in 0..co {
                for y in 0..kh {
                    for x in 0..kw {
                        let Some(oy) = (col / w + ph).checked_sub(y) else {
                            continue;
                        };
                        let Some(ox) = (col % w + pw).checked_sub(x) else {
                            continue;
                        };
                        if !oy.is_multiple_of(stride)
                            || !ox.is_multiple_of(stride)
                            || oy / stride >= oh
                            || ox / stride >= ow
                        {
                            continue;
                        }
                        let a = ((batch * co + out_channel) * oh + oy / stride) * ow + ox / stride;
                        let b = ((out_channel * ci + channel) * kh + y) * kw + x;
                        value += inputs[0][a] as f64 * inputs[1][b] as f64;
                    }
                }
            }
        } else {
            value = weight_reference_dot(class, inputs, row, col);
        }
        return value;
    }
    let (m, n, k) = (class.m as usize, class.n as usize, class.k as usize);
    let mut value = if class.has_addend() {
        inputs[2][row * n + col] as f64
    } else {
        0.0
    };
    let (inv_rms, norm_w) = if class.gemv_rmsnorm {
        let eps = f32::from_bits(class.gemv_rmsnorm_eps_bits) as f64;
        let mut ss = 0.0f64;
        for inner in 0..k {
            let a = inputs[0][row * k + inner] as f64;
            ss += a * a;
        }
        (1.0 / (ss / k as f64 + eps).sqrt(), Some(&inputs[2]))
    } else {
        (1.0, None)
    };
    for inner in 0..k {
        let a = if matches!(
            class.shader,
            ShaderEntry::MatMulAT | ShaderEntry::FusedMatMulATAdd
        ) {
            inner * m + row
        } else {
            row * k + inner
        };
        // Transposed-B kernels, including fused-add and GEMV forms, read
        // contiguous rows of B rather than forward `[K, N]` columns.
        let b = if matches!(
            class.shader,
            ShaderEntry::MatMulBT
                | ShaderEntry::FusedMatMulBTAdd
                | ShaderEntry::MatMulGemvBT
                | ShaderEntry::MatMulGemvBTAdd
        ) {
            col * k + inner
        } else {
            inner * n + col
        };
        // Typed operands are decoded from their storage and rounded to the
        // multiplication type, as the checked kernel stages them.
        let (mut av, bv) = match class.effective_matrix_types() {
            Some(types) => (
                f64::from(round_operand(
                    read_typed(&inputs[0], a, types.a),
                    types.multiply,
                )),
                f64::from(round_operand(
                    read_typed(&inputs[1], b, types.b),
                    types.multiply,
                )),
            ),
            None => (inputs[0][a] as f64, inputs[1][b] as f64),
        };
        if let Some(w) = norm_w {
            av *= inv_rms * w[inner] as f64;
        }
        value += av * bv;
    }
    if let Some(ref epilogue) = class.epilogue {
        value = epilogue.eval_unary_f64(value);
    }
    match class.matrix_types {
        Some(types) if types.output != crate::DType::F32 => {
            f64::from(round_operand(value as f32, types.output))
        }
        _ => value,
    }
}

/// Keep every f16-aligned halfword of a synthetic packed weight finite and in
/// `[0.25, 4)`, preserving sign and mantissa. All supported block scales have
/// even byte offsets and block lengths, so this avoids NaN or dominant random
/// scales without duplicating each decoder's layout in the tuner. Payload
/// halfwords change too, but both candidates receive the same bytes.
fn tame_block_scales(data: &mut [f32]) {
    for value in data.iter_mut() {
        let bits = value.to_bits();
        let mut fixed = 0u32;
        for half in 0..2 {
            let part = (bits >> (16 * half)) as u16;
            // Exponent field 13..=16 is 2^-2..2^1, so |value| lands in
            // [0.25, 4). Sign and mantissa survive untouched.
            let exponent = 13 + (part & 3);
            let tamed = (part & 0x83FF) | (exponent << 10);
            fixed |= u32::from(tamed) << (16 * half);
        }
        *value = f32::from_bits(fixed);
    }
}

fn qualify_output(class: &TuneClass, inputs: &[Vec<f32>], output: &[f32], scale: f64) -> bool {
    if output.len() != class.output_elements() || output.iter().any(|x| !x.is_finite()) {
        return false;
    }
    // A packed B or general fused load/store slot (multi-input DAG, gather,
    // scatter, or neighbour stage) relies on the full-buffer cross-variant
    // agreement against the qualified incumbent on both input patterns, while
    // retaining the finiteness and exact-extent checks above.
    if class.weight_format.uses_reduced_storage() || class.has_modifiers() {
        return true;
    }
    let (m, n) = (class.m as usize, class.n as usize);
    // Explicit tile boundaries and last row/column, then scattered dots.
    let edges = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, usize::MAX];
    let samples = (0..32).map(|i| {
        let row = if i == edges.len() {
            m - 1
        } else if i == edges.len() + 1 {
            0
        } else if i < edges.len() {
            edges[i].min(m - 1)
        } else {
            i * 104729 % m
        };
        let col = if i == edges.len() {
            n - 1
        } else if i == edges.len() + 1 {
            0
        } else if i < edges.len() {
            edges[edges.len() - 1 - i].min(n - 1)
        } else {
            i * 130363 % n
        };
        let row = if class.conv2d.is_some() {
            // Exercise first/last batches explicitly, then scattered batches.
            let batches = class.batch_dispatches() as usize;
            row + (if i % 2 == 0 {
                0
            } else if i < 13 {
                batches - 1
            } else {
                i * 8191 % batches
            }) * m
        } else {
            row
        };
        (
            reference_dot(class, inputs, row, col),
            output[row * n + col],
        )
    });
    qualify_reference(samples, scale).is_ok()
}

/// Reduction outputs can cancel to almost zero. Bound maximum error relative
/// to the largest reference and relative L2 error across the checked outputs,
/// with an absolute floor scaled to the input pattern. Stream full split-K
/// references so checking every partial does not need another output buffer.
fn qualify_reference(
    samples: impl ExactSizeIterator<Item = (f64, f32)>,
    scale: f64,
) -> Result<(), String> {
    let count = samples.len();
    let absolute = scale * 1e-5;
    let mut largest = 0.0f64;
    let mut maximum_error = 0.0f64;
    let mut error = 0.0;
    let mut norm = 0.0;
    for (index, (expected, got)) in samples.enumerate() {
        if !expected.is_finite() || !got.is_finite() {
            return Err(format!(
                "element {index}: {got:e}, f64 reference {expected:e}"
            ));
        }
        let delta = expected - f64::from(got);
        largest = largest.max(expected.abs());
        maximum_error = maximum_error.max(delta.abs());
        error += delta * delta;
        norm += expected * expected;
    }
    let maximum_limit = absolute + largest * 2e-4;
    let error_limit = norm * (2e-4f64).powi(2) + count as f64 * absolute.powi(2);
    if maximum_error <= maximum_limit && error <= error_limit {
        Ok(())
    } else {
        Err(format!(
            "maximum error {maximum_error:e} (limit {maximum_limit:e}), \
             squared error {error:e} (limit {error_limit:e})"
        ))
    }
}

/// One challenger at a time in structural class order, qualifying every
/// challenger: what tests of per-candidate qualification rely on.
#[cfg(test)]
fn sequential_tuning() -> TuneOptions {
    TuneOptions {
        strategy: TuneStrategy::Sequential,
        calibration: TuneCalibration::Off,
        ..Default::default()
    }
}

#[cfg(test)]
mod memo_tests {
    use super::*;

    struct TestDirectory(std::path::PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "meganeura-kernel-memo-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn populated_memo() -> KernelMemo {
        let mut memo = KernelMemo::default();
        memo.bind_scope(MemoScope::new(
            &bg::DeviceInformation::default(),
            &TuneOptions::default(),
        ));
        memo.record_progress(
            MemoKey(32, false, TuneClass::default(), MatmulTile::Tile32, 1),
            KernelProgress {
                selected: MatmulTile::Tile64,
                decided: vec![MatmulTile::Tile64],
            },
        );
        memo
    }

    #[test]
    fn memo_preserves_decisions_across_reordered_and_extended_challengers() {
        let tile_a = MatmulTile::Tile64;
        let tile_b = MatmulTile::SpecializedConv {
            tile_size: 32,
            k_tile: 16,
            interleave_columns: false,
        };
        let tile_c = MatmulTile::SpecializedConv {
            tile_size: 64,
            k_tile: 16,
            interleave_columns: true,
        };
        let make_class = |challengers: Vec<MatmulTile>| SearchClass {
            key: TuneClass::default(),
            members: vec![0],
            reductions: Vec::new(),
            initial: MatmulTile::Tile32,
            challengers,
            input_b_copies: 1,
        };
        let plan = crate::compile::compile(&crate::Graph::new());
        let original = make_class(vec![tile_a, tile_b]);
        let reordered = make_class(vec![tile_b, tile_a]);
        let extended = make_class(vec![tile_b, tile_c, tile_a]);
        let retired_winner = make_class(vec![tile_b, tile_c]);

        // MemoKey is independent of challenger order or additions.
        assert_eq!(memo_key(&plan, &original), memo_key(&plan, &reordered));
        assert_eq!(memo_key(&plan, &original), memo_key(&plan, &extended));

        let progress = KernelProgress {
            selected: tile_a,
            decided: vec![tile_a, tile_b],
        };
        assert!(progress.is_complete(&original));
        assert!(progress.is_complete(&reordered));
        assert!(progress.undecided(&reordered).is_empty());

        // Adding a new challenger keeps the prior winner and probes only the newcomer.
        assert!(progress.applies_to(&extended));
        assert!(!progress.is_complete(&extended));
        assert_eq!(progress.undecided(&extended), vec![tile_c]);

        // Retiring the previously selected tile invalidates the stale winner safely.
        assert!(!progress.applies_to(&retired_winner));
        assert!(!progress.is_complete(&retired_winner));

        // Recording a winner for a restricted challenger subset (`[B, C]`, where
        // `A` is inadmissible) keeps BOTH entries so switching between programs
        // P1 (`[A, B]`) and P2 (`[B, C]`) never overwrites or re-probes either.
        let mut memo = KernelMemo::default();
        let key = memo_key(&plan, &original);
        memo.record_progress(key.clone(), progress);
        memo.record_progress(
            key.clone(),
            KernelProgress {
                selected: tile_c,
                decided: vec![tile_b, tile_c],
            },
        );
        assert_eq!(
            memo.find_progress(&key, &original).unwrap().selected,
            tile_a
        );
        assert!(
            memo.find_progress(&key, &original)
                .unwrap()
                .is_complete(&original)
        );
        assert_eq!(
            memo.find_progress(&key, &retired_winner).unwrap().selected,
            tile_c
        );
        assert!(
            memo.find_progress(&key, &retired_winner)
                .unwrap()
                .is_complete(&retired_winner)
        );
    }

    #[test]
    fn legacy_memo_keys_default_to_one_weight_copy() {
        let memo = populated_memo();
        let key = memo.progress.keys().next().unwrap();
        let mut old = serde_json::to_value(key).unwrap();
        old.as_array_mut().unwrap().pop();
        let decoded: MemoKey = serde_json::from_value(old).unwrap();
        assert_eq!(&decoded, key);
    }

    #[test]
    fn convolution_column_layout_has_distinct_pipeline_and_persisted_choices() {
        let legacy: MatmulTile =
            serde_json::from_str(r#"{"SpecializedConv":{"tile_size":32,"k_tile":16}}"#).unwrap();
        let contiguous = MatmulTile::SpecializedConv {
            tile_size: 32,
            k_tile: 16,
            interleave_columns: false,
        };
        let interleaved = MatmulTile::SpecializedConv {
            tile_size: 32,
            k_tile: 16,
            interleave_columns: true,
        };
        assert_eq!(legacy, contiguous);
        for entry in [
            ShaderEntry::Conv2dGemm,
            ShaderEntry::Conv2dGradInputGemm,
            ShaderEntry::Conv2dGradWeightGemm,
        ] {
            let dispatch = Dispatch {
                shader: entry,
                params: vec![1; 12],
                ..Default::default()
            };
            assert_ne!(
                tile_variant(&dispatch, contiguous, &bg::Capabilities::default()),
                tile_variant(&dispatch, interleaved, &bg::Capabilities::default())
            );
        }
        let saved = serde_json::to_string(&interleaved).unwrap();
        assert_eq!(
            serde_json::from_str::<MatmulTile>(&saved).unwrap(),
            interleaved
        );
    }

    #[test]
    fn persists_and_discards_other_policies() {
        let directory = TestDirectory::new();
        let path = directory.0.join("memo.json");
        let memo = populated_memo();
        memo.save(&path).unwrap();
        let loaded = KernelMemo::load(&path).unwrap();
        assert_eq!(loaded.scope, memo.scope);
        let progress = &loaded.progress.values().next().unwrap()[0];
        assert_eq!(
            (progress.selected, progress.decided.as_slice()),
            (MatmulTile::Tile64, [MatmulTile::Tile64].as_slice())
        );
        let kept = |scope: MemoScope| {
            let mut loaded = KernelMemo::load(&path).unwrap();
            loaded.bind_scope(scope);
            loaded.len()
        };
        assert_eq!(kept(memo.scope.clone().unwrap()), 1);
        // Budgets and calibration do not change a decision; the decision
        // policy, strategy and timing source do.
        let options = TuneOptions {
            max_time: Duration::from_secs(1),
            max_classes: 1,
            calibration: TuneCalibration::Off,
            ..Default::default()
        };
        let scope = |options: &TuneOptions| MemoScope::new(&Default::default(), options);
        assert_eq!(kept(scope(&options)), 1);
        assert_eq!(
            kept(scope(&TuneOptions {
                strategy: TuneStrategy::Sequential,
                ..options.clone()
            })),
            0
        );
        assert_eq!(
            kept(MemoScope {
                gpu_timestamps: true,
                ..scope(&options)
            }),
            0
        );
        assert_eq!(
            kept(scope(&TuneOptions {
                min_improvement: 0.1,
                ..options
            })),
            0
        );
    }

    #[test]
    fn discards_incompatible_engines_and_unversioned_files() {
        let directory = TestDirectory::new();
        let path = directory.0.join("memo.json");
        for change in ["revision", "previous_revision", "engine", "unversioned"] {
            let memo = populated_memo();
            memo.save(&path).unwrap();
            let mut file: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let scope = file["scope"].as_object_mut().unwrap();
            match change {
                "revision" => scope["revision"] = (KERNEL_MEMO_REVISION + 1).into(),
                "previous_revision" => scope["revision"] = (KERNEL_MEMO_REVISION - 1).into(),
                "engine" => scope["engine_version"] = "another version".into(),
                _ => {
                    scope.remove("revision");
                    scope.remove("engine_version");
                }
            }
            std::fs::write(&path, serde_json::to_vec(&file).unwrap()).unwrap();
            let mut loaded = KernelMemo::load(&path).unwrap();
            if change == "engine" {
                assert_eq!(loaded.len(), 1);
            } else {
                // Revision mismatches discard version-specific entries at load time.
                assert!(loaded.is_empty(), "{change}");
            }
            loaded.bind_scope(memo.scope.unwrap());
            assert!(loaded.is_empty(), "{change}");
        }
    }

    /// A non-empty revision-18 memo (whose `MemoKey` carried `Vec<MatmulTile>`
    /// and `KernelProgress` carried `next_candidate`) must load as an empty memo
    /// instead of returning `InvalidData`, while a malformed current-revision
    /// memo still fails with `InvalidData`.
    #[test]
    fn loads_revision_18_memo_as_empty_and_rejects_corrupt_current_memo() {
        let directory = TestDirectory::new();
        let path = directory.0.join("memo.json");
        let memo = populated_memo();
        let mut scope = serde_json::to_value(memo.scope.as_ref().unwrap()).unwrap();
        scope["revision"] = 18u32.into();
        let rev18 = serde_json::json!({
            "scope": scope,
            "progress": [[
                [32, false, TuneClass::default(), ["Tile32", "Tile64"], 1],
                { "selected": "Tile64", "next_candidate": 2 }
            ]]
        });
        std::fs::write(&path, serde_json::to_vec(&rev18).unwrap()).unwrap();
        let loaded = KernelMemo::load(&path).expect("rev-18 memo should upgrade cleanly");
        assert!(loaded.is_empty());

        let corrupt_current = serde_json::json!({
            "scope": memo.scope.as_ref().unwrap(),
            "progress": [[
                [32, false, TuneClass::default(), ["Tile32"], 1],
                { "selected": "Tile64", "next_candidate": 1 }
            ]]
        });
        std::fs::write(&path, serde_json::to_vec(&corrupt_current).unwrap()).unwrap();
        let err = KernelMemo::load(&path)
            .err()
            .expect("corrupt current-revision memo must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn save_preserves_partial_siblings() {
        let directory = TestDirectory::new();
        let path = directory.0.join("memo.json");
        let sibling = path.with_extension("partial");
        std::fs::write(&sibling, b"unrelated file").unwrap();
        let memo = populated_memo();
        for _ in 0..2 {
            memo.save(&path).unwrap();
            assert_eq!(KernelMemo::load(&path).unwrap().scope, memo.scope);
            assert_eq!(std::fs::read(&sibling).unwrap(), b"unrelated file");
        }
        assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 2);
    }

    #[test]
    fn failed_save_cleans_its_temporary_file() {
        let directory = TestDirectory::new();
        let path = directory.0.join("memo.json");
        std::fs::create_dir(&path).unwrap();
        assert!(populated_memo().save(&path).is_err());
        assert!(path.is_dir());
        assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 1);
    }

    #[test]
    fn concurrent_saves_publish_complete_files() {
        let directory = TestDirectory::new();
        let barrier = std::sync::Barrier::new(8);
        std::thread::scope(|threads| {
            for index in 0..8 {
                let directory = &directory.0;
                let barrier = &barrier;
                threads.spawn(move || {
                    let mut memo = populated_memo();
                    memo.scope.as_mut().unwrap().driver_info = index.to_string().repeat(4096);
                    let path = directory.join(if index % 2 == 0 {
                        "memo.json"
                    } else {
                        "memo.ron"
                    });
                    barrier.wait();
                    for _ in 0..4 {
                        memo.save(&path).unwrap();
                        let loaded = KernelMemo::load(&path).unwrap();
                        assert_eq!(loaded.len(), 1);
                        let info = loaded.scope.unwrap().driver_info;
                        assert_eq!(info, info[..1].repeat(4096));
                    }
                });
            }
        });
        assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 2);
    }

    #[test]
    fn superset_winner_preserves_subset_program_entry() {
        let mut memo = KernelMemo::default();
        let tile_a = MatmulTile::Tile32;
        let tile_b = MatmulTile::CooperativeF16 {
            tile_size: 16,
            tile_rows: 0,
        };
        let tile_c = MatmulTile::CooperativeF32 { tile_size: 16 };
        let key = MemoKey(0, false, TuneClass::default(), MatmulTile::Tile64, 1);

        let p1 = SearchClass {
            key: TuneClass::default(),
            initial: MatmulTile::Tile64,
            members: vec![0],
            reductions: vec![],
            challengers: vec![tile_a, tile_b],
            input_b_copies: 1,
        };
        let p3 = SearchClass {
            challengers: vec![tile_a, tile_b, tile_c],
            ..SearchClass {
                key: TuneClass::default(),
                initial: MatmulTile::Tile64,
                members: vec![0],
                reductions: vec![],
                challengers: vec![],
                input_b_copies: 1,
            }
        };

        // P1 records winner A over [A, B].
        memo.record_progress(
            key.clone(),
            KernelProgress {
                selected: tile_a,
                decided: vec![tile_a, tile_b],
            },
        );
        // P3 beats A with C over [A, B, C]; P1's entry for A must survive.
        memo.record_progress(
            key.clone(),
            KernelProgress {
                selected: tile_c,
                decided: vec![tile_a, tile_c],
            },
        );

        let found_p1 = memo
            .find_progress(&key, &p1)
            .expect("P1 must still find its admissible winner A");
        assert_eq!(found_p1.selected, tile_a);
        assert!(found_p1.is_complete(&p1));

        let found_p3 = memo
            .find_progress(&key, &p3)
            .expect("P3 must find its winner C with transitive coverage");
        assert_eq!(found_p3.selected, tile_c);
        assert!(found_p3.is_complete(&p3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_candidates_require_matching_precision_and_device_limits() {
        use crate::DType::{BF16, F16};
        use crate::codegen::{CoopConfig, MatrixTypes};
        let reduced = CoopConfig::square(16, true);
        let native = CoopConfig {
            use_f16_input: false,
            ..reduced
        };
        for (types, automatic, operand, memory, dimension, m, expected) in [
            (Some(F16), false, F16, 32768, 1024, 256, true),
            (Some(BF16), false, F16, 32768, 1024, 256, false),
            (Some(BF16), false, BF16, 32768, 1024, 256, true),
            (None, true, F16, 32768, 1024, 256, true),
            (None, false, F16, 32768, 1024, 256, false),
            (Some(F16), false, F16, 32768, 16, 256, false),
            (Some(F16), false, F16, 0, 1024, 256, false),
            (Some(F16), false, F16, 32768, 1024, 257, true),
            (Some(F16), false, F16, 16384, 1024, 257, false),
        ] {
            let mut caps = bg::Capabilities {
                shader_float16: true,
                shader_bfloat16: true,
                max_compute_shared_memory_size: memory,
                ..Default::default()
            };
            caps.cooperative_matrix.workgroup = bg::WorkgroupCooperativeMatrix {
                granularities: vec![bg::CooperativeMatrixGranularity {
                    operand: if operand == F16 {
                        bg::CooperativeMatrixOperand::F16
                    } else {
                        bg::CooperativeMatrixOperand::Bf16
                    },
                    size: [16, 16, 16],
                    invocations: 64,
                }],
                max_workgroup_size: 256,
                max_dimension: dimension,
                reserved_shared_memory: 8192,
            };
            let mut key = TuneClass {
                shader: ShaderEntry::MatMul,
                m,
                n: 512,
                k: 256,
                matrix_types: types.map(MatrixTypes::reduced),
                cooperative_f16: automatic,
                ..Default::default()
            };
            key.binding_bytes = key.buffer_sizes().unwrap();
            let (initial, config) = if types.is_some() {
                (
                    MatmulTile::CooperativeChecked {
                        splits: 1,
                        specialize: false,
                    },
                    None,
                )
            } else if automatic {
                (
                    MatmulTile::CooperativeF16 {
                        tile_size: 16,
                        tile_rows: 0,
                    },
                    Some(&reduced),
                )
            } else {
                (MatmulTile::CooperativeF32 { tile_size: 16 }, Some(&native))
            };
            let challengers = key.challengers(initial, config, &[]);
            let mut classes = vec![SearchClass {
                input_b_copies: 1,
                key,
                initial,
                members: vec![0],
                reductions: Vec::new(),
                challengers,
            }];
            retain_tunable_classes(&mut classes, &Default::default(), &caps);
            let offered = classes.iter().any(|class| {
                class
                    .challengers
                    .iter()
                    .any(|tile| matches!(tile, MatmulTile::CooperativeWorkgroup { .. }))
            });
            assert_eq!(
                offered, expected,
                "types={types:?} automatic={automatic} operand={operand:?} memory={memory} dimension={dimension} m={m}"
            );
        }
    }

    #[test]
    fn rectangular_splits_install_and_roll_back_complete_sequences() {
        use crate::{codegen::WorkgroupMatmulShape, compile::Kernel};
        let mut graph = crate::Graph::new();
        let a = graph.parameter_f16("a", &[64, 1024]);
        let b = graph.parameter_f16("b", &[1024, 128]);
        let y = graph.matmul(a, b);
        graph.set_outputs(vec![y]);
        let mut plan = crate::compile::compile(&graph);
        let original = plan.clone();
        let alias = crate::memplan::AliasPlan::identity(&plan.buffers);
        let (classes, _) = collect_classes(&plan, &alias, None, &bg::Capabilities::default());
        let class = &classes[0];
        assert!(class.key.split_k);
        let shape = WorkgroupMatmulShape {
            rows: 64,
            columns: 128,
            k_stage: 64,
            threads: 128,
            stage_operands: false,
            subgroup_rows: 0,
            prefetch: false,
        };
        let tile = MatmulTile::CooperativeWorkgroup { shape, splits: 2 };
        assert!(tile.fits(&class.key));
        class.install(&mut plan.dispatches, tile);
        let product = &plan.dispatches[class.members[0]];
        assert_eq!(product.workgroups, [1, 1, 2]);
        assert!(matches!(
            product.kernel,
            Kernel::CooperativeWorkgroup {
                splits: 2,
                types: Some(_),
                ..
            }
        ));
        assert_eq!(plan.dispatches[class.reductions[0]].params[0], 2);
        let reloaded = collect_classes(&plan, &alias, None, &bg::Capabilities::default()).0;
        assert_eq!(reloaded[0].key, class.key);
        assert!(reloaded[0].challengers.contains(&class.initial));
        class.install(&mut plan.dispatches, class.initial);
        assert_eq!(plan, original);
        class.install(&mut plan.dispatches, tile);
        plan.dispatches[class.reductions[0]].params[0] = 4;
        assert!(
            collect_classes(&plan, &alias, None, &bg::Capabilities::default())
                .0
                .is_empty()
        );
    }

    #[test]
    #[ignore = "GPU qualification of cached incumbent outputs and invalidation"]
    fn qualified_baseline_checks_both_patterns_and_exact_layout() {
        let gpu = std::sync::Arc::new(
            crate::init_gpu_context_with(crate::GpuOptions::from_env()).unwrap(),
        );
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[3, 5]);
        let w = graph.parameter("w", &[5, 7]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let mut session = Session::with_context_opts(
            crate::compile::compile(&graph),
            gpu.clone(),
            crate::SessionOptions {
                coop: crate::CoopPolicy::Disabled,
                ..Default::default()
            },
        );
        let (classes, _) = collect_classes(
            &session.plan,
            &session.alias,
            None,
            &bg::Capabilities::default(),
        );
        let class = &classes[0];
        let options = TuneOptions {
            max_time: Duration::from_secs(30),
            sample_pairs: 2,
            dispatches_per_sample: 1,
            ..sequential_tuning()
        };
        for mismatch in ["none", "class", "tile", "bindings"] {
            let mut staging = Staging::new(&gpu);
            let mut first =
                TuneOutcome::new(class.key.clone(), 1, class.initial, class.challengers[0]);
            session.measure_candidate(class, &options, Instant::now(), &mut first, &mut staging);
            assert!(first.qualified, "{first:?}");
            let baseline = staging.baseline.as_mut().unwrap();
            let initial = baseline.tile;
            let candidate = if initial == class.initial {
                class.challengers[0]
            } else {
                class.initial
            };
            // Corruption at the end of the tiny-pattern output must be checked,
            // including when the regular-pattern reference is still correct.
            *baseline.outputs[1].last_mut().unwrap() = f32::NAN;
            match mismatch {
                "class" => baseline.class.shader = ShaderEntry::MatMulBT,
                "tile" => baseline.tile = candidate,
                "bindings" => baseline.binding_bytes[0] += 4,
                _ => {}
            }
            let mut second = TuneOutcome::new(class.key.clone(), 1, initial, candidate);
            session.measure_candidate(class, &options, Instant::now(), &mut second, &mut staging);
            assert_eq!(
                second.scratch.as_ref().unwrap().baseline_reused,
                mismatch == "none"
            );
            assert_eq!(second.qualified, mismatch != "none", "{second:?}");
            if mismatch == "none" {
                assert_eq!(second.decision, TuneDecision::InvalidOutput);
            }
            staging.clear();
            assert!(staging.baseline.is_none());
        }
    }

    /// A completed race decides its whole class, failures included, and a
    /// decided class installs its winner without taking a class slot.
    #[test]
    fn raced_classes_are_decided_and_leave_their_slot_to_others() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[33, 17]);
        let w = graph.parameter("w", &[17, 65]);
        let v = graph.input("v", &[40, 24]);
        let u = graph.parameter("u", &[24, 72]);
        let y = graph.matmul(x, w);
        let z = graph.matmul(v, u);
        graph.set_outputs(vec![y, z]);
        let plan = crate::compile::compile(&graph);
        let create = || {
            let mut session = Session::with_context_opts(
                plan.clone(),
                gpu.clone(),
                crate::SessionOptions {
                    coop: crate::CoopPolicy::Disabled,
                    ..Default::default()
                },
            );
            session.set_input("x", &[0.25; 33 * 17]);
            session.set_parameter("w", &[0.125; 17 * 65]);
            session.set_input("v", &[0.5; 40 * 24]);
            session.set_parameter("u", &[0.25; 24 * 72]);
            session
        };
        let options = TuneOptions {
            strategy: TuneStrategy::Race,
            calibration: TuneCalibration::Off,
            max_classes: 1,
            max_time: Duration::from_secs(60),
            sample_pairs: 4,
            ..Default::default()
        };
        let mut memo = KernelMemo::default();
        let first = create()
            .tune_with_memo(options.clone(), Some(&mut memo))
            .unwrap();
        assert_eq!(first.races.len(), 1);
        assert!(first.races[0].complete);
        assert!(first.class_limit_reached);
        assert_eq!(memo.len(), 1);
        let (_, entries) = memo.progress.iter().next().unwrap();
        assert_eq!(entries[0].selected, first.races[0].selected);
        assert!(create().kernel_probes_pending(&options, Some(&memo)));

        // The decided class is reused without a slot; the other one races.
        let mut session = create();
        let second = session
            .tune_with_memo(options.clone(), Some(&mut memo))
            .unwrap();
        assert_eq!(second.reused_classes.len(), 1);
        assert_eq!(second.races.len(), 1);
        assert_ne!(second.races[0].class, first.races[0].class);
        assert!(!second.class_limit_reached);
        assert_eq!(memo.len(), 2);
        // Keys follow the compiled plan's tiles, as a newly built session has.
        assert!(!create().kernel_probes_pending(&options, Some(&memo)));
        session.step();
        session.wait();
        let mut y = vec![0.0; 33 * 65];
        let mut z = vec![0.0; 40 * 72];
        session.read_output_by_index(0, &mut y);
        session.read_output_by_index(1, &mut z);
        assert!(y.iter().all(|&x| x == 17.0 / 32.0));
        assert!(z.iter().all(|&x| x == 3.0));

        let third = create().tune_with_memo(options, Some(&mut memo)).unwrap();
        assert_eq!(third.reused_classes.len(), 2);
        assert!(third.outcomes.is_empty() && third.races.is_empty());
    }

    #[test]
    fn fused_class_defers_what_the_plain_winner_beat_to_a_later_process() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let a = graph.input("a", &[64, 64]);
        let b = graph.parameter("b", &[64, 64]);
        let bias = graph.parameter("bias", &[64]);
        let product = graph.matmul(a, b);
        let y = graph.bias_add(product, bias);
        graph.set_outputs(vec![y]);
        let create = || {
            Session::with_context_opts(
                crate::compile::compile(&graph),
                gpu.clone(),
                crate::SessionOptions {
                    coop: crate::CoopPolicy::Disabled,
                    ..Default::default()
                },
            )
        };
        let mut session = create();
        let options = TuneOptions {
            calibration: TuneCalibration::Off,
            // The race must finish on slow CI runners; the default 2 s does not
            // always leave room to compile both tiles.
            max_time: Duration::from_secs(60),
            ..Default::default()
        };
        let (classes, _) = session.tune_classes(&options);
        let class = classes
            .iter()
            .find(|class| class.key.plain().is_some())
            .expect("the bias is fused into the product's store");
        assert!(class.challengers.len() >= 2);
        let seed = class.challengers[0];
        let key = memo_key(&session.plan, class);
        let mut memo = KernelMemo::default();
        memo.bind(&gpu, &options, false);
        // The plain product chose `seed` over every other challenger.
        memo.record_progress(
            MemoKey(key.0, key.1, class.key.plain().unwrap(), key.3, key.4),
            KernelProgress {
                selected: seed,
                decided: class.challengers[1..].to_vec(),
            },
        );

        assert!(!decided(Some(&memo), &session.plan, class));
        let report = session
            .tune_with_memo(options.clone(), Some(&mut memo))
            .unwrap();
        assert!(report.reused_classes.is_empty());
        // The challengers the plain winner beat stay unmeasured, and a later
        // program does not count them as pending probes.
        assert!(decided(Some(&memo), &session.plan, class));
        let own = memo
            .find_progress(&key, class)
            .expect("the fused class records its race");
        assert!([class.initial, seed].contains(&own.selected));
        assert!(
            own.decided
                .iter()
                .all(|tile| [class.initial, seed].contains(tile)),
            "only the initial tile and the plain winner are measured: {:?}",
            own.decided
        );

        // The same process reading the memo back keeps the shortcut.
        let path = std::env::temp_dir().join(format!(
            "meganeura-deferred-memo-{}.json",
            std::process::id()
        ));
        memo.save(&path).unwrap();
        let mut memo = KernelMemo::load(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(decided(Some(&memo), &session.plan, class));

        // A later process races the deferred challengers for the fused class
        // and records them as its own decisions.
        memo.process = memo.process.wrapping_add(1);
        assert!(!decided(Some(&memo), &session.plan, class));
        let beaten = class.challengers[1];
        let report = create().tune_with_memo(options, Some(&mut memo)).unwrap();
        assert!(
            report
                .outcomes
                .iter()
                .any(|outcome| outcome.candidate == beaten),
            "the later search races {beaten:?}"
        );
        assert!(decided(Some(&memo), &session.plan, class));
        assert!(memo.deferred.is_empty());
        let own = memo.find_progress(&key, class).unwrap();
        assert!(own.selected == beaten || own.decided.contains(&beaten));
    }

    #[test]
    fn cached_tail_is_restored_even_when_no_new_classes_can_be_probed() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let a = graph.input("a", &[32, 32]);
        let b = graph.parameter("b", &[32, 32]);
        let c = graph.input("c", &[64, 64]);
        let d = graph.parameter("d", &[64, 64]);
        let small = graph.matmul(a, b);
        let large = graph.matmul(c, d);
        graph.set_outputs(vec![small, large]);
        let mut session = Session::with_context_opts(
            crate::compile::compile(&graph),
            gpu.clone(),
            crate::SessionOptions {
                coop: crate::CoopPolicy::Disabled,
                ..Default::default()
            },
        );
        let options = TuneOptions {
            max_classes: 0,
            max_time: Duration::ZERO,
            calibration: TuneCalibration::Measure,
            ..Default::default()
        };
        let (classes, _) = session.tune_classes(&options);
        let tail = classes.last().unwrap();
        let template = session.plan.dispatches[tail.members[0]].clone();
        let capabilities = gpu.capabilities();
        let selected = *tail
            .challengers
            .iter()
            .find(|&&tile| {
                !session
                    .pipelines
                    .map
                    .contains_key(&tile_variant(&template, tile, &capabilities))
            })
            .unwrap();
        let mut memo = KernelMemo::default();
        memo.bind(&gpu, &options, false);
        memo.record_progress(
            memo_key(&session.plan, tail),
            KernelProgress {
                selected,
                decided: tail.challengers.clone(),
            },
        );

        let before = session.pipelines.map.len();
        let report = session
            .tune_with_memo(options.clone(), Some(&mut memo))
            .unwrap();
        assert!(report.reused_classes.is_empty());
        assert_eq!(
            session.pipelines.map.len(),
            before,
            "zero budget must not compile"
        );
        assert_eq!(
            MatmulTile::selected(&session.plan.dispatches[tail.members[0]], None),
            Some(tail.initial)
        );

        session
            .pipelines
            .ensure_tune_tile(&gpu, &template, selected)
            .unwrap();
        let report = session.tune_with_memo(options, Some(&mut memo)).unwrap();
        assert_eq!(report.reused_classes, [(tail.key.clone(), selected)]);
        assert!(report.races.is_empty() && report.outcomes.is_empty());
        assert!(report.time_budget_exhausted && report.calibration_time.is_zero());
        assert_eq!(
            MatmulTile::selected(&session.plan.dispatches[tail.members[0]], None),
            Some(selected)
        );
    }

    #[test]
    fn memoized_kernel_winners_still_need_whole_program_timing() {
        use std::sync::{Arc, Mutex};

        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[33, 17]);
        let w = graph.parameter("w", &[17, 65]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let config = || {
            let mut cfg = crate::SessionConfig::inference_from_env_on(gpu.clone());
            cfg.tune = false;
            cfg.optimize.mode = crate::optimize::OptimizeMode::Off;
            cfg.runtime.coop = crate::CoopPolicy::Disabled;
            cfg.runtime.gpu_timing = false;
            cfg
        };
        let (ordinary, _) = crate::build(&graph, config());
        // Both strategies resume shared decisions in measure.rs's
        // `later_searches_resume_shared_kernel_decisions`; one suffices here.
        let tuning = TuneOptions {
            strategy: TuneStrategy::Race,
            calibration: TuneCalibration::Off,
            // The only class is completely decided below: replay must not
            // depend on a hardware-specific private race or any new probe.
            max_classes: 1,
            max_time: Duration::from_secs(10),
            sample_pairs: 4,
            ..Default::default()
        };
        let (classes, _) = ordinary.tune_classes(&tuning);
        assert_eq!(classes.len(), 1);
        let class = &classes[0];
        let selected = class.challengers[0];
        assert_ne!(selected, class.initial);
        let mut memo = KernelMemo::default();
        memo.bind(&gpu, &tuning, false);
        memo.record_progress(
            memo_key(&ordinary.plan, class),
            KernelProgress {
                selected,
                decided: class.challengers.clone(),
            },
        );
        let memo = Arc::new(Mutex::new(memo));
        let (mut session, report) = crate::train::build_measured(
            &graph,
            config(),
            crate::train::BuildSearchOptions {
                max_graphs: 1,
                max_programs: 2,
                // The search ends after its two programs. Its deadline only
                // bounds the kernel budget, which keeps about fifteen
                // incumbent steps for the comparison: on a loaded CI runner,
                // where every test shares one software GPU, 30 s can leave none,
                // and the memoized tile was never compiled to be restored.
                max_time: Duration::from_secs(300),
                // An intentionally unreachable whole-program gain makes
                // rejection independent of which valid tile was cached.
                min_improvement: 0.999999,
                warmup_runs: 1,
                warmup_time: Duration::ZERO,
                tuning,
                kernel_memo: Some(memo.clone()),
                ..Default::default()
            },
            |s, _| {
                s.set_input("x", &[0.25; 33 * 17]);
                s.set_parameter("w", &[0.125; 17 * 65]);
                Ok(())
            },
            |s| {
                if s.read_output(33 * 65).iter().all(|&v| v == 17.0 / 32.0) {
                    Ok(())
                } else {
                    Err("matmul mismatch".into())
                }
            },
        )
        .unwrap();
        assert_eq!(report.trials.len(), 2);
        assert!(report.trials[0].kernel_tuning.is_none());
        let challenger = &report.trials[1];
        let replay = challenger.kernel_tuning.as_ref().unwrap();
        assert_eq!(replay.reused_classes, [(class.key.clone(), selected)]);
        assert!(replay.races.is_empty() && replay.outcomes.is_empty());
        assert!(challenger.outcome.qualified);
        assert_eq!(challenger.outcome.baseline_ms.len(), 4);
        assert_eq!(challenger.outcome.candidate_ms.len(), 4);
        assert_eq!(challenger.outcome.decision, TuneDecision::KeepBaseline);
        assert_eq!(report.selected, 0);
        assert_eq!(session.plan(), ordinary.plan());
        // Rejecting a whole program does not erase useful private evidence.
        assert_eq!(memo.lock().unwrap().len(), 1);
        session.step();
        session.wait();
        assert!(
            session
                .read_output(33 * 65)
                .iter()
                .all(|&v| v == 17.0 / 32.0)
        );
    }

    #[test]
    fn pending_checks_and_disabled_searches_do_not_calibrate() {
        // A fresh context makes the cache assertions independent of test order.
        let gpu = std::sync::Arc::new(
            crate::init_gpu_context_with(crate::GpuOptions {
                timing: false,
                ..crate::GpuOptions::from_env()
            })
            .unwrap(),
        );
        let mut graph = crate::Graph::new();
        let a = graph.input("a", &[32, 32]);
        let b = graph.parameter("b", &[32, 32]);
        let y = graph.matmul(a, b);
        graph.set_outputs(vec![y]);
        let mut session = Session::with_context_opts(
            crate::compile::compile(&graph),
            gpu.clone(),
            crate::SessionOptions {
                coop: crate::CoopPolicy::Disabled,
                ..Default::default()
            },
        );
        let options = TuneOptions {
            strategy: TuneStrategy::Race,
            calibration: TuneCalibration::Measure,
            ..Default::default()
        };
        assert!(session.kernel_probes_pending(&options, None));
        assert!(super::super::calibration::cached_profile(&gpu, false).is_none());
        let before = session.dispatch_pipeline_keys();
        for strategy in [TuneStrategy::Race, TuneStrategy::Sequential] {
            let options = TuneOptions {
                strategy,
                ..options.clone()
            };
            for skip in [
                TuneOptions {
                    max_classes: 0,
                    ..options.clone()
                },
                TuneOptions {
                    max_time: Duration::ZERO,
                    ..options.clone()
                },
                TuneOptions {
                    max_scratch_bytes: 0,
                    ..options.clone()
                },
            ] {
                let report = session.tune_with(skip).unwrap();
                assert!(report.machine_profile.is_none());
                assert!(report.calibration_time.is_zero());
                assert!(super::super::calibration::cached_profile(&gpu, false).is_none());
                // Nothing is allocated or selected, and no comparison passes
                // its checks.
                assert_eq!(report.scratch.unwrap(), Default::default());
                assert_eq!(report.final_cleanup, None);
                assert_eq!(report.eligible_classes, 1);
                assert_eq!(before, session.dispatch_pipeline_keys());
                for outcome in &report.outcomes {
                    assert_eq!(outcome.decision, TuneDecision::ScratchLimit);
                    if strategy == TuneStrategy::Race {
                        continue;
                    }
                    let phases = outcome.phase_times.unwrap();
                    assert!(phases.preparation.unwrap() <= outcome.elapsed);
                    assert_eq!(phases.qualification, None);
                    assert_eq!(phases.warmup, None);
                    assert_eq!(phases.sampling, None);
                    assert_eq!(phases.cleanup, None);
                    let preparation = phases.preparation_breakdown.unwrap();
                    assert!(preparation.checks.is_some());
                    assert_eq!(preparation.buffers, None);
                    assert_eq!(preparation.staging, None);
                }
            }
        }
    }

    #[test]
    #[ignore = "GPU qualification of resumable private kernel searches"]
    fn kernel_memo_resumes_only_qualified_comparisons() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[33, 17]);
        let w = graph.parameter("w", &[17, 65]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let plan = crate::compile::compile(&graph);
        let create = || {
            Session::with_context_opts(
                plan.clone(),
                gpu.clone(),
                crate::SessionOptions {
                    coop: crate::CoopPolicy::Disabled,
                    ..Default::default()
                },
            )
        };
        let options = TuneOptions {
            max_time: Duration::from_secs(30),
            sample_pairs: 4,
            dispatches_per_sample: 16,
            target_sample_time: Some(Duration::from_nanos(1)),
            ..sequential_tuning()
        };
        let mut memo = KernelMemo::default();
        let first = create()
            .tune_with_memo(options.clone(), Some(&mut memo))
            .unwrap();
        assert!(first.outcomes.len() > 1);
        assert!(first.outcomes.iter().all(|o| o.qualified));
        assert!(!first.outcomes[0].scratch.as_ref().unwrap().baseline_reused);
        assert!(
            first.outcomes[1..]
                .iter()
                .all(|o| o.scratch.as_ref().unwrap().baseline_reused)
        );
        assert!(
            first
                .outcomes
                .iter()
                .all(|o| o.sample_repetitions == Some(1))
        );
        assert!(!first.time_budget_exhausted);
        assert_eq!(memo.len(), 1);
        let fresh = create();
        assert!(fresh.kernel_probes_pending(&options, None));
        assert!(!fresh.kernel_probes_pending(&options, Some(&memo)));
        drop(fresh);
        // Keep an actual qualified prefix, without timing-dependent sleeps or
        // an assumed GPU speed to interrupt the first search at this point.
        *memo.progress.values_mut().next().unwrap() = vec![KernelProgress {
            selected: first.outcomes[0].selected,
            decided: vec![first.outcomes[0].candidate],
        }];
        let mut session = create();
        assert!(session.kernel_probes_pending(&options, Some(&memo)));
        session.set_input("x", &[0.25; 33 * 17]);
        session.set_parameter("w", &[0.125; 17 * 65]);
        let skipped = session
            .tune_with_memo(
                TuneOptions {
                    max_time: Duration::ZERO,
                    ..options.clone()
                },
                Some(&mut memo),
            )
            .unwrap();
        assert!(skipped.outcomes.is_empty());
        let already_held = first.outcomes[0].selected == first.outcomes[0].initial;
        assert_eq!(skipped.reused_classes.len(), usize::from(already_held));
        assert_eq!(memo.progress.values().next().unwrap()[0].decided.len(), 1);
        let replayed = create()
            .tune_with_memo(
                TuneOptions {
                    max_classes: 0,
                    ..options.clone()
                },
                Some(&mut memo),
            )
            .unwrap();
        assert!(replayed.outcomes.is_empty());
        assert_eq!(replayed.reused_classes.len(), 1);
        assert_eq!(replayed.reused_classes[0].1, first.outcomes[0].selected);
        assert_eq!(memo.progress.values().next().unwrap()[0].decided.len(), 1);
        assert!(session.kernel_probes_pending(&options, Some(&memo)));
        let resumed = session
            .tune_with_memo(options.clone(), Some(&mut memo))
            .unwrap();
        assert_eq!(resumed.reused_classes.len(), 1);
        assert_eq!(resumed.outcomes.len(), first.outcomes.len() - 1);
        assert!(resumed.outcomes.iter().all(|o| o.qualified));
        assert!(
            !resumed.outcomes[0]
                .scratch
                .as_ref()
                .unwrap()
                .baseline_reused
        );
        assert_eq!(
            resumed
                .outcomes
                .iter()
                .map(|o| o.candidate)
                .collect::<Vec<_>>(),
            first.outcomes[1..]
                .iter()
                .map(|o| o.candidate)
                .collect::<Vec<_>>()
        );
        session.step();
        session.wait();
        assert!(
            session
                .read_output(33 * 65)
                .iter()
                .all(|&x| x == 17.0 / 32.0)
        );
        assert_eq!(session.read_params(&["w"])[0], [0.125; 17 * 65]);
    }

    #[test]
    fn int_dot_candidates_never_fall_back_or_change_arithmetic() {
        let shape = crate::codegen::GemvShape {
            threads: 64,
            reduction: crate::codegen::GemvReduction::Subgroup,
            bt_rows: 1,
            column_groups: 1,
        };
        let dispatch = Dispatch {
            shader: ShaderEntry::MatMulGemv,
            params: vec![1, 256, 16, 0],
            workgroups: [4, 1, 1],
            weight_format: crate::compile::WeightFormat::Q40,
            kernel: crate::compile::Kernel::Gemv {
                shape: crate::codegen::GemvShape::initial(crate::codegen::ShaderGroup::MatMulGemv),
                integer_dot: true,
            },
            input_buffers: vec![BufferRef(0), BufferRef(1)],
            output_buffer: BufferRef(2),
            ..Default::default()
        };
        assert!(matches!(
            Pipelines::key(&dispatch, &bg::Capabilities::default()),
            Variant::Gemv(ref code) if code.int_dot
        ));
        assert!(matches!(
            tile_variant(&dispatch, MatmulTile::Gemv(shape), &bg::Capabilities::default()),
            Variant::Gemv(ref code)
                if code.int_dot
                    && code.weights == crate::compile::WeightFormat::Q40
                    && code.shape == shape
        ));
        assert!(
            tile_module(
                &dispatch,
                MatmulTile::Gemv(shape),
                crate::codegen::MatmulKnobs::default(),
                &bg::Capabilities::default(),
            )
            .source
            .contains("dot_q4_q8_packed")
        );

        let ordinary = Dispatch {
            kernel: crate::compile::Kernel::Default,
            ..dispatch.clone()
        };
        assert!(matches!(
            Pipelines::key(&ordinary, &bg::Capabilities::default()),
            Variant::Gemv(ref code)
                if !code.int_dot && code.weights == crate::compile::WeightFormat::Q40
        ));
        // Activation quantization splits the tuning class.
        let a = TuneClass::from_dispatch(&ordinary, None).expect("ordinary Q4_0 GEMV");
        let b = TuneClass::from_dispatch(&dispatch, None).expect("int-dot Q4_0 GEMV");
        assert_eq!(
            (a.weight_format, a.m, a.n, a.k, &a.shader),
            (b.weight_format, b.m, b.n, b.k, &b.shader)
        );
        assert_ne!(a, b, "the two kernels would coalesce into one class");
        assert!(!a.gemv_int_dot && b.gemv_int_dot);
    }

    /// The grad-weight reference gathers along K; check it against a scatter
    /// from input coordinates on a strided, padded and a pointwise layer.
    #[test]
    fn grad_weight_reference_matches_independent_scatter() {
        for (params, pattern, index) in [
            ([1u32, 3, 224, 224, 64, 7, 7, 2, 3, 112, 112, 3], 0, 177),
            ([1u32, 256, 56, 56, 64, 1, 1, 1, 0, 56, 56, 0], 1, 6391),
        ] {
            let [batch, ci, h, w, co, kh, kw, stride, ph, oh, ow, pw] = params;
            let dispatch = Dispatch {
                shader: ShaderEntry::Conv2dGradWeightGemmSmall,
                input_buffers: vec![BufferRef(0), BufferRef(1)],
                output_buffer: BufferRef(2),
                params: params.to_vec(),
                workgroups: [(ci * kh * kw).div_ceil(32), co.div_ceil(32), 1],
                ..Default::default()
            };
            let class = TuneClass::from_dispatch(&dispatch, None).unwrap();
            let inputs = test_inputs(&class.buffer_sizes().unwrap(), pattern);
            let n = ci * kh * kw;
            let (channel_out, column) = (index / n, index % n);
            let (channel_in, ky, kx) = (column / (kh * kw), column / kw % kh, column % kw);
            let mut exact = 0.0f64;
            // Scatter from input coordinates, independently of the K gather.
            for b in 0..batch {
                for iy in 0..h {
                    for ix in 0..w {
                        let Some(y) = (iy + ph).checked_sub(ky) else {
                            continue;
                        };
                        let Some(x) = (ix + pw).checked_sub(kx) else {
                            continue;
                        };
                        if y % stride != 0
                            || x % stride != 0
                            || y / stride >= oh
                            || x / stride >= ow
                        {
                            continue;
                        }
                        let a = inputs[0][(((b * co + channel_out) * oh + y / stride) * ow
                            + x / stride) as usize];
                        let v = inputs[1][(((b * ci + channel_in) * h + iy) * w + ix) as usize];
                        exact += f64::from(a) * f64::from(v);
                    }
                }
            }
            assert_eq!(
                exact,
                reference_dot(&class, &inputs, channel_out as usize, column as usize)
            );
        }
    }

    #[test]
    fn scratch_bytes_count_staging_and_reuse_needs_the_same_size() {
        // The cap counts staging for the largest buffer and checks overflow.
        assert_eq!(
            scratch_bytes(&[4, 8, 12, 128]),
            Some(280 + ENCODER_SCRATCH_BYTES)
        );
        assert_eq!(scratch_bytes(&[usize::MAX, 4]), None);
        assert!(reuse_staging(12, 12));
        for (retained, requested) in [(0, 0), (0, 12), (12, 8), (8, 12)] {
            assert!(!reuse_staging(retained, requested));
        }
    }

    #[test]
    fn swap_preflight_checks_complete_layout_before_any_change() {
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[128, 512]);
        let w = graph.parameter("w", &[512, 512]);
        let h = graph.matmul(x, w);
        let y = graph.matmul(h, w);
        graph.set_outputs(vec![y]);
        let mut left = crate::compile::compile_with(&graph, &Default::default());
        super::super::select_variants(&mut left, None, false, false);
        let alias = crate::memplan::AliasPlan::identity(&left.buffers);
        let classes = collect_classes(&left, &alias, None, &bg::Capabilities::default()).0;
        let mut right = left.clone();
        for class in &classes {
            for &index in &class.members {
                MatmulTile::Scalar(crate::codegen::ScalarMatmulShape {
                    tile_size: 32,
                    tile_n: 0,
                    k_stage: 8,
                    interleave_columns: true,
                    unroll_k: false,
                    vector_fragments: false,
                })
                .apply(&mut right.dispatches[index], &class.key);
            }
        }
        let right_classes = collect_classes(&right, &alias, None, &bg::Capabilities::default()).0;
        let swaps = selection_swaps(
            &left.dispatches,
            &right.dispatches,
            &classes,
            &right_classes,
        )
        .unwrap();
        assert_eq!(swaps.len(), 2);
        let original_left = left.dispatches.clone();
        let mut invalid = right.dispatches.clone();
        invalid[1].origin.push(12345);
        assert!(selection_swaps(&left.dispatches, &invalid, &classes, &right_classes).is_err());
        invalid[1] = right.dispatches[1].clone();
        invalid[1].input_buffers.swap(0, 1);
        assert!(selection_swaps(&left.dispatches, &invalid, &classes, &right_classes).is_err());
        assert_eq!(left.dispatches, original_left);
        for swap in swaps {
            swap.right
                .apply(&mut left.dispatches[swap.index], &swap.class);
            swap.left
                .apply(&mut right.dispatches[swap.index], &swap.class);
        }
        assert_eq!(right.dispatches, original_left);
        assert!(
            selection_swaps(
                &left.dispatches,
                &right.dispatches[..1],
                &classes,
                &right_classes
            )
            .is_err()
        );

        // Native f32 tiles swap only under the precision and complete
        // geometry they were classified with.
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[32, 32]);
        let w = graph.parameter("w", &[32, 32]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let mut left = crate::compile::compile_with(&graph, &Default::default());
        super::super::select_variants(&mut left, None, false, false);
        let alias = crate::memplan::AliasPlan::identity(&left.buffers);
        for tile_size in [8, 16] {
            let config = crate::codegen::CoopConfig::square(tile_size, false);
            let reduced = crate::codegen::CoopConfig {
                use_f16_input: true,
                ..config
            };
            let classes =
                collect_classes(&left, &alias, Some(&config), &bg::Capabilities::default()).0;
            let mut right = left.clone();
            MatmulTile::CooperativeF32 { tile_size }
                .apply(&mut right.dispatches[0], &classes[0].key);
            let swaps_to = |right: &crate::compile::ExecutionPlan,
                            config: &crate::codegen::CoopConfig| {
                selection_swaps(
                    &left.dispatches,
                    &right.dispatches,
                    &classes,
                    &collect_classes(right, &alias, Some(config), &bg::Capabilities::default()).0,
                )
            };
            let swaps = swaps_to(&right, &config).unwrap();
            assert_eq!(swaps.len(), 1);
            let mut selected = left.dispatches[0].clone();
            swaps[0].right.apply(&mut selected, &swaps[0].class);
            assert_eq!(selected, right.dispatches[0]);
            assert!(selected.use_coop());
            assert!(swaps_to(&right, &reduced).is_err());
            right.dispatches[0].workgroups[0] += 1;
            assert!(swaps_to(&right, &config).is_err());
        }
    }

    #[test]
    #[ignore = "GPU state/crossover qualification; does not select winners by timing"]
    fn tuning_swap_keeps_distinct_training_states_and_next_updates() {
        for convolution in [false, true] {
            check_distinct_training_swap(convolution);
        }
    }

    fn check_distinct_training_swap(convolution: bool) {
        use crate::{CoopPolicy, SessionConfig, SessionOptions};
        let gpu = std::sync::Arc::new(
            crate::init_gpu_context_with(crate::GpuOptions::from_env()).unwrap(),
        );
        eprintln!("GPU: {}", gpu.device_information().device_name);
        let mut graph = crate::Graph::new();
        let input_len = if convolution {
            2 * 17 * 3 * 11
        } else {
            33 * 17
        };
        let x = graph.input(
            "x",
            &if convolution {
                vec![input_len]
            } else {
                vec![33, 17]
            },
        );
        let w = graph.parameter(
            "w",
            &if convolution {
                vec![17 * 65]
            } else {
                vec![17, 65]
            },
        );
        let y = if convolution {
            graph.conv2d_hw(x, w, 2, 17, 3, 11, 65, 1, 1, 1, 0, 0)
        } else {
            graph.matmul(x, w)
        };
        let loss = graph.mean_all(y);
        graph.set_outputs(vec![loss]);
        let make = |input: f32, steps: usize| {
            let (mut s, _) = crate::build(
                &graph,
                SessionConfig {
                    gpu: Some(gpu.clone()),
                    runtime: SessionOptions {
                        debug: true,
                        coop: CoopPolicy::Disabled,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            s.set_input("x", &vec![input; input_len]);
            s.set_parameter("w", &vec![0.125; 17 * 65]);
            s.set_adam(0.001, 0.9, 0.999, 1e-8);
            s.set_grad_clip_norm(0.05);
            s.set_grad_clip_every(3);
            s.set_grad_accumulate(2);
            for _ in 0..steps {
                s.step();
                s.wait();
            }
            s
        };
        let (mut a, mut a_control) = (make(0.25, 1), make(0.25, 1));
        let (mut b, mut b_control) = (make(-0.125, 2), make(-0.125, 2));
        let initial_parameters = a.read_params(&["w"]);
        let state = |s: &Session| {
            let mut values = vec![s.adam_step_count()];
            for (index, &bytes) in s.plan.buffers.iter().enumerate() {
                let mut data = vec![0.0; bytes / 4];
                s.read_buffer(BufferRef(index as u32), &mut data);
                values.extend(data.into_iter().map(f32::to_bits));
            }
            for (m, v) in s.read_adam_states(&["w"]) {
                values.extend(m.into_iter().chain(v).map(f32::to_bits));
            }
            values
        };
        let class = collect_classes(&b.plan, &b.alias, None, &bg::Capabilities::default())
            .0
            .remove(0);
        let alternative = if convolution {
            MatmulTile::SpecializedConv {
                tile_size: 32,
                k_tile: 16,
                interleave_columns: false,
            }
        } else {
            MatmulTile::Scalar(crate::codegen::ScalarMatmulShape {
                tile_size: 64,
                tile_n: 0,
                k_stage: 8,
                interleave_columns: true,
                unroll_k: false,
                vector_fragments: false,
            })
        };
        b.pipelines
            .ensure_tune_tile(&gpu, &b.plan.dispatches[class.members[0]], alternative)
            .unwrap();
        let pipeline_count = b.pipelines.map.len();
        b.pipelines
            .ensure_tune_tile(&gpu, &b.plan.dispatches[class.members[0]], alternative)
            .unwrap();
        assert_eq!(b.pipelines.map.len(), pipeline_count);
        for &index in &class.members {
            alternative.apply(&mut b.plan.dispatches[index], &class.key);
        }
        b.pipelines.discard_unused_convolutions(&b.plan, &b.gpu);
        b.pipelines.select(&b.plan.dispatches, &b.gpu);
        if convolution {
            assert!(b.pipelines.map.len() < pipeline_count);
        }
        let (a_keys, b_keys) = (a.dispatch_pipeline_keys(), b.dispatch_pipeline_keys());
        assert_ne!(a_keys, b_keys);
        for _ in 0..4 {
            let (before_a, before_b) = (state(&a), state(&b));
            assert_ne!(before_a, before_b);
            assert!(a.swap_tuning_with(&mut b).unwrap() > 0);
            assert_eq!(state(&a), before_a);
            assert_eq!(state(&b), before_b);
            for s in [&mut a, &mut b, &mut a_control, &mut b_control] {
                s.step();
                s.wait();
            }
            assert_eq!(state(&a), state(&a_control));
            assert_eq!(state(&b), state(&b_control));
        }
        assert_eq!(a.dispatch_pipeline_keys(), a_keys);
        assert_eq!(b.dispatch_pipeline_keys(), b_keys);
        assert_ne!(
            a.read_params(&["w"]),
            initial_parameters,
            "optimizer must make a real update"
        );
        let before = state(&a);
        b.plan.knobs.flash_ept_cap += 1;
        assert!(a.swap_tuning_with(&mut b).is_err());
        assert_eq!(state(&a), before);
        assert_eq!(a.dispatch_pipeline_keys(), a_keys);
    }

    #[test]
    fn reordered_sums_agree_up_to_the_largest_output() {
        let reference = [12.0, 3.0e-3, -7.5];
        // A cancelling element may move by more than its own magnitude.
        assert!(!outputs_agree(&reference, &[12.0, 3.04e-3, -7.5], 1.0));
        assert!(reordered_outputs_agree(
            &reference,
            &[12.0, 3.04e-3, -7.5],
            1.0
        ));
        // A wrong partition still shows, as do non-finite values and extents.
        assert!(!reordered_outputs_agree(
            &reference,
            &[12.0, 0.1, -7.5],
            1.0
        ));
        assert!(!reordered_outputs_agree(
            &reference,
            &[12.0, f32::NAN, -7.5],
            1.0
        ));
        assert!(!reordered_outputs_agree(&reference, &[12.0, 3.0e-3], 1.0));
    }

    #[test]
    fn split_products_retune_together_with_their_sums() {
        let config = crate::codegen::CoopConfig::square(16, false);
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[64, 2048]);
        let w = graph.parameter("w", &[2048, 256]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let mut plan = crate::compile::compile_with(&graph, &Default::default());
        super::super::select_variants(&mut plan, Some(&config), false, false);
        let crate::compile::Kernel::CooperativeTiled { shape, splits: 16 } =
            plan.dispatches[0].kernel
        else {
            panic!(
                "expected sixteen tiled partitions: {:?}",
                plan.dispatches[0]
            );
        };
        let alias = crate::memplan::AliasPlan::identity(&plan.buffers);
        let (classes, excluded) =
            collect_classes(&plan, &alias, Some(&config), &bg::Capabilities::default());
        assert_eq!((classes.len(), excluded), (1, 1));
        let class = &classes[0];
        assert!(class.key.split_k);
        assert_eq!(
            (&class.members[..], &class.reductions[..]),
            (&[0][..], &[1][..])
        );
        // Other shapes keep sixteen partitions; this shape tries fewer.
        let fewer = MatmulTile::CooperativeTiled { shape, splits: 4 };
        assert!(class.challengers.contains(&fewer));
        assert!(class.challengers.iter().all(|c| matches!(
            *c,
            MatmulTile::CooperativeTiled { splits, .. } if splits >= 2
        )));
        class.install(&mut plan.dispatches, fewer);
        assert_eq!(plan.dispatches[0].workgroups[2], 4);
        assert_eq!(plan.dispatches[1].params[0], 4);
        // The allocation still holds sixteen partitions.
        let classes = collect_classes(&plan, &alias, Some(&config), &bg::Capabilities::default()).0;
        assert!(
            classes[0]
                .challengers
                .contains(&MatmulTile::CooperativeTiled { shape, splits: 16 })
        );
        // A split whose sum disagrees is not tunable.
        plan.dispatches[1].params[0] = 16;
        assert!(
            collect_classes(&plan, &alias, Some(&config), &bg::Capabilities::default())
                .0
                .is_empty()
        );
    }

    #[test]
    fn phase_timer_records_partial_time_on_early_exit() {
        fn exit_early(elapsed: &mut Option<Duration>) -> Result<(), ()> {
            let _timer = PhaseTimer {
                start: Instant::now() - Duration::from_millis(10),
                elapsed,
            };
            Err(())
        }
        let mut elapsed = None;
        assert!(exit_early(&mut elapsed).is_err());
        assert!(elapsed.unwrap() >= Duration::from_millis(10));
        let first = elapsed.unwrap();
        assert!(exit_early(&mut elapsed).is_err());
        assert!(elapsed.unwrap() >= first + Duration::from_millis(10));
    }

    #[test]
    #[ignore = "GPU staging round-trip qualification, not a performance assertion"]
    fn tuning_staging_round_trips_all_bits_and_declared_extents() {
        let gpu = crate::reference::gpu::shared_context();
        // Every placement, across edge, rectangular and large shapes.
        for ((m, n, k), device_local) in [
            ((3, 7, 5), false),
            ((33, 65, 17), false),
            ((33, 65, 17), true),
            ((2048, 1000, 1), true),
        ] {
            let class = TuneClass {
                shader: ShaderEntry::MatMulAT,
                m,
                n,
                k,
                requires_full_precision: true,
                device_local: [device_local; 4],
                ..Default::default()
            };
            let mut sizes = class.buffer_sizes().unwrap();
            let output_index = sizes.len() - 1;
            sizes.push(17 * 4);
            let bytes = scratch_bytes(&sizes).unwrap();
            let patterns = [
                0,
                0x8000_0000,
                1,
                0x0080_0000,
                0x3f80_0000,
                0xbf80_0000,
                0x7f80_0000,
                0x7fc0_1234,
            ];
            let data: Vec<_> = (0..m as usize * n as usize)
                .map(|i| f32::from_bits(patterns[i % patterns.len()]))
                .collect();
            let mut staging = Staging::new(&gpu);
            let mut prep = TunePreparationTimes::default();
            let mut cleanup = None;
            let mut scratch = Scratch::new(
                &vec![device_local; sizes.len()],
                &sizes,
                (&class, output_index),
                bytes,
                &mut staging,
                &mut prep,
                &mut cleanup,
            );
            let mut times = TuneQualificationTimes::default();
            scratch.upload(output_index, &data, Some(&mut times));
            let read = scratch.read_output(&mut times);
            assert_eq!(read.len(), data.len());
            assert!(
                read.iter()
                    .zip(&data)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            for time in [
                times.upload_host_copy,
                times.upload_transfer,
                times.readback_transfer,
                times.readback_host_copy,
            ] {
                assert!(time.is_some_and(|time| !time.is_zero()));
            }
            assert_eq!(times.validation, None);
            assert_eq!(times.dispatch, None);
            let input = vec![0.375; sizes[0] / 4];
            scratch.upload(0, &input, Some(&mut times));
            scratch.poison_outputs(&sizes, &mut times);
            assert!(scratch.read_output(&mut times).iter().all(|v| v.is_nan()));
            assert!(
                scratch
                    .read_buffer(output_index + 1, 17, &mut times)
                    .iter()
                    .all(|v| v.is_nan())
            );
            assert_eq!(scratch.read_buffer(0, input.len(), &mut times), input);
            assert!(times.output_clear.is_some_and(|time| !time.is_zero()));
            drop(scratch);
            assert!(cleanup.is_some_and(|time| !time.is_zero()));
        }
    }

    #[test]
    fn scratch_limit_counts_all_buffers_without_encoder_allowance() {
        let binding = 16 << 20;
        let buffers = 4 * binding;
        let sizes = [binding; 3];
        assert_eq!(
            limited_scratch_bytes(&sizes, 0, buffers),
            Some(buffers + ENCODER_SCRATCH_BYTES)
        );
        assert_eq!(limited_scratch_bytes(&sizes, 0, buffers - 1), None);
        // Distinct representative weights are buffers too, unlike encoders.
        assert_eq!(limited_scratch_bytes(&sizes, binding, buffers), None);
        assert_eq!(
            limited_scratch_bytes(&sizes, binding, buffers + binding),
            Some(buffers + binding + ENCODER_SCRATCH_BYTES)
        );
        assert_eq!(limited_scratch_bytes(&[], 0, usize::MAX), None);
        assert_eq!(limited_scratch_bytes(&[usize::MAX, 4], 0, usize::MAX), None);
        assert_eq!(limited_scratch_bytes(&[4], usize::MAX, usize::MAX), None);
        // Even a fitting buffer budget cannot overflow the encoder reserve.
        assert_eq!(
            limited_scratch_bytes(&[1], usize::MAX - 2, usize::MAX),
            None
        );
    }

    #[test]
    #[ignore = "GPU exact-size reuse and early-return cleanup qualification"]
    fn staging_reuse_replaces_sizes_and_cleans_up_after_early_returns() {
        fn trial(
            staging: &mut Staging<'_>,
            m: u32,
            n: u32,
            stamp: u32,
            reuse_b: bool,
        ) -> Result<(), ()> {
            let class = TuneClass {
                m,
                n,
                k: 5,
                device_local: [true; 4],
                ..Default::default()
            };
            let sizes = class.buffer_sizes().unwrap();
            staging.discard_unmatched(*sizes.iter().max().unwrap());
            staging.discard_input_b(&class, sizes[1]);
            let mut prep = TunePreparationTimes::default();
            let mut cleanup = None;
            let result = (|| {
                let mut scratch = Scratch::new(
                    &vec![true; sizes.len()],
                    &sizes,
                    (&class, sizes.len() - 1),
                    scratch_bytes(&sizes).unwrap(),
                    staging,
                    &mut prep,
                    &mut cleanup,
                );
                let data: Vec<_> = (0..class.m * class.n)
                    .map(|i| f32::from_bits(0x7fc0_0000 | (stamp + i)))
                    .collect();
                let mut times = TuneQualificationTimes::default();
                let input_b: Vec<_> = (0..sizes[1] / 4)
                    .map(|i| ((m + n) as usize + i) as f32 / 32.0)
                    .collect();
                assert_eq!(scratch.input_b_reused, reuse_b);
                if !reuse_b {
                    scratch.upload(1, &input_b, Some(&mut times));
                }
                scratch.input_b_uploaded = true;
                assert_eq!(scratch.read_buffer(1, input_b.len(), &mut times), input_b);
                scratch.upload(sizes.len() - 1, &data, Some(&mut times));
                let read = scratch.read_output(&mut times);
                if read.len() == data.len()
                    && read
                        .iter()
                        .zip(data)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    return Err(());
                }
                panic!("stale or corrupted staging data");
            })();
            assert!(cleanup.is_some());
            result
        }
        let gpu = crate::reference::gpu::shared_context();
        let mut staging = Staging::new(&gpu);
        // Reuse both, keep the same-size staging but not another class's
        // B operand, then replace both for a larger size.
        for (index, (m, n)) in [(3, 7), (3, 7), (4, 7), (3, 65)].into_iter().enumerate() {
            assert!(trial(&mut staging, m, n, index as u32 * 1024, index == 1).is_err());
        }
        assert_eq!(staging.stats.staging_allocations, 2);
        assert_eq!(staging.stats.staging_reuses, 2);
        assert_eq!(staging.stats.input_b_allocations, 3);
        assert_eq!(staging.stats.input_b_reuses, 1);
        assert_eq!(
            staging.stats.peak_bytes,
            scratch_bytes(&[60, 1300, 780]).unwrap()
        );
        assert_eq!(staging.stats.retained_staging_bytes, 1300);
        staging.clear();
        assert_eq!(staging.stats.retained_staging_bytes, 0);
        assert_eq!(staging.stats.retained_input_bytes, 0);
        assert_eq!(
            staging.stats.input_b_allocations,
            staging.stats.input_b_releases
        );
        assert_eq!(
            staging.stats.staging_allocations,
            staging.stats.staging_releases
        );
    }

    /// Worked by hand rather than against the implementation. Every
    /// transposed-B entry, including the GEMV, reads B as `[N, K]` rows; an
    /// oracle that read the GEMV forward once failed correct kernels.
    #[test]
    fn reference_dots_match_independent_rectangular_example() {
        let mut class = TuneClass {
            m: 2,
            n: 2,
            k: 3,
            ..Default::default()
        };
        let normal = vec![
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
        ];
        let expected = [58.0, 64.0, 139.0, 154.0];
        for shader in [
            ShaderEntry::MatMul,
            ShaderEntry::MatMulAT,
            ShaderEntry::MatMulBT,
            ShaderEntry::MatMulGemvBT,
            ShaderEntry::FusedMatMulAdd,
            ShaderEntry::FusedMatMulATAdd,
            ShaderEntry::FusedMatMulBTAdd,
        ] {
            class.shader = shader;
            let mut inputs = normal.clone();
            if matches!(
                class.shader,
                ShaderEntry::MatMulAT | ShaderEntry::FusedMatMulATAdd
            ) {
                inputs[0] = vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
            }
            if matches!(
                class.shader,
                ShaderEntry::MatMulBT | ShaderEntry::MatMulGemvBT | ShaderEntry::FusedMatMulBTAdd
            ) {
                inputs[1] = vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0];
            }
            if class.has_addend() {
                inputs.push(vec![0.5; 4]);
            }
            for (index, &value) in expected.iter().enumerate() {
                assert_eq!(
                    reference_dot(&class, &inputs, index / 2, index % 2),
                    value + if class.has_addend() { 0.5 } else { 0.0 }
                );
            }
        }
    }

    #[test]
    fn repeated_classes_share_search_but_aliases_and_placements_do_not() {
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[33, 17]);
        let a = graph.parameter("a", &[17, 65]);
        let b = graph.parameter("b", &[17, 65]);
        let y = graph.matmul(x, a);
        let z = graph.matmul(x, b);
        graph.set_outputs(vec![y, z]);
        let mut plan = crate::compile::compile_with(
            &graph,
            &crate::CompileOptions {
                fuse_dispatches: false,
                ..Default::default()
            },
        );
        let mut alias = crate::memplan::AliasPlan::identity(&plan.buffers);
        let (classes, excluded) =
            collect_classes(&plan, &alias, None, &bg::Capabilities::default());
        assert_eq!(excluded, 0);
        assert_eq!(classes.len(), 1);
        assert_eq!(classes[0].members.len(), 2);
        // Two operands placed in one allocation are separate bindings while
        // their byte ranges stay apart.
        let input = plan.dispatches[0].input_buffers[0].0 as usize;
        let weight = plan.dispatches[0].input_buffers[1].0 as usize;
        alias.map[weight] = alias.map[input];
        alias.offsets[weight] = plan.buffers[input];
        alias.sizes[alias.map[input]] = plan.buffers[input] + plan.buffers[weight];
        let (classes, excluded) =
            collect_classes(&plan, &alias, None, &bg::Capabilities::default());
        assert_eq!((classes.len(), excluded), (1, 0));
        assert_eq!(classes[0].members.len(), 2);
        alias.offsets[weight] -= 4;
        assert_eq!(
            collect_classes(&plan, &alias, None, &bg::Capabilities::default()).1,
            1
        );
        alias = crate::memplan::AliasPlan::identity(&plan.buffers);
        alias.device_local[plan.dispatches[1].output_buffer.0 as usize] = true;
        assert_eq!(
            collect_classes(&plan, &alias, None, &bg::Capabilities::default())
                .0
                .len(),
            2
        );
        plan.dispatches[0].input_buffers[1] = plan.dispatches[0].output_buffer;
        assert_eq!(
            collect_classes(&plan, &alias, None, &bg::Capabilities::default()).1,
            1
        );
    }

    #[test]
    fn tuning_tiles_generate_valid_exact_binding_layouts() {
        use crate::compile::WeightFormat;
        for entry in [
            ShaderEntry::MatMul,
            ShaderEntry::FusedMatMulAdd,
            ShaderEntry::MatMulAT,
            ShaderEntry::MatMulBT,
            ShaderEntry::FusedMatMulATAdd,
            ShaderEntry::FusedMatMulBTAdd,
            ShaderEntry::Conv2dGemm,
            ShaderEntry::Conv2dGradInputGemm,
            ShaderEntry::Conv2dGradWeightGemm,
        ] {
            // One tile per generator path; each size, stage and column layout
            // appears at least once.
            let scalar = |tile_size, k_stage, interleave_columns| {
                MatmulTile::Scalar(crate::codegen::ScalarMatmulShape {
                    tile_size,
                    tile_n: 0,
                    k_stage,
                    interleave_columns,
                    unroll_k: false,
                    vector_fragments: false,
                })
            };
            let tiles = [
                MatmulTile::Tile32,
                MatmulTile::Tile64,
                MatmulTile::CooperativeF32 { tile_size: 8 },
                MatmulTile::CooperativeF32 { tile_size: 16 },
                MatmulTile::SpecializedConv {
                    tile_size: 32,
                    k_tile: 16,
                    interleave_columns: false,
                },
                MatmulTile::SpecializedConv {
                    tile_size: 64,
                    k_tile: 32,
                    interleave_columns: true,
                },
                scalar(32, 8, false),
                scalar(64, 16, true),
                scalar(32, 32, true),
            ];
            for (tile, format) in tiles.into_iter().flat_map(|tile| {
                [WeightFormat::F32, WeightFormat::F16]
                    .into_iter()
                    .filter(move |format| {
                        *format == WeightFormat::F32
                            || matches!(
                                tile,
                                MatmulTile::Scalar(_) | MatmulTile::Tile32 | MatmulTile::Tile64
                            )
                    })
                    .map(move |format| (tile, format))
            }) {
                let convolution = matches!(
                    entry,
                    ShaderEntry::Conv2dGemm
                        | ShaderEntry::Conv2dGradInputGemm
                        | ShaderEntry::Conv2dGradWeightGemm
                );
                let specialized = matches!(tile, MatmulTile::SpecializedConv { .. });
                if specialized && !convolution {
                    continue;
                }
                if convolution
                    && (tile.coop_config().is_some()
                        || matches!(tile, MatmulTile::Scalar(_))
                        || format != WeightFormat::F32)
                {
                    continue;
                }
                let dispatch = Dispatch {
                    shader: entry.clone(),
                    weight_format: format,
                    params: vec![2, 3, 7, 9, 5, 3, 2, 2, 0, 3, 5, 1],
                    ..Default::default()
                };
                if convolution && !specialized {
                    assert!(matches!(
                        tile_variant(&dispatch, tile, &bg::Capabilities::default()),
                        Variant::Conv(ref code)
                            if code.entry == tile.shader(&entry)
                                && matches!(
                                    code.implementation,
                                    crate::kernels::conv::CodeImpl::Scalar { params: None, .. }
                                )
                    ));
                }
                let mut module = tile_module(
                    &dispatch,
                    tile,
                    crate::codegen::MatmulKnobs::default(),
                    &bg::Capabilities::default(),
                );
                // Blade assigns resource bindings by ShaderData field name.
                // Assign distinct test bindings before full offline validation.
                for (index, (_, var)) in module.module.global_variables.iter_mut().enumerate() {
                    if matches!(
                        var.space,
                        naga::AddressSpace::Storage { .. } | naga::AddressSpace::Uniform
                    ) {
                        var.binding = Some(naga::ResourceBinding {
                            group: 0,
                            binding: index as u32,
                        });
                    }
                }
                let info = naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module.module)
                .unwrap();
                naga::back::spv::write_vec(
                    &module.module,
                    &info,
                    &naga::back::spv::Options::default(),
                    Some(&naga::back::spv::PipelineOptions {
                        shader_stage: naga::ShaderStage::Compute,
                        entry_point: entry.entry_point().to_owned(),
                    }),
                )
                .unwrap();
                assert!(
                    module
                        .module
                        .entry_points
                        .iter()
                        .any(|e| e.name == entry.entry_point())
                );
                let mut names: Vec<_> = module
                    .module
                    .global_variables
                    .iter()
                    .filter(|&(_, var)| var.binding.is_some())
                    .map(|(_, var)| var.name.as_deref().unwrap())
                    .collect();
                names.sort_unstable();
                let mut expected = match entry {
                    ShaderEntry::FusedMatMulAdd
                    | ShaderEntry::FusedMatMulATAdd
                    | ShaderEntry::FusedMatMulBTAdd => {
                        vec!["matrix_a", "matrix_b", "matrix_c", "params", "src"]
                    }
                    ShaderEntry::Conv2dGradInputGemm => vec!["dst", "grad_out", "params", "weight"],
                    ShaderEntry::Conv2dGradWeightGemm => vec!["dst", "grad_out", "params", "src"],
                    ShaderEntry::Conv2dGemm => vec!["dst", "params", "src", "weight"],
                    _ => vec!["matrix_a", "matrix_b", "matrix_c", "params"],
                };
                if specialized {
                    expected.retain(|&name| name != "params");
                }
                assert_eq!(names, expected);
            }
        }
    }

    #[test]
    fn synthetic_packed_weights_decode_to_comparable_scales() {
        let sizes = [32, 32, 16];
        for format in [
            crate::compile::WeightFormat::F32,
            crate::compile::WeightFormat::F16,
            crate::compile::WeightFormat::Q4K,
            crate::compile::WeightFormat::Q40,
        ] {
            let normal = prepared_inputs(&sizes, &sizes, 0, format);
            let tiny = prepared_inputs(&sizes, &sizes, 1, format);
            assert!(
                normal[1]
                    .iter()
                    .zip(&tiny[1])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "B must remain valid when only the activation pattern changes"
            );
            assert_ne!(normal[0], tiny[0]);
            let physical = [64, 64, 32];
            let mut reused = prepared_inputs(&sizes, &physical, 0, format);
            let pointers: Vec<_> = reused.iter().map(|input| input.as_ptr()).collect();
            for pattern in [1, 0, 1, 0] {
                update_input_pattern(&mut reused, &sizes, pattern);
                let expected = prepared_inputs(&sizes, &physical, pattern, format);
                for ((actual, expected), pointer) in reused.iter().zip(expected).zip(&pointers) {
                    assert_eq!(actual.as_ptr(), *pointer, "input allocation changed");
                    assert!(
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
        let raw = test_inputs(&sizes, 0);
        assert_eq!(
            prepared_inputs(&sizes, &sizes, 0, crate::compile::WeightFormat::F32),
            raw
        );
        assert_ne!(
            prepared_inputs(&sizes, &sizes, 0, crate::compile::WeightFormat::Q4K)[1],
            raw[1]
        );

        let mut data: Vec<f32> = (0..=u32::from(u16::MAX))
            .map(|low| f32::from_bits((low << 16) | low))
            .collect();
        let before = data.len();
        tame_block_scales(&mut data);
        assert_eq!(data.len(), before);
        let mut seen_negative = false;
        for (index, value) in data.iter().enumerate() {
            let bits = value.to_bits();
            for half in 0..2 {
                let part = (bits >> (16 * half)) as u16;
                let decoded = half::f16::from_bits(part).to_f32();
                assert!(
                    decoded.is_finite() && (0.25..4.0).contains(&decoded.abs()),
                    "pattern {index:#x} half {half} decoded to {decoded}"
                );
                seen_negative |= decoded < 0.0;
            }
        }
        // Signs survive, or every synthetic weight would be positive and a
        // sign error in a decoder could not show up as disagreement.
        assert!(seen_negative, "taming discarded the sign bit");

        // Mantissas survive too, so the payload keeps varying.
        let mantissas: std::collections::HashSet<u16> =
            data.iter().map(|v| (v.to_bits() as u16) & 0x03FF).collect();
        assert_eq!(mantissas.len(), 1024, "taming collapsed the mantissa");
    }

    #[test]
    fn typed_classes_keep_storage_and_arithmetic_in_the_search_key() {
        use crate::{DType, codegen::MatrixTypes, compile::Kernel};
        let mut keys = Vec::new();
        for multiply in [DType::F32, DType::F16, DType::BF16] {
            let storages: &[DType] = if multiply == DType::F32 {
                &[DType::F32]
            } else {
                &[DType::F32, multiply]
            };
            for &storage in storages {
                let types = MatrixTypes {
                    a: storage,
                    b: storage,
                    multiply,
                    output: DType::F32,
                };
                let dispatch = Dispatch {
                    shader: ShaderEntry::MatMulBT,
                    kernel: Kernel::CooperativeTyped {
                        types,
                        splits: 4,
                        specialize: false,
                    },
                    input_buffers: vec![BufferRef(0), BufferRef(1)],
                    output_buffer: BufferRef(2),
                    params: vec![3, 5, 1031, 0],
                    workgroups: [1, 1, 4],
                    ..Default::default()
                };
                let mut class = TuneClass::from_dispatch(&dispatch, None).unwrap();
                assert_eq!(class.matrix_types, Some(types));
                class.binding_bytes = class.buffer_sizes().unwrap();
                // The compiled partial buffer holds four partitions.
                *class.binding_bytes.last_mut().unwrap() *= 4;
                assert_eq!(
                    class.challengers(
                        MatmulTile::CooperativeChecked {
                            splits: 4,
                            specialize: false
                        },
                        None,
                        &[]
                    ),
                    vec![MatmulTile::CooperativeChecked {
                        splits: 2,
                        specialize: false
                    }]
                );
                assert!(!MatmulTile::Tile32.fits(&class));
                let mut locked = dispatch.clone();
                locked.schedule_locked = true;
                assert!(TuneClass::from_dispatch(&locked, None).is_none());
                for pattern in [0, 1] {
                    let scratch_sizes: Vec<_> = class
                        .binding_bytes
                        .iter()
                        .map(|bytes| bytes.next_multiple_of(4))
                        .collect();
                    let inputs = typed_inputs(&class, types, pattern, &scratch_sizes);
                    assert_eq!(inputs[0].len() * 4, scratch_sizes[0]);
                    assert!(read_typed(&inputs[0], 3 * 1031 - 1, storage).is_finite());
                    let output: Vec<_> = (0..15)
                        .map(|i| reference_dot(&class, &inputs, i / 5, i % 5) as f32)
                        .collect();
                    let scale = if pattern == 0 {
                        1.0
                    } else {
                        small_pattern_scale(&class)
                    };
                    assert!(qualify_output(&class, &inputs, &output, scale));
                    assert!(!qualify_output(&class, &inputs, &[0.0; 15], scale));
                }
                assert!(!keys.contains(&class), "{types:?}");
                keys.push(class);
            }
        }
        // An ordinary product of the same extents is a different class.
        let mut ordinary = keys[0].clone();
        ordinary.matrix_types = None;
        assert!(!keys.contains(&ordinary));
    }

    /// An unsplit typed product outranks the ordinary one by FLOPs but has no
    /// partition candidate. A class limit of one must still reach the
    /// ordinary product.
    fn mixed_typed_and_ordinary_plan() -> crate::compile::ExecutionPlan {
        let mut graph = crate::Graph::new();
        let a = graph.input("a", &[512, 512]);
        let b = graph.parameter("b", &[512, 512]);
        let (a, b) = (graph.to_bf16(a), graph.to_bf16(b));
        let typed = graph.matmul(a, b);
        let x = graph.input("x", &[33, 17]);
        let w = graph.parameter("w", &[17, 65]);
        let ordinary = graph.matmul(x, w);
        graph.set_outputs(vec![typed, ordinary]);
        let mut plan = crate::compile::compile(&graph);
        crate::compile::schedule_dispatches(&mut plan, false, false);
        plan
    }

    #[test]
    fn classes_without_challengers_do_not_take_class_slots() {
        let plan = mixed_typed_and_ordinary_plan();
        let alias = crate::memplan::plan_no_alias(&plan, &plan.groups, None);
        let (mut classes, _) = collect_classes(&plan, &alias, None, &bg::Capabilities::default());
        assert_eq!(classes.len(), 2);
        assert!(classes[0].key.matrix_types.is_some());
        assert!(
            classes[0]
                .challengers
                .iter()
                .all(|tile| matches!(tile, MatmulTile::CooperativeWorkgroup { .. }))
        );
        let left_out = retain_tunable_classes(
            &mut classes,
            &crate::tune::TuneScope::default(),
            &Default::default(),
        );
        assert_eq!(left_out, 1);
        assert_eq!(classes.len(), 1);
        assert_eq!(classes[0].key.matrix_types, None);
        assert!(!classes[0].challengers.is_empty());
    }

    #[test]
    fn compiled_typed_bindings_keep_logical_halfword_extents() {
        let mut graph = crate::Graph::new();
        let a = graph.parameter_f16("a", &[33, 1031]);
        let b = graph.parameter_f16("b", &[1031, 65]);
        let y = graph.matmul(a, b);
        graph.set_outputs(vec![y]);
        let mut plan = crate::compile::compile(&graph);
        crate::compile::schedule_dispatches(&mut plan, false, false);
        let alias = crate::memplan::plan_no_alias(&plan, &plan.groups, None);
        let (classes, _) = collect_classes(&plan, &alias, None, &bg::Capabilities::default());
        assert_eq!(classes.len(), 1);
        // 33 * 1031 halfwords is not a whole number of words.
        assert_eq!(
            classes[0].key.binding_bytes[..2],
            [33 * 1031 * 2, 1031 * 65 * 2]
        );
        // The four compiled partitions bound the partial buffer.
        assert_eq!(
            classes[0].challengers,
            [MatmulTile::CooperativeChecked {
                splits: 2,
                specialize: false
            }]
        );
        assert_eq!(classes[0].reductions.len(), 1);
    }

    #[test]
    fn reduction_cancellation_keeps_tiny_gradients_and_error_bounds() {
        // A 12,544-term ResNet dW dot on B570 and RTX 5070. Its individual
        // relative error is 4.6e-4 despite a sampled relative L2 error of 2.2e-6.
        for scale in [1.0, 1e-12] {
            let reference = [10.0 * scale, 0.18024646321934412 * scale];
            let actual = [(10.0 * scale) as f32, (0.18016386032104492 * scale) as f32];
            let agrees = |actual: [f32; 2]| {
                qualify_reference(reference.into_iter().zip(actual), scale).is_ok()
            };
            assert!(!close(reference[1], actual[1], scale));
            assert!(agrees(actual));
            assert!(!agrees([0.0; 2]));
            assert!(!agrees([actual[1], actual[0]]));
            assert!(!agrees([(10.01 * scale) as f32, actual[1]]));
            assert!(!agrees([f32::NAN, actual[1]]));
            // Each error passes the maximum bound, but together they exceed L2.
            assert!(!agrees([
                actual[0] + (0.0018 * scale) as f32,
                actual[1] + (0.0018 * scale) as f32,
            ]));
        }
    }

    #[test]
    fn matrix_and_weight_references_accept_f32_cancellation() {
        let k = 8192;
        for convolution in [false, true] {
            let dispatch = Dispatch {
                workgroups: [1, 1, 1],
                shader: if convolution {
                    ShaderEntry::Conv2dGradWeightGemm
                } else {
                    ShaderEntry::MatMulAT
                },
                input_buffers: vec![BufferRef(0), BufferRef(1)],
                output_buffer: BufferRef(2),
                params: if convolution {
                    vec![1, 2, 1, k as u32, 1, 1, 1, 1, 0, 1, k as u32, 0]
                } else {
                    vec![1, 2, k as u32, 0]
                },
                ..Default::default()
            };
            let class = TuneClass::from_dispatch(&dispatch, None).unwrap();
            let offset = |inner, col| {
                if convolution {
                    col * k + inner
                } else {
                    inner * 2 + col
                }
            };
            for scale in [1.0, 1e-12] {
                let mut inputs = vec![vec![scale as f32; k], vec![0.0; 2 * k]];
                for inner in 0..k {
                    let position = inner % (k / 2);
                    inputs[1][offset(inner, 0)] = if position == 0 { 10.0 } else { 0.0 };
                    inputs[1][offset(inner, 1)] = match position {
                        0 => 1.0,
                        last if last == k / 2 - 1 => -1.0,
                        _ => 1e-6,
                    };
                }
                let mut actual = [0.0f32; 2];
                for inner in 0..k {
                    for col in 0..2 {
                        actual[col] += inputs[0][inner] * inputs[1][offset(inner, col)];
                    }
                }
                assert!(qualify_output(&class, &inputs, &actual, scale));
            }
        }
    }

    #[test]
    fn reference_qualification_checks_layout_and_tiny_operands() {
        // Layouts are checked against independent examples above; this checks
        // qualification itself, with an addend and a transposed operand.
        let class = TuneClass {
            shader: ShaderEntry::FusedMatMulATAdd,
            m: 3,
            n: 5,
            k: 7,
            requires_full_precision: true,
            ..Default::default()
        };
        let sizes = class.buffer_sizes().unwrap();
        for pattern in 0..2 {
            let inputs = test_inputs(&sizes, pattern);
            let output: Vec<_> = (0..15)
                .map(|i| reference_dot(&class, &inputs, i / 5, i % 5) as f32)
                .collect();
            let scale = if pattern == 0 { 1.0 } else { 1.0e-12 };
            assert!(qualify_output(&class, &inputs, &output, scale));
            assert!(!qualify_output(&class, &inputs, &[0.0; 15], scale));
            assert!(!qualify_output(&class, &inputs, &[f32::NAN; 15], scale));
            let mut corrupt = output.clone();
            corrupt[14] += scale as f32;
            assert!(!outputs_agree(&output, &corrupt, scale));
            assert!(!qualify_output(&class, &inputs, &corrupt, scale));
        }
    }

    #[test]
    fn reference_dot_evaluates_unary_epilogue() {
        use crate::schedule::{PointwiseDAG, Pw};
        let relu = PointwiseDAG {
            n_inputs: 1,
            ops: vec![Pw::LoadInput(0), Pw::Relu(0)],
            output: 1,
        };
        let class = TuneClass {
            shader: ShaderEntry::MatMul,
            m: 16,
            n: 16,
            k: 32,
            epilogue: Some(relu),
            ..Default::default()
        };
        let sizes = class.buffer_sizes().unwrap();
        let inputs = test_inputs(&sizes, 0);
        let raw_class = TuneClass {
            epilogue: None,
            ..class.clone()
        };
        let mut saw_negative_raw = false;
        let mut output = Vec::with_capacity(16 * 16);
        for row in 0..16 {
            for col in 0..16 {
                let raw = reference_dot(&raw_class, &inputs, row, col);
                if raw < 0.0 {
                    saw_negative_raw = true;
                }
                let expected = raw.max(0.0);
                assert_eq!(reference_dot(&class, &inputs, row, col), expected);
                output.push(expected as f32);
            }
        }
        assert!(saw_negative_raw, "test pattern must exercise negative dots");
        assert!(qualify_output(&class, &inputs, &output, 1.0));
        // Raw (un-ReLU'd) output must NOT qualify against the ReLU epilogue.
        let raw_output: Vec<f32> = (0..16 * 16)
            .map(|i| reference_dot(&raw_class, &inputs, i / 16, i % 16) as f32)
            .collect();
        assert!(!qualify_output(&class, &inputs, &raw_output, 1.0));
    }

    #[test]
    fn subgroup_requirement_metadata_covers_gemv_winograd_attention_and_coop() {
        use crate::codegen::{
            FlashAttentionShape, GemvReduction, GemvShape, MatrixTypes, ShaderGroup,
            SubgroupRequirement, WorkgroupMatmulShape,
        };
        use crate::compile::WeightFormat;
        use crate::runtime::required_full_subgroup_size;
        let fixed_caps = bg::Capabilities {
            subgroup_size: 32,
            full_subgroups: Some(bg::FullSubgroups {
                min_size: 32,
                max_size: 32,
                max_workgroup_subgroups: 32,
            }),
            ..Default::default()
        };
        let variable_caps = bg::Capabilities {
            subgroup_size: 32,
            full_subgroups: Some(bg::FullSubgroups {
                min_size: 16,
                max_size: 32,
                max_workgroup_subgroups: 64,
            }),
            ..Default::default()
        };

        let assert_dynamic_subgroup_matches_wg = |name: &str, m: &crate::codegen::ShaderModule| {
            let req = m
                .subgroup
                .unwrap_or_else(|| panic!("{name}: expected SubgroupRequirement"));
            assert_eq!(req.size, 0, "{name}: expected dynamic subgroup size (0)");
            assert_eq!(
                req.workgroup_size, m.module.entry_points[0].workgroup_size,
                "{name}: declared SubgroupRequirement workgroup_size must match WGSL @workgroup_size"
            );
            assert_eq!(
                required_full_subgroup_size(&fixed_caps, m.subgroup),
                Ok(Some(32)),
                "{name}: expected full_subgroup_size 32 on fixed-width device"
            );
            assert_eq!(
                required_full_subgroup_size(&variable_caps, m.subgroup),
                Ok(None),
                "{name}: dynamic subgroup shader must not pin SIMD width on variable-width device"
            );
        };

        // Subgroup GEMV carries explicit [threads * column_groups, 1, 1].
        let sg_gemv = GemvShape {
            threads: 128,
            column_groups: 1,
            reduction: GemvReduction::Subgroup,
            ..GemvShape::initial(ShaderGroup::MatMulGemv)
        };
        let m_sg = crate::codegen::generate_module_gemv(
            ShaderGroup::MatMulGemv,
            WeightFormat::F32,
            sg_gemv,
        );
        assert_eq!(
            m_sg.subgroup,
            Some(SubgroupRequirement {
                size: 0,
                workgroup_size: [128, 1, 1],
            })
        );
        assert_dynamic_subgroup_matches_wg("gemv_subgroup", &m_sg);

        // Tree GEMV does not request full subgroups.
        let tree_gemv = GemvShape {
            reduction: GemvReduction::Tree,
            ..sg_gemv
        };
        let m_tree = crate::codegen::generate_module_gemv(
            ShaderGroup::MatMulGemv,
            WeightFormat::F32,
            tree_gemv,
        );
        assert_eq!(m_tree.subgroup, None);
        assert_eq!(
            required_full_subgroup_size(&fixed_caps, m_tree.subgroup),
            Ok(None)
        );

        // Subgroup-tiled Winograd matmul hardcodes its subgroup width (32) and
        // pins it on both fixed- and variable-width devices.
        let m_wino =
            crate::codegen::winograd::matmul(crate::DType::F16, [16, 16, 16], [32, 32], 32);
        let wino_req = m_wino
            .subgroup
            .expect("winograd_matmul: expected SubgroupRequirement");
        assert_eq!(wino_req.size, 32);
        assert_eq!(
            wino_req.workgroup_size,
            m_wino.module.entry_points[0].workgroup_size
        );
        assert_eq!(
            required_full_subgroup_size(&fixed_caps, m_wino.subgroup),
            Ok(Some(32))
        );
        assert_eq!(
            required_full_subgroup_size(&variable_caps, m_wino.subgroup),
            Ok(Some(32))
        );

        // Dynamic subgroup shaders (CoopTyped, FlashAttention forward/backward,
        // LayerNormSubgroup) match their WGSL @workgroup_size and avoid forcing
        // SIMD32 on variable-width GPUs.
        let m_typed = crate::codegen::generate_module_coop_typed_with_subgroup(
            ShaderGroup::MatMul,
            MatrixTypes::BF16,
            [16, 16, 16],
            Default::default(),
            32,
        );
        assert_dynamic_subgroup_matches_wg("coop_typed", &m_typed);

        let m_flash_sg = crate::codegen::generate_flash_attention_module_for_device(
            64,
            16,
            FlashAttentionShape::default(),
            false,
            true,
        );
        assert_dynamic_subgroup_matches_wg("flash_attention_subgroup", &m_flash_sg);

        let m_flash_grad = crate::codegen::generate_flash_grad_module(
            crate::kernels::attention_grad::Part::KV,
            64,
            16,
            32,
            128,
            false,
        );
        assert_dynamic_subgroup_matches_wg("flash_grad_kv_subgroup", &m_flash_grad);

        let m_flash_tree = crate::codegen::generate_flash_attention_module_for_device(
            64,
            16,
            FlashAttentionShape::default(),
            false,
            false,
        );
        assert_eq!(m_flash_tree.subgroup, None);

        let m_ln = crate::codegen::generate_layer_norm_subgroup();
        assert_dynamic_subgroup_matches_wg("layer_norm_subgroup", &m_ln);

        // Pinned subgroup-tiled matmul (`req.size == 16`) still pins 16 even on
        // variable-width devices (`min_size=16, max_size=32`).
        let sg_shape = WorkgroupMatmulShape {
            rows: 64,
            columns: 64,
            k_stage: 32,
            threads: 128,
            stage_operands: false,
            subgroup_rows: 2,
            prefetch: false,
        };
        let m_pinned = crate::codegen::generate_workgroup_matmul_for_device(
            ShaderGroup::MatMul,
            sg_shape,
            MatrixTypes::F32_AS_F16,
            [8, 16, 16],
            16,
            false,
            None,
            None,
        );
        let req = m_pinned
            .subgroup
            .expect("subgroup-matmul must declare pinned SubgroupRequirement");
        assert_eq!(req.size, 16);
        assert_eq!(
            req.workgroup_size,
            m_pinned.module.entry_points[0].workgroup_size
        );
        assert_eq!(
            required_full_subgroup_size(&variable_caps, m_pinned.subgroup),
            Ok(Some(16))
        );

        // An exact subgroup requirement that the device cannot pin and does not
        // natively run at fixed width must be rejected rather than silently
        // running with the wrong subgroup count.
        let lavapipe_8_caps = bg::Capabilities {
            subgroup_size: 8,
            full_subgroups: Some(bg::FullSubgroups {
                min_size: 8,
                max_size: 8,
                max_workgroup_subgroups: 128,
            }),
            ..Default::default()
        };
        assert!(
            required_full_subgroup_size(&lavapipe_8_caps, m_wino.subgroup).is_err(),
            "32-lane pinned shader must be rejected on an 8-lane device"
        );
        let unpinned_fixed_32_caps = bg::Capabilities {
            subgroup_size: 32,
            full_subgroups: None,
            ..Default::default()
        };
        assert_eq!(
            required_full_subgroup_size(&unpinned_fixed_32_caps, m_wino.subgroup),
            Ok(None)
        );
        // Backends that do not report subgroup capabilities (e.g. Metal) report
        // `subgroup_size == 0` and `full_subgroups == None`.
        let metal_unreported_caps = bg::Capabilities {
            subgroup_size: 0,
            full_subgroups: None,
            ..Default::default()
        };
        assert_eq!(
            required_full_subgroup_size(&metal_unreported_caps, m_wino.subgroup),
            Ok(None)
        );
        let req_64 = Some(SubgroupRequirement {
            size: 64,
            workgroup_size: [256, 1, 1],
        });
        assert!(
            required_full_subgroup_size(&variable_caps, req_64).is_err(),
            "64-lane pinned shader must be rejected on a [16, 32] variable-width device"
        );
    }

    #[test]
    fn fused_tuning_candidates_rewire_and_validate_with_naga() {
        use crate::Graph;
        use crate::compile::{compile, lower};

        let validate_wgsl = |source: &str, label: &str| {
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| {
                panic!("{label}: WGSL parse error:\n{}", e.emit_to_string(source))
            });
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all() ^ naga::valid::ValidationFlags::BINDINGS,
                naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: WGSL validation error: {e}"));
        };

        let caps = bg::Capabilities {
            subgroup_size: 32,
            max_compute_shared_memory_size: 32 * 1024,
            ..Default::default()
        };

        // 1. Decode RmsNorm -> GEMV + dynamic RoPE + CacheWriteRow (shared kv_pos).
        let mut g_gemv = Graph::new();
        let x = g_gemv.input("x", &[1, 64]);
        let wn = g_gemv.parameter("wn", &[64]);
        let w = g_gemv.parameter("w", &[64, 128]);
        let cache = g_gemv.parameter("cache", &[16, 128]);
        let pos = g_gemv.input_u32("pos", &[1]);
        let norm = g_gemv.rms_norm(x, wn, 1e-5);
        let proj = g_gemv.matmul(norm, w);
        let rot = g_gemv.rope_dynamic_offset(proj, 10_000.0, pos, 64);
        let updated = g_gemv.cache_write(rot, cache, pos);
        g_gemv.set_outputs(vec![updated]);

        // 2. Decode SwiGLUConcat -> GEMV + residual Add.
        let mut g_swiglu = Graph::new();
        let x2 = g_swiglu.input("x", &[1, 128]);
        let w2 = g_swiglu.parameter("w", &[64, 64]);
        let res = g_swiglu.input("res", &[1, 64]);
        let gate = g_swiglu.swiglu_concat(x2);
        let down = g_swiglu.matmul(gate, w2);
        let out2 = g_swiglu.add(down, res);
        g_swiglu.set_outputs(vec![out2]);

        // 3. Forward Conv2d + Bias + ReLU.
        let mut g_conv = Graph::new();
        let img = g_conv.input("img", &[16 * 16 * 16]);
        let filt = g_conv.parameter("filt", &[32 * 16 * 9]);
        let bias = g_conv.parameter("bias", &[32]);
        let c = g_conv.conv2d(img, filt, 1, 16, 16, 16, 32, 3, 3, 1, 1);
        let cb = g_conv.add_per_channel(c, bias, 32, 16 * 16);
        let ca = g_conv.relu(cb);
        g_conv.set_outputs(vec![ca]);

        // 4. Dense MatMul + Bias + ReLU.
        let mut g_mm = Graph::new();
        let a = g_mm.input("a", &[128, 64]);
        let b = g_mm.parameter("b", &[64, 128]);
        let bm = g_mm.parameter("bm", &[128]);
        let mm = g_mm.matmul(a, b);
        let mmb = g_mm.bias_add(mm, bm);
        let mma = g_mm.relu(mmb);
        g_mm.set_outputs(vec![mma]);

        for (name, graph) in [
            ("gemv_rmsnorm_rope_cache", g_gemv),
            ("gemv_swiglu_residual", g_swiglu),
            ("conv_bias_relu", g_conv),
            ("matmul_bias_relu", g_mm),
        ] {
            let mut plan = compile(&graph);
            lower::select_variants(&mut plan, None, true, false);
            let alias = crate::memplan::AliasPlan::identity(&plan.buffers);
            let (classes, _) = collect_classes(&plan, &alias, None, &caps);
            assert!(
                !classes.is_empty(),
                "{name}: expected fused dispatch to produce a tunable class"
            );
            for class in &classes {
                assert!(
                    class.key.has_modifiers(),
                    "{name}: expected fused modifier slot on TuneClass"
                );
                assert!(
                    !class.challengers.is_empty(),
                    "{name}: expected at least one legal challenger"
                );
                let sample_tiles: Vec<MatmulTile> = std::iter::once(class.initial)
                    .chain(class.challengers.iter().copied().take(8))
                    .collect();
                let prepared =
                    prepare_comparison(class, &plan.dispatches[class.members[0]], &sample_tiles);
                if name == "gemv_rmsnorm_rope_cache" {
                    assert_eq!(
                        prepared.u32_bindings.len(),
                        1,
                        "shared kv_pos between RoPE and CacheWriteRow must deduplicate to one u32 binding"
                    );
                    assert_eq!(prepared.u32_bindings[0].1, 16);
                }
                let mut inputs = Vec::new();
                class_inputs(
                    &mut inputs,
                    class,
                    &prepared.logical_sizes,
                    &prepared.sizes,
                    &prepared.u32_bindings,
                    0,
                );
                assert_eq!(inputs.len(), prepared.output_index);
                for (seq, &tile) in prepared.sequences.iter().zip(&sample_tiles) {
                    let module =
                        tile_module(&seq[0], tile, crate::codegen::MatmulKnobs::default(), &caps);
                    validate_wgsl(&module.source, &format!("{name}:{tile:?}"));
                }
            }
        }
    }
}
