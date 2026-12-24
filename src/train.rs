use crate::{
    autodiff, cache, compile,
    data::DataLoader,
    graph::Graph,
    optimize,
    runtime::{self, Session},
};
use std::{path::Path, sync::Arc};

mod search;
pub use search::{
    BuildSearchOptions, BuildSearchReport, BuildSearchTrial, build_measured,
    build_measured_with_inputs,
};

/// Optimizer selection.
#[derive(Clone, Debug)]
pub enum Optimizer {
    /// Stochastic gradient descent.
    Sgd { learning_rate: f32 },
    /// Adam optimizer.
    Adam {
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
    },
}

impl Optimizer {
    /// SGD with the given learning rate.
    pub fn sgd(lr: f32) -> Self {
        Self::Sgd { learning_rate: lr }
    }

    /// Adam with standard defaults (beta1=0.9, beta2=0.999, eps=1e-8).
    pub fn adam(lr: f32) -> Self {
        Self::Adam {
            learning_rate: lr,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        }
    }
}

impl Default for Optimizer {
    fn default() -> Self {
        Self::Sgd {
            learning_rate: 0.01,
        }
    }
}

/// Configuration for training.
///
/// Per-step input binding is driven entirely by the [`DataLoader`]:
/// every named stream returned by `Batch::tensors` is forwarded to
/// `Session::set_input(name, …)`. The graph must declare an input of
/// the same name (and matching shape) for each stream.
pub struct TrainConfig {
    /// Optimizer to use (SGD or Adam).
    pub optimizer: Optimizer,
    /// Print loss every `log_interval` steps. 0 disables step logging.
    pub log_interval: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            optimizer: Optimizer::default(),
            log_interval: 100,
        }
    }
}

/// Per-step training metrics passed to [`MetricCallback::on_step`].
#[derive(Clone, Debug)]
pub struct StepMetrics {
    pub epoch: usize,
    pub step: usize,
    pub loss: f32,
}

/// Callback for training events.
pub trait MetricCallback {
    fn on_step(&mut self, _metrics: &StepMetrics) {}
    fn on_epoch(&mut self, _stats: &EpochStats) {}
}

/// Collects per-step loss values for later analysis or plotting.
#[derive(Default)]
pub struct LossHistory {
    pub losses: Vec<f32>,
}

impl MetricCallback for LossHistory {
    fn on_step(&mut self, m: &StepMetrics) {
        self.losses.push(m.loss);
    }
}

/// Per-epoch training statistics.
#[derive(Clone, Debug)]
pub struct EpochStats {
    pub epoch: usize,
    pub avg_loss: f32,
    pub steps: usize,
}

/// Accumulated training history returned by [`Trainer::train`].
#[derive(Clone, Debug, Default)]
pub struct TrainHistory {
    pub epochs: Vec<EpochStats>,
}

impl TrainHistory {
    /// Final average loss (from the last epoch), or `None` if no epochs ran.
    pub fn final_loss(&self) -> Option<f32> {
        self.epochs.last().map(|e| e.avg_loss)
    }
}

/// Drives the training loop over a [`Session`] and [`DataLoader`].
///
/// Runs batches and optimizer updates, with configurable logging and loss tracking.
pub struct Trainer {
    session: Session,
    config: TrainConfig,
}

impl Trainer {
    pub fn new(session: Session, config: TrainConfig) -> Self {
        Self { session, config }
    }

    /// Run `epochs` full passes over the data, returning training history.
    pub fn train(&mut self, loader: &mut DataLoader, epochs: usize) -> TrainHistory {
        let mut history = TrainHistory::default();
        for epoch in 0..epochs {
            let stats = self.train_epoch(loader, epoch);
            log::info!(
                "epoch {}: avg_loss = {:.4} ({} steps)",
                stats.epoch,
                stats.avg_loss,
                stats.steps,
            );
            history.epochs.push(stats);
        }
        history
    }

    /// Run a single epoch, returning its statistics.
    pub fn train_epoch(&mut self, loader: &mut DataLoader, epoch: usize) -> EpochStats {
        let _span = tracing::info_span!("train_epoch", epoch).entered();
        loader.shuffle(epoch as u64);
        loader.reset();

        // Optimizer settings persist across the epoch's steps.
        match self.config.optimizer {
            Optimizer::Sgd { learning_rate } => {
                self.session.set_learning_rate(learning_rate);
            }
            Optimizer::Adam {
                learning_rate,
                beta1,
                beta2,
                epsilon,
            } => {
                self.session.set_adam(learning_rate, beta1, beta2, epsilon);
            }
        }

        let mut total_loss = 0.0_f32;
        let mut steps = 0usize;

        while let Some(batch) = loader.next_batch() {
            {
                let _span = tracing::info_span!("set_input").entered();
                for &(name, data) in &batch.tensors {
                    self.session.set_input(name, data);
                }
            }

            self.session.step();
            self.session.wait();

            let loss = self.session.read_loss();
            total_loss += loss;

            if self.config.log_interval > 0 && steps.is_multiple_of(self.config.log_interval) {
                log::info!("  epoch {} step {}: loss = {:.4}", epoch, steps, loss);
            }
            steps += 1;
        }

        let avg_loss = if steps > 0 {
            total_loss / steps as f32
        } else {
            0.0
        };
        EpochStats {
            epoch,
            avg_loss,
            steps,
        }
    }

    /// Borrow the underlying session.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Mutably borrow the underlying session (e.g. to set parameters).
    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// Consume the trainer and return the session.
    pub fn into_session(self) -> Session {
        self.session
    }
}

/// Whether the compiled session runs forward-only or forward + backward
/// + optimizer.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Forward + backward + parameter updates. Default.
    #[default]
    Training,
    /// Forward only — skips autodiff.
    Inference,
}

/// Parameters for [`build`].
///
/// Replaces the `build_session` / `build_inference_session` /
/// `build_session_with_report` / `build_session_on` / ... zoo with a
/// single entry point. The defaults produce a training session on a
/// fresh Blade GPU context with the default compile options and full
/// optimization enabled.
#[derive(Default)]
pub struct SessionConfig<'a> {
    pub mode: Mode,
    /// Reuse an externally-owned Blade GPU context. `None` initialises
    /// a fresh one inside [`Session`]. Sharing a context with a host
    /// renderer is the motivating use case — see
    /// [`Session::with_context`] for details.
    pub gpu: Option<Arc<blade_graphics::Context>>,
    /// Reuse same-named parameter allocations from this session while
    /// constructing the new one, so they are never allocated twice.
    /// Parameters absent from the source, or stored differently there (size,
    /// weight format or logical type), keep ordinary private zero-initialized
    /// allocations; [`Session::shares_parameter`] tells which were shared.
    ///
    /// When `gpu` is `None`, the source session's context is used.
    pub share_parameters_from: Option<&'a mut Session>,
    pub options: compile::CompileOptions,
    /// When set, load a previously-compiled plan from this path if it
    /// matches the semantic graph, mode, compiler configuration, and target
    /// GPU capabilities, or save it there after compiling.
    pub cache: Option<&'a Path>,
    /// When set alongside `tune: true`, load a persisted [`runtime::KernelMemo`]
    /// from this path before tuning and save any newly decided kernel classes
    /// back afterwards, so subsequent runs replay tuned kernels without
    /// re-probing.
    pub kernel_memo: Option<&'a Path>,
    /// Skip the post-autodiff full-graph optimization pass. Useful for
    /// debugging gradient flow through aggressively-fused ops. Training
    /// mode only.
    pub skip_full_optimize: bool,
    /// Graph-rewrite configuration (mode, extraction cost, cutoff).
    pub optimize: optimize::OptimizeConfig,
    /// Runtime session options: debug observability, cooperative-matrix
    /// policy, and the diagnostic switches (aliasing, device-local,
    /// serial dispatch, plan dumps, buffer pinning).
    pub runtime: runtime::SessionOptions,
    /// Run [`Session::tune`] after construction: bounded f32 matmul/convolution
    /// search on private, nonzero scratch. Does not execute the graph or
    /// advance training state. Native-f32 cooperative tiles are candidates
    /// where existing allocations fit; f16-input and complex fusions are excluded.
    /// Environment users opt in through `SessionConfig::from_env()`.
    pub tune: bool,
}

impl SessionConfig<'_> {
    /// A debug-session config: same compile pipeline, observable execution.
    /// `build(&g, SessionConfig::debug())` is the "print any tensor" mode.
    pub fn debug() -> Self {
        Self {
            runtime: runtime::SessionOptions {
                debug: true,
                ..Default::default()
            },
            ..Self::default()
        }
    }
}

/// Build a [`Session`] from a forward-pass graph.
///
/// Runs forward optimization, optional autodiff (training mode),
/// optional full-graph optimization, plan compilation, and GPU session
/// initialization — all the stages the old `build_session_*` family
/// strung together, now driven by [`SessionConfig`].
///
/// Build stages (`optimize_forward`, `autodiff`, `optimize_full`,
/// `compile`, `session_init`) are captured as tracing spans and appear in
/// Perfetto traces when profiling is active.
pub fn build(forward_graph: &Graph, cfg: SessionConfig<'_>) -> (Session, optimize::OptimizeReport) {
    let _span = tracing::info_span!("build_session").entered();
    let mode = cfg.mode;
    // Flash-attention variants and their dispatch geometry are selected while
    // compiling the plan. Probe the context that will actually execute it so
    // the default build path does not silently compile scalar kernels, and so
    // applications with multiple adapters do not inherit a process-global
    // first-device capability snapshot.
    let gpu = context(&cfg);
    let mut share_parameters_from = cfg.share_parameters_from;
    let mut options = cfg.options;
    if cfg.runtime.debug {
        // Dispatch-level fusion is numerics-neutral; disabling it in debug
        // sessions keeps every graph node's value materialized for
        // `read_node` without changing what the model computes.
        options.fuse_dispatches = false;
    }
    let cache_path = cfg.cache;
    let kernel_memo_path = cfg.kernel_memo;
    let skip_full_optimize = cfg.skip_full_optimize;
    log::info!("building {:?} session", mode);
    log::info!("forward graph:\n{}", forward_graph);

    let (coop_caps, shared_memory_bytes) = compile_target(&gpu, cfg.runtime.coop);
    let mode_tag = match mode {
        Mode::Training => 0,
        Mode::Inference => 1,
    };
    let info = gpu.device_information();
    let target_fp = cache::BuildTargetFingerprint {
        device_name: &info.device_name,
        driver_name: &info.driver_name,
        driver_info: &info.driver_info,
        subgroup_size: gpu.capabilities().subgroup_size,
        coop_caps,
        shared_memory_bytes,
    };
    let build_hash = cache::hash_build_config(
        &options,
        &cfg.optimize,
        mode_tag,
        skip_full_optimize,
        &target_fp,
    );

    if let Some(path) = cache_path {
        match cache::load_build_plan(forward_graph, build_hash, path) {
            Ok(Some(plan)) => {
                log::info!("loaded cached execution plan from {}", path.display());
                let session = make_session(
                    plan,
                    gpu,
                    cfg.runtime.clone(),
                    share_parameters_from.take(),
                    cfg.tune,
                    kernel_memo_path,
                );
                return (session, optimize::OptimizeReport::empty());
            }
            Ok(None) => log::info!("no valid cache found, recompiling"),
            Err(e) => log::warn!("failed to load cache: {}, recompiling", e),
        }
    }

    let (plan, report) = compile_for_target(
        forward_graph,
        mode,
        &options,
        (cfg.optimize, skip_full_optimize),
        (coop_caps, shared_memory_bytes),
    );
    log::info!(
        "execution plan: {} buffers, {} dispatches",
        plan.buffers.len(),
        plan.dispatches.len()
    );

    if let Some(path) = cache_path {
        if let Err(e) = cache::save_build_plan(&plan, forward_graph, build_hash, path) {
            log::warn!("failed to save cache: {}", e);
        } else {
            log::info!("saved execution plan cache to {}", path.display());
        }
    }

    let session = make_session(
        plan,
        gpu,
        cfg.runtime.clone(),
        share_parameters_from,
        cfg.tune,
        kernel_memo_path,
    );
    (session, report)
}

/// The context a session from [`build`] under `cfg` runs on: the configured
/// one, else that of the session it shares parameters with, else the default.
fn context(cfg: &SessionConfig<'_>) -> Arc<blade_graphics::Context> {
    cfg.gpu.clone().unwrap_or_else(|| {
        cfg.share_parameters_from
            .as_ref()
            .map_or_else(runtime::default_gpu_context, |source| source.context())
    })
}

/// The cooperative tiles and workgroup memory a plan for `gpu` compiles
/// against, filtered by the session's policy.
fn compile_target(
    gpu: &blade_graphics::Context,
    policy: runtime::CoopPolicy,
) -> (crate::codegen::CoopCaps, u32) {
    (
        policy.filter_caps(runtime::auto_tune(gpu, 0).coop_caps),
        gpu.capabilities().max_compute_shared_memory_size,
    )
}

fn compile_for_target(
    forward_graph: &Graph,
    mode: Mode,
    options: &compile::CompileOptions,
    (optimize, skip_full_optimize): (optimize::OptimizeConfig, bool),
    (coop_caps, shared_memory_bytes): (crate::codegen::CoopCaps, u32),
) -> (compile::ExecutionPlan, optimize::OptimizeReport) {
    let (final_graph, report) = prepare_graph(
        forward_graph,
        mode,
        optimize,
        skip_full_optimize,
        options.bf16_matrix_gradients,
    );
    let _span = tracing::info_span!("compile").entered();
    let plan =
        compile::compile_owned_with_caps(final_graph, options, coop_caps, shared_memory_bytes);
    (plan, report)
}

/// The plan a session from [`build`] for `forward_graph` under `cfg` runs
/// before tuning, with its barrier groups, without creating the session or
/// reading a plan cache.
pub(crate) fn plan(forward_graph: &Graph, cfg: &SessionConfig<'_>) -> compile::ExecutionPlan {
    let gpu = context(cfg);
    let mut options = cfg.options.clone();
    if cfg.runtime.debug {
        options.fuse_dispatches = false;
    }
    let target = compile_target(&gpu, cfg.runtime.coop);
    let optimize = (cfg.optimize, cfg.skip_full_optimize);
    let compiled = compile_for_target(forward_graph, cfg.mode, &options, optimize, target).0;
    let lowered = runtime::lower(compiled, &gpu, &cfg.runtime);
    compile::ExecutionPlan {
        groups: lowered.groups,
        ..lowered.plan
    }
}

/// `graph` with the composites spelled in primitives recognized: all of
/// them for inference, only those with exact gradients for training, and
/// none when optimization is off, so that mode builds the graph as written.
pub(crate) fn recognize(graph: &Graph, mode: Mode, optimize: &optimize::OptimizeConfig) -> Graph {
    let _span = tracing::info_span!("recompose").entered();
    match (optimize.mode, mode) {
        (optimize::OptimizeMode::Off, _) => graph.deep_clone(),
        (_, Mode::Inference) => graph.recompose(),
        (_, Mode::Training) => graph.recompose_for(Mode::Training),
    }
}

fn prepare_graph(
    forward_graph: &Graph,
    mode: Mode,
    optimize: optimize::OptimizeConfig,
    skip_full_optimize: bool,
    bf16_matrix_gradients: bool,
) -> (Graph, optimize::OptimizeReport) {
    // Composites written as their decompositions build as the composites,
    // so their fused kernels and gradients apply.
    let recomposed = recognize(forward_graph, mode, &optimize);
    let forward_graph = &recomposed;
    let (optimized_forward, forward_report) = {
        let _span = tracing::info_span!("optimize_forward").entered();
        optimize::optimize_with_config(forward_graph, optimize)
    };
    log::info!(
        "optimized forward: {} nodes",
        optimized_forward.nodes().len()
    );

    match mode {
        Mode::Inference => {
            let mut g = optimized_forward;
            let mut fusions = Vec::new();
            optimize::apply_group_norm_silu_fusions(&mut g, &mut fusions);
            optimize::apply_winograd_conv_fusions(&mut g, &mut fusions, &optimize);
            for (name, count) in fusion_counts(&fusions) {
                log::info!("inference fusion: {}x {}", count, name);
            }
            (g, forward_report)
        }
        Mode::Training => {
            let sorted = optimized_forward.into_toposort();
            // Training compilation expands the forward graph several times.
            // Do not retain superseded copies across those stages: large
            // recurrent graphs can otherwise peak at the source, optimized,
            // sorted, differentiated, and fully optimized graphs together.
            let full = {
                let _span = tracing::info_span!("autodiff").entered();
                if bf16_matrix_gradients {
                    autodiff::differentiate_with_bf16_gradients(&sorted)
                } else {
                    autodiff::differentiate(&sorted)
                }
            };
            drop(sorted);
            log::info!(
                "full graph (forward + backward): {} nodes",
                full.nodes().len()
            );
            let (mut g, report) = if skip_full_optimize {
                (full, forward_report)
            } else {
                let _span = tracing::info_span!("optimize_full").entered();
                optimize::optimize_owned_with_config(full, optimize)
            };
            let mut fusions = Vec::new();
            optimize::apply_winograd_conv_fusions(&mut g, &mut fusions, &optimize);
            for (name, count) in fusion_counts(&fusions) {
                log::info!("training fusion: {}x {}", count, name);
            }
            (g, report)
        }
    }
}

fn fusion_counts(fusions: &[(String, u32)]) -> std::collections::BTreeMap<&str, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for fusion in fusions {
        *counts.entry(fusion.0.as_str()).or_default() += 1;
    }
    counts
}

fn make_session(
    plan: compile::ExecutionPlan,
    gpu: Arc<blade_graphics::Context>,
    opts: runtime::SessionOptions,
    share_parameters_from: Option<&mut Session>,
    tune: bool,
    kernel_memo_path: Option<&Path>,
) -> Session {
    let mut session = Session::with_context_opts_sharing(plan, gpu, opts, share_parameters_from);
    if tune {
        let _span = tracing::info_span!("tune").entered();
        if let Some(memo_path) = kernel_memo_path {
            let mut memo = match runtime::KernelMemo::load(memo_path) {
                Ok(m) => {
                    log::info!(
                        "loaded kernel memo ({} classes) from {}",
                        m.len(),
                        memo_path.display()
                    );
                    m
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    runtime::KernelMemo::default()
                }
                Err(e) => {
                    log::warn!(
                        "failed to load kernel memo from {}: {e}; starting fresh",
                        memo_path.display()
                    );
                    runtime::KernelMemo::default()
                }
            };
            match session.tune_with_memo(crate::tune::TuneOptions::default(), Some(&mut memo)) {
                Ok(report) => {
                    log::info!(
                        "session tune (memo): reused {} classes, probed {} outcomes",
                        report.reused_classes.len(),
                        report.outcomes.len()
                    );
                    if let Err(e) = memo.save(memo_path) {
                        log::warn!("failed to save kernel memo to {}: {e}", memo_path.display());
                    }
                }
                Err(e) => log::warn!("session tune skipped: {e}"),
            }
        } else {
            session.tune();
        }
    }
    session
}

/// Sugar for `build(g, SessionConfig::default()).0` — the common
/// training case.
pub fn build_session(forward_graph: &Graph) -> Session {
    build(forward_graph, SessionConfig::default()).0
}

/// Sugar for `build(g, SessionConfig { mode: Inference, .. })`.
pub fn build_inference_session(forward_graph: &Graph) -> Session {
    build(
        forward_graph,
        SessionConfig {
            mode: Mode::Inference,
            ..SessionConfig::default()
        },
    )
    .0
}

/// Sugar for `build(g, SessionConfig { skip_full_optimize: true, .. })`.
/// Useful for debugging gradient flow through ops the full-graph
/// optimizer fuses.
pub fn build_session_unoptimized(forward_graph: &Graph) -> Session {
    build(
        forward_graph,
        SessionConfig {
            skip_full_optimize: true,
            ..SessionConfig::default()
        },
    )
    .0
}

/// Run the training compile pipeline without creating a GPU session.
///
/// This deliberately mirrors [`build`]: optimize and topologically sort the
/// forward graph before autodiff, then optimize the combined forward/backward
/// graph. Optimizing only after autodiff can pack two source parameters into
/// one derived parameter while leaving the original two gradient outputs in
/// place, so the plan would train parameters the forward pass no longer reads.
/// Useful for testing compilation in environments without GPU access.
pub fn compile_training_graph(
    forward_graph: &Graph,
) -> (crate::compile::ExecutionPlan, optimize::OptimizeReport) {
    let optimized_forward =
        optimize::optimize(&forward_graph.recompose_for(Mode::Training)).toposort();
    let full_graph = autodiff::differentiate(&optimized_forward);
    let (optimized, report) = optimize::optimize_with_report(&full_graph);
    let plan = compile::compile(&optimized);
    (plan, report)
}

/// The execution plan [`build`] compiles for `forward_graph`, without a
/// GPU: no cooperative matrices and 32 KiB of workgroup memory. Compares
/// what two spellings of a model build.
pub fn compile_plan(
    forward_graph: &Graph,
    mode: Mode,
    optimize: optimize::OptimizeConfig,
    options: &compile::CompileOptions,
) -> compile::ExecutionPlan {
    let (graph, _) = prepare_graph(
        forward_graph,
        mode,
        optimize,
        false,
        options.bf16_matrix_gradients,
    );
    compile::compile_owned_with_caps(graph, options, Default::default(), 32 * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    #[test]
    fn test_compile_training_graph_mlp() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 784]);
        let w1 = g.parameter("w1", &[784, 128]);
        let b1 = g.parameter("b1", &[128]);
        let mm1 = g.matmul(x, w1);
        let h1 = g.bias_add(mm1, b1);
        let a1 = g.relu(h1);
        let w2 = g.parameter("w2", &[128, 10]);
        let mm2 = g.matmul(a1, w2);
        let labels = g.input("labels", &[4, 10]);
        let loss = g.cross_entropy_loss(mm2, labels);
        g.set_outputs(vec![loss]);

        let (plan, report) = compile_training_graph(&g);
        assert!(!plan.dispatches.is_empty());
        assert!(report.nodes_before > 0);
        // 3 parameters → 3 grad pairs
        assert_eq!(plan.param_grad_pairs.len(), 3);
        assert_eq!(plan.param_buffers.len(), 3);
        assert_eq!(plan.input_buffers.len(), 2); // x and labels
        assert!(plan.loss_buffer.is_some());
        // MLP has no Add(MatMul, x) patterns (uses BiasAdd, not Add),
        // so no matmul+add fusions fire.
        assert!(
            report.fusions_applied.is_empty(),
            "unexpected fusions: {:?}",
            report.fusions_applied
        );
    }

    #[test]
    fn compile_training_graph_packs_swiglu_before_autodiff() {
        let mut g = Graph::new();
        let x = g.input("x", &[16, 32]);
        let gate = g.parameter("gate", &[32, 64]);
        let up = g.parameter("up", &[32, 64]);
        let down = g.parameter("down", &[64, 32]);
        let gate_proj = g.matmul(x, gate);
        let up_proj = g.matmul(x, up);
        let hidden = g.swiglu(gate_proj, up_proj);
        let output = g.matmul(hidden, down);
        let loss = g.mean_all(output);
        g.set_outputs(vec![loss]);

        let (plan, _) = compile_training_graph(&g);

        // The original gate/up buffers remain loadable sources for the
        // derived packed parameter, but their consumers were replaced before
        // autodiff, so they have no gradients.
        assert_eq!(plan.param_buffers.len(), 4);
        assert_eq!(plan.param_grad_pairs.len(), 2);
        assert!(
            plan.param_buffers
                .iter()
                .any(|buffer| buffer.0 == "gate+up")
        );
        let trained: Vec<&str> = plan
            .param_buffers
            .iter()
            .filter(|entry| plan.param_grad_pairs.iter().any(|pair| pair.0 == entry.1))
            .map(|entry| entry.0.as_str())
            .collect();
        assert_eq!(trained, ["down", "gate+up"]);
    }

    #[test]
    fn plan_is_what_an_untuned_session_runs() {
        let gpu = crate::reference::gpu::shared_context();
        let mut cases = Vec::new();

        // Products whose kernels lowering picks.
        let mut g = Graph::new();
        let x = g.input("x", &[8, 2048]);
        let w1 = g.parameter("w1", &[2048, 64]);
        let w2 = g.parameter("w2", &[64, 16]);
        let h = g.matmul(x, w1);
        let h = g.relu(h);
        let y = g.matmul(h, w2);
        let labels = g.input("labels", &[8, 16]);
        let loss = g.cross_entropy_loss(y, labels);
        g.set_outputs(vec![loss]);
        cases.push((g, Mode::Training));

        // Normalizations and a product that lowering may split along K.
        let mut g = Graph::new();
        let x = g.input("x", &[64, 256]);
        let r = g.input("r", &[64, 256]);
        let scale = g.parameter("scale", &[256]);
        let w = g.parameter("w", &[256, 512]);
        let n = g.rms_norm(x, scale, 1e-5);
        let sum = g.add(n, r);
        let n = g.rms_norm(sum, scale, 1e-5);
        let y = g.matmul(n, w);
        g.set_outputs(vec![y]);
        cases.push((g, Mode::Inference));

        // Attention and its gradients, which lowering schedules.
        let mut g = Graph::new();
        let q = g.parameter("q", &[32, 64]);
        let k = g.parameter("k", &[32, 64]);
        let v = g.parameter("v", &[32, 64]);
        let a = g.causal_attention(q, k, v, 2, 2, 32);
        let loss = g.sum_all(a);
        g.set_outputs(vec![loss]);
        cases.push((g, Mode::Training));

        let mut lowered = false;
        for &(ref graph, mode) in &cases {
            let cfg = || {
                let mut cfg = SessionConfig {
                    mode,
                    ..SessionConfig::inference_from_env_on(gpu.clone())
                };
                cfg.tune = false;
                cfg.cache = None;
                cfg
            };
            let mut planned = plan(graph, &cfg());
            let groups = std::mem::take(&mut planned.groups);
            let (session, _) = build(graph, cfg());
            assert_eq!(&planned, session.plan(), "{mode:?}");
            assert_eq!(groups, session.groups(), "{mode:?}");

            let cfg = cfg();
            let target = compile_target(&gpu, cfg.runtime.coop);
            let optimize = (cfg.optimize, cfg.skip_full_optimize);
            let compiled = compile_for_target(graph, mode, &cfg.options, optimize, target).0;
            lowered |= compiled != planned;
        }
        assert!(lowered, "no case reached lowering");
    }
}
