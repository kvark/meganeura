use super::BuildSearchReport;
use crate::{
    Session,
    compile::ExecutionPlan,
    runtime::{
        SessionOptions,
        search_state::{SearchState, persistent_writes},
    },
    tune::{TuneDecision, TuneOutcome, TuneReport, decide, measure_pairs},
};
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

pub(super) struct Program {
    pub description: String,
    pub plan: ExecutionPlan,
    /// Unspecified candidates retain the incumbent's measured submission choice.
    pub submission_chunks: Option<usize>,
    /// Graph form and physical choice indices of a coordinate frontier.
    pub origin: Option<Origin>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Origin {
    pub form: usize,
    pub choice: usize,
}

/// Candidate programs, possibly ordered by which program currently leads.
pub(super) trait Frontier {
    /// The next program to measure; `incumbent` is the selected program's origin.
    fn next(&mut self, incumbent: Option<Origin>) -> Option<Program>;
    /// Whole-program qualification, including candidates that did not win.
    fn observe(&mut self, _origin: Origin, _qualified: bool) {}
    /// A qualified program that lost to the incumbent's; `ratio` is its
    /// median step time over the incumbent's.
    fn lost(&mut self, _origin: Origin, _incumbent: Origin, _ratio: f64) {}
    /// Whether a later call could still return a program.
    fn may_remain(&self) -> bool;
    /// Arithmetic alternatives that should get a comparison opportunity before
    /// spending the deadline on layout/submission exploration. Zero preserves
    /// the ordinary tuning allocation. This is a reservation, not a guarantee:
    /// construction and in-flight GPU work cannot be preempted.
    fn early_programs_remaining(&self, _incumbent: Option<Origin>) -> usize {
        0
    }
    /// A queued precision alternative to measure before the next submission
    /// probe. Unlike early programs, it reserves no kernel tuning time.
    fn arithmetic_pending(&self, _incumbent: Option<Origin>) -> bool {
        false
    }
}

#[derive(Serialize)]
pub struct BuildSearchTrial {
    pub description: String,
    /// CPU generation of this plan, when the input iterator lowers lazily.
    pub lowering_time: Duration,
    /// Full session construction, including allocations, not shader-only compile time.
    pub construction_time: Duration,
    pub initialization_time: Duration,
    /// Per-step input preparation, excluded from execution samples.
    pub input_refresh_time: Duration,
    /// State capture and restoration, excluded from execution samples.
    pub state_copy_time: Duration,
    pub snapshot_bytes: usize,
    pub qualification_time: Duration,
    /// Complete executions checked by the caller's `qualify`.
    pub qualifications: u32,
    /// Time left for whole-program warmup, paired sampling and qualification
    /// when assigning the private kernel budget. An estimate, not extra time.
    pub comparison_time_reserved: Duration,
    /// Pending early arithmetic programs sharing this trial's private kernel
    /// budget. Capped by the remaining program slots; all must still qualify.
    pub early_programs_reserved: usize,
    /// Absent for the initial, untuned fallback.
    pub kernel_tuning: Option<TuneReport>,
    pub outcome: TuneOutcome<(), usize>,
}

fn plan_bytes(plan: &ExecutionPlan) -> Result<usize, String> {
    plan.buffers
        .iter()
        .chain(
            persistent_writes(plan)
                .iter()
                .map(|b| &plan.buffers[b.0 as usize]),
        )
        .try_fold(0usize, |sum, bytes| sum.checked_add((*bytes).max(4)))
        .ok_or_else(|| "declared program bytes overflow".into())
}

fn challenger_bytes(
    plan: &ExecutionPlan,
    incumbent: Option<&ExecutionPlan>,
) -> Result<usize, String> {
    let mut bytes = plan_bytes(plan)?;
    if let Some(incumbent) = incumbent {
        let mut shared: Vec<_> = crate::runtime::shared_parameters(plan, incumbent, true)
            .into_iter()
            .map(|(target, _)| target.0 as usize)
            .collect();
        shared.sort_unstable();
        shared.dedup();
        for index in shared {
            bytes -= plan.buffers[index].max(4);
        }
    }
    Ok(bytes)
}

fn restore(
    session: &mut Session,
    state: &SearchState,
    elapsed: &mut Duration,
) -> Result<(), String> {
    let start = Instant::now();
    let result = state.restore(session);
    *elapsed += start.elapsed();
    result
}

fn prepare(
    session: &mut Session,
    state: &SearchState,
    trial: &mut BuildSearchTrial,
    refresh_inputs: &mut impl FnMut(&mut Session) -> Result<(), String>,
) -> Result<(), String> {
    restore(session, state, &mut trial.state_copy_time)?;
    let start = Instant::now();
    let result = refresh_inputs(session);
    trial.input_refresh_time += start.elapsed();
    result
}

fn run(
    session: &mut Session,
    state: &SearchState,
    trial: &mut BuildSearchTrial,
    refresh_inputs: &mut impl FnMut(&mut Session) -> Result<(), String>,
) -> Result<f64, String> {
    prepare(session, state, trial, refresh_inputs)?;
    Ok(session.measure_step()?.as_secs_f64() * 1000.0)
}

fn validate(
    session: &mut Session,
    state: &SearchState,
    trial: &mut BuildSearchTrial,
    runs: u32,
    refresh_inputs: &mut impl FnMut(&mut Session) -> Result<(), String>,
    check: &mut impl FnMut(&Session) -> Result<(), String>,
) -> Result<Duration, String> {
    let mut maximum = Duration::ZERO;
    for _ in 0..runs {
        maximum = maximum.max(validate_once(session, state, trial, refresh_inputs, check)?);
    }
    Ok(maximum)
}

fn validate_once(
    session: &mut Session,
    state: &SearchState,
    trial: &mut BuildSearchTrial,
    refresh_inputs: &mut impl FnMut(&mut Session) -> Result<(), String>,
    check: &mut impl FnMut(&Session) -> Result<(), String>,
) -> Result<Duration, String> {
    let preparation_before = trial.state_copy_time + trial.input_refresh_time;
    prepare(session, state, trial, refresh_inputs)?;
    let start = Instant::now();
    session.step();
    let waited = session.wait_checked();
    let execution = start.elapsed();
    // Outputs of a step the device did not finish are not checked.
    let result = waited.and_then(|()| check(session));
    trial.qualification_time += start.elapsed();
    trial.qualifications += 1;
    restore(session, state, &mut trial.state_copy_time)?;
    result
        .map(|()| execution + trial.state_copy_time + trial.input_refresh_time - preparation_before)
}

/// Window within which recent whole-program timing keeps GPU clocks warm
/// between consecutive trials.
const GPU_WARM_WINDOW: Duration = Duration::from_secs(1);

fn source_plan_completed(
    completed: &[(ExecutionPlan, usize, bool)],
    plan: &ExecutionPlan,
    submission_chunks: usize,
) -> Option<bool> {
    completed.iter().find_map(|&(ref seen, chunks, qualified)| {
        (chunks == submission_chunks
            && seen.dispatches.len() == plan.dispatches.len()
            && seen.buffers.len() == plan.buffers.len()
            && seen == plan)
            .then_some(qualified)
    })
}

fn record_completed_source_plan(
    completed: &mut Vec<(ExecutionPlan, usize, bool)>,
    plan: &ExecutionPlan,
    submission_chunks: usize,
    qualified: bool,
) {
    if source_plan_completed(completed, plan, submission_chunks).is_none() {
        completed.push((plan.clone(), submission_chunks, qualified));
    }
}

fn plan_measured(
    measured: &[(ExecutionPlan, usize)],
    plan: &ExecutionPlan,
    submission_chunks: usize,
) -> bool {
    measured.iter().any(|&(ref seen, chunks)| {
        chunks == submission_chunks
            && seen.dispatches.len() == plan.dispatches.len()
            && seen.buffers.len() == plan.buffers.len()
            && seen == plan
    })
}

fn record_measured_plan(
    measured: &mut Vec<(ExecutionPlan, usize)>,
    plan: &ExecutionPlan,
    submission_chunks: usize,
) {
    if !plan_measured(measured, plan, submission_chunks) {
        measured.push((plan.clone(), submission_chunks));
    }
}

fn comparison_reserve(
    options: &super::BuildSearchOptions,
    step: Duration,
    qualification: Duration,
    incumbent_warmed: bool,
) -> Duration {
    // Allow each challenger execution twice the observed incumbent cost.
    // State restoration and input refresh are included in `step`;
    // readback/checking is not.
    let challenger = step.saturating_mul(2);
    let pair = step.saturating_mul(3);
    let warmup = if incumbent_warmed {
        options
            .warmup_time
            .max(challenger.saturating_mul(options.warmup_runs))
            .saturating_add(step)
    } else {
        options
            .warmup_time
            .max(pair.saturating_mul(options.warmup_runs))
    };
    warmup
        .saturating_add(pair.saturating_mul(options.tuning.sample_pairs as u32))
        // Post-tuning qualification and, if it wins, a post-timing checkpoint.
        .saturating_add(
            qualification
                .saturating_mul(options.qualification_runs)
                .saturating_mul(2),
        )
}

#[allow(clippy::too_many_arguments)]
fn compare_against_incumbent(
    options: &super::BuildSearchOptions,
    selection: &crate::TuneOptions,
    start: Instant,
    search_time: Duration,
    incumbent_warmed: bool,
    gpu_still_warm: bool,
    prime_baseline: bool,
    trial: &mut BuildSearchTrial,
    mut run_step: impl FnMut(bool, &mut BuildSearchTrial) -> Result<f64, String>,
) -> Result<(), String> {
    let warmup_start = Instant::now();
    let mut warmed = 0;
    if incumbent_warmed && gpu_still_warm {
        // Both GPU clocks and the incumbent are already warm from recent
        // execution: warm only the challenger for its half-share of the paired
        // `warmup_time` (at least `warmup_runs`) so newly compiled pipelines
        // and caches reach steady state without biasing against challengers,
        // plus one priming step on the incumbent if private kernel tuning ran.
        let challenger_warmup = options.warmup_time / 2;
        while warmed < options.warmup_runs || warmup_start.elapsed() < challenger_warmup {
            if start.elapsed() >= search_time {
                break;
            }
            run_step(true, trial)?;
            warmed += 1;
        }
        if warmed >= options.warmup_runs && prime_baseline && start.elapsed() < search_time {
            run_step(false, trial)?;
        }
    } else if incumbent_warmed {
        // The incumbent was warmed earlier, but compilation or kernel probing
        // may have let GPU clocks idle. Warm the challenger over `warmup_time`
        // and prime the incumbent once before paired sampling.
        while warmed < options.warmup_runs || warmup_start.elapsed() < options.warmup_time {
            if start.elapsed() >= search_time {
                break;
            }
            run_step(true, trial)?;
            warmed += 1;
        }
        if start.elapsed() < search_time {
            run_step(false, trial)?;
        }
    } else {
        // First timed comparison: paired warmup of both incumbent and
        // challenger brings GPU clocks and caches to steady state.
        while warmed < options.warmup_runs || warmup_start.elapsed() < options.warmup_time {
            if start.elapsed() >= search_time {
                break;
            }
            run_step(false, trial)?;
            run_step(true, trial)?;
            warmed += 1;
        }
    }
    let mut failure = None;
    (trial.outcome.baseline_ms, trial.outcome.candidate_ms) =
        measure_pairs(options.tuning.sample_pairs, |alternative| {
            if start.elapsed() >= search_time {
                return None;
            }
            match run_step(alternative, trial) {
                Ok(ms) if start.elapsed() < search_time => Some(ms),
                Ok(_) => None,
                Err(error) => {
                    failure = Some(error);
                    None
                }
            }
        });
    if let Some(error) = failure {
        return Err(error);
    }
    decide(&mut trial.outcome, selection);
    Ok(())
}

fn comparison_exceeds_deadline(
    comparison_costs: &VecDeque<Duration>,
    elapsed: Duration,
    max_time: Duration,
) -> bool {
    comparison_costs
        .iter()
        .min()
        .is_some_and(|&cost| elapsed + cost > max_time)
}

fn kernel_probe_budget(
    available: Duration,
    comparison: Duration,
    early_programs: usize,
) -> Duration {
    let slots = early_programs.saturating_add(1).min(u32::MAX as usize) as u32;
    // Keep comparison time for this trial and each early alternative, then
    // share only the remaining private-probe time. The final qualification
    // reservation has already been subtracted from `available` by the caller.
    available.saturating_sub(comparison.saturating_mul(slots)) / slots
}

/// Measure `programs` against each other and return the fastest that
/// qualifies.
///
/// The first program is the fallback. It runs whatever the deadline, because
/// without it there is nothing to return. `alternatives` then runs once,
/// before a second program is requested, and prepares everything else the
/// frontier may offer. A search that stops at the fallback never calls it.
pub(super) fn select<P: Frontier>(
    mut programs: P,
    alternatives: impl FnOnce(&mut P, &mut BuildSearchReport),
    gpu: Arc<blade_graphics::Context>,
    runtime: SessionOptions,
    mut report: BuildSearchReport,
    start: Instant,
    callbacks: (
        impl FnMut(&mut Session, Option<&mut Session>) -> Result<(), String>,
        impl FnMut(&mut Session) -> Result<(), String>,
        impl FnMut(&Session) -> Result<(), String>,
    ),
) -> Result<(Session, BuildSearchReport), String> {
    let (mut initialize, mut refresh_inputs, mut qualify) = callbacks;
    // The caller has validated the options.
    let options = report.options.clone();
    let mut selection = options.tuning.clone();
    selection.min_improvement = options.min_improvement;
    let mut incumbent: Option<(Session, SearchState)> = None;
    let mut incumbent_bytes = 0usize;
    let mut selected_chunks = 1;
    let mut selected_description = String::new();
    let mut pending_submissions = VecDeque::new();
    let mut pending_tuned = None;
    let mut initial_tuning_queued = false;
    let mut incumbent_step = Duration::ZERO;
    let mut incumbent_qualification = Duration::ZERO;
    let mut probe_submission = true;
    let mut measured_plans: Vec<(ExecutionPlan, usize)> = Vec::new();
    let mut completed_source_plans: Vec<(ExecutionPlan, usize, bool)> = Vec::new();
    let mut incumbent_warmed = false;
    let mut last_gpu_warm: Option<Instant> = None;
    let mut private = crate::runtime::KernelMemo::default();
    let mut shared = options.kernel_memo.as_ref().map(|memo| {
        memo.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    });
    let kernels = shared.as_deref_mut().unwrap_or(&mut private);
    kernels.bind(&gpu, &options.tuning, runtime.gpu_timing);
    // Trials' kernel tuning, given the machine profile once it is measured.
    let mut tuning = options.tuning.clone();
    // Recent complete comparisons, without their private kernel probes.
    let mut comparison_costs = VecDeque::new();
    // Nothing executed since the incumbent's last qualification.
    let mut incumbent_checked = false;
    let mut incumbent_origin = None;
    let mut alternatives = Some(alternatives);
    for index in 0..options.max_programs {
        // Preserve room for mandatory final checks without spending it on
        // losing candidates. The first trial supplies the cost estimate.
        let search_time = options.max_time.saturating_sub(
            incumbent_qualification
                .max(incumbent_step)
                .saturating_mul(options.final_qualification_runs),
        );
        // The deadline bounds the search for something better. It does not
        // take the fallback away.
        let fallback = index == 0;
        if !fallback && start.elapsed() >= search_time {
            report.truncated = true;
            break;
        }
        if options
            .patience
            .is_some_and(|patience| index - report.selected > patience)
        {
            report.patience_exhausted = true;
            break;
        }
        // An incomplete comparison cannot select its program.
        if comparison_exceeds_deadline(&comparison_costs, start.elapsed(), search_time) {
            report.truncated = true;
            report.deadline_reserved = true;
            break;
        }
        if !fallback && let Some(prepare) = alternatives.take() {
            prepare(&mut programs, &mut report);
            // Preparation is not preempted, and can use up what was left.
            if start.elapsed() >= search_time {
                report.truncated = true;
                break;
            }
        }
        let lowering = Instant::now();
        // Cover early arithmetic and the first layouts, then alternate so
        // submission probes cannot consume the budget before useful layouts arrive.
        // Queued precision alternatives go ahead of the probes.
        enum Candidate {
            Program(Box<Program>),
            SubmissionProbe(usize),
        }
        let pop_submission_probe =
            |pending: &mut VecDeque<usize>,
             incumbent: &Option<(Session, SearchState)>,
             measured: &[(ExecutionPlan, usize)]| {
                let baseline_plan = incumbent.as_ref()?.0.plan();
                while let Some(chunks) = pending.pop_front() {
                    if !plan_measured(measured, baseline_plan, chunks) {
                        return Some(Candidate::SubmissionProbe(chunks));
                    }
                }
                None
            };
        let next_unseen_program =
            |programs: &mut P,
             incumbent_origin: Option<Origin>,
             selected_chunks: usize,
             completed: &[(ExecutionPlan, usize, bool)]| {
                while let Some(program) = programs.next(incumbent_origin) {
                    let chunks = program.submission_chunks.unwrap_or(selected_chunks);
                    if let Some(origin) = program.origin
                        && let Some(qualified) =
                            source_plan_completed(completed, &program.plan, chunks)
                    {
                        log::debug!(
                            "skipping already-measured lowered plan before session build: {}",
                            program.description
                        );
                        programs.observe(origin, qualified);
                        continue;
                    }
                    return Some(Candidate::Program(Box::new(program)));
                }
                None
            };
        let candidate = pending_tuned
            .take()
            .map(|program| Candidate::Program(Box::new(program)))
            .or_else(|| {
                (programs.early_programs_remaining(incumbent_origin) > 0
                    || index < super::INITIAL_LAYOUTS + usize::from(initial_tuning_queued)
                    || !probe_submission
                    || programs.arithmetic_pending(incumbent_origin))
                .then(|| {
                    next_unseen_program(
                        &mut programs,
                        incumbent_origin,
                        selected_chunks,
                        &completed_source_plans,
                    )
                })
                .flatten()
                .or_else(|| {
                    pop_submission_probe(&mut pending_submissions, &incumbent, &measured_plans)
                })
                .or_else(|| {
                    next_unseen_program(
                        &mut programs,
                        incumbent_origin,
                        selected_chunks,
                        &completed_source_plans,
                    )
                })
            });
        let Some(candidate) = candidate else {
            break;
        };
        let lowering_time = lowering.elapsed();
        if !fallback && start.elapsed() >= search_time {
            report.truncated = true;
            break;
        }
        let trial_start = Instant::now();
        let mut record_comparison_cost = true;
        let (mut trial, origin) = match candidate {
            Candidate::SubmissionProbe(submission_chunks) => {
                probe_submission = false;
                record_comparison_cost = false;
                let &mut (ref mut baseline, ref baseline_state) = incumbent
                    .as_mut()
                    .expect("submission probe needs incumbent");
                let mut trial = BuildSearchTrial {
                    description: format!(
                        "{selected_description}, submission_chunks={submission_chunks}"
                    ),
                    lowering_time,
                    construction_time: Duration::ZERO,
                    initialization_time: Duration::ZERO,
                    input_refresh_time: Duration::ZERO,
                    state_copy_time: Duration::ZERO,
                    snapshot_bytes: 0,
                    qualification_time: Duration::ZERO,
                    qualifications: 0,
                    comparison_time_reserved: Duration::ZERO,
                    early_programs_reserved: 0,
                    kernel_tuning: None,
                    outcome: TuneOutcome::new(
                        (),
                        baseline.plan().dispatches.len(),
                        report.selected,
                        index,
                    ),
                };
                trial.outcome.phase_times = None;
                log::info!("program {index} begin (in-place): {}", trial.description);
                let mut probe_encoder =
                    gpu.create_command_encoder(blade_graphics::CommandEncoderDesc {
                        name: "meganeura",
                        buffer_count: submission_chunks as u32 + 1,
                        manual_barriers: false,
                    });
                let mut probe_chunks = submission_chunks;
                let gpu_still_warm = last_gpu_warm.is_some_and(|t| t.elapsed() < GPU_WARM_WINDOW);
                let result = (|| {
                    baseline.swap_submission_probe(&mut probe_encoder, &mut probe_chunks);
                    let validated = validate(
                        baseline,
                        baseline_state,
                        &mut trial,
                        options.qualification_runs,
                        &mut refresh_inputs,
                        &mut qualify,
                    );
                    baseline.swap_submission_probe(&mut probe_encoder, &mut probe_chunks);
                    let step = validated?;
                    trial.outcome.qualified = true;
                    compare_against_incumbent(
                        &options,
                        &selection,
                        start,
                        search_time,
                        incumbent_warmed,
                        gpu_still_warm,
                        false,
                        &mut trial,
                        |alternative, trial| {
                            if alternative {
                                baseline
                                    .swap_submission_probe(&mut probe_encoder, &mut probe_chunks);
                                let measured =
                                    run(baseline, baseline_state, trial, &mut refresh_inputs);
                                baseline
                                    .swap_submission_probe(&mut probe_encoder, &mut probe_chunks);
                                measured
                            } else {
                                run(baseline, baseline_state, trial, &mut refresh_inputs)
                            }
                        },
                    )?;
                    restore(baseline, baseline_state, &mut trial.state_copy_time)?;
                    if trial.outcome.selected == index {
                        baseline.swap_submission_probe(&mut probe_encoder, &mut probe_chunks);
                        let post = validate(
                            baseline,
                            baseline_state,
                            &mut trial,
                            options.qualification_runs,
                            &mut refresh_inputs,
                            &mut qualify,
                        );
                        if post.is_ok() {
                            // Keep the winning probe encoder and chunks on `baseline`;
                            // `probe_encoder` now holds the displaced baseline encoder
                            // for cleanup below.
                            return Ok(step);
                        }
                        baseline.swap_submission_probe(&mut probe_encoder, &mut probe_chunks);
                        post?;
                    }
                    Ok::<_, String>(step)
                })();
                gpu.destroy_command_encoder(&mut probe_encoder);
                incumbent_checked = false;
                let completed_pairs = trial.outcome.baseline_ms.len()
                    == options.tuning.sample_pairs
                    && trial.outcome.candidate_ms.len() == options.tuning.sample_pairs;
                if completed_pairs {
                    incumbent_warmed = true;
                    last_gpu_warm = Some(Instant::now());
                    if result.is_ok() {
                        record_measured_plan(
                            &mut measured_plans,
                            baseline.plan(),
                            submission_chunks,
                        );
                    }
                }
                match result {
                    Ok(step) if trial.outcome.selected == index => {
                        incumbent_step = step;
                        incumbent_qualification = trial.qualification_time / trial.qualifications;
                        incumbent_checked = true;
                        selected_chunks = submission_chunks;
                        report.selected = index;
                    }
                    Ok(_) => {}
                    Err(error) => {
                        restore(baseline, baseline_state, &mut trial.state_copy_time)?;
                        log::warn!("program {index} qualification failed: {error}");
                        trial.outcome.qualified = false;
                        trial.outcome.selected = report.selected;
                        trial.outcome.decision = TuneDecision::InvalidOutput;
                        trial.outcome.failure = Some(error);
                    }
                }
                (trial, incumbent_origin)
            }
            Candidate::Program(program) => {
                let program = *program;
                probe_submission = program.submission_chunks.is_none();
                let bytes = challenger_bytes(
                    &program.plan,
                    incumbent.as_ref().map(|entry| entry.0.plan()),
                )?;
                let submission_chunks = program.submission_chunks.unwrap_or(selected_chunks);
                let mut trial = BuildSearchTrial {
                    description: format!(
                        "{}, {}submission_chunks={submission_chunks}",
                        program.description,
                        if incumbent.is_none() { "untuned, " } else { "" }
                    ),
                    lowering_time,
                    construction_time: Duration::ZERO,
                    initialization_time: Duration::ZERO,
                    input_refresh_time: Duration::ZERO,
                    state_copy_time: Duration::ZERO,
                    snapshot_bytes: 0,
                    qualification_time: Duration::ZERO,
                    qualifications: 0,
                    comparison_time_reserved: Duration::ZERO,
                    early_programs_reserved: 0,
                    kernel_tuning: None,
                    outcome: TuneOutcome::new(
                        (),
                        program.plan.dispatches.len(),
                        report.selected,
                        index,
                    ),
                };
                trial.outcome.phase_times = None;
                log::info!("program {index} begin: {}", trial.description);
                if bytes
                    .checked_add(incumbent_bytes)
                    .is_none_or(|sum| sum > options.max_plan_bytes)
                {
                    trial.outcome.decision = TuneDecision::ScratchLimit;
                } else {
                    let build = Instant::now();
                    // Preserve the original kernel candidates for initial tuning of the fallback.
                    let original_plan = program.plan.clone();
                    let mut candidate = match incumbent {
                        Some((ref mut baseline, _)) => Session::with_context_opts_inheriting(
                            program.plan,
                            gpu.clone(),
                            runtime.clone(),
                            baseline,
                        ),
                        None => {
                            Session::with_context_opts(program.plan, gpu.clone(), runtime.clone())
                        }
                    };
                    candidate.set_submission_chunks(submission_chunks);
                    log::debug!("program {index} constructed; initializing");
                    trial.construction_time = build.elapsed();
                    let result = (|| {
                        let init = Instant::now();
                        let initialized = initialize(
                            &mut candidate,
                            incumbent.as_mut().map(|entry| &mut entry.0),
                        );
                        trial.initialization_time = init.elapsed();
                        initialized?;
                        log::debug!("program {index} initialized; capturing state");
                        let copy_start = Instant::now();
                        let state = SearchState::capture(&mut candidate, options.max_plan_bytes)?;
                        trial.state_copy_time += copy_start.elapsed();
                        trial.snapshot_bytes = state.bytes();
                        if incumbent.is_some() {
                            // Do not spend kernel probes on an invalid program.
                            // Memoized winners still need whole-program acceptance.
                            let mut step = incumbent_step;
                            let pending = !tuning.max_time.is_zero()
                                && candidate.kernel_probes_pending(&tuning, Some(kernels));
                            if pending
                                && tuning.calibration == crate::tune::TuneCalibration::Measure
                            {
                                // Measure the machine once, with the search's own
                                // budget rather than a share of one trial's kernel
                                // budget, and supply it to every later trial.
                                let budget =
                                    (options.max_time / 20).min(Duration::from_millis(250));
                                let (profile, _) = crate::runtime::machine_profile(
                                    &gpu,
                                    runtime.gpu_timing,
                                    budget,
                                    tuning.max_scratch_bytes,
                                );
                                report.machine_profile = Some(profile.clone());
                                tuning.calibration = crate::tune::TuneCalibration::Profile(profile);
                            }
                            let mut policy = tuning.clone();
                            if pending {
                                step = step.max(validate(
                                    &mut candidate,
                                    &state,
                                    &mut trial,
                                    options.qualification_runs,
                                    &mut refresh_inputs,
                                    &mut qualify,
                                )?);
                            }
                            let qualification = incumbent_qualification
                                .max(trial.qualification_time / trial.qualifications.max(1));
                            trial.comparison_time_reserved =
                                comparison_reserve(&options, step, qualification, incumbent_warmed);
                            trial.early_programs_reserved = programs
                                .early_programs_remaining(incumbent_origin)
                                .min(options.max_programs - index - 1);
                            policy.max_time = policy.max_time.min(kernel_probe_budget(
                                search_time.saturating_sub(start.elapsed()),
                                trial.comparison_time_reserved,
                                trial.early_programs_reserved,
                            ));
                            trial.kernel_tuning = Some(
                                candidate
                                    .tune_with_memo(policy, Some(&mut *kernels))
                                    .map_err(|error| error.to_string())?,
                            );
                        }
                        let step = validate(
                            &mut candidate,
                            &state,
                            &mut trial,
                            options.qualification_runs,
                            &mut refresh_inputs,
                            &mut qualify,
                        )?;
                        trial.outcome.qualified = true;
                        if let Some((ref mut baseline, ref baseline_state)) = incumbent {
                            if start.elapsed() < search_time
                                // Dispatch geometry alone does not identify the program:
                                // shader tuning knobs can change code without changing
                                // any dispatch. Buffer layouts and constants matter too.
                                && ((candidate.plan() == baseline.plan()
                                    && submission_chunks == selected_chunks)
                                    || plan_measured(
                                        &measured_plans,
                                        candidate.plan(),
                                        submission_chunks,
                                    ))
                            {
                                trial.outcome.decision = TuneDecision::KeepBaseline;
                                return Ok((state, step));
                            }
                            let gpu_still_warm =
                                last_gpu_warm.is_some_and(|t| t.elapsed() < GPU_WARM_WINDOW);
                            let prime_baseline = trial
                                .kernel_tuning
                                .as_ref()
                                .is_some_and(|t| !t.outcomes.is_empty());
                            compare_against_incumbent(
                                &options,
                                &selection,
                                start,
                                search_time,
                                incumbent_warmed,
                                gpu_still_warm,
                                prime_baseline,
                                &mut trial,
                                |alternative, trial| {
                                    if alternative {
                                        run(&mut candidate, &state, trial, &mut refresh_inputs)
                                    } else {
                                        run(baseline, baseline_state, trial, &mut refresh_inputs)
                                    }
                                },
                            )?;
                            restore(baseline, baseline_state, &mut trial.state_copy_time)?;
                            // A rejected challenger is discarded either way. Confirm a
                            // winner after its repeated execution, before it replaces
                            // the incumbent.
                            if trial.outcome.selected == index {
                                validate(
                                    &mut candidate,
                                    &state,
                                    &mut trial,
                                    options.qualification_runs,
                                    &mut refresh_inputs,
                                    &mut qualify,
                                )?;
                            }
                        } else {
                            trial.outcome.selected = index;
                        }
                        Ok::<_, String>((state, step))
                    })();
                    // A challenger executed beside the incumbent, sharing its weights.
                    incumbent_checked = false;
                    let tuning_complete = tuning.max_time.is_zero()
                        || !candidate.has_tunable_kernels(&options.tuning)
                        || trial
                            .kernel_tuning
                            .as_ref()
                            .is_some_and(|report| !report.time_budget_exhausted);
                    let completed_pairs = trial.outcome.baseline_ms.len()
                        == options.tuning.sample_pairs
                        && trial.outcome.candidate_ms.len() == options.tuning.sample_pairs;
                    if completed_pairs {
                        incumbent_warmed = true;
                        last_gpu_warm = Some(Instant::now());
                        if result.is_ok() {
                            record_measured_plan(
                                &mut measured_plans,
                                candidate.plan(),
                                submission_chunks,
                            );
                        }
                    }
                    if result.is_ok()
                        && tuning_complete
                        && trial.outcome.qualified
                        && (incumbent.is_none()
                            || trial.outcome.decision != TuneDecision::TimeBudget)
                    {
                        record_completed_source_plan(
                            &mut completed_source_plans,
                            &original_plan,
                            submission_chunks,
                            true,
                        );
                    }
                    match result {
                        Ok((state, step))
                            if incumbent.is_none() || trial.outcome.selected == index =>
                        {
                            record_measured_plan(
                                &mut measured_plans,
                                candidate.plan(),
                                submission_chunks,
                            );
                            // The first program is a qualified ordinary fallback.
                            // Tuning it, including memo reuse, is a separate challenger
                            // charged to the same program, time and memory bounds.
                            if incumbent.is_none() && candidate.has_tunable_kernels(&options.tuning)
                            {
                                pending_tuned = Some(Program {
                                    description: program.description.clone(),
                                    plan: original_plan,
                                    submission_chunks: program.submission_chunks,
                                    origin: program.origin,
                                });
                                initial_tuning_queued = true;
                            }
                            incumbent_step = step;
                            incumbent_qualification =
                                trial.qualification_time / trial.qualifications;
                            // Its last execution was its qualification.
                            incumbent_checked = true;
                            incumbent_bytes = plan_bytes(candidate.plan())?;
                            incumbent = Some((candidate, state));
                            selected_chunks = submission_chunks;
                            selected_description = program.description;
                            // A program without an origin keeps the coordinate frontier
                            // where it was.
                            incumbent_origin = program.origin.or(incumbent_origin);
                            if program.submission_chunks.is_none() {
                                refresh_submission_probes(
                                    &mut pending_submissions,
                                    selected_chunks,
                                    options.max_submission_chunks,
                                );
                            }
                            report.selected = index;
                        }
                        Ok(_) => {}
                        Err(error) => {
                            if incumbent.is_none() {
                                return Err(format!(
                                    "initial program failed qualification: {error}"
                                ));
                            }
                            if let Some((ref mut baseline, ref state)) = incumbent {
                                restore(baseline, state, &mut trial.state_copy_time)?;
                            }
                            log::warn!("program {index} qualification failed: {error}");
                            trial.outcome.qualified = false;
                            trial.outcome.selected = report.selected;
                            trial.outcome.decision = TuneDecision::InvalidOutput;
                            trial.outcome.failure = Some(error);
                        }
                    }
                }
                (trial, program.origin)
            }
        };
        trial.outcome.elapsed = trial_start.elapsed();
        if record_comparison_cost
            && trial.outcome.baseline_ms.len() == options.tuning.sample_pairs
            && trial.outcome.candidate_ms.len() == options.tuning.sample_pairs
        {
            let probes = trial
                .kernel_tuning
                .as_ref()
                .map_or(Duration::ZERO, |t| t.elapsed);
            comparison_costs
                .push_back((trial.lowering_time + trial.outcome.elapsed).saturating_sub(probes));
            if comparison_costs.len() > 3 {
                comparison_costs.pop_front();
            }
        }
        log::info!(
            "program {index}: {:?}, selected={}, {:?}/{:?} ms",
            trial.outcome.decision,
            trial.outcome.selected,
            trial.outcome.baseline_median_ms,
            trial.outcome.candidate_median_ms
        );
        if let Some(origin) = origin {
            programs.observe(origin, trial.outcome.qualified);
            if trial.outcome.qualified
                && trial.outcome.decision == TuneDecision::KeepBaseline
                && let Some(incumbent) = incumbent_origin
                && let (Some(baseline), Some(candidate)) = (
                    trial.outcome.baseline_median_ms,
                    trial.outcome.candidate_median_ms,
                )
            {
                programs.lost(origin, incumbent, candidate / baseline);
            }
        }
        report.trials.push(trial);
    }
    let unmeasured_submissions = incumbent.as_ref().is_some_and(|entry| {
        pending_submissions
            .iter()
            .any(|&chunks| !plan_measured(&measured_plans, entry.0.plan(), chunks))
    });
    // Do not lower one more program just to discover whether a bounded search
    // is truncated. Lazy producers can allocate and compile in `next()`.
    report.truncated |= start.elapsed() >= options.max_time
        || pending_tuned.is_some()
        || unmeasured_submissions
        || ((report.patience_exhausted || report.trials.len() == options.max_programs)
            && programs.may_remain());
    let (mut session, state) = incumbent.ok_or("no qualified program within the search bounds")?;
    // Requalify an incumbent that challengers ran beside since its own check.
    // A failing incumbent invalidates the search: it must not survive as the
    // supposedly safe fallback. A replaced one was discarded already.
    let final_runs = options.final_qualification_runs.max(if incumbent_checked {
        0
    } else {
        options.qualification_runs
    });
    if final_runs != 0 {
        let check = Instant::now();
        let result = (|| {
            for _ in 0..final_runs {
                state.restore(&mut session)?;
                refresh_inputs(&mut session)
                    .map_err(|error| format!("incumbent input refresh failed: {error}"))?;
                session.step();
                session.wait_checked()?;
                qualify(&session)?;
                report.final_qualifications += 1;
            }
            Ok::<_, String>(())
        })();
        report.final_qualification_time = check.elapsed();
        result.map_err(|error| format!("incumbent failed repeated qualification: {error}"))?;
    }
    state.restore(&mut session)?;
    report.elapsed = start.elapsed();
    Ok((session, report))
}

// Keep untried counts ahead of repeats when the program changes. Repeated
// kernel wins must not restart the same short prefix until the deadline.
fn refresh_submission_probes(pending: &mut VecDeque<usize>, selected: usize, limit: usize) {
    pending.retain(|&n| n != selected);
    for count in
        std::iter::successors(Some(1usize), |n| n.checked_mul(2)).take_while(|&n| n <= limit)
    {
        if count != selected && !pending.contains(&count) {
            pending.push_back(count);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn changing_programs_preserve_submission_probe_progress() {
        let mut pending = super::VecDeque::new();
        super::refresh_submission_probes(&mut pending, 1, 8);
        assert_eq!(pending.pop_front(), Some(2));
        super::refresh_submission_probes(&mut pending, 1, 8);
        assert_eq!(pending.pop_front(), Some(4));
        super::refresh_submission_probes(&mut pending, 4, 8);
        assert_eq!(pending.iter().copied().collect::<Vec<_>>(), [8, 2, 1]);
        super::refresh_submission_probes(&mut pending, 4, 8);
        assert_eq!(pending.iter().copied().collect::<Vec<_>>(), [8, 2, 1]);
    }

    use super::*;
    use crate::TuneOptions;
    use crate::train::BuildSearchOptions;

    impl<I: Iterator<Item = Program>> Frontier for std::iter::Fuse<I> {
        fn next(&mut self, _: Option<Origin>) -> Option<Program> {
            Iterator::next(self)
        }

        fn may_remain(&self) -> bool {
            self.size_hint().1 != Some(0)
        }
    }

    fn select(
        programs: impl IntoIterator<Item = Program>,
        gpu: Arc<blade_graphics::Context>,
        runtime: SessionOptions,
        options: BuildSearchOptions,
        initialize: impl FnMut(&mut Session, Option<&mut Session>) -> Result<(), String>,
        qualify: impl FnMut(&Session) -> Result<(), String>,
    ) -> Result<(Session, BuildSearchReport), String> {
        super::select(
            programs.into_iter().fuse(),
            |_, _| {},
            gpu,
            runtime,
            BuildSearchReport {
                options,
                ..Default::default()
            },
            Instant::now(),
            (initialize, |_| Ok(()), qualify),
        )
    }
    #[test]
    fn charges_persistent_state_before_allocation() {
        use crate::compile::{BufferRef, Dispatch};
        let mut graph = crate::Graph::new();
        let input = graph.input("x", &[2]);
        let output = graph.neg(input);
        graph.set_outputs(vec![output]);
        let mut plan = crate::compile::compile(&graph);
        let bytes = super::plan_bytes(&plan).unwrap();
        plan.param_grad_pairs.push((BufferRef(0), BufferRef(1)));
        assert_eq!(super::plan_bytes(&plan).unwrap(), bytes);
        plan.param_grad_pairs.clear();
        plan.dispatches.push(Dispatch {
            output_buffer: plan.input_buffers[0].1,
            ..Default::default()
        });
        assert_eq!(super::plan_bytes(&plan).unwrap(), bytes + 8);

        let mut graph = crate::Graph::new();
        let input = graph.input("x", &[2]);
        let weight = graph.parameter("w", &[2]);
        let output = graph.mul(input, weight);
        graph.set_outputs(vec![output]);
        let plan = crate::compile::compile(&graph);
        let weight = plan.param_buffers[0].1;
        let bytes = plan_bytes(&plan).unwrap();
        assert_eq!(challenger_bytes(&plan, Some(&plan)).unwrap(), bytes - 8);
        let mut changed = plan.clone();
        changed.dispatches.push(Dispatch {
            output_buffer: weight,
            ..Default::default()
        });
        assert_eq!(challenger_bytes(&plan, Some(&changed)).unwrap(), bytes);
        assert_eq!(challenger_bytes(&changed, Some(&plan)).unwrap(), bytes + 8);
        changed = plan.clone();
        changed.dispatches[0].extra_outputs.push(weight);
        assert_eq!(challenger_bytes(&changed, Some(&plan)).unwrap(), bytes + 8);
        changed = plan.clone();
        changed.buffers[weight.0 as usize] += 4;
        assert_eq!(challenger_bytes(&plan, Some(&changed)).unwrap(), bytes);
    }

    #[test]
    fn shader_knob_changes_are_measured_with_identical_dispatches() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let q = graph.input("q", &[128, 64]);
        let k = graph.input("k", &[128, 64]);
        let v = graph.input("v", &[128, 64]);
        let output = graph.full_attention(q, k, v, 1, 1, 64);
        graph.set_outputs(vec![output]);
        let mut options = crate::compile::CompileOptions {
            flash_forward_coop: false,
            ..Default::default()
        };
        options.knobs.flash_ept_cap = 32;
        options.knobs.flash = crate::codegen::FlashAttentionShape {
            threads: 256,
            keys: 8,
            interleave: false,
        };
        let baseline = crate::compile::compile_with(&graph, &options);
        options.knobs.flash.interleave = true;
        let alternate = crate::compile::compile_with(&graph, &options);
        assert_eq!(baseline.dispatches, alternate.dispatches);
        assert_ne!(baseline.knobs, alternate.knobs);
        // The exact-duplicate skip is covered by `later_searches_...`.
        let programs = [baseline, alternate].map(|plan| Program {
            description: format!("interleave={}", plan.knobs.flash.interleave),
            plan,
            submission_chunks: Some(1),
            origin: None,
        });
        let (_, report) = select(
            programs,
            gpu,
            SessionOptions {
                coop: crate::CoopPolicy::Disabled,
                ..Default::default()
            },
            BuildSearchOptions {
                max_programs: 2,
                max_submission_chunks: 1,
                max_plan_bytes: 1 << 20,
                max_time: Duration::from_secs(30),
                warmup_runs: 1,
                warmup_time: Duration::ZERO,
                min_improvement: 0.99,
                tuning: TuneOptions {
                    max_time: Duration::ZERO,
                    sample_pairs: 4,
                    ..Default::default()
                },
                ..Default::default()
            },
            |session, _| {
                session.set_input("q", &[0.25; 128 * 64]);
                session.set_input("k", &[0.5; 128 * 64]);
                session.set_input("v", &[0.75; 128 * 64]);
                Ok(())
            },
            |session| {
                if session
                    .read_output(128 * 64)
                    .iter()
                    .all(|&v| (v - 0.75).abs() < 1e-5)
                {
                    Ok(())
                } else {
                    Err("attention mismatch".into())
                }
            },
        )
        .unwrap();
        assert_eq!(report.trials.len(), 2);
        assert_eq!(report.selected, 0);
        assert!(report.trials.iter().all(|trial| trial.outcome.qualified));
        assert_eq!(report.trials[1].outcome.baseline_ms.len(), 4);
        assert_eq!(report.trials[1].outcome.candidate_ms.len(), 4);
    }

    #[test]
    fn program_search_preserves_update_and_failure_contracts() {
        use crate::compile::{Dispatch, Kernel, ShaderEntry};
        use crate::schedule::{PointwiseDAG, Pw};
        let timing = crate::GpuOptions::from_env().timing;
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[2]);
        let w = graph.parameter("w", &[2]);
        let y = graph.mul(x, w);
        let loss = graph.sum_all(y);
        graph.set_outputs(vec![loss]);
        let mut plan = crate::compile::compile(&crate::autodiff::differentiate(&graph));
        // An in-program update: w -= 0.25 * grad.
        let (w, grad) = plan.param_grad_pairs[0];
        plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            input_buffers: vec![w, grad],
            output_buffer: w,
            workgroups: [1, 1, 1],
            params: vec![2, 0, 0, 0],
            kernel: Kernel::Pointwise(PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Const(0.25f32.to_bits()),
                    Pw::Mul(1, 2),
                    Pw::Sub(0, 3),
                ],
                output: 4,
            }),
            ..Default::default()
        });
        // Repeated checks, a failing challenger, and an incumbent that fails
        // the final checks after single-check exploration.
        for (checkpoint_runs, final_runs, max_programs, invalidate) in [
            (2, 0, 2, None),
            (2, 0, 2, Some("candidate")),
            (1, 2, 2, Some("baseline")),
        ] {
            let initialized = std::cell::Cell::new(0);
            let mut repeated = 0;
            let programs = ["baseline", "candidate"].map(|name| {
                let mut plan = plan.clone();
                plan.dispatches[0].label = name.into();
                Program {
                    description: name.into(),
                    plan,
                    submission_chunks: (name == "baseline").then_some(2),
                    origin: None,
                }
            });
            let result = select(
                programs,
                gpu.clone(),
                SessionOptions {
                    gpu_timing: timing,
                    ..Default::default()
                },
                BuildSearchOptions {
                    qualification_runs: checkpoint_runs,
                    final_qualification_runs: final_runs,
                    tuning: TuneOptions {
                        max_time: Duration::ZERO,
                        sample_pairs: 4,
                        ..Default::default()
                    },
                    // Identical programs: keep the first, so the injected
                    // failure reaches the final incumbent check.
                    min_improvement: 0.99,
                    warmup_runs: 2,
                    warmup_time: Duration::from_millis(1),
                    max_time: Duration::from_secs(30),
                    max_programs,
                    max_submission_chunks: 2,
                    max_plan_bytes: 1 << 20,
                    ..Default::default()
                },
                |s, incumbent| {
                    // An in-program update makes `w` search state, never shared.
                    assert!(
                        incumbent.is_none_or(|incumbent| !s.inherits_parameter(incumbent, "w"))
                    );
                    initialized.set(initialized.get() + 1);
                    s.set_input("x", &[2.0, 4.0]);
                    s.set_parameter("w", &[3.0, 5.0]);
                    Ok(())
                },
                |s| {
                    assert_eq!(s.gpu_timing(), timing);
                    assert!(s.profiling_window().is_none());
                    if initialized.get() == max_programs
                        && invalidate.is_some_and(|name| s.plan().dispatches[0].label == name)
                    {
                        repeated += 1;
                        if repeated == 2 {
                            return Err("injected repeatability failure".into());
                        }
                    }
                    assert_eq!(s.read_loss(), 26.0);
                    let mut gradient = [0.0; 2];
                    s.read_param_grad("w", &mut gradient);
                    assert_eq!(gradient, [2.0, 4.0]);
                    assert_eq!(s.read_params(&["w"])[0], [2.5, 4.0]);
                    Ok(())
                },
            );
            if invalidate == Some("baseline") {
                assert!(
                    result
                        .err()
                        .unwrap()
                        .contains("incumbent failed repeated qualification")
                );
            } else if invalidate == Some("candidate") {
                let (selected, report) = result.unwrap();
                assert_eq!(selected.plan().dispatches[0].label, "baseline");
                assert_eq!(report.trials[1].qualifications, 2);
                assert_eq!(
                    report.trials[1].outcome.decision,
                    TuneDecision::InvalidOutput
                );
                assert!(report.trials[1].outcome.candidate_ms.is_empty());
            } else {
                let (mut selected, report) = result.unwrap();
                assert!(report.trials.iter().all(|t| t.outcome.qualified));
                // The final program is checked again, its update reset each time.
                assert!(
                    report
                        .trials
                        .iter()
                        .all(|t| t.qualifications == checkpoint_runs)
                );
                assert_eq!(report.final_qualifications, 2);
                assert_eq!(report.trials.len(), max_programs);
                assert!(
                    report
                        .trials
                        .iter()
                        .all(|t| t.description.ends_with("submission_chunks=2"))
                );
                assert_eq!(selected.read_params(&["w"])[0], [3.0, 5.0]);
                selected.step();
                selected.wait();
                assert_eq!(selected.read_params(&["w"])[0], [2.5, 4.0]);
            }
        }
    }

    /// Challengers inherit both SwiGLU sources and the weight packed from
    /// them, charged once. Reuploading one source, unchanged and converted or
    /// packed, rederives that weight without losing the inherited sibling.
    #[test]
    fn challengers_inherit_and_partially_reupload_derived_parameters() {
        let gpu = crate::reference::gpu::shared_context();
        let (rows, inner, cols) = (3, 32, 3);
        let expected = 4.0 / (1.0 + (-4.0_f32).exp()) * 2.0;
        for format in ["f32", "f16", "q4"] {
            let mut graph = crate::Graph::new();
            let x = graph.input("x", &[rows, inner]);
            let mut parameter = |name| match format {
                "f32" => graph.parameter(name, &[inner, cols]),
                "f16" => graph.parameter_f16(name, &[inner, cols]),
                _ => graph.parameter_q4(name, &[inner, cols]),
            };
            let (gate, up) = (parameter("gate"), parameter("up"));
            let (gate, up) = (graph.matmul(x, gate), graph.matmul(x, up));
            let y = graph.swiglu(gate, up);
            graph.set_outputs(vec![y]);
            // The ordinary optimizer packs both projections into one derived weight.
            let (optimized, _) = crate::optimize::optimize_with_config(&graph, Default::default());
            let plan = crate::compile::compile(&optimized);
            assert_eq!(plan.derived_params.len(), 1);
            // Enough for every challenger only when inherited weights count once.
            let max_plan_bytes = 2 * plan_bytes(&plan).unwrap()
                - plan
                    .param_buffers
                    .iter()
                    .map(|entry| plan.buffers[entry.1.0 as usize].max(4))
                    .sum::<usize>();
            for device in [false, true].into_iter().filter(|&d| !d || format != "f32") {
                let initialized = std::cell::Cell::new(0);
                let skipped = std::cell::Cell::new(0);
                let programs = (0..3).map(|index| Program {
                    description: index.to_string(),
                    plan: plan.clone(),
                    submission_chunks: Some(1),
                    origin: None,
                });
                let (mut selected, report) = select(
                    programs,
                    gpu.clone(),
                    SessionOptions {
                        coop: crate::CoopPolicy::Disabled,
                        device_parameters: device.then_some(blade_graphics::Memory::Device),
                        ..Default::default()
                    },
                    BuildSearchOptions {
                        tuning: TuneOptions {
                            max_time: Duration::ZERO,
                            sample_pairs: 4,
                            ..Default::default()
                        },
                        min_improvement: 0.99,
                        warmup_runs: 1,
                        warmup_time: Duration::from_millis(1),
                        max_time: Duration::from_secs(30),
                        max_programs: 3,
                        max_plan_bytes,
                        ..Default::default()
                    },
                    |s, incumbent| {
                        let trial = initialized.get();
                        initialized.set(trial + 1);
                        s.set_input("x", &vec![0.25; rows * inner]);
                        for (index, (name, value)) in
                            [("gate", 0.5), ("up", 0.25)].into_iter().enumerate()
                        {
                            if let Some(donor) = incumbent.as_deref() {
                                assert!(s.inherits_parameter(donor, name));
                                // Each challenger reuploads one source, with
                                // unchanged values, and skips its sibling.
                                if index == trial % 2 {
                                    skipped.set(skipped.get() + 1);
                                    continue;
                                }
                            }
                            let data = vec![value; inner * cols];
                            if trial == 2 && format != "f32" {
                                let packed = if format == "f16" {
                                    data.iter()
                                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                                        .collect()
                                } else {
                                    crate::runtime::quantize_q4_0(&data, inner, cols)
                                };
                                s.set_parameter_packed(name, &packed);
                            } else {
                                s.set_parameter(name, &data);
                            }
                        }
                        Ok(())
                    },
                    |s| {
                        let actual = s.read_output(rows * cols);
                        if actual.iter().all(|&v| (v - expected).abs() < 1e-5) {
                            Ok(())
                        } else {
                            Err(format!("SwiGLU mismatch: {actual:?} vs {expected}"))
                        }
                    },
                )
                .unwrap();
                assert_eq!(skipped.get(), 2, "{format}");
                assert_eq!(report.trials.len(), 3);
                assert!(report.trials.iter().all(|t| t.outcome.qualified));
                selected.step();
                selected.wait();
                assert!(
                    selected
                        .read_output(rows * cols)
                        .iter()
                        .all(|&v| (v - expected).abs() < 1e-5)
                );
            }
        }
    }

    #[test]
    fn later_searches_resume_shared_kernel_decisions() {
        // Parallel calibration tests may complete a partial profile. Isolate
        // this context so only these two searches can update its profile.
        let gpu = Arc::new(crate::init_gpu_context_with(crate::GpuOptions::from_env()).unwrap());
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[33, 17]);
        let w = graph.parameter("w", &[17, 65]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let plan = crate::compile::compile(&graph);
        // Zero lets private kernel winners reach whole-model selection; 0.99
        // keeps every initial kernel. Each strategy runs one threshold.
        for (kernel_threshold, strategy) in [
            (0.0, crate::TuneStrategy::Sequential),
            (0.99, crate::TuneStrategy::Race),
        ] {
            let memo = Arc::new(std::sync::Mutex::new(crate::runtime::KernelMemo::default()));
            let search = || {
                select(
                    [1, 2].map(|chunks| Program {
                        description: "ordinary".into(),
                        plan: plan.clone(),
                        submission_chunks: Some(chunks),
                        origin: None,
                    }),
                    gpu.clone(),
                    SessionOptions {
                        coop: crate::CoopPolicy::Disabled,
                        ..Default::default()
                    },
                    BuildSearchOptions {
                        tuning: TuneOptions {
                            strategy,
                            calibration: if strategy == crate::TuneStrategy::Race {
                                crate::TuneCalibration::Measure
                            } else {
                                crate::TuneCalibration::Off
                            },
                            min_improvement: kernel_threshold,
                            max_time: Duration::from_secs(30),
                            sample_pairs: 4,
                            target_sample_time: Some(Duration::from_nanos(1)),
                            ..Default::default()
                        },
                        max_time: Duration::from_secs(60),
                        max_programs: 3,
                        // Private kernel winners must not bypass whole-model
                        // selection, including when loaded from the shared memo.
                        min_improvement: 0.99,
                        // Enough for both plans only when weights are counted once.
                        max_plan_bytes: 2 * plan_bytes(&plan).unwrap() - 17 * 65 * 4,
                        kernel_memo: Some(memo.clone()),
                        ..Default::default()
                    },
                    |s, _| {
                        s.set_input("x", &[0.25; 33 * 17]);
                        s.set_parameter("w", &[0.125; 17 * 65]);
                        Ok(())
                    },
                    |s| {
                        let output = s.read_output(33 * 65);
                        if output.iter().all(|&v| (v - 0.53125).abs() < 1e-5) {
                            Ok(())
                        } else {
                            Err("matmul mismatch".into())
                        }
                    },
                )
                .unwrap()
                .1
            };
            let first = search();
            assert_eq!(first.selected, 0);
            assert!(first.trials[0].kernel_tuning.is_none());
            assert_eq!(first.trials[0].qualifications, 1);
            let tuning = first.trials[1].kernel_tuning.as_ref().unwrap();
            assert!(!tuning.outcomes.is_empty() && !tuning.time_budget_exhausted);
            // The search measures the machine itself and supplies the profile.
            assert_eq!(
                first.machine_profile.is_some(),
                strategy == crate::TuneStrategy::Race
            );
            assert_eq!(tuning.machine_profile, first.machine_profile);
            assert!(tuning.calibration_time.is_zero());
            assert_eq!(first.trials[1].qualifications, 2);
            assert_eq!(first.trials[1].outcome.decision, TuneDecision::KeepBaseline);
            if kernel_threshold == 0.99 {
                assert!(
                    tuning
                        .outcomes
                        .iter()
                        .all(|outcome| outcome.selected == outcome.initial)
                );
            }
            let pairs = if first.trials[1].outcome.baseline_ms.is_empty() {
                0
            } else {
                4
            };
            if kernel_threshold == 0.99 {
                assert_eq!(pairs, 0);
            }
            assert_eq!(first.trials[1].outcome.candidate_ms.len(), pairs);
            assert!(!first.final_qualification_time.is_zero());
            assert_eq!(memo.lock().unwrap().len(), 1);
            let second = search();
            assert_eq!(second.selected, 0);
            assert!(second.trials[0].kernel_tuning.is_none());
            let tuning = second.trials[1].kernel_tuning.as_ref().unwrap();
            assert!(tuning.outcomes.is_empty());
            assert_eq!(tuning.reused_classes.len(), 1);
            assert!(tuning.calibration_time.is_zero());
            if strategy == crate::TuneStrategy::Race {
                assert!(tuning.machine_profile.is_some());
                assert_eq!(
                    tuning.machine_profile,
                    first.trials[1]
                        .kernel_tuning
                        .as_ref()
                        .unwrap()
                        .machine_profile
                );
            }
            assert_eq!(second.trials[1].qualifications, 1);
            assert_eq!(
                second.trials[1].outcome.decision,
                TuneDecision::KeepBaseline
            );
            assert_eq!(second.trials[1].outcome.baseline_ms.len(), pairs);
            assert_eq!(second.trials[1].outcome.candidate_ms.len(), pairs);
            for report in [&first, &second] {
                // Same dispatches with a different submission count still get timed.
                assert_eq!(report.trials[2].outcome.baseline_ms.len(), 4);
                assert_eq!(report.trials[2].outcome.candidate_ms.len(), 4);
            }
        }
    }

    #[test]
    fn untuned_fallback_survives_bounds_and_failed_tuning() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[33, 17]);
        let w = graph.parameter("w", &[17, 65]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let plan = crate::compile::compile(&graph);
        let runtime = SessionOptions {
            coop: crate::CoopPolicy::Disabled,
            ..Default::default()
        };
        // Keep cold shader compilation outside the deadline test.
        // `SHARED_PIPELINES` holds weak references, so this session must stay
        // alive across all cases to keep the compiled pipeline resident.
        let mut warm = Session::with_context_opts(plan.clone(), gpu.clone(), runtime.clone());
        warm.step();
        warm.wait();
        // Far longer than one warm trial of this matmul (even under CI GPU
        // contention where Metal compile+qualify can take ~500 ms), so only
        // the challenger's sleep can exhaust it. Earlier cases also stretch
        // the deadline to four times any observed baseline trial duration for
        // slower runners (coverage builds on lavapipe).
        let mut deadline = Duration::from_secs(2);
        for case in ["program", "memory", "qualification", "deadline"] {
            let initialized = std::cell::Cell::new(0);
            let mut checks = 0;
            let mut untuned = Vec::new();
            let (mut session, report) = select(
                [Program {
                    description: "ordinary".into(),
                    plan: plan.clone(),
                    submission_chunks: Some(1),
                    origin: None,
                }],
                gpu.clone(),
                runtime.clone(),
                BuildSearchOptions {
                    max_programs: if case == "program" { 1 } else { 2 },
                    max_plan_bytes: if case == "memory" {
                        plan_bytes(&plan).unwrap()
                    } else {
                        1 << 20
                    },
                    max_time: if case == "deadline" {
                        deadline
                    } else {
                        Duration::from_secs(30)
                    },
                    warmup_runs: 1,
                    warmup_time: Duration::ZERO,
                    tuning: TuneOptions {
                        max_time: Duration::from_secs(1),
                        sample_pairs: 4,
                        target_sample_time: Some(Duration::from_nanos(1)),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                |session, incumbent| {
                    initialized.set(initialized.get() + 1);
                    if incumbent.is_none() {
                        untuned = session.plan().dispatches.clone();
                    } else if case == "deadline" {
                        std::thread::sleep(deadline);
                    }
                    session.set_input("x", &[0.25; 33 * 17]);
                    session.set_parameter("w", &[0.125; 17 * 65]);
                    Ok(())
                },
                |session| {
                    checks += 1;
                    assert!(
                        session
                            .read_output(33 * 65)
                            .iter()
                            .all(|&x| (x - 0.53125).abs() < 1e-5)
                    );
                    // The baseline and pre-tuning check pass; reject the tuned
                    // candidate, then requalify the preserved baseline.
                    if case == "qualification" && checks == 3 {
                        Err("injected post-tuning qualification failure".into())
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap();
            assert_eq!(report.selected, 0, "{case}");
            assert!(report.trials[0].outcome.qualified);
            assert!(report.trials[0].kernel_tuning.is_none());
            assert_eq!(session.plan().dispatches, untuned, "{case}");
            if case != "deadline" {
                deadline = deadline.max(report.trials[0].outcome.elapsed * 4);
            }
            match case {
                "program" => {
                    assert_eq!(report.trials.len(), 1);
                    assert!(report.truncated);
                }
                "memory" => {
                    assert_eq!(initialized.get(), 1);
                    assert_eq!(
                        report.trials[1].outcome.decision,
                        TuneDecision::ScratchLimit
                    );
                }
                "qualification" => {
                    assert_eq!(report.trials[1].qualifications, 2);
                    assert_eq!(
                        report.trials[1].outcome.decision,
                        TuneDecision::InvalidOutput
                    );
                    assert!(!report.final_qualification_time.is_zero());
                }
                "deadline" => {
                    let t0 = &report.trials[0];
                    assert_eq!(
                        report.trials.len(),
                        2,
                        "deadline {deadline:?}, search {:?}, untuned trial {:?} \
                         (construct {:?}, init {:?}, copy {:?}, qualify {:?})",
                        report.elapsed,
                        t0.outcome.elapsed,
                        t0.construction_time,
                        t0.initialization_time,
                        t0.state_copy_time,
                        t0.qualification_time,
                    );
                    assert_eq!(report.trials[1].outcome.decision, TuneDecision::TimeBudget);
                    assert!(report.trials[1].outcome.baseline_ms.is_empty());
                    assert!(report.truncated);
                }
                _ => unreachable!(),
            }
            session.step();
            session.wait();
            assert!(
                session
                    .read_output(33 * 65)
                    .iter()
                    .all(|&x| (x - 0.53125).abs() < 1e-5)
            );
        }
        drop(warm);
    }

    /// Identical programs never replace the first, so only the stop rules end
    /// these searches.
    fn identical_programs(count: usize) -> impl Iterator<Item = Program> {
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[4]);
        let y = graph.neg(x);
        graph.set_outputs(vec![y]);
        let plan = crate::compile::compile(&graph);
        (0..count).map(move |index| Program {
            description: index.to_string(),
            plan: plan.clone(),
            submission_chunks: Some(1),
            origin: None,
        })
    }

    #[test]
    fn refreshes_inputs_for_every_execution_and_rejects_failed_refreshes() {
        let gpu = crate::reference::gpu::shared_context();
        for fail_challenger in [false, true] {
            let mut refreshed = 0;
            let mut checked = 0;
            let programs = identical_programs(2).map(|mut program| {
                program.plan.dispatches[0].label = program.description.clone();
                program
            });
            let options = BuildSearchOptions {
                tuning: TuneOptions {
                    sample_pairs: 4,
                    ..Default::default()
                },
                max_programs: 2,
                max_time: Duration::from_secs(30),
                min_improvement: 0.99,
                warmup_runs: 2,
                warmup_time: Duration::ZERO,
                ..Default::default()
            };
            let (mut session, report) = super::select(
                programs.fuse(),
                |_, _| {},
                gpu.clone(),
                SessionOptions::default(),
                BuildSearchReport {
                    options,
                    ..Default::default()
                },
                Instant::now(),
                (
                    |session: &mut Session, _: Option<&mut Session>| {
                        // Qualification cannot pass without the refresh callback.
                        session.set_input("x", &[99.0; 4]);
                        Ok(())
                    },
                    |session: &mut Session| {
                        refreshed += 1;
                        if fail_challenger && session.plan().dispatches[0].label == "1" {
                            return Err("injected input refresh failure".into());
                        }
                        session.set_input("x", &[1.0, 2.0, 3.0, 4.0]);
                        Ok(())
                    },
                    |session: &Session| {
                        checked += 1;
                        assert_eq!(session.read_output(4), [-1.0, -2.0, -3.0, -4.0]);
                        Ok(())
                    },
                ),
            )
            .unwrap();
            assert_eq!(report.selected, 0);
            assert!(
                report
                    .trials
                    .iter()
                    .all(|t| !t.input_refresh_time.is_zero())
            );
            if fail_challenger {
                assert_eq!(refreshed, 3);
                assert_eq!(checked, 2);
                assert_eq!(
                    report.trials[1].outcome.decision,
                    TuneDecision::InvalidOutput
                );
                assert!(
                    report.trials[1]
                        .outcome
                        .failure
                        .as_ref()
                        .unwrap()
                        .contains("input refresh")
                );
            } else {
                assert_eq!(refreshed, checked + 2 * 2 + 2 * 4);
                assert_eq!(report.trials[1].outcome.baseline_ms.len(), 4);
                assert_eq!(report.trials[1].outcome.candidate_ms.len(), 4);
            }
            session.step();
            session.wait();
            assert_eq!(session.read_output(4), [-1.0, -2.0, -3.0, -4.0]);
        }
    }

    fn stop_rule_search(options: BuildSearchOptions) -> (Session, BuildSearchReport) {
        let gpu = crate::reference::gpu::shared_context();
        // Warm the kernels before starting the patience-limited search.
        let mut warm = Session::with_context_opts(
            identical_programs(1).next().unwrap().plan,
            gpu.clone(),
            SessionOptions::default(),
        );
        warm.step();
        warm.wait();
        drop(warm);
        select(
            identical_programs(8).map(|mut program| {
                program.plan.dispatches[0].label = program.description.clone();
                program
            }),
            gpu,
            SessionOptions::default(),
            BuildSearchOptions {
                tuning: TuneOptions {
                    sample_pairs: 4,
                    ..Default::default()
                },
                min_improvement: 0.99,
                warmup_runs: 1,
                warmup_time: Duration::from_millis(1),
                max_programs: 8,
                max_plan_bytes: 1 << 20,
                ..options
            },
            |s, _| {
                s.set_input("x", &[1.0, 2.0, 3.0, 4.0]);
                Ok(())
            },
            |s| {
                if s.read_output(4) == [-1.0, -2.0, -3.0, -4.0] {
                    Ok(())
                } else {
                    Err("negation mismatch".into())
                }
            },
        )
        .unwrap()
    }

    #[test]
    fn patience_stops_after_trials_without_a_new_incumbent() {
        let (_, report) = stop_rule_search(BuildSearchOptions {
            max_time: Duration::from_secs(60),
            patience: Some(2),
            ..Default::default()
        });
        assert_eq!(report.selected, 0);
        assert_eq!(report.trials.len(), 3);
        assert!(report.patience_exhausted && report.truncated);
        assert!(!report.deadline_reserved);
        // Challengers ran beside the incumbent after its own check.
        assert!(!report.final_qualification_time.is_zero());
    }

    #[test]
    fn no_comparison_starts_that_cannot_finish() {
        // Test the reservation policy with explicit elapsed times. Sleeping in
        // a GPU search makes this depend on CI load: a slow comparison can hit
        // the hard deadline before the next iteration can reserve any time.
        let budget = Duration::from_millis(1150);
        let costs = VecDeque::from([
            Duration::from_millis(600),
            Duration::from_millis(400),
            Duration::from_millis(800),
        ]);
        for (elapsed_ms, must_stop) in [(700, false), (750, false), (751, true), (800, true)] {
            assert_eq!(
                comparison_exceeds_deadline(&costs, Duration::from_millis(elapsed_ms), budget),
                must_stop,
                "reserve the fastest complete comparison after {elapsed_ms} ms",
            );
        }
        // Without a complete comparison there is no estimate to reserve.
        assert!(!comparison_exceeds_deadline(
            &VecDeque::new(),
            Duration::from_millis(800),
            budget,
        ));
    }

    #[test]
    fn early_arithmetic_shares_probe_time_and_reserves_its_comparisons() {
        let seconds = Duration::from_secs;
        assert_eq!(kernel_probe_budget(seconds(30), seconds(2), 0), seconds(28));
        assert_eq!(kernel_probe_budget(seconds(30), seconds(2), 2), seconds(8));
        assert_eq!(
            kernel_probe_budget(seconds(5), seconds(2), 2),
            Duration::ZERO
        );
        assert_eq!(
            kernel_probe_budget(seconds(30), Duration::ZERO, 2),
            seconds(10)
        );
        assert_eq!(
            kernel_probe_budget(Duration::ZERO, seconds(2), 2),
            Duration::ZERO
        );
        assert_eq!(
            kernel_probe_budget(seconds(30), seconds(2), usize::MAX),
            Duration::ZERO
        );
    }

    #[test]
    fn cached_attention_search_restores_state() {
        let gpu = crate::reference::gpu::shared_context();
        for (capacity, block, position, window, valid, dim) in
            [(7, 3, 0, 3, 2, 4), (96, 1, 95, 37, 1, 4)]
        {
            let mut graph = crate::Graph::new();
            let q = graph.input("q", &[block, 2 * dim]);
            let k = graph.parameter("k", &[capacity, dim]);
            let v = graph.parameter("v", &[capacity, dim]);
            let pos = graph.input_u32("position", &[1]);
            let len = graph.input_u32("valid", &[1]);
            // At position zero a missing reset doubles K and halves V again.
            let new_k = graph.scale(k, 2.0);
            let new_v = graph.scale(v, 0.5);
            let k = graph.cache_write_prefix(new_k, k, pos, len);
            let v = graph.cache_write_prefix(new_v, v, pos, len);
            let output = graph.cached_block_attention(q, k, v, pos, len, 2, 1, dim as u32, window);
            graph.set_outputs(vec![output]);
            // Kernel numerics (unequal scores, ragged windows, wide heads) are
            // covered by gemma_inference_ops. Here uniform attention isolates
            // the search runner's mutation/reset and rejection contract.
            let inputs = vec![0.0; block * 2 * dim];
            let original: Vec<Vec<f32>> = [0.2, 0.7]
                .iter()
                .map(|factor| {
                    (0..capacity * dim)
                        .map(|i| (i as f32 * factor).cos())
                        .collect()
                })
                .collect();
            let mut changed = original.clone();
            for (i, &factor) in [2.0, 0.5].iter().enumerate() {
                for row in 0..valid {
                    for col in 0..dim {
                        changed[i][(position + row) * dim + col] =
                            original[i][row * dim + col] * factor;
                    }
                }
            }
            let mut expected = Vec::new();
            for row in 0..valid {
                let end = position + row + 1;
                let begin = if window == 0 {
                    0
                } else {
                    end.saturating_sub(window as usize)
                };
                for col in 0..2 * dim {
                    expected.push(
                        (begin..end)
                            .map(|token| f64::from(changed[1][token * dim + col % dim]))
                            .sum::<f64>()
                            / (end - begin) as f64,
                    );
                }
            }
            // Baseline, invalid output, a split challenger, a shared mutation.
            let programs = [1, 1, 4, 1].into_iter().map(|splits| {
                let plan = crate::compile::compile_with(
                    &graph,
                    &crate::compile::CompileOptions {
                        cached_attention_splits: Some(splits),
                        ..Default::default()
                    },
                );
                Program {
                    description: splits.to_string(),
                    plan,
                    submission_chunks: Some(splits as usize),
                    origin: None,
                }
            });
            let mut index = 0;
            let (mut selected, report) = select(
                programs,
                gpu.clone(),
                SessionOptions {
                    coop: crate::CoopPolicy::Disabled,
                    ..Default::default()
                },
                BuildSearchOptions {
                    tuning: TuneOptions {
                        sample_pairs: 4,
                        max_time: Duration::from_secs(1),
                        ..Default::default()
                    },
                    warmup_runs: 2,
                    warmup_time: Duration::from_millis(1),
                    max_time: Duration::from_secs(60),
                    max_programs: 4,
                    max_plan_bytes: 1 << 20,
                    ..Default::default()
                },
                |s, incumbent| {
                    if let Some(ref baseline) = incumbent {
                        assert_eq!(baseline.read_params(&["k", "v"]), original);
                    }
                    s.set_input("q", &inputs);
                    s.set_input_u32("position", &[position as u32]);
                    s.set_input_u32("valid", &[valid as u32]);
                    s.set_parameter("k", &original[0]);
                    s.set_parameter("v", &original[1]);
                    if index == 1 {
                        s.set_input("q", &vec![f32::NAN; inputs.len()]);
                    } else if index == 3 {
                        s.share_parameter_from(incumbent.unwrap(), "k").unwrap();
                    }
                    index += 1;
                    Ok(())
                },
                |s| {
                    let actual = s.read_output(valid * 2 * dim);
                    assert_eq!(s.read_params(&["k", "v"]), changed);
                    if actual
                        .iter()
                        .zip(&expected)
                        .all(|(&a, &b)| a.is_finite() && (f64::from(a) - b).abs() < 2e-5)
                    {
                        Ok(())
                    } else {
                        Err("independent complete-output attention reference mismatch".into())
                    }
                },
            )
            .unwrap();
            assert_eq!(report.trials.len(), 4);
            assert!(!report.truncated);
            assert!(report.trials[0].outcome.qualified);
            assert!(!report.trials[1].outcome.qualified);
            let split = &report.trials[2];
            assert!(split.outcome.qualified && split.snapshot_bytes == capacity * dim * 4 * 2);
            assert!(!report.trials[3].outcome.qualified);
            assert!(
                report.trials[3]
                    .outcome
                    .failure
                    .as_ref()
                    .unwrap()
                    .contains("private writable")
            );
            assert_eq!(selected.read_params(&["k", "v"]), original);
            selected.step();
            selected.wait();
            assert_eq!(selected.read_params(&["k", "v"]), changed);
            assert!(
                SearchState::capture(&mut selected, 0)
                    .err()
                    .unwrap()
                    .contains("byte budget")
            );
            selected.set_learning_rate(0.1);
            assert!(
                SearchState::capture(&mut selected, 1 << 20)
                    .err()
                    .unwrap()
                    .contains("optimizers")
            );
        }
    }

    #[test]
    fn submission_probes_run_in_place_and_skip_duplicate_measured_plans() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[4]);
        let y = graph.neg(x);
        graph.set_outputs(vec![y]);
        let base_plan = crate::compile::compile(&graph);
        let mut alt_plan = base_plan.clone();
        alt_plan.dispatches[0].label = "alt".into();
        // Trial 0: fallback (submission_chunks=None -> queues 2 and 4).
        // Trial 1: distinct losing challenger (`alt_plan`).
        // Trial 2: duplicate of losing `alt_plan` -> skips paired timing.
        // Plus in-place submission probes for chunks=2 and chunks=4.
        let programs = [
            Program {
                description: "base".into(),
                plan: base_plan,
                submission_chunks: None,
                origin: None,
            },
            Program {
                description: "alt-1".into(),
                plan: alt_plan.clone(),
                submission_chunks: Some(1),
                origin: None,
            },
            Program {
                description: "alt-2".into(),
                plan: alt_plan,
                submission_chunks: Some(1),
                origin: None,
            },
        ];
        let initialized = std::cell::Cell::new(0usize);
        let (mut session, report) = select(
            programs,
            gpu,
            SessionOptions::default(),
            BuildSearchOptions {
                tuning: TuneOptions {
                    max_time: Duration::ZERO,
                    sample_pairs: 4,
                    ..Default::default()
                },
                min_improvement: 0.99,
                warmup_runs: 1,
                warmup_time: Duration::ZERO,
                max_time: Duration::from_secs(30),
                max_programs: 8,
                max_submission_chunks: 4,
                max_plan_bytes: 1 << 20,
                ..Default::default()
            },
            |s, _| {
                initialized.set(initialized.get() + 1);
                s.set_input("x", &[1.0, 2.0, 3.0, 4.0]);
                Ok(())
            },
            |s| {
                if s.read_output(4) == [-1.0, -2.0, -3.0, -4.0] {
                    Ok(())
                } else {
                    Err("negation mismatch".into())
                }
            },
        )
        .unwrap();
        // Only the 3 Program trials called `initialize`; in-place chunk probes did not.
        assert_eq!(initialized.get(), 3);
        assert_eq!(report.trials.len(), 5);
        assert!(report.trials.iter().all(|t| t.outcome.qualified));
        // The duplicate losing challenger skipped paired measurement.
        let dup = report
            .trials
            .iter()
            .find(|t| t.description.starts_with("alt-2"))
            .unwrap();
        assert_eq!(dup.outcome.decision, TuneDecision::KeepBaseline);
        assert!(dup.outcome.baseline_ms.is_empty());
        assert!(dup.outcome.candidate_ms.is_empty());
        // Both submission probes ran in place with zero construction/init cost.
        for chunks in [2, 4] {
            let probe = report
                .trials
                .iter()
                .find(|t| {
                    t.description
                        .ends_with(&format!("submission_chunks={chunks}"))
                })
                .unwrap();
            assert!(probe.construction_time.is_zero());
            assert!(probe.initialization_time.is_zero());
            assert_eq!(probe.snapshot_bytes, 0);
            assert_eq!(probe.outcome.baseline_ms.len(), 4);
            assert_eq!(probe.outcome.candidate_ms.len(), 4);
        }
        session.step();
        session.wait();
        assert_eq!(session.read_output(4), [-1.0, -2.0, -3.0, -4.0]);
    }

    #[test]
    fn warmed_incumbent_skips_redundant_baseline_warmup_on_later_trials() {
        let gpu = crate::reference::gpu::shared_context();
        let programs = identical_programs(3).map(|mut program| {
            program.plan.dispatches[0].label = program.description.clone();
            program
        });
        let mut baseline_refreshes = 0usize;
        let mut cand1_refreshes = 0usize;
        let mut cand2_refreshes = 0usize;
        let options = BuildSearchOptions {
            tuning: TuneOptions {
                max_time: Duration::ZERO,
                sample_pairs: 4,
                ..Default::default()
            },
            max_programs: 3,
            max_time: Duration::from_secs(30),
            min_improvement: 0.99,
            warmup_runs: 2,
            warmup_time: Duration::ZERO,
            ..Default::default()
        };
        let (_, report) = super::select(
            programs.fuse(),
            |_, _| {},
            gpu,
            SessionOptions::default(),
            BuildSearchReport {
                options,
                ..Default::default()
            },
            Instant::now(),
            (
                |session: &mut Session, _: Option<&mut Session>| {
                    session.set_input("x", &[99.0; 4]);
                    Ok(())
                },
                |session: &mut Session| {
                    match session.plan().dispatches[0].label.as_str() {
                        "0" => baseline_refreshes += 1,
                        "1" => cand1_refreshes += 1,
                        "2" => cand2_refreshes += 1,
                        other => panic!("unexpected label {other}"),
                    }
                    session.set_input("x", &[1.0, 2.0, 3.0, 4.0]);
                    Ok(())
                },
                |session: &Session| {
                    assert_eq!(session.read_output(4), [-1.0, -2.0, -3.0, -4.0]);
                    Ok(())
                },
            ),
        )
        .unwrap();
        assert_eq!(report.selected, 0);
        assert_eq!(report.trials.len(), 3);
        // Trial 1 warms both baseline and cand1 (2 runs each) + 4 pairs.
        // Trial 2 skips baseline warmup (0 warmup runs) + 4 pairs, warming only cand2 (2 runs).
        // Baseline also has 1 initial qualification + 1 final requalification.
        assert_eq!(cand1_refreshes, 1 + 2 + 4);
        assert_eq!(cand2_refreshes, 1 + 2 + 4);
        assert_eq!(baseline_refreshes, 1 + (2 + 4) + 4 + 1);
    }

    #[test]
    fn frontier_duplicate_lowered_plans_are_skipped_before_session_build() {
        let gpu = crate::reference::gpu::shared_context();
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[4]);
        let y = graph.neg(x);
        graph.set_outputs(vec![y]);
        let base_plan = crate::compile::compile(&graph);
        let mut alt_plan = base_plan.clone();
        alt_plan.dispatches[0].label = "alt".into();
        // Frontier emits: base (form 0), duplicate base (form 1), alt (form 2), duplicate alt (form 3).
        let programs = [
            ("base-0", base_plan.clone(), 0),
            ("base-dup", base_plan, 1),
            ("alt-0", alt_plan.clone(), 2),
            ("alt-dup", alt_plan, 3),
        ]
        .map(|(desc, plan, form)| Program {
            description: desc.into(),
            plan,
            submission_chunks: None,
            origin: Some(Origin { form, choice: 0 }),
        });
        let initialized = std::cell::Cell::new(0usize);
        let (_, report) = select(
            programs,
            gpu,
            SessionOptions::default(),
            BuildSearchOptions {
                tuning: TuneOptions {
                    max_time: Duration::ZERO,
                    sample_pairs: 4,
                    ..Default::default()
                },
                min_improvement: 0.99,
                warmup_runs: 1,
                warmup_time: Duration::ZERO,
                max_time: Duration::from_secs(30),
                max_programs: 8,
                max_submission_chunks: 1,
                max_plan_bytes: 1 << 20,
                ..Default::default()
            },
            |s, _| {
                initialized.set(initialized.get() + 1);
                s.set_input("x", &[1.0, 2.0, 3.0, 4.0]);
                Ok(())
            },
            |s| {
                if s.read_output(4) == [-1.0, -2.0, -3.0, -4.0] {
                    Ok(())
                } else {
                    Err("negation mismatch".into())
                }
            },
        )
        .unwrap();
        // Both duplicate lowered plans were skipped before building or initializing a session.
        assert_eq!(initialized.get(), 2);
        assert_eq!(report.trials.len(), 2);
        assert!(report.trials[0].description.starts_with("base-0"));
        assert!(report.trials[1].description.starts_with("alt-0"));
    }
}
