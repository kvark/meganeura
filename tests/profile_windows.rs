//! Windowed profiling must preserve a complete replay and stitch one timing
//! sample per dispatch. A small artificial timestamp budget reaches the same
//! path as a production plan that exceeds Blade's limit.

use crate::support::chain;
use meganeura::profiler::{CaptureOptions, capture_session_profile};
use meganeura::train::SessionConfig;
use meganeura::{GpuOptions, Session, init_gpu_context_with};
use std::sync::{Arc, OnceLock};

fn timing_context() -> Option<Arc<blade_graphics::Context>> {
    static CONTEXT: OnceLock<Option<Arc<blade_graphics::Context>>> = OnceLock::new();
    CONTEXT
        .get_or_init(|| {
            init_gpu_context_with(GpuOptions {
                timing: true,
                ..GpuOptions::from_env()
            })
            .ok()
            .map(Arc::new)
        })
        .clone()
}

/// Relative agreement, for a result whose exact `f32` bits depend on the
/// summation order.
fn close(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.is_finite()
                && y.is_finite()
                && (x - y).abs() <= tolerance * (1.0 + x.abs().max(y.abs()))
        })
}

#[test]
fn result_comparison_rejects_nonfinite_values() {
    assert!(close(&[1.0], &[1.0 + 1.0e-5], 1.0e-4));
    assert!(!close(&[1.01], &[1.0], 1.0e-4));
    for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(!close(&[value], &[1.0], 1.0e-4));
        assert!(!close(&[1.0], &[value], 1.0e-4));
        assert!(!close(&[value], &[value], 1.0e-4));
    }
}

const LAYERS: usize = 6;
const ROWS: usize = 32;
const DIM: usize = 32;

/// The seeded chain with its input set.
fn chain_session(config: SessionConfig<'static>) -> Session {
    let (mut session, _) = meganeura::train::build(&chain::build_chain(LAYERS, ROWS, DIM), config);
    chain::seed(&mut session, LAYERS, DIM);
    session.set_input("x", &chain::input(ROWS, DIM));
    session
}

fn build_session() -> Session {
    let mut config = SessionConfig::inference_from_env_on(crate::support::gpu::gpu());
    config.runtime.gpu_timing = false;
    chain_session(config)
}

fn build_timed_session() -> Option<Session> {
    let base = SessionConfig::inference_from_env_on(timing_context()?);
    let config = SessionConfig {
        runtime: meganeura::SessionOptions {
            gpu_timing: true,
            ..base.runtime
        },
        ..base
    };
    Some(chain_session(config))
}

fn run_unprofiled() -> Vec<f32> {
    let mut session = build_session();
    session.step();
    session.wait();
    let mut out = vec![0.0f32; ROWS * DIM];
    session.read_output_by_index(0, &mut out);
    out
}

#[test]
fn chunked_trace_keeps_intermediate_submission_timings() {
    let Some(mut session) = build_timed_session() else {
        eprintln!("SKIP: selected device cannot timestamp GPU passes");
        return;
    };
    let gpu = timing_context().unwrap();
    if let Ok(expected) = std::env::var("MEGANEURA_EXPECT_DEVICE_NAME") {
        assert_eq!(gpu.device_information().device_name, expected);
        assert!(!gpu.device_information().is_software_emulated);
        let memory = gpu.memory_stats();
        assert!(memory.budget.saturating_sub(memory.usage) >= 2 << 30);
    }
    let reference = run_unprofiled();
    session.set_submission_chunks(4);
    session.step();
    session.wait();
    let mut out = vec![0.0; ROWS * DIM];
    session.read_output_by_index(0, &mut out);
    assert!(close(&out, &reference, 1.0e-4));
    let path = std::env::temp_dir().join(format!(
        "meganeura-chunk-trace-{}-{}.pftrace",
        std::process::id(),
        meganeura::profiler::now_ns(),
    ));
    meganeura::profiler::save(&path).unwrap();
    let trace = std::fs::read(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    for chunk in 1..=4 {
        let name = format!("step {chunk}/4");
        assert!(
            trace
                .windows(name.len())
                .any(|bytes| bytes == name.as_bytes()),
            "missing timestamp label {name}",
        );
    }
    println!("chunk_trace_verified submissions=4");
}

#[test]
fn a_windowed_step_is_a_complete_replay() {
    sanity_check_reference();
    let mut reference_session = build_session();
    let mut session = build_session();
    let dispatch_count = session.plan().dispatches.len();
    let mut out = vec![0.0f32; ROWS * DIM];
    let mut reference = vec![0.0f32; ROWS * DIM];

    let middle = dispatch_count / 2;
    let windows = [
        0..1,
        1..4.min(dispatch_count),
        middle.saturating_sub(1)..(middle + 2).min(dispatch_count),
        dispatch_count - 1..dispatch_count,
        0..dispatch_count,
    ];
    for (replay, window) in windows.into_iter().enumerate() {
        let x = varied_input(replay as u32 + 1);
        reference_session.set_input("x", &x);
        reference_session.step();
        reference_session.wait();
        reference_session.read_output_by_index(0, &mut reference);

        session.set_profiling_window(Some(window.clone()));
        session.set_input("x", &x);
        session.step();
        session.wait();
        session.read_output_by_index(0, &mut out);
        assert_eq!(
            out, reference,
            "window {window:?} of {dispatch_count} changed the result"
        );
    }
    session.set_profiling_window(None);
}

/// A different activation per replay, still in the range the fixture uses.
fn varied_input(replay: u32) -> Vec<f32> {
    (0..ROWS * DIM)
        .map(|i| ((i as u32 * 7 + replay * 31) % 97) as f32 * 0.01 - 0.48)
        .collect()
}

fn sanity_check_reference() -> Vec<f32> {
    let reference = run_unprofiled();
    assert!(
        reference.iter().all(|v| v.is_finite()),
        "reference output is not finite"
    );
    let spread = reference.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))
        - reference.iter().fold(f32::INFINITY, |a, &b| a.min(b));
    assert!(
        spread > 0.1,
        "reference output is nearly constant: {spread}"
    );
    reference
}

#[test]
fn windowed_capture_times_every_dispatch_and_preserves_the_result() {
    let Some(mut session) = build_timed_session() else {
        eprintln!("SKIP: selected device cannot timestamp GPU passes");
        return;
    };
    let reference = sanity_check_reference();
    let dispatch_count = session.plan().dispatches.len();
    assert!(
        dispatch_count > 8,
        "the chain compiled to only {dispatch_count} dispatches; \
         it can no longer exercise multiple windows"
    );

    const SAMPLES: usize = 2;
    let profile = capture_session_profile(
        &mut session,
        |session| session.set_input("x", &chain::input(ROWS, DIM)),
        CaptureOptions {
            samples: SAMPLES,
            include_pipeline_statistics: false,
            max_timed_passes_per_replay: Some(5),
            ..CaptureOptions::default()
        },
    )
    .expect("windowed capture");

    let expected_windows = dispatch_count.div_ceil(3);
    assert_eq!(
        profile.measurement.window_count, expected_windows,
        "{dispatch_count} dispatches at three per replay"
    );
    assert!(
        profile.measurement.window_count > 1,
        "this test is only meaningful with more than one window"
    );
    assert!(
        profile.measurement.max_window_dispatches <= 3,
        "a window exceeded the requested budget: {}",
        profile.measurement.max_window_dispatches
    );
    assert_eq!(
        profile.measurement.profiled_wall_samples_ms.len(),
        SAMPLES,
        "one summed wall-time entry per sample"
    );
    let gpu_share = profile
        .measurement
        .timestamped_gpu_share_of_profiled_wall_pct;
    assert!(
        (0.0..=100.1).contains(&gpu_share),
        "GPU time from all windows was compared with only one replay's wall time: {gpu_share}%"
    );

    assert_eq!(profile.dispatches.len(), dispatch_count);
    for (index, dispatch) in profile.dispatches.iter().enumerate() {
        assert_eq!(dispatch.index, index);
        assert_eq!(
            dispatch.timing_samples_ms.len(),
            SAMPLES,
            "dispatch {index} ({}) was timed {} times",
            dispatch.label,
            dispatch.timing_samples_ms.len()
        );
        assert!(
            dispatch.timing_samples_ms.iter().all(|ms| ms.is_finite()),
            "dispatch {index} ({}) has a non-finite timing",
            dispatch.label
        );
        assert_eq!(
            dispatch.timestamp_label, dispatch.label,
            "dispatch {index} was attributed to the wrong pass"
        );
    }

    let mut out = vec![0.0f32; ROWS * DIM];
    session.read_output_by_index(0, &mut out);
    // Replay windows change f32 reduction order; measured relative drift was
    // 2.7e-5 on Intel, well below the error from a missing or repeated pass.
    assert!(
        close(&out, &reference, 1.0e-4),
        "windowed profiling changed the result"
    );
}

#[test]
fn a_plan_within_the_budget_is_captured_in_one_replay() {
    let Some(mut session) = build_timed_session() else {
        eprintln!("SKIP: selected device cannot timestamp GPU passes");
        return;
    };
    let dispatch_count = session.plan().dispatches.len();

    let profile = capture_session_profile(
        &mut session,
        |session| session.set_input("x", &chain::input(ROWS, DIM)),
        CaptureOptions {
            samples: 1,
            include_pipeline_statistics: false,
            ..CaptureOptions::default()
        },
    )
    .expect("single-window capture");

    assert_eq!(profile.measurement.window_count, 1);
    assert_eq!(
        profile.measurement.max_window_dispatches, dispatch_count,
        "the single window must cover the plan"
    );
    assert_eq!(profile.measurement.profiled_wall_samples_ms.len(), 1);
    // The ordinary step is timed as well: one pass for the whole plan, and
    // the host time around it.
    let measurement = &profile.measurement;
    assert_eq!(measurement.grouped_gpu_samples_ms.len(), 1);
    assert!(measurement.grouped_gpu_median_ms > 0.0);
    assert!(measurement.grouped_encode_median_ms > 0.0);
    assert!(
        measurement.grouped_wall_median_ms >= measurement.grouped_encode_median_ms,
        "the step's wall time includes recording it"
    );
    assert_eq!(
        session.profiling_window(),
        None,
        "the capture left the session timing a window"
    );
    for dispatch in &profile.dispatches {
        assert_eq!(dispatch.timing_samples_ms.len(), 1);
        assert_eq!(dispatch.timestamp_label, dispatch.label);
    }
}

#[test]
fn a_failed_capture_leaves_the_session_unprofiled() {
    let mut session = build_session();
    let error = capture_session_profile(
        &mut session,
        |session| session.set_input("x", &chain::input(ROWS, DIM)),
        CaptureOptions {
            samples: 1,
            include_pipeline_statistics: false,
            ..CaptureOptions::default()
        },
    )
    .expect_err("a context without timestamp pools cannot be captured");
    eprintln!("capture failed as expected: {error}");

    assert_eq!(
        session.profiling_window(),
        None,
        "the session was left timing a window after a failed capture"
    );

    let mut out = vec![0.0f32; ROWS * DIM];
    session.set_input("x", &chain::input(ROWS, DIM));
    session.step();
    session.wait();
    session.read_output_by_index(0, &mut out);
    assert!(out.iter().all(|v| v.is_finite()));
    assert_eq!(out, run_unprofiled(), "the later step did not match");
}

/// Two 3×3 convolutions of one input. Each becomes a Winograd sequence whose
/// weight transform depends on parameters only, so an ordinary step runs it
/// once and reuses the result.
const CONV_CHANNELS: u32 = 64;
const CONV_SIDE: u32 = 8;

fn winograd_pair_session() -> Option<Session> {
    // The Winograd rewrite needs 4096 channel pairs.
    const CHANNELS: u32 = CONV_CHANNELS;
    const SIDE: u32 = CONV_SIDE;
    let elements = (CHANNELS * SIDE * SIDE) as usize;
    let mut g = meganeura::Graph::new();
    let x = g.input("x", &[elements]);
    let mut outputs = Vec::new();
    for name in ["k0", "k1"] {
        let kernel = g.parameter(name, &[(CHANNELS * CHANNELS * 9) as usize]);
        outputs.push(g.conv2d(x, kernel, 1, CHANNELS, SIDE, SIDE, CHANNELS, 3, 3, 1, 1));
    }
    g.set_outputs(outputs);

    let base = SessionConfig::inference_from_env_on(timing_context()?);
    let config = SessionConfig {
        runtime: meganeura::SessionOptions {
            gpu_timing: true,
            ..base.runtime
        },
        ..base
    };
    let (mut session, _) = meganeura::train::build(&g, config);
    for (seed, name) in ["k0", "k1"].into_iter().enumerate() {
        let kernel: Vec<f32> = (0..CHANNELS * CHANNELS * 9)
            .map(|i| ((i as usize + seed * 5) as f32 * 0.13).sin() * 0.2)
            .collect();
        session.set_parameter(name, &kernel);
    }
    session.set_input("x", &chain::input(1, elements));
    Some(session)
}

#[test]
fn capture_times_parameter_invariant_dispatches_and_reports_barrier_groups() {
    let Some(mut session) = winograd_pair_session() else {
        eprintln!("SKIP: selected device cannot timestamp GPU passes");
        return;
    };
    let invariant: Vec<bool> = session
        .plan()
        .dispatches
        .iter()
        .map(|dispatch| dispatch.parameter_invariant)
        .collect();
    assert!(
        invariant.contains(&true),
        "the plan has no parameter-invariant dispatch; this test no longer covers the cached case"
    );

    // The step before the capture leaves the invariant outputs cached, which
    // is the state every sample after the first sees as well.
    session.step();
    session.wait();
    let mut reference = vec![0.0f32; (CONV_CHANNELS * CONV_SIDE * CONV_SIDE) as usize];
    session.read_output_by_index(0, &mut reference);

    const SAMPLES: usize = 3;
    let profile = capture_session_profile(
        &mut session,
        |_| {},
        CaptureOptions {
            samples: SAMPLES,
            include_pipeline_statistics: false,
            ..CaptureOptions::default()
        },
    )
    .expect("capture of a plan with cached dispatches");

    assert_eq!(profile.dispatches.len(), invariant.len());
    for (dispatch, &expected) in profile.dispatches.iter().zip(&invariant) {
        assert_eq!(dispatch.parameter_invariant, expected, "{}", dispatch.label);
        assert_eq!(
            dispatch.timing_samples_ms.len(),
            SAMPLES,
            "{} was not timed in every sample",
            dispatch.label
        );
    }

    let groups: Vec<usize> = profile
        .dispatches
        .iter()
        .map(|dispatch| dispatch.barrier_group)
        .collect();
    assert_eq!(groups[0], 0);
    assert!(
        groups
            .windows(2)
            .all(|pair| pair[1] == pair[0] || pair[1] == pair[0] + 1),
        "barrier groups are not consecutive runs of dispatches: {groups:?}"
    );
    assert_eq!(
        groups[groups.len() - 1] + 1,
        profile.plan.barrier_group_count
    );
    assert!(
        profile.plan.barrier_group_count < groups.len(),
        "the two independent convolutions share no barrier group: {groups:?}"
    );

    let mut out = vec![0.0f32; reference.len()];
    session.read_output_by_index(0, &mut out);
    assert!(
        close(&out, &reference, 1.0e-4),
        "profiling changed the result"
    );
}
