//! Real-device tile qualification. These tests execute GPU timings;
//! run explicitly on an idle device with `--ignored --test-threads=1`.

use meganeura::graph::Graph;
use meganeura::{
    CoopPolicy, MatmulTile, Mode, SessionConfig, SessionOptions, TuneDecision, TuneOptions, build,
};
use std::time::Duration;

fn matmul_graph(shader: &meganeura::compile::ShaderEntry, m: usize, n: usize, k: usize) -> Graph {
    use meganeura::compile::ShaderEntry;
    let mut graph = Graph::new();
    let a = graph.input(
        "a",
        &if *shader == ShaderEntry::MatMulAT {
            [k, m]
        } else {
            [m, k]
        },
    );
    let b = graph.input(
        "b",
        &if *shader == ShaderEntry::MatMulBT {
            [n, k]
        } else {
            [k, n]
        },
    );
    let y = match shader {
        ShaderEntry::MatMulAT => graph.matmul_at(a, b),
        ShaderEntry::MatMulBT => graph.matmul_bt(a, b),
        _ => graph.matmul(a, b),
    };
    let y = if *shader == ShaderEntry::FusedMatMulAdd {
        let addend = graph.input("addend", &[m, n]);
        graph.add(y, addend)
    } else {
        y
    };
    graph.set_outputs(vec![y]);
    graph
}

#[test]
#[ignore = "GPU tuning requires an idle device"]
fn tune_preserves_correctness() {
    let mut g = Graph::new();
    let x = g.input("x", &[64, 64]);
    let w1 = g.parameter("w1", &[64, 64]);
    let w2 = g.parameter("w2", &[64, 64]);
    let h = g.matmul(x, w1);
    let y = g.matmul(h, w2);
    g.set_outputs(vec![y]);

    let (mut s, _) = build(
        &g,
        SessionConfig {
            mode: Mode::Inference,
            runtime: SessionOptions {
                coop: CoopPolicy::Disabled,
                ..Default::default()
            },
            ..Default::default()
        },
    );

    let x_data: Vec<f32> = (0..64 * 64).map(|i| ((i % 13) as f32) * 0.05).collect();
    let w_data: Vec<f32> = (0..64 * 64)
        .map(|i| ((i % 7) as f32) * 0.02 - 0.05)
        .collect();
    s.set_input("x", &x_data);
    s.set_parameter("w1", &w_data);
    s.set_parameter("w2", &w_data);

    s.step();
    s.wait();
    let before = s.read_output(64 * 64);

    let report = s
        .tune_with(TuneOptions {
            max_time: Duration::from_secs(60),
            ..crate::support::sequential_tuning()
        })
        .unwrap();
    assert!(!report.outcomes.is_empty());
    for o in &report.outcomes {
        assert!(o.dispatches > 0);
        assert!(o.qualified, "qualification failed: {o:?}");
        assert!(o.baseline_median_ms.unwrap() > 0.0);
        assert!(o.candidate_median_ms.unwrap() > 0.0);
        let phases = o.phase_times.expect("new reports must account for phases");
        let preparation = phases.preparation.unwrap();
        let qualification = phases.qualification.unwrap();
        let warmup = phases.warmup.unwrap();
        let sampling = phases.sampling.unwrap();
        assert!(o.compile_time <= preparation);
        assert!(
            preparation + qualification + warmup + sampling + phases.cleanup.unwrap() <= o.elapsed
        );
        let prep = phases.preparation_breakdown.unwrap();
        assert_eq!(prep.pipelines.unwrap(), o.compile_time);
        let sum: Duration = [
            prep.checks,
            prep.pipelines,
            prep.buffers,
            prep.staging,
            prep.encoder,
            prep.bindings,
        ]
        .into_iter()
        .map(Option::unwrap)
        .sum();
        assert!(sum <= preparation);
        assert!(!qualification.is_zero() && !sampling.is_zero());
        let detail = phases.qualification_breakdown.unwrap();
        let parts = [
            detail.input_preparation,
            detail.upload_host_copy,
            detail.upload_transfer,
            detail.dispatch,
            detail.readback_transfer,
            detail.readback_host_copy,
            detail.validation,
        ];
        let sum: Duration = parts.into_iter().map(Option::unwrap).sum();
        assert!(sum <= qualification);
    }
    // Tuning must not execute the graph or overwrite the previous output.
    assert_eq!(
        before.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        s.read_output(64 * 64)
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );

    s.step();
    s.wait();
    let after = s.read_output(64 * 64);
    for (i, (&b, &a)) in before.iter().zip(after.iter()).enumerate() {
        assert!(
            (b - a).abs() <= 1e-4 * b.abs().max(1.0),
            "output[{i}] changed after tune: {b} vs {a}"
        );
    }
}

#[test]
#[ignore = "GPU tuning requires an idle device"]
fn reduced_storage_tiles_preserve_outputs() {
    use meganeura::compile::{ShaderEntry, WeightFormat};
    for (format, shader) in [
        (WeightFormat::F16, ShaderEntry::MatMul),
        (WeightFormat::F16, ShaderEntry::MatMulBT),
        (WeightFormat::F16, ShaderEntry::FusedMatMulBTAdd),
        (WeightFormat::F32, ShaderEntry::FusedMatMulATAdd),
        (WeightFormat::Q4, ShaderEntry::MatMul),
    ] {
        let (m, n, k) = (33, 64, 256);
        let mut graph = Graph::new();
        let transposed = matches!(
            shader,
            ShaderEntry::MatMulBT | ShaderEntry::FusedMatMulBTAdd
        );
        let transposed_a = shader == ShaderEntry::FusedMatMulATAdd;
        let fused = matches!(
            shader,
            ShaderEntry::FusedMatMulATAdd | ShaderEntry::FusedMatMulBTAdd
        );
        let x = graph.input("x", &if transposed_a { [k, m] } else { [m, k] });
        let shape = if transposed { [n, k] } else { [k, n] };
        let w = if format == WeightFormat::F16 {
            graph.parameter_f16("w", &shape)
        } else if format == WeightFormat::F32 {
            graph.parameter("w", &shape)
        } else {
            graph.parameter_q4("w", &shape)
        };
        let y = if transposed {
            graph.matmul_bt(x, w)
        } else if transposed_a {
            graph.matmul_at(x, w)
        } else {
            graph.matmul(x, w)
        };
        let y = if fused {
            let addend = graph.input("addend", &[m, n]);
            graph.add(y, addend)
        } else {
            y
        };
        graph.set_outputs(vec![y]);
        let mut config = crate::support::gpu::inference_config();
        config.runtime.coop = CoopPolicy::Disabled;
        config.tune = false;
        let mut session = build(&graph, config).0;
        if fused {
            session.set_input(
                "addend",
                &(0..m * n)
                    .map(|i| (i % 11) as f32 * 0.025 - 0.1)
                    .collect::<Vec<_>>(),
            );
        }
        session.set_input(
            "x",
            &(0..m * k)
                .map(|i| (i % 23) as f32 * 0.025 - 0.2)
                .collect::<Vec<_>>(),
        );
        session.set_parameter(
            "w",
            &(0..k * n)
                .map(|i| (i % 17) as f32 * 0.01 - 0.1)
                .collect::<Vec<_>>(),
        );
        session.step();
        session.wait();
        let before = session.read_output(m * n);
        let report = session
            .tune_with(TuneOptions {
                max_time: Duration::from_secs(30),
                ..crate::support::sequential_tuning()
            })
            .unwrap();
        assert_eq!(report.eligible_classes, 1);
        assert!(!report.time_budget_exhausted);
        assert_eq!(
            report.outcomes.len(),
            if format.is_quantized() { 1 } else { 11 }
        );
        for outcome in &report.outcomes {
            assert!(outcome.qualified, "{outcome:?}");
            assert_eq!(outcome.class.weight_format, format);
            assert_eq!(outcome.class.shader, shader);
        }
        assert_eq!(
            before,
            session.read_output(m * n),
            "tuning touched the live output"
        );
        session.step();
        session.wait();
        for (a, b) in session.read_output(m * n).iter().zip(before) {
            assert!((a - b).abs() <= 1e-5 + b.abs() * 2e-4);
        }
    }
}

#[test]
#[ignore = "GPU tuning requires an idle device"]
fn tune_preserves_training_parameters_gradients_and_moments() {
    preserves_training_state(meganeura::TuneStrategy::Sequential);
}

#[test]
fn race_preserves_training_state() {
    preserves_training_state(meganeura::TuneStrategy::Race);
}

fn preserves_training_state(strategy: meganeura::TuneStrategy) {
    let mut graph = Graph::new();
    let x = graph.input("x", &[33, 17]);
    let weight = graph.parameter("weight", &[17, 65]);
    let y = graph.matmul(x, weight);
    let loss = graph.mean_all(y);
    graph.set_outputs(vec![loss]);
    let (mut session, _) = build(
        &graph,
        SessionConfig {
            gpu: Some(crate::support::gpu::gpu()),
            runtime: SessionOptions {
                debug: true,
                coop: CoopPolicy::Disabled,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    session.set_input("x", &vec![0.25; 33 * 17]);
    session.set_parameter("weight", &vec![0.125; 17 * 65]);
    session.set_adam(0.001, 0.9, 0.999, 1.0e-8);
    session.set_grad_accumulate(2);
    session.set_grad_clip_norm(0.05);
    session.set_grad_clip_every(3);
    let (mut control, _) = build(
        &graph,
        SessionConfig {
            gpu: Some(session.context()),
            runtime: SessionOptions {
                debug: true,
                coop: CoopPolicy::Disabled,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    control.set_input("x", &vec![0.25; 33 * 17]);
    control.set_parameter("weight", &vec![0.125; 17 * 65]);
    control.set_adam(0.001, 0.9, 0.999, 1.0e-8);
    control.set_grad_accumulate(2);
    control.set_grad_clip_norm(0.05);
    control.set_grad_clip_every(3);
    control.step();
    control.wait();
    session.step();
    session.wait();
    let snapshot = |s: &meganeura::Session| {
        let mut values = vec![s.adam_step_count()];
        for (index, &bytes) in s.plan().buffers.iter().enumerate() {
            let mut data = vec![0.0; bytes / 4];
            s.read_buffer(meganeura::compile::BufferRef(index as u32), &mut data);
            values.extend(data.into_iter().map(f32::to_bits));
        }
        for (m, v) in s.read_adam_states(&["weight"]) {
            values.extend(m.into_iter().chain(v).map(f32::to_bits));
        }
        values
    };
    let before = snapshot(&session);
    let report = session
        .tune_with(TuneOptions {
            strategy,
            max_time: Duration::from_secs(60),
            ..crate::support::sequential_tuning()
        })
        .unwrap();
    match strategy {
        meganeura::TuneStrategy::Sequential => {
            assert!(report.outcomes.iter().any(|o| o.qualified), "{report:?}")
        }
        meganeura::TuneStrategy::Race => {
            assert!(!report.races.is_empty(), "{report:?}");
            assert!(report.races.iter().all(|race| race.complete), "{report:?}");
        }
    }
    assert_eq!(before, snapshot(&session));

    // Observe hidden accumulator/clip-cadence state through subsequent updates.
    for value in [0.5, -0.125, 0.75] {
        for s in [&mut control, &mut session] {
            s.set_input("x", &vec![value; 33 * 17]);
            s.step();
            s.wait();
        }
        assert_eq!(session.adam_step_count(), control.adam_step_count());
        let state = |s: &meganeura::Session| {
            let mut data = s.read_params(&["weight"]).remove(0);
            for (m, v) in s.read_adam_states(&["weight"]) {
                data.extend(m.into_iter().chain(v));
            }
            data
        };
        for (index, (a, b)) in state(&session).into_iter().zip(state(&control)).enumerate() {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-6 + b.abs() * 1e-4,
                "optimizer state[{index}]: {a} != {b}"
            );
        }
    }
}

#[test]
#[ignore = "GPU tuning requires an idle device"]
fn tune_qualifies_all_four_scalar_entries_on_rectangular_edges() {
    use meganeura::compile::ShaderEntry;
    for shader in [
        ShaderEntry::MatMul,
        ShaderEntry::MatMulAT,
        ShaderEntry::MatMulBT,
        ShaderEntry::FusedMatMulAdd,
    ] {
        for (m, n, k) in [(33, 65, 17), (64, 32, 1), (17, 16, 65)] {
            let g = matmul_graph(&shader, m, n, k);
            let (mut session, _) = build(
                &g,
                SessionConfig {
                    gpu: Some(crate::support::gpu::gpu()),
                    mode: Mode::Inference,
                    runtime: SessionOptions {
                        coop: CoopPolicy::Disabled,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            );
            let report = session
                .tune_with(TuneOptions {
                    max_time: Duration::from_secs(60),
                    ..crate::support::sequential_tuning()
                })
                .unwrap();
            assert_eq!(
                report.outcomes.len(),
                11,
                "{shader:?} {m}x{n}x{k}: {report:?}"
            );
            assert!(!report.time_budget_exhausted);
            assert_eq!(report.scratch.unwrap().retained_staging_bytes, 0);
            assert_eq!(
                report.scratch.unwrap().staging_allocations,
                report.scratch.unwrap().staging_releases
            );
            assert!(report.scratch.unwrap().peak_bytes <= report.options.max_scratch_bytes);
            for outcome in &report.outcomes {
                assert_eq!(outcome.class.shader, shader);
                assert!(outcome.qualified, "{outcome:?}");
                assert!(matches!(
                    outcome.decision,
                    TuneDecision::FasterCandidate | TuneDecision::KeepBaseline
                ));
            }
        }
    }
}

#[test]
#[ignore = "GPU tuning requires an idle device"]
fn tuning_releases_retained_staging_after_a_later_scratch_skip() {
    let mut graph = Graph::new();
    let a = graph.input("a", &[32, 4096]);
    let b = graph.parameter("b", &[4096, 32]);
    let small = graph.matmul(a, b);
    let x = graph.input("x", &[1024, 1]);
    let y = graph.parameter("y", &[1, 1024]);
    let large = graph.matmul(x, y);
    graph.set_outputs(vec![small, large]);
    let (mut session, _) = build(
        &graph,
        SessionConfig {
            mode: Mode::Inference,
            gpu: Some(crate::support::gpu::gpu()),
            runtime: SessionOptions {
                coop: CoopPolicy::Disabled,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let report = session
        .tune_with(TuneOptions {
            max_scratch_bytes: 3 * 1024 * 1024,
            max_time: Duration::from_secs(60),
            ..crate::support::sequential_tuning()
        })
        .unwrap();
    assert!(!report.time_budget_exhausted);
    assert!(report.outcomes.iter().any(|o| o.qualified));
    assert!(
        report
            .outcomes
            .iter()
            .any(|o| o.decision == TuneDecision::ScratchLimit)
    );
    for outcome in report.outcomes.iter().filter(|o| !o.qualified) {
        assert_eq!(outcome.decision, TuneDecision::ScratchLimit);
        assert_eq!(outcome.scratch, None);
    }
    // Exact reuse counts are checked at the staging level by
    // `staging_reuse_replaces_sizes_and_cleans_up_after_early_returns`.
    let stats = report.scratch.unwrap();
    assert_eq!(stats.retained_staging_bytes, 0);
    assert_eq!(stats.retained_input_bytes, 0);
    assert_eq!(stats.staging_allocations, stats.staging_releases);
    assert_eq!(stats.input_b_allocations, stats.input_b_releases);
    assert!(report.final_cleanup.is_some());
    let keys = session.dispatch_pipeline_keys();
    let report = session
        .tune_with(TuneOptions {
            max_time: Duration::ZERO,
            ..crate::support::sequential_tuning()
        })
        .unwrap();
    assert_eq!(report.scratch.unwrap(), Default::default());
    assert_eq!(report.final_cleanup, None);
    assert_eq!(keys, session.dispatch_pipeline_keys());
}

#[test]
#[ignore = "GPU tuning requires an idle device"]
fn tune_native_cooperative_f32() {
    use meganeura::compile::ShaderEntry;
    // Deliberately fail on unsupported hardware: a scalar fallback must not
    // masquerade as native-f32 qualification. Run this test only on a device
    // advertising f32 tiles, separately from the portable qualification tests.
    let gpu = crate::support::gpu::gpu();
    assert!(
        meganeura::runtime::auto_tune(&gpu, 0).coop_caps.f32_tile > 0,
        "native f32 matrix hardware required; this test cannot qualify a scalar fallback"
    );
    for shader in [
        ShaderEntry::MatMul,
        ShaderEntry::MatMulAT,
        ShaderEntry::MatMulBT,
        ShaderEntry::FusedMatMulAdd,
    ] {
        // Below occupancy threshold, already-promoted padded rows, above
        // the static large-shape veto, respectively. Never force a winner.
        for (m, n, k) in [(32, 32, 17), (97, 128, 17), (2048, 32, 17)] {
            let graph = matmul_graph(&shader, m, n, k);
            let (mut session, _) = build(
                &graph,
                SessionConfig {
                    gpu: Some(std::sync::Arc::clone(&gpu)),
                    mode: Mode::Inference,
                    ..Default::default()
                },
            );
            let report = session
                .tune_with(TuneOptions {
                    max_time: Duration::from_secs(60),
                    ..crate::support::sequential_tuning()
                })
                .unwrap();
            assert_eq!(report.visited_classes, 1, "{report:?}");
            assert_eq!(report.outcomes.len(), 12, "{report:?}");
            let native = report
                .outcomes
                .iter()
                .find(|o| {
                    matches!(o.initial, MatmulTile::CooperativeF32 { .. })
                        || matches!(o.candidate, MatmulTile::CooperativeF32 { .. })
                })
                .expect(
                    "native-f32 implementation must participate despite profitability thresholds",
                );
            assert!(native.qualified, "{native:?}");
            assert!(native.candidate_median_ms.unwrap() > 0.0);
        }
    }
}

#[test]
#[ignore = "GPU tuning requires native 16x16 f32 matrices and an idle device"]
fn tune_tiled_and_split_native_f32_sequences() {
    use meganeura::compile::{Kernel, ShaderEntry};
    let gpu = crate::support::gpu::gpu();
    assert!(
        gpu.capabilities()
            .cooperative_matrix
            .f32_shapes
            .contains(&[16, 16, 16])
    );
    let tune = |shader: &ShaderEntry, m, n, k| {
        let graph = matmul_graph(shader, m, n, k);
        let (mut session, _) = build(
            &graph,
            SessionConfig {
                gpu: Some(gpu.clone()),
                mode: Mode::Inference,
                tune: false,
                runtime: SessionOptions {
                    coop: CoopPolicy::NativeF32,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let report = session
            .tune_with(TuneOptions {
                max_time: Duration::from_secs(60),
                ..crate::support::sequential_tuning()
            })
            .unwrap();
        assert_eq!(report.visited_classes, 1, "{shader:?}: {report:?}");
        (session, report)
    };
    let (m, n, k) = (64, 256, 2048);
    for shader in [
        ShaderEntry::MatMul,
        ShaderEntry::MatMulAT,
        ShaderEntry::MatMulBT,
        ShaderEntry::FusedMatMulAdd,
    ] {
        // Every tiled shape on a smaller product, then split sequences.
        let (_, report) = tune(&shader, 64, 128, 96);
        let tiled: Vec<_> = report
            .outcomes
            .iter()
            .filter(|o| matches!(o.candidate, MatmulTile::CooperativeTiled { .. }))
            .collect();
        assert_eq!(tiled.len(), 8, "{report:?}");
        for outcome in tiled {
            assert!(outcome.qualified, "{outcome:?}");
            assert!(outcome.candidate_median_ms.unwrap() > 0.0);
        }

        let (mut session, report) = tune(&shader, m, n, k);
        // Other shapes at the selected count and fewer partitions, all
        // measured as complete sequences with their SumRows.
        assert!(report.outcomes.iter().any(|o| matches!(
            o.candidate,
            MatmulTile::CooperativeTiled { splits: 2..8, .. }
        )));
        for outcome in &report.outcomes {
            assert!(outcome.qualified, "{shader:?}: {outcome:?}");
            assert!(matches!(
                outcome.candidate,
                MatmulTile::CooperativeTiled { splits: 2.., .. }
            ));
        }
        // Whichever won, the product and its sum agree and compute it.
        let dispatches = &session.plan().dispatches;
        let splits = dispatches
            .iter()
            .find_map(|d| match d.kernel {
                Kernel::CooperativeTiled { splits, .. } => Some(splits),
                _ => None,
            })
            .unwrap();
        let sum = dispatches
            .iter()
            .find(|d| d.shader == ShaderEntry::SumRows)
            .unwrap();
        assert_eq!(sum.params[0], splits, "{shader:?}");
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.01)
            .collect();
        let b: Vec<f32> = (0..n * k)
            .map(|i| ((i * 31 % 97) as f32 - 48.0) * 0.01)
            .collect();
        let addend: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32 * 0.5).collect();
        session.set_input("a", &a);
        session.set_input("b", &b);
        if shader == ShaderEntry::FusedMatMulAdd {
            session.set_input("addend", &addend);
        }
        session.step();
        session.wait();
        let got = session.read_output(m * n);
        for row in 0..m {
            for col in 0..n {
                let mut expected = if shader == ShaderEntry::FusedMatMulAdd {
                    f64::from(addend[row * n + col])
                } else {
                    0.0
                };
                for inner in 0..k {
                    let ai = if shader == ShaderEntry::MatMulAT {
                        inner * m + row
                    } else {
                        row * k + inner
                    };
                    let bi = if shader == ShaderEntry::MatMulBT {
                        col * k + inner
                    } else {
                        inner * n + col
                    };
                    expected += f64::from(a[ai]) * f64::from(b[bi]);
                }
                let actual = f64::from(got[row * n + col]);
                assert!(
                    (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                    "{shader:?} [{row}, {col}]: {actual} != {expected}"
                );
            }
        }
    }
}

#[test]
fn unary_epilogue_matmul_qualifies_during_tuning() {
    let (m, n, k) = (128usize, 128usize, 64usize);
    let mut g = Graph::new();
    let a = g.input("a", &[m, k]);
    let b = g.input("b", &[k, n]);
    let prod = g.matmul(a, b);
    let y = g.relu(prod);
    g.set_outputs(vec![y]);

    let (mut session, _) = build(
        &g,
        SessionConfig {
            gpu: Some(crate::support::gpu::gpu()),
            mode: Mode::Inference,
            runtime: SessionOptions {
                coop: CoopPolicy::Disabled,
                ..Default::default()
            },
            ..Default::default()
        },
    );
    assert!(
        session
            .plan()
            .dispatches
            .iter()
            .any(|d| d.matmul_epilogue.is_some()),
        "matmul + relu should fuse into a unary matmul epilogue"
    );
    let report = session
        .tune_with(TuneOptions {
            max_time: Duration::from_secs(10),
            ..crate::support::sequential_tuning()
        })
        .unwrap();
    assert!(
        !report.outcomes.is_empty(),
        "unary-epilogue matmul should enter tuning"
    );
    for outcome in &report.outcomes {
        assert!(outcome.class.epilogue.is_some());
        assert!(
            outcome.decision == TuneDecision::TimeBudget
                || (outcome.qualified && outcome.decision != TuneDecision::InvalidOutput),
            "unary-epilogue matmul should qualify cleanly: {outcome:?}"
        );
    }
    assert!(
        report.outcomes.iter().any(|o| o.qualified),
        "at least one unary-epilogue candidate should complete qualification"
    );

    let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    session.set_input("a", &a_data);
    session.set_input("b", &b_data);
    session.step();
    session.wait();
    let got = session.read_output(m * n);
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0f64;
            for inner in 0..k {
                sum += f64::from(a_data[row * k + inner]) * f64::from(b_data[inner * n + col]);
            }
            let expected = sum.max(0.0);
            let actual = f64::from(got[row * n + col]);
            assert!(
                (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                "[{row}, {col}]: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn fused_gemv_conv_and_matmul_qualify_during_tuning() {
    // 1. Decode RmsNorm -> GEMV + dynamic RoPE + CacheWriteRow (shared kv_pos,
    //    partial cache output).
    {
        let mut g = Graph::new();
        let x = g.input("x", &[1, 64]);
        let wn = g.parameter("wn", &[64]);
        let w = g.parameter("w", &[64, 128]);
        let cache = g.parameter("cache", &[8, 128]);
        let pos = g.input_u32("pos", &[1]);
        let norm = g.rms_norm(x, wn, 1e-5);
        let proj = g.matmul(norm, w);
        let rot = g.rope_dynamic_offset(proj, 10_000.0, pos, 64);
        let updated = g.cache_write(rot, cache, pos);
        g.set_outputs(vec![updated]);

        let (mut session, _) = build(
            &g,
            SessionConfig {
                gpu: Some(crate::support::gpu::gpu()),
                mode: Mode::Inference,
                runtime: SessionOptions {
                    coop: CoopPolicy::Disabled,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let report = session
            .tune_with(TuneOptions {
                max_time: Duration::from_secs(10),
                ..crate::support::sequential_tuning()
            })
            .unwrap();
        assert!(
            report.outcomes.iter().any(|o| o.qualified),
            "fused GEMV+RoPE+CacheWrite should qualify at least one candidate: {:?}",
            report.outcomes
        );
        for outcome in &report.outcomes {
            assert!(
                outcome.decision != TuneDecision::InvalidOutput,
                "fused GEMV+RoPE+CacheWrite failed qualification: {outcome:?}"
            );
        }
    }

    // 2. MatMul + Bias + ReLU (multi-input StoreSlot epilogue) matches unfused
    //    reference after tuning installs its winning kernel.
    {
        let (m, n, k) = (64usize, 64usize, 64usize);
        let mut g = Graph::new();
        let a = g.input("a", &[m, k]);
        let b = g.parameter("b", &[k, n]);
        let bias = g.parameter("bias", &[n]);
        let prod = g.matmul(a, b);
        let biased = g.bias_add(prod, bias);
        let y = g.relu(biased);
        g.set_outputs(vec![y]);

        let (mut session, _) = build(
            &g,
            SessionConfig {
                gpu: Some(crate::support::gpu::gpu()),
                mode: Mode::Inference,
                runtime: SessionOptions {
                    coop: CoopPolicy::Disabled,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let report = session
            .tune_with(TuneOptions {
                max_time: Duration::from_secs(10),
                ..crate::support::sequential_tuning()
            })
            .unwrap();
        assert!(
            report.outcomes.iter().any(|o| o.qualified),
            "fused MatMul+Bias+ReLU should qualify at least one candidate"
        );
        for outcome in &report.outcomes {
            assert!(
                outcome.class.store_slot.is_some(),
                "expected store_slot on fused MatMul+Bias+ReLU TuneClass"
            );
            assert!(
                outcome.decision != TuneDecision::InvalidOutput,
                "fused MatMul+Bias+ReLU failed qualification: {outcome:?}"
            );
        }

        let a_data: Vec<f32> = (0..m * k).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let b_data: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let bias_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.02 - 0.5).collect();
        session.set_input("a", &a_data);
        session.set_parameter("b", &b_data);
        session.set_parameter("bias", &bias_data);
        session.step();
        session.wait();
        let got = session.read_output(m * n);
        for row in 0..m {
            for col in 0..n {
                let mut sum = f64::from(bias_data[col]);
                for inner in 0..k {
                    sum += f64::from(a_data[row * k + inner]) * f64::from(b_data[inner * n + col]);
                }
                let expected = sum.max(0.0);
                let actual = f64::from(got[row * n + col]);
                assert!(
                    (actual - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                    "MatMul+Bias+ReLU [{row}, {col}]: {actual} != {expected}"
                );
            }
        }
    }

    // 3. Forward Conv2d + Bias + ReLU qualifies cleanly during tuning.
    {
        let mut g = Graph::new();
        let img = g.input("img", &[8 * 8 * 8]);
        let filt = g.parameter("filt", &[16 * 8 * 9]);
        let bias = g.parameter("bias", &[16]);
        let c = g.conv2d(img, filt, 1, 8, 8, 8, 16, 3, 3, 1, 1);
        let cb = g.add_per_channel(c, bias, 16, 8 * 8);
        let y = g.relu(cb);
        g.set_outputs(vec![y]);

        let (mut session, _) = build(
            &g,
            SessionConfig {
                gpu: Some(crate::support::gpu::gpu()),
                mode: Mode::Inference,
                runtime: SessionOptions {
                    coop: CoopPolicy::Disabled,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let report = session
            .tune_with(TuneOptions {
                max_time: Duration::from_secs(10),
                ..crate::support::sequential_tuning()
            })
            .unwrap();
        assert!(
            report.outcomes.iter().any(|o| o.qualified),
            "fused Conv2d+Bias+ReLU should qualify at least one candidate"
        );
        for outcome in &report.outcomes {
            assert!(
                outcome.decision != TuneDecision::InvalidOutput,
                "fused Conv2d+Bias+ReLU failed qualification: {outcome:?}"
            );
        }
    }
}
