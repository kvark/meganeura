//! Exercise rectangular candidates through ordinary session tuning, including
//! fused addends, rounded outputs, complete split-K reductions and device fallback.
use meganeura::{
    CoopPolicy, DType, MatmulTile, TuneDecision, TuneOptions, TuneStrategy,
    codegen::{MatrixTypes, WorkgroupMatmulShape},
};
use std::time::Duration;

/// One case per layout, fused addend, row tail, rounded output and split-K
/// depth; the last two need typed storage.
#[test]
fn rectangular_candidates_preserve_live_outputs_and_precision() {
    check_candidates(
        TuneStrategy::Sequential,
        &[
            (0, true, false, [256, 512, 256]),
            (2, true, false, [256, 512, 256]),
            (0, false, false, [33, 64, 64]),
            (2, false, false, [33, 64, 64]),
            (0, true, true, [128, 256, 128]),
            (2, false, false, [64, 128, 1024]),
        ],
    );
}

/// Races decide with the same live-output contract; one transposed-A case
/// keeps that layout covered.
#[test]
fn rectangular_races_preserve_live_outputs_and_precision() {
    check_candidates(TuneStrategy::Race, &[(1, false, false, [33, 64, 64])]);
}

/// `(layout, add, round, [m, n, k])`.
type Case = (usize, bool, bool, [usize; 3]);

fn check_candidates(strategy: TuneStrategy, cases: &[Case]) {
    let gpu = crate::support::gpu::gpu();
    let mut probes = 0;
    for storage in [DType::F32, DType::F16, DType::BF16] {
        if storage != DType::F32 && !meganeura::runtime::typed_matrix_supported(&gpu, storage) {
            continue;
        }
        for &(layout, add, round, dims) in cases {
            if storage == DType::F32 && (round || dims[2] == 1024) {
                continue;
            }
            // The rounded output is a BF16 value, which F16 storage alone
            // does not provide (lavapipe has F16 tiles but no BF16).
            if round && !gpu.capabilities().shader_bfloat16 {
                continue;
            }
            let [m, n, k] = dims;
            eprintln!(
                "rectangular case {storage:?} layout={layout} add={add} round={round} {dims:?}"
            );
            let graph = crate::support::data::layout_graph(storage, layout, add, round, dims);
            let mut config = crate::support::gpu::inference_config();
            config.tune = false;
            config.runtime.coop = if storage == DType::F32 {
                CoopPolicy::AllowF16
            } else {
                CoopPolicy::NativeF32
            };
            config.runtime.poison = true;
            let (mut session, _) = meganeura::build(&graph, config);
            // Positive exact layout fixtures keep this partition-equivalence
            // check separate from the signed native-accuracy tests.
            let values = |len, seed| {
                (0..len)
                    .map(|i| (i * seed % 31 + 1) as f32 / 64.)
                    .collect::<Vec<_>>()
            };
            let a = values(m * k, 17);
            let b = values(n * k, 23);
            let bias = values(m * n, 11);
            session.set_parameter("a", &a);
            session.set_parameter("b", &b);
            if add {
                session.set_parameter("bias", &bias);
            }
            session.step();
            session.wait();
            let before = session.read_output(m * n);
            // Check every output against an independent scalar dot. The
            // periodic exact operands let us sum one period and the tail.
            for row in 0..m {
                for col in 0..n {
                    let product = |inner| {
                        let ai = if layout == 1 {
                            inner * m + row
                        } else {
                            row * k + inner
                        };
                        let bi = if layout == 2 {
                            col * k + inner
                        } else {
                            inner * n + col
                        };
                        f64::from(a[ai]) * f64::from(b[bi])
                    };
                    let period: f64 = (0..31).map(product).sum();
                    let tail: f64 = (0..k % 31).map(product).sum();
                    let expected = (period * (k / 31) as f64 + tail) as f32
                        + if add { bias[row * n + col] } else { 0. };
                    let expected = if round {
                        half::bf16::from_f32(expected).to_f32()
                    } else {
                        expected
                    };
                    assert_eq!(
                        before[row * n + col],
                        expected,
                        "{storage:?} layout={layout} add={add} round={round} {dims:?} row={row} col={col}"
                    );
                }
            }
            let report = session
                .tune_with(TuneOptions {
                    strategy,
                    max_time: Duration::from_secs(60),
                    max_classes: 1,
                    warmup_runs: 1,
                    sample_pairs: 4,
                    dispatches_per_sample: 1,
                    target_sample_time: None,
                    ..Default::default()
                })
                .unwrap();
            let workgroup: Vec<_> = report
                .outcomes
                .iter()
                .filter(|o| matches!(o.candidate, MatmulTile::CooperativeWorkgroup { .. }))
                .collect();
            // A native-F32 cooperative key does not imply F16 arithmetic,
            // and workgroup support is specific to types, shapes, layout and
            // limits. Subgroup tiles take ragged rows in layouts whose rows
            // are not their contiguous axis, so the layout has to be named.
            // CPU tests separately check classes filtered out before probing.
            let supported = report.outcomes.iter().any(|outcome| {
                let class = &outcome.class;
                let types = class
                    .matrix_types
                    .or_else(|| class.cooperative_f16.then_some(MatrixTypes::F32_AS_F16));
                types.is_some_and(|types| {
                    WorkgroupMatmulShape::all().any(|shape| {
                        shape.supports_layout(
                            &gpu.capabilities(),
                            types,
                            Some(class.shader.shader_group()),
                            class.m,
                            class.n,
                            class.k,
                        )
                    })
                })
            });
            assert_eq!(
                !workgroup.is_empty(),
                supported,
                "{storage:?} layout={layout} add={add} round={round}"
            );
            for outcome in &report.outcomes {
                // A slow device (lavapipe on a loaded CI runner) can spend
                // the class budget before the last candidates. Those are
                // never measured and never installed.
                assert!(
                    outcome.decision == TuneDecision::TimeBudget
                        || if strategy == TuneStrategy::Sequential {
                            outcome.qualified
                        } else {
                            matches!(
                                outcome.decision,
                                TuneDecision::FasterCandidate
                                    | TuneDecision::KeepBaseline
                                    | TuneDecision::Eliminated
                            ) && (outcome.decision != TuneDecision::FasterCandidate
                                || outcome.qualified)
                        },
                    "{storage:?} layout={layout} add={add} round={round}: {outcome:?}"
                );
                assert_eq!(outcome.class.matrix_types.is_some(), storage != DType::F32);
                if storage == DType::F32
                    && matches!(outcome.candidate, MatmulTile::CooperativeWorkgroup { .. })
                {
                    assert!(outcome.class.cooperative_f16);
                }
            }
            probes += workgroup.len();
            session.step();
            session.wait();
            assert_eq!(
                session.read_output(m * n),
                before,
                "tuning changed live values or arithmetic"
            );
        }
    }
    println!("rectangular_workgroup_candidates_reported={probes}");
}
