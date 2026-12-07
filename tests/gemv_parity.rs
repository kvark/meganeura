//! The M=1 GEMV path beyond the default kernel: its thread-count, reduction,
//! row and column-group shape knobs, f16 weights restaged for a fused
//! GLU, and a quantized weight with a folded RmsNorm. The default f32 GEMV
//! at decode shapes is checked against the f64 reference by `oracle`.

use meganeura::Graph;

#[test]
fn grouped_columns_cover_partial_tiles_with_rmsnorm() {
    use meganeura::reference::{Feeds, evaluate_outputs};

    for f16 in [false, true] {
        let mut g = Graph::new();
        let input = g.input("x", &[1, 68]);
        let scale = g.parameter("scale", &[68]);
        let normalized = g.rms_norm(input, scale, 1e-5);
        let w = if f16 {
            g.parameter_f16("w", &[68, 36])
        } else {
            g.parameter("w", &[68, 36])
        };
        let output = g.matmul(normalized, w);
        g.set_outputs(vec![output]);
        let mut feeds = Feeds::new();
        feeds.fill_random(&g, 37, 1.0);
        let expected: Vec<_> = evaluate_outputs(&g, &feeds).unwrap()[0]
            .data
            .iter()
            .map(|&v| v as f32)
            .collect();
        for column_groups in [1, 2, 4, 8] {
            let mut config = crate::support::gpu::inference_config();
            config.tune = false;
            config.options.gemv_shape = Some(meganeura::GemvShape {
                threads: 32,
                reduction: meganeura::GemvReduction::Tree,
                bt_rows: 1,
                column_groups,
            });
            let mut session = meganeura::build(&g, config).0;
            assert!(
                session
                    .plan()
                    .dispatches
                    .iter()
                    .any(|d| d.gemv_rmsnorm.is_some())
            );
            session.set_input("x", &feeds.f32("x").unwrap());
            for name in ["scale", "w"] {
                session.set_parameter(name, &feeds.f32(name).unwrap());
            }
            session.step();
            session.wait();
            assert_close_named(
                &format!("grouped RMSNorm GEMV: f16={f16}, groups={column_groups}"),
                &session.read_output(36),
                &expected,
                3e-5,
                3e-5,
            );
        }
    }
}

fn assert_close_named(label: &str, a: &[f32], b: &[f32], rel_tol: f32, abs_tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let scale = x.abs().max(y.abs()).max(1e-6);
        let rel = (x - y).abs() / scale;
        let abs = (x - y).abs();
        assert!(
            abs <= abs_tol || rel <= rel_tol,
            "{label} mismatch at [{i}]: gpu={x}, cpu={y}, rel={rel:.3e}, abs={abs:.3e}",
        );
    }
}

#[test]
fn q40_rmsnorm_folds_into_gemv() {
    const K: usize = 256;
    const N: usize = 64;
    const BLOCK: usize = 32;
    let x: Vec<f32> = (0..K).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let nw: Vec<f32> = (0..K).map(|i| 1.0 + ((i % 5) as f32 - 2.0) * 0.1).collect();
    let mut packed = Vec::new();
    let mut reference = vec![0.0f32; K * N];
    for col in 0..N {
        for blk in 0..K / BLOCK {
            let d = 0.02 + (blk as f32) * 0.001;
            let d16 = half::f16::from_f32(d).to_f32();
            packed.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            let mut nibbles = [0u8; 16];
            for j in 0..16 {
                let q0 = ((blk + j) % 16) as u8;
                let q1 = ((blk + j + 3) % 16) as u8;
                nibbles[j] = q0 | (q1 << 4);
                reference[(blk * BLOCK + j) * N + col] = (f32::from(q0) - 8.0) * d16;
                reference[(blk * BLOCK + j + 16) * N + col] = (f32::from(q1) - 8.0) * d16;
            }
            packed.extend_from_slice(&nibbles);
        }
    }
    packed.resize(packed.len().next_multiple_of(4), 0);

    // Exposing the normalized row keeps the RmsNorm out of the GEMV.
    let graph = |expose_normalized: bool| {
        let mut g = Graph::new();
        let xin = g.input("x", &[1, K]);
        let norm = g.parameter("nw", &[K]);
        let h = g.rms_norm(xin, norm, 1e-5);
        let w = g.parameter_q40("w", &[K, N]);
        let y = g.matmul(h, w);
        g.set_outputs(if expose_normalized {
            vec![h, y]
        } else {
            vec![y]
        });
        g
    };

    let ms = x.iter().map(|v| v * v).sum::<f32>() / K as f32;
    let inv = (ms + 1e-5).sqrt().recip();
    let mut want = vec![0.0f32; N];
    for col in 0..N {
        for i in 0..K {
            want[col] += x[i] * inv * nw[i] * reference[i * N + col];
        }
    }
    let run = |graph: &Graph, shape, integer_dot| {
        let mut config = crate::support::gpu::inference_config();
        config.options.gemv_shape = shape;
        config.options.quantized_activations = integer_dot;
        let mut session = meganeura::build(graph, config).0;
        let gemv = session
            .plan()
            .dispatches
            .iter()
            .find(|d| d.shader == meganeura::compile::ShaderEntry::MatMulGemv)
            .expect("Q40 matmul should run as a GEMV");
        assert_eq!(gemv.gemv_int_dot(), integer_dot);
        let fused = session
            .plan()
            .dispatches
            .iter()
            .filter(|d| d.gemv_rmsnorm.is_some())
            .count();
        session.set_input("x", &x);
        session.set_parameter("nw", &nw);
        session.set_parameter_packed("w", &packed);
        session.step();
        session.wait();
        let mut output = vec![0.0; N];
        session.read_output_by_index(graph.outputs().len() - 1, &mut output);
        (session, fused, output)
    };
    // The Q8_1 activation of the fused prologue must match quantizing the
    // separately normalized row.
    let (session, fused, unfused) = run(&graph(true), None, true);
    assert_eq!(fused, 0);
    drop(session);
    let scale = unfused.iter().fold(0.0f32, |m, value| m.max(value.abs()));
    for (reduction, column_groups, integer_dot) in [
        (meganeura::GemvReduction::Subgroup, 1, true),
        (meganeura::GemvReduction::Tree, 8, true),
        (meganeura::GemvReduction::Tree, 8, false),
    ] {
        let shape = meganeura::GemvShape {
            threads: 32,
            reduction,
            bt_rows: 1,
            column_groups,
        };
        let (session, fused, gpu) = run(&graph(false), Some(shape), integer_dot);
        assert_eq!(fused, 1, "Q40 GEMV should fold the RmsNorm");
        assert!(
            session
                .plan()
                .dispatches
                .iter()
                .all(|d| d.reduction().is_none())
        );
        assert_close_named("Q40 RmsNorm GEMV", &gpu, &want, 2e-2, 2e-2);
        if integer_dot {
            let difference = gpu
                .iter()
                .zip(&unfused)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                difference <= scale * 0.01,
                "fused Q8_1 activation changed RMSNorm GEMV by {difference} at scale {scale}"
            );
        }
    }
}

#[test]
fn dense_transposed_glu_matches_reference_after_restage() {
    for (m, k, n) in [(1, 12, 7), (3, 5, 7)] {
        for f16 in [false, true] {
            for gelu in [false, true] {
                let mut g = Graph::new();
                let x = g.input("x", &[m, k]);
                let projected = if m == 1 {
                    let nw = g.parameter("norm", &[k]);
                    g.rms_norm(x, nw, 1e-5)
                } else {
                    x
                };
                let mut project = |name| {
                    let w = if f16 {
                        g.parameter_f16(name, &[n, k])
                    } else {
                        g.parameter(name, &[n, k])
                    };
                    g.matmul_bt(projected, w)
                };
                let gate = project("gate");
                let up = project("up");
                let out = if gelu {
                    g.geglu(gate, up)
                } else {
                    g.swiglu(gate, up)
                };
                g.set_outputs(vec![out]);
                let mut config = crate::support::gpu::inference_config();
                config.tune = false;
                let mut session = meganeura::build(&g, config).0;
                assert_eq!(session.plan().derived_params.len(), 1);
                assert!(matches!(
                    session.plan().derived_params[0].2,
                    meganeura::graph::ParamTransform::VerticalConcat
                ));
                let x: Vec<_> = (0..m * k).map(|i| (i as f32 * 0.7).sin()).collect();
                let mut gate: Vec<_> = (0..n * k).map(|i| (i as f32 * 0.3).cos() * 0.25).collect();
                let mut up: Vec<_> = (0..n * k).map(|i| (i as f32 * 0.2).sin() * 0.25).collect();
                session.set_input("x", &x);
                let nw: Vec<_> = (0..k).map(|i| 0.75 + (i % 5) as f32 * 0.125).collect();
                if m == 1 {
                    session.set_parameter("norm", &nw);
                    assert_eq!(
                        session
                            .plan()
                            .dispatches
                            .iter()
                            .filter(|d| d.gemv_rmsnorm.is_some())
                            .count(),
                        1
                    );
                }
                let inv_rms = if m == 1 {
                    (x.iter().map(|v| v * v).sum::<f32>() / k as f32 + 1e-5)
                        .sqrt()
                        .recip()
                } else {
                    1.0
                };
                for pass in 0..2 {
                    if pass == 1 {
                        gate.iter_mut().for_each(|v| *v *= -0.5);
                        up.iter_mut().for_each(|v| *v *= 0.75);
                    }
                    // Reverse source order; mix f32 and exact f16 uploads.
                    if f16 && pass == 1 {
                        let bytes: Vec<_> = up
                            .iter()
                            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                            .collect();
                        session.set_parameter_packed("up", &bytes);
                    } else {
                        session.set_parameter("up", &up);
                    }
                    session.set_parameter("gate", &gate);
                    session.step();
                    session.wait();
                    let rounded = |v| {
                        if f16 {
                            half::f16::from_f32(v).to_f32()
                        } else {
                            v
                        }
                    };
                    let mut expected = Vec::new();
                    for row in 0..m {
                        for col in 0..n {
                            let a: f32 = (0..k)
                                .map(|i| {
                                    x[row * k + i]
                                        * inv_rms
                                        * if m == 1 { nw[i] } else { 1.0 }
                                        * rounded(gate[col * k + i])
                                })
                                .sum();
                            let b: f32 = (0..k)
                                .map(|i| {
                                    x[row * k + i]
                                        * inv_rms
                                        * if m == 1 { nw[i] } else { 1.0 }
                                        * rounded(up[col * k + i])
                                })
                                .sum();
                            let activated = if gelu {
                                0.5 * a * (1.0 + (0.7978846 * (a + 0.044715 * a * a * a)).tanh())
                            } else {
                                a / (1.0 + (-a).exp())
                            };
                            expected.push(activated * b);
                        }
                    }
                    assert_close_named(
                        "transposed GLU",
                        &session.read_output(m * n),
                        &expected,
                        1e-4,
                        1e-5,
                    );
                    // Tuning qualifies the fused class once; the f16 weights
                    // share its GEMV shape candidates.
                    if m == 1 && !gelu && !f16 && pass == 0 {
                        let before = session.read_output(m * n);
                        let report = session
                            .tune_with(meganeura::tune::TuneOptions {
                                scope: meganeura::tune::TuneScope::Dense,
                                // A ceiling, not an expectation: CI shares the
                                // GPU among concurrent tests, and the checks
                                // below need the whole class searched.
                                max_time: std::time::Duration::from_secs(60),
                                sample_pairs: 4,
                                dispatches_per_sample: 1,
                                ..crate::support::sequential_tuning()
                            })
                            .unwrap();
                        assert_eq!(report.eligible_classes, 1);
                        assert!(!report.time_budget_exhausted);
                        assert!(!report.outcomes.is_empty());
                        assert!(
                            report
                                .outcomes
                                .iter()
                                .all(|o| o.qualified && o.class.gemv_rmsnorm)
                        );
                        assert_eq!(session.read_output(m * n), before);
                        session.step();
                        session.wait();
                        assert_close_named(
                            "tuned transposed GLU",
                            &session.read_output(m * n),
                            &expected,
                            1e-4,
                            1e-5,
                        );
                    }
                }
            }
        }
    }
}

/// Cover workgroup widths, both reductions, one and several transposed rows
/// per thread (with a row tail), and grouped columns. Plain and transposed-B
/// products, with and without addends, share each session.
#[test]
fn gemv_shapes_cover_widths_reductions_and_row_tails() {
    use meganeura::compile::{CompileOptions, ShaderEntry};
    use meganeura::train::{Mode, SessionConfig};
    use meganeura::{GemvReduction, GemvShape};

    let data = |n: usize, seed: u32| -> Vec<f32> {
        let mut rng = crate::support::data::Pcg::new(seed);
        (0..n)
            .map(|_| (rng.next_u32() % 2001) as f32 * 0.001 - 1.0)
            .collect()
    };

    // K and N large enough that a 256-wide workgroup has real work to split,
    // and not multiples of every width, so the loop tails are exercised.
    const K: usize = 320;
    const N: usize = 36;
    const BT_N: usize = N - 1;
    let a = data(K, 1);
    let b = data(K * N, 2);
    let addend = data(N, 3);
    // B for the transposed form is [N, K]; transpose the same numbers so all
    // three kernels are compared against the same product.
    let mut b_t = vec![0.0f32; K * N];
    for col in 0..N {
        for row in 0..K {
            b_t[col * K + row] = b[row * N + col];
        }
    }

    let reference = |layout, b: &[f32], n| -> Vec<f32> {
        crate::support::data::matmul_reference(layout, &a, b, [1, n, K])
            .into_iter()
            .map(|v| v as f32)
            .collect()
    };
    let want = reference(0, &b, N);
    let want_add: Vec<_> = want.iter().zip(&addend).map(|(a, b)| a + b).collect();
    let want_bt = reference(2, &b_t[..BT_N * K], BT_N);
    let want_bt_add: Vec<_> = want_bt.iter().zip(&addend).map(|(a, b)| a + b).collect();

    use GemvReduction::{Subgroup, Tree};
    for (threads, reduction, bt_rows, column_groups) in [
        (32, Tree, 1, 1),
        (128, Tree, 4, 1),
        (64, Subgroup, 1, 1),
        (256, Subgroup, 4, 1),
        (32, Tree, 1, 8),
    ] {
        let shape = GemvShape {
            threads,
            reduction,
            bt_rows,
            column_groups,
        };
        let mut g = Graph::new();
        let x = g.input("x", &[1, K]);
        let x_add = g.input("x_add", &[1, K]);
        let x_bt = g.input("x_bt", &[1, K]);
        let x_bt_add = g.input("x_bt_add", &[1, K]);
        let w = g.input("w", &[K, N]);
        let w_add = g.input("w_add", &[K, N]);
        let w_t = g.input("w_t", &[BT_N, K]);
        let w_t_add = g.input("w_t_add", &[BT_N, K]);
        let d = g.input("d", &[1, N]);
        let d_bt = g.input("d_bt", &[1, BT_N]);
        let plain = g.matmul(x, w);
        let product = g.matmul(x_add, w_add);
        let add = g.add(product, d);
        let bt = g.matmul_bt(x_bt, w_t);
        let bt_product = g.matmul_bt(x_bt_add, w_t_add);
        let bt_add = g.add(bt_product, d_bt);
        g.set_outputs(vec![plain, add, bt, bt_add]);

        let config = SessionConfig {
            mode: Mode::Inference,
            options: CompileOptions {
                gemv_shape: Some(shape),
                ..CompileOptions::from_env()
            },
            ..crate::support::gpu::config()
        };
        let mut s = meganeura::build(&g, config).0;
        let dispatches: Vec<_> = s
            .plan()
            .dispatches
            .iter()
            .map(|d| (&d.shader, d.matmul_epilogue.is_some()))
            .collect();
        for expected in [
            (&ShaderEntry::MatMulGemv, false),
            (&ShaderEntry::MatMulGemv, true),
            (&ShaderEntry::MatMulGemvBT, false),
            (&ShaderEntry::MatMulGemvBT, true),
        ] {
            assert_eq!(
                dispatches.iter().filter(|&&d| d == expected).count(),
                1,
                "{shape:?}: missing {expected:?}; got {dispatches:?}"
            );
        }
        for name in ["x", "x_add", "x_bt", "x_bt_add"] {
            s.set_input(name, &a);
        }
        s.set_input("w", &b);
        s.set_input("w_add", &b);
        s.set_input("w_t", &b_t[..BT_N * K]);
        s.set_input("w_t_add", &b_t[..BT_N * K]);
        s.set_input("d", &addend);
        s.set_input("d_bt", &addend[..BT_N]);
        s.step();
        s.wait();
        for (index, (label, expected)) in [
            ("plain", &want),
            ("add", &want_add),
            ("bt", &want_bt),
            ("bt_add", &want_bt_add),
        ]
        .into_iter()
        .enumerate()
        {
            let mut got = vec![0.0; expected.len()];
            s.read_output_by_index(index, &mut got);
            assert_close_named(&format!("{shape:?} {label}"), &got, expected, 2e-4, 2e-4);
        }
    }
}
