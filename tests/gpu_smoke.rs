//! Stack behaviour on the GPU beyond op numerics: optimizer updates,
//! checkpoints, gradient inspection, dispatch geometry at extreme sizes,
//! packed quantized weights, and model-level gradient checks. Every op's
//! values and derivatives are checked by the `oracle` suite.
use meganeura::Graph;
#[cfg(feature = "models")]
use meganeura::{build_session, build_session_unoptimized, compile::BufferRef};

#[test]
fn tall_matmul_splits_dispatch_across_z() {
    const ROWS: usize = 65_536 * 64;

    let mut graph = Graph::new();
    let input = graph.input("input", &[ROWS, 1]);
    let weight = graph.parameter("weight", &[1, 1]);
    let output = graph.matmul(input, weight);
    graph.set_outputs(vec![output]);

    let mut session = meganeura::build(&graph, crate::support::gpu::inference_config()).0;
    session.set_input("input", &vec![1.25_f32; ROWS]);
    session.set_parameter("weight", &[2.0]);
    session.step();
    session.wait();

    let actual = session.read_output(ROWS);
    for index in [0, ROWS / 2, ROWS - 1] {
        assert!((actual[index] - 2.5).abs() < 1.0e-6);
    }
}

/// Check that all non-fused parameters have non-zero gradients.
/// Returns (total_params, zero_param_names).
#[cfg(feature = "models")]
fn check_ffn_gradients(session: &meganeura::Session) -> (usize, Vec<String>) {
    let param_buffers: std::collections::HashMap<String, BufferRef> =
        session.plan().param_buffers.iter().cloned().collect();
    let grad_map: std::collections::HashMap<BufferRef, BufferRef> =
        session.plan().param_grad_pairs.iter().cloned().collect();

    let mut zero_params = Vec::new();
    let mut total = 0usize;
    for (name, buf_ref) in &param_buffers {
        if let Some(&grad_buf) = grad_map.get(buf_ref) {
            let n = session.plan().buffers[buf_ref.0 as usize] / 4;
            let grad_n = session.plan().buffers[grad_buf.0 as usize] / 4;
            if n != grad_n {
                continue;
            } // skip fused/dead params
            let mut grad = vec![0.0f32; n];
            session.read_buffer(grad_buf, &mut grad);
            let norm: f64 = grad.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
            total += 1;
            if norm < 1e-12 {
                zero_params.push(name.clone());
            }
        }
    }
    zero_params.sort();
    (total, zero_params)
}

/// Run SmolLM2 training graph with given session builder and check gradients.
#[cfg(feature = "models")]
fn run_smollm2_gradient_check(
    config: &meganeura::models::smollm2::Config,
    builder: fn(&Graph) -> meganeura::Session,
) -> (usize, Vec<String>) {
    let seq = 8;
    let g = meganeura::models::smollm2::build_training_graph(config, seq);
    let mut session = builder(&g);

    for (name, buf_ref) in session.plan().param_buffers.clone() {
        let n = session.plan().buffers[buf_ref.0 as usize] / 4;
        let data: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 0.01 + 1.0).sin() * 0.1)
            .collect();
        session.set_parameter(&name, &data);
    }

    let input_ids: Vec<u32> = (0..seq as u32).collect();
    let vocab = config.vocab_size;
    let mut labels = vec![0.0f32; seq * vocab];
    for pos in 0..seq {
        labels[pos * vocab + ((pos + 1) % vocab)] = 1.0;
    }
    session.set_input_u32("token_ids", &input_ids);
    session.set_input("labels", &labels);

    session.step();
    session.wait();

    check_ffn_gradients(&session)
}

#[test]
#[cfg(feature = "models")]
fn smollm2_ffn_gradients_nonzero() {
    use meganeura::models::smollm2;
    let config = smollm2::Config::small_test();
    let (total, zeros) = run_smollm2_gradient_check(&config, build_session);
    eprintln!("optimized: {total} params, {} zero", zeros.len());
    assert!(
        zeros.is_empty(),
        "Zero gradients (optimized):\n  {}",
        zeros.join("\n  ")
    );
}

#[test]
#[cfg(feature = "models")]
fn smollm2_ffn_gradients_unoptimized() {
    use meganeura::models::smollm2;
    let config = smollm2::Config::small_test();
    let (total, zeros) = run_smollm2_gradient_check(&config, build_session_unoptimized);
    eprintln!("unoptimized: {total} params, {} zero", zeros.len());
    assert!(
        zeros.is_empty(),
        "Zero gradients (unoptimized):\n  {}",
        zeros.join("\n  ")
    );
}

#[test]
fn checkpoint_round_trip() {
    let mut g = Graph::new();
    let x = g.input("x", &[4, 8]);
    let w = g.parameter("w", &[8, 4]);
    let y = g.matmul(x, w);
    let loss = g.mean_all(y);
    g.set_outputs(vec![loss]);

    let mut session = meganeura::build(&g, crate::support::gpu::config()).0;
    session.set_parameter("w", &[0.1_f32; 8 * 4]);
    session.set_input("x", &[1.0_f32; 4 * 8]);

    // Train 3 steps with Adam
    for _ in 0..3 {
        session.set_input("x", &[1.0_f32; 4 * 8]);
        session.adam_step(0.01, 0.9, 0.999, 1e-8);
        session.step();
        session.wait();
    }
    let loss_before = session.read_loss();

    // Save checkpoint
    let tmp = std::env::temp_dir().join("meganeura_test_ckpt.safetensors");
    session.save_checkpoint(&tmp).expect("save checkpoint");

    // Read back parameter
    let w_buf = session
        .plan()
        .param_buffers
        .iter()
        .find(|(n, _)| n == "w")
        .unwrap()
        .1;
    let mut w_saved = vec![0.0f32; 32];
    session.read_buffer(w_buf, &mut w_saved);

    // Fresh session, load checkpoint
    let mut session2 = meganeura::build(&g, crate::support::gpu::config()).0;
    session2.load_checkpoint(&tmp).expect("load checkpoint");

    let mut w_loaded = vec![0.0f32; 32];
    session2.read_buffer(w_buf, &mut w_loaded);
    for i in 0..32 {
        assert!(
            (w_saved[i] - w_loaded[i]).abs() < 1e-6,
            "w[{}]: saved={} loaded={}",
            i,
            w_saved[i],
            w_loaded[i]
        );
    }

    // Same loss after restore
    session2.set_input("x", &[1.0_f32; 4 * 8]);
    session2.step();
    session2.wait();
    let loss_after = session2.read_loss();
    assert!(
        (loss_before - loss_after).abs() < 1e-4,
        "loss mismatch: {} vs {}",
        loss_before,
        loss_after
    );

    std::fs::remove_file(&tmp).ok();
}

#[test]
fn batched_parameter_read_matches_uploaded_values() {
    let mut graph = Graph::new();
    let a = graph.parameter("a", &[2, 3]);
    let b = graph.parameter("b", &[5]);
    let a_mean = graph.mean_all(a);
    let b_mean = graph.mean_all(b);
    let output = graph.add(a_mean, b_mean);
    graph.set_outputs(vec![output]);

    let a_values = [0.25_f32, -1.0, 2.5, 7.0, -3.25, 0.125];
    let b_values = [4.0_f32, 3.0, 2.0, 1.0, -5.0];
    let mut session = meganeura::build(&graph, crate::support::gpu::inference_config()).0;
    session.set_parameter("a", &a_values);
    session.set_parameter("b", &b_values);

    let values = session.read_params(&["b", "a"]);
    assert_eq!(values, [b_values.to_vec(), a_values.to_vec()]);
    let a = session.param_buffer("a").unwrap();
    let b = session.param_buffer("b").unwrap();
    assert_eq!(
        session.read_buffers(&[b, a, b]),
        [b_values.to_vec(), a_values.to_vec(), b_values.to_vec()]
    );
    assert!(session.read_buffers(&[]).is_empty());
}

#[test]
fn checkpoint_round_trip_preserves_odd_f16_tail() {
    let mut g = Graph::new();
    let x = g.input("x", &[1, 3]);
    let w = g.parameter_f16("w", &[3, 1]);
    let y = g.matmul(x, w);
    g.set_outputs(vec![y]);

    let values = [0.25_f32, -0.5, 0.75];
    let input = [1.0_f32, 2.0, 3.0];
    let tmp = std::env::temp_dir().join("meganeura_test_odd_f16_ckpt.safetensors");
    let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
    session.set_parameter("w", &values);
    session.save_checkpoint(&tmp).expect("save checkpoint");

    let mut restored = meganeura::build(&g, crate::support::gpu::inference_config()).0;
    restored.load_checkpoint(&tmp).expect("load checkpoint");
    restored.set_input("x", &input);
    restored.step();
    restored.wait();

    let actual = restored.read_output(1)[0];
    let expected = values
        .iter()
        .zip(input)
        .map(|(&weight, value)| weight * value)
        .sum::<f32>();
    assert!((actual - expected).abs() < 1.0e-3, "{actual} != {expected}");
    std::fs::remove_file(tmp).unwrap();
}

/// Verify the bulk gradient-inspection API: param_names enumerates,
/// has_param_grad reports correctly, read_all_param_grad_norms returns
/// finite norms in compile order matching individual read_param_grad.
#[test]
fn grad_inspection_api_basic() {
    use meganeura::Graph;
    let mut g = Graph::new();
    let x = g.input("x", &[2, 3]);
    let w = g.parameter("weights", &[3, 2]);
    let b = g.parameter("bias", &[2]);
    let h = g.matmul(x, w);
    let h = g.bias_add(h, b);
    let target = g.input("target", &[2, 2]);
    let loss = g.mse_loss(h, target);
    g.set_outputs(vec![loss]);
    let mut session = meganeura::build(&g, crate::support::gpu::config()).0;

    session.set_input("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    session.set_input("target", &[0.5, 0.5, 0.5, 0.5]);
    session.set_parameter("weights", &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
    session.set_parameter("bias", &[0.1, -0.1]);
    session.step();
    session.wait();

    // param_names enumerates both params.
    let names = session.param_names();
    assert!(names.contains(&"weights"), "weights in param_names");
    assert!(names.contains(&"bias"), "bias in param_names");

    // has_param_grad true for both since loss flows through both.
    assert!(session.has_param_grad("weights"), "weights has grad");
    assert!(session.has_param_grad("bias"), "bias has grad");
    assert!(!session.has_param_grad("nonexistent"), "missing → false");

    // param_size matches buffer size in f32 elements.
    assert_eq!(session.param_size("weights"), Some(6));
    assert_eq!(session.param_size("bias"), Some(2));
    assert_eq!(session.param_size("missing"), None);

    // Bulk grad norms should agree with individual read_param_grad
    // computations (modulo float rounding).
    let bulk = session.read_all_param_grad_norms();
    assert_eq!(bulk.len(), 2, "two params with grads");
    for (name, bulk_norm) in &bulk {
        let n = session.param_size(name).unwrap();
        let mut grad = vec![0.0f32; n];
        session.read_param_grad(name, &mut grad);
        let manual: f32 = grad.iter().map(|&v| v * v).sum::<f32>().sqrt();
        let diff = (bulk_norm - manual).abs();
        assert!(
            diff < 1e-5 || diff < manual * 1e-4,
            "bulk norm for {} ({}) should match manual ({})",
            name,
            bulk_norm,
            manual
        );
        assert!(bulk_norm.is_finite(), "norm finite for {}", name);
    }

    // Bulk weight norms cover all params (including any without grads).
    let weights = session.read_all_param_norms();
    assert_eq!(weights.len(), 2);
    for (name, n) in &weights {
        assert!(n.is_finite() && *n > 0.0, "{} weight norm > 0", name);
    }

    // dump_grad_summary doesn't panic.
    session.dump_grad_summary(2);
}

/// Verify per-parameter LR multipliers actually scale the SGD update.
/// Two parameters; multiplier on one of them; after one SGD step the
/// scaled param should have moved that-many-times-more.
#[test]
fn lr_multipliers_apply_to_sgd_update() {
    use meganeura::Graph;
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2]);
    let w_a = g.parameter("a.weight", &[2, 2]);
    let w_b = g.parameter("b.weight", &[2, 2]);
    let h = g.matmul(x, w_a);
    let h = g.matmul(h, w_b);
    let target = g.input("target", &[2, 2]);
    let loss = g.mse_loss(h, target);
    g.set_outputs(vec![loss]);
    let mut session = meganeura::build(&g, crate::support::gpu::config()).0;

    let init = vec![1.0, 0.1, 0.1, 1.0];

    // Pass 1: default LR (no multipliers). Observe per-param updates.
    session.set_parameter("a.weight", &init);
    session.set_parameter("b.weight", &init);
    session.set_input("x", &[1.0, 0.0, 0.0, 1.0]);
    session.set_input("target", &[0.0, 0.0, 0.0, 0.0]);
    let base_lr = 0.01;
    session.set_learning_rate(base_lr);
    session.step();
    session.wait();

    let mut a_after = vec![0.0; 4];
    let mut b_after = vec![0.0; 4];
    session.read_param("a.weight", &mut a_after);
    session.read_param("b.weight", &mut b_after);
    let delta_a_default: f32 = a_after
        .iter()
        .zip(init.iter())
        .map(|(p, i)| (p - i).abs())
        .sum();
    let delta_b_default: f32 = b_after
        .iter()
        .zip(init.iter())
        .map(|(p, i)| (p - i).abs())
        .sum();

    // Pass 2: reset, apply 5x multiplier to b.weight only, observe.
    session.set_parameter("a.weight", &init);
    session.set_parameter("b.weight", &init);
    session.set_lr_multiplier("b.", 5.0);
    session.set_learning_rate(base_lr);
    session.step();
    session.wait();

    let mut a_after2 = vec![0.0; 4];
    let mut b_after2 = vec![0.0; 4];
    session.read_param("a.weight", &mut a_after2);
    session.read_param("b.weight", &mut b_after2);
    let delta_a_scaled: f32 = a_after2
        .iter()
        .zip(init.iter())
        .map(|(p, i)| (p - i).abs())
        .sum();
    let delta_b_scaled: f32 = b_after2
        .iter()
        .zip(init.iter())
        .map(|(p, i)| (p - i).abs())
        .sum();

    // a.weight's update should be unchanged (no multiplier applies).
    let a_diff = (delta_a_scaled - delta_a_default).abs();
    assert!(
        a_diff < delta_a_default * 0.05 + 1e-6,
        "a.weight update should be unaffected: default={} scaled={}",
        delta_a_default,
        delta_a_scaled
    );
    // b.weight's update should be ~5x its default.
    let b_ratio = delta_b_scaled / delta_b_default;
    assert!(
        (b_ratio - 5.0).abs() < 0.5,
        "b.weight update should scale by ~5x: default={} scaled={} ratio={}",
        delta_b_default,
        delta_b_scaled,
        b_ratio
    );

    // Pass 3: clear multipliers, verify both params back to default.
    session.set_parameter("a.weight", &init);
    session.set_parameter("b.weight", &init);
    session.clear_lr_multipliers();
    session.set_learning_rate(base_lr);
    session.step();
    session.wait();
    let mut b_after3 = vec![0.0; 4];
    session.read_param("b.weight", &mut b_after3);
    let delta_b_cleared: f32 = b_after3
        .iter()
        .zip(init.iter())
        .map(|(p, i)| (p - i).abs())
        .sum();
    assert!(
        (delta_b_cleared - delta_b_default).abs() < delta_b_default * 0.05 + 1e-6,
        "b.weight update should return to default after clear: default={} cleared={}",
        delta_b_default,
        delta_b_cleared
    );
}

/// A parameter behind `stop_gradient` has no gradient, so the update leaves
/// it alone, weight decay included, at any size. A parameter the loss does
/// reach stays trained when its gradient is zero, and so still decays.
#[test]
fn frozen_parameters_are_left_out_of_the_update() {
    for len in [1, 8] {
        let mut g = Graph::new();
        let trained = g.parameter("trained", &[len]);
        let frozen = g.parameter("frozen", &[len]);
        let idle = g.parameter("idle", &[len]);
        let gate = g.input("gate", &[len]);
        let detached = g.stop_gradient(frozen);
        let gated = g.mul(idle, gate);
        let sum = g.add(trained, detached);
        let sum = g.add(sum, gated);
        let loss = g.mean_all(sum);
        g.set_outputs(vec![loss]);
        let mut session = meganeura::build(&g, crate::support::gpu::config()).0;
        for name in ["trained", "frozen", "idle"] {
            session.set_parameter(name, &vec![2.0; len]);
        }
        session.set_input("gate", &vec![0.0; len]);
        session.set_adam(0.1, 0.9, 0.999, 1e-8);
        session.set_weight_decay(0.5);
        session.step();
        session.wait();

        let mut frozen = vec![0.0; len];
        session.read_param("frozen", &mut frozen);
        assert_eq!(frozen, vec![2.0; len], "length {len}");
        let mut idle = vec![0.0; len];
        session.read_param("idle", &mut idle);
        assert!(
            idle.iter().all(|value| (value - 1.9).abs() < 1e-6),
            "length {len}: {idle:?}"
        );
    }
}

#[test]
fn full_precision_weight_gradient_preserves_tiny_values() {
    // This shape reaches the f16 cooperative-matrix promotion threshold on
    // NVIDIA (16 * 8 = 128 output workgroups). The loss scale makes every
    // dL/dY element smaller than f16's minimum subnormal, while the f32
    // A^T*dY result remains representable. Routing this derivative matmul
    // through even compensated f16 therefore turns the whole weight gradient
    // into zero.
    // Keep the elementwise output dispatch below Vulkan's 65,535-workgroup
    // per-axis limit while retaining the same weight-gradient tile geometry.
    const ROWS: usize = 1_023;
    const INPUTS: usize = 512;
    const OUTPUTS: usize = 256;
    const LOSS_SCALE: f32 = 1.0e-6;

    let mut graph = Graph::new();
    let input = graph.input("input", &[ROWS, INPUTS]);
    let weight = graph.parameter("weight", &[INPUTS, OUTPUTS]);
    let prediction = graph.matmul(input, weight);
    let mean = graph.mean_all(prediction);
    let scale = graph.scalar(LOSS_SCALE);
    let loss = graph.mul(mean, scale);
    graph.set_outputs(vec![loss]);

    let mut session = meganeura::build(&graph, crate::support::gpu::config()).0;
    session.set_input("input", &vec![1.0; ROWS * INPUTS]);
    session.set_parameter("weight", &vec![0.0; INPUTS * OUTPUTS]);
    session.step();
    session.wait();

    let plan = session.plan();
    let parameter = plan
        .param_buffers
        .iter()
        .find_map(|(name, buffer)| (name == "weight").then_some(*buffer))
        .expect("weight parameter buffer");
    let gradient = plan
        .param_grad_pairs
        .iter()
        .find_map(|(candidate, gradient)| (*candidate == parameter).then_some(*gradient))
        .expect("weight gradient buffer");
    let mut actual = vec![0.0; INPUTS * OUTPUTS];
    session.read_buffer(gradient, &mut actual);

    let expected = LOSS_SCALE / OUTPUTS as f32;
    let max_error = actual
        .iter()
        .map(|value| (value - expected).abs())
        .fold(0.0_f32, f32::max);
    assert!(actual.iter().all(|value| value.is_finite()));
    assert!(
        actual.iter().all(|value| *value != 0.0),
        "full-precision weight gradient underflowed to zero"
    );
    assert!(
        max_error <= expected.abs() * 1.0e-4,
        "weight gradient error {max_error:e}, expected {expected:e}"
    );
}

/// Packed Q4 weights on every route a Q4 matmul takes, each against the
/// CPU's own quantize-dequantize round trip, so the tolerances bound the
/// kernel rather than the quantization:
///
/// * `tiled` — m > 1, with outliers like real weights.
/// * `GEMV` — decode multiplies one row at a time, and `compile.rs` sends
///   `m == 1 && n % 4 == 0` to the K-split GEMV, a separate shader that
///   needed its own Q4 variant: without one it emitted the f32 GEMV over
///   packed blocks and returned ~1e37. The GEMV K-splits the sum, so the
///   error is f32 reassociation only. `n = 1534` is the tiled control.
/// * `GEMV + add` — a fused matmul+add at m = 1 goes to `MatMulGemvAdd`, a
///   second shader that needed the same variant.
/// * `RmsNorm + GEMV` — RmsNorm folds into a following GEMV as
///   `Variant::GemvRmsNorm`, which does not compose with `Variant::Weight`.
///   Folding it into a Q4 GEMV ran the f32 kernel over packed blocks under a
///   binding layout with an extra buffer, so the corruption landed in
///   neighbouring buffers (a KV cache, in the graph that found it).
/// * `relu epilogue` — a store-side unary epilogue on the tiled matmul: the
///   epilogue generator emits the packed-B declaration and the pack8 staging
///   path, so this is one dispatch with packed B and the activation applied
///   at the store.
#[test]
fn q4_matmul_routes_match_cpu_quantization() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Route {
        Plain,
        Add,
        RmsNorm,
        Relu,
    }
    #[derive(Clone, Copy, Debug)]
    enum Tolerance {
        Absolute(f32),
        Relative(f32),
    }
    use Route::*;
    use Tolerance::*;
    // `((i % period) - period / 2) * step`.
    let ramp =
        |i: usize, (period, step): (usize, f32)| ((i % period) as f32 - (period / 2) as f32) * step;
    // Input ramp, weight ramp, and whether every 1000th weight is a 5x
    // outlier, as in real weights.
    let tiled = ((7, 0.5), (11, 0.3), true);
    let decode = ((13, 0.05), (97, 0.01), false);
    let epilogue = ((17, 0.05), (97, 0.01), false);
    let cases = [
        (Plain, [6, 1024, 2048], tiled, Absolute(0.1)),
        (Plain, [1, 576, 1536], decode, Absolute(1e-2)),
        (Plain, [1, 1536, 576], decode, Absolute(1e-2)),
        // n % 4 != 0: the tiled control.
        (Plain, [1, 576, 1534], decode, Absolute(1e-2)),
        (Add, [1, 576, 1536], decode, Absolute(1e-2)),
        (RmsNorm, [1, 576, 1536], decode, Relative(1e-3)),
        (Relu, [8, 256, 512], epilogue, Relative(1e-3)),
    ];
    let eps = 1e-5f32;
    let mut failures = Vec::new();
    for (route, [m, k, n], (input, weight, outliers), tolerance) in cases {
        let x: Vec<f32> = (0..m * k).map(|i| ramp(i, input)).collect();
        let w: Vec<f32> = (0..k * n)
            .map(|i| {
                let v = ramp(i, weight);
                if outliers && i % 1000 == 0 {
                    v * 5.0
                } else {
                    v
                }
            })
            .collect();
        let addend: Vec<f32> = (0..m * n).map(|i| ramp(i, (7, 0.02))).collect();
        let norm_w: Vec<f32> = (0..k).map(|i| 1.0 + ramp(i, (5, 0.1))).collect();

        let mut g = Graph::new();
        let x_in = g.input("x", &[m, k]);
        let h = if route == RmsNorm {
            let nw = g.parameter("norm_w", &[k]);
            g.rms_norm(x_in, nw, eps)
        } else {
            x_in
        };
        let w_q4 = g.parameter_q4("w", &[k, n]);
        let mut out = g.matmul(h, w_q4);
        if route == Add {
            let d = g.input("d", &[m, n]);
            out = g.add(out, d);
        } else if route == Relu {
            out = g.relu(out);
        }
        g.set_outputs(vec![out]);
        let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
        session.set_input("x", &x);
        session.set_parameter("w", &w);
        if route == Add {
            session.set_input("d", &addend);
        }
        if route == RmsNorm {
            session.set_parameter("norm_w", &norm_w);
        }
        session.step();
        session.wait();
        let gpu = session.read_output(m * n);

        let rows: Vec<f32> = if route == RmsNorm {
            x.chunks(k)
                .flat_map(|row| {
                    let ms = row.iter().map(|v| v * v).sum::<f32>() / k as f32;
                    let inv = (ms + eps).sqrt().recip();
                    row.iter().zip(&norm_w).map(move |(v, g)| v * inv * g)
                })
                .collect()
        } else {
            x
        };
        let w_deq =
            meganeura::runtime::dequantize_q4_0(&meganeura::runtime::quantize_q4_0(&w, k, n), k, n);
        let (mut max_err, mut scale) = (0.0f32, 0.0f32);
        for row in 0..m {
            for col in 0..n {
                let mut want = if route == Add {
                    addend[row * n + col]
                } else {
                    0.0
                };
                for i in 0..k {
                    want += rows[row * k + i] * w_deq[i * n + col];
                }
                if route == Relu {
                    want = want.max(0.0);
                }
                scale = scale.max(want.abs());
                max_err = max_err.max((gpu[row * n + col] - want).abs());
            }
        }
        let within = match tolerance {
            Absolute(t) => max_err < t,
            Relative(t) => max_err / scale < t,
        };
        let finite = gpu.iter().all(|v| v.is_finite());
        let signs = route != Relu || gpu.iter().all(|&v| v >= 0.0);
        if !(within && finite && signs) {
            failures.push(format!(
                "{route:?} {m}x{k}x{n}: max_abs_err={max_err}, scale={scale}, \
                 {tolerance:?}, finite={finite}, relu signs={signs}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Roadmap: "quantized matmul, required before E4B". A decode graph is
/// all m=1 matmuls, so this is the shape the Q4 GEMV was for.
///
/// Only the seven per-layer projections are packed. The embedding table
/// stays f32 (`embedding` has no Q4 gather, and a tied `lm_head` shares
/// it), as do the norms and the KV cache. The f32 run doubles as the plain
/// KV-cache decode check: its logits must be finite and nonzero.
#[test]
#[cfg(feature = "models")]
fn smollm2_q4_projections_match_f32_decode() {
    use meganeura::models::smollm2;

    fn decode(config: &smollm2::Config, weights: smollm2::ProjectionWeights) -> (Vec<f32>, usize) {
        let mut g = Graph::new();
        let (logits, _k, _v) = smollm2::build_decode_graph_with(&mut g, config, 16, weights);
        g.set_outputs(vec![logits]);
        let mut s = meganeura::build(&g, crate::support::gpu::inference_config()).0;
        let mut param_bytes = 0usize;
        for (name, buf) in s.plan().param_buffers.clone() {
            let bytes = s.plan().buffers[buf.0 as usize];
            param_bytes += bytes;
            if name.contains("kv_cache") {
                s.set_parameter(&name, &vec![0.0f32; bytes / 4]);
                continue;
            }
            // A packed buffer is smaller than its logical element count, so
            // size the upload from the weight shape, not the buffer.
            let n = s
                .plan()
                .weight_buffers
                .get(&buf)
                .map(|&(_, r, c)| r * c)
                .unwrap_or(bytes / 4);
            let seed = name.bytes().fold(2166136261u32, |h, b| {
                h.wrapping_mul(16777619) ^ u32::from(b)
            });
            let data: Vec<f32> = (0..n)
                .map(|i| {
                    let x = seed.wrapping_add((i as u32).wrapping_mul(2654435761)) as f32
                        / (1u32 << 31) as f32;
                    (x - 1.0) * 0.2
                })
                .collect();
            s.set_parameter(&name, &data);
        }
        let mut logits = Vec::new();
        for (pos, tok) in [1u32, 2, 3, 4, 5].iter().enumerate() {
            s.set_input_u32("token_ids", &[*tok]);
            s.set_input_u32("kv_pos", &[pos as u32]);
            s.step();
            s.wait();
            logits = s.read_output(config.vocab_size);
        }
        (logits, param_bytes)
    }

    let config = smollm2::Config {
        hidden_size: 64, // One 64-wide head keeps the decode fixture small.
        num_attention_heads: 1,
        num_key_value_heads: 1,
        ..smollm2::Config::small_test()
    };
    let (f32_logits, f32_bytes) = decode(&config, smollm2::ProjectionWeights::F32);
    let (q4_logits, q4_bytes) = decode(&config, smollm2::ProjectionWeights::Q4);

    for (what, logits) in [("f32", &f32_logits), ("Q4", &q4_logits)] {
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "{what} decode produced non-finite logits"
        );
    }
    let scale = f32_logits
        .iter()
        .cloned()
        .fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 1e-10, "f32 decode logits are all zero");
    let err = f32_logits
        .iter()
        .zip(&q4_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0)
    };
    // Bound quantization error relative to the f32 logit scale.
    assert!(
        err / scale < 0.05,
        "Q4 decode diverged from f32: max_abs_err={err} (logit range {scale})"
    );
    assert_eq!(
        argmax(&f32_logits),
        argmax(&q4_logits),
        "Q4 decode would generate a different token"
    );
    assert!(
        q4_bytes * 2 < f32_bytes,
        "Q4 parameters should be far smaller: {q4_bytes} vs {f32_bytes} bytes"
    );
}

/// A fused epilogue on a matmul small enough to be demoted to 32×32 tiles.
///
/// `select_variants` rewrites `workgroups` for the smaller tile, so the
/// epilogue pipeline has to be generated for the same geometry — and with
/// the matching staging maps, since the 64-wide and 32-wide skeletons
/// split the flat thread index differently. Getting the tile right but the
/// maps wrong stages the wrong elements into shared memory, which is a
/// value error rather than a dispatch-shape one, so this compares against
/// a CPU reference. `small_tile_demotion_survives_epilogue_fusion` covers
/// the dispatch geometry itself.
#[test]
fn small_tile_matmul_with_epilogue_matches_cpu() {
    let dim = 64usize;
    let a: Vec<f32> = (0..dim * dim)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let w: Vec<f32> = (0..dim * dim)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.03)
        .collect();

    let mut g = Graph::new();
    let x = g.input("x", &[dim, dim]);
    let p = g.parameter("w", &[dim, dim]);
    let mm = g.matmul(x, p);
    let out = g.relu(mm);
    g.set_outputs(vec![out]);
    let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
    session.set_input("x", &a);
    session.set_parameter("w", &w);
    session.step();
    session.wait();
    let gpu = session.read_output(dim * dim);

    let mut max_err = 0.0f32;
    let mut scale = 0.0f32;
    for row in 0..dim {
        for col in 0..dim {
            let mut want = 0.0f32;
            for i in 0..dim {
                want += a[row * dim + i] * w[i * dim + col];
            }
            let want = want.max(0.0);
            scale = scale.max(want.abs());
            max_err = max_err.max((gpu[row * dim + col] - want).abs());
        }
    }
    assert!(
        max_err / scale.max(1e-6) < 1e-4,
        "small-tile epilogue diverged: max_abs_err={max_err} (scale {scale})"
    );
}

/// The PCG-style stream every GGUF block fixture draws its bytes from.
#[cfg(feature = "gguf")]
fn block_rng(seed: u32) -> impl FnMut() -> u32 {
    let mut st = seed | 1;
    move || {
        st = st.wrapping_mul(747796405).wrapping_add(2891336453);
        let w = ((st >> ((st >> 28) + 4)) ^ st).wrapping_mul(277803737);
        (w >> 22) ^ w
    }
}

/// Build one Q4_K superblock with a realistic spread: per-sub-block scales
/// and mins that actually differ, and quants across the whole nibble range.
/// Packed exactly the way `get_scale_min_k4` expects to read it back.
#[cfg(feature = "gguf")]
fn q4k_superblock(seed: u32) -> Vec<u8> {
    let mut rnd = block_rng(seed);
    let mut b = vec![0u8; 144];
    b[0..2].copy_from_slice(&half::f16::from_f32(0.0035).to_bits().to_le_bytes());
    b[2..4].copy_from_slice(&half::f16::from_f32(0.0021).to_bits().to_le_bytes());
    let sc: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    let mn: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    for j in 0..4 {
        b[4 + j] = sc[j] & 63;
        b[8 + j] = mn[j] & 63;
    }
    for j in 4..8 {
        b[8 + j] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
        b[j] |= (sc[j] >> 4) << 6;
        b[4 + j] |= (mn[j] >> 4) << 6;
    }
    for i in 0..128 {
        b[16 + i] = (rnd() % 256) as u8;
    }
    b
}

#[cfg(feature = "gguf")]
fn assert_gguf_packed_matmul(
    case: &str,
    tensor: meganeura::load::gguf::GgufTensor,
    m: usize,
    tolerance: f32,
) {
    use meganeura::graph::DType;

    let [k, n] = tensor.dims.as_slice() else {
        panic!("{case}: expected a matrix, got {:?}", tensor.dims);
    };
    let (k, n) = (*k, *n);
    let reference = tensor.to_f32().unwrap();
    let (dtype, packed) = tensor.to_packed().unwrap();
    let input: Vec<f32> = (0..m * k)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
        .collect();
    let mut graph = Graph::new();
    let x = graph.input("x", &[m, k]);
    let w = match dtype {
        DType::Q4_0 => graph.parameter_q4("w", &[k, n]),
        DType::Q40 => graph.parameter_q40("w", &[k, n]),
        DType::Q8_0 => graph.parameter_q8("w", &[k, n]),
        DType::Q4K => graph.parameter_q4k("w", &[k, n]),
        DType::Q6K => graph.parameter_q6k("w", &[k, n]),
        DType::Q5K => graph.parameter_q5k("w", &[k, n]),
        DType::Q3K => graph.parameter_q3k("w", &[k, n]),
        other => panic!("{case}: unexpected packed dtype {other:?}"),
    };
    let out = graph.matmul(x, w);
    graph.set_outputs(vec![out]);
    // This compares against GGML's own dequantizer at f32 tolerance, which
    // is a claim about the decode path. Quantized activations deliberately
    // compute something else, so they are pinned off here rather than
    // letting the environment decide what this test measures.
    let mut session = meganeura::build(
        &graph,
        meganeura::SessionConfig {
            options: meganeura::compile::CompileOptions {
                quantized_activations: false,
                ..meganeura::compile::CompileOptions::from_env()
            },
            ..crate::support::gpu::inference_config()
        },
    )
    .0;
    session.set_input("x", &input);
    session.set_parameter_packed("w", &packed);
    session.step();
    session.wait();
    let actual = session.read_output(m * n);

    let mut max_error = 0.0f32;
    let mut scale = 0.0f32;
    for row in 0..m {
        for col in 0..n {
            let expected = (0..k)
                .map(|i| input[row * k + i] * reference[i * n + col])
                .sum::<f32>();
            scale = scale.max(expected.abs());
            max_error = max_error.max((actual[row * n + col] - expected).abs());
        }
    }
    assert!(
        actual.iter().all(|v| v.is_finite()),
        "{case}: non-finite output"
    );
    assert!(
        max_error / scale.max(1e-6) < tolerance,
        "{case}: max_abs_err={max_error}, scale={scale}, tolerance={tolerance}"
    );
}

/// Every native K-quant refuses the two things it cannot do, in one test
/// rather than one per format: there is no host encoder, so `set_parameter`
/// must send callers to `set_parameter_packed`; and blocks run along the
/// parameter's first dimension while decoders index along K, so a
/// transposed B has no correct reading.
#[test]
fn k_quants_are_load_only_and_refuse_transposed_b() {
    use meganeura::graph::DType;

    // Quiet the per-case backtraces; the assertions below report failures.
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));

    let build = |g: &mut Graph, dtype: DType, name: &str, shape: &[usize]| match dtype {
        DType::Q4K => g.parameter_q4k(name, shape),
        DType::Q5K => g.parameter_q5k(name, shape),
        DType::Q6K => g.parameter_q6k(name, shape),
        DType::Q3K => g.parameter_q3k(name, shape),
        DType::Q40 => g.parameter_q40(name, shape),
        other => panic!("unexpected dtype {other:?}"),
    };

    let mut failures = Vec::new();
    // GGML Q4_0 is load-only for the same reason as the K-quants: the
    // encoder Meganeura has produces its own asymmetric Q4, not this.
    for dtype in [DType::Q4K, DType::Q5K, DType::Q6K, DType::Q3K, DType::Q40] {
        let (k, n) = (256usize, 4usize);

        // No host encoder: f32 upload must be refused.
        let upload = std::panic::catch_unwind(|| {
            let mut g = Graph::new();
            let x = g.input("x", &[1, k]);
            let w = build(&mut g, dtype, "w", &[k, n]);
            let out = g.matmul(x, w);
            g.set_outputs(vec![out]);
            let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
            session.set_parameter("w", &vec![0.1f32; k * n]);
        });
        if upload.is_ok() {
            failures.push(format!("{dtype:?}: set_parameter should have been refused"));
        }

        // Transposed B has no correct reading for a block format.
        let bt = std::panic::catch_unwind(|| {
            let mut g = Graph::new();
            let x = g.input("x", &[1, 512]);
            let w = build(&mut g, dtype, "w", &[256, 512]);
            let out = g.matmul_bt(x, w);
            g.set_outputs(vec![out]);
            let _ = meganeura::build(&g, crate::support::gpu::inference_config());
        });
        if bt.is_ok() {
            failures.push(format!("{dtype:?}: matmul_bt should have been refused"));
        }
    }

    std::panic::set_hook(previous);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Every GGUF packed weight format against the loader's CPU references,
/// which are themselves written from `ggml-quants.c`.
///
/// One test rather than one per format and shape: these all exercise the
/// same decode-and-multiply path, and the per-case label says which row
/// failed. The shapes cover what actually differs —
///
/// * `tiled` — the batched-staging path, one output tile.
/// * `GEMV` — `m = 1`, the separate K-split shader decode runs.
/// * `multi-tile` — 65 x 512 x 68, past one 64x64 tile in both M and N and
///   two superblocks deep in K, so tile offsets and K-block progression are
///   exercised rather than a single tile.
/// * `odd pad` — an odd superblock count for the formats whose blocks are
///   not a whole number of words, so half of them start at byte 2 and the
///   buffer needs a tail.
#[test]
#[cfg(feature = "gguf")]
fn gguf_packed_matmul_variants_match_ggml_reference() {
    use meganeura::load::gguf::{GgmlType, GgufTensor};

    type Build = fn(u32) -> Vec<u8>;
    // (type, builder, elements per block, bytes per block)
    let formats: [(GgmlType, Build, usize, usize); 5] = [
        (GgmlType::Q4K, q4k_superblock as Build, 256, 144),
        (GgmlType::Q5K, q5k_superblock as Build, 256, 176),
        // 210, 110 and 18 bytes: not whole words, so the odd-count case
        // matters for these three.
        (GgmlType::Q6K, q6k_superblock as Build, 256, 210),
        (GgmlType::Q3K, q3k_superblock as Build, 256, 110),
        (GgmlType::Q4_0, q40_block as Build, 32, 18),
    ];

    for (ty, build, block, bytes) in formats {
        let unaligned = !bytes.is_multiple_of(4);
        // (label, m, k, n)
        let mut shapes = vec![
            ("tiled", 3usize, 512usize, 4usize),
            ("GEMV", 1, 256, 8),
            ("multi-tile", 65, 512, 68),
        ];
        if unaligned {
            shapes.push(("odd pad", 2, 256, 3));
        }
        for (label, m, k, n) in shapes {
            let blocks = k / block * n;
            let mut data = Vec::new();
            for s in 0..blocks {
                data.extend_from_slice(&build(s as u32 + 1));
            }
            assert_eq!(data.len(), blocks * bytes, "{ty:?} {label}: block size");
            if unaligned && !(blocks * bytes).is_multiple_of(4) {
                assert_ne!(data.len() % 4, 0, "{ty:?} {label}: expected a ragged tail");
            }
            assert_gguf_packed_matmul(
                &format!("{ty:?} {label}"),
                GgufTensor::new(vec![k, n], ty, data),
                m,
                1e-5,
            );
        }
    }
}

/// One GGML Q4_0 block: an f16 scale and sixteen nibble bytes spanning the
/// full 0..15 range, so both halves of the split-nibble layout and both ends
/// of the -8 bias are exercised.
#[cfg(feature = "gguf")]
fn q40_block(seed: u32) -> Vec<u8> {
    let mut rnd = block_rng(seed);
    let mut b = vec![0u8; 18];
    // A scale that varies per block, so a decoder reading the wrong block's
    // header shows up rather than cancelling out.
    let d = 0.015 + (seed % 7) as f32 * 0.004;
    b[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    for byte in b[2..18].iter_mut() {
        *byte = (rnd() & 0xFF) as u8;
    }
    // Pin the extremes: nibble 0 decodes to -8d and nibble 15 to +7d.
    b[2] = 0x0F;
    b[3] = 0xF0;
    b
}

/// One Q5_K superblock: a spread of scales and mins, plus full-range
/// nibbles and high bits.
#[cfg(feature = "gguf")]
fn q5k_superblock(seed: u32) -> Vec<u8> {
    let mut rnd = block_rng(seed);
    let mut b = vec![0u8; 176];
    b[0..2].copy_from_slice(&half::f16::from_f32(0.0031).to_bits().to_le_bytes());
    b[2..4].copy_from_slice(&half::f16::from_f32(0.0019).to_bits().to_le_bytes());
    let sc: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    let mn: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    for j in 0..4 {
        b[4 + j] = sc[j] & 63;
        b[8 + j] = mn[j] & 63;
    }
    for j in 4..8 {
        b[8 + j] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
        b[j] |= (sc[j] >> 4) << 6;
        b[4 + j] |= (mn[j] >> 4) << 6;
    }
    // qh at 16..48 then qs at 48..176.
    for byte in b[16..176].iter_mut() {
        *byte = (rnd() % 256) as u8;
    }
    b
}

/// One Q3_K superblock: full-range hmask, 2-bit quants and packed scales.
#[cfg(feature = "gguf")]
fn q3k_superblock(seed: u32) -> Vec<u8> {
    let mut rnd = block_rng(seed);
    let mut b = vec![0u8; 110];
    for byte in b[..108].iter_mut() {
        *byte = (rnd() % 256) as u8;
    }
    b[108..110].copy_from_slice(&half::f16::from_f32(0.0042).to_bits().to_le_bytes());
    b
}

/// One Q6_K superblock with signed scales spanning both polarities and
/// quants across the full 6-bit range.
#[cfg(feature = "gguf")]
fn q6k_superblock(seed: u32) -> Vec<u8> {
    let mut rnd = block_rng(seed);
    let mut b = vec![0u8; 210];
    // ql and qh: full range.
    for byte in b[..192].iter_mut() {
        *byte = (rnd() % 256) as u8;
    }
    // int8 scales, deliberately straddling zero.
    for byte in b[192..208].iter_mut() {
        *byte = ((rnd() % 80) as i32 - 40) as i8 as u8;
    }
    b[208..210].copy_from_slice(&half::f16::from_f32(0.0012).to_bits().to_le_bytes());
    b
}

/// A subnormal f16 block scale is an ordinary f32, and must survive.
///
/// `0x0100` is 2^-16: subnormal as a half, exactly representable as a
/// float. The hand-assembled decoder this replaced flushed `expo == 0` to
/// zero, which erased the whole superblock. Every other fixture here uses
/// a normal scale, so nothing else would catch it.
#[test]
#[cfg(feature = "gguf")]
fn q6k_preserves_subnormal_block_scales() {
    use meganeura::load::gguf::{GgmlType, GgufTensor};

    let (k, n) = (256usize, 4usize);
    let mut block = vec![0u8; 210];
    // ql = qh = 0xff gives the maximum 6-bit quant, 63 -> 63 - 32 = 31.
    for b in block[..192].iter_mut() {
        *b = 0xFF;
    }
    for b in block[192..208].iter_mut() {
        *b = 127; // int8 subscale
    }
    block[208..210].copy_from_slice(&0x0100u16.to_le_bytes()); // d = 2^-16

    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&block);
    }
    let tensor = GgufTensor::new(vec![k, n], GgmlType::Q6K, data.clone());
    let w_ref = tensor.to_f32().unwrap();
    // 2^-16 * 127 * 31, an ordinary number.
    let want_elem = (2.0f32).powi(-16) * 127.0 * 31.0;
    assert!(
        (w_ref[0] - want_elem).abs() < 1e-9,
        "CPU reference lost the subnormal scale: {}",
        w_ref[0]
    );

    let (_, packed) = tensor.to_packed().unwrap();
    // One-hot input, so each output is a single weight.
    let mut a = vec![0.0f32; k];
    a[0] = 1.0;

    let mut g = Graph::new();
    let x = g.input("x", &[1, k]);
    let w = g.parameter_q6k("w", &[k, n]);
    let out = g.matmul(x, w);
    g.set_outputs(vec![out]);
    let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
    session.set_input("x", &a);
    session.set_parameter_packed("w", &packed);
    session.step();
    session.wait();
    let gpu = session.read_output(n);

    for (col, &got) in gpu.iter().enumerate() {
        assert!(
            got != 0.0,
            "column {col}: subnormal scale decoded to zero on the GPU"
        );
        assert!(
            (got - w_ref[col]).abs() / w_ref[col].abs() < 1e-5,
            "column {col}: got {got}, want {}",
            w_ref[col]
        );
    }
}

/// Default extraction concatenates SwiGLU gate/up into one matmul, so
/// `set_parameter_packed` has to restage that derived buffer from the two
/// uploads; uploading only the named sources leaves it uninitialized. Q3_K is
/// the interesting format: each source pads to a word, but that tail must not
/// land between the two sources' superblocks. Its uploads arrive in reverse
/// declaration order.
#[test]
#[cfg(feature = "gguf")]
fn swiglu_packed_concat_matches_reference() {
    use meganeura::load::gguf::{GgmlType, GgufTensor};

    type Build = fn(u32) -> Vec<u8>;
    let (m, k, n) = (2usize, 256usize, 4usize);
    // (format, superblock builder, gate and up seeds, upload `up` first)
    let cases: [(GgmlType, Build, u32, u32, bool); 2] = [
        (GgmlType::Q4K, q4k_superblock, 3, 19, false),
        (GgmlType::Q3K, q3k_superblock, 5, 23, true),
    ];
    for (ty, build, gate_seed, up_seed, up_first) in cases {
        let tensor = |seed: u32| {
            let data = (0..(k / 256 * n) as u32)
                .flat_map(|s| build(s + seed))
                .collect();
            GgufTensor::new(vec![k, n], ty, data)
        };
        let (gate_t, up_t) = (tensor(gate_seed), tensor(up_seed));
        let gate_ref = gate_t.to_f32().unwrap();
        let up_ref = up_t.to_f32().unwrap();
        let (_, gate_packed) = gate_t.to_packed().unwrap();
        let (_, up_packed) = up_t.to_packed().unwrap();

        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect();

        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let param = |g: &mut Graph, name: &str| match ty {
            GgmlType::Q4K => g.parameter_q4k(name, &[k, n]),
            _ => g.parameter_q3k(name, &[k, n]),
        };
        let gate_w = param(&mut g, "gate");
        let up_w = param(&mut g, "up");
        let gate = g.matmul(x, gate_w);
        let up = g.matmul(x, up_w);
        let out = g.swiglu(gate, up);
        g.set_outputs(vec![out]);
        let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
        assert!(
            session.has_parameter("gate+up"),
            "{ty:?}: expected SwiGLU concat fusion so packed upload restages the derived weight"
        );
        session.set_input("x", &a);
        let mut uploads = [("gate", &gate_packed), ("up", &up_packed)];
        if up_first {
            uploads.reverse();
        }
        for (name, packed) in uploads {
            session.set_parameter_packed(name, packed);
        }
        session.step();
        session.wait();
        let gpu = session.read_output(m * n);

        let silu = |v: f32| v / (1.0 + (-v).exp());
        let mut max_err = 0.0f32;
        let mut scale = 0.0f32;
        for row in 0..m {
            for col in 0..n {
                let mut gate_acc = 0.0f32;
                let mut up_acc = 0.0f32;
                for i in 0..k {
                    gate_acc += a[row * k + i] * gate_ref[i * n + col];
                    up_acc += a[row * k + i] * up_ref[i * n + col];
                }
                let want = silu(gate_acc) * up_acc;
                scale = scale.max(want.abs());
                max_err = max_err.max((gpu[row * n + col] - want).abs());
            }
        }
        assert!(
            gpu.iter().all(|v| v.is_finite()),
            "{ty:?} SwiGLU produced non-finite values"
        );
        assert!(
            max_err / scale.max(1e-6) < 1e-4,
            "{ty:?} SwiGLU concat diverged from the reference: \
             max_abs_err={max_err} (scale {scale})"
        );
    }
}

/// Exercise both repacked legacy formats on the paths their layout is most
/// likely to break: multi-column Q4 and K-split Q8 GEMV.
#[test]
#[cfg(feature = "gguf")]
fn gguf_repacked_matmuls_match_reference() {
    use meganeura::load::gguf::{GgmlType, GgufTensor};

    fn ggml_q4_0_block(d: f32, nibbles: [u8; 32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(18);
        b.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for j in 0..16 {
            b.push(nibbles[j] | (nibbles[j + 16] << 4));
        }
        b
    }

    let (m, k, n) = (2usize, 32usize, 4usize);
    let mut data = Vec::new();
    for col in 0..n {
        let nibbles: [u8; 32] = std::array::from_fn(|i| ((i + col * 3) % 16) as u8);
        data.extend(ggml_q4_0_block(0.25 * (col as f32 + 1.0), nibbles));
    }
    assert_gguf_packed_matmul(
        "GGUF Q4_0 multi-column tiled matmul",
        GgufTensor::new(vec![k, n], GgmlType::Q4_0, data),
        m,
        1e-5,
    );

    let mut q8 = Vec::new();
    for col in 0..n {
        q8.extend_from_slice(
            &half::f16::from_f32(0.02 * (col + 1) as f32)
                .to_bits()
                .to_le_bytes(),
        );
        q8.extend((0..32).map(|i| (i - 16 + col as i32) as i8 as u8));
    }
    assert_gguf_packed_matmul(
        "GGUF Q8_0 GEMV",
        GgufTensor::new(vec![k, n], GgmlType::Q8_0, q8),
        1,
        1e-5,
    );
}

/// Packed blocks run along the parameter's first dimension, which differs
/// from K for transposed B. Cover the plain, add-fused, and epilogue
/// routes without emitting a GPU shader for any of them.
#[test]
fn block_quantized_matmul_bt_variants_are_refused() {
    let (m, k, n) = (1usize, 512usize, 256usize);
    for (case, q4, add, relu) in [
        ("Q4 plain", true, false, false),
        ("Q4_K plain", false, false, false),
        ("Q4_K fused add", false, true, false),
        ("Q4_K fused add+relu", false, true, true),
    ] {
        let rejected = std::panic::catch_unwind(|| {
            let mut graph = Graph::new();
            let x = graph.input("x", &[m, k]);
            let w = if q4 {
                graph.parameter_q4("w", &[n, k])
            } else {
                graph.parameter_q4k("w", &[n, k])
            };
            let mut out = graph.matmul_bt(x, w);
            if add {
                let bias = graph.parameter("bias", &[m, n]);
                out = graph.add(out, bias);
            }
            if relu {
                out = graph.relu(out);
            }
            graph.set_outputs(vec![out]);
            let optimized = meganeura::optimize::optimize(&graph);
            meganeura::compile::compile(&optimized);
        });
        assert!(rejected.is_err(), "{case} reached codegen");
    }
}

/// The reduction extent has to fill whole 256-element superblocks.
#[test]
#[should_panic(expected = "multiple of 256")]
fn q4k_rejects_unaligned_reduction_extent() {
    let mut g = Graph::new();
    let _ = g.parameter_q4k("w", &[128, 4]);
}

/// Regression test for the kindle batch>1 silent-zero-gradient bug.
///
/// Models the canonical failure mode: graph declares a parameter buffer
/// of size `[batch * channels]` (e.g. a per-batch broadcast bias), but
/// `set_parameter` is called with only the per-channel `[channels]`
/// slice from a safetensors file.  Before the `upload_buffer`
/// size-check, the GPU buffer's tail past the supplied data stayed at
/// whatever it was initialized to (zero on first allocation), and the
/// kernel reading the buffer silently produced garbage for the
/// unwritten portion.  The repro in mind-games was kindle's
/// EfficientNet V2-S BN bias at `batch_size=4`: lane 0 trained, lanes
/// 1-3 silently saw zero features for 50k steps.
///
/// Now `upload_buffer` asserts data byte-length equals the buffer's
/// declared byte size.  This test must panic with the new message.
#[test]
#[should_panic(expected = "byte-size mismatch")]
fn upload_buffer_rejects_undersized_parameter_upload() {
    // Build a graph that declares a `[48]`-element bias (mimicking a
    // per-batch broadcast: 2 batches × 24 channels), used as a 1D bias
    // over a `[1, 48]` input.  Then upload only `[24]` floats — the
    // shape a per-channel safetensors slice would supply.
    let mut g = Graph::new();
    let x = g.input("x", &[1, 48]);
    let bias = g.parameter("bias", &[48]);
    let y = g.bias_add(x, bias);
    g.set_outputs(vec![y]);

    let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
    let undersized = vec![0.5_f32; 24]; // 24 floats == 96 bytes
    // Buffer is 48 floats == 192 bytes.  upload_buffer must panic with
    // "byte-size mismatch ... got 96, slot expects 192".
    session.set_parameter("bias", &undersized);
}

#[test]
fn multi_input_matmul_epilogue_matches_unfused() {
    use meganeura::CoopPolicy;

    // Large enough (256x256x256) to exercise cooperative promotion and
    // CooperativeWorkgroup when the device supports cooperative matrices.
    let (m, k, n) = (256usize, 256usize, 256usize);
    let mut g = Graph::new();
    let x = g.input("x", &[m, k]);
    let w1 = g.parameter("w1", &[k, n]);
    let b1 = g.parameter("b1", &[n]);
    let w2 = g.parameter("w2", &[n, n]);
    let b2 = g.parameter("b2", &[n]);
    let res = g.input("res", &[m, n]);
    // Whisper / SD U-Net FFN pattern: MatMul → BiasAdd → GeluErf → MatMul → BiasAdd → Add(res)
    let h = g.matmul(x, w1);
    let h = g.bias_add(h, b1);
    let h = g.gelu_erf(h);
    let y = g.matmul(h, w2);
    let y = g.bias_add(y, b2);
    let out = g.add(y, res);
    g.set_outputs(vec![out]);

    let x_data: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.013).sin() * 0.25)
        .collect();
    let w1_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.017).cos() * 0.1)
        .collect();
    let b1_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 0.2).collect();
    let w2_data: Vec<f32> = (0..n * n)
        .map(|i| ((i as f32) * 0.019).sin() * 0.1)
        .collect();
    let b2_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).cos() * 0.2).collect();
    let res_data: Vec<f32> = (0..m * n)
        .map(|i| ((i as f32) * 0.023).cos() * 0.3)
        .collect();

    let run = |fuse_dispatches: bool, coop: CoopPolicy| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse_dispatches;
        cfg.runtime.coop = coop;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input("x", &x_data);
        session.set_input("res", &res_data);
        session.set_parameter("w1", &w1_data);
        session.set_parameter("b1", &b1_data);
        session.set_parameter("w2", &w2_data);
        session.set_parameter("b2", &b2_data);
        session.step();
        session.wait();
        let dispatches = session.plan().dispatches.len();
        let epi_count = session
            .plan()
            .dispatches
            .iter()
            .filter(|d| {
                d.matmul_epilogue
                    .as_ref()
                    .is_some_and(|e| !e.inputs.is_empty())
            })
            .count();
        (session.read_output(m * n), dispatches, epi_count)
    };

    let (reference, _, _) = run(false, CoopPolicy::Disabled);
    for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
        let (actual, dispatches, epi_count) = run(true, coop);
        assert_eq!(dispatches, 2, "expected 2 fused matmuls ({coop:?})");
        assert_eq!(epi_count, 2, "expected 2 multi-input epilogues ({coop:?})");
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= tol,
            "multi-input matmul epilogue ({coop:?}) max_err={max_err} > {tol}"
        );
    }
}

#[test]
fn multi_input_conv2d_and_winograd_epilogue_matches_unfused() {
    use meganeura::CoopPolicy;

    // ResNet-50 bottleneck pattern with batch=2:
    //   1x1 Conv → AddPerChannel → ReLU → 3x3 Conv (Winograd) → AddPerChannel → Add(shortcut) → ReLU
    let (batch, c, h, w) = (2u32, 64u32, 16u32, 16u32);
    let spatial = (h * w) as usize;
    let total = (batch * c) as usize * spatial;
    let mut g = Graph::new();
    let x = g.input("x", &[total]);
    let w1 = g.parameter("w1", &[(c * c) as usize]);
    let b1 = g.parameter("b1", &[c as usize]);
    let w2 = g.parameter("w2", &[(c * c * 9) as usize]);
    let b2 = g.parameter("b2", &[c as usize]);
    let h1 = g.conv2d(x, w1, batch, c, h, w, c, 1, 1, 1, 0);
    let h1 = g.add_per_channel(h1, b1, c, h * w);
    let h1 = g.relu(h1);
    let h2 = g.conv2d(h1, w2, batch, c, h, w, c, 3, 3, 1, 1);
    let h2 = g.add_per_channel(h2, b2, c, h * w);
    let out = g.add(h2, x);
    let out = g.relu(out);
    g.set_outputs(vec![out]);

    let x_data: Vec<f32> = (0..total)
        .map(|i| ((i as f32) * 0.011).sin() * 0.3)
        .collect();
    let w1_data: Vec<f32> = (0..(c * c) as usize)
        .map(|i| ((i as f32) * 0.017).cos() * 0.1)
        .collect();
    let b1_data: Vec<f32> = (0..c as usize)
        .map(|i| ((i as f32) * 0.13).sin() * 0.2)
        .collect();
    let w2_data: Vec<f32> = (0..(c * c * 9) as usize)
        .map(|i| ((i as f32) * 0.007).sin() * 0.05)
        .collect();
    let b2_data: Vec<f32> = (0..c as usize)
        .map(|i| ((i as f32) * 0.09).cos() * 0.2)
        .collect();

    let run = |fuse_dispatches: bool, coop: CoopPolicy| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse_dispatches;
        cfg.runtime.coop = coop;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input("x", &x_data);
        session.set_parameter("w1", &w1_data);
        session.set_parameter("b1", &b1_data);
        session.set_parameter("w2", &w2_data);
        session.set_parameter("b2", &b2_data);
        session.step();
        session.wait();
        let epi_count = session
            .plan()
            .dispatches
            .iter()
            .filter(|d| {
                d.matmul_epilogue
                    .as_ref()
                    .is_some_and(|e| !e.inputs.is_empty())
            })
            .count();
        (session.read_output(total), epi_count)
    };

    let (reference, _) = run(false, CoopPolicy::Disabled);
    for (coop, tol) in [(CoopPolicy::Disabled, 1e-3), (CoopPolicy::AllowF16, 2e-2)] {
        let (actual, epi_count) = run(true, coop);
        assert_eq!(
            epi_count, 2,
            "expected both 1x1 conv and 3x3 Winograd output to carry multi-input epilogues ({coop:?})"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= tol,
            "multi-input conv2d/winograd epilogue ({coop:?}) max_err={max_err} > {tol}"
        );
    }
}

#[test]
fn long_k_matmul_epilogue_preserves_split_k_accuracy() {
    use meganeura::CoopPolicy;

    // Long scalar reductions (K >= LONG_SCALAR_K) rely on split-K partials to
    // avoid catastrophic F32 cancellation. Epilogue fusion must not displace
    // that accuracy safeguard.
    let (m, k, n) = (64usize, 49_152usize, 576usize);
    let mut g = Graph::new();
    let a = g.input("a", &[m, k]);
    let b = g.input("b", &[k, n]);
    let scale = g.input("scale", &[m, n]);
    let mm = g.matmul(a, b);
    let out = g.mul(mm, scale);
    g.set_outputs(vec![out]);

    let mut a_data = vec![0.0f32; m * k];
    for r in 0..m {
        let row = &mut a_data[r * k..(r + 1) * k];
        row[0] = 16_777_216.0; // 2^24
        for v in &mut row[1024..k - 1] {
            *v = 1.0;
        }
        row[k - 1] = -16_777_216.0;
    }
    let b_data = vec![1.0f32; k * n];
    let scale_data = vec![1.0f32; m * n];

    let mut cfg = crate::support::gpu::inference_config();
    cfg.options.fuse_dispatches = true;
    // Force scalar execution so the long-K split-K safeguard runs on all
    // backends (including Apple Silicon, where `NativeF32` takes 8x8 coop).
    cfg.runtime.coop = CoopPolicy::Disabled;
    let mut session = meganeura::build(&g, cfg).0;
    assert_eq!(
        session.plan().dispatches.len(),
        2,
        "expected long-K split-K producer + SumRows with fused mul epilogue, got {:?}",
        session
            .plan()
            .dispatches
            .iter()
            .map(|d| (&d.shader, &d.kernel, d.matmul_epilogue.is_some()))
            .collect::<Vec<_>>()
    );
    assert!(
        matches!(
            session.plan().dispatches[0].kernel,
            meganeura::compile::Kernel::SplitMatmul { .. }
        ),
        "expected SplitMatmul producer"
    );
    assert_eq!(
        session.plan().dispatches[1].shader,
        meganeura::compile::ShaderEntry::SumRows
    );
    assert!(
        session.plan().dispatches[1].matmul_epilogue.is_some(),
        "expected mul epilogue transferred onto SumRows reduction"
    );
    session.set_input("a", &a_data);
    session.set_input("b", &b_data);
    session.set_input("scale", &scale_data);
    session.step();
    session.wait();
    let out = session.read_output(m * n);
    let expected = (k - 1 - 1024) as f32; // 48,127
    let max_err = out
        .iter()
        .map(|&v| (v - expected).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        max_err, 0.0,
        "long-K matmul+mul lost precision: first={} expected={expected}",
        out[0]
    );
}

#[test]
fn register_conv_and_matmul_epilogues_match_unfused() {
    use meganeura::CoopPolicy;
    use meganeura::compile::Kernel;

    // 1. RegisterMatmul with multi-input BiasAdd + Add + Relu epilogue.
    {
        let (m, k, n) = (128usize, 64usize, 128usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w = g.parameter("w", &[k, n]);
        let b = g.parameter("b", &[n]);
        let res = g.input("res", &[m, n]);
        let mm = g.matmul(x, w);
        let biased = g.bias_add(mm, b);
        let added = g.add(biased, res);
        let out = g.relu(added);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.15)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 0.2).collect();
        let res_data: Vec<f32> = (0..m * n)
            .map(|i| ((i as f32) * 0.023).cos() * 0.3)
            .collect();

        let run = |fuse: bool, force_register: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            if force_register {
                cfg.options.knobs.prefer_matmul = Some(meganeura::kernels::matmul::Path::Register);
            }
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.set_input("res", &res_data);
            session.step();
            session.wait();
            let used_reg = session.plan().dispatches.iter().any(|d| {
                matches!(d.kernel, Kernel::RegisterMatmul(_)) && d.matmul_epilogue.is_some()
            });
            (session.read_output(m * n), used_reg)
        };

        let (reference, _) = run(false, false);
        let (actual, used_reg) = run(true, true);
        assert!(
            used_reg,
            "expected RegisterMatmul with fused multi-input epilogue"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-4, "RegisterMatmul epilogue max_err={max_err}");
    }

    // 2. RegisterConv (3x3 stride 2) + 1x1 RegisterMatmul Conv2d with multi-input epilogue.
    {
        let (ci, co, h, w) = (32usize, 64usize, 16usize, 16usize);
        let (oh, ow) = (8usize, 8usize);
        let mut g = Graph::new();
        let x = g.input("x", &[ci * h * w]);
        let w1 = g.parameter("w1", &[co * ci * 9]);
        let b1 = g.parameter("b1", &[co]);
        let c1 = g.conv2d(
            x, w1, 1, ci as u32, h as u32, w as u32, co as u32, 3, 3, 2, 1,
        );
        let c1 = g.add_per_channel(c1, b1, co as u32, (oh * ow) as u32);
        let c1 = g.relu(c1);
        let w2 = g.parameter("w2", &[co * co]);
        let b2 = g.parameter("b2", &[co]);
        let c2 = g.conv2d(
            c1, w2, 1, co as u32, oh as u32, ow as u32, co as u32, 1, 1, 1, 0,
        );
        let c2 = g.add_per_channel(c2, b2, co as u32, (oh * ow) as u32);
        let out = g.add(c2, c1);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..ci * h * w)
            .map(|i| ((i as f32) * 0.011).sin() * 0.5)
            .collect();
        let w1_data: Vec<f32> = (0..co * ci * 9)
            .map(|i| ((i as f32) * 0.017).cos() * 0.08)
            .collect();
        let b1_data: Vec<f32> = (0..co).map(|i| ((i as f32) * 0.09).sin() * 0.1).collect();
        let w2_data: Vec<f32> = (0..co * co)
            .map(|i| ((i as f32) * 0.013).sin() * 0.1)
            .collect();
        let b2_data: Vec<f32> = (0..co).map(|i| ((i as f32) * 0.05).cos() * 0.1).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w1", &w1_data);
            session.set_parameter("b1", &b1_data);
            session.set_parameter("w2", &w2_data);
            session.set_parameter("b2", &b2_data);
            session.step();
            session.wait();
            let reg_conv = session.plan().dispatches.iter().any(|d| {
                matches!(d.kernel, Kernel::RegisterConv(_)) && d.matmul_epilogue.is_some()
            });
            let reg_1x1 = session.plan().dispatches.iter().any(|d| {
                matches!(d.kernel, Kernel::RegisterMatmul(_)) && d.matmul_epilogue.is_some()
            });
            (session.read_output(co * oh * ow), reg_conv, reg_1x1)
        };

        let (reference, _, _) = run(false);
        let (actual, reg_conv, reg_1x1) = run(true);
        assert!(
            reg_conv,
            "expected RegisterConv with fused Bias+Relu epilogue"
        );
        assert!(
            reg_1x1,
            "expected 1x1 RegisterMatmul conv with fused Bias+Add epilogue"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "RegisterConv/1x1 epilogue max_err={max_err}"
        );
    }
}

#[test]
fn gemm_pointwise_relayout_matches_unfused() {
    use meganeura::CoopPolicy;

    // 1. MatMul(128x128x128) → BiasAdd → GeluErf → Transpose → Add(post_bias)
    //    Exercises coalesced Transpose2D + pre-scatter PerCol + post-scatter PerScatteredElement
    //    across both scalar and cooperative paths.
    {
        let (m, k, n) = (128usize, 128usize, 128usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w = g.parameter("w", &[k, n]);
        let b = g.parameter("b", &[n]);
        let post = g.input("post", &[n, m]);
        let h = g.matmul(x, w);
        let h = g.bias_add(h, b);
        let h = g.gelu_erf(h);
        let h = g.transpose(h);
        let out = g.add(h, post);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.2)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.1)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.09).sin() * 0.25).collect();
        let post_data: Vec<f32> = (0..n * m)
            .map(|i| ((i as f32) * 0.029).cos() * 0.3)
            .collect();

        let run = |fuse_dispatches: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse_dispatches;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_input("post", &post_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            (session.read_output(n * m), session.plan().dispatches.len())
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, dispatches) = run(true, coop);
            assert_eq!(
                dispatches, 1,
                "expected 1 fused gemm+pw+transpose+add ({coop:?})"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "gemm+pw+transpose+add ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }

    // 2. Head-split Permute: MatMul(32x128x256) → BiasAdd → Reshape([32, 4, 64]) → Permute([1, 0, 2])
    {
        let (s, k, h, d) = (32usize, 128usize, 4usize, 64usize);
        let n = h * d;
        let mut g = Graph::new();
        let x = g.input("x", &[s, k]);
        let w = g.parameter("w", &[k, n]);
        let b = g.parameter("b", &[n]);
        let y = g.matmul(x, w);
        let y = g.bias_add(y, b);
        let y = g.reshape(y, &[s, h, d]);
        let out = g.permute(y, &[1, 0, 2]);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..s * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.2)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.1)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 0.2).collect();

        let run = |fuse_dispatches: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse_dispatches;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            (session.read_output(s * n), session.plan().dispatches.len())
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, dispatches) = run(true, coop);
            assert_eq!(
                dispatches, 1,
                "expected 1 fused gemm+bias+permute ({coop:?})"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "gemm+bias+permute ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }

    // 3. Whisper stem / SD U-Net proj_in pattern:
    //    Conv2d(1x1) → AddPerChannel → GeluErf → Reshape([C, HW]) → Transpose → Add(pos_embed)
    {
        let (c, h, w) = (64u32, 16u32, 16u32);
        let hw = (h * w) as usize;
        let total = c as usize * hw;
        let mut g = Graph::new();
        let x = g.input("x", &[total]);
        let weight = g.parameter("w", &[(c * c) as usize]);
        let bias = g.parameter("b", &[c as usize]);
        let pos = g.parameter("pos", &[hw, c as usize]);
        let y = g.conv2d(x, weight, 1, c, h, w, c, 1, 1, 1, 0);
        let y = g.add_per_channel(y, bias, c, h * w);
        let y = g.gelu_erf(y);
        let y = g.reshape(y, &[c as usize, hw]);
        let y = g.transpose(y);
        let out = g.add(y, pos);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 0.013).sin() * 0.25)
            .collect();
        let w_data: Vec<f32> = (0..(c * c) as usize)
            .map(|i| ((i as f32) * 0.017).cos() * 0.1)
            .collect();
        let b_data: Vec<f32> = (0..c as usize)
            .map(|i| ((i as f32) * 0.11).sin() * 0.2)
            .collect();
        let pos_data: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 0.023).cos() * 0.3)
            .collect();

        let run = |fuse_dispatches: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse_dispatches;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.set_parameter("pos", &pos_data);
            session.step();
            session.wait();
            (session.read_output(total), session.plan().dispatches.len())
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, dispatches) = run(true, coop);
            assert_eq!(
                dispatches, 1,
                "expected 1 fused conv+bias+gelu+transpose+add ({coop:?})"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "conv+bias+gelu+transpose+add ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }
}

#[test]
fn gemv_cache_write_scatter_matches_unfused() {
    let (k, n, max_seq) = (64usize, 64usize, 8usize);
    let mut g = Graph::new();
    let x = g.input("x", &[1, k]);
    let norm_w = g.parameter("norm_w", &[k]);
    let w = g.parameter("w", &[k, n]);
    let cache = g.parameter("v_cache", &[max_seq, n]);
    let kv_pos = g.input_u32("kv_pos", &[1]);
    let h = g.rms_norm(x, norm_w, 1e-5);
    let v = g.matmul(h, w);
    let updated = g.cache_write(v, cache, kv_pos);
    let out = g.materialize(updated);
    g.set_outputs(vec![out]);

    let norm_data: Vec<f32> = (0..k)
        .map(|i| 0.8 + ((i as f32) * 0.1).sin() * 0.2)
        .collect();
    let w_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.017).cos() * 0.15)
        .collect();
    let zeros = vec![0.0f32; max_seq * n];

    let run = |fuse_dispatches: bool| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse_dispatches;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_parameter("norm_w", &norm_data);
        session.set_parameter("w", &w_data);
        session.set_parameter("v_cache", &zeros);
        let mut steps = Vec::new();
        for pos in 0..3u32 {
            let x_data: Vec<f32> = (0..k)
                .map(|i| ((i as f32 + pos as f32 * 7.0) * 0.05).sin())
                .collect();
            session.set_input("x", &x_data);
            session.set_input_u32("kv_pos", &[pos]);
            session.step();
            session.wait();
            steps.push(session.read_output(max_seq * n));
        }
        let has_cache_row = session.plan().dispatches.iter().any(|d| {
            d.matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.scatter.is_some())
        });
        (steps, has_cache_row)
    };

    let (reference, _) = run(false);
    let (actual, has_cache_row) = run(true);
    assert!(has_cache_row, "expected GEMV + CacheWriteRow fusion");
    for (step, (ref_buf, act_buf)) in reference.iter().zip(&actual).enumerate() {
        let max_err = ref_buf
            .iter()
            .zip(act_buf)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-5,
            "GEMV CacheWriteRow step {step} max_err={max_err}"
        );
    }
}

#[test]
fn ragged_nonsquare_coop_scatter_matches_unfused() {
    use meganeura::CoopPolicy;

    // Ragged non-square shape large enough (>= 128 workgroups) to trigger
    // cooperative tiles on F16-only devices, exercising column-major partial
    // tile scratch reads and distinguishing col*m+row from col*n+row.
    let (m, k, n) = (1000usize, 520usize, 256usize);
    let mut g = Graph::new();
    let x = g.input("x", &[m, k]);
    let w = g.parameter("w", &[k, n]);
    let b = g.parameter("b", &[n]);
    let h = g.matmul(x, w);
    let h = g.bias_add(h, b);
    let out = g.transpose(h);
    g.set_outputs(vec![out]);

    let x_data: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.007).sin() * 0.15)
        .collect();
    let w_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.011).cos() * 0.08)
        .collect();
    let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin() * 0.2).collect();

    let run = |fuse: bool, coop: CoopPolicy| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse;
        cfg.runtime.coop = coop;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input("x", &x_data);
        session.set_parameter("w", &w_data);
        session.set_parameter("b", &b_data);
        session.step();
        session.wait();
        let used_coop = session.plan().dispatches.iter().any(|d| d.use_coop());
        (
            session.read_output(m * n),
            session.plan().dispatches.len(),
            used_coop,
        )
    };

    let caps = meganeura::runtime::auto_tune(&crate::support::gpu::gpu(), 0).coop_caps;
    let expect_coop = caps.f16_shape().is_some() || caps.f32_tile > 0;
    let (reference, _, _) = run(false, CoopPolicy::Disabled);
    for (coop, tol) in [(CoopPolicy::Disabled, 1e-3), (CoopPolicy::AllowF16, 3e-2)] {
        let (actual, dispatches, used_coop) = run(true, coop);
        assert_eq!(dispatches, 1, "expected 1 fused dispatch ({coop:?})");
        if coop == CoopPolicy::AllowF16 && expect_coop {
            assert!(
                used_coop,
                "expected cooperative scatter dispatch on coop-capable GPU"
            );
        }
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= tol,
            "ragged non-square Transpose2D ({coop:?}) max_err={max_err} > {tol}"
        );
    }
}

#[test]
fn embedding_matmul_bias_relu_transpose_fused_matches_unfused() {
    use meganeura::CoopPolicy;
    let (vocab, seq, k, n) = (64usize, 128usize, 64usize, 64usize);
    let mut g = Graph::new();
    let ids = g.input_u32("ids", &[seq]);
    let table = g.parameter("table", &[vocab, k]);
    let w = g.parameter("w", &[k, n]);
    let bias = g.parameter("bias", &[n]);
    let emb = g.embedding(ids, table);
    let mm = g.matmul(emb, w);
    let biased = g.bias_add(mm, bias);
    let act = g.relu(biased);
    let out = g.transpose(act);
    g.set_outputs(vec![out]);

    let id_data: Vec<u32> = (0..seq).map(|i| ((i * 13 + 5) % vocab) as u32).collect();
    let table_data: Vec<f32> = (0..vocab * k)
        .map(|i| ((i as f32) * 0.031).sin() * 0.5)
        .collect();
    let w_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.019).cos() * 0.15)
        .collect();
    let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.25).collect();

    let run = |fuse_dispatches: bool, coop: CoopPolicy| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse_dispatches;
        cfg.runtime.coop = coop;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input_u32("ids", &id_data);
        session.set_parameter("table", &table_data);
        session.set_parameter("w", &w_data);
        session.set_parameter("bias", &b_data);
        session.step();
        session.wait();
        (
            session.read_output(seq * n),
            session.plan().dispatches.len(),
        )
    };

    let (reference, _) = run(false, CoopPolicy::Disabled);
    for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
        let (actual, dispatches) = run(true, coop);
        assert_eq!(
            dispatches, 1,
            "expected 1 fused embedding+matmul+bias+relu+transpose ({coop:?})"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= tol,
            "embedding+matmul+bias+relu+transpose ({coop:?}) max_err={max_err} > {tol}"
        );
    }
}

#[test]
fn permute_and_transpose_prologues_match_unfused() {
    use meganeura::CoopPolicy;
    // 1. Permute -> MatMul (InputGather::Permute) on both scalar & coop.
    {
        let (b, d1, d2, n) = (4usize, 16usize, 32usize, 64usize);
        let (m, k) = (b * d2, d1);
        let mut g = Graph::new();
        let x = g.input("x", &[b, d1, d2]);
        let p = g.permute(x, &[0, 2, 1]);
        let a = g.reshape(p, &[m, k]);
        let w = g.parameter("w", &[k, n]);
        let out = g.matmul(a, w);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..b * d1 * d2)
            .map(|i| ((i as f32) * 0.029).sin() * 0.6)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.2)
            .collect();

        let run = |fuse_dispatches: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse_dispatches;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.step();
            session.wait();
            (session.read_output(m * n), session.plan().dispatches.len())
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, dispatches) = run(true, coop);
            assert_eq!(dispatches, 1, "expected 1 fused permute+matmul ({coop:?})");
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "permute+matmul ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }

    // 2. Transpose(A) -> MatMul -> MatMulAT and Transpose(B) -> MatMul -> MatMulBT.
    for transpose_b in [false, true] {
        let (m, k, n) = (128usize, 64usize, 64usize);
        let mut g = Graph::new();
        let (a_in, b_in, out) = if transpose_b {
            let a = g.input("a", &[m, k]);
            let b = g.parameter("b", &[n, k]);
            let bt = g.transpose(b);
            (a, b, g.matmul(a, bt))
        } else {
            let a = g.input("a", &[k, m]);
            let b = g.parameter("b", &[k, n]);
            let at = g.transpose(a);
            (a, b, g.matmul(at, b))
        };
        let _ = (a_in, b_in);
        g.set_outputs(vec![out]);

        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.021).sin() * 0.4)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.013).cos() * 0.2)
            .collect();

        let run = |fuse_dispatches: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse_dispatches;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("a", &a_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            (session.read_output(m * n), session.plan().dispatches.len())
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, dispatches) = run(true, coop);
            assert_eq!(
                dispatches, 1,
                "expected 1 folded transpose+matmul (transpose_b={transpose_b}, {coop:?})"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "transpose+matmul (transpose_b={transpose_b}, {coop:?}) max_err={max_err} > {tol}"
            );
        }
    }
}

#[test]
fn rmsnorm_prologue_and_epilogue_compose_on_coop() {
    use meganeura::CoopPolicy;
    let (m, k, n) = (128usize, 64usize, 64usize);
    let mut g = Graph::new();
    let x = g.input("x", &[m, k]);
    let norm_w = g.parameter("norm_w", &[k]);
    let w = g.parameter("w", &[k, n]);
    let bias = g.parameter("bias", &[n]);
    let normed = g.rms_norm(x, norm_w, 1e-5);
    let mm = g.matmul(normed, w);
    let biased = g.bias_add(mm, bias);
    let out = g.silu(biased);
    g.set_outputs(vec![out]);

    let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.037).sin()).collect();
    let nw_data: Vec<f32> = (0..k)
        .map(|i| 0.9 + ((i as f32) * 0.1).cos() * 0.2)
        .collect();
    let w_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.019).cos() * 0.15)
        .collect();
    let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 0.2).collect();

    let run = |fuse_dispatches: bool, coop: CoopPolicy| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse_dispatches;
        cfg.runtime.coop = coop;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input("x", &x_data);
        session.set_parameter("norm_w", &nw_data);
        session.set_parameter("w", &w_data);
        session.set_parameter("bias", &b_data);
        session.step();
        session.wait();
        let has_both = session
            .plan()
            .dispatches
            .iter()
            .any(|d| d.matmul_prologue.is_some() && d.matmul_epilogue.is_some());
        let has_coop = session.plan().dispatches.iter().any(|d| d.use_coop());
        (session.read_output(m * n), has_both, has_coop)
    };

    let (reference, _, _) = run(false, CoopPolicy::Disabled);
    let (actual, has_both, has_coop) = run(true, CoopPolicy::AllowF16);
    if has_coop {
        assert!(
            has_both,
            "expected combined RmsNorm prologue + Bias+SiLU epilogue on coop matmul"
        );
    }
    let max_err = reference
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 2e-2,
        "rmsnorm+matmul+bias+silu coop max_err={max_err}"
    );
}

#[test]
fn dag_prologue_matmul_matches_reference() {
    use meganeura::CoopPolicy;
    use meganeura::compile::{BufferRef, IndexMap, LoadSlot, SlotInput};
    use meganeura::schedule::{PointwiseDAG, Pw};

    let (m, k, n) = (128usize, 64usize, 64usize);
    let mut g = Graph::new();
    let a = g.input("a", &[m, k]);
    let b = g.parameter("b", &[k, n]);
    let out = g.matmul(a, b);
    g.set_outputs(vec![out]);

    let a_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.031).sin()).collect();
    let row_shift: Vec<f32> = (0..m).map(|i| ((i as f32) * 0.11).cos() * 0.25).collect();
    let col_scale: Vec<f32> = (0..k)
        .map(|i| 0.75 + ((i as f32) * 0.13).sin() * 0.3)
        .collect();
    let elem_bias: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.017).cos() * 0.2)
        .collect();
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.019).sin() * 0.15)
        .collect();

    // CPU reference: ((a[r,c] - row_shift[r]) * col_scale[c] + elem_bias[r,c]) @ b
    let mut reference = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0f64;
            for kk in 0..k {
                let transformed =
                    (a_data[r * k + kk] - row_shift[r]) * col_scale[kk] + elem_bias[r * k + kk];
                sum += f64::from(transformed) * f64::from(b_data[kk * n + c]);
            }
            reference[r * n + c] = sum as f32;
        }
    }

    for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
        let mut plan = meganeura::compile::compile(&g);
        let row_buf = BufferRef(plan.buffers.len() as u32);
        plan.buffers.push(m * 4);
        plan.input_buffers.push(("row_shift".to_string(), row_buf));
        let col_buf = BufferRef(plan.buffers.len() as u32);
        plan.buffers.push(k * 4);
        plan.input_buffers.push(("col_scale".to_string(), col_buf));
        let elem_buf = BufferRef(plan.buffers.len() as u32);
        plan.buffers.push(m * k * 4);
        plan.input_buffers.push(("elem_bias".to_string(), elem_buf));

        plan.dispatches[0].matmul_prologue = Some(LoadSlot {
            inputs: vec![
                SlotInput {
                    buf: row_buf,
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: col_buf,
                    map: IndexMap::per_k_col(),
                },
                SlotInput {
                    buf: elem_buf,
                    map: IndexMap::per_element(),
                },
            ],
            dag: Some(PointwiseDAG {
                n_inputs: 4,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::LoadInput(2),
                    Pw::LoadInput(3),
                    Pw::Sub(0, 1),
                    Pw::Mul(4, 2),
                    Pw::Add(5, 3),
                ],
                output: 6,
            }),
            gather: None,
        });

        let opts = meganeura::SessionOptions {
            coop,
            ..Default::default()
        };
        let mut session =
            meganeura::Session::with_context_opts(plan, crate::support::gpu::gpu(), opts);
        session.set_input("a", &a_data);
        session.set_input("row_shift", &row_shift);
        session.set_input("col_scale", &col_scale);
        session.set_input("elem_bias", &elem_bias);
        session.set_parameter("b", &b_data);
        session.step();
        session.wait();
        let actual = session.read_output(m * n);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= tol,
            "DAG prologue matmul ({coop:?}) max_err={max_err} > {tol}"
        );
    }
}

#[test]
fn rms_norm_transpose_matmul_matches_scalar() {
    use meganeura::CoopPolicy;

    // Pattern 1a turns `MatMul(Transpose(rms_norm(x)), W)` into `MatMulAT(rms_norm(x), W)`.
    // `fuse_rmsnorm_prologues` must NOT attach plain-A (PerRow/PerKCol) factors to MatMulAT.
    let (r, c, n) = (256usize, 512usize, 256usize);
    let mut g = Graph::new();
    let x = g.input("x", &[r, c]);
    let nw = g.parameter("nw", &[c]);
    let w = g.parameter("w", &[r, n]);
    let normed = g.rms_norm(x, nw, 1e-5);
    let t = g.transpose(normed);
    let out = g.matmul(t, w);
    g.set_outputs(vec![out]);

    let x_data: Vec<f32> = (0..r * c)
        .map(|i| ((i as f32) * 0.013).sin() * 0.7)
        .collect();
    let nw_data: Vec<f32> = (0..c)
        .map(|i| 0.8 + ((i as f32) * 0.07).cos() * 0.3)
        .collect();
    let w_data: Vec<f32> = (0..r * n)
        .map(|i| ((i as f32) * 0.019).cos() * 0.1)
        .collect();

    let run = |coop: CoopPolicy| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.runtime.coop = coop;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input("x", &x_data);
        session.set_parameter("nw", &nw_data);
        session.set_parameter("w", &w_data);
        session.step();
        session.wait();
        session.read_output(c * n)
    };

    let reference = run(CoopPolicy::Disabled);
    let actual = run(CoopPolicy::AllowF16);
    let max_err = reference
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 2e-2,
        "rms_norm -> transpose -> matmul (AllowF16) diverged from scalar: max_err={max_err}"
    );
}

#[test]
fn long_k_embedding_matmul_preserves_split_k_accuracy() {
    use meganeura::CoopPolicy;
    use meganeura::compile::Kernel;

    // Fused Embedding -> MatMul at K = 49,152 must keep 48-way scalar split-K
    // so `+2^24 + 1 + ... - 2^24` preserves the exact 48,127 sum.
    let (vocab, seq, k, n) = (2usize, 64usize, 49_152usize, 576usize);
    let mut g = Graph::new();
    let ids = g.input_u32("ids", &[seq]);
    let table = g.parameter("table", &[vocab, k]);
    let w = g.parameter("w", &[k, n]);
    let emb = g.embedding(ids, table);
    let out = g.matmul(emb, w);
    g.set_outputs(vec![out]);

    let id_data = vec![0u32; seq];
    let mut table_data = vec![0.0f32; vocab * k];
    for r in 0..vocab {
        let row = &mut table_data[r * k..(r + 1) * k];
        row[0] = 16_777_216.0; // 2^24
        for v in &mut row[1024..k - 1] {
            *v = 1.0;
        }
        row[k - 1] = -16_777_216.0;
    }
    let w_data = vec![1.0f32; k * n];

    let mut cfg = crate::support::gpu::inference_config();
    cfg.options.fuse_dispatches = true;
    cfg.runtime.coop = CoopPolicy::Disabled;
    let mut session = meganeura::build(&g, cfg).0;
    assert!(
        session.plan().dispatches.iter().any(|d| {
            matches!(d.kernel, Kernel::SplitMatmul { splits: 48, .. })
                && d.matmul_prologue.is_some()
        }),
        "expected 48-way SplitMatmul carrying the fused Embedding prologue"
    );
    session.set_input_u32("ids", &id_data);
    session.set_parameter("table", &table_data);
    session.set_parameter("w", &w_data);
    session.step();
    session.wait();
    let out = session.read_output(seq * n);
    let expected = (k - 1 - 1024) as f32; // 48,127
    let max_err = out
        .iter()
        .map(|&v| (v - expected).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        max_err, 0.0,
        "long-K embedding+matmul lost precision: first={} expected={expected}",
        out[0]
    );
}

#[test]
fn egraph_commuted_transpose_and_measured_prologue_match_reference() {
    use meganeura::CoopPolicy;

    // 1. MatMul(Relu(Transpose(a)), b) commutes Transpose past Relu and folds into MatMulAT.
    {
        let (m, k, n) = (128usize, 64usize, 64usize);
        let mut g = Graph::new();
        let a = g.input("a", &[k, m]);
        let b = g.parameter("b", &[k, n]);
        let at = g.transpose(a);
        let r = g.relu(at);
        let out = g.matmul(r, b);
        g.set_outputs(vec![out]);

        let a_data: Vec<f32> = (0..k * m).map(|i| ((i as f32) * 0.037).sin()).collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.15)
            .collect();

        let run = |opt_mode: meganeura::OptimizeMode, fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.optimize.mode = opt_mode;
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("a", &a_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            let has_transpose = session
                .plan()
                .dispatches
                .iter()
                .any(|d| d.shader == meganeura::compile::ShaderEntry::Transpose);
            (session.read_output(m * n), has_transpose)
        };

        let (reference, _) = run(meganeura::OptimizeMode::Off, false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, has_transpose) = run(meganeura::OptimizeMode::EgglogOutlined, true, coop);
            assert!(
                !has_transpose,
                "expected e-graph to eliminate Transpose in MatMul(Relu(Transpose(a)), b)"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "commuted Transpose+Relu+MatMul ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }

    // 2. Silu(x) -> MatMul with fuse_pointwise_prologue = true lowers into 1 single
    //    dispatch with MatMulPrologue.dag on both scalar and cooperative paths.
    //    Shape 512×64×256 gives 128 workgroups (>= MIN_F16_COOP_WORKGROUPS) so
    //    cooperative F16 devices exercise the coop DAG prologue path too.
    {
        let (m, k, n) = (512usize, 64usize, 256usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w = g.parameter("w", &[k, n]);
        let s = g.silu(x);
        let y = g.matmul(s, w);
        g.set_outputs(vec![y]);

        let x_data: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.029).sin()).collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.15)
            .collect();

        let mut g_fused = g.deep_clone();
        g_fused.nodes_mut()[y as usize]
            .contraction_fusion
            .fuse_pointwise_prologue = true;

        let run = |graph: &Graph, fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(graph, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.step();
            session.wait();
            let used_coop = session.plan().dispatches.iter().any(|d| d.use_coop());
            (
                session.read_output(m * n),
                session.plan().dispatches.len(),
                used_coop,
            )
        };

        let caps = meganeura::runtime::auto_tune(&crate::support::gpu::gpu(), 0).coop_caps;
        let expect_coop = caps.f16_shape().is_some() || caps.f32_tile > 0;
        let (reference, _, _) = run(&g, false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, dispatches, used_coop) = run(&g_fused, true, coop);
            assert_eq!(
                dispatches, 1,
                "expected 1 fused Silu+MatMul prologue dispatch ({coop:?})"
            );
            if coop == CoopPolicy::AllowF16 && expect_coop {
                assert!(
                    used_coop,
                    "expected cooperative DAG prologue dispatch on coop-capable GPU"
                );
            }
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "fused Silu prologue ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }
}

#[test]
fn gemv_and_conv2d_grad_input_epilogues_match_unfused() {
    use meganeura::CoopPolicy;

    // 1. RmsNorm -> MatMulGemv -> BiasAdd -> SiLU -> CacheWrite fuses into 1 dispatch.
    {
        let (k, n, cache_rows) = (64usize, 128usize, 16usize);
        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let nw = g.parameter("nw", &[k]);
        let w = g.parameter("w", &[k, n]);
        let b = g.parameter("b", &[n]);
        let cache = g.parameter("cache", &[cache_rows, n]);
        let pos = g.input_u32("pos", &[1]);
        let normed = g.rms_norm(x, nw, 1e-5);
        let h = g.matmul(normed, w);
        let h = g.bias_add(h, b);
        let h = g.silu(h);
        let out = g.cache_write(h, cache, pos);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let nw_data: Vec<f32> = (0..k)
            .map(|i| 0.8 + 0.2 * ((i as f32) * 0.07).cos())
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.12)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.09).sin() * 0.2).collect();
        let cache_init = vec![0.0f32; cache_rows * n];
        let pos_data = [5u32];

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_input_u32("pos", &pos_data);
            session.set_parameter("nw", &nw_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.set_parameter("cache", &cache_init);
            session.step();
            session.wait();
            (
                session.read_output(cache_rows * n),
                session.plan().dispatches.len(),
            )
        };

        let (reference, _) = run(false);
        let (actual, dispatches) = run(true);
        assert_eq!(
            dispatches, 1,
            "expected 1 fused RmsNorm+GEMV+Bias+SiLU+CacheWrite dispatch"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "RmsNorm+GEMV+Bias+SiLU+CacheWrite max_err={max_err}"
        );
    }

    // 2. MatMulGemvBT (M=1, N=19 non-multiple-of-4) -> BiasAdd -> SiLU + residual Add.
    {
        let (k, n) = (64usize, 19usize);
        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let w = g.parameter("w", &[n, k]);
        let b = g.parameter("b", &[n]);
        let r = g.input("r", &[1, n]);
        let h = g.matmul_bt(x, w);
        let h = g.bias_add(h, b);
        let h = g.silu(h);
        let out = g.add(h, r);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.11).sin()).collect();
        let w_data: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.023).cos() * 0.15)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() * 0.25).collect();
        let r_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29).cos() * 0.3).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_input("r", &r_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            (session.read_output(n), session.plan().dispatches.len())
        };

        let (reference, _) = run(false);
        let (actual, dispatches) = run(true);
        assert_eq!(dispatches, 1, "expected 1 fused GEMV BT epilogue dispatch");
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err <= 1e-4, "GEMV BT epilogue max_err={max_err}");
    }

    // 2b. Multi-row BT GEMV (`bt_rows = 4`) with fused addend + ReLU epilogue:
    //     verifies the addend `src[col + R]` is evaluated before rebinding `col`
    //     for the epilogue (catching double row-offset bugs).
    {
        use meganeura::codegen::{GemvReduction, GemvShape};
        use meganeura::compile::{Kernel, ShaderEntry};

        let (k, n) = (64usize, 16usize);
        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let w = g.parameter("w", &[n, k]);
        let b = g.parameter("b", &[1, n]);
        let mm = g.matmul_bt(x, w);
        let added = g.add(mm, b);
        let out = g.relu(added);
        g.set_outputs(vec![out]);

        let opt = meganeura::optimize::optimize(&g);
        let mut plan = meganeura::compile::compile(&opt);
        assert_eq!(plan.dispatches.len(), 1);
        assert_eq!(plan.dispatches[0].shader, ShaderEntry::MatMulGemvBT);
        assert!(
            plan.dispatches[0]
                .matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.inputs.len() == 1)
        );
        // Force `bt_rows = 4`, tree reduction, 64 threads on the fused BT dispatch.
        let bt4 = GemvShape {
            threads: 64,
            reduction: GemvReduction::Tree,
            bt_rows: 4,
            column_groups: 1,
        };
        plan.dispatches[0].kernel = Kernel::Gemv {
            shape: bt4,
            integer_dot: false,
        };
        plan.dispatches[0].workgroups = [(n as u32).div_ceil(bt4.bt_rows), 1, 1];

        let mut session = meganeura::Session::with_context_opts(
            plan,
            crate::support::gpu::gpu(),
            meganeura::SessionOptions::default(),
        );
        let x_data = vec![0.0f32; k];
        let w_data = vec![0.0f32; n * k];
        let b_data: Vec<f32> = (1..=n).map(|i| i as f32).collect();
        session.set_input("x", &x_data);
        session.set_parameter("w", &w_data);
        session.set_parameter("b", &b_data);
        session.step();
        session.wait();
        let actual = session.read_output(n);
        assert_eq!(
            actual, b_data,
            "multi-row BT GEMV addend + ReLU epilogue corrupted addend indexing"
        );
    }

    // 2c. RmsNorm -> GEMV whose fused epilogue ALSO reads the normalized
    //     output (`mul(matmul(normed, w), normed)`): `fuse_rmsnorm_into_gemv`
    //     must NOT delete the RmsNorm dispatch while the epilogue still reads it.
    {
        let n = 64usize;
        let mut g = Graph::new();
        let x = g.input("x", &[1, n]);
        let nw = g.parameter("nw", &[n]);
        let w = g.parameter("w", &[n, n]);
        let normed = g.rms_norm(x, nw, 1e-5);
        let mm = g.matmul(normed, w);
        let out = g.mul(mm, normed);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() + 0.25).collect();
        let nw_data: Vec<f32> = (0..n)
            .map(|i| 0.8 + ((i as f32) * 0.07).cos() * 0.2)
            .collect();
        let w_data: Vec<f32> = (0..n * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.15)
            .collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("nw", &nw_data);
            session.set_parameter("w", &w_data);
            session.step();
            session.wait();
            session.read_output(n)
        };

        let reference = run(false);
        let actual = run(true);
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "GEMV epilogue reading RmsNorm output produced non-finite values"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "GEMV epilogue reading RmsNorm output diverged: max_err={max_err}"
        );
    }

    // 3. Backward Conv2d -> ReLU + residual -> Conv2d (1x1 stride 1 and 3x3 stride 2):
    //    verifies Conv2dGradInputGemm epilogue (ReluGrad + Add) on scalar and coop paths.
    for (k_size, stride, pad) in [(1u32, 1u32, 0u32), (3u32, 2u32, 1u32)] {
        let (batch, c, h, w) = (2u32, 64u32, 16u32, 16u32);
        let mut g = Graph::new();
        let x = g.input("x", &[(batch * c * h * w) as usize]);
        let w1 = g.parameter("w1", &[(c * c * 9) as usize]);
        let w2 = g.parameter("w2", &[(c * c * k_size * k_size) as usize]);
        let w3 = g.parameter("w3", &[(c * c) as usize]);
        let a = g.conv2d(x, w1, batch, c, h, w, c, 3, 3, 1, 1);
        let b = g.relu(a);
        let c1 = g.conv2d(b, w2, batch, c, h, w, c, k_size, k_size, stride, pad);
        let c2 = g.conv2d(b, w3, batch, c, h, w, c, 1, 1, stride, 0);
        let sum = g.add(c1, c2);
        let loss = g.mean_all(sum);
        g.set_outputs(vec![loss]);

        let x_data: Vec<f32> = (0..(batch * c * h * w) as usize)
            .map(|i| ((i as f32) * 0.013).sin() * 0.25)
            .collect();
        let w1_data: Vec<f32> = (0..(c * c * 9) as usize)
            .map(|i| ((i as f32) * 0.019).cos() * 0.05)
            .collect();
        let w2_data: Vec<f32> = (0..(c * c * k_size * k_size) as usize)
            .map(|i| ((i as f32) * 0.023).sin() * 0.05)
            .collect();
        let w3_data: Vec<f32> = (0..(c * c) as usize)
            .map(|i| ((i as f32) * 0.031).cos() * 0.08)
            .collect();

        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w1", &w1_data);
            session.set_parameter("w2", &w2_data);
            session.set_parameter("w3", &w3_data);
            session.step();
            session.wait();
            let mut grad_w1 = vec![0.0f32; w1_data.len()];
            session.read_param_grad("w1", &mut grad_w1);
            let fused_grad_in = session.plan().dispatches.iter().any(|d| {
                matches!(
                    d.shader,
                    meganeura::compile::ShaderEntry::Conv2dGradInputGemm
                        | meganeura::compile::ShaderEntry::Conv2dGradInputGemmSmall
                        | meganeura::compile::ShaderEntry::Conv2dGradInputGemm16
                        | meganeura::compile::ShaderEntry::Conv2dGradInputGemmCoopGen(..)
                ) && d.matmul_epilogue.is_some()
            });
            (grad_w1, fused_grad_in)
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, fused_grad_in) = run(true, coop);
            assert!(
                fused_grad_in,
                "expected Conv2dGradInputGemm epilogue fusion (k={k_size}, stride={stride}, {coop:?})"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "Conv2dGradInputGemm epilogue (k={k_size}, stride={stride}, {coop:?}) max_err={max_err} > {tol}"
            );
        }
    }
}

#[test]
fn paired_slice_and_winograd_input_prologues_match_unfused() {
    use meganeura::CoopPolicy;

    // 1. SwiGLUConcat -> MatMul (prefill M=64, scalar + coop) and GeGLUConcat -> MatMulGemv / MatMulGemvBT -> BiasAdd -> SiLU.
    {
        let (m, k, n) = (64usize, 64usize, 64usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, 2 * k]);
        let w = g.parameter("w", &[k, n]);
        let b = g.parameter("b", &[n]);
        let gated = g.swiglu_concat(x);
        let h = g.matmul(gated, w);
        let out = g.bias_add(h, b);
        g.set_outputs(vec![out]);
        // The gate would repeat over more than one column tile, so lowering
        // keeps it apart unless the graph asks for it.
        g.nodes_mut()[h as usize]
            .contraction_fusion
            .fuse_pointwise_prologue = true;

        let x_data: Vec<f32> = (0..m * 2 * k).map(|i| ((i as f32) * 0.017).sin()).collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.023).cos() * 0.15)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 0.2).collect();

        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            (session.read_output(m * n), session.plan().dispatches.len())
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-4), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, dispatches) = run(true, coop);
            assert_eq!(
                dispatches, 1,
                "expected 1 fused SwiGLUConcat+MatMul+Bias dispatch ({coop:?})"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "SwiGLUConcat+MatMul+Bias ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }

    // 2. GeGLUConcat -> MatMulGemv (forward) and SwiGLUConcat -> MatMulGemvBT (M=1, N=19) + epilogue.
    for bt in [false, true] {
        let (k, n) = (64usize, if bt { 19usize } else { 64usize });
        let mut g = Graph::new();
        let x = g.input("x", &[1, 2 * k]);
        let w_shape = if bt { [n, k] } else { [k, n] };
        let w = g.parameter("w", &w_shape);
        let b = g.parameter("b", &[n]);
        let gated = if bt {
            g.swiglu_concat(x)
        } else {
            g.geglu_concat(x)
        };
        let h = if bt {
            g.matmul_bt(gated, w)
        } else {
            g.matmul(gated, w)
        };
        let h = g.bias_add(h, b);
        let out = g.silu(h);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..2 * k).map(|i| ((i as f32) * 0.07).sin()).collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.15)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() * 0.2).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            (session.read_output(n), session.plan().dispatches.len())
        };

        let (reference, _) = run(false);
        let (actual, dispatches) = run(true);
        assert_eq!(dispatches, 1, "expected 1 fused PairedSlice+GEMV (bt={bt})");
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "PairedSlice+GEMV (bt={bt}) max_err={max_err}"
        );
    }

    // 3. Upsample2x -> AddPerChannel -> SiLU -> Conv2d(3x3, stride 1) via WinogradInputTransform prologue.
    {
        let (batch, c, in_h, in_w) = (2u32, 64u32, 8u32, 8u32);
        let (h, w) = (in_h * 2, in_w * 2);
        let mut g = Graph::new();
        let x = g.input("x", &[(batch * c * in_h * in_w) as usize]);
        let bias = g.parameter("bias", &[c as usize]);
        let kw = g.parameter("kw", &[(c * c * 9) as usize]);
        let up = g.upsample_2x(x, batch, c, in_h, in_w);
        let biased = g.add_per_channel(up, bias, c, h * w);
        let act = g.silu(biased);
        let out = g.conv2d(act, kw, batch, c, h, w, c, 3, 3, 1, 1);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..(batch * c * in_h * in_w) as usize)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let b_data: Vec<f32> = (0..c as usize)
            .map(|i| ((i as f32) * 0.09).cos() * 0.2)
            .collect();
        let kw_data: Vec<f32> = (0..(c * c * 9) as usize)
            .map(|i| ((i as f32) * 0.017).cos() * 0.04)
            .collect();

        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("bias", &b_data);
            session.set_parameter("kw", &kw_data);
            session.step();
            session.wait();
            let has_wino_pro = session.plan().dispatches.iter().any(|d| {
                d.shader == meganeura::compile::ShaderEntry::WinogradInputTransform
                    && d.matmul_prologue.is_some()
            });
            (
                session.read_output((batch * c * h * w) as usize),
                has_wino_pro,
            )
        };

        let (reference, _) = run(false, CoopPolicy::Disabled);
        for (coop, tol) in [(CoopPolicy::Disabled, 1e-3), (CoopPolicy::AllowF16, 2e-2)] {
            let (actual, has_wino_pro) = run(true, coop);
            assert!(
                has_wino_pro,
                "expected fused WinogradInputTransform prologue ({coop:?})"
            );
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "Upsample2x+Bias+SiLU+Winograd ({coop:?}) max_err={max_err} > {tol}"
            );
        }
    }
}

#[test]
fn pairwise_rope_epilogues_match_unfused() {
    use meganeura::CoopPolicy;

    // 1. Decode: RmsNorm -> K_gemv -> BiasAdd -> RoPEDynamic -> CacheWrite (4->1)
    //    and RmsNorm -> Q_gemv -> RoPEDynamic (3->1).
    {
        let (k, n, head_dim, cache_rows) = (64usize, 192usize, 64u32, 16usize);
        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let nw = g.parameter("nw", &[k]);
        let wk = g.parameter("wk", &[k, n]);
        let bk = g.parameter("bk", &[n]);
        let wq = g.parameter("wq", &[k, n]);
        let cache = g.parameter("cache", &[cache_rows, n]);
        let pos = g.input_u32("pos", &[1]);
        let normed = g.rms_norm(x, nw, 1e-5);
        let k_proj = g.matmul(normed, wk);
        let k_bias = g.bias_add(k_proj, bk);
        let k_rot = g.rope_dynamic_offset(k_bias, 10000.0, pos, head_dim);
        let k_written = g.cache_write(k_rot, cache, pos);
        let q_proj = g.matmul(normed, wq);
        let q_rot = g.rope_dynamic_offset(q_proj, 10000.0, pos, head_dim);
        g.set_outputs(vec![k_written, q_rot]);

        let x_data: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let nw_data: Vec<f32> = (0..k)
            .map(|i| 0.8 + 0.2 * ((i as f32) * 0.07).cos())
            .collect();
        let wk_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.12)
            .collect();
        let bk_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.09).sin() * 0.2).collect();
        let wq_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.021).sin() * 0.11)
            .collect();
        let cache_init = vec![0.0f32; cache_rows * n];
        let pos_data = [7u32];

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_input_u32("pos", &pos_data);
            session.set_parameter("nw", &nw_data);
            session.set_parameter("wk", &wk_data);
            session.set_parameter("bk", &bk_data);
            session.set_parameter("wq", &wq_data);
            session.set_parameter("cache", &cache_init);
            session.step();
            session.wait();
            let mut k_out = vec![0.0f32; cache_rows * n];
            let mut q_out = vec![0.0f32; n];
            session.read_output_by_index(0, &mut k_out);
            session.read_output_by_index(1, &mut q_out);
            (k_out, q_out, session.plan().dispatches.len())
        };

        let (ref_k, ref_q, _) = run(false);
        let (act_k, act_q, dispatches) = run(true);
        assert_eq!(
            dispatches, 2,
            "expected 2 fused GEMV+RmsNorm+RoPE(+CacheWrite) dispatches"
        );
        let err_k = ref_k
            .iter()
            .zip(&act_k)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_q = ref_q
            .iter()
            .zip(&act_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_k <= 1e-4, "GEMV K RoPE+CacheWrite err={err_k}");
        assert!(err_q <= 1e-4, "GEMV Q RoPE err={err_q}");
    }

    // 2. Prefill: MatMul(512x64x512) -> BiasAdd -> RoPE(head_dim=64) -> Permute(head split)
    //    across both scalar and cooperative paths (16x8 = 128 workgroups at 32x64
    //    so 16x16 / 8x16x16 cooperative devices keep prefill Q/K on Path::Cooperative).
    {
        let (s, k, h, hd) = (512usize, 64usize, 8usize, 64usize);
        let n = h * hd;
        let mut g = Graph::new();
        let x = g.input("x", &[s, k]);
        let w = g.parameter("w", &[k, n]);
        let b = g.parameter("b", &[n]);
        let y = g.matmul(x, w);
        let y = g.bias_add(y, b);
        let y = g.rope(y, 10000.0, hd as u32);
        let y = g.reshape(y, &[s, h, hd]);
        let out = g.permute(y, &[1, 0, 2]);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..s * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.3)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.12)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 0.2).collect();

        let run =
            |fuse: bool, coop: CoopPolicy, prefer: Option<meganeura::kernels::matmul::Path>| {
                let mut cfg = crate::support::gpu::inference_config();
                cfg.options.fuse_dispatches = fuse;
                cfg.runtime.coop = coop;
                cfg.options.knobs.prefer_matmul = prefer;
                let mut session = meganeura::build(&g, cfg).0;
                session.set_input("x", &x_data);
                session.set_parameter("w", &w_data);
                session.set_parameter("b", &b_data);
                session.step();
                session.wait();
                let used_coop = session.plan().dispatches.iter().any(|d| d.use_coop());
                (
                    session.read_output(s * n),
                    session.plan().dispatches.len(),
                    used_coop,
                )
            };

        let gpu = crate::support::gpu::gpu();
        let caps = meganeura::runtime::auto_tune(&gpu, 0).coop_caps;
        let expect_coop_64 = caps.f16_shape().is_some_and(|s| s[1] == 16) || caps.f32_tile >= 16;
        let has_narrow_coop = !expect_coop_64 && (caps.f16_tile > 0 || caps.f32_tile > 0);
        let (reference, _, _) = run(false, CoopPolicy::Disabled, None);

        // Scalar tiled path (WideTile) fuses MatMul+Bias+RoPE+Permute into 1 dispatch on every GPU.
        let (scalar_actual, scalar_dispatches, _) = run(
            true,
            CoopPolicy::Disabled,
            Some(meganeura::kernels::matmul::Path::WideTile),
        );
        assert_eq!(
            scalar_dispatches, 1,
            "expected 1 fused MatMul+Bias+RoPE+Permute dispatch on WideTile"
        );
        let scalar_err = reference
            .iter()
            .zip(&scalar_actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            scalar_err <= 1e-4,
            "MatMul+Bias+RoPE+Permute (WideTile) max_err={scalar_err} > 1e-4"
        );

        // Under AllowF16, 16-wide coop GPUs keep all 3 stages fused on 32x64 Cooperative;
        // 8-wide coop GPUs (32x32 tiles) peel off RoPE(64)+Permute to keep MatMul+Bias on Cooperative.
        let (coop_actual, coop_dispatches, used_coop) = run(true, CoopPolicy::AllowF16, None);
        if expect_coop_64 {
            assert_eq!(
                coop_dispatches, 1,
                "expected 1 fused MatMul+Bias+RoPE+Permute dispatch on 16-wide coop GPU"
            );
            assert!(
                used_coop,
                "expected 32x64 cooperative matmul for head_dim=64 RoPE on 16-wide coop GPU"
            );
        } else if has_narrow_coop {
            assert_eq!(
                coop_dispatches, 3,
                "expected narrow-tile coop GPU to peel RoPE(64)+Permute while keeping MatMul+Bias on Cooperative"
            );
            assert!(
                used_coop,
                "expected joint selection to preserve Cooperative on narrow-tile coop GPU"
            );
        }
        let coop_err = reference
            .iter()
            .zip(&coop_actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            coop_err <= 2e-2,
            "MatMul+Bias+RoPE+Permute (AllowF16) max_err={coop_err} > 2e-2"
        );
    }

    // 3. Gated decode projection + dynamic RoPE:
    //    `SwiGLUConcat(x[1,128]) -> MatMul(W[64,64]) -> rope_dynamic_offset(theta=10000, head_dim=64, pos=[1])`.
    //    `fuse_prologues` must leave the gate materialized when GEMV already owns PairwiseStage::RoPE
    //    rather than panicking at pipeline construction.
    {
        let (k, n, head_dim) = (64usize, 64usize, 64u32);
        let mut g = Graph::new();
        let x = g.input("x", &[1, 2 * k]);
        let w = g.parameter("w", &[k, n]);
        let pos = g.input_u32("pos", &[1]);
        let act = g.swiglu_concat(x);
        let proj = g.matmul(act, w);
        let out = g.rope_dynamic_offset(proj, 10000.0, pos, head_dim);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..2 * k).map(|i| ((i as f32) * 0.11).sin()).collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.15)
            .collect();
        let pos_data = [1u32];

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_input_u32("pos", &pos_data);
            session.step();
            session.wait();
            session.read_output(n)
        };

        let reference = run(false);
        let actual = run(true);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "SwiGLUConcat + GEMV + dynamic RoPE diverged from unfused: max_err={max_err}"
        );
    }
}

#[test]
fn reduction_split_norm_prologues_match_unfused() {
    use meganeura::CoopPolicy;
    use meganeura::codegen::{MatrixTypes, WorkgroupMatmulShape};
    use meganeura::compile::{Kernel, ShaderEntry};

    // 1. Multi-consumer RmsNorm -> [Q+RoPE, K+RoPE, V] in AllowF16.
    //    Use 512×256 so cooperative tiles exceed occupancy thresholds on every
    //    cooperative-matrix GPU (16×16, 8×16×16, and 8×8 F32), guaranteeing
    //    real RmsNormRsqrt + prologue fusion rather than unfused vs unfused.
    {
        let (s, d, hd) = (512usize, 256usize, 64usize);
        let mut g = Graph::new();
        let x = g.input("x", &[s, d]);
        let wn = g.parameter("wn", &[d]);
        let norm = g.rms_norm(x, wn, 1e-5);
        let wq = g.parameter("wq", &[d, d]);
        let wk = g.parameter("wk", &[d, d]);
        let wv = g.parameter("wv", &[d, d]);
        let q_mm = g.matmul(norm, wq);
        let q = g.rope(q_mm, 10000.0, hd as u32);
        let k_mm = g.matmul(norm, wk);
        let k = g.rope(k_mm, 10000.0, hd as u32);
        let v = g.matmul(norm, wv);
        g.set_outputs(vec![q, k, v]);

        let x_data: Vec<f32> = (0..s * d)
            .map(|i| ((i as f32) * 0.017).sin() * 0.6)
            .collect();
        let wn_data: Vec<f32> = (0..d)
            .map(|i| 0.8 + ((i as f32) * 0.05).cos() * 0.2)
            .collect();
        let wq_data: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.011).cos() * 0.08)
            .collect();
        let wk_data: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.013).sin() * 0.08)
            .collect();
        let wv_data: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.019).cos() * 0.08)
            .collect();

        let run = |fuse: bool, coop: CoopPolicy, wg_shape: Option<WorkgroupMatmulShape>| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            cfg.runtime.workgroup_matmul = wg_shape;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("wn", &wn_data);
            session.set_parameter("wq", &wq_data);
            session.set_parameter("wk", &wk_data);
            session.set_parameter("wv", &wv_data);
            session.step();
            session.wait();
            let mut outs = [
                vec![0.0f32; s * d],
                vec![0.0f32; s * d],
                vec![0.0f32; s * d],
            ];
            for (idx, out) in outs.iter_mut().enumerate() {
                session.read_output_by_index(idx, out);
            }
            let has_rsqrt = session
                .plan()
                .dispatches
                .iter()
                .any(|dp| dp.shader == ShaderEntry::RmsNormRsqrt);
            let fused_prologues: usize = session
                .plan()
                .dispatches
                .iter()
                .filter(|dp| dp.shader.is_matmul() && dp.matmul_prologue.is_some())
                .map(|dp| dp.horizontal_batch.max(1) as usize)
                .sum();
            let coop_matmuls: usize = session
                .plan()
                .dispatches
                .iter()
                .filter(|dp| dp.shader.is_matmul() && dp.use_coop())
                .map(|dp| dp.horizontal_batch.max(1) as usize)
                .sum();
            let wg_matmuls = session
                .plan()
                .dispatches
                .iter()
                .filter(|dp| matches!(dp.kernel, Kernel::CooperativeWorkgroup { .. }))
                .count();
            let caps = session.context().capabilities();
            (
                outs,
                has_rsqrt,
                fused_prologues,
                coop_matmuls,
                wg_matmuls,
                caps,
            )
        };

        let (ref_outs, ref_rsqrt, ref_pro, _, _, caps) = run(false, CoopPolicy::Disabled, None);
        assert!(
            !ref_rsqrt && ref_pro == 0,
            "reference must keep RmsNorm materialized without prologues"
        );
        let (act_outs, has_rsqrt, fused_prologues, coop_matmuls, _, _) =
            run(true, CoopPolicy::AllowF16, None);
        if coop_matmuls > 0 {
            assert!(
                has_rsqrt && fused_prologues == 3,
                "cooperative RmsNorm QKV must split into RmsNormRsqrt + 3 prologues \
                 (has_rsqrt={has_rsqrt}, fused_prologues={fused_prologues}, coop_matmuls={coop_matmuls})"
            );
        }
        for (idx, (r, a)) in ref_outs.iter().zip(&act_outs).enumerate() {
            let err = r
                .iter()
                .zip(a)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f32, f32::max);
            assert!(err <= 3e-2, "multi-consumer RmsNorm QKV[{idx}] err={err}");
        }

        // Also exercise opt-in `CooperativeWorkgroup` with fused RmsNorm prologue + RoPE
        // on GPUs whose subgroup cooperative matrix supports the shape (e.g. RTX 5070, B570).
        if caps.subgroup_size > 0 {
            let wg_shape = WorkgroupMatmulShape {
                rows: 64,
                columns: 64,
                k_stage: 32,
                threads: 4 * caps.subgroup_size,
                stage_operands: false,
                subgroup_rows: 2,
                prefetch: false,
            };
            if wg_shape.supports(&caps, MatrixTypes::F32_AS_F16, s as u32, d as u32, d as u32) {
                let (wg_outs, wg_rsqrt, wg_pro, _, wg_matmuls, _) =
                    run(true, CoopPolicy::AllowF16, Some(wg_shape));
                assert!(
                    wg_matmuls == 3 && wg_rsqrt && wg_pro == 3,
                    "CooperativeWorkgroup RmsNorm QKV+RoPE must fuse all 3 projections \
                     (wg_matmuls={wg_matmuls}, wg_rsqrt={wg_rsqrt}, wg_pro={wg_pro})"
                );
                for (idx, (r, a)) in ref_outs.iter().zip(&wg_outs).enumerate() {
                    let err = r
                        .iter()
                        .zip(a)
                        .map(|(u, v)| (u - v).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        err <= 3e-2,
                        "CooperativeWorkgroup RmsNorm QKV[{idx}] err={err}"
                    );
                }
            }
        }
    }

    // 2. Multi-consumer LayerNorm -> [Q+Bias, K+Bias, V+Bias] in AllowF16.
    {
        let (s, d) = (512usize, 256usize);
        let mut g = Graph::new();
        let x = g.input("x", &[s, d]);
        let wn = g.parameter("wn", &[d]);
        let bn = g.parameter("bn", &[d]);
        let norm = g.layer_norm(x, wn, bn, 1e-5);
        let wq = g.parameter("wq", &[d, d]);
        let bq = g.parameter("bq", &[d]);
        let wk = g.parameter("wk", &[d, d]);
        let bk = g.parameter("bk", &[d]);
        let wv = g.parameter("wv", &[d, d]);
        let bv = g.parameter("bv", &[d]);
        let q_mm = g.matmul(norm, wq);
        let q = g.bias_add(q_mm, bq);
        let k_mm = g.matmul(norm, wk);
        let k = g.bias_add(k_mm, bk);
        let v_mm = g.matmul(norm, wv);
        let v = g.bias_add(v_mm, bv);
        g.set_outputs(vec![q, k, v]);

        let x_data: Vec<f32> = (0..s * d)
            .map(|i| ((i as f32) * 0.023).sin() * 0.7 + 0.2)
            .collect();
        let wn_data: Vec<f32> = (0..d)
            .map(|i| 0.9 + ((i as f32) * 0.04).sin() * 0.2)
            .collect();
        let bn_data: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.06).cos() * 0.15).collect();
        let wq_data: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.011).sin() * 0.08)
            .collect();
        let wk_data: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.015).cos() * 0.08)
            .collect();
        let wv_data: Vec<f32> = (0..d * d)
            .map(|i| ((i as f32) * 0.021).sin() * 0.08)
            .collect();
        let bq_data: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.07).sin() * 0.1).collect();
        let bk_data: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.09).cos() * 0.1).collect();
        let bv_data: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.11).sin() * 0.1).collect();

        // The same graph with the prologue asked for on each projection.
        let mut asked = g.deep_clone();
        for product in [q_mm, k_mm, v_mm] {
            asked.nodes_mut()[product as usize]
                .contraction_fusion
                .fuse_pointwise_prologue = true;
        }

        let run = |g: &Graph, fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("wn", &wn_data);
            session.set_parameter("bn", &bn_data);
            session.set_parameter("wq", &wq_data);
            session.set_parameter("bq", &bq_data);
            session.set_parameter("wk", &wk_data);
            session.set_parameter("bk", &bk_data);
            session.set_parameter("wv", &wv_data);
            session.set_parameter("bv", &bv_data);
            session.step();
            session.wait();
            let mut outs = [
                vec![0.0f32; s * d],
                vec![0.0f32; s * d],
                vec![0.0f32; s * d],
            ];
            for (idx, out) in outs.iter_mut().enumerate() {
                session.read_output_by_index(idx, out);
            }
            let has_stats = session
                .plan()
                .dispatches
                .iter()
                .any(|dp| dp.shader == ShaderEntry::LayerNormStats);
            let fused_prologues = session
                .plan()
                .dispatches
                .iter()
                .filter(|dp| dp.shader.is_matmul() && dp.matmul_prologue.is_some())
                .count();
            // Projections that keep no prologue may pack into one dispatch;
            // count each slice.
            let fused_epilogues: usize = session
                .plan()
                .dispatches
                .iter()
                .filter(|dp| dp.shader.is_matmul() && dp.matmul_epilogue.is_some())
                .map(|dp| dp.horizontal_batch.max(1) as usize)
                .sum();
            let coop_matmuls = session
                .plan()
                .dispatches
                .iter()
                .filter(|dp| dp.shader.is_matmul() && dp.use_coop())
                .count();
            (
                outs,
                has_stats,
                fused_prologues,
                fused_epilogues,
                coop_matmuls,
            )
        };

        let (ref_outs, ref_stats, ref_pro, _, _) = run(&g, false, CoopPolicy::Disabled);
        assert!(
            !ref_stats && ref_pro == 0,
            "reference must keep LayerNorm materialized without prologues"
        );
        // A 256-column output spans several column tiles, and the
        // normalization would run once in each. By default it stays one pass
        // and only the biases fuse; asked for, it splits into statistics and
        // three prologues.
        for (label, graph, prologues) in [("default", &g, 0), ("asked", &asked, 3)] {
            let (act_outs, has_stats, fused_prologues, fused_epilogues, coop_matmuls) =
                run(graph, true, CoopPolicy::AllowF16);
            if coop_matmuls > 0 {
                assert!(
                    has_stats == (prologues > 0)
                        && fused_prologues == prologues
                        && fused_epilogues == 3,
                    "cooperative LayerNorm QKV+Bias ({label}): expected {prologues} prologues and 3 epilogues \
                     (has_stats={has_stats}, fused_prologues={fused_prologues}, fused_epilogues={fused_epilogues}, coop_matmuls={coop_matmuls})"
                );
            }
            for (idx, (r, a)) in ref_outs.iter().zip(&act_outs).enumerate() {
                let err = r
                    .iter()
                    .zip(a)
                    .map(|(u, v)| (u - v).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err <= 3e-2,
                    "multi-consumer LayerNorm QKV[{idx}] ({label}) err={err}"
                );
            }
        }
    }

    // 3. GroupNormSilu (chunks == 1 and chunks > 1) -> Winograd 3x3 Conv2d.
    for (hw, expected_shader) in [
        (8usize, ShaderEntry::GroupNormMeanRstd),
        (64usize, ShaderEntry::GroupNormCombineStats),
    ] {
        let c = 64usize;
        let mut g = Graph::new();
        let x = g.input("x", &[c * hw * hw]);
        let w = g.parameter("w", &[c]);
        let b = g.parameter("b", &[c]);
        let gn = g.group_norm(x, w, b, 1, c as u32, (hw * hw) as u32, 16, 1e-5);
        let act = g.silu(gn);
        let filt = g.parameter("filt", &[c * c * 9]);
        let conv = g.conv2d(
            act, filt, 1, c as u32, hw as u32, hw as u32, c as u32, 3, 3, 1, 1,
        );
        g.set_outputs(vec![conv]);

        let x_data: Vec<f32> = (0..c * hw * hw)
            .map(|i| ((i as f32) * 0.013).sin() * 0.6 + 0.1)
            .collect();
        let w_data: Vec<f32> = (0..c)
            .map(|i| 0.8 + ((i as f32) * 0.1).cos() * 0.2)
            .collect();
        let b_data: Vec<f32> = (0..c).map(|i| ((i as f32) * 0.13).sin() * 0.1).collect();
        let filt_data: Vec<f32> = (0..c * c * 9)
            .map(|i| ((i as f32) * 0.019).cos() * 0.08)
            .collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            // Debug mode disables late target-lowering `fuse_norm_prologues` so
            // the reference genuinely runs materialized GroupNorm + SiLU.
            cfg.runtime.debug = !fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.set_parameter("filt", &filt_data);
            session.step();
            session.wait();
            let out = session.read_output(c * hw * hw);
            let dispatches = &session.plan().dispatches;
            let has_stats = dispatches.iter().any(|d| d.shader == expected_shader);
            let has_fused_norm_prologue = dispatches.iter().any(|d| {
                matches!(
                    d.shader,
                    ShaderEntry::GroupNormMeanRstd | ShaderEntry::GroupNormCombineStats
                ) || (d.shader == ShaderEntry::WinogradInputTransform
                    && d.matmul_prologue.is_some())
            });
            let has_materialized_gn = dispatches.iter().any(|d| {
                matches!(
                    d.shader,
                    ShaderEntry::GroupNorm
                        | ShaderEntry::GroupNormSilu
                        | ShaderEntry::GroupNormApply
                )
            });
            (out, has_stats, has_fused_norm_prologue, has_materialized_gn)
        };

        let (reference, _, ref_fused_norm, ref_has_gn) = run(false);
        assert!(
            ref_has_gn && !ref_fused_norm,
            "reference for hw={hw} must run materialized GroupNorm without split-norm prologue"
        );
        let (actual, has_stats, act_fused_norm, _) = run(true);
        assert!(
            has_stats && act_fused_norm,
            "expected {expected_shader:?} + Winograd norm prologue for hw={hw} GroupNormSilu -> Winograd"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-3,
            "GroupNormSilu -> Winograd (hw={hw}) max_err={max_err}"
        );
    }
}

#[test]
fn split_k_scalar_matmul_with_prologue_matches_unfused() {
    use meganeura::CoopPolicy;
    use meganeura::compile::Kernel;

    let (m, k, n) = (50usize, 1536usize, 576usize);
    let mut g = Graph::new();
    let x = g.input("x", &[m, 2 * k]);
    let act = g.swiglu_concat(x);
    let w = g.parameter("w", &[k, n]);
    let y = g.matmul(act, w);
    g.set_outputs(vec![y]);
    // The gate would repeat over nine 64-wide column tiles, so lowering keeps
    // it apart unless the graph asks for it; ask, to cover the split producer.
    g.nodes_mut()[y as usize]
        .contraction_fusion
        .fuse_pointwise_prologue = true;

    let x_data: Vec<f32> = (0..m * 2 * k)
        .map(|i| ((i as f32) * 0.011).sin() * 0.35)
        .collect();
    let w_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.017).cos() * 0.05)
        .collect();

    let run = |fuse: bool| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse;
        cfg.runtime.coop = CoopPolicy::Disabled;
        cfg.options.knobs.prefer_matmul = Some(meganeura::kernels::matmul::Path::Compiled);
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input("x", &x_data);
        session.set_parameter("w", &w_data);
        session.step();
        session.wait();
        let has_split_pro = session.plan().dispatches.iter().any(|d| {
            matches!(d.kernel, Kernel::SplitMatmul { splits, .. } if splits >= 2)
                && d.matmul_prologue.is_some()
        });
        (session.read_output(m * n), has_split_pro)
    };

    let (reference, _) = run(false);
    let (actual, has_split_pro) = run(true);
    assert!(
        has_split_pro,
        "expected low-occupancy scalar SwiGLUConcat->MatMul to keep fused prologue across split-K"
    );
    let max_err = reference
        .iter()
        .zip(&actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 1e-4,
        "SplitMatmul with PairedSlice SwiGLU prologue max_err={max_err}"
    );
}

/// A product that has to split K keeps its partitions when RoPE is fused:
/// the rotation rides on the `SumRows` that adds the partials, with a bias
/// ahead of it.
#[test]
fn split_k_matmul_keeps_partitions_under_fused_rope() {
    use meganeura::CoopPolicy;
    use meganeura::compile::{Kernel, ShaderEntry};

    for (m, k, n) in [(8usize, 8192usize, 128usize), (24, 16_384, 192)] {
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w = g.parameter("w", &[k, n]);
        let b = g.parameter("b", &[n]);
        let y = g.matmul(x, w);
        let y = g.bias_add(y, b);
        let y = g.rope(y, 10000.0, 64);
        g.set_outputs(vec![y]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.35)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.05)
            .collect();
        let b_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.3).sin()).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            cfg.options.knobs.prefer_matmul = Some(meganeura::kernels::matmul::Path::Compiled);
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            let plan = session.plan();
            let split = plan
                .dispatches
                .iter()
                .any(|d| matches!(d.kernel, Kernel::SplitMatmul { splits, .. } if splits >= 2));
            let rotating_sum = plan.dispatches.iter().any(|d| {
                d.shader == ShaderEntry::SumRows
                    && d.matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.neighbour.is_some())
            });
            let dispatches = plan.dispatches.len();
            (session.read_output(m * n), split, rotating_sum, dispatches)
        };

        let (reference, reference_split, _, _) = run(false);
        let (actual, split, rotating_sum, dispatches) = run(true);
        assert!(reference_split, "{m}x{k}x{n}: the unfused product splits K");
        assert!(
            split,
            "{m}x{k}x{n}: the fused product keeps its K partitions"
        );
        assert!(
            rotating_sum && dispatches == 2,
            "{m}x{k}x{n}: bias and RoPE ride on the SumRows ({dispatches} dispatches)"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "{m}x{k}x{n}: split-K with RoPE on SumRows max_err={max_err}"
        );
    }
}

#[test]
fn non_coop_kernel_census_preserves_register_paths_and_matches_reference() {
    use meganeura::CoopPolicy;
    use meganeura::kernels::matmul::Path;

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

    let img_data: Vec<f32> = (0..32 * 16 * 16)
        .map(|i| ((i as f32) * 0.031).sin() * 0.5)
        .collect();
    let w3_data: Vec<f32> = (0..64 * 32 * 9)
        .map(|i| ((i as f32) * 0.019).cos() * 0.1)
        .collect();
    let b3_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.01 - 0.15).collect();
    let w1_data: Vec<f32> = (0..64 * 64)
        .map(|i| ((i as f32) * 0.023).sin() * 0.12)
        .collect();
    let b1_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.008 - 0.1).collect();
    let wmm_data: Vec<f32> = (0..64 * 64)
        .map(|i| ((i as f32) * 0.029).cos() * 0.15)
        .collect();
    let bmm_data: Vec<f32> = (0..64).map(|i| (i as f32) * 0.005 - 0.2).collect();

    use meganeura::compile::KernelFamily;

    let run = |fuse: bool, prefer_register: bool| {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = fuse;
        cfg.runtime.coop = CoopPolicy::Disabled;
        if prefer_register {
            cfg.options.knobs.prefer_matmul = Some(Path::Register);
        }
        let mut session = meganeura::build(&g, cfg).0;
        session
            .plan()
            .validate()
            .expect("built plan passes validator");
        let matrix_hardware = session
            .context()
            .capabilities()
            .cooperative_matrix
            .is_supported();
        let census = session.plan().kernel_census();
        let dispatch_count = session.plan().dispatches.len();
        let all_fused = session
            .plan()
            .dispatches
            .iter()
            .all(|d| d.matmul_epilogue.is_some());
        session.set_input("img", &img_data);
        session.set_parameter("w_conv3", &w3_data);
        session.set_parameter("b_conv3", &b3_data);
        session.set_parameter("w_conv1", &w1_data);
        session.set_parameter("b_conv1", &b1_data);
        session.set_parameter("w_mm", &wmm_data);
        session.set_parameter("b_mm", &bmm_data);
        session.step();
        session.wait();
        (
            session.read_output(64 * 64),
            census,
            dispatch_count,
            all_fused,
            matrix_hardware,
        )
    };

    let (reference, _, _, _, _) = run(false, false);
    // First test the default CoopPolicy::Disabled path without forcing any
    // preference: on non-coop GPUs this must select RegisterConv + 2x RegisterMatmul;
    // on matrix hardware it selects RegisterConv + 1x1 RegisterMatmul and keeps all
    // 3 contractions fused.
    let (default_actual, default_census, default_dispatches, default_all_fused, matrix_hardware) =
        run(true, false);
    assert_eq!(
        default_dispatches, 3,
        "expected all epilogues fused into 3 contractions, got {default_dispatches}: {default_census:?}"
    );
    assert!(
        default_all_fused,
        "expected every contraction dispatch to carry a fused epilogue"
    );
    assert_eq!(
        default_census
            .get(&KernelFamily::RegisterConv)
            .copied()
            .unwrap_or(0),
        1,
        "expected RegisterConv in default non-coop census, got {default_census:?}"
    );
    let expected_default_reg_mm = if matrix_hardware { 1 } else { 2 };
    assert_eq!(
        default_census
            .get(&KernelFamily::RegisterMatmul)
            .copied()
            .unwrap_or(0),
        expected_default_reg_mm,
        "expected {expected_default_reg_mm} RegisterMatmul in default non-coop census, got {default_census:?}"
    );
    let max_err = reference
        .iter()
        .zip(&default_actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 1e-4,
        "default non-coop fused workload max_err={max_err}"
    );

    if matrix_hardware {
        // Also verify numerical parity and census when dense matmul takes
        // RegisterMatmul on matrix-capable hardware.
        let (actual, census, dispatches, all_fused, _) = run(true, true);
        assert_eq!(dispatches, 3);
        assert!(all_fused);
        assert_eq!(
            census
                .get(&KernelFamily::RegisterConv)
                .copied()
                .unwrap_or(0),
            1
        );
        assert_eq!(
            census
                .get(&KernelFamily::RegisterMatmul)
                .copied()
                .unwrap_or(0),
            2
        );
        assert_eq!(
            census.get(&KernelFamily::Default).copied().unwrap_or(0)
                + census.get(&KernelFamily::SmallTile).copied().unwrap_or(0),
            0,
            "fused contractions fell back to scalar tiles: {census:?}"
        );
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "non-coop RegisterConv + RegisterMatmul fused workload max_err={max_err}"
        );
    }
}

#[test]
fn gemv_bt_rows_4_add_bias_epilogue_matches_unfused() {
    use meganeura::codegen::{GemvReduction, GemvShape};
    use meganeura::compile::{Kernel, ShaderEntry};

    // Regression for #410 Comment #1 / #405: MatMulGemvBTAdd with bt_rows = 4
    // and a BiasAdd epilogue (`bias = [1, 2, 3, 4, ...]`). Passing `(col, val)`
    // explicitly to `fn store_c` must never shadow `col` or double-index `src`.
    let (k, n) = (64usize, 128usize);
    let mut g = Graph::new();
    let x = g.input("x", &[1, k]);
    let w = g.parameter("w", &[n, k]);
    let res = g.input("res", &[1, n]);
    let bias = g.parameter("bias", &[n]);
    let mm = g.matmul_bt(x, w);
    let added = g.add(mm, res);
    let out = g.bias_add(added, bias);
    g.set_outputs(vec![out]);

    let x_data: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.13).sin() * 0.25).collect();
    let w_data: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.017).cos() * 0.1)
        .collect();
    let res_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let bias_data: Vec<f32> = (1..=n).map(|i| i as f32).collect();

    // Unfused reference.
    let reference = {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.fuse_dispatches = false;
        let mut session = meganeura::build(&g, cfg).0;
        session.set_input("x", &x_data);
        session.set_parameter("w", &w_data);
        session.set_input("res", &res_data);
        session.set_parameter("bias", &bias_data);
        session.step();
        session.wait();
        session.read_output(n)
    };

    // 1. Default optimized path: `MatMulBT -> Add -> BiasAdd` folds into one
    //    `MatMulGemvBT` with a 2-input `StoreSlot` epilogue (forced to bt_rows = 4).
    // 2. Explicit `Op::FusedMatMulBTAdd -> BiasAdd`: exercises `MatMulGemvBTAdd`
    //    with `bt_rows = 4` + bias epilogue directly.
    let mut g_explicit = Graph::new();
    let ex_x = g_explicit.input("x", &[1, k]);
    let ex_w = g_explicit.parameter("w", &[n, k]);
    let ex_res = g_explicit.input("res", &[1, n]);
    let ex_bias = g_explicit.parameter("bias", &[n]);
    let ex_mm = g_explicit.add_raw_node(
        meganeura::graph::Op::FusedMatMulBTAdd,
        vec![ex_x, ex_w, ex_res],
        meganeura::graph::TensorType::f32(vec![1, n]),
    );
    let ex_out = g_explicit.bias_add(ex_mm, ex_bias);
    g_explicit.set_outputs(vec![ex_out]);

    let bt4 = GemvShape {
        threads: 32,
        reduction: GemvReduction::Tree,
        bt_rows: 4,
        column_groups: 1,
    };
    for (label, target_shader, mut plan) in [
        (
            "MatMulGemvBT + Add/Bias StoreSlot",
            ShaderEntry::MatMulGemvBT,
            meganeura::compile::compile(&meganeura::optimize::optimize(&g)),
        ),
        (
            "MatMulGemvBTAdd + Bias StoreSlot",
            ShaderEntry::MatMulGemvBTAdd,
            meganeura::compile::compile(&g_explicit),
        ),
    ] {
        let mut forced = false;
        for d in &mut plan.dispatches {
            if d.shader == target_shader {
                d.kernel = Kernel::Gemv {
                    shape: bt4,
                    integer_dot: false,
                };
                d.workgroups = [(n as u32).div_ceil(4), 1, 1];
                assert!(
                    d.matmul_epilogue.is_some(),
                    "{label}: expected fused StoreSlot epilogue"
                );
                forced = true;
            }
        }
        assert!(forced, "{label}: expected {target_shader:?} dispatch");
        plan.validate().expect("bt_rows=4 plan is valid");

        let mut session = meganeura::Session::with_context(plan, crate::support::gpu::gpu());
        session.set_input("x", &x_data);
        session.set_parameter("w", &w_data);
        session.set_input("res", &res_data);
        session.set_parameter("bias", &bias_data);
        session.step();
        session.wait();
        let actual = session.read_output(n);

        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "{label} bt_rows=4 diverged: max_err={max_err}\nref={:?}\ngot={:?}",
            &reference[..8],
            &actual[..8]
        );
    }
}

#[test]
fn register_matmul_prologue_split_k_epilogue_and_joint_selection_match_unfused() {
    use meganeura::CoopPolicy;
    use meganeura::compile::{Kernel, ShaderEntry};
    use meganeura::kernels::matmul::Path;

    // 1. RegisterMatmul with BOTH Embedding load prologue AND Bias+ReLU+Transpose2D epilogue.
    {
        let (m, k, n, vocab) = (128usize, 64usize, 128usize, 64usize);
        let mut g = Graph::new();
        let idx = g.input_u32("idx", &[m]);
        let table = g.parameter("table", &[vocab, k]);
        let w = g.parameter("w", &[k, n]);
        let bias = g.parameter("bias", &[n]);
        let emb = g.embedding(idx, table);
        let mm = g.matmul(emb, w);
        let biased = g.bias_add(mm, bias);
        let act = g.relu(biased);
        let out = g.transpose(act);
        g.set_outputs(vec![out]);

        let idx_data: Vec<u32> = (0..m).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        let table_data: Vec<f32> = (0..vocab * k)
            .map(|i| ((i as f32) * 0.021).sin() * 0.4)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.15)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.005 - 0.1).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            cfg.options.knobs.prefer_matmul = Some(Path::Register);
            let mut session = meganeura::build(&g, cfg).0;
            if fuse {
                assert_eq!(session.plan().dispatches.len(), 1);
                let d = &session.plan().dispatches[0];
                assert!(matches!(d.kernel, Kernel::RegisterMatmul(_)));
                assert!(d.matmul_prologue.is_some());
                assert!(d.matmul_epilogue.is_some());
            }
            session.set_input_u32("idx", &idx_data);
            session.set_parameter("table", &table_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("bias", &bias_data);
            session.step();
            session.wait();
            session.read_output(m * n)
        };
        let reference = run(false);
        let actual = run(true);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "RegisterMatmul Embedding prologue + Bias+ReLU+Transpose2D epilogue max_err={max_err}"
        );
    }

    // 2. RegisterMatmul with RmsNorm load prologue + Bias epilogue.
    {
        let (m, k, n) = (128usize, 64usize, 128usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let nw = g.parameter("nw", &[k]);
        let w = g.parameter("w", &[k, n]);
        let bias = g.parameter("bias", &[n]);
        let norm = g.rms_norm(x, nw, 1e-5);
        let mm = g.matmul(norm, w);
        let out = g.bias_add(mm, bias);
        g.set_outputs(vec![out]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.7)
            .collect();
        let nw_data: Vec<f32> = (0..k).map(|i| 0.8 + (i as f32) * 0.005).collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.12)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.003 - 0.15).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            cfg.options.knobs.prefer_matmul = Some(Path::Register);
            let mut session = meganeura::build(&g, cfg).0;
            if fuse {
                assert_eq!(session.plan().dispatches.len(), 2);
                assert_eq!(
                    session.plan().dispatches[0].shader,
                    ShaderEntry::RmsNormRsqrt
                );
                let mm_d = &session.plan().dispatches[1];
                assert!(matches!(mm_d.kernel, Kernel::RegisterMatmul(_)));
                assert!(mm_d.matmul_prologue.is_some());
                assert!(mm_d.matmul_epilogue.is_some());
            }
            session.set_input("x", &x_data);
            session.set_parameter("nw", &nw_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("bias", &bias_data);
            session.step();
            session.wait();
            session.read_output(m * n)
        };
        let reference = run(false);
        let actual = run(true);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "RegisterMatmul RmsNorm prologue + Bias epilogue max_err={max_err}"
        );
    }

    // 3. Low-occupancy scalar split-K MatMul with Bias + ReLU + Transpose2D scatter on SumRows.
    {
        let (m, k, n) = (64usize, 1024usize, 64usize);
        let mut g = Graph::new();
        let a = g.input("a", &[m, k]);
        let b = g.parameter("b", &[k, n]);
        let bias = g.parameter("bias", &[n]);
        let mm = g.matmul(a, b);
        let biased = g.bias_add(mm, bias);
        let act = g.relu(biased);
        let out = g.transpose(act);
        g.set_outputs(vec![out]);

        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.2)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.011).cos() * 0.1)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.25).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            cfg.options.knobs.prefer_matmul = Some(Path::SmallTile);
            let mut session = meganeura::build(&g, cfg).0;
            if fuse {
                assert_eq!(session.plan().dispatches.len(), 2);
                assert!(matches!(
                    session.plan().dispatches[0].kernel,
                    Kernel::SplitMatmul { .. }
                ));
                assert_eq!(session.plan().dispatches[1].shader, ShaderEntry::SumRows);
                assert!(
                    session.plan().dispatches[1]
                        .matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.scatter.is_some())
                );
            }
            session.set_input("a", &a_data);
            session.set_parameter("b", &b_data);
            session.set_parameter("bias", &bias_data);
            session.step();
            session.wait();
            session.read_output(m * n)
        };
        let reference = run(false);
        let actual = run(true);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-3,
            "Split-K SumRows Bias+ReLU+Transpose2D scatter max_err={max_err}"
        );
    }

    // 4. Joint fusion + kernel selection: Bias + RoPE(head_dim=64) with preferred Path::Register
    //    peels off RoPE while keeping Bias fused on RegisterMatmul and matches unfused reference.
    {
        let (m, k, n) = (128usize, 64usize, 128usize);
        let mut g = Graph::new();
        let a = g.input("a", &[m, k]);
        let b = g.parameter("b", &[k, n]);
        let bias = g.parameter("bias", &[n]);
        let mm = g.matmul(a, b);
        let biased = g.bias_add(mm, bias);
        let out = g.rope(biased, 10000.0, 64);
        g.set_outputs(vec![out]);

        let a_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.023).sin() * 0.3)
            .collect();
        let b_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.15)
            .collect();
        let bias_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.004 - 0.1).collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            cfg.options.knobs.prefer_matmul = Some(Path::Register);
            let mut session = meganeura::build(&g, cfg).0;
            if fuse {
                assert_eq!(session.plan().dispatches.len(), 2);
                let mm_d = &session.plan().dispatches[0];
                assert!(matches!(mm_d.kernel, Kernel::RegisterMatmul(_)));
                assert!(
                    mm_d.matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.neighbour.is_none() && e.inputs.len() == 1)
                );
                assert_eq!(session.plan().dispatches[1].shader, ShaderEntry::RoPE);
            }
            session.set_input("a", &a_data);
            session.set_parameter("b", &b_data);
            session.set_parameter("bias", &bias_data);
            session.step();
            session.wait();
            session.read_output(m * n)
        };
        let reference = run(false);
        let actual = run(true);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "Joint selection peeling RoPE off RegisterMatmul max_err={max_err}"
        );
    }
}

#[test]
fn register_matmul_transposed_layouts_match_reference() {
    use meganeura::CoopPolicy;
    use meganeura::compile::{Kernel, ShaderEntry};
    use meganeura::kernels::matmul::Path;

    // 1. Pattern-1 transpose flips: matmul(transpose(a), b) -> MatMulAT and
    //    matmul(a, transpose(b)) -> MatMulBT, both with Bias + ReLU + Transpose2D
    //    epilogue, must retain Kernel::RegisterMatmul on non-coop/preferred targets.
    let (m, n, k) = (64usize, 64usize, 64usize);
    let a_data: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.017).sin() * 0.5)
        .collect();
    let b_data: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.023).cos() * 0.4)
        .collect();
    let bias_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.3).collect();

    for (label, transposed_a) in [("MatMulAT", true), ("MatMulBT", false)] {
        let mut g = Graph::new();
        let a_shape = if transposed_a { [k, m] } else { [m, k] };
        let b_shape = if transposed_a { [k, n] } else { [n, k] };
        let a = g.input("a", &a_shape);
        let b = g.parameter("b", &b_shape);
        let bias = g.parameter("bias", &[n]);
        let prod = if transposed_a {
            let at = g.transpose(a);
            g.matmul(at, b)
        } else {
            let bt = g.transpose(b);
            g.matmul(a, bt)
        };
        let biased = g.bias_add(prod, bias);
        let act = g.relu(biased);
        let out = g.transpose(act);
        g.set_outputs(vec![out]);

        let run = |prefer_register: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.runtime.coop = CoopPolicy::Disabled;
            cfg.options.fuse_dispatches = prefer_register;
            if prefer_register {
                cfg.options.knobs.prefer_matmul = Some(Path::Register);
            }
            let mut session = meganeura::build(&g, cfg).0;
            if prefer_register {
                assert_eq!(
                    session.plan().dispatches.len(),
                    1,
                    "{label}: expected 1 fused RegisterMatmul dispatch"
                );
                let d = &session.plan().dispatches[0];
                let expected_shader = if transposed_a {
                    ShaderEntry::MatMulAT
                } else {
                    ShaderEntry::MatMulBT
                };
                assert_eq!(d.shader, expected_shader);
                assert!(
                    matches!(d.kernel, Kernel::RegisterMatmul(_)),
                    "{label}: expected RegisterMatmul, got {:?}",
                    d.kernel
                );
                assert!(d.matmul_epilogue.is_some());
            }
            session.set_input("a", &a_data);
            session.set_parameter("b", &b_data);
            session.set_parameter("bias", &bias_data);
            session.step();
            session.wait();
            session.read_output(m * n)
        };

        let reference = run(false);
        let actual = run(true);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "RegisterMatmul {label} + Bias+ReLU+Transpose2D max_err={max_err}"
        );
    }

    // 2. MatMulBT with BOTH Embedding gather load prologue AND Bias+ReLU epilogue.
    {
        let vocab = 32usize;
        let mut g = Graph::new();
        let idx = g.input_u32("idx", &[m]);
        let table = g.parameter("table", &[vocab, k]);
        let emb = g.embedding(idx, table);
        let w = g.parameter("w", &[n, k]);
        let bias = g.parameter("bias", &[n]);
        let mm = g.matmul_bt(emb, w);
        let biased = g.bias_add(mm, bias);
        let out = g.relu(biased);
        g.set_outputs(vec![out]);

        let idx_data: Vec<u32> = (0..m).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        let table_data: Vec<f32> = (0..vocab * k)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let run = |prefer_register: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.runtime.coop = CoopPolicy::Disabled;
            cfg.options.fuse_dispatches = prefer_register;
            if prefer_register {
                cfg.options.knobs.prefer_matmul = Some(Path::Register);
            }
            let mut session = meganeura::build(&g, cfg).0;
            if prefer_register {
                assert_eq!(session.plan().dispatches.len(), 1);
                let d = &session.plan().dispatches[0];
                assert_eq!(d.shader, ShaderEntry::MatMulBT);
                assert!(matches!(d.kernel, Kernel::RegisterMatmul(_)));
                assert!(d.matmul_prologue.is_some() && d.matmul_epilogue.is_some());
            }
            session.set_input_u32("idx", &idx_data);
            session.set_parameter("table", &table_data);
            session.set_parameter("w", &b_data);
            session.set_parameter("bias", &bias_data);
            session.step();
            session.wait();
            session.read_output(m * n)
        };
        let reference = run(false);
        let actual = run(true);
        let max_err = reference
            .iter()
            .zip(&actual)
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-4,
            "RegisterMatmul MatMulBT Embedding prologue + Bias+ReLU max_err={max_err}"
        );
    }
}

#[test]
fn horizontal_packed_matmuls_preserve_prologues_and_per_slice_epilogues() {
    use meganeura::CoopPolicy;
    use meganeura::compile::ShaderEntry;

    // 1. Whisper-style [Q+Bias, K, V+Bias]: Q+Bias and V+Bias share the same
    //    StoreSlot<()> structure and pack horizontally into one 2-way dispatch
    //    (7 storage bindings <= 8) while K runs separately.
    {
        let (m, n, k) = (128usize, 128usize, 128usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let wq = g.parameter("wq", &[k, n]);
        let bq = g.parameter("bq", &[n]);
        let wk = g.parameter("wk", &[k, n]);
        let wv = g.parameter("wv", &[k, n]);
        let bv = g.parameter("bv", &[n]);
        let q_mm = g.matmul(x, wq);
        let q = g.bias_add(q_mm, bq);
        let kk = g.matmul(x, wk);
        let v_mm = g.matmul(x, wv);
        let v = g.bias_add(v_mm, bv);
        g.set_outputs(vec![q, kk, v]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let wq_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.011).cos() * 0.1)
            .collect();
        let wk_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.013).sin() * 0.1)
            .collect();
        let wv_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.1)
            .collect();
        let bq_data: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let bv_data: Vec<f32> = (0..n).map(|i| 0.3 - (i as f32) * 0.008).collect();

        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            cfg.runtime.serial_dispatch = !fuse;
            let mut session = meganeura::build(&g, cfg).0;
            let packed = session
                .plan()
                .dispatches
                .iter()
                .filter(|d| d.horizontal_batch == 2 && d.matmul_epilogue.is_some())
                .count();
            session.set_input("x", &x_data);
            session.set_parameter("wq", &wq_data);
            session.set_parameter("bq", &bq_data);
            session.set_parameter("wk", &wk_data);
            session.set_parameter("wv", &wv_data);
            session.set_parameter("bv", &bv_data);
            session.step();
            session.wait();
            let mut outs = [
                vec![0.0f32; m * n],
                vec![0.0f32; m * n],
                vec![0.0f32; m * n],
            ];
            for (idx, out) in outs.iter_mut().enumerate() {
                session.read_output_by_index(idx, out);
            }
            (outs, packed, session.plan().dispatches.len())
        };

        let (reference, _, _) = run(false, CoopPolicy::Disabled);
        for (label, coop, tol) in [
            ("scalar", CoopPolicy::Disabled, 1e-4),
            ("coop_allow_f16", CoopPolicy::AllowF16, 2e-2),
        ] {
            let (actual, packed, n_dispatches) = run(true, coop);
            // Non-coop devices may choose RegisterMatmul for plain matmuls; on
            // Default/SmallTile/Cooperative devices, Q+Bias and V+Bias pack to 2-way.
            if n_dispatches == 2 {
                assert_eq!(
                    packed, 1,
                    "{label}: expected 1 horizontal-2 bias-fused dispatch"
                );
            }
            for (idx, (r, a)) in reference.iter().zip(&actual).enumerate() {
                let err = r
                    .iter()
                    .zip(a)
                    .map(|(u, v)| (u - v).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err <= tol,
                    "Whisper-style horizontal QKV ({label})[{idx}] err={err}"
                );
            }
        }
    }

    // 2. 3-way horizontal [Q+ReLU, K+ReLU, V+ReLU] packs into 1 dispatch with
    //    fused ReLU epilogue (7 storage bindings <= 8).
    {
        let (m, n, k) = (128usize, 128usize, 128usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w0 = g.parameter("w0", &[k, n]);
        let w1 = g.parameter("w1", &[k, n]);
        let w2 = g.parameter("w2", &[k, n]);
        let m0 = g.matmul(x, w0);
        let y0 = g.relu(m0);
        let m1 = g.matmul(x, w1);
        let y1 = g.relu(m1);
        let m2 = g.matmul(x, w2);
        let y2 = g.relu(m2);
        g.set_outputs(vec![y0, y1, y2]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.021).sin() * 0.5)
            .collect();
        let w_data: [Vec<f32>; 3] = [
            (0..k * n)
                .map(|i| ((i as f32) * 0.011).cos() * 0.1)
                .collect(),
            (0..k * n)
                .map(|i| ((i as f32) * 0.015).sin() * 0.1)
                .collect(),
            (0..k * n)
                .map(|i| ((i as f32) * 0.019).cos() * 0.1)
                .collect(),
        ];
        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            cfg.runtime.serial_dispatch = !fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("w0", &w_data[0]);
            session.set_parameter("w1", &w_data[1]);
            session.set_parameter("w2", &w_data[2]);
            session.step();
            session.wait();
            let mut outs = [
                vec![0.0f32; m * n],
                vec![0.0f32; m * n],
                vec![0.0f32; m * n],
            ];
            for (idx, out) in outs.iter_mut().enumerate() {
                session.read_output_by_index(idx, out);
            }
            (outs, session.plan().dispatches.clone())
        };
        let (reference, _) = run(false, CoopPolicy::Disabled);
        let (actual, dispatches) = run(true, CoopPolicy::AllowF16);
        if dispatches.iter().all(|d| d.use_coop()) {
            assert_eq!(dispatches.len(), 1);
            assert_eq!(dispatches[0].horizontal_batch, 3);
            assert!(dispatches[0].matmul_epilogue.is_some());
        }
        for (idx, (r, a)) in reference.iter().zip(&actual).enumerate() {
            let err = r
                .iter()
                .zip(a)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f32, f32::max);
            assert!(err <= 2e-2, "3-way horizontal ReLU[{idx}] err={err}");
        }
    }

    // 3. 2-way horizontal RmsNorm -> [Q, K] shares the RmsNorm prologue in one
    //    cooperative dispatch (7 storage bindings <= 8).
    {
        let (m, n, k) = (256usize, 256usize, 256usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let wn = g.parameter("wn", &[k]);
        let norm = g.rms_norm(x, wn, 1e-5);
        let wq = g.parameter("wq", &[k, n]);
        let wk = g.parameter("wk", &[k, n]);
        let q = g.matmul(norm, wq);
        let kk = g.matmul(norm, wk);
        g.set_outputs(vec![q, kk]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.017).sin() * 0.6)
            .collect();
        let wn_data: Vec<f32> = (0..k)
            .map(|i| 0.8 + ((i as f32) * 0.04).cos() * 0.2)
            .collect();
        let wq_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.011).cos() * 0.08)
            .collect();
        let wk_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.013).sin() * 0.08)
            .collect();

        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            cfg.runtime.serial_dispatch = !fuse;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_parameter("wn", &wn_data);
            session.set_parameter("wq", &wq_data);
            session.set_parameter("wk", &wk_data);
            session.step();
            session.wait();
            let mut outs = [vec![0.0f32; m * n], vec![0.0f32; m * n]];
            for (idx, out) in outs.iter_mut().enumerate() {
                session.read_output_by_index(idx, out);
            }
            (outs, session.plan().dispatches.clone())
        };
        let (reference, _) = run(false, CoopPolicy::Disabled);
        let (actual, dispatches) = run(true, CoopPolicy::AllowF16);
        let has_rsqrt = dispatches
            .iter()
            .any(|d| d.shader == ShaderEntry::RmsNormRsqrt);
        if has_rsqrt && dispatches.iter().any(|d| d.use_coop()) {
            assert_eq!(
                dispatches.len(),
                2,
                "expected RmsNormRsqrt + 1 horizontal-2 cooperative matmul, got {} dispatches",
                dispatches.len()
            );
            assert_eq!(dispatches[1].horizontal_batch, 2);
            assert!(dispatches[1].matmul_prologue.is_some());
        }
        for (idx, (r, a)) in reference.iter().zip(&actual).enumerate() {
            let err = r
                .iter()
                .zip(a)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err <= 3e-2,
                "2-way horizontal RmsNorm prologue[{idx}] err={err}"
            );
        }
    }
}

#[test]
fn paired_store_swiglu_geglu_and_rope_grad_match_reference() {
    use meganeura::CoopPolicy;
    use meganeura::compile::ShaderEntry;
    use meganeura::graph::{Op, TensorType};
    use meganeura::kernels::matmul::Path;

    // 1. SwiGLUConcat & GeGLUConcat training backward: MatMulBT + PairedStore
    //    matches unfused execution across Scalar, Register, and Cooperative paths.
    for is_geglu in [false, true] {
        let (m, k, half_n) = (64usize, 64usize, 64usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w1 = g.parameter("w1", &[k, 2 * half_n]);
        let w2 = g.parameter("w2", &[half_n, k]);
        let gu = g.matmul(x, w1);
        let act = if is_geglu {
            g.geglu_concat(gu)
        } else {
            g.swiglu_concat(gu)
        };
        let out = g.matmul(act, w2);
        let sq = g.mul(out, out);
        let loss = g.mean_all(sq);
        g.set_outputs(vec![loss]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let w1_data: Vec<f32> = (0..k * 2 * half_n)
            .map(|i| ((i as f32) * 0.017).cos() * 0.12)
            .collect();
        let w2_data: Vec<f32> = (0..half_n * k)
            .map(|i| ((i as f32) * 0.023).sin() * 0.12)
            .collect();

        let run = |fuse: bool, coop: CoopPolicy, prefer: Option<Path>| {
            let mut cfg = crate::support::gpu::config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            cfg.options.knobs.prefer_matmul = prefer;
            let mut session = meganeura::build(&g, cfg).0;
            if fuse {
                let forbidden = if is_geglu {
                    ShaderEntry::GeGLUConcatGrad
                } else {
                    ShaderEntry::SwiGLUConcatGrad
                };
                assert!(
                    !session
                        .plan()
                        .dispatches
                        .iter()
                        .any(|d| d.shader == forbidden),
                    "expected {forbidden:?} fused into MatMulBT"
                );
                assert!(
                    session.plan().dispatches.iter().any(|d| {
                        d.shader == ShaderEntry::MatMulBT
                            && d.matmul_epilogue
                                .as_ref()
                                .is_some_and(|e| e.paired.is_some())
                    }),
                    "expected MatMulBT with PairedStore"
                );
            }
            session.set_input("x", &x_data);
            session.set_parameter("w1", &w1_data);
            session.set_parameter("w2", &w2_data);
            session.step();
            session.wait();
            let loss_val = session.read_loss();
            let mut gw1 = vec![0.0f32; k * 2 * half_n];
            let mut gw2 = vec![0.0f32; half_n * k];
            session.read_param_grad("w1", &mut gw1);
            session.read_param_grad("w2", &mut gw2);
            (loss_val, gw1, gw2)
        };

        let (ref_loss, ref_gw1, ref_gw2) = run(false, CoopPolicy::Disabled, Some(Path::WideTile));
        for (label, coop, prefer) in [
            ("scalar", CoopPolicy::Disabled, Some(Path::WideTile)),
            ("register", CoopPolicy::Disabled, Some(Path::Register)),
            ("coop", CoopPolicy::AllowF16, None),
        ] {
            let (loss_val, gw1, gw2) = run(true, coop, prefer);
            let loss_err = (ref_loss - loss_val).abs();
            let gw1_err = ref_gw1
                .iter()
                .zip(&gw1)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let gw2_err = ref_gw2
                .iter()
                .zip(&gw2)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = if matches!(coop, CoopPolicy::AllowF16) {
                5e-3
            } else {
                1e-4
            };
            assert!(
                loss_err <= tol && gw1_err <= tol && gw2_err <= tol,
                "is_geglu={is_geglu} {label}: loss_err={loss_err} gw1_err={gw1_err} gw2_err={gw2_err}"
            );
        }
    }

    // 2. MatMul -> RoPEGrad fuses into NeighbourStage::RoPE { inverse: true } and
    //    matches unfused RoPEGrad on both Scalar and Cooperative paths.
    {
        let (m, k, n) = (64usize, 64usize, 64usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w = g.parameter("w", &[k, n]);
        let h = g.matmul(x, w);
        let r = g.add_raw_node(
            Op::RoPEGrad {
                theta: 10000.0,
                pos_offset: 3,
                head_dim: 32,
            },
            vec![h],
            TensorType::f32(vec![m, n]),
        );
        g.set_outputs(vec![r]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.029).sin() * 0.6)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.15)
            .collect();

        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            if fuse {
                assert_eq!(session.plan().dispatches.len(), 1);
            }
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.step();
            session.wait();
            session.read_output(m * n)
        };

        let reference = run(false, CoopPolicy::Disabled);
        for (label, coop, tol) in [
            ("scalar", CoopPolicy::Disabled, 1e-4f32),
            ("coop", CoopPolicy::AllowF16, 5e-3f32),
        ] {
            let actual = run(true, coop);
            let max_err = reference
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "MatMul -> RoPEGrad ({label}) max_err={max_err} > {tol}"
            );
        }
    }
}

#[test]
fn unnamed_custom_index_map_and_typed_conv_epilogue_match_reference() {
    use meganeura::CoopPolicy;
    use meganeura::compile::{
        AffineTerm, BufferRef, Coord, IndexMap, Kernel, ShaderEntry, SlotInput, StoreSlot, Stride,
    };
    use meganeura::schedule::{PointwiseDAG, Pw};

    // 1. Custom unnamed affine IndexMap: `(Col / 2) % 8 * 2 + 1` (not produced
    //    by any named constructor) runs identically across Scalar, Register, and Cooperative paths.
    {
        let (m, k, n) = (64usize, 64usize, 64usize);
        let table_len = 16usize;
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.021).sin() * 0.4)
            .collect();
        let w_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.013).cos() * 0.15)
            .collect();
        let table_data: Vec<f32> = (0..table_len).map(|i| (i as f32) * 0.125 - 0.75).collect();

        // CPU reference: C[r, c] = (X @ W)[r, c] + table[((c / 2) % 8) * 2 + 1].
        let mut expected = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += x_data[r * k + kk] * w_data[kk * n + c];
                }
                let t_idx = ((c / 2) % 8) * 2 + 1;
                expected[r * n + c] = acc + table_data[t_idx];
            }
        }

        let custom_map = IndexMap::affine(
            vec![AffineTerm {
                coord: Coord::Col,
                div: 2,
                modulus: 8,
                stride: Stride::Const(2),
            }],
            1,
        );

        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w = g.parameter("w", &[k, n]);
        let y = g.matmul(x, w);
        g.set_outputs(vec![y]);

        for (label, mode) in [("scalar", 0), ("register", 1), ("coop", 2)] {
            let mut plan = meganeura::compile::compile(&g);
            let tbl_buf = BufferRef(plan.buffers.len() as u32);
            plan.buffers.push(table_len * 4);
            plan.logical_buffers.push(table_len * 4);
            plan.constant_buffers.push((tbl_buf, table_data.clone()));
            plan.dispatches[0].matmul_epilogue = Some(StoreSlot {
                dag: PointwiseDAG {
                    n_inputs: 2,
                    ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
                    output: 2,
                },
                inputs: vec![SlotInput {
                    buf: tbl_buf,
                    map: custom_map.clone(),
                }],
                neighbour: None,
                scatter: None,
                paired: None,
            });
            let gpu = crate::support::gpu::gpu();
            let opts = meganeura::SessionOptions {
                coop: if mode == 2 {
                    CoopPolicy::AllowF16
                } else {
                    CoopPolicy::Disabled
                },
                ..Default::default()
            };
            if mode == 1 {
                plan.knobs.prefer_matmul = Some(meganeura::kernels::matmul::Path::Register);
            } else if mode == 0 {
                plan.knobs.prefer_matmul = Some(meganeura::kernels::matmul::Path::Compiled);
            }
            let mut session = meganeura::Session::with_context_opts(plan, gpu, opts);
            session.set_input("x", &x_data);
            session.set_parameter("w", &w_data);
            session.step();
            session.wait();
            let actual = session.read_output(m * n);
            let tol = if mode == 2 { 5e-3 } else { 1e-4 };
            let max_err = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "custom unnamed IndexMap ({label}) max_err={max_err} > {tol}"
            );
        }
    }

    // 2. Subgroup-tiled CooperativeTyped convs (1x1 + 3x3 forward, strided 3x3
    //    phased grad-input) with Bias+Residual+ReLU epilogues match unfused reference.
    {
        let (batch, c, h, w) = (1usize, 64usize, 14usize, 14usize);
        let mut g = Graph::new();
        let x = g.input("x", &[batch * c * h * w]);
        let w1 = g.parameter("w1", &[c * c * 9]);
        let b1 = g.parameter("b1", &[c]);
        let c1 = g.conv2d(
            x,
            w1,
            batch as u32,
            c as u32,
            h as u32,
            w as u32,
            c as u32,
            3,
            3,
            2,
            1,
        );
        let c1b = g.add_per_channel(c1, b1, c as u32, 7 * 7);
        let c1a = g.relu(c1b);
        let w2 = g.parameter("w2", &[c * c]);
        let b2 = g.parameter("b2", &[c]);
        let c2 = g.conv2d(c1a, w2, batch as u32, c as u32, 7, 7, c as u32, 1, 1, 1, 0);
        let c2b = g.add_per_channel(c2, b2, c as u32, 7 * 7);
        let c2r = g.add(c2b, c1a);
        let sq = g.mul(c2r, c2r);
        let loss = g.mean_all(sq);
        g.set_outputs(vec![loss]);

        let x_data: Vec<f32> = (0..batch * c * h * w)
            .map(|i| ((i as f32) * 0.019).sin() * 0.4)
            .collect();
        let w1_data: Vec<f32> = (0..c * c * 9)
            .map(|i| ((i as f32) * 0.011).cos() * 0.05)
            .collect();
        let b1_data: Vec<f32> = (0..c).map(|i| (i as f32) * 0.005 - 0.1).collect();
        let w2_data: Vec<f32> = (0..c * c)
            .map(|i| ((i as f32) * 0.017).sin() * 0.05)
            .collect();
        let b2_data: Vec<f32> = (0..c).map(|i| (i as f32) * 0.004 + 0.05).collect();

        let run = |fuse: bool, typed_conv: bool| {
            let mut cfg = crate::support::gpu::config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = if typed_conv {
                CoopPolicy::AllowF16
            } else {
                CoopPolicy::Disabled
            };
            let mut session = meganeura::build(&g, cfg).0;
            if typed_conv {
                let has_fused_conv = session.plan().dispatches.iter().any(|d| {
                    (d.shader.is_conv2d_gemm()
                        || matches!(
                            d.shader,
                            ShaderEntry::Conv2dGemmCoopGen(..)
                                | ShaderEntry::Conv2dGradInputGemmCoopGen(..)
                        ))
                        && d.matmul_epilogue.is_some()
                });
                assert!(has_fused_conv, "expected fused conv epilogue");
            }
            session.set_input("x", &x_data);
            session.set_parameter("w1", &w1_data);
            session.set_parameter("b1", &b1_data);
            session.set_parameter("w2", &w2_data);
            session.set_parameter("b2", &b2_data);
            session.step();
            session.wait();
            let loss_v = session.read_loss();
            let mut gw1 = vec![0.0f32; c * c * 9];
            session.read_param_grad("w1", &mut gw1);
            (loss_v, gw1)
        };

        let (ref_loss, ref_gw1) = run(false, false);
        let (act_loss, act_gw1) = run(true, true);
        let loss_err = (ref_loss - act_loss).abs();
        let gw1_err = ref_gw1
            .iter()
            .zip(&act_gw1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            loss_err <= 5e-3 && gw1_err <= 5e-3,
            "typed conv epilogue parity failed: loss_err={loss_err} gw1_err={gw1_err}"
        );
        let _ = Kernel::Default;
    }
}

#[test]
fn hoisted_register_epilogues_and_mixed_horizontal_match_reference() {
    use meganeura::CoopPolicy;
    use meganeura::profiler::{CaptureOptions, capture_session_profile};

    // 1. Hoisted register conv epilogue (per-channel bias + residual + ReLU) on
    //    both aligned (64ch, 16x16) and unaligned (35ch, 7x7) shapes under non-coop.
    for (co, hw) in [(64usize, 16usize), (35usize, 7usize)] {
        let (batch, ci) = (2usize, 32usize);
        let mut g = Graph::new();
        let x = g.input("x", &[batch * ci * hw * hw]);
        let w = g.parameter("w", &[co * ci]);
        let b = g.parameter("b", &[co]);
        let res = g.input("res", &[batch * co * hw * hw]);
        let c = g.conv2d(
            x,
            w,
            batch as u32,
            ci as u32,
            hw as u32,
            hw as u32,
            co as u32,
            1,
            1,
            1,
            0,
        );
        let cb = g.add_per_channel(c, b, co as u32, (hw * hw) as u32);
        let cr = g.add(cb, res);
        let y = g.relu(cr);
        g.set_outputs(vec![y]);

        let x_data: Vec<f32> = (0..batch * ci * hw * hw)
            .map(|i| ((i as f32) * 0.017).sin() * 0.4)
            .collect();
        let w_data: Vec<f32> = (0..co * ci)
            .map(|i| ((i as f32) * 0.031).cos() * 0.2)
            .collect();
        let b_data: Vec<f32> = (0..co).map(|i| (i as f32) * 0.02 - 0.3).collect();
        let res_data: Vec<f32> = (0..batch * co * hw * hw)
            .map(|i| ((i as f32) * 0.013).sin() * 0.25)
            .collect();

        let run = |fuse: bool| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = CoopPolicy::Disabled;
            let mut session = meganeura::build(&g, cfg).0;
            session.set_input("x", &x_data);
            session.set_input("res", &res_data);
            session.set_parameter("w", &w_data);
            session.set_parameter("b", &b_data);
            session.step();
            session.wait();
            session.read_output(batch * co * hw * hw)
        };
        let expected = run(false);
        let actual = run(true);
        let max_err = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 2e-4,
            "hoisted register conv co={co} hw={hw} mismatch: max_err={max_err}"
        );
    }

    // 2. Mixed horizontal packing: GQA K=RoPE(X @ Wk) + V=(X @ Wv) packs into
    //    one horizontal-2 dispatch with `horizontal_epilogue_slices == 1` on both
    //    Scalar (CoopPolicy::Disabled) and Cooperative (CoopPolicy::AllowF16) paths.
    //    Use head_dim=16 so even 8x8 f16 cooperative tiles (16-col) keep RoPE fused;
    //    also verify head_dim=64 on Scalar (and 16x16 coop GPUs when available).
    {
        let (m, k, n) = (384usize, 128usize, 192usize);
        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let wk = g.parameter("wk", &[k, n]);
        let wv = g.parameter("wv", &[k, n]);
        let pk = g.matmul(x, wk);
        let k_rot = g.rope(pk, 10000.0, 16);
        let pv = g.matmul(x, wv);
        g.set_outputs(vec![k_rot, pv]);

        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.011).sin() * 0.3)
            .collect();
        let wk_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.019).cos() * 0.15)
            .collect();
        let wv_data: Vec<f32> = (0..k * n)
            .map(|i| ((i as f32) * 0.023).sin() * 0.15)
            .collect();

        let run = |fuse: bool, coop: CoopPolicy| {
            let mut cfg = crate::support::gpu::inference_config();
            cfg.options.fuse_dispatches = fuse;
            cfg.runtime.coop = coop;
            let mut session = meganeura::build(&g, cfg).0;
            if fuse {
                let packed = session
                    .plan()
                    .dispatches
                    .iter()
                    .find(|d| d.horizontal_batch == 2)
                    .unwrap_or_else(|| {
                        let summary: Vec<_> = session
                            .plan()
                            .dispatches
                            .iter()
                            .map(|d| {
                                (
                                    d.shader.clone(),
                                    d.kernel.clone(),
                                    d.workgroups,
                                    d.horizontal_batch,
                                    d.matmul_epilogue.is_some(),
                                )
                            })
                            .collect();
                        panic!("expected K(RoPE)+V(bare) to pack horizontally; plan={summary:?}")
                    });
                assert_eq!(
                    packed.horizontal_epilogue_slices,
                    1,
                    "plan={:?}",
                    session
                        .plan()
                        .dispatches
                        .iter()
                        .map(|d| (
                            &d.shader,
                            &d.kernel,
                            d.horizontal_batch,
                            d.horizontal_epilogue_slices,
                            d.matmul_epilogue.is_some()
                        ))
                        .collect::<Vec<_>>()
                );
            }
            session.set_input("x", &x_data);
            session.set_parameter("wk", &wk_data);
            session.set_parameter("wv", &wv_data);
            session.step();
            session.wait();
            let mut out_k = vec![0.0f32; m * n];
            let mut out_v = vec![0.0f32; m * n];
            session.read_output_by_index(0, &mut out_k);
            session.read_output_by_index(1, &mut out_v);
            (out_k, out_v)
        };

        let (ref_k, ref_v) = run(false, CoopPolicy::Disabled);
        for coop in [CoopPolicy::Disabled, CoopPolicy::AllowF16] {
            let (act_k, act_v) = run(true, coop);
            let k_err = ref_k
                .iter()
                .zip(&act_k)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let v_err = ref_v
                .iter()
                .zip(&act_v)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = if coop == CoopPolicy::Disabled {
                2e-4
            } else {
                2e-2
            };
            assert!(
                k_err <= tol && v_err <= tol,
                "mixed horizontal K(RoPE)+V(bare) coop={coop:?} mismatch: k_err={k_err} v_err={v_err}"
            );
        }
    }

    // 3. Steady-state profiling succeeds when parameter_invariant dispatches are
    //    skipped (e.g. 3x3 stride-1 Winograd weight transform, as in ResNet-50).
    //    Skip gracefully on adapters without GPU timestamps (e.g. macOS Metal CI).
    if let Ok(timed_gpu) = meganeura::init_gpu_context_with(meganeura::GpuOptions {
        timing: true,
        ..meganeura::GpuOptions::from_env()
    }) {
        let (batch, c, hw) = (1usize, 64usize, 28usize);
        let mut g = Graph::new();
        let x = g.input("x", &[batch * c * hw * hw]);
        let w = g.parameter("w", &[c * c * 9]);
        let y = g.conv2d(
            x,
            w,
            batch as u32,
            c as u32,
            hw as u32,
            hw as u32,
            c as u32,
            3,
            3,
            1,
            1,
        );
        g.set_outputs(vec![y]);

        let mut cfg = crate::support::gpu::inference_config();
        cfg.gpu = Some(std::sync::Arc::new(timed_gpu));
        cfg.runtime.gpu_timing = true;
        cfg.runtime.coop = CoopPolicy::Disabled;
        let mut session = meganeura::build(&g, cfg).0;
        assert!(
            session
                .plan()
                .dispatches
                .iter()
                .any(|d| d.parameter_invariant),
            "expected at least one parameter_invariant dispatch (Winograd weight transform)"
        );
        let x_data = vec![0.25f32; batch * c * hw * hw];
        let w_data = vec![0.05f32; c * c * 9];
        session.set_parameter("w", &w_data);
        session.set_input("x", &x_data);
        // Warm up so steady-state replays skip parameter_invariant dispatches.
        session.step();
        session.wait();

        let profile = capture_session_profile(
            &mut session,
            |s| s.set_input("x", &x_data),
            CaptureOptions {
                samples: 3,
                ..CaptureOptions::default()
            },
        )
        .expect("profiling should tolerate skipped parameter_invariant dispatches");
        assert_eq!(profile.dispatches.len(), session.plan().dispatches.len());
    }
}
