use meganeura::{Graph, SessionConfig};

fn graph(rows: usize) -> Graph {
    let mut graph = Graph::new();
    let input = graph.input("x", &[1, rows]);
    let weight = graph.parameter("weight", &[rows, rows]);
    let output = graph.matmul(input, weight);
    graph.set_outputs(vec![output]);
    graph
}

fn graph_with_bias(rows: usize) -> Graph {
    let mut graph = Graph::new();
    let input = graph.input("x", &[1, rows]);
    let weight = graph.parameter("weight", &[rows, rows]);
    let bias = graph.parameter("bias", &[1, rows]);
    let product = graph.matmul(input, weight);
    let output = graph.add(product, bias);
    graph.set_outputs(vec![output]);
    graph
}

#[test]
fn separately_compiled_sessions_can_share_parameter_lifetime() {
    for (source_shared, target_shared) in [(false, true), (true, false)] {
        let source_graph = graph(2);
        let mut config = crate::support::gpu::inference_config();
        config.runtime.no_device_local = source_shared;
        let mut source = meganeura::build(&source_graph, config).0;
        source.set_parameter("weight", &[2.0, 0.0, 0.0, 3.0]);

        let target_graph = graph(2);
        let mut config = crate::support::gpu::inference_config();
        config.runtime.no_device_local = target_shared;
        config.gpu = Some(source.context());
        let mut target = meganeura::build(&target_graph, config).0;
        target.share_parameter_from(&mut source, "weight").unwrap();
        drop(source);

        let mut weights = [0.0; 4];
        target.read_param("weight", &mut weights);
        assert_eq!(weights, [2.0, 0.0, 0.0, 3.0]);
        target.set_input("x", &[4.0, 5.0]);
        target.step();
        target.wait();
        assert_eq!(target.read_output(2), [8.0, 15.0]);
        target.set_parameter("weight", &[3.0, 0.0, 0.0, 4.0]);
        target.step();
        target.wait();
        assert_eq!(target.read_output(2), [12.0, 20.0]);
    }
}

#[test]
fn construction_shares_available_parameters_and_allocates_the_rest() {
    let mut source = meganeura::build(&graph(2), crate::support::gpu::inference_config()).0;
    source.set_parameter("weight", &[2.0, 0.0, 0.0, 3.0]);

    let mut config = crate::support::gpu::inference_config();
    config.share_parameters_from = Some(&mut source);
    let mut target = meganeura::build(&graph_with_bias(2), config).0;
    assert!(target.shares_parameter(&source, "weight"));
    drop(source);

    let mut values = [1.0; 4];
    target.read_param("weight", &mut values);
    assert_eq!(values, [2.0, 0.0, 0.0, 3.0]);
    let mut bias = [1.0; 2];
    target.read_param("bias", &mut bias);
    assert_eq!(bias, [0.0, 0.0]);
    target.set_input("x", &[4.0, 5.0]);
    target.step();
    target.wait();
    assert_eq!(target.read_output(2), [8.0, 15.0]);
}

/// Under the default placement a parameter is device-local and an upload
/// goes through the uploading session's own staging buffer into the one
/// shared buffer. Either of two live sessions can update it, and both
/// compute with the new value.
#[test]
fn either_live_session_updates_a_shared_parameter() {
    let config = crate::support::gpu::inference_config();
    // The default placement: nothing here asks for host-visible parameters.
    if std::env::var_os("MEGANEURA_DEVICE_PARAMETERS").is_none() {
        assert!(config.runtime.device_parameters.is_none());
    }
    let mut source = meganeura::build(&graph(2), config).0;
    source.set_parameter("weight", &[2.0, 0.0, 0.0, 3.0]);

    let mut config = crate::support::gpu::inference_config();
    config.share_parameters_from = Some(&mut source);
    let mut target = meganeura::build(&graph_with_bias(2), config).0;
    assert!(target.shares_parameter(&source, "weight"));

    let product = |session: &mut meganeura::Session| {
        session.set_input("x", &[4.0, 5.0]);
        session.step();
        session.wait();
        session.read_output(2)
    };
    assert_eq!(product(&mut target), [8.0, 15.0]);

    target.set_parameter("weight", &[3.0, 0.0, 0.0, 4.0]);
    assert_eq!(product(&mut source), [12.0, 20.0]);
    assert_eq!(product(&mut target), [12.0, 20.0]);

    source.set_parameter("weight", &[1.0, 0.0, 0.0, 2.0]);
    assert_eq!(product(&mut target), [4.0, 10.0]);
    assert_eq!(product(&mut source), [4.0, 10.0]);
    let mut weights = [0.0; 4];
    target.read_param("weight", &mut weights);
    assert_eq!(weights, [1.0, 0.0, 0.0, 2.0]);
}

/// `loss = Σ (x · a) · weight` over two parameters, so `weight` sits at an
/// offset in the training session's parameter arena.
fn training_graph() -> Graph {
    let mut graph = Graph::new();
    let input = graph.input("x", &[1, 2]);
    let a = graph.parameter("a", &[2, 2]);
    let weight = graph.parameter("weight", &[2, 2]);
    let hidden = graph.matmul(input, a);
    let output = graph.matmul(hidden, weight);
    let loss = graph.sum_all(output);
    graph.set_outputs(vec![loss]);
    graph
}

/// One SGD step of `training_graph` at `x = [1, 2]`, on the CPU.
fn sgd_step(a: [f32; 4], weight: [f32; 4], lr: f32) -> ([f32; 4], [f32; 4]) {
    let x = [1.0, 2.0];
    let hidden = [x[0] * a[0] + x[1] * a[2], x[0] * a[1] + x[1] * a[3]];
    // d loss / d hidden[j] = Σ_k weight[j][k]
    let dh = [weight[0] + weight[1], weight[2] + weight[3]];
    let grad_a = [x[0] * dh[0], x[0] * dh[1], x[1] * dh[0], x[1] * dh[1]];
    let grad_w = [hidden[0], hidden[0], hidden[1], hidden[1]];
    (
        std::array::from_fn(|i| a[i] - lr * grad_a[i]),
        std::array::from_fn(|i| weight[i] - lr * grad_w[i]),
    )
}

#[test]
fn training_sessions_share_parameters_in_either_direction() {
    let a = [1.0, -1.0, 0.5, 2.0];
    let weight = [2.0, 0.0, 0.0, 3.0];
    let (next_a, next_weight) = sgd_step(a, weight, 0.125);
    for training_is_source in [true, false] {
        let mut trainer = meganeura::build(&training_graph(), crate::support::gpu::config()).0;
        let mut config = crate::support::gpu::inference_config();
        config.gpu = Some(trainer.context());
        let mut reader = meganeura::build(&graph(2), config).0;
        trainer.set_parameter("a", &a);
        if training_is_source {
            trainer.set_parameter("weight", &weight);
            reader.share_parameter_from(&mut trainer, "weight").unwrap();
        } else {
            // The trainer's `weight` leaves its arena slot for the reader's
            // allocation; the optimizer must still update it, and `a`.
            reader.set_parameter("weight", &weight);
            trainer.share_parameter_from(&mut reader, "weight").unwrap();
        }
        trainer.set_input("x", &[1.0, 2.0]);
        trainer.set_learning_rate(0.125);
        trainer.step();
        trainer.wait();

        let mut values = [0.0; 4];
        trainer.read_param("a", &mut values);
        assert_eq!(values, next_a, "source={training_is_source}");
        trainer.read_param("weight", &mut values);
        assert_eq!(values, next_weight, "source={training_is_source}");
        reader.read_param("weight", &mut values);
        assert_eq!(values, next_weight, "source={training_is_source}");
        reader.set_input("x", &[1.0, 0.0]);
        reader.step();
        reader.wait();
        assert_eq!(reader.read_output(2), [next_weight[0], next_weight[1]]);
    }
}

#[test]
fn construction_preserves_a_donor_arena_offset() {
    let mut trainer = meganeura::build(&training_graph(), crate::support::gpu::config()).0;
    trainer.set_parameter("a", &[1.0, -1.0, 0.5, 2.0]);
    trainer.set_parameter("weight", &[2.0, 0.0, 0.0, 3.0]);

    let mut config = crate::support::gpu::inference_config();
    config.share_parameters_from = Some(&mut trainer);
    let mut reader = meganeura::build(&graph(2), config).0;
    drop(trainer);

    let mut values = [0.0; 4];
    reader.read_param("weight", &mut values);
    assert_eq!(values, [2.0, 0.0, 0.0, 3.0]);
    reader.set_input("x", &[4.0, 5.0]);
    reader.step();
    reader.wait();
    assert_eq!(reader.read_output(2), [8.0, 15.0]);
}

#[test]
fn construction_skips_a_parameter_stored_differently() {
    let mut source = meganeura::build(&graph(2), crate::support::gpu::inference_config()).0;
    source.set_parameter("weight", &[2.0, 0.0, 0.0, 3.0]);

    let mut config = crate::support::gpu::inference_config();
    config.share_parameters_from = Some(&mut source);
    let mut target = meganeura::build(&graph(3), config).0;
    assert!(!target.shares_parameter(&source, "weight"));
    let mut values = [1.0; 9];
    target.read_param("weight", &mut values);
    assert_eq!(values, [0.0; 9]);
    target.set_parameter("weight", &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    target.set_input("x", &[4.0, 5.0, 6.0]);
    target.step();
    target.wait();
    assert_eq!(target.read_output(3), [4.0, 5.0, 6.0]);
    // The source keeps its own values.
    let mut values = [0.0; 4];
    source.read_param("weight", &mut values);
    assert_eq!(values, [2.0, 0.0, 0.0, 3.0]);
}

/// A training session built on another session's parameter trains the
/// shared allocation, and its remaining parameters from its arena.
#[test]
fn construction_donates_into_a_training_arena() {
    let a = [1.0, -1.0, 0.5, 2.0];
    let weight = [2.0, 0.0, 0.0, 3.0];
    let (next_a, next_weight) = sgd_step(a, weight, 0.125);
    let mut reader = meganeura::build(&graph(2), crate::support::gpu::inference_config()).0;
    reader.set_parameter("weight", &weight);
    let config = SessionConfig {
        share_parameters_from: Some(&mut reader),
        ..Default::default()
    };
    let mut trainer = meganeura::build(&training_graph(), config).0;
    assert!(trainer.shares_parameter(&reader, "weight"));
    trainer.set_parameter("a", &a);
    trainer.set_input("x", &[1.0, 2.0]);
    trainer.set_learning_rate(0.125);
    trainer.step();
    trainer.wait();
    let mut values = [0.0; 4];
    trainer.read_param("a", &mut values);
    assert_eq!(values, next_a);
    trainer.read_param("weight", &mut values);
    assert_eq!(values, next_weight);
    reader.read_param("weight", &mut values);
    assert_eq!(values, next_weight);
}

/// With every parameter donated, the new session's parameter arena has no
/// tenants left and shrinks to a placeholder; training still updates the
/// donated allocations.
#[test]
fn construction_donates_a_whole_training_arena() {
    let a = [1.0, -1.0, 0.5, 2.0];
    let weight = [2.0, 0.0, 0.0, 3.0];
    let (next_a, next_weight) = sgd_step(a, weight, 0.125);
    let mut donor = meganeura::build(&training_graph(), crate::support::gpu::config()).0;
    donor.set_parameter("a", &a);
    donor.set_parameter("weight", &weight);
    let unshared = donor.memory_summary().allocated_buffer_bytes;
    let config = SessionConfig {
        share_parameters_from: Some(&mut donor),
        ..Default::default()
    };
    let mut trainer = meganeura::build(&training_graph(), config).0;
    assert!(trainer.memory_summary().allocated_buffer_bytes < unshared);
    trainer.set_input("x", &[1.0, 2.0]);
    trainer.set_learning_rate(0.125);
    trainer.step();
    trainer.wait();
    let mut values = [0.0; 4];
    for (name, expected) in [("a", next_a), ("weight", next_weight)] {
        assert!(trainer.shares_parameter(&donor, name));
        trainer.read_param(name, &mut values);
        assert_eq!(values, expected, "{name}");
        donor.read_param(name, &mut values);
        assert_eq!(values, expected, "{name}");
    }
}

/// Measured construction builds private candidates and so cannot honour a
/// donor. It used to accept one and return a session that shared nothing.
#[test]
fn measured_construction_refuses_a_donor() {
    let mut donor = meganeura::build(&graph(2), crate::support::gpu::inference_config()).0;
    let mut config = crate::support::gpu::inference_config();
    config.share_parameters_from = Some(&mut donor);
    let result = meganeura::train::build_measured(
        &graph(2),
        config,
        meganeura::train::BuildSearchOptions {
            max_programs: 1,
            ..Default::default()
        },
        |_, _| Ok(()),
        |_| Ok(()),
    );
    let error = result.err().expect("a donor must be refused");
    assert!(error.contains("share_parameters_from"), "{error}");
}

/// Build a small transformer-like block with two large read-only weights
/// (`w0`, `w1`), a small bias (`bias`), and mutable KV caches (`k_cache`,
/// `v_cache`) updated via `cache_write_prefix` + `cached_block_attention`.
fn spillover_graph() -> Graph {
    let mut g = Graph::new();
    let dim = 128usize;
    let x = g.input("x", &[1, dim]);
    let pos = g.input_u32("pos", &[1]);
    let valid = g.input_u32("valid", &[1]);
    let w0 = g.parameter("w0", &[dim, dim]);
    let w1 = g.parameter("w1", &[dim, dim]);
    let bias = g.parameter("bias", &[1, dim]);
    let k_cache = g.parameter("k_cache", &[16, dim]);
    let v_cache = g.parameter("v_cache", &[16, dim]);

    let h0 = g.matmul(x, w0);
    let h1 = g.add(h0, bias);
    let kw = g.cache_write_prefix(h1, k_cache, pos, valid);
    let vw = g.cache_write_prefix(h1, v_cache, pos, valid);
    let attn = g.cached_block_attention(h1, kw, vw, pos, valid, 4, 4, 32, 0);
    let out = g.matmul(attn, w1);
    g.set_outputs(vec![out, kw, vw]);
    g
}

#[test]
fn vram_spillover_pins_kv_cache_and_small_weights_while_spilling_large_weights() {
    let g = spillover_graph();
    let dim = 128usize;
    let x: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let w0: Vec<f32> = (0..dim * dim)
        .map(|i| (((i * 13) % 37) as f32 - 18.0) * 0.01)
        .collect();
    let w1: Vec<f32> = (0..dim * dim)
        .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.01)
        .collect();
    let bias: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.002).collect();

    let run = |s: &mut meganeura::Session| -> Vec<f32> {
        s.set_parameter("w0", &w0);
        s.set_parameter("w1", &w1);
        s.set_parameter("bias", &bias);
        s.set_parameter("k_cache", &vec![0.0; 16 * dim]);
        s.set_parameter("v_cache", &vec![0.0; 16 * dim]);
        let mut last = Vec::new();
        for step in 0..3u32 {
            s.set_input("x", &x);
            s.set_input_u32("pos", &[step]);
            s.set_input_u32("valid", &[1]);
            s.step();
            s.wait();
            last = s.read_output(dim);
        }
        last
    };

    // Baseline: all parameters in VRAM (skip placement assertions if env forces host-visible).
    let mut base_cfg = crate::support::gpu::inference_config();
    base_cfg.runtime.device_parameters = None;
    base_cfg.runtime.no_device_local = false;
    let mut base = meganeura::build(&g, base_cfg).0;
    let want = run(&mut base);
    assert_eq!(base.is_param_device_local("w0"), Some(true));
    assert_eq!(base.is_param_device_local("w1"), Some(true));
    assert_eq!(base.is_param_device_local("k_cache"), Some(true));
    assert_eq!(base.is_param_device_local("v_cache"), Some(true));

    // Tight limit: fits KV caches + activations + bias + w0 (~90 KiB), forces w1 (later layer) to spill.
    let mut partial_cfg = crate::support::gpu::inference_config();
    partial_cfg.runtime.device_parameters = None;
    partial_cfg.runtime.no_device_local = false;
    partial_cfg.runtime.spill_weights_to_host = true;
    partial_cfg.runtime.device_memory_limit_bytes = Some(100_000);
    let mut partial = meganeura::build(&g, partial_cfg).0;
    assert_eq!(partial.is_param_device_local("w1"), Some(false));
    assert_eq!(partial.is_param_device_local("w0"), Some(true));
    assert_eq!(partial.is_param_device_local("bias"), Some(true));
    assert_eq!(partial.is_param_device_local("k_cache"), Some(true));
    assert_eq!(partial.is_param_device_local("v_cache"), Some(true));
    assert!(partial.memory_summary().device_local_bytes <= 100_000);
    let got_partial = run(&mut partial);
    let max_diff = want
        .iter()
        .zip(&got_partial)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "partial spillover mismatch: {max_diff}");

    // Very tight limit: spills BOTH w0 and w1, but still pins KV caches in VRAM.
    let mut tight_cfg = crate::support::gpu::inference_config();
    tight_cfg.runtime.device_parameters = None;
    tight_cfg.runtime.no_device_local = false;
    tight_cfg.runtime.spill_weights_to_host = true;
    tight_cfg.runtime.device_memory_limit_bytes = Some(40_000);
    let mut tight = meganeura::build(&g, tight_cfg).0;
    assert_eq!(tight.is_param_device_local("w0"), Some(false));
    assert_eq!(tight.is_param_device_local("w1"), Some(false));
    assert_eq!(tight.is_param_device_local("k_cache"), Some(true));
    assert_eq!(tight.is_param_device_local("v_cache"), Some(true));
    let got_tight = run(&mut tight);
    let max_diff = want
        .iter()
        .zip(&got_tight)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "full spillover mismatch: {max_diff}");

    // Sharing parameters from a spilled donor preserves mixed VRAM + host placement.
    let mut shared_cfg = crate::support::gpu::inference_config();
    shared_cfg.share_parameters_from = Some(&mut partial);
    let mut consumer = meganeura::build(&g, shared_cfg).0;
    assert!(consumer.shares_parameter(&partial, "w1"));
    assert!(consumer.shares_parameter(&partial, "k_cache"));
    assert_eq!(consumer.is_param_device_local("w1"), Some(false));
    assert_eq!(consumer.is_param_device_local("k_cache"), Some(true));
    consumer.set_input("x", &x);
    consumer.set_input_u32("pos", &[2]);
    consumer.set_input_u32("valid", &[1]);
    consumer.step();
    consumer.wait();
    let got_shared = consumer.read_output(dim);
    let max_diff = want
        .iter()
        .zip(&got_shared)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "shared spillover mismatch: {max_diff}");
}
