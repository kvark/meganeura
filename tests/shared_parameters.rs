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

    // Sharing parameters from a spilled donor preserves mixed VRAM + host placement,
    // and reserving headroom on the donor keeps donor + consumer within one cap.
    let mut reserved_cfg = crate::support::gpu::inference_config();
    reserved_cfg.runtime.device_parameters = None;
    reserved_cfg.runtime.no_device_local = false;
    reserved_cfg.runtime.spill_weights_to_host = true;
    reserved_cfg.runtime.device_memory_limit_bytes = Some(110_000);
    reserved_cfg.runtime.device_memory_reserve_bytes = 20_000;
    let mut reserved = meganeura::build(&g, reserved_cfg).0;
    let reserved_device = reserved.memory_summary().device_local_bytes as u64;
    let mut shared_cfg = crate::support::gpu::inference_config();
    shared_cfg.share_parameters_from = Some(&mut reserved);
    shared_cfg.runtime.spill_weights_to_host = true;
    shared_cfg.runtime.device_memory_limit_bytes = Some(110_000u64.saturating_sub(reserved_device));
    let mut consumer = meganeura::build(&g, shared_cfg).0;
    assert!(consumer.shares_parameter(&reserved, "w1"));
    assert!(consumer.shares_parameter(&reserved, "k_cache"));
    assert_eq!(consumer.is_param_device_local("w1"), Some(false));
    assert_eq!(consumer.is_param_device_local("k_cache"), Some(true));
    let _ = run(&mut reserved);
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

#[test]
#[should_panic(expected = "explicit device memory limit")]
fn vram_spillover_refuses_impossible_explicit_cap() {
    let g = spillover_graph();
    let mut cfg = crate::support::gpu::inference_config();
    cfg.runtime.device_parameters = None;
    cfg.runtime.no_device_local = false;
    cfg.runtime.spill_weights_to_host = true;
    cfg.runtime.device_memory_limit_bytes = Some(1);
    let _ = meganeura::build(&g, cfg);
}

#[test]
fn vram_spillover_spills_gather_and_moe_tables_before_dense_weights() {
    // Three equal-sized 64 KiB read-only weights across the three spill tiers:
    // tier 0: gather-only Embedding table
    // tier 1: sparse IndexedMatMul (MoE expert) table
    // tier 2: dense full-read MatMul weight
    let (h, e, k_act, f_exp) = (64usize, 4usize, 2usize, 64usize);
    let mut g = Graph::new();
    let tok = g.input_u32("tok", &[1]);
    let ids = g.input_u32("ids", &[1, k_act]);
    let emb = g.parameter("emb", &[256, h]); // 64 KiB, tier 0
    let moe = g.parameter("moe", &[e * f_exp, h]); // 64 KiB, tier 1
    let dense = g.parameter("dense", &[h, 256]); // 64 KiB, tier 2
    let x = g.embedding(tok, emb);
    let d = g.matmul(x, dense);
    let m = g.indexed_matmul(x, moe, ids, e as u32, false);
    g.set_outputs(vec![d, m]);

    // Budget fits ~2 weights (~150 KiB): only tier 0 (`emb`) should spill.
    let mut cfg1 = crate::support::gpu::inference_config();
    cfg1.runtime.device_parameters = None;
    cfg1.runtime.no_device_local = false;
    cfg1.runtime.spill_weights_to_host = true;
    cfg1.runtime.device_memory_limit_bytes = Some(160_000);
    let s1 = meganeura::build(&g, cfg1).0;
    assert_eq!(s1.is_param_device_local("emb"), Some(false));
    assert_eq!(s1.is_param_device_local("moe"), Some(true));
    assert_eq!(s1.is_param_device_local("dense"), Some(true));

    // Tighter budget fits ~1 weight (~100 KiB): tier 0 (`emb`) and tier 1 (`moe`)
    // spill while tier 2 (`dense`) stays resident in VRAM.
    let mut cfg2 = crate::support::gpu::inference_config();
    cfg2.runtime.device_parameters = None;
    cfg2.runtime.no_device_local = false;
    cfg2.runtime.spill_weights_to_host = true;
    cfg2.runtime.device_memory_limit_bytes = Some(100_000);
    let s2 = meganeura::build(&g, cfg2).0;
    assert_eq!(s2.is_param_device_local("emb"), Some(false));
    assert_eq!(s2.is_param_device_local("moe"), Some(false));
    assert_eq!(s2.is_param_device_local("dense"), Some(true));
}

#[test]
fn vram_spillover_actually_frees_device_local_heap_on_discrete_gpu() {
    // Warm up driver pools with a small session first, then allocate two
    // 64 MiB spilled tables and verify actual device-local heap usage stays
    // far below the spilled size on discrete GPUs.
    let (rows, cols) = (16384usize, 1024usize);
    let table_bytes = rows * cols * 4;
    let mut g = Graph::new();
    let idx = g.input_u32("idx", &[1]);
    let w = g.parameter("w", &[rows, cols]);
    let y = g.embedding(idx, w);
    g.set_outputs(vec![y]);

    let gpu = crate::support::gpu::gpu();
    let make_spilled = || {
        let mut cfg = crate::support::gpu::inference_config();
        cfg.runtime.device_parameters = None;
        cfg.runtime.no_device_local = false;
        cfg.runtime.spill_weights_to_host = true;
        cfg.runtime.device_memory_limit_bytes = Some(1024 * 1024);
        meganeura::build(&g, cfg).0
    };

    let mut s1 = make_spilled();
    let after_first = gpu.memory_stats();
    let mut s2 = make_spilled();
    let after_second = gpu.memory_stats();

    let mut data = vec![0.0f32; rows * cols];
    for c in 0..cols {
        data[42 * cols + c] = (c as f32) * 0.25 + 1.0;
    }
    for s in [&mut s1, &mut s2] {
        assert_eq!(s.is_param_device_local("w"), Some(false));
        assert_eq!(s.memory_summary().device_local_bytes, 0);
        s.set_parameter("w", &data);
        s.set_input_u32("idx", &[42]);
        s.step();
        s.wait();
        let out = s.read_output(cols);
        for (c, &v) in out.iter().enumerate() {
            assert_eq!(v, (c as f32) * 0.25 + 1.0, "col {c}");
        }
    }

    if after_first.budget > 0 && !gpu.device_information().is_software_emulated {
        // Check whether this GPU exposes a separate host heap for `Memory::Upload`
        // (discrete GPUs do; unified-memory GPUs like Apple Silicon share one heap).
        const PROBE_BYTES: u64 = 32 * 1024 * 1024;
        let probe_before = gpu.memory_stats().usage;
        let probe = gpu.create_buffer(blade_graphics::BufferDesc {
            name: "test_upload_heap_probe",
            size: PROBE_BYTES,
            memory: blade_graphics::Memory::Upload,
        });
        let probe_after = gpu.memory_stats().usage;
        gpu.destroy_buffer(probe);
        let discrete_host_heap = probe_after.saturating_sub(probe_before) < PROBE_BYTES / 2;

        if discrete_host_heap {
            let delta = after_second.usage.saturating_sub(after_first.usage);
            assert!(
                delta < (table_bytes / 2) as u64,
                "second spilled 64 MiB table still consumed {} MiB of device-local heap",
                delta / (1024 * 1024)
            );
        }
    }
}
