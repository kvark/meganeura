//! Short-sequence cooperative forward/backward parity on GPUs with f16 tiles.
//!
//! SmolVLA uses Q=50 with both KV=16 (cross attention) and KV=50 (self
//! attention). These shapes must not inherit the scalar flash kernel's much
//! larger BQ heuristic when selecting the independent BKV=16 coop kernel.

use std::sync::Arc;

use meganeura::{
    Graph, Mode, SessionConfig, build,
    compile::ShaderEntry,
    kernels::attention_grad::{AttentionGrad, Operands, Part, Path},
    runtime::auto_tune,
};

const COOP_F16: Path = Path::Cooperative(Operands::F16);

fn grad(part: Part, path: Path) -> ShaderEntry {
    ShaderEntry::AttentionGrad(AttentionGrad::new(part, path))
}

fn run(
    gpu: Arc<blade_graphics::Context>,
    q_seq: usize,
    kv_seq: usize,
    window: u32,
    head_dim: u32,
    cooperative: bool,
) -> ([Vec<f32>; 3], [bool; 3]) {
    let (num_heads, num_kv_heads) = (3, 1);
    let mut graph = Graph::new();
    let q = graph.parameter("q", &[q_seq, num_heads as usize * head_dim as usize]);
    let k = graph.parameter("k", &[kv_seq, num_kv_heads as usize * head_dim as usize]);
    let v = graph.parameter("v", &[kv_seq, num_kv_heads as usize * head_dim as usize]);
    let attention = if window == 0 {
        graph.multi_head_attn(q, k, v, num_heads, num_kv_heads, head_dim, q_seq != kv_seq)
    } else {
        graph.sliding_window_attention(q, k, v, num_heads, num_kv_heads, head_dim, window)
    };
    let loss = graph.mean_all(attention);
    graph.set_outputs(vec![loss]);

    let mut config = SessionConfig {
        mode: Mode::Training,
        gpu: Some(gpu),
        ..crate::support::gpu::config()
    };
    config.options.flash_forward_coop = cooperative;
    config.options.flash_backward_coop = cooperative;
    let (mut session, _) = build(&graph, config);
    let uses_coop = [
        ShaderEntry::FlashAttentionCoop,
        grad(Part::Q, COOP_F16),
        grad(Part::KV, COOP_F16),
    ]
    .map(|shader| {
        session
            .plan()
            .dispatches
            .iter()
            .any(|dispatch| dispatch.shader == shader)
    });

    let q_data: Vec<f32> = (0..q_seq * num_heads as usize * head_dim as usize)
        .map(|i| ((i as f32 * 0.017) + 0.3).sin() * 0.1)
        .collect();
    let k_data: Vec<f32> = (0..kv_seq * num_kv_heads as usize * head_dim as usize)
        .map(|i| ((i as f32 * 0.019) + 0.7).sin() * 0.1)
        .collect();
    let v_data: Vec<f32> = (0..kv_seq * num_kv_heads as usize * head_dim as usize)
        .map(|i| ((i as f32 * 0.023) + 1.1).sin() * 0.1)
        .collect();
    session.set_parameter("q", &q_data);
    session.set_parameter("k", &k_data);
    session.set_parameter("v", &v_data);
    session.step();
    session.wait();

    let gradients = [
        ("q", q_data.len()),
        ("k", k_data.len()),
        ("v", v_data.len()),
    ]
    .map(|(name, len)| {
        let mut gradient = vec![0.0; len];
        session.read_param_grad(name, &mut gradient);
        gradient
    });
    (gradients, uses_coop)
}

#[test]
fn short_cross_self_and_window_attention_gradients_match_scalar() {
    let gpu = crate::support::gpu::gpu();
    // The forward kernel needs 16×16×16 f16 tiles. The gradients also run
    // on 8×16×16 tiles, the shape Intel's Xe2 devices have.
    let caps = auto_tune(&gpu, 0).coop_caps;
    let forward = caps.supports_16x16_f16();
    let backward = forward || caps.f16_attention_rows != 0;

    // Minimum workgroup storage of the forward kernel at each width. The
    // window case covers equal query and key lengths. Wide heads must
    // exercise scalar fallback even on cooperative hardware.
    for (label, q_seq, kv_seq, window, head_dim, forward_storage) in [
        ("cross", 50, 16, 0, 64, 9_216),
        ("window", 50, 50, 17, 64, 9_216),
        ("wide backward", 33, 33, 0, 256, 33_792),
        ("wide forward", 17, 17, 0, 512, 66_560),
    ] {
        let (scalar, scalar_used_coop) = run(gpu.clone(), q_seq, kv_seq, window, head_dim, false);
        let (cooperative, coop_used_coop) = run(gpu.clone(), q_seq, kv_seq, window, head_dim, true);
        assert_eq!(scalar_used_coop, [false; 3]);
        // The gradients' storage follows their shaders' workgroup arrays,
        // which the scaled-F16 kernels grew to 324 bytes per head dimension.
        // Ask the engine, as the compiler does.
        let storage = [
            forward_storage,
            AttentionGrad::new(Part::Q, COOP_F16).shared_bytes(head_dim),
            AttentionGrad::new(Part::KV, COOP_F16).shared_bytes(head_dim),
        ];
        let limit = u64::from(gpu.capabilities().max_compute_shared_memory_size);
        let fits = storage.map(|bytes| bytes <= limit);
        let expected = [forward && fits[0], backward && fits[1], backward && fits[2]];
        assert_eq!(coop_used_coop, expected, "{label}");
        for (i, name) in ["dQ", "dK", "dV"].into_iter().enumerate() {
            crate::support::data::assert_close(
                &format!("{label} {name}: cooperative against scalar"),
                &cooperative[i],
                &scalar[i],
                0.02,
            );
        }
    }
}
