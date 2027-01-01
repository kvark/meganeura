//! Elementwise, contraction, reduction, loss, gather and layout ops on the
//! GPU against the reference, over shapes that reach each lowering.

use meganeura::graph::{Op, TensorType};
use meganeura::reference::{Feeds, Rng, gpu};
use meganeura::{Graph, NodeId};

#[test]
fn bf16_storage_reference_and_master_gradient() {
    // Portable oracle coverage; native GPU coverage is in bf16_storage.rs.
    let mut graph = Graph::new();
    let values = [0.0, -0.0, 1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0];
    let weight = graph.parameter("weight", &[values.len()]);
    let narrow = graph.to_bf16(weight);
    let wide = graph.from_bf16(narrow);
    let loss = graph.sum_all(wide);
    graph.set_outputs(vec![loss, wide]);
    let backward = meganeura::autodiff::differentiate(&graph);
    let mut feeds = Feeds::new();
    feeds.set("weight", &values);
    let tensors = meganeura::reference::evaluate(&backward, &feeds).unwrap();
    assert_eq!(
        tensors[wide as usize].data,
        [0.0, -0.0, 1.0, 1.0 + 2.0 / 128.0]
    );
    assert_eq!(
        tensors[wide as usize].data[1].to_bits(),
        (-0.0f64).to_bits()
    );
    assert_eq!(
        tensors[*backward.outputs().last().unwrap() as usize].data,
        [1.0; 4]
    );
}

/// Build a graph with `build`, fill its inputs, adjust them with `fix`, and
/// compare every output with the reference under every lowering.
fn case(what: &str, build: impl FnOnce(&mut Graph) -> Vec<NodeId>, fix: impl FnOnce(&mut Feeds)) {
    let mut g = Graph::new();
    let outputs = build(&mut g);
    g.set_outputs(outputs);
    let mut feeds = Feeds::new();
    fix(&mut feeds);
    feeds.fill_random(&g, what.len() as u64, 1.0);
    for (lowering, options) in gpu::Options::lowerings() {
        let report =
            gpu::check_inference(&g, &feeds, &options).unwrap_or_else(|e| panic!("{what}: {e}"));
        report.assert_passed(&format!("{what} ({lowering})"));
    }
}

fn positive(feeds: &mut Feeds, name: &str, n: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let data: Vec<f32> = (0..n).map(|_| rng.uniform(0.05, 3.0)).collect();
    feeds.set(name, &data);
}

#[test]
fn matmul_lowerings() {
    // (m, k, n): tiled, M=1 GEMV (N % 4 == 0), M=1 with ragged N, tile edges.
    for (m, k, n) in [
        (7, 5, 3),
        (1, 64, 128),
        (1, 63, 132),
        (1, 64, 130),
        (64, 64, 64),
        (65, 33, 129),
        (130, 70, 1),
        (3, 300, 5),
    ] {
        case(
            &format!("matmul {m}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[m, k]);
                let b = g.parameter("b", &[k, n]);
                vec![g.matmul(a, b)]
            },
            |_| {},
        );
    }
}

/// Exercise full tiles, row tails, narrow outputs and batch-major layouts
/// on the register kernel as well as the default paths.
#[test]
fn register_matmul_lowerings() {
    use meganeura::compile::Kernel;
    let mut graphs = Vec::new();
    for (m, k, n) in [(300, 128, 128), (1201, 16, 4), (1025, 4, 8), (64, 20, 256)] {
        let mut g = Graph::new();
        let a = g.input("a", &[m, k]);
        let b = g.parameter("b", &[k, n]);
        let y = g.matmul(a, b);
        graphs.push((format!("register matmul {m}x{k}x{n}"), g, y));
    }
    {
        let mut g = Graph::new();
        let a = g.input("a", &[301, 128]);
        let b = g.parameter("b", &[128, 128]);
        let d = g.input("d", &[301, 128]);
        let p = g.matmul(a, b);
        let y = g.add(p, d);
        graphs.push(("register fused matmul add 301x128x128".into(), g, y));
    }
    for (batch, m, k, n) in [(6, 49, 8, 16), (8, 30, 300, 16), (2, 7, 16, 300)] {
        let mut g = Graph::new();
        let a = g.input("a", &[batch, m, k]);
        let b = g.input("b", &[batch, k, n]);
        let y = g.batch_matmul(a, b);
        graphs.push((format!("register batch matmul {batch}x{m}x{k}x{n}"), g, y));
    }
    {
        let mut g = Graph::new();
        let a = g.input("a", &[6, 49, 8]);
        let b = g.input("b", &[6, 8, 16]);
        let d = g.input("d", &[6, 49, 16]);
        let p = g.batch_matmul(a, b);
        let y = g.add(p, d);
        graphs.push(("register batch matmul add 6x49x8x16".into(), g, y));
    }
    for (what, mut g, y) in graphs {
        g.set_outputs(vec![y]);
        let mut register = gpu::Options::default();
        register.compile.knobs.prefer_matmul = Some(meganeura::kernels::matmul::Path::Register);
        let plan = gpu::plan(&g, &register, meganeura::Mode::Inference);
        assert!(
            plan.dispatches
                .iter()
                .any(|d| matches!(d.kernel, Kernel::RegisterMatmul(_))),
            "{what}"
        );
        let mut feeds = Feeds::new();
        feeds.fill_random(&g, what.len() as u64, 1.0);
        for (lowering, options) in gpu::Options::lowerings()
            .into_iter()
            .chain([("register", register)])
        {
            let report = gpu::check_inference(&g, &feeds, &options)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            report.assert_passed(&format!("{what} ({lowering})"));
        }
    }
    // 64x64-tile batched and blocked fused adds (m.div_ceil(64) * n.div_ceil(64) >= 16).
    case(
        "batch_matmul_add_64x64_tile",
        |g| {
            let a = g.input("a", &[2, 256, 32]);
            let b = g.input("b", &[2, 32, 256]);
            let d = g.input("d", &[2, 256, 256]);
            let p = g.batch_matmul(a, b);
            vec![g.add(p, d)]
        },
        |_| {},
    );
    case(
        "block_matmul_add_64x64_tile",
        |g| {
            let a = g.input("a", &[256, 2 * 32]);
            let b = g.input("b", &[2, 32, 256]);
            let d = g.input("d", &[256, 2 * 256]);
            let p = g.block_matmul(a, b);
            vec![g.add(p, d)]
        },
        |_| {},
    );
}

#[test]
fn matmul_by_unit_column_is_a_row_sum() {
    for k in [1, 7, 32, 33] {
        case(
            &format!("matmul ones k={k}"),
            |g| {
                let a = g.input("a", &[9, k]);
                let ones = g.constant(vec![1.0; k], &[k, 1]);
                vec![g.matmul(a, ones)]
            },
            |_| {},
        );
    }
}

#[test]
fn transposed_matmul_lowerings() {
    for (m, k, n) in [
        (7, 5, 3),
        (1, 64, 128),
        (1, 63, 9),
        (65, 33, 129),
        (4, 1, 6),
    ] {
        case(
            &format!("matmul_bt {m}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[m, k]);
                let b = g.parameter("b", &[n, k]);
                vec![g.matmul_bt(a, b)]
            },
            |_| {},
        );
        case(
            &format!("matmul_at {m}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[k, m]);
                let b = g.parameter("b", &[k, n]);
                vec![g.matmul_at(a, b)]
            },
            |_| {},
        );
    }
    case(
        "matmul_bt by unit row",
        |g| {
            let a = g.input("a", &[5, 1]);
            let ones = g.constant(vec![1.0; 6], &[6, 1]);
            vec![g.matmul_bt(a, ones)]
        },
        |_| {},
    );
}

#[test]
fn matmul_epilogues() {
    // Add and bias-add after a product fuse into its epilogue.
    for (m, k, n) in [(1, 64, 128), (1, 64, 6), (9, 17, 33)] {
        case(
            &format!("matmul+add {m}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[m, k]);
                let b = g.parameter("b", &[k, n]);
                let d = g.input("d", &[m, n]);
                let p = g.matmul(a, b);
                vec![g.add(p, d)]
            },
            |_| {},
        );
        case(
            &format!("matmul_bt+add {m}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[m, k]);
                let b = g.parameter("b", &[n, k]);
                let d = g.input("d", &[m, n]);
                let p = g.matmul_bt(a, b);
                vec![g.add(d, p)]
            },
            |_| {},
        );
        case(
            &format!("matmul_at+add {m}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[k, m]);
                let b = g.parameter("b", &[k, n]);
                let d = g.input("d", &[m, n]);
                let p = g.matmul_at(a, b);
                vec![g.add(p, d)]
            },
            |_| {},
        );
        case(
            &format!("matmul+bias+relu {m}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[m, k]);
                let b = g.parameter("b", &[k, n]);
                let bias = g.parameter("bias", &[n]);
                let p = g.matmul(a, b);
                let p = g.bias_add(p, bias);
                vec![g.relu(p)]
            },
            |_| {},
        );
    }
}

#[test]
fn horizontal_matmuls_sharing_an_input() {
    case(
        "three projections of one input",
        |g| {
            let x = g.input("x", &[6, 24]);
            let wq = g.parameter("wq", &[24, 16]);
            let wk = g.parameter("wk", &[24, 8]);
            let wv = g.parameter("wv", &[24, 8]);
            vec![g.matmul(x, wq), g.matmul(x, wk), g.matmul(x, wv)]
        },
        |_| {},
    );
}

#[test]
fn block_matmuls() {
    for (m, groups, k, n) in [(3, 2, 4, 5), (1, 3, 8, 4), (17, 4, 3, 9)] {
        case(
            &format!("block_matmul {m}x{groups}x{k}x{n}"),
            |g| {
                let a = g.input("a", &[m, groups * k]);
                let b = g.parameter("b", &[groups, k, n]);
                let bt = g.parameter("bt", &[groups, n, k]);
                let at_a = g.input("at_a", &[k, groups * m]);
                let at_b = g.input("at_b", &[k, groups * n]);
                vec![
                    g.block_matmul(a, b),
                    g.block_matmul_bt(a, bt),
                    g.block_matmul_at(at_a, at_b, groups),
                ]
            },
            |_| {},
        );
    }
}

#[test]
fn unary_ops() {
    for len in [1usize, 255, 256, 1000] {
        case(
            &format!("unary len={len}"),
            |g| {
                let x = g.input("x", &[len]);
                let p = g.input("p", &[len]);
                vec![
                    g.relu(x),
                    g.sigmoid(x),
                    g.tanh(x),
                    g.neg(x),
                    g.abs(x),
                    g.log(p),
                    g.recip(p),
                    g.exp(x),
                    g.silu(x),
                    g.gelu(x),
                    g.gelu_erf(x),
                    g.clamp(x, -0.25, 0.5),
                    g.scale(x, -1.75),
                ]
            },
            |f| positive(f, "p", len, 7),
        );
    }
}

#[test]
fn unary_ops_over_a_wide_range() {
    // Tails: saturating sigmoid/tanh, exp overflow edges, softplus tails.
    let values: Vec<f32> = (-60..=60).map(|i| i as f32 * 0.75).collect();
    let n = values.len();
    case(
        "unary tails",
        |g| {
            let x = g.input("x", &[n]);
            vec![
                g.sigmoid(x),
                g.tanh(x),
                g.silu(x),
                g.gelu(x),
                g.gelu_erf(x),
                g.softplus(x, 1.0),
                g.softplus(x, 3.5),
                g.softplus(x, 0.2),
            ]
        },
        |f| {
            f.set("x", &values);
        },
    );
}

#[test]
fn softplus_gradient_kernel() {
    case(
        "softplus_grad",
        |g| {
            let go = g.input("go", &[300]);
            let x = g.input("x", &[300]);
            let ty = TensorType::f32(vec![300]);
            vec![g.add_raw_node(Op::SoftplusGrad { beta: 2.0 }, vec![go, x], ty)]
        },
        |f| {
            let values: Vec<f32> = (0..300).map(|i| (i as f32 - 150.0) * 0.2).collect();
            f.set("x", &values);
        },
    );
}

#[test]
fn binary_and_broadcast_ops() {
    for (m, n) in [(1, 1), (5, 7), (33, 64)] {
        case(
            &format!("binary {m}x{n}"),
            |g| {
                let a = g.input("a", &[m, n]);
                let b = g.input("b", &[m, n]);
                let row = g.input("row", &[n]);
                let row2 = g.input("row2", &[1, n]);
                let den = g.input("den", &[m, n]);
                vec![
                    g.add(a, b),
                    g.mul(a, b),
                    g.greater(a, b),
                    g.bias_add(a, row),
                    g.bias_mul(a, row),
                    g.broadcast_add(a, row2),
                    g.div(a, den),
                ]
            },
            |f| positive(f, "den", m * n, 3),
        );
    }
}

#[test]
fn fused_pointwise_chains() {
    case(
        "pointwise chain",
        |g| {
            let x = g.input("x", &[37, 19]);
            let y = g.input("y", &[37, 19]);
            let t = g.tanh(x);
            let e = g.exp(t);
            let m = g.mul(e, y);
            let s = g.sigmoid(m);
            let n = g.neg(s);
            let a = g.add(n, x);
            vec![g.scale(a, 0.5), e]
        },
        |_| {},
    );
}

#[test]
fn full_reductions() {
    // One workgroup, several partials, and the two-stage path.
    for len in [1usize, 1000, 16 * 1024 + 3, 300_000] {
        case(
            &format!("sum/mean len={len}"),
            |g| {
                let x = g.input("x", &[len]);
                vec![g.sum_all(x), g.mean_all(x)]
            },
            |_| {},
        );
    }
}

#[test]
fn row_and_column_reductions() {
    // SumRows splits tall narrow inputs across workgroups.
    for (m, n) in [(1, 5), (5, 7), (600, 3), (5000, 3), (64, 4096), (513, 33)] {
        case(
            &format!("sum_rows {m}x{n}"),
            |g| {
                let x = g.input("x", &[m, n]);
                let ty = TensorType::f32(vec![n]);
                vec![g.sum_rows(x, &ty), g.sum_inner(x)]
            },
            |_| {},
        );
    }
    case(
        "broadcast_inner",
        |g| {
            let x = g.input("x", &[9, 1]);
            vec![g.broadcast_inner(x, 13)]
        },
        |_| {},
    );
}

#[test]
fn row_normalization_and_scans() {
    for (m, n) in [(1, 1), (4, 9), (3, 300), (2, 1025)] {
        case(
            &format!("row ops {m}x{n}"),
            |g| {
                let x = g.input("x", &[m, n]);
                vec![
                    g.softmax(x),
                    g.log_softmax(x),
                    g.exclusive_cumsum(x, false),
                    g.exclusive_cumsum(x, true),
                    g.shift_inner(x, 2),
                    g.shift_inner(x, -1),
                    g.transpose(x),
                ]
            },
            |_| {},
        );
    }
}

#[test]
fn batched_transpose() {
    for (shape, expected) in [
        (vec![3, 17, 19], vec![3, 19, 17]),
        (vec![2, 3, 4, 5], vec![2, 3, 5, 4]),
    ] {
        case(
            &format!("transpose {shape:?}"),
            |g| {
                let x = g.input("x", &shape);
                let y = g.transpose(x);
                assert_eq!(g.node(y).ty.shape, expected);
                vec![y]
            },
            |_| {},
        );
    }
}

#[test]
fn normalize_inner_sum_and_its_gradient() {
    // Rows above and below the floor.
    let (m, n) = (6, 5);
    case(
        "normalize_inner_sum",
        |g| {
            let x = g.input("x", &[m, n]);
            let go = g.input("go", &[m, n]);
            let y = g.normalize_inner_sum(x, 0.5);
            let ty = TensorType::f32(vec![m, n]);
            let dx = g.add_raw_node(
                Op::NormalizeInnerSumGrad {
                    inner: n as u32,
                    floor: 0.5,
                },
                vec![go, x],
                ty,
            );
            vec![y, dx]
        },
        |f| {
            let mut rng = Rng::new(11);
            let data: Vec<f32> = (0..m * n)
                .map(|i| rng.uniform(0.0, if i / n % 2 == 0 { 1.0 } else { 0.05 }))
                .collect();
            f.set("x", &data);
        },
    );
}

#[test]
fn losses_and_their_gradients() {
    for (b, c) in [(1, 3), (5, 300), (3, 1025)] {
        case(
            &format!("losses {b}x{c}"),
            |g| {
                let logits = g.input("logits", &[b, c]);
                let labels = g.input("labels", &[b, c]);
                let p = g.input("p", &[b, c]);
                let t = g.input("t", &[b, c]);
                let ce = g.cross_entropy_loss(logits, labels);
                let bce = g.bce_loss(p, t);
                let ty = TensorType::f32(vec![b, c]);
                let grad = g.add_raw_node(Op::CrossEntropyLogitsGrad, vec![logits, labels], ty);
                vec![ce, bce, grad]
            },
            |f| {
                let mut rng = Rng::new(5);
                let p: Vec<f32> = (0..b * c).map(|_| rng.uniform(0.02, 0.98)).collect();
                let t: Vec<f32> = (0..b * c).map(|_| rng.uniform(0.0, 1.0)).collect();
                f.set("p", &p).set("t", &t);
            },
        );
    }
}

#[test]
fn gated_units_and_their_gradients() {
    for (m, n) in [(1, 4), (7, 33)] {
        case(
            &format!("glu {m}x{n}"),
            |g| {
                let gate = g.input("gate", &[m, n]);
                let up = g.input("up", &[m, n]);
                let go = g.input("go", &[m, n]);
                let cat = g.input("cat", &[m, 2 * n]);
                let ty = TensorType::f32(vec![m, 2 * n]);
                let swiglu_grad = g.add_raw_node(Op::SwiGLUConcatGrad, vec![go, cat], ty.clone());
                let geglu_grad = g.add_raw_node(Op::GeGLUConcatGrad, vec![go, cat], ty);
                vec![
                    g.swiglu(gate, up),
                    g.geglu(gate, up),
                    g.swiglu_concat(cat),
                    g.geglu_concat(cat),
                    swiglu_grad,
                    geglu_grad,
                    g.swiglu_grad_gate(go, gate, up),
                    g.swiglu_grad_up(go, gate),
                    g.silu_grad(go, gate),
                ]
            },
            |_| {},
        );
    }
}

#[test]
fn gathers_and_scatters() {
    let (vocab, seq) = (11, 9);
    let indices: Vec<u32> = vec![3, 0, 10, 3, 3, 7, 1, 10, 0];
    // Odd rows cross packed-half words; 11 * 47 crosses a packing workgroup.
    for dim in [1, 5, 6, 47] {
        case(
            "embedding and scatter_add",
            |g| {
                let idx = g.input_u32("idx", &[seq]);
                let table = g.parameter("table", &[vocab, dim]);
                let src = g.input("src", &[seq, dim]);
                let half = g.to_f16(table);
                // A second, private half table read only by a reduction,
                // which must not fold the gather in as an f32 load.
                let other = g.parameter("other", &[vocab, dim]);
                let private = g.to_f16(other);
                let norm = g.parameter("norm", &[dim]);
                let gathered = g.embedding_f16(idx, private);
                vec![
                    g.embedding(idx, table),
                    g.embedding_f16(idx, half),
                    g.scatter_add(idx, src, vocab),
                    g.rms_norm(gathered, norm, 1e-6),
                ]
            },
            |f| {
                f.set_u32("idx", &indices);
            },
        );
    }
}

#[test]
fn half_storage_roundtrip() {
    let mut values = Vec::new();
    for bits in [
        0, 0x007fffff, 0x00800000, 0x32ffffff, 0x33000000, 0x33000001, 0x33800000, 0x387fffff,
        0x38800000, 0x3f800fff, 0x3f801000, 0x3f801001, 0x3f803000, 0x477fe000, 0x477fefff,
        0x477ff000, 0x7f800000, 0x7fc00000,
    ] {
        values.push(f32::from_bits(bits));
        values.push(f32::from_bits(bits | 0x80000000));
    }
    values.push(0.25); // Odd tail in the final packed word.
    let mut g = Graph::new();
    let table = g.parameter("table", &[1, values.len()]);
    let indices = g.input_u32("indices", &[1]);
    let half = g.to_f16(table);
    let output = g.embedding_f16(indices, half);
    g.set_outputs(vec![output]);
    let config = meganeura::SessionConfig::inference_from_env_on(gpu::shared_context());
    let mut session = meganeura::build(&g, config).0;
    session.set_parameter("table", &values);
    session.set_input_u32("indices", &[0]);
    session.step();
    session.wait();
    for (actual, input) in session.read_output(values.len()).into_iter().zip(values) {
        let expected = half::f16::from_f32(input).to_f32();
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual.to_bits(), expected.to_bits(), "input {input:?}");
        }
    }
}

#[test]
fn cache_writes_and_prefix_selection() {
    let (rows, dim) = (8, 5);
    case(
        "cache_write",
        |g| {
            let new = g.input("new", &[1, dim]);
            let cache = g.input("cache", &[rows, dim]);
            let pos = g.input_u32("pos", &[1]);
            vec![g.cache_write(new, cache, pos)]
        },
        |f| {
            f.set_u32("pos", &[5]);
        },
    );
    case(
        "cache_write_prefix",
        |g| {
            let new = g.input("new", &[4, dim]);
            let cache = g.input("cache", &[rows, dim]);
            let pos = g.input_u32("pos", &[1]);
            let valid = g.input_u32("valid", &[1]);
            vec![g.cache_write_prefix(new, cache, pos, valid)]
        },
        |f| {
            f.set_u32("pos", &[2]).set_u32("valid", &[3]);
        },
    );
    // Ring-buffered write + attention across a wrap boundary (unsplit and split),
    // exercising both the GPU ring kernels and `reference::{basic,attention}`.
    case(
        "cache_write_prefix_and_attention_ring_wrap",
        |g| {
            let (block, ring_rows, window, heads, kv_heads, hd) = (3, 8, 6, 4u32, 2u32, 8u32);
            let q = g.input("q", &[block, heads as usize * hd as usize]);
            let k_new = g.input("k_new", &[block, kv_heads as usize * hd as usize]);
            let v_new = g.input("v_new", &[block, kv_heads as usize * hd as usize]);
            let k_cache = g.input("k_cache", &[ring_rows, kv_heads as usize * hd as usize]);
            let v_cache = g.input("v_cache", &[ring_rows, kv_heads as usize * hd as usize]);
            let pos = g.input_u32("pos", &[1]);
            let valid = g.input_u32("valid", &[1]);
            let kw = g.cache_write_prefix_ring(k_new, k_cache, pos, valid);
            let vw = g.cache_write_prefix_ring(v_new, v_cache, pos, valid);
            let out =
                g.cached_block_attention_ring(q, kw, vw, pos, valid, heads, kv_heads, hd, window);
            vec![out, kw, vw]
        },
        |f| {
            // Positions 14, 15, 16 wrap ring slots 6, 7 -> 0, and attention
            // reads logical 11..=16 across the 7 -> 0 seam.
            f.set_u32("pos", &[14]).set_u32("valid", &[3]);
        },
    );
    case(
        "cached_block_attention_ring_split_wrap",
        |g| {
            // `ring_rows > 64` at `block = 1` selects `CachedBlockAttentionSplit`.
            let (ring_rows, window, heads, kv_heads, hd) = (70, 68, 4u32, 2u32, 8u32);
            let q = g.input("q", &[1, heads as usize * hd as usize]);
            let k_new = g.input("k_new", &[1, kv_heads as usize * hd as usize]);
            let v_new = g.input("v_new", &[1, kv_heads as usize * hd as usize]);
            let k_cache = g.input("k_cache", &[ring_rows, kv_heads as usize * hd as usize]);
            let v_cache = g.input("v_cache", &[ring_rows, kv_heads as usize * hd as usize]);
            let pos = g.input_u32("pos", &[1]);
            let valid = g.input_u32("valid", &[1]);
            let kw = g.cache_write_prefix_ring(k_new, k_cache, pos, valid);
            let vw = g.cache_write_prefix_ring(v_new, v_cache, pos, valid);
            let out =
                g.cached_block_attention_ring(q, kw, vw, pos, valid, heads, kv_heads, hd, window);
            vec![out]
        },
        |f| {
            // Position 145 wraps ring slot 5 and attends over logical 78..=145
            // across the 69 -> 0 seam across multiple splits.
            f.set_u32("pos", &[145]).set_u32("valid", &[1]);
        },
    );
    case(
        "prefix_last",
        |g| {
            let x = g.input("x", &[rows, dim]);
            let valid = g.input_u32("valid", &[1]);
            vec![g.prefix_last(x, valid)]
        },
        |f| {
            f.set_u32("valid", &[6]);
        },
    );
    case(
        "moe_routing_and_indexed_matmul",
        |g| {
            let (t, e, k_act, h, f_exp) = (4usize, 16usize, 4usize, 32usize, 16usize);
            let x = g.input("x", &[t, h]);
            let logits = g.input("logits", &[t, e]);
            let w_gu = g.parameter("w_gu", &[e * 2 * f_exp, h]);
            let w_down = g.parameter("w_down", &[e * h, f_exp]);
            let probs = g.softmax(logits);
            let ids_f32 = g.top_k(probs, k_act as u32);
            let ids = g.to_u32(ids_f32);
            let offsets: Vec<f32> = (0..t)
                .flat_map(|row| std::iter::repeat_n((row * e) as f32, k_act))
                .collect();
            let row_offsets = g.constant(offsets, &[t, k_act]);
            let flat_f32 = g.add(ids_f32, row_offsets);
            let flat_u32 = g.to_u32(flat_f32);
            let flat_ids = g.reshape(flat_u32, &[t * k_act]);
            let flat_probs = g.reshape(probs, &[t * e, 1]);
            let gathered = g.embedding(flat_ids, flat_probs);
            let gathered = g.reshape(gathered, &[t, k_act]);
            let weights = g.normalize_inner_sum(gathered, 1.0 / 16384.0);
            let gu = g.indexed_matmul(x, w_gu, ids, e as u32, false);
            let act = g.geglu_concat(gu);
            let down = g.indexed_matmul(act, w_down, ids, e as u32, true);
            let w_3d = g.reshape(weights, &[t, 1, k_act]);
            let down_3d = g.reshape(down, &[t, k_act, h]);
            let combined = g.batch_matmul(w_3d, down_3d);
            let combined = g.reshape(combined, &[t, h]);
            vec![combined, weights]
        },
        |_| {},
    );
}

#[test]
fn channel_layout_ops() {
    let (batch, c, h, w) = (2u32, 3u32, 5u32, 4u32);
    let s = (h * w) as usize;
    let total = (batch * c) as usize * s;
    case(
        "per-channel, pooling, concat, split, upsample",
        |g| {
            let x = g.input("x", &[total]);
            let gate = g.input("gate", &[(batch * c) as usize]);
            let bias = g.input("bias", &[c as usize]);
            let other = g.input("other", &[(batch * 2) as usize * s]);
            let big = g.input("big", &[total * 4]);
            let pooled_grad = g.input("pooled_grad", &[(batch * c) as usize]);
            let cat = g.concat(x, other, batch, c, 2, s as u32);
            let x_ty = TensorType::f32(vec![total]);
            vec![
                g.mul_per_channel(x, gate, c, s as u32),
                g.add_per_channel(x, bias, c, s as u32),
                g.global_avg_pool(x, batch, c, s as u32),
                g.add_raw_node(
                    Op::GlobalAvgPoolGrad {
                        channels: c,
                        spatial: s as u32,
                    },
                    vec![pooled_grad],
                    x_ty,
                ),
                cat,
                g.split_a(cat, batch, c, 2, s as u32),
                g.split_b(cat, batch, c, 2, s as u32),
                g.upsample_2x(x, batch, c, h, w),
                g.upsample_2x_grad(big, batch, c, h, w),
            ]
        },
        |_| {},
    );
}

#[test]
fn views_and_copies() {
    case(
        "reshape, materialize, stop_gradient",
        |g| {
            let x = g.input("x", &[6, 4]);
            let r = g.reshape(x, &[3, 8]);
            let m = g.materialize(r);
            let s = g.stop_gradient(x);
            let t = g.tanh(r);
            vec![m, g.relu(s), t]
        },
        |_| {},
    );
}

/// Decode-sized products (M = 1) at model shapes, with the K-split GEMV's
/// reduction tails and column tails: plain, with a fused addend, and with
/// a transposed weight, up to an output wider than any LM head.
#[test]
fn decode_gemv_shapes() {
    for (k, n) in [
        (64, 64),
        (576, 576),
        (576, 1536),
        (1536, 576),
        (720, 2048),
        (128, 300),
        (128, 257),
        (128, 1),
        (100, 256),
        (511, 256),
        (513, 256),
    ] {
        case(
            &format!("gemv k={k} n={n}"),
            |g| {
                let a = g.input("a", &[1, k]);
                let b = g.parameter("b", &[k, n]);
                let d = g.input("d", &[1, n]);
                let p = g.matmul(a, b);
                let q = g.matmul(a, b);
                vec![p, g.add(q, d)]
            },
            |_| {},
        );
    }
    for (k, n) in [(4, 262_145), (576, 576), (2048, 720), (577, 128)] {
        case(
            &format!("gemv_bt k={k} n={n}"),
            |g| {
                let a = g.input("a", &[1, k]);
                let b = g.parameter("b", &[n, k]);
                vec![g.matmul_bt(a, b)]
            },
            |_| {},
        );
    }
}

/// Clamp is inclusive at both bounds, and huge bounds leave small values
/// exact (a relu-based spelling cancels them).
#[test]
fn clamp_bounds() {
    let values = [-3.0f32, -1.0, -0.5, 0.0, 2.0, 4.0, -123.5, 456.25, 1e-7];
    case(
        "clamp bounds",
        |g| {
            let x = g.input("x", &[values.len()]);
            vec![g.clamp(x, -1.0, 2.0), g.clamp(x, -1e10, 1e10)]
        },
        |f| {
            f.set("x", &values);
        },
    );
}
