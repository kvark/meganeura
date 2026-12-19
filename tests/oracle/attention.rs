//! Attention family: every forward and backward kernel variant against the
//! reference, and every attention autodiff rule against finite differences.
//!
//! Kernel selection (`Compiler::attention_dispatch` in
//! `src/compile/emit.rs` forward, the `kernels::attention_grad` family
//! backward, default knobs): with `ept = min(head_dim, 32)` and
//! `bq = 256 / (head_dim / ept)` for power-of-two widths (see
//! `codegen::attention_lanes` for the others), a forward or dQ dispatch uses the flash
//! kernel when `q_seq >= bq` and the one-query scalar kernel otherwise; dK/dV
//! makes the same choice on the KV length (`q_seq` when causal). So flash
//! starts at 256 rows for `head_dim <= 32` (one lane per query, the tiled
//! `tpq == 1` backward path), 128 for 64, 64 for 128, 32 for 256 and 16 for
//! 512. Forward kernels stage keys in tiles of 8 with a one-key tail.

use meganeura::compile::ShaderEntry;
use meganeura::graph::Op;
use meganeura::kernels::attention_grad::{AttentionGrad, Operands, Part, Path};
use meganeura::reference::{Error, Feeds, Report, gpu, gradients};
use meganeura::{CoopCaps, CoopPolicy, Mode};
use meganeura::{Graph, NodeId, TensorType};
use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

#[derive(Clone, Copy, Debug)]
enum Kind {
    Causal,
    BlockCausal,
    Window(u32),
    Full,
    Cross,
    Mha { cross: bool },
    Rope(f32),
}

impl Kind {
    fn is_cross(self) -> bool {
        matches!(self, Kind::Mha { cross: true })
    }
}

/// Query rows, key rows, heads, KV heads, head width.
#[derive(Clone, Copy, Debug)]
struct Shape {
    q: usize,
    kv: usize,
    heads: u32,
    kv_heads: u32,
    dim: u32,
}

const fn shape(q: usize, kv: usize, heads: u32, kv_heads: u32, dim: u32) -> Shape {
    Shape {
        q,
        kv,
        heads,
        kv_heads,
        dim,
    }
}

impl Shape {
    fn q_width(self) -> usize {
        (self.heads * self.dim) as usize
    }

    fn kv_width(self) -> usize {
        (self.kv_heads * self.dim) as usize
    }
}

fn forward(g: &mut Graph, kind: Kind, s: Shape, q: NodeId, k: NodeId, v: NodeId) -> NodeId {
    let (h, kvh, hd) = (s.heads, s.kv_heads, s.dim);
    match kind {
        Kind::Causal => g.causal_attention(q, k, v, h, kvh, hd),
        Kind::BlockCausal => g.block_causal_attention(q, k, v, h, kvh, hd, (s.q / 2 + 1) as u32),
        Kind::Window(w) => g.sliding_window_attention(q, k, v, h, kvh, hd, w),
        Kind::Full => g.full_attention(q, k, v, h, kvh, hd),
        Kind::Cross => g.cross_attention(q, k, v, h, kvh, hd),
        Kind::Mha { cross } => g.multi_head_attn(q, k, v, h, kvh, hd, cross),
        Kind::Rope(rope_theta) => g.add_raw_node(
            Op::CausalAttentionRoPE {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: hd,
                rope_theta,
            },
            vec![q, k, v],
            TensorType::f32(vec![s.q, s.q_width()]),
        ),
    }
}

fn forward_graph(kind: Kind, s: Shape) -> Graph {
    let mut g = Graph::new();
    let q = g.input("q", &[s.q, s.q_width()]);
    let k = g.input("k", &[s.kv, s.kv_width()]);
    let v = g.input("v", &[s.kv, s.kv_width()]);
    let o = forward(&mut g, kind, s, q, k, v);
    g.set_outputs(vec![o]);
    g
}

/// The forward op and its three gradient ops, fed as autodiff feeds them
/// (rotated Q/K for RoPE), all as outputs.
fn backward_graph(kind: Kind, s: Shape) -> Graph {
    let mut g = Graph::new();
    let q = g.input("q", &[s.q, s.q_width()]);
    let k = g.input("k", &[s.kv, s.kv_width()]);
    let v = g.input("v", &[s.kv, s.kv_width()]);
    let d_out = g.input("d_out", &[s.q, s.q_width()]);
    let fwd_node = forward(&mut g, kind, s, q, k, v);
    let (gq, gk) = match kind {
        Kind::Rope(theta) => (g.rope(q, theta, s.dim), g.rope(k, theta, s.dim)),
        _ => (q, k),
    };
    let (num_heads, num_kv_heads, head_dim, is_cross) =
        (s.heads, s.kv_heads, s.dim, kind.is_cross());
    let inputs = vec![d_out, gq, gk, v];
    let q_ty = g.node(q).ty.clone();
    let k_ty = g.node(k).ty.clone();
    let dq = g.add_raw_node(
        Op::MultiHeadAttnGradQ {
            fwd_node,
            num_heads,
            num_kv_heads,
            head_dim,
            is_cross,
        },
        inputs.clone(),
        q_ty,
    );
    let dk = g.add_raw_node(
        Op::MultiHeadAttnGradK {
            fwd_node,
            num_heads,
            num_kv_heads,
            head_dim,
            is_cross,
        },
        inputs.clone(),
        k_ty.clone(),
    );
    let dv = g.add_raw_node(
        Op::MultiHeadAttnGradV {
            fwd_node,
            num_heads,
            num_kv_heads,
            head_dim,
            is_cross,
        },
        inputs,
        k_ty,
    );
    g.set_outputs(vec![fwd_node, dq, dk, dv]);
    g
}

/// `0.7 · Σ w ⊙ attention(q, k, v)` over parameters q, k, v.
fn training_graph(kind: Kind, s: Shape) -> Graph {
    let mut g = Graph::new();
    let q = g.parameter("q", &[s.q, s.q_width()]);
    let k = g.parameter("k", &[s.kv, s.kv_width()]);
    let v = g.parameter("v", &[s.kv, s.kv_width()]);
    let o = forward(&mut g, kind, s, q, k, v);
    let loss = gradients::weighted_loss(&mut g, o, 11, 0.7);
    g.set_outputs(vec![loss]);
    g
}

fn random(g: &Graph, seed: u64) -> Feeds {
    let mut feeds = Feeds::new();
    feeds.fill_random(g, seed, 1.5);
    feeds
}

#[test]
fn reshaped_value_parameter_training() {
    let mut g = Graph::new();
    let q = g.parameter("q", &[3, 8]);
    let k = g.parameter("k", &[5, 8]);
    let flat_v = g.parameter("v", &[40]);
    let v = g.reshape(flat_v, &[5, 8]);
    let o = g.multi_head_attn(q, k, v, 2, 2, 4, true);
    let loss = gradients::weighted_loss(&mut g, o, 11, 0.7);
    g.set_outputs(vec![loss]);
    let feeds = random(&g, 20261003);
    let mut sweep = Sweep::default();
    sweep.autodiff("reshaped V", &g, &feeds);
    sweep.training("reshaped V", &g, &feeds);
    sweep.finish();
}

/// Runs cases, keeps going past failures, and reports every kernel used.
#[derive(Default)]
struct Sweep {
    failures: Vec<String>,
    kernels: BTreeSet<String>,
}

impl Sweep {
    fn run(&mut self, label: &str, check: impl FnOnce() -> Result<String, String>) {
        let outcome = catch_unwind(AssertUnwindSafe(check));
        match outcome {
            Ok(Ok(report)) => println!("ok   {label}\n{report}"),
            Ok(Err(report)) => {
                println!("FAIL {label}\n{report}");
                self.failures.push(format!("{label}\n{report}"));
            }
            Err(panic) => {
                let message = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                println!("FAIL {label}: panicked: {message}");
                self.failures.push(format!("{label}: panicked: {message}"));
            }
        }
    }

    /// Check `g` on the session under test; returns the shaders it ran.
    fn inference(
        &mut self,
        label: &str,
        g: &Graph,
        feeds: &Feeds,
        options: &gpu::Options,
    ) -> Vec<ShaderEntry> {
        self.checked(label, || gpu::check_inference(g, feeds, options))
    }

    /// [`Sweep::inference`] against values already evaluated for `feeds`.
    fn inference_against(
        &mut self,
        label: &str,
        g: &Graph,
        feeds: &Feeds,
        expected: &gpu::Expected,
        options: &gpu::Options,
    ) -> Vec<ShaderEntry> {
        self.checked(label, || {
            gpu::check_inference_against(g, feeds, expected, options)
        })
    }

    fn checked(
        &mut self,
        label: &str,
        check: impl FnOnce() -> Result<Report, Error>,
    ) -> Vec<ShaderEntry> {
        let mut ran = Vec::new();
        self.run(label, || {
            let report = check().map_err(|e| e.to_string())?;
            ran.clone_from(&report.shaders);
            let kernels: BTreeSet<String> =
                report.shaders.iter().map(|s| format!("{s:?}")).collect();
            let kernels = kernels.into_iter().collect::<Vec<_>>().join(" ");
            let text = format!("  ran {kernels}\n{report}");
            if report.passed() { Ok(text) } else { Err(text) }
        });
        self.kernels.extend(ran.iter().map(|s| format!("{s:?}")));
        ran
    }

    fn autodiff(&mut self, label: &str, g: &Graph, feeds: &Feeds) {
        self.run(&format!("{label} autodiff"), || {
            let options = gradients::Options::default();
            let report = gradients::check(g, feeds, &options).map_err(|e| e.to_string())?;
            let text = report.to_string();
            if report.passed() { Ok(text) } else { Err(text) }
        });
    }

    fn training(&mut self, label: &str, g: &Graph, feeds: &Feeds) {
        self.run(&format!("{label} training"), || {
            let options = gpu::Options::default();
            let report = gpu::check_training(g, feeds, &options).map_err(|e| e.to_string())?;
            let text = report.to_string();
            if report.passed() { Ok(text) } else { Err(text) }
        });
    }

    #[track_caller]
    fn finish(self) {
        println!("kernels: {:?}", self.kernels);
        assert!(
            self.failures.is_empty(),
            "{} failing case(s):\n{}",
            self.failures.len(),
            self.failures.join("\n")
        );
    }
}

/// Self-attention shapes crossing every forward/dQ/dK·dV selection
/// threshold, with ragged tiles, GQA ratios 1, 2 and 4, and one-row input.
const SELF_SHAPES: &[Shape] = &[
    shape(1, 1, 2, 1, 64),     // one row: scalar everywhere
    shape(13, 13, 4, 2, 64),   // scalar, key tile of 8 plus tail
    shape(40, 40, 2, 2, 8),    // scalar, tiny heads
    shape(31, 31, 2, 1, 256),  // scalar, just below the hd=256 threshold
    shape(33, 33, 2, 1, 256),  // flash hd=256 (bq=32), ragged last block
    shape(64, 64, 4, 1, 128),  // flash hd=128 (bq=64), exact block, GQA 4
    shape(63, 63, 2, 2, 128),  // scalar, just below
    shape(130, 130, 2, 1, 64), // flash hd=64 (bq=128), ragged
    shape(260, 260, 2, 2, 32), // flash hd=32 (bq=256): one lane per query
    shape(257, 257, 1, 1, 16), // flash hd=16, tpq=1
];

/// One shape per kernel the other masks reach, from `SELF_SHAPES`: kernel
/// selection does not depend on the mask, so the causal sweeps cover its
/// thresholds and these cover each kernel's masking. The scalar kernel with
/// a key-tile tail, the flash kernel with a ragged last block at hd=256 and
/// at hd=64, and the one-lane-per-query flash kernel.
const MASK_SHAPES: &[Shape] = &[
    shape(13, 13, 4, 2, 64),
    shape(33, 33, 2, 1, 256),
    shape(130, 130, 2, 1, 64),
    shape(260, 260, 2, 2, 32),
];

fn forward_sweep(kinds: &[Kind], shapes: &[Shape]) {
    forward_sweep_with_options(kinds, shapes, &gpu::Options::default());
}

fn forward_sweep_with_options(kinds: &[Kind], shapes: &[Shape], options: &gpu::Options) {
    let mut sweep = Sweep::default();
    for &kind in kinds {
        for (n, &s) in shapes.iter().enumerate() {
            let g = forward_graph(kind, s);
            let feeds = random(&g, 100 + n as u64);
            sweep.inference(&format!("{kind:?} {s:?}"), &g, &feeds, options);
        }
    }
    sweep.finish();
}

fn backward_sweep(kinds: &[Kind], shapes: &[Shape]) {
    let mut sweep = Sweep::default();
    let options = gpu::Options::default();
    for &kind in kinds {
        for (n, &s) in shapes.iter().enumerate() {
            let g = backward_graph(kind, s);
            let feeds = random(&g, 200 + n as u64);
            sweep.inference(&format!("{kind:?} backward {s:?}"), &g, &feeds, &options);
        }
    }
    sweep.finish();
}

/// Every attention backward path the device runs, pinned in turn, against
/// the reference on shapes that span each path's admission edges: one row,
/// ragged tiles, the cooperative 16-row tile, the f32 path's 128 rows on
/// either side, a width that is not a power of two and GQA.
///
/// Cooperative paths are requested only where the target holds them. The
/// plan each request compiles to is computed first, and a request whose
/// attention kernels and layouts repeat one already checked for the same
/// fixture is skipped; every fixture's reference is evaluated once. The
/// coverage asserted is what the sessions actually dispatched, against an
/// expectation derived from the device, not from what was selected.
#[test]
fn every_backward_path_against_the_reference() {
    let shapes = [
        (Kind::Causal, shape(1, 1, 2, 1, 64)),
        (Kind::Causal, shape(17, 17, 2, 2, 16)),
        (Kind::Window(17), shape(33, 33, 2, 1, 256)),
        (Kind::Mha { cross: true }, shape(20, 9, 2, 1, 48)),
        (Kind::Causal, shape(130, 130, 2, 1, 64)),
        (Kind::Mha { cross: true }, shape(129, 145, 4, 2, 64)),
    ];
    let defaults = gpu::Options::default();
    let required = required_backward_paths(
        session_caps(&defaults),
        gpu::shared_context()
            .capabilities()
            .max_compute_shared_memory_size,
    );
    let mut sweep = Sweep::default();
    let mut exercised = BTreeSet::new();
    let mut checks = 0;
    for (n, &(kind, s)) in shapes.iter().enumerate() {
        let g = backward_graph(kind, s);
        let feeds = random(&g, 300 + n as u64);
        let expected = match gpu::Expected::inference(&g, &feeds) {
            Ok(expected) => expected,
            Err(error) => panic!("{kind:?} {s:?}: reference failed: {error}"),
        };
        let mut seen = BTreeSet::new();
        for path in BACKWARD_PATHS {
            let available = path == Path::Flash
                || path == Path::Rowwise
                || required.contains(&format!("dQ-{}", path_name(path)));
            if !available {
                continue;
            }
            let mut options = defaults.clone();
            options.compile.prefer_attention_grad = Some(path);
            options.compile.flash_backward_coop = true;
            let layout: Vec<String> = gpu::plan(&g, &options, Mode::Inference)
                .dispatches
                .iter()
                .filter(|d| matches!(d.shader, ShaderEntry::AttentionGrad(_)))
                .map(|d| format!("{:?} {:?}", d.shader, d.kernel))
                .collect();
            if !seen.insert(layout) {
                continue;
            }
            checks += 1;
            let ran = sweep.inference_against(
                &format!("{kind:?} backward {s:?} preferring {path:?}"),
                &g,
                &feeds,
                &expected,
                &options,
            );
            exercised.extend(attention_grads(&ran).map(|kernel| format!("{kernel:?}")));
        }
    }

    // F16 still rounds operands, so without the opt-in it must not run
    // even when preferred.
    let g = backward_graph(Kind::Causal, shape(17, 17, 2, 2, 16));
    let mut strict = defaults.clone();
    strict.compile.prefer_attention_grad = Some(Path::Cooperative(Operands::F16));
    strict.compile.flash_backward_coop = false;
    let ran = sweep.inference(
        "f16 cooperative preferred without its opt-in",
        &g,
        &random(&g, 400),
        &strict,
    );
    assert!(
        attention_grads(&ran).all(|kernel| kernel.path != Path::Cooperative(Operands::F16)),
        "the f16 path ran without its opt-in"
    );

    println!("{checks} checks; exercised: {exercised:?}");
    let missing: Vec<_> = required.difference(&exercised).collect();
    assert!(missing.is_empty(), "never ran: {missing:?}");
    sweep.finish();
}

const BACKWARD_PATHS: [Path; 4] = [
    Path::Cooperative(Operands::F32),
    Path::Cooperative(Operands::F16),
    Path::Flash,
    Path::Rowwise,
];

fn path_name(path: Path) -> String {
    let name = format!("{:?}", AttentionGrad::new(Part::Q, path));
    name.trim_start_matches("dQ-").to_string()
}

/// The implementations [`every_backward_path_against_the_reference`] must
/// see run for both dQ and dK/dV: the scalar paths on any device, and each
/// cooperative path where the device's matrices and workgroup memory hold
/// it for its designated fixture. The f32 path's fixtures are the two
/// 64-wide heads with at least 128 rows on both sides; the f16 path's is
/// the 16-wide one, the smallest it tiles.
fn required_backward_paths(caps: CoopCaps, shared_memory_bytes: u32) -> BTreeSet<String> {
    let fits = |path: Path, head_dim: u32| {
        [Part::Q, Part::KV].into_iter().all(|part| {
            AttentionGrad::new(part, path).shared_bytes(head_dim) <= u64::from(shared_memory_bytes)
        })
    };
    let f32 = Path::Cooperative(Operands::F32);
    let f16 = Path::Cooperative(Operands::F16);
    let mut paths = vec![Path::Flash, Path::Rowwise];
    if caps.f32_tile == 8 && fits(f32, 64) {
        paths.push(f32);
    }
    if (caps.f16_attention_rows != 0 || caps.f16_tile == 16) && fits(f16, 16) {
        paths.push(f16);
    }
    paths
        .into_iter()
        .flat_map(|path| {
            [Part::Q, Part::KV].map(|part| format!("{:?}", AttentionGrad::new(part, path)))
        })
        .collect()
}

/// A device without the workgroup memory a cooperative path's tiles need
/// correctly falls back, so the oracle must not require that path there.
#[test]
fn required_backward_paths_respect_workgroup_memory() {
    let f32 = CoopCaps {
        f16_tile: 0,
        f32_tile: 8,
        f16_attention_rows: 0,
    };
    let scalar = ["dQ-flash", "dQ-rowwise", "dKV-flash", "dKV-rowwise"];
    let short = required_backward_paths(f32, 18_623);
    assert!(scalar.iter().all(|&name| short.contains(name)));
    assert!(!short.contains("dQ-cooperative-f32") && !short.contains("dKV-cooperative-f32"));
    let enough = required_backward_paths(f32, 18_624);
    assert!(enough.contains("dQ-cooperative-f32") && enough.contains("dKV-cooperative-f32"));

    // The scaled F16 dK/dV tiles for a 16-wide head take 324·16 + 6656 bytes.
    let f16 = CoopCaps {
        f16_tile: 16,
        f32_tile: 0,
        f16_attention_rows: 0,
    };
    assert!(!required_backward_paths(f16, 11_839).contains("dKV-cooperative-f16"));
    assert!(required_backward_paths(f16, 11_840).contains("dQ-cooperative-f16"));
    assert!(required_backward_paths(CoopCaps::default(), 1 << 20).len() == 4);
}

fn attention_grads(shaders: &[ShaderEntry]) -> impl Iterator<Item = AttentionGrad> + '_ {
    shaders.iter().filter_map(|shader| match *shader {
        ShaderEntry::AttentionGrad(kernel) => Some(kernel),
        _ => None,
    })
}

/// The cooperative tiles a session built with `options` may use: the
/// device's, filtered by the session's policy.
fn session_caps(options: &gpu::Options) -> CoopCaps {
    let caps = meganeura::runtime::auto_tune(&gpu::shared_context(), 0).coop_caps;
    match options.coop {
        CoopPolicy::Disabled => CoopCaps::default(),
        CoopPolicy::NativeF32 => CoopCaps {
            f16_tile: 0,
            f16_attention_rows: 0,
            ..caps
        },
        _ => caps,
    }
}

#[test]
fn independent_backward_layouts() {
    let mut sweep = Sweep::default();
    let options = gpu::Options::default();
    for (kind, s) in [
        (Kind::Causal, shape(129, 129, 3, 1, 64)),
        (Kind::Window(19), shape(129, 129, 3, 1, 64)),
        (Kind::Mha { cross: true }, shape(33, 65, 3, 1, 80)),
    ] {
        let mut graph = backward_graph(kind, s);
        let mut outputs = graph.outputs().to_vec();
        for (id, cap, other_cap) in [(outputs[1], 4, 8), (outputs[2], 8, 4)] {
            graph.nodes_mut()[id as usize].attention_ept_cap = Some(cap);
            let node = graph.node(id).clone();
            let other = graph.add_raw_node(node.op, node.inputs, node.ty);
            graph.nodes_mut()[other as usize].attention_ept_cap = Some(other_cap);
            outputs.push(other);
        }
        graph.set_outputs(outputs);
        let feeds = random(&graph, 20261006);
        // Each session contains two layouts of each backward kernel at the
        // same head width. A pipeline key missing EPT silently mixes them up.
        sweep.inference(
            &format!("{kind:?} mixed backward layouts"),
            &graph,
            &feeds,
            &options,
        );
    }
    sweep.finish();
}

#[test]
fn causal_masks_forward() {
    // Block-causal's prefix ends halfway through each sequence, so flash
    // query tiles contain both causal-prefix and full-suffix rows.
    forward_sweep(&[Kind::Causal], SELF_SHAPES);
    forward_sweep(&[Kind::BlockCausal], MASK_SHAPES);

    // A cooperative-capable target selects a different forward shader by
    // default; disabling it keeps the scalar and ordinary flash paths in
    // the same generic f64-oracle sweep.
    let scalar = gpu::Options {
        coop: CoopPolicy::Disabled,
        ..Default::default()
    };
    forward_sweep_with_options(&[Kind::BlockCausal], MASK_SHAPES, &scalar);
}

#[test]
fn causal_forward_wide_heads() {
    // 512-wide heads: flash from 16 rows (tpq=16), scalar below.
    forward_sweep(
        &[Kind::Causal],
        &[shape(5, 5, 1, 1, 512), shape(17, 17, 2, 1, 512)],
    );
}

/// Other widths split into power-of-two lane groups with several elements
/// each (80 = 4 × 20 at the default cap, 72 = 4 × 18, 20 = 1 × 20); the
/// one-query kernel pads its lanes to the next power of two. The shapes
/// reach both forward kernels and both backward kernels.
#[test]
fn non_power_of_two_heads() {
    let shapes = [
        shape(9, 9, 2, 1, 80),
        shape(70, 70, 2, 1, 80),
        shape(40, 40, 3, 1, 96),
        shape(130, 130, 2, 2, 72),
        shape(300, 300, 1, 1, 20),
    ];
    forward_sweep(&[Kind::Causal, Kind::Window(5), Kind::Full], &shapes);
    backward_sweep(&[Kind::Causal, Kind::Mha { cross: true }], &shapes);
}

#[test]
fn sliding_window_forward() {
    let shapes = [
        shape(1, 1, 2, 1, 64),
        shape(13, 13, 4, 2, 64),
        shape(33, 33, 2, 1, 256),
        shape(130, 130, 2, 1, 64),
        shape(260, 260, 2, 2, 32),
    ];
    forward_sweep(
        &[
            Kind::Window(1),
            Kind::Window(3),
            Kind::Window(8),
            Kind::Window(1000),
        ],
        &shapes,
    );
}

#[test]
fn full_forward() {
    forward_sweep(&[Kind::Full], MASK_SHAPES);
}

/// `full_attention` and `cross_attention` lower exactly as
/// `multi_head_attn`'s self and cross forms (checked on the host by
/// `attention_wrappers_build_identical_plans`), so the shape sweeps run one
/// wrapper; these cases keep the general builder's own wiring on the GPU.
#[test]
fn multi_head_wrapper() {
    let cases = [
        (Kind::Mha { cross: false }, shape(130, 130, 2, 1, 64)),
        (Kind::Mha { cross: true }, shape(5, 129, 3, 1, 64)),
    ];
    let mut sweep = Sweep::default();
    let options = gpu::Options::default();
    for (n, (kind, s)) in cases.into_iter().enumerate() {
        let g = forward_graph(kind, s);
        sweep.inference(
            &format!("{kind:?} {s:?}"),
            &g,
            &random(&g, 500 + n as u64),
            &options,
        );
        let g = backward_graph(kind, s);
        let feeds = random(&g, 600 + n as u64);
        sweep.inference(&format!("{kind:?} backward {s:?}"), &g, &feeds, &options);
    }
    sweep.finish();
}

#[test]
fn cross_forward() {
    let shapes = [
        shape(1, 7, 2, 1, 64),
        shape(5, 1, 2, 2, 64),
        shape(7, 300, 2, 1, 64),  // scalar forward, long KV
        shape(40, 19, 2, 1, 256), // flash forward, KV tail of 3
        shape(130, 9, 4, 2, 64),  // flash forward, one KV tile plus tail
        shape(257, 20, 2, 1, 32), // flash tpq=1
    ];
    forward_sweep(&[Kind::Cross], &shapes);
}

#[test]
fn rope_forward() {
    forward_sweep(
        &[Kind::Rope(10_000.0)],
        &[
            shape(1, 1, 2, 1, 64),
            shape(13, 13, 4, 2, 64),
            shape(33, 33, 2, 1, 256),
        ],
    );
}

#[test]
fn causal_backward() {
    backward_sweep(&[Kind::Causal], SELF_SHAPES);
}

#[test]
fn sliding_window_backward() {
    backward_sweep(
        &[Kind::Window(1), Kind::Window(5)],
        &[
            shape(13, 13, 4, 2, 64),
            shape(33, 33, 2, 1, 256),
            shape(130, 130, 2, 1, 64),
            shape(260, 260, 2, 2, 32),
        ],
    );
}

#[test]
fn full_backward() {
    backward_sweep(&[Kind::Full], MASK_SHAPES);
}

#[test]
fn cross_backward() {
    let shapes = [
        shape(1, 7, 2, 1, 64),
        shape(5, 1, 2, 2, 64),
        shape(40, 9, 2, 1, 256),  // flash dQ, scalar dK/dV
        shape(5, 40, 2, 1, 256),  // scalar dQ, flash dK/dV
        shape(5, 129, 3, 1, 64),  // grouped dK/dV, partial query and key tiles
        shape(7, 300, 2, 2, 32),  // scalar dQ, flash dK/dV with tpq=1
        shape(257, 20, 4, 1, 32), // flash dQ tpq=1, scalar dK/dV
    ];
    backward_sweep(&[Kind::Cross], &shapes);
}

#[test]
fn rope_backward() {
    backward_sweep(
        &[Kind::Rope(10_000.0)],
        &[shape(13, 13, 4, 2, 64), shape(33, 33, 2, 1, 256)],
    );
}

/// The differentiable attention ops, small enough for finite differences.
const TRAINABLE: &[(Kind, Shape)] = &[
    (Kind::Causal, shape(5, 5, 2, 1, 4)),
    (Kind::Window(2), shape(6, 6, 2, 2, 4)),
    (Kind::Full, shape(5, 5, 4, 2, 2)),
    (Kind::Mha { cross: false }, shape(4, 4, 2, 1, 4)),
    (Kind::Mha { cross: true }, shape(3, 6, 2, 1, 4)),
    (Kind::Rope(100.0), shape(5, 5, 2, 1, 4)),
];

#[test]
fn attention_autodiff() {
    let mut sweep = Sweep::default();
    for (n, &(kind, s)) in TRAINABLE.iter().enumerate() {
        let g = training_graph(kind, s);
        let feeds = random(&g, 300 + n as u64);
        sweep.autodiff(&format!("{kind:?} {s:?}"), &g, &feeds);
    }
    sweep.finish();
}

#[test]
fn attention_training() {
    let mut sweep = Sweep::default();
    // The same small graphs, then shapes on the flash backward kernels.
    let flash = [
        (Kind::Causal, shape(33, 33, 2, 1, 256)),
        (Kind::Window(4), shape(33, 33, 2, 1, 256)),
        (Kind::Mha { cross: true }, shape(40, 35, 2, 1, 256)),
        (Kind::Rope(10_000.0), shape(33, 33, 2, 1, 256)),
        (Kind::Causal, shape(70, 70, 2, 1, 80)),
    ];
    for (n, &(kind, s)) in TRAINABLE.iter().chain(&flash).enumerate() {
        let g = training_graph(kind, s);
        let feeds = random(&g, 400 + n as u64);
        sweep.training(&format!("{kind:?} {s:?}"), &g, &feeds);
    }
    sweep.finish();
}

fn cached_graph(s: Shape, window: Option<u32>) -> Graph {
    let mut g = Graph::new();
    let q = g.input("q", &[s.q, s.q_width()]);
    let k = g.input("k_cache", &[s.kv, s.kv_width()]);
    let v = g.input("v_cache", &[s.kv, s.kv_width()]);
    let pos = g.input_u32("kv_pos", &[1]);
    let o = match window {
        None => g.cached_attention(q, k, v, pos, s.heads, s.kv_heads, s.dim),
        Some(window) => {
            let valid = g.input_u32("valid_len", &[1]);
            g.cached_block_attention(q, k, v, pos, valid, s.heads, s.kv_heads, s.dim, window)
        }
    };
    g.set_outputs(vec![o]);
    g
}

#[test]
fn cached_attention() {
    // One 64-wide query: `cached_attention.wgsl`; otherwise the cached flash
    // kernel (32 queries per workgroup at width 64, 16 at 80 or 96).
    // Positions cover a partial first key tile, whole tiles plus a tail, and
    // the last cache row.
    let mut sweep = Sweep::default();
    let options = gpu::Options::default();
    for (n, &(queries, max_seq, kv_pos)) in [
        (1, 40, 0),
        (1, 40, 20),
        (1, 40, 39),
        (5, 40, 3),
        (33, 40, 26),
    ]
    .iter()
    .enumerate()
    {
        for (heads, kv_heads, dim) in [(2, 1, 64), (2, 2, 64), (2, 1, 80), (1, 1, 96)] {
            let s = shape(queries, max_seq, heads, kv_heads, dim);
            let g = cached_graph(s, None);
            let mut feeds = Feeds::new();
            feeds.set_u32("kv_pos", &[kv_pos]);
            feeds.fill_random(&g, 500 + n as u64, 1.5);
            sweep.inference(&format!("{s:?} kv_pos={kv_pos}"), &g, &feeds, &options);
        }
    }
    sweep.finish();
}

#[test]
fn cached_block_attention() {
    // Unsplit when block > 1 or max_seq <= 64; split-K + combine with
    // ceil(max_seq / 32) splits for single-row decode past 64 rows; forced
    // splits for blocks. Head widths cover 1..=8 values per lane. Rows past
    // `valid_len` are unspecified and must stay unwritten (NaN-poisoned).
    let mut sweep = Sweep::default();
    type Case = (usize, usize, u32, u32, u32, u32, u32, Option<u32>);
    let cases: &[Case] = &[
        // block, max_seq, head_dim, window, kv_pos, valid_len, heads/kv, splits
        (1, 40, 64, 0, 17, 1, 2, None),
        (1, 100, 64, 0, 90, 1, 2, None), // 4 splits
        (1, 100, 80, 7, 60, 1, 2, None), // split with window
        (1, 520, 4, 0, 500, 1, 1, None), // 16 splits
        (1, 70, 200, 0, 3, 1, 2, None),  // most splits empty
        (4, 30, 64, 0, 0, 4, 2, None),
        (4, 30, 64, 0, 9, 2, 1, None), // two unspecified rows
        (4, 30, 64, 0, 9, 9, 2, None), // valid_len clamps to the block
        (5, 50, 100, 3, 20, 5, 2, None),
        (5, 50, 512, 0, 12, 4, 2, None),
        (3, 96, 64, 37, 50, 3, 2, Some(4)), // forced split on a block
        (3, 96, 80, 0, 7, 2, 2, Some(16)),
    ];
    for (n, &(block, max_seq, dim, window, kv_pos, valid_len, ratio, splits)) in
        cases.iter().enumerate()
    {
        let s = shape(block, max_seq, 2, 2 / ratio, dim);
        let g = cached_graph(s, Some(window));
        let mut feeds = Feeds::new();
        feeds.set_u32("kv_pos", &[kv_pos]);
        feeds.set_u32("valid_len", &[valid_len]);
        feeds.fill_random(&g, 600 + n as u64, 1.5);
        let mut options = gpu::Options::default();
        options.compile.cached_attention_splits = splits;
        sweep.inference(
            &format!(
                "{s:?} window={window} kv_pos={kv_pos} valid_len={valid_len} splits={splits:?}"
            ),
            &g,
            &feeds,
            &options,
        );
    }
    sweep.finish();
}

#[test]
fn cached_block_attention_masks_the_tail() {
    // A partial last key tile must neither read past the live keys nor let
    // a masked slot touch the result. Rows past the last live key are NaN in
    // both caches, and the last live value row holds +inf in one element per
    // head: the last query row must return exactly +inf there (a masked slot
    // folded in with a zero weight would make it NaN) and stay finite
    // elsewhere. Covers the unsplit kernel, automatic and forced splits, and
    // a window.
    let mut sweep = Sweep::default();
    type Case = (usize, usize, u32, u32, u32, u32, Option<u32>);
    let cases: &[Case] = &[
        // block, max_seq, head_dim, window, kv_pos, valid_len, splits
        (1, 40, 64, 0, 17, 1, None),
        (1, 100, 64, 0, 90, 1, None), // 4 splits
        (1, 100, 80, 7, 60, 1, None), // split with window
        (4, 30, 64, 0, 9, 4, None),
        (5, 50, 100, 3, 20, 5, None),
        (3, 96, 64, 37, 50, 3, Some(4)), // forced split on a block
    ];
    for (n, &(block, max_seq, dim, window, kv_pos, valid_len, splits)) in cases.iter().enumerate() {
        let s = shape(block, max_seq, 2, 1, dim);
        let g = cached_graph(s, Some(window));
        let mut feeds = Feeds::new();
        feeds.set_u32("kv_pos", &[kv_pos]);
        feeds.set_u32("valid_len", &[valid_len]);
        feeds.fill_random(&g, 650 + n as u64, 1.5);
        let width = s.kv_width();
        let last_live = (kv_pos + valid_len - 1) as usize;
        for name in ["k_cache", "v_cache"] {
            let mut data = feeds.f32(name).unwrap();
            data[(last_live + 1) * width..].fill(f32::NAN);
            if name == "v_cache" {
                for head in 0..s.kv_heads as usize {
                    data[last_live * width + head * dim as usize + 3] = f32::INFINITY;
                }
            }
            feeds.set(name, &data);
        }
        let mut options = gpu::Options::default();
        options.compile.cached_attention_splits = splits;
        sweep.inference(
            &format!(
                "{s:?} window={window} kv_pos={kv_pos} valid_len={valid_len} splits={splits:?}"
            ),
            &g,
            &feeds,
            &options,
        );
    }
    sweep.finish();
}

#[test]
fn chunked_relative_attention() {
    let mut sweep = Sweep::default();
    let options = gpu::Options::default();
    for (n, &(seq, heads, dim, left, softcap)) in [
        (1, 2, 4, 2, 5.0f32),
        (9, 2, 4, 2, 5.0), // only the current key
        (9, 2, 4, 3, 5.0),
        (12, 1, 64, 5, 2.0), // tanh saturates
        (7, 2, 100, 4, 50.0),
        (6, 1, 512, 8, 10.0), // window longer than the sequence
    ]
    .iter()
    .enumerate()
    {
        let mut g = Graph::new();
        let width = (heads * dim) as usize;
        let q = g.input("q", &[seq, width]);
        let k = g.input("k", &[seq, width]);
        let v = g.input("v", &[seq, width]);
        let rel = g.input("relative_k", &[left as usize, width]);
        let o = g.chunked_relative_attention(q, k, v, rel, heads, dim, left, softcap);
        g.set_outputs(vec![o]);
        let feeds = random(&g, 700 + n as u64);
        sweep.inference(
            &format!("seq={seq} heads={heads} head_dim={dim} left={left} softcap={softcap}"),
            &g,
            &feeds,
            &options,
        );
    }
    sweep.finish();
}
