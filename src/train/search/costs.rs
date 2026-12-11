//! Measures [`KernelCosts`] on a device: a step of its own, apart from any
//! search, that races every candidate kernel on a fixed set of products and
//! fits each kernel's constants to its times.

use super::{fill_matrix_candidates, gathered};
use crate::{
    CoopPolicy, DType, Graph, Mode, Session, SessionConfig, codegen, compile,
    graph::MatmulImpl,
    kernels, runtime,
    tune::{KernelCost, KernelCosts, MatmulTile, TuneCalibration, TuneDecision, TuneOptions},
};
use std::{
    hint,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

/// K steps of a workgroup, workgroups and milliseconds of one timed dispatch.
type Sample = [f64; 3];
/// The timings of each kernel and multiply type, in the order first raced.
type Samples = Vec<((MatmulTile, Option<DType>), Vec<Sample>)>;

fn add(samples: &mut Samples, key: (MatmulTile, Option<DType>), sample: Sample) {
    match samples.iter_mut().find(|kernel| kernel.0 == key) {
        Some(kernel) => kernel.1.push(sample),
        None => samples.push((key, vec![sample])),
    }
}

/// A product and the forms of it that are raced.
struct Product {
    graph: Graph,
    /// As a session lowers it, and without cooperative matrices.
    untyped: bool,
    /// With the reduced-precision operands a measured search tries.
    typed: bool,
}

/// The products raced. A kernel's constants need its times on both sides of
/// the workgroup count that fills the device and over short and long K, so
/// dense outputs go from 1 to 2048 rows and 32 to 4096 columns at two
/// depths, and convolutions cover the image sizes and channel counts of
/// vision models. Typed kernels are raced at two of the row counts, also in
/// the form a search extracts to split a long K over workgroups.
fn products() -> Vec<Product> {
    let dense = |m, k, n, splits| {
        let mut graph = Graph::new();
        let x = graph.input("x", &[m, k]);
        let w = graph.parameter("w", &[k, n]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        if splits > 1 {
            graph.nodes_mut()[y as usize].matmul_impl = Some(MatmulImpl {
                shape: codegen::ScalarMatmulShape {
                    tile_size: 32,
                    tile_n: 0,
                    k_stage: 16,
                    interleave_columns: false,
                    unroll_k: false,
                    vector_fragments: false,
                },
                splits,
            });
        }
        graph
    };
    let mut products = Vec::new();
    for k in [64, 512, 2048] {
        for m in [1, 32, 128, 512, 2048] {
            for n in (5..=12).map(|bits| 1usize << bits) {
                let typed = matches!(m, 32 | 512);
                if k != 512 {
                    products.push(Product {
                        graph: dense(m, k, n, 1),
                        untyped: true,
                        typed,
                    });
                }
                if k != 64 && typed {
                    products.push(Product {
                        graph: dense(m, k, n, 4),
                        untyped: false,
                        typed,
                    });
                }
            }
        }
    }
    for (index, side) in [7u32, 14, 28, 56, 112].into_iter().enumerate() {
        for (cin, cout) in [(16, 256), (128, 32), (128, 512), (1024, 128)] {
            for (kernel, stride, batch) in [(1, 1, 1), (3, 1, 1), (1, 2, 4), (3, 2, 4)] {
                // Half of the combinations, different ones at each image size.
                if (index + (cin + cout + kernel + stride) as usize) % 2 == 1 {
                    continue;
                }
                let mut graph = Graph::new();
                let x = graph.input("x", &[(batch * cin * side * side) as usize]);
                let w = graph.parameter("w", &[(cout * cin * kernel * kernel) as usize]);
                let y = graph.conv2d(
                    x,
                    w,
                    batch,
                    cin,
                    side,
                    side,
                    cout,
                    kernel,
                    kernel,
                    stride,
                    kernel / 2,
                );
                graph.set_outputs(vec![y]);
                products.push(Product {
                    graph,
                    untyped: true,
                    typed: false,
                });
            }
        }
    }
    products
}

/// Races every class of `session` unscreened and adds what was timed.
fn race(session: &mut Session, max_time: Duration, samples: &mut Samples) {
    let options = TuneOptions {
        max_classes: usize::MAX,
        max_scratch_bytes: 1 << 30,
        max_time,
        calibration: TuneCalibration::Off,
        ..Default::default()
    };
    let Ok(report) = session.tune_with(options) else {
        return;
    };
    for race in report.races.iter().filter(|race| race.complete) {
        let class = &race.class;
        let challengers = report
            .outcomes
            .iter()
            .filter(|outcome| {
                outcome.class == *class
                    && outcome.failure.is_none()
                    && outcome.decision != TuneDecision::InvalidOutput
            })
            .filter_map(|outcome| Some((outcome.candidate, outcome.candidate_median_ms?)));
        let first = race.incumbent_ms.map(|ms| (race.initial, ms));
        for (tile, ms) in first.into_iter().chain(challengers) {
            let Some(grid) = tile.try_workgroups(class) else {
                continue;
            };
            let workgroups: f64 = grid.iter().map(|&count| f64::from(count)).product();
            let steps = f64::from(class.k) / f64::from(tile.partitions().unwrap_or(1).max(1));
            let multiply = class.matrix_types.map(|types| types.multiply);
            add(samples, (tile.costed(), multiply), [steps, workgroups, ms]);
        }
    }
}

/// A workgroup's fixed part, in K steps, and the workgroup counts that fill a
/// device: the values a fit chooses from.
const FIXED_STEPS: [f64; 15] = [
    0.0, 4.0, 8.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 1024.0,
];
fn knees() -> impl Iterator<Item = f64> {
    (-12..=144).map(|sixth| 2f64.powf(f64::from(sixth) / 6.0))
}

/// The constants of one kernel that leave the least squared error of the
/// logarithm of its times, and that error.
fn fit(samples: &[Sample], dispatch_ms: f64) -> ([f64; 3], f64) {
    let mut best = ([0.0; 3], f64::INFINITY);
    for fixed in FIXED_STEPS {
        // The logarithm of the time of one K step, were the device never full.
        let step: Vec<f64> = samples
            .iter()
            .map(|&[steps, _, ms]| ((ms - dispatch_ms).max(1e-5) / (steps + fixed)).ln())
            .collect();
        for knee in knees() {
            let rest: Vec<f64> = samples
                .iter()
                .zip(&step)
                .map(|(&[_, workgroups, _], step)| {
                    step - 0.25 * (workgroups / knee).powi(4).ln_1p()
                })
                .collect();
            let mean = rest.iter().sum::<f64>() / rest.len() as f64;
            let error: f64 = rest.iter().map(|value| (value - mean).powi(2)).sum();
            if error < best.1 - 1e-12 {
                best = ([mean.exp(), fixed, knee], error);
            }
        }
    }
    best
}

/// Constants for every kernel timed often enough, with the time of a
/// dispatch itself that fits all of them best.
fn fit_timed(samples: &Samples) -> KernelCosts {
    let timed = || samples.iter().filter(|kernel| kernel.1.len() >= 4);
    (0..=10)
        .map(|micros| {
            let dispatch_ms = f64::from(micros) * 1e-3;
            let mut error = 0.0;
            let kernels = timed()
                .map(|&((tile, multiply), ref timed)| {
                    let ([step_ms, fixed_steps, knee_workgroups], kernel_error) =
                        fit(timed, dispatch_ms);
                    error += kernel_error;
                    let mut cost = KernelCost {
                        tile,
                        multiply,
                        step_ms,
                        fixed_steps,
                        knee_workgroups,
                        spread: 0.0,
                    };
                    let strayed = timed.iter().map(|&[steps, workgroups, ms]| {
                        (ms / cost.time(dispatch_ms, steps, workgroups))
                            .ln()
                            .powi(2)
                    });
                    cost.spread = (strayed.sum::<f64>() / timed.len() as f64).sqrt();
                    cost
                })
                .collect();
            let costs = KernelCosts {
                dispatch_ms,
                kernels,
            };
            (error, costs)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or_else(KernelCosts::default, |(_, costs)| costs)
}

/// [`fit_timed`], then again without the times that other work on the
/// machine held up: those over three times what the first constants give.
fn fit_all(samples: &Samples) -> KernelCosts {
    let first = fit_timed(samples);
    let kept = samples
        .iter()
        .map(|kernel| {
            let cost = first
                .kernels
                .iter()
                .find(|cost| (cost.tile, cost.multiply) == kernel.0);
            let timed = kernel.1.iter().copied().filter(|&[steps, workgroups, ms]| {
                cost.is_none_or(|cost| ms <= 3.0 * cost.time(first.dispatch_ms, steps, workgroups))
            });
            (kernel.0, timed.collect())
        })
        .collect();
    fit_timed(&kept)
}

impl KernelCosts {
    /// Measures the kernels of `gpu`, for [`TuneOptions::kernel_costs`].
    ///
    /// Every candidate kernel is raced on a fixed set of dense products and
    /// convolutions: as a session lowers them, without cooperative matrices,
    /// and for the dense ones with the reduced-precision operands and the
    /// K split that a measured search tries. No model and no search takes
    /// part, so the result holds for whatever is searched on this device and
    /// driver afterwards.
    ///
    /// It takes a minute or two, and several with a cold shader cache.
    /// Racing stops at `max_time`, and the kernels timed less than four
    /// times by then get no constants. Run it on a machine that is doing
    /// nothing else: a short hold-up is left out, but longer work on the
    /// device or the processor ends up in the constants. One processor
    /// thread is kept busy meanwhile.
    pub fn measure(gpu: &Arc<blade_graphics::Context>, max_time: Duration) -> Self {
        let start = Instant::now();
        // An idle processor sleeps while a sample runs, and its waking is
        // timed with the sample: a thread stays busy until this returns.
        let (_racing, raced) = mpsc::channel::<()>();
        thread::spawn(move || {
            while raced.try_recv() == Err(mpsc::TryRecvError::Empty) {
                hint::spin_loop();
            }
        });
        let capabilities = gpu.capabilities();
        let typed: Vec<(DType, bool)> = [DType::F16, DType::BF16]
            .into_iter()
            .filter(|&multiply| runtime::typed_matrix_supported(gpu, multiply))
            .filter_map(|multiply| {
                let shapes =
                    kernels::matmul::cooperative_shapes(&capabilities.cooperative_matrix, multiply);
                let shape = codegen::checked_cooperative_shape(shapes)?;
                Some((
                    multiply,
                    gathered(multiply, shape, capabilities.subgroup_size),
                ))
            })
            .collect();
        let cfg = SessionConfig {
            mode: Mode::Inference,
            ..Default::default()
        };
        let compiled = |graph: &Graph| {
            let target = super::super::compile_target(gpu, cfg.runtime.coop);
            let optimize = (cfg.optimize, cfg.skip_full_optimize);
            super::super::compile_for_target(graph, cfg.mode, &cfg.options, optimize, target).0
        };
        let session = |plan: compile::ExecutionPlan, coop| {
            let runtime = runtime::SessionOptions {
                coop,
                ..cfg.runtime.clone()
            };
            Session::with_context_opts(plan, gpu.clone(), runtime)
        };
        let products = products();
        debug_assert!(!products.len().is_multiple_of(37));
        let mut samples = Samples::new();
        // In an order that spreads sizes over time, should the time run out.
        for index in (0..products.len()).map(|index| index * 37 % products.len()) {
            let product = &products[index];
            let plan = compiled(&product.graph);
            let mut forms = Vec::new();
            if product.untyped {
                forms.push((plan.clone(), cfg.runtime.coop));
                forms.push((plan.clone(), CoopPolicy::Disabled));
            }
            for &(multiply, subgroup_tiles) in typed.iter().filter(|_| product.typed) {
                let mut form = plan.clone();
                if fill_matrix_candidates(&mut form, multiply, true, false, subgroup_tiles) > 0 {
                    forms.push((form, cfg.runtime.coop));
                }
            }
            let mut ordinary = None;
            for (form, coop) in forms {
                let Some(left) = max_time
                    .checked_sub(start.elapsed())
                    .filter(|left| !left.is_zero())
                else {
                    return fit_all(&samples);
                };
                let mut session = session(form, coop);
                // The second form only where it changes the kernels.
                if matches!(coop, CoopPolicy::Disabled) && ordinary.as_ref() == Some(session.plan())
                {
                    continue;
                }
                ordinary.get_or_insert_with(|| session.plan().clone());
                race(&mut session, left, &mut samples);
            }
        }
        fit_all(&samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_recovers_the_constants_of_a_kernel() {
        let truth = KernelCosts {
            dispatch_ms: 0.004,
            kernels: vec![KernelCost {
                tile: MatmulTile::Tile64,
                multiply: None,
                step_ms: 3e-5,
                fixed_steps: 48.0,
                knee_workgroups: 90.0,
                spread: 0.0,
            }],
        };
        let cost = truth.kernels[0];
        let mut samples = Samples::new();
        for steps in [64.0, 512.0, 2048.0] {
            for workgroups in [1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0] {
                let ms = cost.time(truth.dispatch_ms, steps, workgroups);
                add(&mut samples, (cost.tile, None), [steps, workgroups, ms]);
            }
        }
        // Held up by other work: left out of the constants.
        for workgroups in [4.0, 1024.0] {
            let ms = 12.0 * cost.time(truth.dispatch_ms, 64.0, workgroups);
            add(&mut samples, (cost.tile, None), [64.0, workgroups, ms]);
        }
        // Timed three times: too few for constants.
        samples.push(((MatmulTile::Tile32, None), vec![[64.0, 1.0, 0.01]; 3]));
        let fitted = fit_all(&samples);
        assert_eq!((fitted.dispatch_ms, fitted.kernels.len()), (0.004, 1));
        let found = fitted.kernels[0];
        assert_eq!((found.tile, found.fixed_steps), (cost.tile, 48.0));
        assert!((found.step_ms / cost.step_ms - 1.0).abs() < 0.02);
        assert!((found.knee_workgroups / cost.knee_workgroups - 1.0).abs() < 0.07);
        assert!(found.spread < 0.01);
    }

    /// A race leaves a timing of the class's first tile and of every
    /// challenger it measured.
    #[test]
    fn race_times_the_kernels_of_a_product() {
        let mut graph = Graph::new();
        let x = graph.input("x", &[256, 256]);
        let w = graph.parameter("w", &[256, 512]);
        let y = graph.matmul(x, w);
        graph.set_outputs(vec![y]);
        let options = runtime::SessionOptions {
            coop: CoopPolicy::Disabled,
            ..Default::default()
        };
        let gpu = crate::reference::gpu::shared_context();
        let mut session = Session::with_context_opts(compile::compile(&graph), gpu, options);
        let mut samples = Samples::new();
        race(&mut session, Duration::from_secs(60), &mut samples);
        assert!(samples.len() > 1);
        for &[steps, workgroups, ms] in samples.iter().flat_map(|kernel| &kernel.1) {
            assert!(steps > 0.0 && steps <= 256.0 && workgroups >= 1.0);
            assert!(ms.is_finite() && ms > 0.0);
        }
    }
}
