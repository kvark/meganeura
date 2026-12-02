//! Kernel families: interchangeable implementations of one computation.
//!
//! A family owns everything that varies between its implementations, so a
//! new specialization is a new variant here rather than a new shader entry
//! threaded through every table in the compiler and runtime:
//!
//! - the variants, in order of preference, with the last a fallback that
//!   admits every problem the family accepts;
//! - what each variant admits on a given target, stated as a reason when it
//!   declines;
//! - its geometry, generated module, binding layout and required
//!   capabilities.
//!
//! The rest of the crate sees one shader entry per family and asks the
//! family about the variant it carries. Selection picks the first variant
//! a problem admits, so a specialized path only ever replaces a fallback
//! that computes the same thing, and the tests can run every admitted
//! variant against the same reference.

pub(crate) mod attention;
pub mod attention_grad;
pub(crate) mod conv;
pub(crate) mod gemv;
pub mod matmul;
pub(crate) mod occupancy;
pub(crate) mod winograd;

/// Why a variant declined a problem.
pub(crate) type Rejection = &'static str;

/// A family's variants and their admission rules.
pub(crate) trait Family: Copy + Eq + std::fmt::Debug + 'static {
    /// What one dispatch computes: shapes and per-node pins.
    type Problem: std::fmt::Debug;
    /// What the device and compile options allow.
    type Target: std::fmt::Debug;
    /// Every variant, most preferred first. The last is the fallback.
    const PREFERENCE: &'static [Self];

    /// Whether this variant computes `problem` on `target`, and if not, why.
    fn admits(self, problem: &Self::Problem, target: &Self::Target) -> Result<(), Rejection>;

    /// A variant `target` asks to try before the usual order, as a test
    /// pinning each variant in turn does. It is still subject to
    /// [`Family::admits`].
    fn preferred(_target: &Self::Target) -> Option<Self> {
        None
    }

    /// Output rows and columns that one workgroup of this variant covers
    /// for a problem like `problem` on `target`, or `None` where the target
    /// has no such kernel. The [`sweep`] places its problems around
    /// multiples of it, so a variant is tested at its own tile edges as
    /// soon as it states them.
    #[cfg_attr(not(test), allow(dead_code))]
    fn tile(self, problem: &Self::Problem, target: &Self::Target) -> Option<[u32; 2]>;
}

/// The variant [`select`] picked, and the reasons every preferred variant
/// declined.
#[derive(Debug)]
pub(crate) struct Selection<F> {
    pub chosen: F,
    /// Read by tests, which check that each variant declines for the
    /// reason it states.
    #[cfg_attr(not(test), allow(dead_code))]
    pub declined: Vec<(F, Rejection)>,
}

/// The most preferred variant of `F` that admits `problem` on `target`.
///
/// Panics when none does. The fallback declines only problems no variant
/// can run: shapes the graph builders refuse, or launches beyond the
/// portable dispatch limit that the preferred tilings stay within.
pub(crate) fn select<F: Family>(problem: &F::Problem, target: &F::Target) -> Selection<F> {
    let mut declined = Vec::new();
    let preferred = F::preferred(target);
    let rest = F::PREFERENCE.iter().filter(|&&v| Some(v) != preferred);
    for &variant in preferred.iter().chain(rest) {
        match variant.admits(problem, target) {
            Ok(()) => {
                if !declined.is_empty() {
                    log::debug!("{variant:?} for {problem:?}; declined {declined:?}");
                }
                return Selection {
                    chosen: variant,
                    declined,
                };
            }
            Err(reason) => declined.push((variant, reason)),
        }
    }
    panic!("no kernel admits {problem:?} on {target:?}: {declined:?}")
}

/// Every variant of a family against the `f64` reference, at extents that
/// straddle its tiles.
///
/// The variants and their tiles come from the family, so one added to
/// [`Family::PREFERENCE`] is run without a test being written for it. Each
/// variant is preferred in turn and runs wherever it admits the problem. A
/// variant the device lacks, and a problem a variant declines, are printed
/// with the reason the family states.
#[cfg(test)]
pub(crate) mod sweep {
    use super::Family;
    use crate::compile::Dispatch;
    use crate::reference::{Feeds, gpu};
    use crate::{Graph, Mode, Session, graph::Op};

    /// What a family supplies so that each of its variants can be built,
    /// preferred and recognized in a session.
    pub(crate) trait Swept: Family {
        /// What sets one problem apart from another of the same extents: a
        /// product's layout, a convolution's window.
        type Kind: Copy + std::fmt::Debug + 'static;
        /// Every kind the family computes.
        const KINDS: &'static [Self::Kind];

        /// A graph whose one dispatch of the family computes `kind` over
        /// `rows` by `columns` outputs, each reduced from `depth` terms.
        fn graph(kind: Self::Kind, extents: [u32; 3]) -> Graph;
        /// The problem that graph compiles to. Should the two ever differ
        /// in what a variant admits, the sweep fails on the variant the
        /// session ran.
        fn problem(kind: Self::Kind, extents: [u32; 3]) -> Self::Problem;
        /// Ask sessions built with `options` to try `self` first.
        fn prefer(self, options: &mut gpu::Options);
        /// What a session built with `options` allows, with `self`
        /// preferred; `session` was built with the defaults.
        fn target(self, session: &Session, options: &gpu::Options) -> Self::Target;
        /// For a lowered `dispatch` of the family, the variant whose kernel
        /// it runs, or `None` when a later pass replaced the family's choice
        /// with a kernel of its own.
        fn ran(dispatch: &Dispatch) -> Option<Option<Self>>;
    }

    /// What a sweep supplies so that each variant of `F` can be built,
    /// preferred, recognized in a session, and checked for expected dispatch
    /// properties (such as fused prologues/epilogues surviving lowering).
    pub(crate) trait Case<F: Family> {
        /// What sets one problem apart from another of the same extents: a
        /// product's layout, a convolution's window, or a fusion pattern.
        type Kind: Copy + std::fmt::Debug + 'static;
        /// Every kind the sweep tests.
        const KINDS: &'static [Self::Kind];

        /// A graph whose one dispatch of the family computes `kind` over
        /// `rows` by `columns` outputs, each reduced from `depth` terms.
        fn graph(kind: Self::Kind, extents: [u32; 3]) -> Graph;
        /// The problem that graph compiles to. Should the two ever differ
        /// in what a variant admits, the sweep fails on the variant the
        /// session ran.
        fn problem(kind: Self::Kind, extents: [u32; 3]) -> F::Problem;
        /// Ask sessions built with `options` to try `variant` first.
        fn prefer(variant: F, options: &mut gpu::Options);
        /// What a session built with `options` allows, with `variant`
        /// preferred; `session` was built with the defaults.
        fn target(variant: F, session: &Session, options: &gpu::Options) -> F::Target;
        /// For a lowered `dispatch` of the family, the variant whose kernel
        /// it runs, or `None` when a later pass replaced the family's choice
        /// with a kernel of its own.
        fn ran(dispatch: &Dispatch) -> Option<Option<F>>;

        /// Whether `variant` is applicable to `kind` at all (e.g. a late norm
        /// prologue that only attaches to cooperative paths).
        fn admits_variant(_variant: F, _kind: Self::Kind) -> Result<(), &'static str> {
            Ok(())
        }

        /// Whether `extents` is valid for `kind` (e.g. `N` divisible by a
        /// pairwise stage's `head_dim`).
        fn admits_extents(_kind: Self::Kind, _extents: [u32; 3]) -> Result<(), &'static str> {
            Ok(())
        }

        /// Whether to also run a ragged tile-edge case after the whole-tile
        /// case for `(variant, kind)`. Defaults to `true`.
        fn test_tail(_variant: F, _kind: Self::Kind) -> bool {
            true
        }

        /// Feeds for `graph`. Defaults to exact multiples of 1/64 for floats
        /// and bounded indices for `U32` inputs.
        fn feeds(_kind: Self::Kind, graph: &Graph) -> Feeds {
            default_feeds(graph)
        }

        /// Adjust per-case options (e.g. f16-input tolerance for cooperative
        /// tiles staging an irrational prologue output).
        fn adjust_options(
            _variant: F,
            _kind: Self::Kind,
            _target: &F::Target,
            _options: &mut gpu::Options,
        ) {
        }

        /// Extra verification on the lowered dispatch and plan that ran (e.g.
        /// checking that a fused prologue or epilogue survived lowering and
        /// no unfused auxiliary dispatches remained).
        fn verify_dispatch(
            _variant: F,
            _kind: Self::Kind,
            _dispatch: &Dispatch,
            _plan: &crate::compile::ExecutionPlan,
        ) -> Result<(), String> {
            Ok(())
        }
    }

    impl<F: Swept> Case<F> for F {
        type Kind = F::Kind;
        const KINDS: &'static [Self::Kind] = F::KINDS;

        fn graph(kind: Self::Kind, extents: [u32; 3]) -> Graph {
            F::graph(kind, extents)
        }
        fn problem(kind: Self::Kind, extents: [u32; 3]) -> F::Problem {
            F::problem(kind, extents)
        }
        fn prefer(variant: F, options: &mut gpu::Options) {
            variant.prefer(options)
        }
        fn target(variant: F, session: &Session, options: &gpu::Options) -> F::Target {
            variant.target(session, options)
        }
        fn ran(dispatch: &Dispatch) -> Option<Option<F>> {
            F::ran(dispatch)
        }
    }

    /// Tiles along each axis to try, smallest first. A variant with an
    /// occupancy floor first admits a problem at one of the larger ones.
    const SCALES: [u32; 7] = [1, 2, 4, 6, 8, 12, 16];

    /// Extents of the problem a variant is asked its tile for.
    const SEED: [u32; 3] = [64, 64, 16];

    /// The extents of `scale` whole tiles a side, and ragged ones around
    /// them: one past both edges, one short of both, half a tile past both,
    /// and one row past. The kernels read 16 or 32 terms of a reduction at a
    /// time. The reduction lengths are one such stage for whole tiles, one
    /// term past the longer stage, one short of and one past the shorter,
    /// and the fewest a vector load takes where only a row is added.
    fn lattice([rows, columns]: [u32; 2], scale: u32) -> ([u32; 3], Vec<[u32; 3]>) {
        let (m, n) = (scale * rows, scale * columns);
        let mut ragged = vec![
            [m + 1, n + 1, 33],
            [m - 1, n - 1, 15],
            [m + rows / 2, n + columns / 2, 17],
            [m + 1, n, 4],
        ];
        // A one-row tile has nothing short of it, and no half.
        ragged.retain(|&[rows, columns, _]| rows * columns != 0 && [rows, columns] != [m, n]);
        ([m, n, 16], ragged)
    }

    /// Operands every kernel reads exactly, f16 tiles included: multiples of
    /// 1/64 between -31/64 and 31/64.
    pub(crate) fn default_feeds(graph: &Graph) -> Feeds {
        let mut feeds = Feeds::new();
        for node in graph.nodes() {
            if let Op::Parameter { ref name } | Op::Input { ref name } = node.op {
                if node.ty.dtype == crate::graph::DType::U32 {
                    let values: Vec<u32> = (0..node.ty.num_elements())
                        .map(|i| ((i * 7 + 3) % 16) as u32)
                        .collect();
                    feeds.set_u32(name, &values);
                } else {
                    let seed = 17 + 6 * node.id as usize;
                    let values: Vec<f32> = (0..node.ty.num_elements())
                        .map(|i| ((i * seed) % 63) as f32 / 64.0 - 31.0 / 64.0)
                        .collect();
                    feeds.set(name, &values);
                }
            }
        }
        feeds
    }

    /// Run the sweep for `F` on the shared device.
    ///
    /// Each variant runs each kind at the first scale where it takes whole
    /// tiles, and at the first ragged extents it admits there. The ragged
    /// extents are tried from a different one for each kind, so that
    /// between them the kinds cover every edge.
    pub(crate) fn run<F: Swept>() {
        run_cases::<F, F>();
    }

    /// Run a [`Case`] sweep for family `F` on the shared device.
    pub(crate) fn run_cases<F: Family, C: Case<F>>() {
        let defaults = gpu::Options::default();
        // Any session of these options states what the device allows.
        let probe = gpu::session(&C::graph(C::KINDS[0], SEED), &defaults, Mode::Inference);
        let mut idle = Vec::new();
        for &variant in F::PREFERENCE {
            let mut options = defaults.clone();
            C::prefer(variant, &mut options);
            let target = C::target(variant, &probe, &options);
            let admits = |kind, extents| {
                C::admits_variant(variant, kind)?;
                C::admits_extents(kind, extents)?;
                variant.admits(&C::problem(kind, extents), &target)
            };
            let mut checks = None;
            for (index, &kind) in C::KINDS.iter().enumerate() {
                let Some(tile) = variant.tile(&C::problem(kind, SEED), &target) else {
                    continue;
                };
                let checks = checks.get_or_insert(0);
                let mut reason = "";
                let whole = SCALES.into_iter().find_map(|scale| {
                    let (exact, ragged) = lattice(tile, scale);
                    match admits(kind, exact) {
                        Ok(()) => Some((exact, ragged)),
                        Err(declined) => {
                            reason = declined;
                            None
                        }
                    }
                });
                let Some((exact, mut ragged)) = whole else {
                    println!("{variant:?} {kind:?}: declined, {reason}");
                    continue;
                };
                let tail = if C::test_tail(variant, kind) {
                    let first = index % ragged.len();
                    ragged.rotate_left(first);
                    ragged.into_iter().find(|&extents| {
                        admits(kind, extents)
                            .map_err(|reason| {
                                println!("{variant:?} {kind:?} {extents:?}: declined, {reason}")
                            })
                            .is_ok()
                    })
                } else {
                    None
                };
                let mut case_options = options.clone();
                C::adjust_options(variant, kind, &target, &mut case_options);
                for extents in [exact].into_iter().chain(tail) {
                    let what = format!("{variant:?} {kind:?} {extents:?}");
                    let graph = C::graph(kind, extents);
                    let (report, session) = {
                        let _gpu_guard =
                            gpu::timing_gate().read().unwrap_or_else(|e| e.into_inner());
                        gpu::run_inference(&graph, &C::feeds(kind, &graph), &case_options)
                            .unwrap_or_else(|error| panic!("{what}: {error}"))
                    };
                    report.assert_passed(&what);
                    let ran: Vec<_> = session
                        .plan()
                        .dispatches
                        .iter()
                        .filter_map(|d| C::ran(d).map(|r| (d, r)))
                        .collect();
                    match ran[..] {
                        [(dispatch, Some(ran))] if ran == variant => {
                            C::verify_dispatch(variant, kind, dispatch, session.plan())
                                .unwrap_or_else(|err| panic!("{what}: {err}"));
                            *checks += 1;
                        }
                        // The result above still had to match, and any fusion
                        // invariants must still hold on the replacement kernel.
                        [(dispatch, None)] => {
                            C::verify_dispatch(variant, kind, dispatch, session.plan())
                                .unwrap_or_else(|err| panic!("{what}: {err}"));
                            println!("{what}: a later pass replaced the kernel");
                        }
                        _ => {
                            let kinds: Vec<_> = ran.iter().map(|&(_, r)| r).collect();
                            panic!("{what}: admitted and preferred, yet the session ran {kinds:?}")
                        }
                    }
                }
            }
            match checks {
                Some(0) => idle.push(variant),
                Some(checks) => println!("{variant:?}: {checks} problems match the reference"),
                None => println!("{variant:?}: the device has no such kernel"),
            }
        }
        assert!(
            idle.is_empty(),
            "variants the device has that ran nowhere: {idle:?}"
        );
    }
}
