//! Graph optimization through bounded equality saturation. Ordinary construction
//! extracts a deterministic candidate; calibrated construction retains alternatives
//! until their complete implementations can be measured.
//!
//! In outlined mode, graphs over `SATURATION_CUTOFF` are split into segments:
//! repeated regions
//! (transformer layers, detected by `outline`) saturate one instance and
//! stamp the result into every instance; the remaining nodes are chunked
//! into windows under the cutoff. Every node therefore passes through
//! the e-graph exactly once. Cross-segment fusions are not discovered
//! (segment boundaries are opaque leaves) — the same limitation the
//! roadmap notes for block-boundary fusions.
//!
//! Node ids must be topologically ordered (inputs before consumers) for
//! the egglog encoding; graph builders and autodiff maintain this, and
//! `Graph::toposort` restores it after passes that append nodes.

use crate::graph::{Graph, Node, NodeId, Op, TensorType};
pub(crate) mod search;
use egglog::{Term, TermDag, TermId, ast::Literal, extract::Extractor};
use std::collections::{HashMap, HashSet};
use std::{fmt, time::Instant};

type StructuralIndex = HashMap<(&'static str, Vec<NodeId>, (bool, bool)), NodeId>;

/// Node-count ceiling for a single egglog saturation. Above this, the
/// graph is segmented (see module docs). Shared-parameter graphs create
/// large e-classes that make pattern matching superlinear: the SmolVLA
/// training graph (~750 nodes) takes minutes unsegmented.
pub(crate) const SATURATION_CUTOFF: usize = 300;

/// Rewrite strategy used by the graph optimizer.
///
/// Outlined saturation is the production strategy. Windowed and whole-graph
/// modes expose the region-boundary tradeoff for compiler diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OptimizeMode {
    /// Preserve the graph as written (apart from dead-code elimination).
    Off,
    /// Run equality saturation in fixed-size windows, without outlining.
    EgglogWindowed,
    /// Outline repeated regions, then saturate regions and residual windows.
    EgglogOutlined,
    /// Saturate the complete graph in one e-graph. This can scale poorly.
    EgglogWhole,
}

impl OptimizeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::EgglogWindowed => "egglog-windowed",
            Self::EgglogOutlined => "egglog-outlined",
            Self::EgglogWhole => "egglog-whole",
        }
    }
}

/// Objective used when extracting a representative from each e-class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExtractionCost {
    /// Minimize expression-tree nodes.
    AstSize,
    /// Minimize estimated tensor bytes read and written.
    TensorTraffic,
}

impl ExtractionCost {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AstSize => "ast-size",
            Self::TensorTraffic => "tensor-traffic",
        }
    }
}

/// Configuration for graph-rewrite ablations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OptimizeConfig {
    pub mode: OptimizeMode,
    pub extraction_cost: ExtractionCost,
    /// Maximum nodes in an outlined region or residual window.
    pub saturation_cutoff: usize,
    /// Skip the Conv2d-to-Winograd rewrite.
    ///
    /// The selection heuristic weighs channel counts only, so a workload
    /// with few channels over a large image sits near its boundary; this
    /// makes which side it should be on measurable without a rebuild.
    pub no_winograd: bool,
    /// Pack SwiGLU projections into one derived parameter buffer.
    #[serde(alias = "greedy_pack_swiglu")]
    pub pack_swiglu: bool,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            mode: OptimizeMode::EgglogOutlined,
            extraction_cost: ExtractionCost::TensorTraffic,
            saturation_cutoff: SATURATION_CUTOFF,
            no_winograd: false,
            pack_swiglu: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Logical tensor traffic for e-graph extraction: input bytes plus output
// bytes, not measured HBM transactions. This tree estimate ignores cache
// reuse, shared subexpressions, arithmetic and occupancy. It orders bounded
// exploration; measured construction compares the lowered implementations.
// ---------------------------------------------------------------------------

/// Cost model that prefers the expression with the least logical tensor traffic.
#[derive(Default, Debug, Clone)]
pub struct FusionCostModel {
    /// e-class value → tensor size in bytes.
    sizes: Option<std::sync::Arc<HashMap<egglog::Value, u64>>>,
}

impl FusionCostModel {
    /// Every non-leaf e-node costs one. Recursive folding therefore
    /// minimizes the extracted expression-tree size.
    pub fn ast_size() -> Self {
        Self { sizes: None }
    }

    /// Extraction cost is bytes read + bytes written, looked up per
    /// e-class from `sizes`.
    pub fn with_sizes(sizes: HashMap<egglog::Value, u64>) -> Self {
        Self {
            sizes: Some(std::sync::Arc::new(sizes)),
        }
    }
}

impl egglog::extract::CostModel<u64> for FusionCostModel {
    fn fold(&self, _head: &str, children_cost: &[u64], head_cost: u64) -> u64 {
        children_cost
            .iter()
            .fold(head_cost, |acc, c| acc.saturating_add(*c))
    }

    fn enode_cost(
        &self,
        _egraph: &egglog::EGraph,
        func: &egglog::Function,
        enode: &egglog::Enode<'_>,
    ) -> u64 {
        let name = func.name();
        // Leaves exist regardless; their bytes are charged to the ops
        // that read them.
        if name == "Leaf" {
            return 0;
        }
        let Some(sizes) = self.sizes.as_ref() else {
            return 1;
        };
        // Values are sort-local: an integer node id can have the same raw
        // value as an unrelated tensor e-class. Only Op arguments read tensors.
        if let Some(&out_bytes) = sizes.get(&enode.eclass) {
            let read = enode
                .children
                .iter()
                .zip(&func.func_type().input)
                .filter(|&(_, sort)| sort.name() == "Op")
                .filter_map(|(value, _)| sizes.get(value))
                .fold(0u64, |total, bytes| total.saturating_add(*bytes));
            return read.saturating_add(out_bytes);
        }
        // Unbound outputs use a structural fallback, with packed gated ops preferred.
        match matrix_family(name).unwrap_or(name) {
            "SwiGLUPacked" | "GeGLUPacked" | "SwiGLUPackedBT" | "GeGLUPackedBT" => 9,
            _ => 10,
        }
    }

    fn base_value_cost(
        &self,
        _egraph: &egglog::EGraph,
        _sort: &egglog::ArcSort,
        _value: egglog::Value,
    ) -> u64 {
        // Ints embedded in constructors are not tensors.
        0
    }
}

/// Report from the e-graph optimization pass.
pub struct OptimizeReport {
    /// Rewrite strategy used for this pass.
    pub mode: OptimizeMode,
    /// Extraction objective used for this pass.
    pub extraction_cost: ExtractionCost,
    /// The egglog program text of the first segment (for inspection).
    pub egglog_program: String,
    /// Number of e-classes after saturation (summed over segments).
    pub num_eclasses: usize,
    /// Number of e-nodes after saturation (summed over segments).
    pub num_enodes: usize,
    /// Which rewrite rules fired and how many times.
    pub rules_fired: Vec<(String, usize)>,
    /// Graph node count before optimization.
    pub nodes_before: usize,
    /// Graph node count after optimization (excluding Nop).
    pub nodes_after: usize,
    /// Fusions applied: list of (fusion_name, node_index) pairs.
    pub fusions_applied: Vec<(String, u32)>,
    /// Encoding, egglog parsing/saturation, extraction and e-graph statistics.
    pub egglog_time: std::time::Duration,
    /// Term stamping and dead-code elimination.
    pub extract_time: std::time::Duration,
    /// Repeated regions outlined for per-block saturation (0 when the
    /// whole graph fit under the saturation cutoff).
    pub outlined_regions: usize,
    /// Number of independent e-graph saturations.
    pub segments: usize,
    /// Largest segment passed to egglog.
    pub max_segment_nodes: usize,
    /// Roots or segments left unchanged because parsing/extraction failed.
    pub extraction_failures: usize,
}

impl OptimizeReport {
    /// An empty report, for code paths that skip optimization (e.g. a
    /// cache hit) but still need to return a report.
    pub fn empty() -> Self {
        Self {
            mode: OptimizeMode::Off,
            extraction_cost: ExtractionCost::TensorTraffic,
            egglog_program: String::new(),
            num_eclasses: 0,
            num_enodes: 0,
            rules_fired: Vec::new(),
            nodes_before: 0,
            nodes_after: 0,
            fusions_applied: Vec::new(),
            egglog_time: std::time::Duration::ZERO,
            extract_time: std::time::Duration::ZERO,
            outlined_regions: 0,
            segments: 0,
            max_segment_nodes: 0,
            extraction_failures: 0,
        }
    }
}

impl fmt::Display for OptimizeReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== Optimization Report ===")?;
        writeln!(
            f,
            "Mode: {} (cost: {}, segments: {}, max segment: {} nodes)",
            self.mode.as_str(),
            self.extraction_cost.as_str(),
            self.segments,
            self.max_segment_nodes,
        )?;
        writeln!(
            f,
            "Egglog saturation: {:.1}ms ({} e-classes, {} e-nodes{})",
            self.egglog_time.as_secs_f64() * 1000.0,
            self.num_eclasses,
            self.num_enodes,
            if self.outlined_regions > 0 {
                format!(", {} outlined region(s)", self.outlined_regions)
            } else {
                String::new()
            },
        )?;
        if !self.rules_fired.is_empty() {
            writeln!(f, "Rules fired:")?;
            for &(ref rule, count) in &self.rules_fired {
                writeln!(f, "  {}  x{}", rule, count)?;
            }
        }
        writeln!(
            f,
            "Graph: {} nodes -> {} active nodes ({} fused away)",
            self.nodes_before,
            self.nodes_after,
            self.nodes_before.saturating_sub(self.nodes_after),
        )?;
        if self.extraction_failures > 0 {
            writeln!(
                f,
                "Extraction failures: {} (affected roots left unchanged)",
                self.extraction_failures
            )?;
        }
        if !self.fusions_applied.is_empty() {
            write!(f, "Fusions:")?;
            for (i, &(ref name, node_idx)) in self.fusions_applied.iter().enumerate() {
                if i > 0 {
                    write!(f, ",")?;
                }
                write!(f, " {} @node{}", name, node_idx)?;
            }
            writeln!(f)?;
        }
        write!(
            f,
            "Extract time: {:.1}ms",
            self.extract_time.as_secs_f64() * 1000.0
        )
    }
}

/// Run e-graph optimization and return the rewritten graph.
pub fn optimize(graph: &Graph) -> Graph {
    let (graph, _report) = optimize_with_report(graph);
    graph
}

/// Like `optimize`, but also returns a detailed report for debugging.
pub fn optimize_with_report(graph: &Graph) -> (Graph, OptimizeReport) {
    optimize_with_config(graph, OptimizeConfig::default())
}

/// Optimize with an explicit strategy and extraction objective.
pub fn optimize_with_config(graph: &Graph, config: OptimizeConfig) -> (Graph, OptimizeReport) {
    optimize_owned_with_config(graph.deep_clone(), config)
}

/// Optimize an owned graph without first duplicating all node payloads.
///
/// Training uses this after autodiff, when the unoptimized graph has no
/// remaining consumer. The borrowed public API above retains its existing
/// behavior for callers that need to keep their source graph.
pub(crate) fn optimize_owned_with_config(
    graph: Graph,
    config: OptimizeConfig,
) -> (Graph, OptimizeReport) {
    match config.mode {
        OptimizeMode::Off => optimize_off(graph, config),
        OptimizeMode::EgglogWindowed | OptimizeMode::EgglogOutlined | OptimizeMode::EgglogWhole => {
            optimize_egglog(graph, config)
        }
    }
}

fn optimize_egglog(mut g: Graph, config: OptimizeConfig) -> (Graph, OptimizeReport) {
    let nodes_before = g.nodes().len();

    let segments = plan_segments(&g, config.mode, config.saturation_cutoff);
    let outlined_regions = segments.iter().filter(|s| s.shifts.len() > 1).count();
    let segment_count = segments.len();
    let max_segment_nodes = segments.iter().map(|s| s.ids.len()).max().unwrap_or(0);

    let mut index = build_structural_index(&g);
    let mut report = OptimizeReport {
        mode: config.mode,
        extraction_cost: config.extraction_cost,
        nodes_before,
        outlined_regions,
        segments: segment_count,
        max_segment_nodes,
        ..OptimizeReport::empty()
    };

    let mut uses = GraphUseInfo::of(&g);
    for (seg_idx, seg) in segments.iter().enumerate() {
        process_segment(&mut g, seg, &uses, &mut index, &mut report, config);
        if seg_idx + 1 < segments.len() {
            uses = GraphUseInfo::of(&g);
        }
    }

    let dce_start = Instant::now();
    sweep_dead_nodes(&mut g);
    report.extract_time += dce_start.elapsed();

    report.nodes_after = g
        .nodes()
        .iter()
        .filter(|n| !matches!(n.op, Op::Nop))
        .count();

    log::info!(
        "optimizer: {} fusions on {} nodes",
        report.fusions_applied.len(),
        report.nodes_after
    );
    for fusion in &report.fusions_applied {
        if let Some(entry) = report.rules_fired.iter_mut().find(|e| e.0 == fusion.0) {
            entry.1 += 1;
        } else {
            report.rules_fired.push((fusion.0.clone(), 1));
        }
    }
    for &(ref name, count) in &report.rules_fired {
        log::info!("  {}x {}", count, name);
    }

    (g.into_toposort(), report)
}

fn optimize_off(mut g: Graph, config: OptimizeConfig) -> (Graph, OptimizeReport) {
    let nodes_before = g.nodes().len();
    let start = Instant::now();
    sweep_dead_nodes(&mut g);
    let extract_time = start.elapsed();
    let nodes_after = g
        .nodes()
        .iter()
        .filter(|node| !matches!(node.op, Op::Nop))
        .count();
    (
        g.into_toposort(),
        OptimizeReport {
            mode: config.mode,
            extraction_cost: config.extraction_cost,
            egglog_program: String::new(),
            num_eclasses: 0,
            num_enodes: 0,
            rules_fired: Vec::new(),
            nodes_before,
            nodes_after,
            fusions_applied: Vec::new(),
            egglog_time: std::time::Duration::ZERO,
            extract_time,
            outlined_regions: 0,
            segments: 0,
            max_segment_nodes: 0,
            extraction_failures: 0,
        },
    )
}

fn pack_glu_matmul(
    graph: &mut Graph,
    h: NodeId,
    wg: NodeId,
    wu: NodeId,
    transposed: bool,
    requires_full_precision: bool,
    is_derivative: bool,
) -> Option<NodeId> {
    let (gate, up) = (graph.node(wg), graph.node(wu));
    let Op::Parameter {
        name: ref gate_name,
    } = gate.op
    else {
        return None;
    };
    let Op::Parameter { name: ref up_name } = up.op else {
        return None;
    };
    if gate.ty.shape.len() != 2
        || gate.ty.shape != up.ty.shape
        || gate.ty.dtype != up.ty.dtype
        || graph.node(h).ty.shape.len() != 2
        || (transposed
            && !matches!(
                gate.ty.dtype,
                crate::graph::DType::F32 | crate::graph::DType::F16
            ))
    {
        return None;
    }
    let (in_features, out_features) = if transposed {
        (gate.ty.shape[1], gate.ty.shape[0])
    } else {
        (gate.ty.shape[0], gate.ty.shape[1])
    };
    let dtype = gate.ty.dtype;
    let concat_name = format!(
        "{gate_name}+{up_name}{}",
        if transposed { ":rows" } else { "" }
    );
    let shape = if transposed {
        vec![2 * out_features, in_features]
    } else {
        vec![in_features, 2 * out_features]
    };
    graph.derived_params.push(crate::graph::DerivedParam {
        name: concat_name.clone(),
        sources: vec![
            (gate_name.clone(), out_features),
            (up_name.clone(), out_features),
        ],
        rows: shape[0],
        transform: if transposed {
            crate::graph::ParamTransform::VerticalConcat
        } else {
            crate::graph::ParamTransform::HorizontalConcat
        },
    });
    let concat_w = graph.add_raw_node_with_flags(
        Op::Parameter { name: concat_name },
        vec![],
        TensorType::new(shape, dtype),
        requires_full_precision,
        is_derivative,
    );
    let m = graph.node(h).ty.shape[0];
    Some(graph.add_raw_node_with_flags(
        if transposed { Op::MatMulBT } else { Op::MatMul },
        vec![h, concat_w],
        TensorType::f32(vec![m, 2 * out_features]),
        requires_full_precision,
        is_derivative,
    ))
}

/// Dump the whole-graph egglog program (for standalone debugging).
/// Requires topologically-ordered node ids, like `optimize` itself.
pub fn dump_egglog_program(graph: &Graph) -> String {
    let ids: Vec<usize> = graph
        .nodes()
        .iter()
        .filter(|n| !matches!(n.op, Op::Nop))
        .map(|n| n.id as usize)
        .collect();
    let seg = Segment {
        ids,
        shifts: vec![0],
    };
    let mut program = String::new();
    egglog_prelude(&mut program, true);
    let uses = GraphUseInfo::of(graph);
    program.push_str(&segment_program(graph, &seg, &uses, true).0);
    program
}

// ---------------------------------------------------------------------------
// Segmentation
// ---------------------------------------------------------------------------

/// A unit of saturation: the node ids of one encoded instance, plus the
/// id shift of every instance the extracted terms are stamped into.
/// Repeated regions have `shifts = [0, period, 2*period, ...]`; windows
/// (including a small whole graph) have `shifts = [0]`.
struct Segment {
    ids: Vec<usize>,
    shifts: Vec<usize>,
}

fn plan_segments(g: &Graph, mode: OptimizeMode, saturation_cutoff: usize) -> Vec<Segment> {
    let n = g.nodes().len();
    let active = g
        .nodes()
        .iter()
        .filter(|n| !matches!(n.op, Op::Nop))
        .count();
    let saturation_cutoff = if mode == OptimizeMode::EgglogWhole {
        n.max(1)
    } else {
        saturation_cutoff.max(1)
    };
    let mut segments = Vec::new();
    let mut covered = vec![false; n];
    if mode == OptimizeMode::EgglogOutlined && active > saturation_cutoff {
        for r in crate::outline::detect_repeated_regions(g) {
            if r.period > saturation_cutoff {
                continue;
            }
            for c in covered.iter_mut().skip(r.start).take(r.len()) {
                *c = true;
            }
            segments.push(Segment {
                ids: (r.start..r.start + r.period).collect(),
                shifts: (0..r.count).map(|k| k * r.period).collect(),
            });
        }
    }
    // Chunk everything not covered by a region into windows under the
    // cutoff. Fusion patterns are 2-3 nodes deep, so the coverage lost
    // at window boundaries is small; repetition-less graphs over the
    // cutoff (e.g. large ONNX imports) still get saturated this way.
    let mut window: Vec<usize> = Vec::new();
    for id in 0..n {
        if covered[id] || matches!(g.nodes()[id].op, Op::Nop) {
            continue;
        }
        window.push(id);
        if window.len() == saturation_cutoff {
            segments.push(Segment {
                ids: std::mem::take(&mut window),
                shifts: vec![0],
            });
        }
    }
    if !window.is_empty() {
        segments.push(Segment {
            ids: window,
            shifts: vec![0],
        });
    }
    // A derivative may read a forward result, including an output shared with
    // another kernel (for example cross-entropy logits gradients). Keep such
    // cut edges opaque: reconstructing a forward expression under the backward
    // root's precision policy can duplicate its producer and lose that identity.
    segments
        .into_iter()
        .flat_map(|seg| {
            [(false, false), (false, true), (true, false), (true, true)].map(|precision| Segment {
                ids: seg
                    .ids
                    .iter()
                    .copied()
                    .filter(|&id| g.nodes()[id].precision_key() == precision)
                    .collect(),
                shifts: seg.shifts.clone(),
            })
        })
        .filter(|seg| !seg.ids.is_empty())
        .collect()
}

// ---------------------------------------------------------------------------
// Egglog encoding
// ---------------------------------------------------------------------------

/// The egglog sort and rewrite rules. Named constructors exist only for
/// ops that rewrite rules pattern-match on; every other op — including
/// ones added later — encodes through the arity-generic `Op1..Op6`
/// constructors, tagged with the node id so ops with different
/// attributes (eps, strides, head counts) never unify.
fn egglog_prelude(prog: &mut String, pack_swiglu: bool) {
    prog.push_str(
        "\
(datatype Op
  (Leaf i64)
  (MatMul Op Op)
  (MatMulAT Op Op)
  (MatMulBT Op Op)
  (Add Op Op)
  (Mul Op Op)
  (Relu Op)
  (Sigmoid Op)
  (Neg Op)
  (Transpose Op)
  (Silu Op)
  (SwiGLU Op Op)
  (SwiGLUPacked Op Op Op)
  (SwiGLUPackedBT Op Op Op)
  (Gelu Op)
  (GeGLU Op Op)
  (GeGLUPacked Op Op Op)
  (GeGLUPackedBT Op Op Op)
  (AttentionForward i64 Op Op Op)
  (AttentionGradQ i64 Op Op Op Op)
  (AttentionGradKV i64 Op Op Op Op)
  (Op1 i64 Op)
  (Op2 i64 Op Op)
  (Op3 i64 Op Op Op)
  (Op4 i64 Op Op Op Op)
  (Op5 i64 Op Op Op Op Op)
  (Op6 i64 Op Op Op Op Op Op)
)
(relation AttentionLayout (i64 i64))
(relation AttentionNativeF32 (i64))
(relation Rank2 (Op))
(relation CanFusePrologue (Op))
(relation HasGatherPrologue (Op))
(relation CanUnfuseEpi (Op))
(relation SingleUse (Op))
(relation IsF32 (Op))

; --- Rank-2 F32 and element-dtype propagation ---
(rule ((= ?e (Transpose ?x)) (IsF32 ?x)) ((IsF32 ?e)))
(rule ((= ?e (Relu ?x)) (IsF32 ?x)) ((IsF32 ?e)))
(rule ((= ?e (Sigmoid ?x)) (IsF32 ?x)) ((IsF32 ?e)))
(rule ((= ?e (Silu ?x)) (IsF32 ?x)) ((IsF32 ?e)))
(rule ((= ?e (Gelu ?x)) (IsF32 ?x)) ((IsF32 ?e)))
(rule ((= ?e (Neg ?x)) (IsF32 ?x)) ((IsF32 ?e)))
(rule ((= ?e (Transpose ?x)) (Rank2 ?x)) ((Rank2 ?e)))
(rule ((= ?e (Relu ?x)) (Rank2 ?x)) ((Rank2 ?e)))
(rule ((= ?e (Sigmoid ?x)) (Rank2 ?x)) ((Rank2 ?e)))
(rule ((= ?e (Silu ?x)) (Rank2 ?x)) ((Rank2 ?e)))
(rule ((= ?e (Gelu ?x)) (Rank2 ?x)) ((Rank2 ?e)))
(rule ((= ?e (Neg ?x)) (Rank2 ?x)) ((Rank2 ?e)))
(rule ((= ?e (Add ?x ?y)) (Rank2 ?x) (Rank2 ?y)) ((Rank2 ?e)))
(rule ((= ?e (Mul ?x ?y)) (Rank2 ?x) (Rank2 ?y)) ((Rank2 ?e)))
(rule ((= ?e (MatMul ?a ?b)) (Rank2 ?a) (Rank2 ?b)) ((Rank2 ?e)))
(rule ((= ?e (MatMulAT ?a ?b)) (Rank2 ?a) (Rank2 ?b)) ((Rank2 ?e)))
(rule ((= ?e (MatMulBT ?a ?b)) (Rank2 ?a) (Rank2 ?b)) ((Rank2 ?e)))

; --- Algebraic simplifications & view/pointwise commutation (F32 only) ---
(rewrite (Neg (Neg ?x)) ?x)
(rewrite (Transpose (Transpose ?x)) ?x)
(rewrite (Relu (Relu ?x)) (Relu ?x))
(rewrite (Transpose (Relu ?x)) (Relu (Transpose ?x)) :when ((IsF32 ?x)))
(rewrite (Relu (Transpose ?x)) (Transpose (Relu ?x)) :when ((IsF32 ?x)))
(rewrite (Transpose (Sigmoid ?x)) (Sigmoid (Transpose ?x)) :when ((IsF32 ?x)))
(rewrite (Sigmoid (Transpose ?x)) (Transpose (Sigmoid ?x)) :when ((IsF32 ?x)))
(rewrite (Transpose (Silu ?x)) (Silu (Transpose ?x)) :when ((IsF32 ?x)))
(rewrite (Silu (Transpose ?x)) (Transpose (Silu ?x)) :when ((IsF32 ?x)))
(rewrite (Transpose (Gelu ?x)) (Gelu (Transpose ?x)) :when ((IsF32 ?x)))
(rewrite (Gelu (Transpose ?x)) (Transpose (Gelu ?x)) :when ((IsF32 ?x)))
(rewrite (Transpose (Neg ?x)) (Neg (Transpose ?x)) :when ((IsF32 ?x)))
(rewrite (Neg (Transpose ?x)) (Transpose (Neg ?x)) :when ((IsF32 ?x)))

; --- 2D F32 transpose-contraction equalities & matrix-transpose duality ---
(rewrite (MatMul (Transpose ?a) ?b) (MatMulAT ?a ?b) :when ((Rank2 ?a) (Rank2 ?b)))
(rewrite (MatMulAT ?a ?b) (MatMul (Transpose ?a) ?b) :when ((Rank2 ?a) (Rank2 ?b)))
(rewrite (MatMul ?a (Transpose ?b)) (MatMulBT ?a ?b) :when ((Rank2 ?a) (Rank2 ?b)))
(rewrite (MatMulBT ?a ?b) (MatMul ?a (Transpose ?b)) :when ((Rank2 ?a) (Rank2 ?b)))
(rule ((= ?t (Transpose ?m)) (= ?m (MatMulAT ?a ?b)) (Rank2 ?a) (Rank2 ?b) (SingleUse ?m)) ((union ?t (MatMulAT ?b ?a))))
(rule ((= ?t (Transpose ?m)) (= ?m (MatMulBT ?a ?b)) (Rank2 ?a) (Rank2 ?b) (SingleUse ?m)) ((union ?t (MatMulBT ?b ?a))))

; --- ONNX decomposed op recognition ---
; PyTorch decomposes compound ops when exporting to ONNX. These rules
; recognize the decomposed patterns and fuse them back into compound
; kernels.

; Silu: x * sigmoid(x)
(rewrite (Mul ?x (Sigmoid ?x)) (Silu ?x))
(rewrite (Mul (Sigmoid ?x) ?x) (Silu ?x))

; SwiGLU: silu(gate) * up
(rewrite (Mul (Silu ?gate) ?up) (SwiGLU ?gate ?up))
(rewrite (Mul ?up (Silu ?gate)) (SwiGLU ?gate ?up))

; GeGLU: gelu(gate) * up, then the same HorizontalConcat packing as SwiGLU.
(rewrite (Mul (Gelu ?gate) ?up) (GeGLU ?gate ?up))
(rewrite (Mul ?up (Gelu ?gate)) (GeGLU ?gate ?up))
(rewrite (GeGLU (MatMul ?h ?wg) (MatMul ?h ?wu)) (GeGLUPacked ?h ?wg ?wu))
(rewrite (GeGLU (MatMulBT ?h ?wg) (MatMulBT ?h ?wu)) (GeGLUPackedBT ?h ?wg ?wu))

",
    );
    if pack_swiglu {
        // Stamping creates the derived weight, or retains separate projections
        // when the operands are not compatible 2D parameters.
        prog.push_str("(rewrite (SwiGLU (MatMul ?h ?wg) (MatMul ?h ?wu)) (SwiGLUPacked ?h ?wg ?wu))\n(rewrite (SwiGLU (MatMulBT ?h ?wg) (MatMulBT ?h ?wu)) (SwiGLUPackedBT ?h ?wg ?wu))\n");
    }
    // Saturation is bounded: the deepest rewrite chain is three rules
    // (Mul(x, Sigmoid(x)) -> Silu, Mul(Silu, up) -> SwiGLU, then
    // SwiGLU(MatMul, MatMul) -> SwiGLUPacked), so three iterations reach
    // a fixpoint; the fourth is margin for future rules.
}

fn rule_graph(pack_swiglu: bool, tiles: bool) -> egglog::EGraph {
    // Egglog clones share a mutable table-notification list. Searches on
    // different threads must not clone the same initialized database.
    thread_local! {
        static RULES: [std::cell::OnceCell<egglog::EGraph>; 4] =
            const { [const { std::cell::OnceCell::new() }; 4] };
    }
    RULES.with(|rules| {
        rules[usize::from(pack_swiglu) + 2 * usize::from(tiles)]
            .get_or_init(|| {
                let mut program = String::new();
                egglog_prelude(&mut program, pack_swiglu);
                if tiles {
                    program.push_str(&tile_equality_rules());
                }
                let mut egraph = egglog::EGraph::default();
                egraph
                    .parse_and_run_program(None, &program)
                    .expect("valid built-in rewrite rules");
                egraph
            })
            .clone()
    })
}

/// Returns the named egglog constructor for ops that rewrite rules
/// match on, or `None` for generically-encoded ops.
fn named_constructor(op: &Op) -> Option<&'static str> {
    Some(match *op {
        Op::MatMul => "MatMul",
        Op::MatMulAT => "MatMulAT",
        Op::MatMulBT => "MatMulBT",
        Op::Add => "Add",
        Op::Mul => "Mul",
        Op::Relu => "Relu",
        Op::Sigmoid => "Sigmoid",
        Op::Neg => "Neg",
        Op::Transpose => "Transpose",
        Op::Silu => "Silu",
        Op::SwiGLU => "SwiGLU",
        Op::Gelu => "Gelu",
        Op::GeGLU => "GeGLU",
        _ => return None,
    })
}

fn node_to_egglog_expr(node: &Node) -> String {
    match node.op {
        Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. } | Op::Fill { .. } => {
            format!("(Leaf {})", node.id)
        }
        Op::RoPE {
            theta,
            pos_offset: 0,
            ..
        }
        | Op::RoPEGrad {
            theta,
            pos_offset: 0,
            ..
        } if theta.is_finite()
            && theta > 0.0
            && node.ty.shape.first() == Some(&1)
            && node.inputs.len() == 1 =>
        {
            binding(node.inputs[0])
        }
        Op::Nop => unreachable!("Nop nodes are filtered before encoding"),
        ref op => {
            let args: Vec<String> = node.inputs.iter().map(binding).collect();
            if let Some(name) = attention_constructor(op) {
                format!("({name} {} {})", node.id, args.join(" "))
            } else if let Some(name) = named_constructor(op) {
                format!("({} {})", name, args.join(" "))
            } else {
                assert!(
                    !node.inputs.is_empty() && node.inputs.len() <= 6,
                    "op {:?} with {} inputs exceeds the generic egglog encoding",
                    op,
                    node.inputs.len()
                );
                format!("(Op{} {} {})", node.inputs.len(), node.id, args.join(" "))
            }
        }
    }
}

/// Egglog binding of graph node `id`.
///
/// egglog 3.0 names fresh variables by appending a per-name counter, so
/// names minted from `$n1` and from `$n16` can coincide and bind a node to
/// another node's term (fixed upstream by egraphs-good/egglog#1006, not yet
/// released). A trailing non-digit makes every minted name unambiguous.
pub(crate) fn binding(id: impl std::fmt::Display) -> String {
    format!("$n{id}_")
}

/// Egglog program for one segment instance: external dependencies become
/// opaque `Leaf` terms, segment nodes are encoded in id order. Returns
/// the program and the external node ids (needed to size their e-classes
/// for traffic-aware extraction).
/// Graph-wide consumer counts and output membership, computed once per
/// optimization pass instead of once per segment.
/// Precomputed graph-wide facts for a single node, computed once per graph in
/// [`GraphUseInfo::of`] and reused across every segment and repeated-region search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NodeFacts {
    is_f32: bool,
    is_rank2_f32: bool,
    single_use: bool,
    can_fuse_prologue: bool,
    has_gather_prologue: bool,
    can_unfuse_epi: bool,
}

impl NodeFacts {
    const ALL: Self = Self {
        is_f32: true,
        is_rank2_f32: true,
        single_use: true,
        can_fuse_prologue: true,
        has_gather_prologue: true,
        can_unfuse_epi: true,
    };

    const fn intersect(self, other: Self) -> Self {
        Self {
            is_f32: self.is_f32 && other.is_f32,
            is_rank2_f32: self.is_rank2_f32 && other.is_rank2_f32,
            single_use: self.single_use && other.single_use,
            can_fuse_prologue: self.can_fuse_prologue && other.can_fuse_prologue,
            has_gather_prologue: self.has_gather_prologue && other.has_gather_prologue,
            can_unfuse_epi: self.can_unfuse_epi && other.can_unfuse_epi,
        }
    }
}

/// Graph-wide consumer counts, output membership, and precomputed egglog search
/// facts, computed once per graph instead of per segment.
pub(crate) struct GraphUseInfo {
    facts: Vec<NodeFacts>,
}

impl GraphUseInfo {
    pub(crate) fn of(g: &Graph) -> Self {
        let n = g.nodes().len();
        let mut consumer_counts = vec![0usize; n];
        let mut single_consumer = vec![None::<usize>; n];
        for node in g.nodes() {
            if matches!(node.op, Op::Nop) {
                continue;
            }
            for &inp in &node.inputs {
                let k = inp as usize;
                consumer_counts[k] += 1;
                if consumer_counts[k] == 1 {
                    single_consumer[k] = Some(node.id as usize);
                } else {
                    single_consumer[k] = None;
                }
            }
        }
        let mut is_output = vec![false; n];
        for &o in g.outputs() {
            is_output[o as usize] = true;
        }
        let mut facts = Vec::with_capacity(n);
        for (id, node) in g.nodes().iter().enumerate() {
            let is_f32 = node.ty.dtype == crate::graph::DType::F32;
            let is_rank2_f32 = node.ty.shape.len() == 2 && is_f32;
            let is_private = !is_output[id];
            let single_use = is_private && consumer_counts[id] == 1;

            let can_fuse_prologue = single_use
                && is_rank2_f32
                && node.inputs.len() <= 4
                && matches!(
                    node.op,
                    Op::Relu
                        | Op::Sigmoid
                        | Op::Silu
                        | Op::Gelu
                        | Op::GeluErf
                        | Op::Neg
                        | Op::Tanh
                        | Op::Exp
                        | Op::Sqrt
                        | Op::Recip
                        | Op::Abs
                        | Op::Scale { .. }
                        | Op::Add
                        | Op::Mul
                        | Op::BiasAdd
                        | Op::BiasMul
                        | Op::SwiGLU
                        | Op::GeGLU
                        | Op::SiluGrad
                );
            let is_gather = single_use
                && is_rank2_f32
                && (matches!(
                    node.op,
                    Op::Permute { .. } | Op::SwiGLUConcat | Op::GeGLUConcat
                ) || (matches!(node.op, Op::Embedding)
                    && node
                        .inputs
                        .get(1)
                        .is_some_and(|&tbl| g.node(tbl).ty.dtype == crate::graph::DType::F32)));
            let is_norm = is_private
                && is_rank2_f32
                && matches!(node.op, Op::RmsNorm { .. } | Op::LayerNorm { .. });
            let has_gather_prologue = is_gather || is_norm;

            let can_unfuse_epi = single_use
                && is_rank2_f32
                && matches!(node.op, Op::MatMul | Op::MatMulAT | Op::MatMulBT)
                && single_consumer[id].is_some_and(|cid| {
                    matches!(
                        g.nodes()[cid].op,
                        Op::Transpose
                            | Op::Permute { .. }
                            | Op::RoPE { .. }
                            | Op::RoPEPositions { .. }
                            | Op::BiasAdd
                            | Op::AddPerChannel { .. }
                            | Op::Add
                            | Op::Mul
                            | Op::Relu
                            | Op::Sigmoid
                            | Op::Silu
                            | Op::Gelu
                            | Op::GeluErf
                            | Op::Neg
                            | Op::Tanh
                            | Op::Scale { .. }
                    )
                });

            facts.push(NodeFacts {
                is_f32,
                is_rank2_f32,
                single_use,
                can_fuse_prologue,
                has_gather_prologue,
                can_unfuse_epi,
            });
        }
        Self { facts }
    }

    fn facts(&self, id: usize) -> NodeFacts {
        self.facts.get(id).copied().unwrap_or_default()
    }
}

fn segment_program(
    g: &Graph,
    seg: &Segment,
    uses: &GraphUseInfo,
    include_search_facts: bool,
) -> (String, Vec<usize>) {
    debug_assert_eq!(
        uses.facts.len(),
        g.nodes().len(),
        "GraphUseInfo must come from the same Graph as the segment"
    );
    let idset: HashSet<usize> = seg.ids.iter().copied().collect();
    let mut externals: Vec<usize> = Vec::new();
    let mut seen = HashSet::new();
    for &id in &seg.ids {
        let node = &g.nodes()[id];
        if matches!(node.op, Op::Nop) {
            continue;
        }
        for &input in &node.inputs {
            let input = input as usize;
            if !idset.contains(&input) && seen.insert(input) {
                externals.push(input);
            }
        }
    }
    externals.sort_unstable();

    // For repeated regions (`seg.shifts.len() > 1`), map each external edge to
    // its concrete producer in every instance so cross-region facts are
    // intersected soundly across all instances.
    let ext_maps: Vec<HashMap<usize, NodeId>> = if seg.shifts.len() > 1 {
        let ext_uses = external_uses(g, seg);
        seg.shifts
            .iter()
            .filter_map(|&shift| instance_ext_map(g, seg, &ext_uses, shift))
            .collect()
    } else {
        Vec::new()
    };

    let emit_facts = |prog: &mut String, id: usize, facts: NodeFacts| {
        let b = binding(id);
        if facts.is_f32 {
            prog.push_str(&format!("(IsF32 {b})\n"));
        }
        if facts.is_rank2_f32 {
            prog.push_str(&format!("(Rank2 {b})\n"));
        }
        if facts.single_use {
            prog.push_str(&format!("(SingleUse {b})\n"));
        }
        if include_search_facts {
            if facts.can_fuse_prologue {
                prog.push_str(&format!("(CanFusePrologue {b})\n"));
            }
            if facts.has_gather_prologue {
                prog.push_str(&format!("(HasGatherPrologue {b})\n"));
            }
            if facts.can_unfuse_epi {
                prog.push_str(&format!("(CanUnfuseEpi {b})\n"));
            }
        }
    };

    let mut prog = String::new();
    for &e in &externals {
        prog.push_str(&format!("(let {} (Leaf {e}))\n", binding(e)));
        let facts = if seg.shifts.len() <= 1 || ext_maps.is_empty() {
            uses.facts(e)
        } else {
            ext_maps.iter().fold(NodeFacts::ALL, |acc, map| {
                map.get(&e).map_or(NodeFacts::default(), |&inst_e| {
                    acc.intersect(uses.facts(inst_e as usize))
                })
            })
        };
        emit_facts(&mut prog, e, facts);
    }
    for &id in &seg.ids {
        let node = &g.nodes()[id];
        if matches!(node.op, Op::Nop) {
            continue;
        }
        prog.push_str(&format!(
            "(let {} {})\n",
            binding(id),
            node_to_egglog_expr(node)
        ));
        let facts = seg.shifts.iter().fold(NodeFacts::ALL, |acc, &shift| {
            acc.intersect(uses.facts(id + shift))
        });
        emit_facts(&mut prog, id, facts);
        let dimensions = match node.op {
            Op::MultiHeadAttnGradQ { head_dim, .. } => Some((1, head_dim)),
            Op::MultiHeadAttnGradK { head_dim, .. } => Some((2, head_dim)),
            _ => None,
        };
        if let Some((input, head_dim)) = dimensions {
            let rows = g.node(node.inputs[input]).ty.shape[0] as u32;
            for &cap in ATTENTION_GRADIENT_EPT_CAPS {
                let (_, lanes) = crate::codegen::attention_lanes(head_dim, cap);
                let tile = (256 / lanes).max(1);
                // The one-query fallback only supports heads through 256.
                if head_dim <= 256 || (tile >= 2 && rows >= tile) {
                    prog.push_str(&format!("(AttentionLayout {id} {cap})\n"));
                }
            }
        }
    }
    // See the comment at the end of `egglog_prelude` for the bound.
    prog.push_str("(run 4)\n");
    (prog, externals)
}

/// Map every node binding (`$n{id}_`) to its e-class value and record the
/// tensor's size in bytes — the lookup table for traffic-aware
/// extraction. Nodes sharing an e-class denote the same tensor, so the
/// insert is idempotent. Unfusing an existing matrix addition also creates a
/// new intermediate of the same output shape; it must not get a token cost.
fn lookup_value(
    egraph: &egglog::EGraph,
    name: &str,
    inputs: &[egglog::Value],
) -> Option<egglog::Value> {
    use egglog::Read as _;

    egraph.read(|state| {
        let inputs = egglog::RawValues(inputs.to_vec());
        match state.table_subtype(name)? {
            egglog::ast::FunctionSubtype::Constructor => {
                state.eclass_of(name, inputs).ok().flatten()
            }
            egglog::ast::FunctionSubtype::Custom => state.lookup(name, inputs).ok().flatten(),
        }
    })
}

fn eclass_sizes(
    graph: &Graph,
    egraph: &egglog::EGraph,
    ids: impl Iterator<Item = usize>,
) -> HashMap<egglog::Value, u64> {
    let mut sizes = HashMap::new();
    for id in ids {
        let node = &graph.nodes()[id];
        if matches!(node.op, Op::Nop) {
            continue;
        }
        let var = binding(node.id);
        if let Some(value) = lookup_value(egraph, &var, &[]) {
            sizes.insert(value, node.ty.size_bytes() as u64);
        }
    }
    // Propagate byte sizes through newly created shape-preserving e-classes
    // (such as `Transpose(a)` materialized by `MatMulAT(a, b) -> MatMul(Transpose(a), b)`
    // or commuted unary activations) to a fixed point so `TensorTraffic` prices
    // them accurately.
    let mut added = true;
    while added {
        let snapshot: Vec<(egglog::Value, u64)> = sizes.iter().map(|(&k, &v)| (k, v)).collect();
        added = false;
        for (val, bytes) in snapshot {
            for op in ["Transpose", "Relu", "Sigmoid", "Silu", "Gelu", "Neg"] {
                if let Some(out) = lookup_value(egraph, op, &[val])
                    && sizes.insert(out, bytes).is_none()
                {
                    added = true;
                }
            }
        }
    }
    sizes
}

// ---------------------------------------------------------------------------
// Extraction + stamping
// ---------------------------------------------------------------------------

/// Extraction roots of a segment, as encoded-instance node ids: any node
/// whose value escapes its own instance (consumed outside it, or a graph
/// output), unioned across all instances.
fn segment_roots(g: &Graph, seg: &Segment) -> Vec<usize> {
    let base: HashSet<usize> = seg.ids.iter().copied().collect();
    let mut roots: HashSet<usize> = HashSet::new();
    for &shift in &seg.shifts {
        let inst: HashSet<usize> = base.iter().map(|&i| i + shift).collect();
        for node in g.nodes() {
            if matches!(node.op, Op::Nop) {
                continue;
            }
            if !inst.contains(&(node.id as usize)) {
                for &input in &node.inputs {
                    let input = input as usize;
                    if inst.contains(&input) {
                        roots.insert(input - shift);
                    }
                }
            }
        }
        for &out in g.outputs() {
            let out = out as usize;
            if inst.contains(&out) {
                roots.insert(out - shift);
            }
        }
    }
    let mut v: Vec<usize> = roots.into_iter().collect();
    v.sort_unstable();
    v
}

/// Where each external leaf is read by the encoded instance:
/// ext id → list of (position in `seg.ids`, input slot). Used to
/// translate externals per instance via the instance's actual edges.
fn external_uses(g: &Graph, seg: &Segment) -> HashMap<usize, Vec<(usize, usize)>> {
    let idset: HashSet<usize> = seg.ids.iter().copied().collect();
    let mut uses: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (pos, &id) in seg.ids.iter().enumerate() {
        let node = &g.nodes()[id];
        if matches!(node.op, Op::Nop) {
            continue;
        }
        for (slot, &input) in node.inputs.iter().enumerate() {
            let input = input as usize;
            if !idset.contains(&input) {
                uses.entry(input).or_default().push((pos, slot));
            }
        }
    }
    uses
}

/// External-leaf translation for one instance: read the instance's own
/// edges at the recorded use sites. Returns `None` (skip the instance)
/// if the sites disagree — a node used both as a shifting chain edge and
/// a shared global, which edge isomorphism allows in principle.
fn instance_ext_map(
    g: &Graph,
    seg: &Segment,
    uses: &HashMap<usize, Vec<(usize, usize)>>,
    shift: usize,
) -> Option<HashMap<usize, NodeId>> {
    let mut map = HashMap::new();
    for (&ext, sites) in uses {
        let mut val: Option<NodeId> = None;
        for &(pos, slot) in sites {
            let v = g.nodes()[seg.ids[pos] + shift].inputs[slot];
            match val {
                Some(prev) if prev != v => return None,
                _ => val = Some(v),
            }
        }
        map.insert(ext, val.unwrap());
    }
    Some(map)
}

fn process_segment(
    g: &mut Graph,
    seg: &Segment,
    uses: &GraphUseInfo,
    index: &mut StructuralIndex,
    report: &mut OptimizeReport,
    config: OptimizeConfig,
) {
    let egglog_start = Instant::now();
    let (program, externals) = segment_program(g, seg, uses, false);
    if report.egglog_program.is_empty() {
        egglog_prelude(&mut report.egglog_program, config.pack_swiglu);
        report.egglog_program.push_str(&program);
    }
    let mut egraph = rule_graph(config.pack_swiglu, false);
    if let Err(e) = egraph.parse_and_run_program(None, &program) {
        log::warn!(
            "egglog failed on segment of {} nodes: {} — leaving it unoptimized",
            seg.ids.len(),
            e
        );
        report.extraction_failures += 1;
        report.egglog_time += egglog_start.elapsed();
        return;
    }
    let cm = match config.extraction_cost {
        ExtractionCost::AstSize => FusionCostModel::ast_size(),
        ExtractionCost::TensorTraffic => {
            let size_ids = externals.iter().copied().chain(seg.ids.iter().copied());
            FusionCostModel::with_sizes(eclass_sizes(g, &egraph, size_ids))
        }
    };

    let roots = segment_roots(g, seg);
    let sort = egraph.get_sort_by_name("Op").unwrap().clone();
    let extractor = Extractor::compute_costs_from_rootsorts(Some(vec![sort]), &egraph, cm);
    let mut dag = TermDag::default();
    let mut terms = Vec::new();
    for &root in &roots {
        let var = binding(root);
        match lookup_value(&egraph, &var, &[]) {
            Some(value) => {
                let extraction = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    extractor.extract_best(&egraph, &mut dag, value)
                }));
                match extraction {
                    Ok(Some((cost, term_id))) => {
                        log::debug!(
                            "extracted {} (cost {}): {}",
                            var,
                            cost,
                            dag.to_string(term_id)
                        );
                        terms.push((root, term_id));
                    }
                    Ok(None) => {
                        report.extraction_failures += 1;
                        log::warn!("extraction failed for {var}");
                    }
                    Err(_) => {
                        report.extraction_failures += 1;
                        log::warn!(
                            "egglog panicked while reconstructing {} — root left unchanged",
                            var
                        );
                    }
                }
            }
            None => {
                report.extraction_failures += 1;
                log::warn!("missing e-class for {var}");
            }
        }
    }
    let serialized = egraph.serialize(egglog::SerializeConfig::default());
    report.num_eclasses += serialized.egraph.class_data.len();
    report.num_enodes += serialized.egraph.nodes.len();
    report.egglog_time += egglog_start.elapsed();

    // Stamping. All instance translations are computed before any
    // mutation: stamping overwrites root inputs, which may be the very
    // edges the translation reads.
    let stamp_start = Instant::now();
    let uses = external_uses(g, seg);
    let ext_maps: Vec<Option<HashMap<usize, NodeId>>> = seg
        .shifts
        .iter()
        .map(|&shift| instance_ext_map(g, seg, &uses, shift))
        .collect();
    let idset: HashSet<usize> = seg.ids.iter().copied().collect();
    for (&shift, ext_map) in seg.shifts.iter().zip(&ext_maps) {
        let Some(ref ext_map) = *ext_map else {
            log::warn!(
                "segment instance at +{} has ambiguous external edges — left unoptimized",
                shift
            );
            continue;
        };
        for &(root, term_id) in &terms {
            let (requires_full_precision, is_derivative) =
                g.node((root + shift) as NodeId).precision_key();
            let mut stamper = Stamper {
                g,
                index,
                seg_ids: &idset,
                shift,
                ext_map,
                fusions: &mut report.fusions_applied,
                memo: HashMap::new(),
                requires_full_precision,
                is_derivative,
            };
            if let Err(e) = stamper.stamp_root(root + shift, &dag, term_id) {
                log::warn!("stamping {} (+{}) failed: {}", binding(root), shift, e);
            }
        }
    }
    report.extract_time += stamp_start.elapsed();
}

/// Rebuilds extracted terms in the graph IR. Interior nodes whose
/// children were rewritten are mutated in place (the new inputs are
/// value-equivalent, so every consumer — and every id-carrying attribute
/// like `fwd_node` — stays valid); new fused nodes are appended; roots
/// are overwritten in place so their node ids, types, and output status
/// survive.
struct Stamper<'a> {
    g: &'a mut Graph,
    /// Structural memo for named constructors:
    /// (name, children, precision policy) → node.
    index: &'a mut StructuralIndex,
    /// Node ids of the encoded instance (terms only reference these).
    seg_ids: &'a HashSet<usize>,
    /// Id shift of the instance being stamped.
    shift: usize,
    /// External-leaf translation for this instance.
    ext_map: &'a HashMap<usize, NodeId>,
    fusions: &'a mut Vec<(String, u32)>,
    /// Per-(dag, instance) term resolution cache.
    memo: HashMap<TermId, NodeId>,
    /// Precision policy of the root currently being reconstructed. Newly
    /// materialized interior nodes must not cross the forward/backward
    /// reduced-precision boundary.
    requires_full_precision: bool,
    is_derivative: bool,
}

impl Stamper<'_> {
    /// Overwrite the root node in place with the extracted term.
    fn stamp_root(&mut self, root: usize, dag: &TermDag, term_id: TermId) -> Result<(), String> {
        match *dag.get(term_id) {
            Term::App(ref name, ref children) if static_constructor(name).is_ok() => {
                let inputs = self.resolve_children(dag, children)?;
                // Unchanged term → nothing to do.
                if named_constructor(&self.g.node(root as u32).op) == Some(name.as_str())
                    && self.g.node(root as u32).inputs == inputs
                {
                    return Ok(());
                }
                self.build_named(name, inputs, Some(root as u32))?;
                Ok(())
            }
            _ => {
                // Generic op (in-place child rewrite), or a leaf/other
                // node the root's e-class collapsed into (Neg∘Neg → x):
                // alias the root to it. The resolved node always has a
                // smaller id (leaves and pristine nodes precede the
                // root topologically), so compile's Identity buffer
                // aliasing sees its input already allocated.
                let resolved = self.resolve(dag, term_id)?;
                if resolved as usize != root {
                    self.g.nodes_mut()[root].op = Op::Identity;
                    self.g.nodes_mut()[root].inputs = vec![resolved];
                }
                Ok(())
            }
        }
    }

    fn resolve_children(
        &mut self,
        dag: &TermDag,
        children: &[TermId],
    ) -> Result<Vec<NodeId>, String> {
        children.iter().map(|&c| self.resolve(dag, c)).collect()
    }

    fn resolve(&mut self, dag: &TermDag, term_id: TermId) -> Result<NodeId, String> {
        if let Some(&id) = self.memo.get(&term_id) {
            return Ok(id);
        }
        let id = match *dag.get(term_id) {
            Term::App(ref name, ref children) if name == "Leaf" => {
                self.translate(lit_node_id(dag, children[0])?)?
            }
            Term::App(ref name, ref children)
                if name.starts_with("Op") || attention_family(name).is_some() =>
            {
                let orig = self.translate(lit_node_id(dag, children[0])?)?;
                let inputs = self.resolve_children(dag, &children[1..])?;
                if self.g.node(orig).inputs != inputs {
                    // Children were rewritten: point this node at the
                    // equivalent producers. Op, attributes, and type are
                    // untouched.
                    self.g.nodes_mut()[orig as usize].inputs = inputs;
                }
                if attention_family(name).is_some() {
                    let node = &mut self.g.nodes_mut()[orig as usize];
                    node.attention_impl = None;
                    node.attention_ept_cap = None;
                    if let Some((_, implementation)) = name.split_once("__") {
                        if implementation == "native_f32" {
                            node.attention_impl = Some(crate::graph::AttentionImpl::CooperativeF32);
                        } else {
                            node.attention_ept_cap = Some(
                                implementation
                                    .parse()
                                    .map_err(|_| "invalid attention EPT cap")?,
                            );
                        }
                    }
                }
                orig
            }
            Term::App(ref name, ref children) => {
                let inputs = self.resolve_children(dag, children)?;
                match self.index.get(&(
                    static_constructor(name)?,
                    inputs.clone(),
                    (self.requires_full_precision, self.is_derivative),
                )) {
                    Some(&hit) => hit,
                    None => self.build_named(name, inputs, None)?,
                }
            }
            ref other => return Err(format!("unexpected term {:?}", other)),
        };
        self.memo.insert(term_id, id);
        Ok(id)
    }

    /// Translate an encoded-instance node id to this instance.
    fn translate(&self, raw: usize) -> Result<NodeId, String> {
        if self.seg_ids.contains(&raw) {
            Ok((raw + self.shift) as NodeId)
        } else {
            self.ext_map
                .get(&raw)
                .copied()
                .ok_or_else(|| format!("no translation for external node {}", raw))
        }
    }

    /// Create (or overwrite `target` with) a named-constructor node.
    fn build_named(
        &mut self,
        name: &str,
        inputs: Vec<NodeId>,
        target: Option<NodeId>,
    ) -> Result<NodeId, String> {
        match matrix_family(name).unwrap_or(name) {
            "SwiGLUPacked" | "SwiGLUPackedBT" => {
                return self.build_glu_packed(
                    &inputs,
                    target,
                    Op::SwiGLUConcat,
                    static_constructor(name)?,
                );
            }
            "GeGLUPacked" | "GeGLUPackedBT" => {
                return self.build_glu_packed(
                    &inputs,
                    target,
                    Op::GeGLUConcat,
                    static_constructor(name)?,
                );
            }
            _ => {}
        }
        let shape = |id: NodeId| self.g.node(id).ty.shape.clone();
        let ty_of = |id: NodeId| self.g.node(id).ty.clone();
        let rank2 = |id: NodeId| {
            let s = shape(id);
            if s.len() == 2 {
                Ok(s)
            } else {
                Err(format!("{} needs rank-2 operands, got {:?}", name, s))
            }
        };
        let (op, ty, label) = match matrix_family(name).unwrap_or(name) {
            "MatMul" => {
                let (a, b) = (rank2(inputs[0])?, rank2(inputs[1])?);
                (Op::MatMul, TensorType::f32(vec![a[0], b[1]]), None)
            }
            "MatMulAT" => {
                let (a, b) = (rank2(inputs[0])?, rank2(inputs[1])?);
                (Op::MatMulAT, TensorType::f32(vec![a[1], b[1]]), None)
            }
            "MatMulBT" => {
                let (a, b) = (rank2(inputs[0])?, rank2(inputs[1])?);
                (Op::MatMulBT, TensorType::f32(vec![a[0], b[0]]), None)
            }
            "Add" => (Op::Add, ty_of(inputs[0]), None),
            "Mul" => (Op::Mul, ty_of(inputs[0]), None),
            "Relu" => (Op::Relu, ty_of(inputs[0]), None),
            "Sigmoid" => (Op::Sigmoid, ty_of(inputs[0]), None),
            "Neg" => (Op::Neg, ty_of(inputs[0]), None),
            "Transpose" => {
                let mut s = shape(inputs[0]);
                let rank = s.len();
                s.swap(rank - 2, rank - 1);
                (Op::Transpose, TensorType::f32(s), None)
            }
            "Silu" => (Op::Silu, ty_of(inputs[0]), Some("Mul+Sigmoid→Silu")),
            "SwiGLU" => (Op::SwiGLU, ty_of(inputs[0]), Some("Silu+Mul→SwiGLU")),
            "Gelu" => (Op::Gelu, ty_of(inputs[0]), None),
            "GeGLU" => (Op::GeGLU, ty_of(inputs[0]), Some("Gelu+Mul→GeGLU")),
            other => return Err(format!("unknown constructor {}", other)),
        };
        let id = self.place(op, inputs.clone(), ty, target);
        self.g.nodes_mut()[id as usize].matmul_impl = scheduled_matmul(name);
        self.g.nodes_mut()[id as usize].contraction_fusion = scheduled_contraction_fusion(name);
        self.index.insert(
            (
                static_constructor(name)?,
                inputs,
                (self.requires_full_precision, self.is_derivative),
            ),
            id,
        );
        if let Some(label) = label {
            self.fusions.push((label.to_string(), id));
        }
        Ok(id)
    }

    /// SwiGLU/GeGLU(MatMul(h, wg), MatMul(h, wu)) → Concat(MatMul(h, wg|wu))
    /// with a derived concatenated-weight parameter. Falls back to the
    /// equivalent unpacked form when the weights are not plain same-shape
    /// 2D parameters (e.g. ONNX constants).
    fn build_glu_packed(
        &mut self,
        inputs: &[NodeId],
        target: Option<NodeId>,
        concat_op: Op,
        packed_key: &'static str,
    ) -> Result<NodeId, String> {
        let (h, wg, wu) = (inputs[0], inputs[1], inputs[2]);
        let logical = matrix_family(packed_key).unwrap_or(packed_key);
        let transposed = logical.ends_with("BT");
        let matmul = if transposed { "MatMulBT" } else { "MatMul" };
        let scheduled = packed_key.split_once("__").map_or_else(
            || matmul.to_owned(),
            |(_, layout)| format!("{matmul}__{layout}"),
        );
        let unpacked = match concat_op {
            Op::SwiGLUConcat => "SwiGLU",
            Op::GeGLUConcat => "GeGLU",
            _ => unreachable!("glu pack only for SwiGLU/GeGLU concat"),
        };
        let Some(wide_mm) = pack_glu_matmul(
            self.g,
            h,
            wg,
            wu,
            transposed,
            self.requires_full_precision,
            self.is_derivative,
        ) else {
            let gate = self.lookup_or_build(&scheduled, vec![h, wg])?;
            let up = self.lookup_or_build(&scheduled, vec![h, wu])?;
            return self.build_named(unpacked, vec![gate, up], target);
        };
        self.g.nodes_mut()[wide_mm as usize].matmul_impl = scheduled_matmul(packed_key);
        let shape = &self.g.node(wide_mm).ty.shape;
        let (m, out_features) = (shape[0], shape[1] / 2);
        let id = self.place(
            concat_op,
            vec![wide_mm],
            TensorType::f32(vec![m, out_features]),
            target,
        );
        self.index.insert(
            (
                packed_key,
                inputs.to_vec(),
                (self.requires_full_precision, self.is_derivative),
            ),
            id,
        );
        self.fusions.push((
            format!("{unpacked}({matmul},{matmul})→{unpacked}Concat({matmul})"),
            id,
        ));
        Ok(id)
    }

    fn lookup_or_build(&mut self, name: &str, inputs: Vec<NodeId>) -> Result<NodeId, String> {
        match self.index.get(&(
            static_constructor(name)?,
            inputs.clone(),
            (self.requires_full_precision, self.is_derivative),
        )) {
            Some(&hit) => Ok(hit),
            None => self.build_named(name, inputs, None),
        }
    }

    /// Write the node into `target` (root stamping keeps the root's id
    /// and type) or append a new node.
    fn place(
        &mut self,
        op: Op,
        inputs: Vec<NodeId>,
        ty: TensorType,
        target: Option<NodeId>,
    ) -> NodeId {
        let id = match target {
            Some(id) => {
                let node = &mut self.g.nodes_mut()[id as usize];
                node.op = op;
                node.inputs = inputs;
                // ty deliberately untouched: same e-class, same tensor.
                id
            }
            None => self.g.add_raw_node_with_flags(
                op,
                inputs,
                ty,
                self.requires_full_precision,
                self.is_derivative,
            ),
        };
        self.g.nodes_mut()[id as usize].matmul_impl = None;
        self.g.nodes_mut()[id as usize].contraction_fusion =
            crate::graph::ContractionFusion::default();
        self.g.nodes_mut()[id as usize].attention_ept_cap = None;
        self.g.nodes_mut()[id as usize].attention_impl = None;
        id
    }
}

const fn matrix_impl(
    tile_m: u32,
    tile_n: u32,
    k_stage: u32,
    splits: u32,
    unroll_k: bool,
) -> Option<crate::graph::MatmulImpl> {
    Some(crate::graph::MatmulImpl {
        shape: crate::codegen::ScalarMatmulShape {
            tile_size: tile_m,
            tile_n: if tile_m == tile_n { 0 } else { tile_n },
            k_stage,
            interleave_columns: false,
            unroll_k,
            vector_fragments: false,
        },
        splits,
    })
}

// One catalog supplies declarations, equalities, reconstruction and exclusions.
const MATRIX_IMPLEMENTATIONS: &[(&str, Option<crate::graph::MatmulImpl>)] = &[
    // Ordinary construction already probes single-pass scalar tiles. Retain
    // counted split-K kernels as well as the unrolled alternatives.
    ("64x64k8s8loop", matrix_impl(64, 64, 8, 8, false)),
    ("64x64k32s8", matrix_impl(64, 64, 32, 8, true)),
    // Keep private kernel probes available on every logical form, not just
    // the ordinary graph. This also retains its native cooperative choices.
    ("auto", None),
    ("32x32k32s8loop", matrix_impl(32, 32, 32, 8, false)),
    ("64x64k8s8", matrix_impl(64, 64, 8, 8, true)),
    ("64x64k32", matrix_impl(64, 64, 32, 1, true)),
    ("32x32k32", matrix_impl(32, 32, 32, 1, true)),
    ("64x32k32", matrix_impl(64, 32, 32, 1, true)),
    ("64x64k16", matrix_impl(64, 64, 16, 1, true)),
    ("32x32k32s8", matrix_impl(32, 32, 32, 8, true)),
    ("32x32k16", matrix_impl(32, 32, 16, 1, true)),
    ("64x64loop", matrix_impl(64, 64, 32, 1, false)),
    ("32x32loop", matrix_impl(32, 32, 32, 1, false)),
    ("64x64k16s8", matrix_impl(64, 64, 16, 8, true)),
];

/// Logical operators with scheduled `{logical}__{layout}` implementations.
const MATRIX_FAMILIES: [&str; 7] = [
    "MatMul",
    "MatMulAT",
    "MatMulBT",
    "SwiGLUPacked",
    "SwiGLUPackedBT",
    "GeGLUPacked",
    "GeGLUPackedBT",
];

const ATTENTION_FAMILIES: [&str; 3] = ["AttentionForward", "AttentionGradQ", "AttentionGradKV"];

/// The member of `families` that names `name`'s logical operator, ignoring
/// any `__layout` suffix.
fn family(name: &str, families: &[&'static str]) -> Option<&'static str> {
    let logical = name.split_once("__").map_or(name, |(logical, _)| logical);
    families.iter().copied().find(|&family| family == logical)
}

fn matrix_constructors() -> &'static [(String, &'static str)] {
    static NAMES: std::sync::LazyLock<Vec<(String, &'static str)>> =
        std::sync::LazyLock::new(|| {
            MATRIX_IMPLEMENTATIONS
                .iter()
                .flat_map(|&(layout, _)| {
                    MATRIX_FAMILIES.map(|logical| (format!("{logical}__{layout}"), logical))
                })
                .collect()
        });
    &NAMES
}

/// Contraction fusion-policy overrides explored during measured extraction.
const FUSION_PROLOGUE_FAMILIES: [&str; 2] = ["MatMul", "MatMulBT"];
const FUSION_EPILOGUE_FAMILIES: [&str; 3] = ["MatMul", "MatMulAT", "MatMulBT"];

#[derive(Clone, Copy)]
enum FusionRuleKind {
    FusePrologue,
    UnfusePrologue,
    UnfuseEpilogue,
}

pub(super) struct FusionSpec {
    pub(super) pair: (String, &'static str),
    fusion: crate::graph::ContractionFusion,
    kind: FusionRuleKind,
}

pub(super) fn fusion_specs() -> &'static [FusionSpec] {
    use crate::graph::ContractionFusion;
    static SPECS: std::sync::LazyLock<Vec<FusionSpec>> = std::sync::LazyLock::new(|| {
        let mut out = Vec::new();
        for &logical in &FUSION_PROLOGUE_FAMILIES {
            out.push(FusionSpec {
                pair: (format!("{logical}__fuse_pro"), logical),
                fusion: ContractionFusion {
                    fuse_pointwise_prologue: true,
                    ..ContractionFusion::default()
                },
                kind: FusionRuleKind::FusePrologue,
            });
            out.push(FusionSpec {
                pair: (format!("{logical}__unfuse_pro"), logical),
                fusion: ContractionFusion {
                    unfuse_prologue: true,
                    ..ContractionFusion::default()
                },
                kind: FusionRuleKind::UnfusePrologue,
            });
        }
        for &logical in &FUSION_EPILOGUE_FAMILIES {
            out.push(FusionSpec {
                pair: (format!("{logical}__unfuse_epi"), logical),
                fusion: ContractionFusion {
                    unfuse_epilogue: true,
                    ..ContractionFusion::default()
                },
                kind: FusionRuleKind::UnfuseEpilogue,
            });
        }
        out
    });
    &SPECS
}

pub(super) fn is_fusion_constructor(name: &str) -> bool {
    fusion_specs().iter().any(|s| s.pair.0 == name)
}

fn scheduled_contraction_fusion(name: &str) -> crate::graph::ContractionFusion {
    fusion_specs()
        .iter()
        .find(|s| s.pair.0 == name)
        .map(|s| s.fusion)
        .unwrap_or_default()
}

fn scheduled_matmul(name: &str) -> Option<crate::graph::MatmulImpl> {
    let (_, layout) = name.split_once("__")?;
    MATRIX_IMPLEMENTATIONS
        .iter()
        .find_map(|&(candidate, spec)| (candidate == layout).then_some(spec).flatten())
}

fn matrix_family(name: &str) -> Option<&'static str> {
    family(name, &MATRIX_FAMILIES)
}

fn attention_gradient_constructor(op: &Op) -> Option<&'static str> {
    match *op {
        Op::MultiHeadAttnGradQ { .. } => Some("AttentionGradQ"),
        Op::MultiHeadAttnGradK { .. } => Some("AttentionGradKV"),
        _ => None,
    }
}

fn attention_constructor(op: &Op) -> Option<&'static str> {
    match *op {
        Op::MultiHeadAttn { .. }
        | Op::CausalAttention { .. }
        | Op::SlidingWindowAttention { .. } => Some("AttentionForward"),
        _ => attention_gradient_constructor(op),
    }
}

fn attention_family(name: &str) -> Option<&'static str> {
    family(name, &ATTENTION_FAMILIES)
}

const ATTENTION_GRADIENT_EPT_CAPS: &[u32] = &[4, 8, 16, 32, 64];

fn attention_gradient_constructors() -> &'static [(String, &'static str)] {
    static NAMES: std::sync::LazyLock<Vec<(String, &'static str)>> =
        std::sync::LazyLock::new(|| {
            ATTENTION_GRADIENT_EPT_CAPS
                .iter()
                .flat_map(|cap| {
                    ATTENTION_FAMILIES[1..]
                        .iter()
                        .map(move |&logical| (format!("{logical}__{cap}"), logical))
                })
                .collect()
        });
    &NAMES
}

fn implementation_family(name: &str) -> Option<&'static str> {
    matrix_family(name).or_else(|| attention_family(name))
}

fn native_attention_constructors() -> &'static [(String, &'static str)] {
    static NAMES: std::sync::LazyLock<Vec<(String, &'static str)>> =
        std::sync::LazyLock::new(|| {
            ATTENTION_FAMILIES
                .map(|logical| (format!("{logical}__native_f32"), logical))
                .into()
        });
    &NAMES
}

fn implementation_constructors() -> impl Iterator<Item = &'static (String, &'static str)> {
    matrix_constructors()
        .iter()
        .chain(fusion_specs().iter().map(|s| &s.pair))
        .chain(native_attention_constructors())
        .chain(attention_gradient_constructors())
}

fn tile_equality_rules() -> String {
    use std::fmt::Write;
    let mut program = String::new();
    for &(ref name, logical) in matrix_constructors() {
        let (sorts, args) = if logical.contains("Packed") {
            ("Op Op Op", "?a ?b ?d")
        } else {
            ("Op Op", "?a ?b")
        };
        let _ = writeln!(
            program,
            "(constructor {name} ({sorts}) Op)\n(rewrite ({logical} {args}) ({name} {args}))"
        );
    }
    for spec in fusion_specs() {
        let (ref name, logical) = spec.pair;
        let (sorts, args) = ("Op Op", "?a ?b");
        let _ = writeln!(program, "(constructor {name} ({sorts}) Op)");
        match spec.kind {
            FusionRuleKind::FusePrologue => {
                let _ = writeln!(
                    program,
                    "(rewrite ({logical} {args}) ({name} {args}) :when ((CanFusePrologue ?a)))"
                );
            }
            FusionRuleKind::UnfusePrologue => {
                let _ = writeln!(
                    program,
                    "(rewrite ({logical} {args}) ({name} {args}) :when ((HasGatherPrologue ?a)))"
                );
            }
            FusionRuleKind::UnfuseEpilogue => {
                let _ = writeln!(
                    program,
                    "(rule ((= ?e ({logical} {args})) (CanUnfuseEpi ?e)) ((union ?e ({name} {args}))))"
                );
            }
        }
    }
    for &(ref name, logical) in native_attention_constructors() {
        let (sorts, args) = if logical == "AttentionForward" {
            ("i64 Op Op Op", "?id ?q ?k ?v")
        } else {
            ("i64 Op Op Op Op", "?id ?do ?q ?k ?v")
        };
        let _ = writeln!(
            program,
            "(constructor {name} ({sorts}) Op)\n\
             (rewrite ({logical} {args}) ({name} {args})\n\
               :when ((AttentionNativeF32 ?id)))"
        );
    }
    for &(ref name, logical) in attention_gradient_constructors() {
        let cap = name.split_once("__").unwrap().1;
        let _ = writeln!(
            program,
            "(constructor {name} (i64 Op Op Op Op) Op)\n\
             (rewrite ({logical} ?id ?do ?q ?k ?v) ({name} ?id ?do ?q ?k ?v)\n\
               :when ((AttentionLayout ?id {cap})))"
        );
    }
    program
}

/// Interns a constructor name to the `'static` string used as the
/// structural-index key.
fn static_constructor(name: &str) -> Result<&'static str, String> {
    if name.contains("__") {
        if let Some(entry) = matrix_constructors()
            .iter()
            .chain(fusion_specs().iter().map(|s| &s.pair))
            .find(|entry| entry.0 == name)
        {
            return Ok(entry.0.as_str());
        }
    }
    const OTHERS: [&str; 10] = [
        "Add",
        "Mul",
        "Relu",
        "Sigmoid",
        "Neg",
        "Transpose",
        "Silu",
        "SwiGLU",
        "Gelu",
        "GeGLU",
    ];
    MATRIX_FAMILIES
        .into_iter()
        .chain(OTHERS)
        .find(|&logical| logical == name)
        .ok_or_else(|| format!("unknown constructor {name}"))
}

fn lit_node_id(dag: &TermDag, term_id: TermId) -> Result<usize, String> {
    match *dag.get(term_id) {
        Term::Lit(Literal::Int(v)) => Ok(v as usize),
        ref other => Err(format!("expected node-id literal, got {:?}", other)),
    }
}

/// Structural memo of the existing graph for named constructors, so
/// term resolution finds each instance's own nodes (and never duplicates
/// an existing equivalent node).
fn build_structural_index(g: &Graph) -> StructuralIndex {
    let mut index = HashMap::new();
    for node in g.nodes() {
        if let Some(name) = named_constructor(&node.op) {
            index.insert((name, node.inputs.clone(), node.precision_key()), node.id);
        }
    }
    index
}

/// Nop out nodes no longer reachable from any output. Parameters and
/// inputs are kept even when dead — `set_parameter`/`set_input` address
/// them by name (e.g. the packed-SwiGLU sources feed derived params).
/// CacheWrite executes for its side effect (it mutates the cache buffer
/// in place; decode graphs never read its result), so it is a root.
pub(crate) fn sweep_dead_nodes(g: &mut Graph) {
    let n = g.nodes().len();
    let mut live = vec![false; n];
    let mut stack: Vec<usize> = g.outputs().iter().map(|&o| o as usize).collect();
    stack.extend(
        g.nodes()
            .iter()
            .filter(|node| matches!(node.op, Op::CacheWrite))
            .map(|node| node.id as usize),
    );
    while let Some(id) = stack.pop() {
        if live[id] {
            continue;
        }
        live[id] = true;
        stack.extend(g.nodes()[id].inputs.iter().map(|&i| i as usize));
    }
    for id in 0..n {
        let node = &mut g.nodes_mut()[id];
        if !live[id] && !matches!(node.op, Op::Nop | Op::Parameter { .. } | Op::Input { .. }) {
            node.op = Op::Nop;
            node.inputs.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// Direct graph passes outside the e-graph (inference-only rewrites that
// the training path cannot differentiate through).
// ---------------------------------------------------------------------------

/// Fuse Silu(GroupNorm(x, w, b)) → GroupNormSilu(x, w, b)
///
/// Only fuses if the GroupNorm result is used exclusively by this Silu.
/// This is inference-only (backward pass can't differentiate through the fused op).
pub fn apply_group_norm_silu_fusions(graph: &mut Graph, fusions: &mut Vec<(String, u32)>) {
    let node_ids: Vec<usize> = (0..graph.nodes().len()).collect();
    for &id in &node_ids {
        let node = &graph.nodes()[id];
        if !matches!(node.op, Op::Silu) {
            continue;
        }
        let gn_id = node.inputs[0];
        let gn_node = graph.node(gn_id);
        let (num_groups, eps, channels, spatial) = match gn_node.op {
            Op::GroupNorm {
                num_groups,
                eps,
                channels,
                spatial,
            } => (num_groups, eps, channels, spatial),
            _ => continue,
        };
        // Only fuse if GroupNorm has a single consumer
        let gn_use_count = graph
            .nodes()
            .iter()
            .filter(|n| n.inputs.contains(&gn_id) && !matches!(n.op, Op::Nop))
            .count();
        if gn_use_count != 1 {
            continue;
        }
        if graph.is_output(gn_id) {
            continue;
        }
        let (x, w, b) = (gn_node.inputs[0], gn_node.inputs[1], gn_node.inputs[2]);
        // Rewrite Silu node to GroupNormSilu
        graph.nodes_mut()[id].op = Op::GroupNormSilu {
            num_groups,
            eps,
            channels,
            spatial,
        };
        graph.nodes_mut()[id].inputs = vec![x, w, b];
        // Mark old GroupNorm as Nop
        graph.nodes_mut()[gn_id as usize].op = Op::Nop;
        fusions.push(("GroupNorm+Silu→GroupNormSilu".to_string(), id as u32));
    }
}

/// Rewrite 3×3 stride-1 convolutions, and their input gradients, to
/// Winograd F(2,3).
///
/// The input gradient of such a convolution with padding `p ≤ 2` is itself
/// a 3×3 stride-1 convolution of the output gradient, with the kernel
/// flipped and its channels transposed, at padding `2 - p`
/// (`WinogradConv2d { adjoint: true }`). Weight gradients stay direct.
///
/// Run on the final graph: autodiff differentiates the direct convolution.
pub fn apply_winograd_conv_fusions(
    graph: &mut Graph,
    fusions: &mut Vec<(String, u32)>,
    config: &OptimizeConfig,
) {
    if config.no_winograd {
        log::info!("Winograd convolution disabled by OptimizeConfig::no_winograd");
        return;
    }
    for id in 0..graph.nodes().len() {
        let node = &graph.nodes()[id];
        // Winograd's transforms and products have F32 storage contracts.
        if node
            .inputs
            .iter()
            .any(|&input| graph.node(input).ty.dtype != crate::graph::DType::F32)
        {
            continue;
        }
        let (rewrite, name) = match node.op {
            Op::Conv2d {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h: 3,
                kernel_w: 3,
                stride: 1,
                padding_h,
                padding_w,
            } if padding_h == padding_w => (
                Op::WinogradConv2d {
                    in_channels,
                    in_h,
                    in_w,
                    out_channels,
                    padding: padding_h,
                    adjoint: false,
                },
                "Conv2d(3x3)→WinogradConv2d",
            ),
            Op::Conv2dGradInput {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h: 3,
                kernel_w: 3,
                stride: 1,
                padding_h,
                padding_w,
            } if padding_h == padding_w && padding_h <= 2 => (
                Op::WinogradConv2d {
                    in_channels: out_channels,
                    in_h: in_h + 2 * padding_h - 2,
                    in_w: in_w + 2 * padding_h - 2,
                    out_channels: in_channels,
                    padding: 2 - padding_h,
                    adjoint: true,
                },
                "Conv2dGradInput(3x3)→WinogradConv2d",
            ),
            _ => continue,
        };
        // Input/output transforms are O(tiles) while the matmul savings are
        // O(tiles × channels): small channel counts stay on the direct GEMM.
        let Op::WinogradConv2d {
            in_channels,
            out_channels,
            ..
        } = rewrite
        else {
            unreachable!()
        };
        if in_channels * out_channels < 4096 {
            continue;
        }
        graph.nodes_mut()[id].op = rewrite;
        fusions.push((name.to_string(), id as u32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_traffic_does_not_charge_integer_node_ids() {
        let mut egraph = egglog::EGraph::default();
        egraph
            .parse_and_run_program(
                None,
                "(datatype Op (Leaf i64) (Op1 i64 Op))
                 (let a (Leaf 0)) (let b (Op1 1 a))",
            )
            .unwrap();
        let a = lookup_value(&egraph, "a", &[]).unwrap();
        let b = lookup_value(&egraph, "b", &[]).unwrap();
        assert_eq!(b, egraph.base_to_value(1i64));
        let cost = FusionCostModel::with_sizes(HashMap::from([(a, 1024), (b, 2048)]));
        let extractor = Extractor::compute_costs_from_rootsorts(None, &egraph, cost);
        let (bytes, _) = extractor
            .extract_best(&egraph, &mut TermDag::default(), b)
            .unwrap();
        assert_eq!(bytes, 1024 + 2048);

        let mut egraph = rule_graph(true, true);
        egraph
            .parse_and_run_program(
                None,
                "(let a (Leaf 0)) (let b (Leaf 1)) (let c (MatMul a b)) (run 4)",
            )
            .unwrap();
        let a = lookup_value(&egraph, "a", &[]).unwrap();
        let b = lookup_value(&egraph, "b", &[]).unwrap();
        let c = lookup_value(&egraph, "c", &[]).unwrap();
        let costs = FusionCostModel::with_sizes(HashMap::from([(a, 512), (b, 1024), (c, 256)]));
        let sort = egraph.get_sort_by_name("Op").unwrap().clone();
        let extractor = Extractor::compute_costs_from_rootsorts(Some(vec![sort]), &egraph, costs);
        for (cost, _) in extractor.extract_variants(
            &egraph,
            &mut TermDag::default(),
            c,
            MATRIX_IMPLEMENTATIONS.len() + 1,
        ) {
            assert_eq!(
                cost,
                512 + 1024 + 256,
                "a tile must not get cheaper tensor bytes"
            );
        }
    }

    /// Graphs without a fusible pattern come out of the optimizer as written.
    #[test]
    fn non_fusible_graphs_are_unchanged() {
        let mut mlp = Graph::new();
        let x = mlp.input("x", &[4, 784]);
        let w1 = mlp.parameter("w1", &[784, 128]);
        let mm1 = mlp.matmul(x, w1);
        let h1 = mlp.relu(mm1);
        let w2 = mlp.parameter("w2", &[128, 10]);
        let mm2 = mlp.matmul(h1, w2);
        let h2 = mlp.relu(mm2);
        mlp.set_outputs(vec![h2]);

        let mut matmul = Graph::new();
        let x = matmul.input("x", &[2, 1024]);
        let w = matmul.parameter("w", &[1024, 64]);
        let y = matmul.matmul(x, w);
        matmul.set_outputs(vec![y]);

        let mut elementwise = Graph::new();
        let a = elementwise.input("a", &[4, 8]);
        let b = elementwise.input("b", &[4, 8]);
        let sum = elementwise.add(a, b);
        let neg = elementwise.neg(sum);
        elementwise.set_outputs(vec![neg]);

        let mut pools = Graph::new();
        let x = pools.input("x", &[64 * 8 * 8]);
        let pool = pools.max_pool_2d(x, 1, 64, 8, 8, 2, 2, 2, 0);
        let gap = pools.global_avg_pool(pool, 1, 64, 16);
        pools.set_outputs(vec![gap]);

        // The same operators, possibly reordered.
        let ops = |g: &Graph| {
            let mut ops: Vec<_> = g.nodes().iter().map(|n| format!("{:?}", n.op)).collect();
            ops.sort();
            ops
        };
        for g in [mlp, matmul, elementwise, pools] {
            let (opt, report) = optimize_with_report(&g);
            assert!(report.fusions_applied.is_empty(), "{report}");
            assert!(format!("{report}").contains("Optimization Report"));
            assert_eq!(ops(&opt), ops(&g));
            for (&before, &after) in g.outputs().iter().zip(opt.outputs()) {
                assert_eq!(
                    std::mem::discriminant(&opt.node(after).op),
                    std::mem::discriminant(&g.node(before).op)
                );
            }
        }
    }

    /// Chains of identical products on one weight keep every link. With
    /// bindings `$n1` and `$n10`..`$n19` present, egglog 3.0 minted colliding
    /// fresh names and extracted eleven products as one `w·w`.
    #[test]
    fn deep_shared_weight_chains_keep_their_length() {
        for depth in [9, 10, 11, 12, 30, 120] {
            let mut g = Graph::new();
            let x = g.input("x", &[8, 8]);
            let w = g.parameter("w", &[8, 8]);
            let mut y = x;
            for _ in 0..depth {
                y = g.matmul(y, w);
            }
            g.set_outputs(vec![y]);
            let opt = optimize(&g);
            let mut node = opt.node(opt.outputs()[0]);
            let mut links = 0;
            while matches!(node.op, Op::MatMul) {
                assert_eq!(node.inputs[1], w, "depth {depth}");
                node = opt.node(node.inputs[0]);
                links += 1;
            }
            assert_eq!(links, depth, "depth {depth}");
            assert_eq!(node.id, x, "depth {depth}");
        }
    }

    /// Neg(Neg(x)) at the output collapses to an alias of x.
    #[test]
    fn test_double_neg_collapses() {
        let mut g = Graph::new();
        let a = g.input("a", &[4, 8]);
        let b = g.input("b", &[4, 8]);
        let sum = g.add(a, b);
        let n1 = g.neg(sum);
        let n2 = g.neg(n1);
        g.set_outputs(vec![n2]);

        let opt = optimize(&g);
        // The root is rewritten in place to the collapsed expression
        // (either directly as the Add or as an alias of it).
        let out = opt.node(opt.outputs()[0]);
        assert!(
            matches!(out.op, Op::Add | Op::Identity),
            "expected collapsed root, got {:?}",
            out.op
        );
        // The Neg pair is dead.
        let negs = opt
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::Neg))
            .count();
        assert_eq!(negs, 0, "dead Neg nodes should be swept");
    }

    #[test]
    fn static_rope_identity() {
        for (rows, offset, dynamic) in [(1, 0, false), (1, 1, false), (2, 0, false), (1, 0, true)] {
            let mut g = Graph::new();
            let x = g.input("x", &[rows, 8]);
            let y = if dynamic {
                let pos = g.input_u32("pos", &[1]);
                g.rope_dynamic_offset(x, 10000.0, pos, 4)
            } else {
                g.rope_with_offset(x, 10000.0, offset, 4)
            };
            let grad = g.rope_grad(x, 10000.0, offset, 4);
            g.set_outputs(vec![y, grad]);
            let opt = optimize(&g);
            assert_eq!(
                matches!(opt.node(opt.outputs()[0]).op, Op::Identity),
                rows == 1 && offset == 0 && !dynamic,
                "rows={rows}, offset={offset}, dynamic={dynamic}: {opt}"
            );
            assert_eq!(
                matches!(opt.node(opt.outputs()[1]).op, Op::Identity),
                rows == 1 && offset == 0,
                "rows={rows}, offset={offset}, dynamic={dynamic}: {opt}"
            );
        }
    }

    #[test]
    fn test_egglog_all_ops() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let w = g.parameter("w", &[8, 4]);
        let _c = g.constant(vec![0.0; 32], &[4, 8]);
        let mm = g.matmul(x, w);
        let _a = g.add(mm, mm);
        let _m = g.mul(mm, mm);
        let b = g.parameter("b", &[4]);
        let _ba = g.bias_add(mm, b);
        let _r = g.relu(mm);
        let _s = g.sigmoid(mm);
        let _n = g.neg(mm);
        let _t = g.transpose(mm);
        let _sm = g.softmax(mm);
        let _lsm = g.log_softmax(mm);
        let sa = g.sum_all(mm);
        let _ma = g.mean_all(mm);
        let _gt = g.greater(mm, mm);
        let _cel = g.cross_entropy_loss(mm, mm);
        // Backward ops are encoded too, not skipped.
        let at = g.add_raw_node(
            Op::MatMulAT,
            vec![x, x],
            crate::graph::TensorType::f32(vec![8, 8]),
        );
        let bt = g.add_raw_node(
            Op::MatMulBT,
            vec![x, w],
            crate::graph::TensorType::f32(vec![4, 8]),
        );
        g.set_outputs(vec![sa, at, bt]);

        let program = dump_egglog_program(&g);
        for term in [
            "(datatype Op",
            "(run 4)",
            "(Leaf 0)",
            "(MatMul ",
            "MatMulAT",
            "MatMulBT",
        ] {
            assert!(program.contains(term), "{term} not encoded");
        }
        let mut egraph = egglog::EGraph::default();
        egraph.parse_and_run_program(None, &program).unwrap();
    }

    /// MatMul+Add fusion is handled at plan level (`StoreSlot` with `PerElement`
    /// input) rather than by egglog, so egglog stays purely algebraic and never
    /// duplicates a shared MatMul.
    #[test]
    fn plan_epilogue_fuses_matmul_add_without_duplicating_shared_product() {
        for orientation in 0..3 {
            for commuted in [false, true] {
                let mut g = Graph::new();
                let x = g.input("x", &if orientation == 1 { [8, 4] } else { [4, 8] });
                let w = g.parameter("w", &if orientation == 2 { [4, 8] } else { [8, 4] });
                let b = g.input("bias", &[4, 4]);
                let mm = match orientation {
                    0 => g.matmul(x, w),
                    1 => g.matmul_at(x, w),
                    _ => g.matmul_bt(x, w),
                };
                let out = if commuted { g.add(b, mm) } else { g.add(mm, b) };
                g.set_outputs(vec![out]);

                let opt = optimize(&g);
                assert!(
                    matches!(opt.node(opt.outputs()[0]).op, Op::Add),
                    "egglog leaves MatMul+Add to plan-level StoreSlot fusion"
                );
                let plan = crate::compile::compile(&opt);
                assert_eq!(
                    plan.dispatches.len(),
                    1,
                    "plan-level fuse_epilogues must fold MatMul+Add into 1 dispatch (orientation={orientation}, commuted={commuted})"
                );
                let epi = plan.dispatches[0]
                    .matmul_epilogue
                    .as_ref()
                    .expect("expected StoreSlot epilogue for Add");
                assert_eq!(epi.inputs.len(), 1);
                assert_eq!(epi.inputs[0].map, crate::compile::IndexMap::per_element());
            }
        }
    }

    #[test]
    fn test_optimizer_ablation_modes_share_rewrite_semantics() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let sig = g.sigmoid(x);
        let out = g.mul(x, sig);
        g.set_outputs(vec![out]);

        let (off, off_report) = optimize_with_config(
            &g,
            OptimizeConfig {
                mode: OptimizeMode::Off,
                ..OptimizeConfig::default()
            },
        );
        assert!(matches!(off.node(off.outputs()[0]).op, Op::Mul));
        assert_eq!(off_report.mode, OptimizeMode::Off);

        for mode in [
            OptimizeMode::EgglogWindowed,
            OptimizeMode::EgglogOutlined,
            OptimizeMode::EgglogWhole,
        ] {
            for extraction_cost in [ExtractionCost::AstSize, ExtractionCost::TensorTraffic] {
                let (optimized, report) = optimize_with_config(
                    &g,
                    OptimizeConfig {
                        mode,
                        extraction_cost,
                        saturation_cutoff: 3,
                        ..OptimizeConfig::default()
                    },
                );
                assert!(
                    matches!(optimized.node(optimized.outputs()[0]).op, Op::Silu),
                    "{mode:?}/{extraction_cost:?} did not select the Silu recognition rewrite"
                );
                assert_eq!(report.mode, mode);
                assert_eq!(report.extraction_cost, extraction_cost);
            }
        }
    }

    #[test]
    fn glu_concat_fusion_preserves_orientation_and_format() {
        for transposed in [false, true] {
            for gelu in [false, true] {
                for dtype in [crate::graph::DType::F32, crate::graph::DType::F16] {
                    let mut g = Graph::new();
                    let h = g.input("h", &[3, 12]);
                    let shape = if transposed { vec![7, 12] } else { vec![12, 7] };
                    let mut project = |name: &str| {
                        let w = g.add_raw_node(
                            Op::Parameter { name: name.into() },
                            vec![],
                            TensorType::new(shape.clone(), dtype),
                        );
                        if transposed {
                            g.matmul_bt(h, w)
                        } else {
                            g.matmul(h, w)
                        }
                    };
                    let gate = project("gate");
                    let up = project("up");
                    let out = if gelu {
                        g.geglu(gate, up)
                    } else {
                        g.swiglu(gate, up)
                    };
                    g.set_outputs(vec![out]);
                    if !gelu {
                        let (unpacked, _) = optimize_with_config(
                            &g,
                            OptimizeConfig {
                                pack_swiglu: false,
                                ..Default::default()
                            },
                        );
                        assert!(unpacked.derived_params.is_empty());
                        assert!(matches!(
                            unpacked.node(unpacked.outputs()[0]).op,
                            Op::SwiGLU
                        ));
                    }
                    // Modes share rewrite semantics (see the ablation test);
                    // the extraction cost decides between the candidates.
                    for extraction_cost in [ExtractionCost::AstSize, ExtractionCost::TensorTraffic]
                    {
                        let (opt, _) = optimize_with_config(
                            &g,
                            OptimizeConfig {
                                extraction_cost,
                                ..Default::default()
                            },
                        );
                        let output = opt.node(opt.outputs()[0]);
                        assert!(matches!(
                            (&output.op, gelu),
                            (Op::SwiGLUConcat, false) | (Op::GeGLUConcat, true)
                        ));
                        let mm = opt.node(output.inputs[0]);
                        assert!(matches!(
                            (&mm.op, transposed),
                            (Op::MatMul, false) | (Op::MatMulBT, true)
                        ));
                        assert_eq!(mm.ty.shape, [3, 14]);
                        let weight = opt.node(mm.inputs[1]);
                        assert_eq!(weight.ty.dtype, dtype);
                        assert_eq!(
                            weight.ty.shape,
                            if transposed { [14, 12] } else { [12, 14] }
                        );
                        assert_eq!(opt.derived_params.len(), 1);
                        assert!(matches!(
                            (&opt.derived_params[0].transform, transposed),
                            (crate::graph::ParamTransform::HorizontalConcat, false)
                                | (crate::graph::ParamTransform::VerticalConcat, true)
                        ));
                    }
                }
            }
        }
    }

    /// Extracting a fusion below a generic root appends the fused node. The
    /// optimizer must restore topological order before downstream lifetime
    /// planning sees the rewritten graph.
    #[test]
    fn test_extracted_interior_fusion_is_topologically_ordered() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let sig = g.sigmoid(x);
        let prod = g.mul(x, sig);
        let loss = g.mean_all(prod);
        g.set_outputs(vec![loss]);

        let (opt, report) = optimize_with_report(&g);
        assert!(
            report
                .fusions_applied
                .iter()
                .any(|entry| entry.0.contains("Silu")),
            "no Silu recognition in report"
        );

        let output = opt.node(opt.outputs()[0]);
        assert!(matches!(output.op, Op::MeanAll));
        let fused = opt.node(output.inputs[0]);
        assert!(matches!(fused.op, Op::Silu));
        assert!(
            fused.id < output.id,
            "interior fusion {} must precede consumer {}",
            fused.id,
            output.id,
        );
        for node in opt
            .nodes()
            .iter()
            .filter(|node| !matches!(node.op, Op::Nop))
        {
            assert!(
                node.inputs.iter().all(|&input| input < node.id),
                "node {} has non-topological inputs {:?}",
                node.id,
                node.inputs,
            );
        }
    }

    /// E-graph recognizes x * sigmoid(x) → Silu(x), and silu(gate) * up →
    /// SwiGLU when the activation feeds a gating product.
    #[test]
    fn test_silu_fusion() {
        for gated in [false, true] {
            let mut g = Graph::new();
            let x = g.input("x", &[4, 8]);
            let sig = g.sigmoid(x);
            let mut out = g.mul(x, sig);
            if gated {
                let up = g.input("up", &[4, 8]);
                out = g.mul(out, up);
            }
            g.set_outputs(vec![out]);

            let (opt, _) = optimize_with_report(&g);
            let fused = opt.nodes().iter().any(|n| match n.op {
                Op::Silu => !gated,
                Op::SwiGLU => gated,
                _ => false,
            });
            assert!(fused, "gated={gated}: {:?}", live_ops(&opt));
        }
    }

    /// A shared MatMul feeding both Add and Relu must NOT be duplicated by
    /// egglog or plan-level epilogue fusion: both consumers read the single
    /// shared MatMul output.
    #[test]
    fn test_shared_producer_keeps_both_paths() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 8]);
        let w = g.parameter("w", &[8, 8]);
        let d = g.input("d", &[4, 8]);
        let mm = g.matmul(x, w);
        let add_path = g.add(mm, d);
        let other_path = g.relu(mm);
        g.set_outputs(vec![add_path, other_path]);

        let opt = optimize(&g);
        let matmul_count = opt
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::MatMul | Op::FusedMatMulAdd))
            .count();
        assert_eq!(matmul_count, 1, "shared MatMul must not be duplicated");
        let out0 = opt.node(opt.outputs()[0]);
        assert!(matches!(out0.op, Op::Add));
        let out1 = opt.node(opt.outputs()[1]);
        assert!(matches!(out1.op, Op::Relu));
        assert_eq!(out0.inputs[0], out1.inputs[0]);

        let plan = crate::compile::compile(&opt);
        let mm_dispatches = plan
            .dispatches
            .iter()
            .filter(|d| d.shader.is_matmul())
            .count();
        assert_eq!(mm_dispatches, 1, "compiled plan must keep 1 shared MatMul");
    }

    fn live_ops(g: &Graph) -> Vec<&Op> {
        g.nodes().iter().map(|node| &node.op).collect()
    }

    /// Composites spelled in primitives reach the optimizer recognized: the
    /// egglog rules no longer recognize them, so `optimize` alone leaves a
    /// decomposition as written.
    #[test]
    fn the_optimizer_leaves_decompositions_to_recognition() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 16]);
        let w = g.parameter("w", &[16]);
        let h = g.decomposed_rms_norm(x, w, 1e-6);
        let y = g.decomposed_softmax(h);
        g.set_outputs(vec![y]);
        let opt = optimize(&g);
        assert!(
            opt.nodes().iter().all(|node| node.op.is_primitive()),
            "{:?}",
            live_ops(&opt)
        );
        let opt = optimize(&g.recompose());
        let out = opt.node(opt.outputs()[0]);
        assert!(matches!(out.op, Op::Softmax), "{:?}", live_ops(&opt));
        match opt.node(out.inputs[0]).op {
            Op::RmsNorm { eps } => assert_eq!(eps.to_bits(), 1e-6f32.to_bits()),
            ref other => panic!("expected RmsNorm, got {other:?}"),
        }
        assert_eq!(live_ops(&opt).len(), 4, "{:?}", live_ops(&opt));
    }

    /// Exporters write `x / sqrt(v)` as a reciprocal of a square root,
    /// taken after the broadcast.
    #[test]
    fn reciprocal_square_root_matches_rsqrt() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 16]);
        let w = g.parameter("w", &[16]);
        let square = g.mul(x, x);
        let mean = g.mean_inner(square);
        let mean = g.add_scalar(mean, 1e-6);
        let root = g.sqrt(mean);
        let root = g.broadcast_inner(root, 16);
        let normalized = g.div(x, root);
        let y = g.bias_mul(normalized, w);
        g.set_outputs(vec![y]);
        let opt = optimize(&g.recompose());
        let out = opt.node(opt.outputs()[0]);
        assert!(matches!(out.op, Op::RmsNorm { .. }), "{:?}", live_ops(&opt));
    }

    /// Composites with exact gradients fold in training graphs too, while
    /// the primitives the backward pass reads stay live.
    #[test]
    fn decompositions_fold_in_training_graphs() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 16]);
        let w = g.parameter("w", &[16]);
        let h = g.decomposed_rms_norm(x, w, 1e-5);
        let y = g.decomposed_softmax(h);
        let loss = g.sum_all(y);
        g.set_outputs(vec![loss]);
        let forward = g.recompose_for(crate::Mode::Training);
        let opt = optimize(&crate::autodiff::differentiate(&forward));
        let ops = live_ops(&opt);
        assert!(ops.iter().any(|op| matches!(op, Op::Softmax)), "{ops:?}");
        assert!(
            ops.iter().any(|op| matches!(op, Op::RmsNorm { .. })),
            "{ops:?}"
        );
    }

    /// A near miss stays as written: recognition checks the whole
    /// structure, including the mean's exact factor and which tensor the
    /// max is of.
    #[test]
    fn near_misses_are_not_fused() {
        let mut g = Graph::new();
        let x = g.input("x", &[4, 16]);
        let w = g.parameter("w", &[16]);
        // Mean factor for 8 elements over a 16-wide row.
        let square = g.mul(x, x);
        let sum = g.sum_inner(square);
        let mean = g.scale(sum, 1.0 / 8.0);
        let mean = g.add_scalar(mean, 1e-5);
        let inv = g.rsqrt(mean);
        let inv = g.broadcast_inner(inv, 16);
        let normalized = g.mul(x, inv);
        let not_rms = g.bias_mul(normalized, w);
        // Shifted by another tensor's maximum.
        let z = g.input("z", &[4, 16]);
        let max = g.max_inner(z);
        let max = g.broadcast_inner(max, 16);
        let shifted = g.sub(x, max);
        let e = g.exp(shifted);
        let total = g.sum_inner(e);
        let inv = g.recip(total);
        let inv = g.broadcast_inner(inv, 16);
        let not_softmax = g.mul(e, inv);
        g.set_outputs(vec![not_rms, not_softmax]);

        let opt = optimize(&g.recompose());
        assert!(
            opt.nodes()
                .iter()
                .all(|node| !matches!(node.op, Op::Softmax | Op::RmsNorm { .. })),
            "{:?}",
            live_ops(&opt)
        );
    }

    #[test]
    fn egraph_discovers_view_commutation_transpose_folding_and_duality() {
        // 1. Transpose(Relu(Transpose(x))) -> Relu(x).
        {
            let mut g = Graph::new();
            let x = g.input("x", &[8, 16]);
            let t1 = g.transpose(x);
            let r = g.relu(t1);
            let t2 = g.transpose(r);
            g.set_outputs(vec![t2]);
            let opt = optimize(&g);
            let ops = live_ops(&opt);
            assert!(
                ops.iter().all(|op| !matches!(op, Op::Transpose)),
                "expected both transposes to cancel through Relu: {ops:?}"
            );
            assert!(ops.iter().any(|op| matches!(op, Op::Relu)));
        }

        // 2. MatMul(Relu(Transpose(a)), b) -> MatMulAT(Relu(a), b) with zero transposes.
        {
            let mut g = Graph::new();
            let a = g.input("a", &[16, 8]);
            let b = g.parameter("b", &[16, 12]);
            let at = g.transpose(a);
            let r = g.relu(at);
            let out = g.matmul(r, b);
            g.set_outputs(vec![out]);
            let opt = optimize(&g);
            let ops = live_ops(&opt);
            assert!(
                ops.iter().all(|op| !matches!(op, Op::Transpose)),
                "expected Transpose to commute past Relu and fold into MatMulAT: {ops:?}"
            );
            assert!(ops.iter().any(|op| matches!(op, Op::MatMulAT)));
        }

        // 3. Transpose(MatMulAT(a, b)) -> MatMulAT(b, a) and Transpose(MatMulBT(a, b)) -> MatMulBT(b, a).
        {
            let mut g = Graph::new();
            let a = g.input("a", &[16, 8]);
            let b = g.parameter("b", &[16, 12]);
            let mm = g.matmul_at(a, b);
            let out = g.transpose(mm);
            g.set_outputs(vec![out]);
            let opt = optimize(&g);
            let ops = live_ops(&opt);
            assert!(
                ops.iter().all(|op| !matches!(op, Op::Transpose)),
                "expected MatMulAT duality to eliminate Transpose: {ops:?}"
            );
            let out_node = opt.node(opt.outputs()[0]);
            assert!(matches!(out_node.op, Op::MatMulAT));
            assert_eq!(out_node.inputs, vec![b, a]);
        }
        {
            let mut g = Graph::new();
            let a = g.input("a", &[8, 16]);
            let b = g.parameter("b", &[12, 16]);
            let mm = g.matmul_bt(a, b);
            let out = g.transpose(mm);
            g.set_outputs(vec![out]);
            let opt = optimize(&g);
            let ops = live_ops(&opt);
            assert!(
                ops.iter().all(|op| !matches!(op, Op::Transpose)),
                "expected MatMulBT duality to eliminate Transpose: {ops:?}"
            );
            let out_node = opt.node(opt.outputs()[0]);
            assert!(matches!(out_node.op, Op::MatMulBT));
            assert_eq!(out_node.inputs, vec![b, a]);
        }

        // 4. Shared product: Transpose(MatMulBT(q, k)) alongside Relu(MatMulBT(q, k))
        //    must NOT duplicate the MatMulBT to eliminate the Transpose.
        {
            let mut g = Graph::new();
            let q = g.input("q", &[64, 512]);
            let k = g.input("k", &[128, 512]);
            let s = g.matmul_bt(q, k);
            let t = g.transpose(s);
            let r = g.relu(s);
            g.set_outputs(vec![t, r]);
            let opt = optimize(&g);
            let ops = live_ops(&opt);
            let matmuls = ops
                .iter()
                .filter(|op| matches!(op, Op::MatMulBT | Op::MatMul | Op::MatMulAT))
                .count();
            assert_eq!(
                matmuls, 1,
                "shared MatMulBT must not be duplicated by transpose duality: {ops:?}"
            );
            assert!(
                ops.iter().any(|op| matches!(op, Op::Transpose)),
                "expected Transpose to remain when MatMulBT is shared: {ops:?}"
            );
        }
    }

    #[test]
    fn repeated_region_intersects_global_use_facts_across_all_instances() {
        // 4 identical layers: `mm = MatMulBT(h, w); h = Transpose(mm)`.
        // When only the final `h` is an output, every instance's `mm` is
        // single-use private so `SingleUse` is asserted for the region.
        // When the LAST layer's `mm` is ALSO a graph output, `SingleUse` must
        // NOT be asserted for the repeated region so `Transpose(MatMulBT)`
        // duality cannot duplicate the shared last-layer product.
        let build = |expose_last_mm: bool| {
            let mut g = Graph::new();
            let mut h = g.input("x", &[8, 8]);
            let mut last_mm = 0;
            for l in 0..8 {
                let w = g.parameter(&format!("w{l}"), &[8, 8]);
                let b = g.parameter(&format!("b{l}"), &[8]);
                let mm = g.matmul_bt(h, w);
                let t = g.transpose(mm);
                h = g.bias_add(t, b);
                last_mm = mm;
            }
            if expose_last_mm {
                g.set_outputs(vec![h, last_mm]);
            } else {
                g.set_outputs(vec![h]);
            }
            g
        };

        let private_g = build(false);
        let region = crate::outline::detect_repeated_regions(&private_g)[0];
        let seg = Segment {
            ids: (region.start..region.start + region.period).collect(),
            shifts: (0..region.count).map(|i| i * region.period).collect(),
        };
        let mm0 = seg
            .ids
            .iter()
            .copied()
            .find(|&id| matches!(private_g.nodes()[id].op, Op::MatMulBT))
            .unwrap();
        let private_uses = GraphUseInfo::of(&private_g);
        let (private_prog, _) = segment_program(&private_g, &seg, &private_uses, true);
        assert!(
            private_prog.contains(&format!("(SingleUse {})", binding(mm0))),
            "expected SingleUse when every repeated instance is private:\n{private_prog}"
        );
        assert!(
            private_prog.contains(&format!("(CanUnfuseEpi {})", binding(mm0))),
            "expected CanUnfuseEpi when every repeated instance is private:\n{private_prog}"
        );

        let shared_last_g = build(true);
        let shared_uses = GraphUseInfo::of(&shared_last_g);
        let (shared_prog, _) = segment_program(&shared_last_g, &seg, &shared_uses, true);
        assert!(
            !shared_prog.contains(&format!("(SingleUse {})", binding(mm0))),
            "must NOT assert SingleUse when the last repeated instance is a graph output:\n{shared_prog}"
        );
        assert!(
            !shared_prog.contains(&format!("(CanUnfuseEpi {})", binding(mm0))),
            "must NOT assert CanUnfuseEpi when the last repeated instance is a graph output:\n{shared_prog}"
        );
    }

    #[test]
    fn segmented_cut_edge_preserves_global_search_facts_and_plan_fusion() {
        // Multi-consumer RmsNorm feeding 3 MatMuls (Q/K/V) + BiasAdd + Relu,
        // forced across egglog segment cut edges via `saturation_cutoff = 2`.
        let mut g = Graph::new();
        let x = g.input("x", &[128, 64]);
        let nw = g.parameter("nw", &[64]);
        let norm = g.rms_norm(x, nw, 1e-5);
        let mut outs = Vec::new();
        for name in ["q", "k", "v"] {
            let w = g.parameter(&format!("w_{name}"), &[64, 64]);
            let b = g.parameter(&format!("b_{name}"), &[64]);
            let mm = g.matmul(norm, w);
            let biased = g.bias_add(mm, b);
            outs.push(g.relu(biased));
        }
        g.set_outputs(outs);

        // 1. Cut-edge external node `norm` in a consumer-only segment still
        //    carries global `(HasGatherPrologue ...)` from `GraphUseInfo`.
        let first_mm = g
            .nodes()
            .iter()
            .find(|n| matches!(n.op, Op::MatMul))
            .unwrap()
            .id as usize;
        let seg = Segment {
            ids: vec![first_mm],
            shifts: vec![0],
        };
        let uses = GraphUseInfo::of(&g);
        let (prog, externals) = segment_program(&g, &seg, &uses, true);
        assert!(externals.contains(&(norm as usize)));
        assert!(
            prog.contains(&format!("(HasGatherPrologue {})", binding(norm))),
            "global HasGatherPrologue fact for multi-consumer RmsNorm must cross cut edges:\n{prog}"
        );

        // 2. Windowed segmentation (`saturation_cutoff = 2`) and whole-graph
        //    optimization compile to the exact same fused ExecutionPlan (with
        //    RmsNormRsqrt + 3 MatMuls carrying both prologue and epilogue).
        let (whole_opt, _) = optimize_with_config(
            &g,
            OptimizeConfig {
                mode: OptimizeMode::EgglogWhole,
                ..Default::default()
            },
        );
        let (windowed_opt, _) = optimize_with_config(
            &g,
            OptimizeConfig {
                mode: OptimizeMode::EgglogWindowed,
                saturation_cutoff: 2,
                ..Default::default()
            },
        );
        let mut whole_plan = crate::compile::compile(&whole_opt);
        let mut windowed_plan = crate::compile::compile(&windowed_opt);
        let f16 = crate::codegen::CoopConfig::square(16, true);
        crate::compile::lower::select_variants(&mut whole_plan, Some(&f16), true, false);
        crate::compile::lower::select_variants(&mut windowed_plan, Some(&f16), true, false);
        assert_eq!(whole_plan.dispatches.len(), 4);
        assert_eq!(windowed_plan.dispatches.len(), 4);
        assert_eq!(
            whole_plan.dispatch_inventory(),
            windowed_plan.dispatch_inventory()
        );
        assert_eq!(
            whole_plan.dataflow_digest(),
            windowed_plan.dataflow_digest()
        );
    }
}
