//! Bounded equivalent-region extraction for measured implementation selection.
//!
//! This uses the existing egglog rules and graph reconstruction. It deliberately
//! accepts a bounded region and extracts its observable roots together. Timing
//! roots independently would double-count shared work. Each candidate is tuned before
//! comparing its complete execution, not ranked by its untuned kernel timings.

use super::{FusionCostModel, Segment, Stamper};

use crate::{Graph, graph::Op};
use egglog::{
    Term, TermDag, TermId, Value,
    extract::{CostModel, Extractor},
};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::Arc,
};

pub(crate) struct Candidate {
    pub graph: Graph,
    pub expression: String,
}

pub(crate) struct SearchSpace {
    pub candidates: Vec<Candidate>,
    pub truncated: bool,
}

/// Device capabilities after applying the session's precision policy. Only
/// measured extraction receives this target; ordinary extraction has no native
/// attention implementation equalities.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Target {
    pub caps: crate::codegen::CoopCaps,
    pub shared_memory_bytes: u32,
    pub forward_coop: bool,
}

impl Target {
    fn admits_native_attention(self, graph: &Graph, node: &crate::graph::Node) -> bool {
        use crate::kernels::{
            Family, attention,
            attention_grad::{self, Operands, Part, Path},
        };
        // Native8 backward already has an established default. These additions
        // expose native16 without changing that platform's search frontier.
        if self.caps.f32_tile != 16 {
            return false;
        }
        match node.op {
            Op::MultiHeadAttn {
                num_heads,
                head_dim,
                ..
            }
            | Op::CausalAttention {
                num_heads,
                head_dim,
                ..
            }
            | Op::SlidingWindowAttention {
                num_heads,
                head_dim,
                ..
            } => {
                self.forward_coop
                    && attention::admits_cooperative_f32(
                        graph.node(node.inputs[0]).ty.shape[0] as u32,
                        head_dim,
                        num_heads,
                        self.caps,
                        self.shared_memory_bytes,
                    )
            }
            Op::MultiHeadAttnGradQ {
                num_heads,
                head_dim,
                ..
            }
            | Op::MultiHeadAttnGradK {
                num_heads,
                head_dim,
                ..
            } => {
                let (part, rows, other, heads) = match node.op {
                    Op::MultiHeadAttnGradQ { .. } => (Part::Q, 1, 2, num_heads),
                    Op::MultiHeadAttnGradK { num_kv_heads, .. } => (Part::KV, 2, 1, num_kv_heads),
                    _ => unreachable!(),
                };
                Path::Cooperative(Operands::F32)
                    .admits(
                        &attention_grad::Problem {
                            part,
                            rows: graph.node(node.inputs[rows]).ty.shape[0] as u32,
                            other_rows: graph.node(node.inputs[other]).ty.shape[0] as u32,
                            heads,
                            head_dim,
                            ept_cap: 0,
                            pinned: false,
                        },
                        &attention_grad::Target {
                            cooperative_f32: true,
                            cooperative_f16: false,
                            shared_memory_bytes: self.shared_memory_bytes,
                            reduced_precision: false,
                            prefer: None,
                        },
                    )
                    .is_ok()
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Edge {
    head: String,
    inputs: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Cost {
    forbidden: usize,
    estimate: u64,
    // Prefer implementation alternatives only when logical estimates tie.
    unscheduled: usize,
}

impl egglog::extract::Cost for Cost {
    fn identity() -> Self {
        Self {
            forbidden: 0,
            estimate: 0,
            unscheduled: 0,
        }
    }
    fn unit() -> Self {
        Self {
            forbidden: 0,
            estimate: 1,
            unscheduled: 0,
        }
    }
    fn combine(self, other: &Self) -> Self {
        Self {
            forbidden: self.forbidden.saturating_add(other.forbidden),
            estimate: self.estimate.saturating_add(other.estimate),
            unscheduled: self.unscheduled.saturating_add(other.unscheduled),
        }
    }
}

#[derive(Clone)]
struct Excluding {
    costs: FusionCostModel,
    forbidden: Arc<[Edge]>,
}

impl CostModel<Cost> for Excluding {
    fn base_value_cost(&self, _: &egglog::EGraph, _: &egglog::ArcSort, _: Value) -> Cost {
        Cost {
            forbidden: 0,
            estimate: 0,
            unscheduled: 0,
        }
    }

    fn fold(&self, _: &str, children: &[Cost], head: Cost) -> Cost {
        use egglog::extract::Cost as _;
        children
            .iter()
            .fold(head, |cost, child| cost.combine(child))
    }

    fn enode_cost(
        &self,
        egraph: &egglog::EGraph,
        func: &egglog::Function,
        enode: &egglog::Enode<'_>,
    ) -> Cost {
        Cost {
            forbidden: usize::from(
                self.forbidden
                    .binary_search_by(|edge| {
                        edge.head
                            .as_str()
                            .cmp(func.name())
                            .then_with(|| edge.inputs.as_slice().cmp(enode.children))
                    })
                    .is_ok(),
            ),
            estimate: self.costs.enode_cost(egraph, func, enode),
            unscheduled: if super::implementation_family(func.name()) == Some(func.name()) {
                2
            } else if super::is_fusion_constructor(func.name()) {
                1
            } else {
                0
            },
        }
    }
}

fn edges(
    egraph: &egglog::EGraph,
    terms: &TermDag,
    root: TermId,
) -> Result<Vec<(Value, Edge)>, String> {
    let mut result = Vec::new();
    let mut values = vec![None; terms.size()];
    let mut stack = vec![(root, false)];
    while let Some((id, expanded)) = stack.pop() {
        if values[id].is_some() {
            continue;
        }
        let value = match *terms.get(id) {
            Term::App(ref head, ref args) => {
                if !expanded {
                    stack.push((id, true));
                    stack.extend(args.iter().rev().map(|&arg| (arg, false)));
                    continue;
                }
                let inputs: Vec<_> = args.iter().map(|&arg| values[arg].unwrap()).collect();
                let value = super::lookup_value(egraph, head, &inputs)
                    .ok_or("extracted term is missing from the e-graph")?;
                if head != "Leaf" {
                    result.push((
                        value,
                        Edge {
                            head: head.clone(),
                            inputs,
                        },
                    ));
                }
                value
            }
            Term::Lit(egglog::ast::Literal::Int(value)) => egraph.base_to_value(value),
            _ => return Err("expected an operator or node-id literal".into()),
        };
        values[id] = Some(value);
    }
    Ok(result)
}

/// Retain equivalent implementations before lowering or kernel tuning.
///
/// Egglog's extractor reconstructs each candidate. Excluding a selected e-node
/// exposes alternative choices, including inside children. This is bounded
/// enumeration, not a globally optimal or k-best schedule search. The estimate
/// orders exploration only; callers must measure complete lowered candidates.
/// `truncated` reports an unfinished search. No GPU measurement happens here.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn candidates(
    graph: &Graph,
    config: super::OptimizeConfig,
    limit: usize,
    target: Target,
) -> Result<SearchSpace, String> {
    let uses = super::GraphUseInfo::of(graph);
    candidates_with_uses(graph, &uses, config, limit, target)
}

pub(crate) fn candidates_with_uses(
    graph: &Graph,
    uses: &super::GraphUseInfo,
    config: super::OptimizeConfig,
    limit: usize,
    target: Target,
) -> Result<SearchSpace, String> {
    let cutoff = config.saturation_cutoff.min(super::SATURATION_CUTOFF);
    if graph.nodes().len() <= cutoff {
        // Escaping values are extracted together; returned graphs preserve the
        // original inputs, parameters and outputs.
        if limit == 0 || graph.nodes().is_empty() {
            return Err("expected a bounded region and a positive candidate limit".into());
        }
        let segment = Segment {
            ids: (0..graph.nodes().len())
                .filter(|&id| !matches!(graph.nodes()[id].op, Op::Nop))
                .collect(),
            shifts: vec![0],
        };
        return segment_candidates(graph, segment, uses, config, limit, target);
    }
    // Parameters and opaque operators need not consume the saturation bound.
    // Extract the rewritable operators together, including independent
    // projections that outlining otherwise leaves outside the repeated body.
    // Do not use sparse regions across mutations: effects need ordered cut edges.
    let ids: Vec<_> = graph
        .nodes()
        .iter()
        .filter(|node| {
            super::named_constructor(&node.op).is_some()
                || target.admits_native_attention(graph, node)
        })
        .map(|node| node.id as usize)
        .collect();
    if limit == 0
        || ids.is_empty()
        || ids.len() > cutoff
        || graph.nodes().iter().any(|node| {
            matches!(
                node.op,
                Op::CacheWrite | Op::CacheWritePrefix | Op::ScatterAdd { .. }
            )
        })
    {
        return Err("rewritable operators exceed a bounded pure region".into());
    }
    segment_candidates(
        graph,
        Segment {
            ids,
            shifts: vec![0],
        },
        uses,
        config,
        limit,
        target,
    )
}

/// Apply each extracted alternative to all verified instances, then return the
/// complete model. Parameters and cut-edge placement remain model properties,
/// not newly introduced host-visible region inputs. `region` must be one that
/// [`crate::outline::detect_repeated_regions`] found in `graph`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn repeated_candidates(
    graph: &Graph,
    region: crate::outline::Region,
    config: super::OptimizeConfig,
    limit: usize,
    target: Target,
) -> Result<SearchSpace, String> {
    let uses = super::GraphUseInfo::of(graph);
    repeated_candidates_with_uses(graph, region, &uses, config, limit, target)
}

/// Same as [`repeated_candidates`], reusing precomputed graph-wide [`super::GraphUseInfo`].
pub(crate) fn repeated_candidates_with_uses(
    graph: &Graph,
    region: crate::outline::Region,
    uses: &super::GraphUseInfo,
    config: super::OptimizeConfig,
    limit: usize,
    target: Target,
) -> Result<SearchSpace, String> {
    debug_assert!(crate::outline::detect_repeated_regions(graph).contains(&region));
    if limit == 0 || region.period > super::SATURATION_CUTOFF {
        return Err("expected a verified repeated region and a positive candidate limit".into());
    }
    segment_candidates(
        graph,
        Segment {
            ids: (region.start..region.start + region.period)
                .filter(|&id| !matches!(graph.nodes()[id].op, Op::Nop))
                .collect(),
            shifts: (0..region.count).map(|i| i * region.period).collect(),
        },
        uses,
        config,
        limit,
        target,
    )
}

/// Search derivative layouts after differentiation. Forward values and mask
/// metadata stay opaque; dQ and dK/dV are separate implementation families.
pub(crate) fn backward_candidates(
    graph: &Graph,
    config: super::OptimizeConfig,
    limit: usize,
    target: Target,
) -> Result<SearchSpace, String> {
    let ids: Vec<_> = graph
        .nodes()
        .iter()
        .filter(|node| super::attention_gradient_constructor(&node.op).is_some())
        .map(|node| node.id as usize)
        .collect();
    if ids.is_empty() || limit == 0 {
        return Ok(SearchSpace {
            candidates: Vec::new(),
            truncated: false,
        });
    }
    if ids.len() > config.saturation_cutoff.min(super::SATURATION_CUTOFF) {
        return Err("attention gradients exceed a bounded region".into());
    }
    let uses = super::GraphUseInfo::of(graph);
    segment_candidates(
        graph,
        Segment {
            ids,
            shifts: vec![0],
        },
        &uses,
        config,
        limit,
        target,
    )
}

fn segment_candidates(
    graph: &Graph,
    segment: Segment,
    uses: &super::GraphUseInfo,
    config: super::OptimizeConfig,
    limit: usize,
    target: Target,
) -> Result<SearchSpace, String> {
    if graph
        .nodes()
        .iter()
        .any(|node| node.inputs.iter().any(|&id| id >= node.id))
    {
        return Err("region search requires topologically ordered nodes".into());
    }
    let roots = super::segment_roots(graph, &segment);
    if roots.is_empty() {
        return Err("region has no observable output".into());
    }
    let (full_precision, is_derivative) = graph.node(roots[0] as u32).precision_key();
    for id in segment
        .shifts
        .iter()
        .flat_map(|shift| segment.ids.iter().map(move |id| id + shift))
    {
        let node = &graph.nodes()[id];
        match node.op {
            Op::Input { .. } | Op::Parameter { .. } | Op::Constant { .. } | Op::Fill { .. } => {
                continue;
            }
            Op::CacheWrite | Op::CacheWritePrefix | Op::ScatterAdd { .. } => {
                return Err("stateful regions need an explicit mutation contract".into());
            }
            _ => {}
        }
        if node.precision_key() != (full_precision, is_derivative) {
            return Err("region crosses a precision boundary".into());
        }
        if !(1..=6).contains(&node.inputs.len()) {
            return Err("region contains an unsupported operator arity".into());
        }
    }
    let (body, externals) = super::segment_program(graph, &segment, uses, true);
    let mut program = String::new();
    for &id in &segment.ids {
        // Every repeated instance must admit the same extracted schedule.
        if segment
            .shifts
            .iter()
            .all(|&shift| target.admits_native_attention(graph, &graph.nodes()[id + shift]))
        {
            program.push_str(&format!("(AttentionNativeF32 {id})\n"));
        }
    }
    // Supply admission facts before saturation, keeping the existing run bound
    // and the search on other targets unchanged.
    program.push_str(&body);
    let root_name = if roots.len() == 1 {
        super::binding(roots[0])
    } else {
        program.push_str(&format!(
            "(constructor SearchOutputs ({}) Op)\n(let $outputs (SearchOutputs {}))\n",
            vec!["Op"; roots.len()].join(" "),
            roots
                .iter()
                .map(|&id| super::binding(id))
                .collect::<Vec<_>>()
                .join(" "),
        ));
        "$outputs".into()
    };
    let mut egraph = super::rule_graph(config.pack_swiglu, true);
    egraph
        .parse_and_run_program(None, &program)
        .map_err(|e| e.to_string())?;
    let sort = egraph.get_sort_by_name("Op").unwrap().clone();
    let value = super::lookup_value(&egraph, &root_name, &[]).ok_or("missing extraction root")?;
    let costs = match config.extraction_cost {
        super::ExtractionCost::AstSize => FusionCostModel::ast_size(),
        super::ExtractionCost::TensorTraffic => FusionCostModel::with_sizes(super::eclass_sizes(
            graph,
            &egraph,
            segment.ids.iter().chain(&externals).copied(),
        )),
    };
    let ids: HashSet<_> = segment.ids.iter().copied().collect();
    let uses = super::external_uses(graph, &segment);
    let ext_maps = segment
        .shifts
        .iter()
        .map(|&shift| super::instance_ext_map(graph, &segment, &uses, shift))
        .collect::<Option<Vec<_>>>()
        .ok_or("region instances have ambiguous external edges")?;
    let empty = Arc::<[Edge]>::from([]);
    let mut pending = VecDeque::from([empty.clone()]);
    let mut schedules = VecDeque::new();
    let mut visited = HashSet::from([empty]);
    let mut expressions = HashSet::new();
    let mut terms = TermDag::default();
    let mut choices = HashMap::new();
    let mut result = Vec::new();
    let attempts = limit.saturating_mul(segment.ids.len());
    let mut bounded = false;
    for _ in 0..attempts {
        // Alternate structural and schedule coverage. Otherwise a region with
        // many fusion sites can fill the frontier with one identical tile.
        let next = if !result.is_empty() && result.len() % 2 == 0 {
            schedules.pop_front().or_else(|| pending.pop_front())
        } else {
            pending.pop_front().or_else(|| schedules.pop_front())
        };
        let Some(forbidden) = next else {
            break;
        };
        let extractor = Extractor::compute_costs_from_rootsorts(
            Some(vec![sort.clone()]),
            &egraph,
            Excluding {
                costs: costs.clone(),
                forbidden: forbidden.clone(),
            },
        );
        let Some((cost, term)) = extractor.extract_best(&egraph, &mut terms, value) else {
            continue;
        };
        if cost.forbidden != 0 {
            continue;
        }
        let mut branches = Vec::new();
        let mut sites = Vec::new();
        let mut schedules_by_family = BTreeMap::<&str, Vec<Edge>>::new();
        let mut families = BTreeMap::<String, Vec<Edge>>::new();
        for (value, edge) in edges(&egraph, &terms, term)? {
            let branching = *choices.entry(value).or_insert_with(|| {
                extractor
                    .extract_variants(&egraph, &mut TermDag::default(), value, 2)
                    .len()
                    > 1
            });
            if !branching {
                continue;
            }
            if let Some(logical) = super::implementation_family(&edge.head) {
                if edge.head != logical {
                    let axis = if let Some(attn) = super::attention_family(&edge.head) {
                        attn
                    } else if super::is_fusion_constructor(&edge.head) {
                        "z_fusion"
                    } else {
                        "matrix"
                    };
                    schedules_by_family
                        .entry(axis)
                        .or_default()
                        .push(edge.clone());
                    // Excluding all matrix tile schedules together lets
                    // fusion-policy constructors (`__fuse_pro`, `__unfuse_pro`,
                    // `__unfuse_epi`) enter the frontier without waiting for
                    // every scalar tile variant to be exhausted — only when
                    // this e-class actually has a fusion-policy alternative.
                    if axis == "matrix"
                        && super::fusion_specs().iter().any(|spec| {
                            spec.pair.1 == logical
                                && super::lookup_value(&egraph, &spec.pair.0, &edge.inputs)
                                    .is_some()
                        })
                    {
                        let tiles: Vec<_> = super::matrix_constructors()
                            .iter()
                            .filter(|entry| entry.1 == logical)
                            .map(|entry| Edge {
                                head: entry.0.clone(),
                                inputs: edge.inputs.clone(),
                            })
                            .collect();
                        schedules_by_family
                            .entry("z_fusion")
                            .or_default()
                            .extend(tiles);
                    }
                }
                let family: Vec<_> = std::iter::once(logical)
                    .chain(
                        super::implementation_constructors()
                            .filter(|entry| entry.1 == logical)
                            .map(|entry| entry.0.as_str()),
                    )
                    .map(|name| Edge {
                        head: name.into(),
                        inputs: edge.inputs.clone(),
                    })
                    .collect();
                families
                    .entry(logical.into())
                    .or_default()
                    .extend(family.clone());
                sites.push(family);
            } else {
                families
                    .entry(edge.head.clone())
                    .or_default()
                    .push(edge.clone());
            }
            branches.push(edge);
        }
        // Exclude whole logical families before individual schedules. Adding
        // more tile sizes must not push the unfused form out of a small frontier.
        let exclusions = families
            .into_values()
            .filter(|edges| edges.len() > 1)
            .chain(sites)
            .chain(branches.into_iter().map(|edge| vec![edge]))
            .map(|edges| (false, edges))
            .chain(schedules_by_family.into_values().map(|edges| (true, edges)));
        for (is_schedule, excluded) in exclusions {
            let mut next = forbidden.to_vec();
            next.extend(excluded);
            next.sort_unstable();
            next.dedup();
            if visited.contains(next.as_slice()) {
                continue;
            }
            if visited.len() == attempts {
                bounded = true;
            } else {
                let next = Arc::<[Edge]>::from(next);
                visited.insert(next.clone());
                if is_schedule {
                    schedules.push_back(next);
                } else {
                    pending.push_back(next);
                }
            }
        }
        if !expressions.insert(term) {
            continue;
        }
        let mut candidate = graph.deep_clone();
        let mut index = super::build_structural_index(&candidate);
        let terms_to_stamp = if roots.len() == 1 {
            vec![term]
        } else {
            match *terms.get(term) {
                Term::App(ref head, ref args) if head == "SearchOutputs" => args.clone(),
                _ => return Err("missing joint extraction roots".into()),
            }
        };
        for (&shift, ext_map) in segment.shifts.iter().zip(&ext_maps) {
            for (&root, &term) in roots.iter().zip(&terms_to_stamp) {
                Stamper {
                    g: &mut candidate,
                    index: &mut index,
                    seg_ids: &ids,
                    shift,
                    ext_map,
                    fusions: &mut Vec::new(),
                    memo: HashMap::new(),
                    requires_full_precision: full_precision,
                    is_derivative,
                }
                .stamp_root(root + shift, &terms, term)?;
            }
        }
        super::sweep_dead_nodes(&mut candidate);
        result.push(Candidate {
            graph: candidate.into_toposort(),
            expression: terms
                .to_string_with_let(&mut egglog::util::SymbolGen::new("search_".into()), term),
        });
        if result.len() == limit {
            break;
        }
    }
    Ok(SearchSpace {
        candidates: result,
        truncated: bounded || !pending.is_empty() || !schedules.is_empty(),
    })
}

#[cfg(test)]
mod tests {
    use super::candidates;
    use crate::{Graph, graph::Op};

    #[test]
    fn native_attention_equalities_preserve_defaults_and_independent_gradients() {
        use crate::kernels::attention_grad::{AttentionGrad, Operands, Part, Path};
        use crate::{
            codegen::CoopCaps,
            compile::{self, ShaderEntry},
            graph::AttentionImpl,
        };
        // Admission does not depend on the mask, and mask parameters are
        // checked across layouts by `backward_equalities_keep_masks_...`.
        let mut graph = Graph::new();
        let q = graph.parameter("q", &[129, 3 * 64]);
        let k = graph.parameter("k", &[129, 64]);
        let v = graph.parameter("v", &[129, 64]);
        let y = graph.causal_attention(q, k, v, 3, 1, 64);
        let loss = graph.mean_all(y);
        graph.set_outputs(vec![loss, y]);
        let target = super::Target {
            caps: CoopCaps {
                f32_tile: 16,
                f16_tile: 16,
                f16_attention_rows: 0,
            },
            shared_memory_bytes: 32768,
            forward_coop: true,
        };
        let compile = |g: &Graph| {
            compile::compile_with_caps(
                g,
                &Default::default(),
                target.caps,
                target.shared_memory_bytes,
            )
        };
        let ordinary = crate::optimize::optimize(&graph);
        assert!(ordinary.nodes().iter().all(|n| n.attention_impl.is_none()));
        assert!(
            compile(&ordinary)
                .dispatches
                .iter()
                .any(|d| d.shader == ShaderEntry::FlashAttentionCoop)
        );
        let space = candidates(&graph, Default::default(), 4, target).unwrap();
        let native = space
            .candidates
            .iter()
            .find(|form| {
                form.graph
                    .nodes()
                    .iter()
                    .any(|n| n.attention_impl == Some(AttentionImpl::CooperativeF32))
            })
            .expect("native forward in small frontier");
        let full = crate::autodiff::differentiate(&native.graph).into_toposort();
        let ordinary_backward = compile(&full);
        assert!(
            ordinary_backward
                .dispatches
                .iter()
                .any(|d| d.shader == ShaderEntry::FlashAttentionCoopF32)
        );
        assert!(!ordinary_backward.dispatches.iter().any(|d| matches!(
            d.shader,
            ShaderEntry::AttentionGrad(AttentionGrad {
                path: Path::Cooperative(Operands::F32),
                ..
            })
        )));
        let layouts = super::backward_candidates(&full, Default::default(), 16, target).unwrap();
        let mut seen = std::collections::HashSet::new();
        for form in &layouts.candidates {
            let mut choices = [false; 2];
            for node in form.graph.nodes() {
                let (index, fwd) = match node.op {
                    Op::MultiHeadAttnGradQ { fwd_node, .. } => (0, fwd_node),
                    Op::MultiHeadAttnGradK { fwd_node, .. } => (1, fwd_node),
                    _ => continue,
                };
                choices[index] = node.attention_impl.is_some();
                assert!(!choices[index] || node.attention_ept_cap.is_none());
                assert!(node.full_precision());
                assert_eq!(
                    form.graph.node(fwd).attention_impl,
                    Some(AttentionImpl::CooperativeF32)
                );
            }
            let plan = compile(&form.graph);
            for (index, part) in [Part::Q, Part::KV].into_iter().enumerate() {
                let dispatch = plan
                    .dispatches
                    .iter()
                    .find(|d| {
                        matches!(d.shader,
                    ShaderEntry::AttentionGrad(k) if k.part == part)
                    })
                    .unwrap();
                assert_eq!(
                    dispatch.shader
                        == ShaderEntry::AttentionGrad(AttentionGrad::new(
                            part,
                            Path::Cooperative(Operands::F32)
                        )),
                    choices[index]
                );
            }
            seen.insert(choices);
        }
        assert_eq!(
            seen.len(),
            4,
            "independent dQ/dKV native/scalar choices: {seen:?}"
        );
    }

    #[test]
    fn native_attention_admission_respects_capabilities_storage_and_short_rows() {
        use crate::codegen::CoopCaps;
        for (tile, rows, dim, heads, bytes, enabled, expected) in [
            (16, 17, 64, 3, 13312, true, true),
            (16, 17, 64, 3, 13311, true, false),
            (16, 17, 64, 3, 32768, false, false),
            (8, 129, 64, 3, 32768, true, false),
            (16, 15, 64, 3, 32768, true, false),
            (16, 129, 48, 3, 32768, true, false),
            (16, 129, 64, 65536, 32768, true, false),
        ] {
            let mut graph = Graph::new();
            graph.begin_full_precision_region();
            let q = graph.input("q", &[rows, heads as usize * dim as usize]);
            let k = graph.input("k", &[19, dim as usize]);
            let v = graph.input("v", &[19, dim as usize]);
            let y = graph.multi_head_attn(q, k, v, heads, 1, dim, true);
            graph.set_outputs(vec![y]);
            let target = super::Target {
                caps: CoopCaps {
                    f32_tile: tile,
                    f16_tile: 16,
                    f16_attention_rows: 0,
                },
                shared_memory_bytes: bytes,
                forward_coop: enabled,
            };
            let forms = candidates(&graph, Default::default(), 4, target).unwrap();
            assert_eq!(
                forms.candidates.iter().any(|f| f
                    .graph
                    .nodes()
                    .iter()
                    .any(|n| n.attention_impl.is_some())),
                expected,
                "tile={tile} rows={rows} dim={dim} heads={heads} bytes={bytes} enabled={enabled}"
            );
            if expected {
                for form in forms.candidates {
                    let plan = crate::compile::compile_with_caps(
                        &form.graph,
                        &Default::default(),
                        target.caps,
                        bytes,
                    );
                    assert!(
                        !plan
                            .dispatches
                            .iter()
                            .any(|d| d.shader == crate::compile::ShaderEntry::FlashAttentionCoop)
                    );
                }
            }
        }
        // Derivative shape and storage limits are `Path::admits`, covered in
        // `kernels::attention_grad`; here: the search gate and Q/KV mapping.
        for (tile, rows, keys, dim, bytes, expected) in [
            (16, 129, 145, 64, 18624, [true, true]),
            (16, 16 * 65536, 128, 64, 32768, [false, true]),
            (8, 129, 145, 64, 32768, [false, false]),
        ] {
            let mut graph = Graph::new();
            let q = graph.parameter("q", &[rows, dim as usize]);
            let k = graph.parameter("k", &[keys, dim as usize]);
            let v = graph.parameter("v", &[keys, dim as usize]);
            let y = graph.multi_head_attn(q, k, v, 1, 1, dim, true);
            let loss = graph.sum_all(y);
            graph.set_outputs(vec![loss]);
            let full = crate::autodiff::differentiate(&graph).into_toposort();
            let target = super::Target {
                caps: CoopCaps {
                    f32_tile: tile,
                    f16_tile: 16,
                    f16_attention_rows: 0,
                },
                shared_memory_bytes: bytes,
                forward_coop: true,
            };
            let forms = super::backward_candidates(&full, Default::default(), 4, target).unwrap();
            for (index, family) in ["AttentionGradQ", "AttentionGradKV"]
                .into_iter()
                .enumerate()
            {
                let native = forms.candidates.iter().any(|form| {
                    form.graph.nodes().iter().any(|n| {
                        super::super::attention_gradient_constructor(&n.op) == Some(family)
                            && n.attention_impl.is_some()
                    })
                });
                assert_eq!(
                    native, expected[index],
                    "{family}: tile={tile}, rows={rows}, keys={keys}, dim={dim}, bytes={bytes}"
                );
            }
        }
    }

    fn has_fused_schedule(candidate: &super::Candidate, scheduled: bool) -> bool {
        candidate
            .graph
            .nodes()
            .iter()
            .any(|node| matches!(node.op, Op::MatMulBT) && node.matmul_impl.is_some() == scheduled)
    }

    fn has_unfused_schedule(candidate: &super::Candidate, scheduled: bool) -> bool {
        candidate.graph.nodes().iter().any(|node| {
            matches!(node.op, Op::MatMul)
                && node.matmul_impl.is_some() == scheduled
                && node
                    .inputs
                    .get(1)
                    .is_some_and(|&id| matches!(candidate.graph.node(id).op, Op::Transpose))
        })
    }

    #[test]
    fn backward_equalities_keep_masks_and_independent_layouts() {
        use crate::compile::{Kernel, ShaderEntry};
        use crate::kernels::attention_grad::{AttentionGrad, Part, Path};
        for (queries, keys, window, dim) in [
            (129, 129, 0, 64),
            (129, 129, 19, 64),
            (17, 65, 0, 64),
            (16, 16, 0, 512),
            (8, 8, 0, 1024),
        ] {
            let mut graph = Graph::new();
            let q = graph.parameter("q", &[queries, 3 * dim as usize]);
            let k = graph.parameter("k", &[keys, dim as usize]);
            let v = graph.parameter("v", &[keys, dim as usize]);
            let y = if queries != keys {
                graph.multi_head_attn(q, k, v, 3, 1, dim, true)
            } else if window != 0 {
                graph.sliding_window_attention(q, k, v, 3, 1, dim, window)
            } else {
                graph.causal_attention(q, k, v, 3, 1, dim)
            };
            let loss = graph.mean_all(y);
            graph.set_outputs(vec![loss]);
            let full = crate::autodiff::differentiate(&graph).into_toposort();
            let ordinary = crate::compile::compile(&full);
            let space =
                super::backward_candidates(&full, Default::default(), 16, Default::default())
                    .unwrap();
            assert!(!space.candidates.is_empty() && space.candidates.len() <= 16);
            let mut layouts = std::collections::HashSet::new();
            for form in space.candidates {
                let mut pair = [None; 2];
                for node in form.graph.nodes() {
                    let (index, fwd_node) = match node.op {
                        Op::MultiHeadAttnGradQ { fwd_node, .. } => (0, fwd_node),
                        Op::MultiHeadAttnGradK { fwd_node, .. } => (1, fwd_node),
                        _ => continue,
                    };
                    pair[index] = node.attention_ept_cap;
                    assert_eq!(
                        crate::graph::key::structural_key(&form.graph.node(fwd_node).op),
                        crate::graph::key::structural_key(&graph.node(y).op),
                    );
                }
                layouts.insert(pair);
                let plan = crate::compile::compile(&form.graph);
                let forward = |plan: &crate::compile::ExecutionPlan| {
                    plan.dispatches
                        .iter()
                        .filter(|d| d.shader.is_attention())
                        .map(|d| {
                            (
                                d.shader.clone(),
                                d.params.clone(),
                                d.workgroups,
                                d.kernel.clone(),
                            )
                        })
                        .collect::<Vec<_>>()
                };
                assert_eq!(forward(&plan), forward(&ordinary));
                for dispatch in &plan.dispatches {
                    let index = match dispatch.shader {
                        ShaderEntry::AttentionGrad(AttentionGrad {
                            part: Part::Q,
                            path: Path::Flash,
                        }) => 0,
                        ShaderEntry::AttentionGrad(AttentionGrad {
                            part: Part::KV,
                            path: Path::Flash,
                        }) => 1,
                        _ => continue,
                    };
                    if let Some(ept_cap) = pair[index] {
                        assert_eq!(dispatch.kernel, Kernel::AttentionBackward { ept_cap });
                    }
                    assert_eq!(dispatch.params[4], window);
                }
            }
            if dim < 1024 {
                assert!(layouts.contains(&[Some(4), Some(4)]), "{layouts:?}");
            }
            assert!(layouts.iter().any(|pair| pair[0] != pair[1]), "{layouts:?}");
            for index in 0..2 {
                assert!(
                    layouts.iter().any(|pair| pair[index] == Some(8)),
                    "{layouts:?}"
                );
            }
            assert!(
                crate::optimize::optimize(&full)
                    .nodes()
                    .iter()
                    .all(|node| node.attention_ept_cap.is_none())
            );
        }
    }

    #[test]
    fn tile_equalities_reach_a_locked_kernel_without_changing_optimize() {
        let mut graph = Graph::new();
        let a = graph.input("a", &[50, 64]);
        let b = graph.parameter("b", &[64, 96]);
        let y = graph.matmul(a, b);
        graph.set_outputs(vec![y]);
        let space = candidates(&graph, Default::default(), 24, Default::default()).unwrap();
        let impls: Vec<_> = space
            .candidates
            .iter()
            .filter_map(|candidate| {
                candidate
                    .graph
                    .nodes()
                    .iter()
                    .find_map(|node| node.matmul_impl)
            })
            .collect();
        assert!(impls.len() >= 2, "{impls:?}");
        assert!(impls.iter().any(|spec| spec.splits == 1), "{impls:?}");
        assert!(impls.iter().any(|spec| spec.splits > 1), "{impls:?}");
        for candidate in &space.candidates {
            let scheduled = candidate
                .graph
                .nodes()
                .iter()
                .any(|node| node.matmul_impl.is_some());
            let plan = crate::compile::compile(&candidate.graph);
            assert_eq!(
                plan.dispatches
                    .iter()
                    .any(|dispatch| dispatch.schedule_locked),
                scheduled,
                "lock mismatch for {}",
                candidate.expression
            );
        }
        let optimized = crate::optimize::optimize(&graph);
        assert!(
            optimized
                .nodes()
                .iter()
                .all(|node| node.matmul_impl.is_none())
        );
        for candidate in &space.candidates {
            let mut graph = candidate.graph.deep_clone();
            let expected = graph
                .nodes()
                .iter()
                .find(|n| matches!(n.op, Op::MatMul))
                .unwrap()
                .matmul_impl;
            let loss = graph.mean_all(graph.outputs()[0]);
            graph.set_outputs(vec![loss]);
            let differentiated = crate::autodiff::differentiate(&graph);
            assert!(
                differentiated
                    .nodes()
                    .iter()
                    .filter(|n| { matches!(n.op, Op::MatMul | Op::MatMulAT | Op::MatMulBT) })
                    .all(|n| n.matmul_impl == expected),
                "a scheduled contraction lost its derivative schedule"
            );
        }

        // Packing must retain a schedule for the hidden wide projection,
        // including transposed weights and the unpackable-input fallback.
        for transposed in [false, true] {
            for packed in [false, true] {
                for geglu in [false, true] {
                    let mut graph = Graph::new();
                    let h = graph.input("h", &[17, 64]);
                    let dims = if transposed { [96, 64] } else { [64, 96] };
                    let mut projection = |name| {
                        let w = if packed {
                            graph.parameter(name, &dims)
                        } else {
                            graph.input(name, &dims)
                        };
                        if transposed {
                            graph.matmul_bt(h, w)
                        } else {
                            graph.matmul(h, w)
                        }
                    };
                    let gate = projection("gate");
                    let up = projection("up");
                    let y = if geglu {
                        graph.geglu(gate, up)
                    } else {
                        graph.swiglu(gate, up)
                    };
                    graph.set_outputs(vec![y]);
                    let space =
                        candidates(&graph, Default::default(), 4, Default::default()).unwrap();
                    let first = &space.candidates[0].graph;
                    assert_eq!(!first.derived_params.is_empty(), packed);
                    let products: Vec<_> = first
                        .nodes()
                        .iter()
                        .filter(|n| matches!(n.op, Op::MatMul | Op::MatMulBT))
                        .collect();
                    assert_eq!(products.len(), if packed { 1 } else { 2 });
                    assert!(products.iter().all(|n| n.matmul_impl.is_some()));
                    assert!(
                        products
                            .iter()
                            .all(|n| matches!(n.op, Op::MatMulBT) == transposed)
                    );
                }
            }
        }
    }

    #[test]
    fn keeps_fused_and_unfused_implementations_before_kernel_tuning() {
        let mut graph = Graph::new();
        let a = graph.input("a", &[3, 7]);
        let b = graph.parameter("b", &[7, 5]);
        let c = graph.input("c", &[3, 5]);
        let product = graph.matmul(a, b);
        let out = graph.add(product, c);
        graph.set_outputs(vec![out]);
        let space = candidates(&graph, Default::default(), 8, Default::default()).unwrap();
        let choices = space.candidates;
        // MatMul+Add is fused at plan level by default (`unfuse_epilogue: false`)
        // and unfused via `CanUnfuseEpi` (`unfuse_epilogue: true`).
        assert!(choices.iter().any(|c| {
            c.graph
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::MatMul) && !n.contraction_fusion.unfuse_epilogue)
        }));
        assert!(choices.iter().any(|c| {
            c.graph
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::MatMul) && n.contraction_fusion.unfuse_epilogue)
        }));
        assert!(
            choices
                .iter()
                .all(|c| c.graph.node(c.graph.outputs()[0]).ty.shape == [3, 5])
        );
        assert!(candidates(&graph, Default::default(), 0, Default::default()).is_err());
        let optimized = crate::optimize::optimize(&graph);
        let recovered = candidates(&optimized, Default::default(), 8, Default::default()).unwrap();
        assert!(recovered.candidates.iter().any(|candidate| {
            candidate
                .graph
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::MatMul) && n.contraction_fusion.unfuse_epilogue)
        }));
        graph.set_outputs(vec![product, out]);
        let space = candidates(&graph, Default::default(), 8, Default::default()).unwrap();
        assert!(
            space
                .candidates
                .iter()
                .all(|c| c.graph.outputs().len() == 2)
        );
        graph.nodes_mut()[out as usize].requires_full_precision = true;
        assert!(candidates(&graph, Default::default(), 8, Default::default()).is_err());
    }

    #[test]
    fn residual_receipts_preserve_sharing() {
        let mut graph = Graph::new();
        let mut x = graph.input("x", &[3, 7]);
        let w = graph.parameter("w", &[7, 7]);
        for _ in 0..16 {
            let product = graph.matmul(x, w);
            x = graph.add(product, x);
        }
        graph.set_outputs(vec![x]);
        let space = candidates(&graph, Default::default(), 2, Default::default()).unwrap();
        assert_eq!(space.candidates.len(), 2);
        for candidate in space.candidates {
            assert!(candidate.expression.contains("(let "));
            assert!(candidate.expression.len() < 16_000);
        }
    }

    #[test]
    fn explores_inner_choices_without_committing_to_the_cheapest_child() {
        let mut graph = Graph::new();
        let a = graph.input("a", &[3, 7]);
        let b = graph.parameter("b", &[5, 7]);
        let bt = graph.transpose(b);
        let mm = graph.matmul(a, bt);
        let out = graph.neg(mm);
        graph.set_outputs(vec![out]);
        let space = candidates(&graph, Default::default(), 8, Default::default()).unwrap();
        for scheduled in [false, true] {
            assert!(
                space
                    .candidates
                    .iter()
                    .any(|c| has_fused_schedule(c, scheduled))
            );
            assert!(
                space
                    .candidates
                    .iter()
                    .any(|c| has_unfused_schedule(c, scheduled)),
                "unfused schedule {scheduled} was crowded out"
            );
        }

        let d = graph.input("d", &[3, 7]);
        let e = graph.parameter("e", &[5, 7]);
        let et = graph.transpose(e);
        let mm2 = graph.matmul(d, et);
        let out = graph.mul(mm, mm2);
        graph.set_outputs(vec![out]);
        let space = candidates(&graph, Default::default(), 16, Default::default()).unwrap();
        assert!(space.candidates.len() > 4);
        let tiles: std::collections::HashSet<_> = space
            .candidates
            .iter()
            .flat_map(|candidate| candidate.graph.nodes().iter().filter_map(|n| n.matmul_impl))
            .collect();
        assert!(
            tiles.len() >= 2,
            "tile equalities did not survive extraction: {tiles:?}"
        );
        let bounded = candidates(&graph, Default::default(), 2, Default::default()).unwrap();
        assert!(bounded.truncated);
        assert_eq!(bounded.candidates.len(), 2);
        assert!(
            bounded
                .candidates
                .iter()
                .any(|c| has_fused_schedule(c, true))
        );
        assert!(
            bounded
                .candidates
                .iter()
                .any(|c| has_unfused_schedule(c, true))
        );
        assert_ne!(
            bounded.candidates[0].expression,
            bounded.candidates[1].expression
        );
        let bounded = candidates(&graph, Default::default(), 4, Default::default()).unwrap();
        let layouts: std::collections::HashSet<_> = bounded
            .candidates
            .iter()
            .flat_map(|candidate| candidate.graph.nodes().iter().filter_map(|n| n.matmul_impl))
            .collect();
        assert!(
            layouts.len() >= 2,
            "fusion choices crowded out schedule coverage"
        );

        // Search only the second pair. External inputs keep their identities,
        // and the first independent pair is not rewritten as a side effect.
        let segment = super::Segment {
            ids: (et as usize..=mm2 as usize).collect(),
            shifts: vec![0],
        };
        let uses = super::super::GraphUseInfo::of(&graph);
        let region = super::segment_candidates(
            &graph,
            segment,
            &uses,
            Default::default(),
            8,
            Default::default(),
        )
        .unwrap();
        assert!(region.candidates.len() >= 2);
        assert!(region.candidates.iter().all(|candidate| {
            let untouched = candidate
                .graph
                .nodes()
                .iter()
                .find(|node| matches!(&node.op, Op::Parameter { name } if name == "b"))
                .unwrap()
                .id;
            candidate
                .graph
                .nodes()
                .iter()
                .any(|node| matches!(node.op, Op::Transpose) && node.inputs.contains(&untouched))
        }));
        assert!(candidates(&Graph::new(), Default::default(), 8, Default::default()).is_err());

        let mut graph = Graph::new();
        let mut h = graph.input("x", &[3, 8]);
        for layer in 0..10 {
            let w = graph.parameter(&format!("w{layer}"), &[8, 8]);
            let c = graph.parameter(&format!("c{layer}"), &[3, 8]);
            let mm = graph.matmul(h, w);
            h = graph.add(mm, c);
        }
        graph.set_outputs(vec![h]);
        let region = crate::outline::detect_repeated_regions(&graph)[0];
        let space =
            super::repeated_candidates(&graph, region, Default::default(), 8, Default::default())
                .unwrap();
        assert!(space.candidates.len() >= 2);
        assert!(space.candidates.iter().any(|candidate| {
            candidate
                .graph
                .nodes()
                .iter()
                .filter(|node| matches!(node.op, Op::MatMul) && node.matmul_impl.is_some())
                .count()
                == region.count
        }));
        let context = graph.input("context", &[16, 8]);
        let weight = graph.parameter("context_weight", &[8, 8]);
        let projection = graph.matmul(context, weight);
        graph.set_outputs(vec![h, projection]);
        let sparse = candidates(
            &graph,
            crate::OptimizeConfig {
                saturation_cutoff: 32,
                ..Default::default()
            },
            4,
            Default::default(),
        )
        .unwrap();
        let scheduled = &sparse.candidates[0].graph;
        let independent = scheduled.outputs()[1];
        assert!(
            scheduled.node(independent).matmul_impl.is_some(),
            "independent projections must not be opaque merely because the model is large"
        );
        assert!(
            scheduled
                .nodes()
                .iter()
                .filter(|node| matches!(node.op, Op::MatMul))
                .all(|node| node.matmul_impl.is_some())
        );
        // A precision split leaves no verified region for the caller to pass.
        graph.nodes_mut()[region.start + region.period + 2].requires_full_precision = true;
        assert!(!crate::outline::detect_repeated_regions(&graph).contains(&region));
    }

    #[test]
    fn measured_search_exposes_prologue_gather_and_epilogue_fusion_choices() {
        // 1. Silu(x) -> MatMul exposes both fused pointwise prologue (1 dispatch)
        //    and unfused (2 dispatches).
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 64]);
            let w = g.parameter("w", &[64, 64]);
            let s = g.silu(x);
            let y = g.matmul(s, w);
            g.set_outputs(vec![y]);
            let space = candidates(&g, Default::default(), 8, Default::default()).unwrap();
            let fused = space
                .candidates
                .iter()
                .find(|c| {
                    c.graph
                        .nodes()
                        .iter()
                        .any(|n| n.contraction_fusion.fuse_pointwise_prologue)
                })
                .expect("expected fuse_pointwise_prologue candidate");
            let fused_plan = crate::compile::compile(&fused.graph);
            assert_eq!(fused_plan.dispatches.len(), 1);
            assert!(
                fused_plan.dispatches[0]
                    .matmul_prologue
                    .as_ref()
                    .is_some_and(|p| p.dag.is_some()),
                "fused pointwise prologue candidate must lower into MatMulPrologue.dag"
            );
            let unfused = space
                .candidates
                .iter()
                .find(|c| {
                    c.graph
                        .nodes()
                        .iter()
                        .all(|n| !n.contraction_fusion.fuse_pointwise_prologue)
                })
                .expect("expected unfused candidate");
            let unfused_plan = crate::compile::compile(&unfused.graph);
            assert!(
                unfused_plan.dispatches.len() >= 2
                    && unfused_plan
                        .dispatches
                        .iter()
                        .all(|d| d.matmul_prologue.is_none()),
                "unfused candidate must keep Silu materialized"
            );
        }

        // 2. Embedding -> MatMul exposes both fused gather (1 dispatch) and
        //    unfused_prologue (2 dispatches).
        {
            let mut g = Graph::new();
            let ids = g.input_u32("ids", &[32]);
            let table = g.parameter("table", &[128, 64]);
            let w = g.parameter("w", &[64, 64]);
            let e = g.embedding(ids, table);
            let y = g.matmul(e, w);
            g.set_outputs(vec![y]);
            let space = candidates(&g, Default::default(), 8, Default::default()).unwrap();
            let unfused = space
                .candidates
                .iter()
                .find(|c| {
                    c.graph
                        .nodes()
                        .iter()
                        .any(|n| n.contraction_fusion.unfuse_prologue)
                })
                .expect("expected unfuse_prologue candidate");
            assert_eq!(crate::compile::compile(&unfused.graph).dispatches.len(), 2);
            let has_fused = space.candidates.iter().any(|c| {
                let plan = crate::compile::compile(&c.graph);
                plan.dispatches.len() == 1
                    && plan.dispatches[0]
                        .matmul_prologue
                        .as_ref()
                        .is_some_and(|p| p.gather.is_some())
            });
            assert!(
                has_fused,
                "expected fused InputGather::Embedding candidate in search space"
            );
        }

        // 3. MatMul -> Transpose exposes both fused OutputScatter (1 dispatch)
        //    and unfuse_epilogue (2 dispatches).
        {
            let mut g = Graph::new();
            let a = g.input("a", &[32, 64]);
            let b = g.parameter("b", &[64, 64]);
            let mm = g.matmul(a, b);
            let out = g.transpose(mm);
            g.set_outputs(vec![out]);
            let space = candidates(&g, Default::default(), 8, Default::default()).unwrap();
            let unfused = space
                .candidates
                .iter()
                .find(|c| {
                    c.graph
                        .nodes()
                        .iter()
                        .any(|n| n.contraction_fusion.unfuse_epilogue)
                })
                .expect("expected unfuse_epilogue candidate");
            assert_eq!(crate::compile::compile(&unfused.graph).dispatches.len(), 2);
            let has_fused = space.candidates.iter().any(|c| {
                let plan = crate::compile::compile(&c.graph);
                plan.dispatches.len() == 1
                    && plan.dispatches[0]
                        .matmul_epilogue
                        .as_ref()
                        .is_some_and(|e| e.scatter.is_some())
            });
            assert!(
                has_fused,
                "expected fused OutputScatter::Transpose2D candidate in search space"
            );
        }

        // 4. Binary per-element Mul exposes both 1-dispatch and 2-dispatch plans
        //    in both prologue (`matmul(mul(x, s), w)`) and epilogue (`mul(matmul(x, w), s)`).
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 32]);
            let s = g.input("s", &[32, 32]);
            let w = g.parameter("w", &[32, 32]);
            let prod = g.mul(x, s);
            let y = g.matmul(prod, w);
            g.set_outputs(vec![y]);
            let space = candidates(&g, Default::default(), 32, Default::default()).unwrap();
            let counts: Vec<usize> = space
                .candidates
                .iter()
                .map(|c| crate::compile::compile(&c.graph).dispatches.len())
                .collect();
            assert!(
                counts.contains(&1) && counts.contains(&2),
                "expected both 1-dispatch and 2-dispatch plans for matmul(mul(x, s), w), got {counts:?}"
            );
        }
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 32]);
            let w = g.parameter("w", &[32, 32]);
            let s = g.input("s", &[32, 32]);
            let mm = g.matmul(x, w);
            let y = g.mul(mm, s);
            g.set_outputs(vec![y]);
            let space = candidates(&g, Default::default(), 32, Default::default()).unwrap();
            let counts: Vec<usize> = space
                .candidates
                .iter()
                .map(|c| crate::compile::compile(&c.graph).dispatches.len())
                .collect();
            assert!(
                counts.contains(&1) && counts.contains(&2),
                "expected both 1-dispatch and 2-dispatch plans for mul(matmul(x, w), s), got {counts:?}"
            );
        }

        // 5. Binary pointwise Add(a, b) -> MatMul exposes fuse_pointwise_prologue.
        {
            let mut g = Graph::new();
            let a = g.input("a", &[32, 64]);
            let b = g.input("b", &[32, 64]);
            let w = g.parameter("w", &[64, 64]);
            let sum = g.add(a, b);
            let y = g.matmul(sum, w);
            g.set_outputs(vec![y]);
            let space = candidates(&g, Default::default(), 8, Default::default()).unwrap();
            let fused = space
                .candidates
                .iter()
                .find(|c| {
                    c.graph
                        .nodes()
                        .iter()
                        .any(|n| n.contraction_fusion.fuse_pointwise_prologue)
                })
                .expect("expected fuse_pointwise_prologue candidate for Add -> MatMul");
            let plan = crate::compile::compile(&fused.graph);
            assert_eq!(plan.dispatches.len(), 1);
            assert!(
                plan.dispatches[0]
                    .matmul_prologue
                    .as_ref()
                    .is_some_and(|p| p.dag.is_some() && p.inputs.len() == 1)
            );
        }

        // 6. RmsNorm -> MatMul exposes unfuse_prologue and MatMul -> RoPE
        //    exposes unfuse_epilogue.
        {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 64]);
            let wn = g.parameter("wn", &[64]);
            let w = g.parameter("w", &[64, 64]);
            let n = g.rms_norm(x, wn, 1e-5);
            let y = g.matmul(n, w);
            let r = g.rope(y, 10000.0, 64);
            g.set_outputs(vec![r]);
            let space = candidates(&g, Default::default(), 16, Default::default()).unwrap();
            assert!(
                space.candidates.iter().any(|c| {
                    c.graph
                        .nodes()
                        .iter()
                        .any(|node| node.contraction_fusion.unfuse_prologue)
                }),
                "expected unfuse_prologue candidate for RmsNorm -> MatMul"
            );
            assert!(
                space.candidates.iter().any(|c| {
                    c.graph
                        .nodes()
                        .iter()
                        .any(|node| node.contraction_fusion.unfuse_epilogue)
                }),
                "expected unfuse_epilogue candidate for MatMul -> RoPE"
            );
        }
    }
}
