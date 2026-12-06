//! Run a graph on the GPU and compare it with the reference.

use super::{Comparison, Error, Feeds, Report, Tensor, Tolerance, check, error_scales, evaluate};
use crate::graph::{DType, Graph, NodeId, Op};
use crate::train::{Mode, SessionConfig, build};
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
};

/// How to build the session under test.
#[derive(Clone, Debug)]
pub struct Options {
    pub tolerance: Tolerance,
    /// Fill every buffer that holds no parameter with NaN before the step
    /// (see [`crate::SessionOptions::poison`]).
    pub poison: bool,
    /// Compile options for the session under test.
    pub compile: crate::CompileOptions,
    /// Graph-rewrite configuration for the session under test.
    pub optimize: crate::OptimizeConfig,
    /// Cooperative-matrix policy for the session under test.
    pub coop: crate::CoopPolicy,
}

impl Default for Options {
    fn default() -> Self {
        let env = SessionConfig::from_env();
        Self {
            tolerance: Tolerance::default(),
            poison: true,
            compile: env.options,
            optimize: env.optimize,
            coop: env.runtime.coop,
        }
    }
}

impl Options {
    /// The default options and one variant per alternative lowering (no
    /// dispatch fusion). Each must compute the same values, so suites run
    /// their cases under all of them.
    pub fn lowerings() -> Vec<(&'static str, Options)> {
        let default = Options::default();
        let mut unfused = default.clone();
        unfused.compile.fuse_dispatches = false;
        vec![("default", default), ("unfused", unfused)]
    }

    fn session_config(&self, mode: Mode) -> SessionConfig<'static> {
        let mut config = SessionConfig::from_env();
        config.mode = mode;
        config.options = self.compile.clone();
        config.optimize = self.optimize;
        config.runtime.coop = self.coop;
        config.runtime.poison = self.poison;
        config.gpu = Some(shared_context());
        config
    }
}

/// Reuse one environment-selected context across reference checks.
pub fn shared_context() -> Arc<blade_graphics::Context> {
    static CONTEXT: OnceLock<Arc<blade_graphics::Context>> = OnceLock::new();
    CONTEXT
        .get_or_init(|| {
            crate::runtime::init_gpu_context_with(crate::GpuOptions::from_env())
                .map(Arc::new)
                .expect("GPU context for reference checks")
        })
        .clone()
}

/// Coordination lock for unit tests sharing [`shared_context`]: heavy GPU
/// sweeps take a shared `read()` guard per dispatch while wall-clock timing
/// probes (such as calibration tests) take an exclusive `write()` guard so
/// software-emulated dispatches do not pollute `submit_round_trip`.
#[cfg(test)]
pub(crate) fn timing_gate() -> &'static std::sync::RwLock<()> {
    static GATE: OnceLock<std::sync::RwLock<()>> = OnceLock::new();
    GATE.get_or_init(|| std::sync::RwLock::new(()))
}

fn upload(session: &mut crate::Session, graph: &Graph, feeds: &Feeds) -> Result<(), Error> {
    for node in graph.nodes() {
        match node.op {
            Op::Input { ref name } => {
                if node.ty.dtype == DType::U32 {
                    let data = feeds
                        .u32(name)
                        .ok_or_else(|| Error::MissingFeed(name.clone()))?;
                    session.set_input_u32(name, &data);
                } else {
                    let data = feeds
                        .f32(name)
                        .ok_or_else(|| Error::MissingFeed(name.clone()))?;
                    session.set_input(name, &data);
                }
            }
            Op::Parameter { ref name } => {
                let data = feeds
                    .f32(name)
                    .ok_or_else(|| Error::MissingFeed(name.clone()))?;
                session.set_parameter(name, &data);
            }
            _ => {}
        }
    }
    Ok(())
}

/// Reference values and error scales of every node.
fn reference(graph: &Graph, feeds: &Feeds) -> Result<(Vec<Tensor>, Vec<Vec<f64>>), Error> {
    let values = evaluate(graph, feeds)?;
    let scales = error_scales(graph, &values)?;
    Ok((values, scales))
}

fn dispatched(session: &crate::Session) -> Vec<crate::compile::ShaderEntry> {
    let plan = session.plan();
    plan.dispatches.iter().map(|d| d.shader.clone()).collect()
}

/// The plan a session for `graph` built with `options` runs before tuning,
/// on the same device and policy, with its barrier groups, without building
/// the session.
///
/// The plan is already lowered for that device. It is for inspection: a
/// session built from it would lower it a second time.
pub fn plan(graph: &Graph, options: &Options, mode: Mode) -> crate::compile::ExecutionPlan {
    crate::train::plan(graph, &options.session_config(mode))
}

/// The reference values and error scales of one graph and feed, to check
/// several sessions against without evaluating it again.
pub struct Expected {
    values: Vec<Tensor>,
    scales: Vec<Vec<f64>>,
}

impl Expected {
    pub fn inference(graph: &Graph, feeds: &Feeds) -> Result<Self, Error> {
        let (values, scales) = reference(graph, feeds)?;
        Ok(Self { values, scales })
    }
}

/// Build an inference session for `graph`, run one step, and compare every
/// graph output with the reference.
pub fn check_inference(graph: &Graph, feeds: &Feeds, options: &Options) -> Result<Report, Error> {
    check_inference_against(graph, feeds, &Expected::inference(graph, feeds)?, options)
}

/// [`check_inference`] against values already evaluated for the same
/// graph and feeds.
pub fn check_inference_against(
    graph: &Graph,
    feeds: &Feeds,
    expected: &Expected,
    options: &Options,
) -> Result<Report, Error> {
    Ok(run_inference_against(graph, feeds, expected, options)?.0)
}

/// A session for `graph` as the checks here build it, not yet run.
#[cfg(test)]
pub(crate) fn session(graph: &Graph, options: &Options, mode: Mode) -> crate::Session {
    build(graph, options.session_config(mode)).0
}

/// [`check_inference`], handing back the session as well, so that a check
/// can read the kernels its lowered plan runs.
#[cfg(test)]
pub(crate) fn run_inference(
    graph: &Graph,
    feeds: &Feeds,
    options: &Options,
) -> Result<(Report, crate::Session), Error> {
    run_inference_against(graph, feeds, &Expected::inference(graph, feeds)?, options)
}

fn run_inference_against(
    graph: &Graph,
    feeds: &Feeds,
    expected: &Expected,
    options: &Options,
) -> Result<(Report, crate::Session), Error> {
    let (values, scales) = (&expected.values, &expected.scales);
    let (mut session, _) = build(graph, options.session_config(Mode::Inference));
    upload(&mut session, graph, feeds)?;
    session.step();
    session.wait();
    let mut report = Report {
        shaders: dispatched(&session),
        ..Report::default()
    };
    for (index, &id) in graph.outputs().iter().enumerate() {
        let node = graph.node(id);
        let (want, magnitude) = (&values[id as usize], &scales[id as usize]);
        let mut got = vec![0.0f32; want.len()];
        session.read_output_by_index(index, &mut got);
        report.comparisons.push(Comparison {
            what: format!("output {index} (%{id} {})", op_name(&node.op)),
            result: check(&got, &want.data, magnitude, options.tolerance),
        });
    }
    Ok((report, session))
}

/// Build a training session for `graph` (whose first output is a scalar
/// loss), run one step without an optimizer update, and compare the loss,
/// every further output, and every parameter gradient with the reference.
///
/// The reference gradients come from evaluating
/// [`crate::autodiff::differentiate`] in `f64`; [`super::gradients`] checks
/// those against finite differences independently of any kernel.
pub fn check_training(graph: &Graph, feeds: &Feeds, options: &Options) -> Result<Report, Error> {
    let backward = if options.compile.bf16_matrix_gradients {
        crate::autodiff::differentiate_with_bf16_gradients(graph)
    } else {
        crate::autodiff::differentiate(graph)
    };
    let (values, scales) = reference(&backward, feeds)?;
    let (mut session, _) = build(graph, options.session_config(Mode::Training));
    upload(&mut session, graph, feeds)?;
    session.step();
    session.wait();

    let mut report = Report {
        shaders: dispatched(&session),
        ..Report::default()
    };
    let loss_id = backward.outputs()[0];
    let (want, magnitude) = (&values[loss_id as usize], &scales[loss_id as usize]);
    report.comparisons.push(Comparison {
        what: "loss".to_string(),
        result: check(
            &[session.read_loss()],
            &want.data,
            magnitude,
            options.tolerance,
        ),
    });
    // Further user outputs must survive the forward rewrites and keep their
    // values through the backward pass that shares their buffers.
    for index in 1..backward.num_user_outputs() {
        let id = backward.outputs()[index];
        let (want, magnitude) = (&values[id as usize], &scales[id as usize]);
        let mut got = vec![0.0f32; want.len()];
        if index >= session.num_outputs() {
            report.comparisons.push(Comparison {
                what: format!("output {index} (%{id}) is missing from the session"),
                result: check(&[f32::NAN], &[0.0], &[0.0], options.tolerance),
            });
            continue;
        }
        session.read_output_by_index(index, &mut got);
        report.comparisons.push(Comparison {
            what: format!("output {index} (%{id} {})", op_name(&backward.node(id).op)),
            result: check(&got, &want.data, magnitude, options.tolerance),
        });
    }

    // Differentiation keeps the forward node ids.
    let grads: HashMap<NodeId, NodeId> = backward.param_grads().collect();
    for node in graph.nodes() {
        let Op::Parameter { ref name } = node.op else {
            continue;
        };
        let Some(&grad_id) = grads.get(&node.id) else {
            // The loss does not reach this parameter, so nothing may
            // train it on the device either.
            if session.has_param_grad(name) {
                report.comparisons.push(Comparison {
                    what: format!("gradient of {name} exists without a derivative"),
                    result: check(&[f32::NAN], &[0.0], &[0.0], options.tolerance),
                });
            }
            continue;
        };
        if let Some(got) = packed_gradient(&session, name) {
            let (want, magnitude) = (&values[grad_id as usize], &scales[grad_id as usize]);
            report.comparisons.push(Comparison {
                what: format!("gradient of {name} (packed)"),
                result: check(&got, &want.data, magnitude, options.tolerance),
            });
            continue;
        }
        if !session.has_param_grad(name) {
            // The optimized graph can lose a path the written one has. The
            // reference must agree that its gradient is zero.
            let want = &values[grad_id as usize];
            report.comparisons.push(Comparison {
                what: format!("gradient of {name} (absent on device)"),
                result: check(
                    &vec![0.0; want.len()],
                    &want.data,
                    &vec![0.0; want.len()],
                    options.tolerance,
                ),
            });
            continue;
        }
        let (want, magnitude) = (&values[grad_id as usize], &scales[grad_id as usize]);
        let mut got = vec![0.0f32; want.len()];
        session.read_param_grad(name, &mut got);
        report.comparisons.push(Comparison {
            what: format!("gradient of {name}"),
            result: check(&got, &want.data, magnitude, options.tolerance),
        });
    }
    Ok(report)
}

/// The gradient of parameter `name` when the optimizer replaced it with a
/// packed parameter (for example gate and up projections concatenated for
/// a fused GLU): its slice of the packed parameter's gradient.
fn packed_gradient(session: &crate::Session, name: &str) -> Option<Vec<f32>> {
    use crate::graph::ParamTransform;
    if session.has_param_grad(name) {
        return None;
    }
    let plan = session.plan();
    let &(buffer, ref sources, ref transform) = plan
        .derived_params
        .iter()
        .find(|entry| entry.1.iter().any(|source| source.0 == name))?;
    let packed = &plan.param_buffers.iter().find(|entry| entry.1 == buffer)?.0;
    if !session.has_param_grad(packed) {
        return None;
    }
    let ty = plan.param_types.get(&buffer)?;
    let mut grad = vec![0.0f32; ty.num_elements()];
    session.read_param_grad(packed, &mut grad);
    let (rows, width) = (ty.shape[0], ty.num_elements() / ty.shape[0]);
    let offset: usize = sources
        .iter()
        .take_while(|source| source.0 != name)
        .map(|source| source.1)
        .sum();
    let extent = sources.iter().find(|source| source.0 == name)?.1;
    match *transform {
        // Each row holds every source's columns in turn.
        ParamTransform::HorizontalConcat => Some(
            (0..rows)
                .flat_map(|row| grad[row * width + offset..row * width + offset + extent].to_vec())
                .collect(),
        ),
        // Sources are stacked as whole rows.
        ParamTransform::VerticalConcat => {
            Some(grad[offset * width..(offset + extent) * width].to_vec())
        }
    }
}

/// The op's variant name without its fields.
pub fn op_name(op: &Op) -> String {
    let debug = format!("{op:?}");
    debug
        .split(|c: char| !c.is_alphanumeric())
        .next()
        .unwrap_or_default()
        .to_string()
}
