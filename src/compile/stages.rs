use super::{BufferRef, ExecutionPlan};
use std::collections::{HashMap, HashSet};

#[derive(Debug)]
pub(crate) struct Preparation {
    pub groups: usize,
    pub inputs: HashSet<BufferRef>,
    pub ready: HashSet<BufferRef>,
}

/// Schedule the requested output dependencies before all remaining dispatches.
/// This runs before memory planning, so values crossing the boundary retain
/// their allocation until their last consumer. Fusion cannot cross stages.
pub(crate) fn schedule(
    plan: &mut ExecutionPlan,
    outputs: &[usize],
    serial: bool,
    fuse: bool,
) -> Preparation {
    assert!(!outputs.is_empty());
    #[cfg(any(test, debug_assertions))]
    let before = plan.dataflow_digest();
    let mut producers = HashMap::new();
    let mut readers = HashMap::<_, Vec<usize>>::new();
    for (index, dispatch) in plan.dispatches.iter().enumerate() {
        for buffer in dispatch.write_buffers() {
            assert!(
                producers.insert(buffer, index).is_none(),
                "prepared execution requires single-writer buffers"
            );
        }
        for buffer in dispatch.read_buffers() {
            readers.entry(buffer).or_default().push(index);
        }
    }
    let inputs: HashSet<_> = plan.input_buffers.iter().map(|entry| entry.1).collect();
    let mut pending: Vec<_> = outputs
        .iter()
        .map(|&i| {
            *plan
                .output_buffers
                .get(i)
                .expect("unknown preparation output")
        })
        .collect();
    let mut early = vec![false; plan.dispatches.len()];
    let mut ready = HashSet::new();
    while let Some(buffer) = pending.pop() {
        if !ready.insert(buffer) {
            continue;
        }
        if let Some(&producer) = producers.get(&buffer) {
            // An earlier dispatch that reads what this one replaces in place
            // has to run before it, so it joins the same stage.
            let replaced = plan.dispatches[producer]
                .write_buffers()
                .filter_map(|written| readers.get(&written))
                .flatten()
                .copied()
                .filter(|&reader| reader < producer);
            for index in std::iter::once(producer).chain(replaced) {
                if !std::mem::replace(&mut early[index], true) {
                    pending.extend(plan.dispatches[index].read_buffers());
                }
            }
        }
    }
    let early_inputs = inputs.intersection(&ready).copied().collect();
    let mut prefix = Vec::new();
    let mut suffix = Vec::new();
    for (index, dispatch) in std::mem::take(&mut plan.dispatches).into_iter().enumerate() {
        if early[index] {
            ready.extend(dispatch.write_buffers());
            prefix.push(dispatch);
        } else {
            suffix.push(dispatch);
        }
    }
    super::reorder_by_level(&mut prefix);
    super::reorder_by_level(&mut suffix);
    #[cfg(any(test, debug_assertions))]
    {
        let prefix_len = prefix.len();
        plan.dispatches = prefix;
        plan.dispatches.extend(suffix);
        assert_eq!(
            plan.dataflow_digest(),
            before,
            "stages::schedule altered plan dataflow"
        );
        suffix = plan.dispatches.split_off(prefix_len);
        prefix = std::mem::take(&mut plan.dispatches);
    }
    let mut groups = super::group_and_fuse(&mut prefix, serial, fuse);
    let prefix_groups = groups.len();
    let suffix_groups = super::group_and_fuse(&mut suffix, serial, fuse);
    let offset = prefix.len();
    groups.extend(
        suffix_groups
            .into_iter()
            .map(|range| range.start + offset..range.end + offset),
    );
    prefix.extend(suffix);
    plan.dispatches = prefix;
    plan.groups = groups;
    let prep = Preparation {
        groups: prefix_groups,
        inputs: early_inputs,
        ready,
    };
    plan.debug_validate_prepared(&prep, "stages::schedule");
    prep
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> ExecutionPlan {
        let mut graph = crate::Graph::new();
        let x = graph.input("x", &[4, 4]);
        let w = graph.parameter("w", &[4, 4]);
        let y = graph.matmul(x, w);
        let target = graph.input("late", &[4, 4]);
        let negative = graph.neg(target);
        let error = graph.add(y, negative);
        let squared = graph.mul(error, error);
        let loss = graph.mean_all(squared);
        graph.set_outputs(vec![loss, y]);
        crate::compile::compile(&crate::autodiff::differentiate(&graph))
    }
    #[test]
    fn closure_keeps_late_targets_and_gradients_after_preparation() {
        for (serial, fuse) in [(false, false), (false, true), (true, false)] {
            let mut p = plan();
            let before = p.dispatches.len();
            let layout = schedule(&mut p, &[1, 1], serial, fuse);
            assert!(layout.groups > 0 && layout.groups < p.groups.len());
            let prefix_end = p.groups[layout.groups - 1].end;
            let early_input = p
                .input_buffers
                .iter()
                .find(|entry| entry.0 == "x")
                .unwrap()
                .1;
            let late = p
                .input_buffers
                .iter()
                .find(|entry| entry.0 == "late")
                .unwrap()
                .1;
            assert!(layout.inputs.contains(&early_input));
            assert!(!layout.inputs.contains(&late));
            assert!(layout.ready.contains(&p.output_buffers[1]));
            assert!(!layout.ready.contains(&p.output_buffers[0]));
            assert!(
                p.dispatches[..prefix_end]
                    .iter()
                    .all(|d| !d.read_buffers().any(|b| b == late))
            );
            assert!(
                p.param_grad_pairs
                    .iter()
                    .all(|pair| !layout.ready.contains(&pair.1))
            );
            assert!(p.dispatches.len() <= before);
            assert_eq!(p.groups.last().unwrap().end, p.dispatches.len());
        }
    }
    #[test]
    #[should_panic(expected = "unknown preparation output")]
    fn rejects_unknown_output() {
        schedule(&mut plan(), &[42], false, true);
    }
    #[test]
    #[should_panic(expected = "single-writer")]
    fn rejects_ambiguous_writes() {
        let mut p = plan();
        p.dispatches.push(p.dispatches[0].clone());
        schedule(&mut p, &[1], false, true);
    }

    #[test]
    fn epilogue_input_producer_joins_prepared_prefix() {
        // y = matmul(x1, w1) + matmul(x2, w2); z = y + late; prepare_outputs = [0].
        // When the second matmul absorbs the Add epilogue reading MM1's output,
        // stages::schedule must still pull MM1 and x1 into the prefix.
        let mut g = crate::Graph::new();
        let x1 = g.input("x1", &[32, 32]);
        let w1 = g.parameter("w1", &[32, 32]);
        let x2 = g.input("x2", &[32, 32]);
        let w2 = g.parameter("w2", &[32, 32]);
        let late = g.input("late", &[32, 32]);
        let mm1 = g.matmul(x1, w1);
        let mm2 = g.matmul(x2, w2);
        let y = g.add(mm1, mm2);
        let z = g.add(y, late);
        g.set_outputs(vec![y, z]);

        let mut p = crate::compile::compile(&g);
        let fused_idx = p
            .dispatches
            .iter()
            .position(|d| d.matmul_epilogue.is_some())
            .expect("expected matmul with fused Add epilogue");
        let epi_input = p.dispatches[fused_idx]
            .matmul_epilogue
            .as_ref()
            .unwrap()
            .inputs[0]
            .buf;

        let prep = schedule(&mut p, &[0], false, true);
        let prefix_end = p.groups[prep.groups - 1].end;
        let producer_pos = p
            .dispatches
            .iter()
            .position(|d| d.output_buffer == epi_input)
            .expect("epilogue input producer");
        let consumer_pos = p
            .dispatches
            .iter()
            .position(|d| d.matmul_epilogue.is_some())
            .expect("fused matmul");
        assert!(
            producer_pos < consumer_pos && consumer_pos < prefix_end,
            "epilogue input producer ({producer_pos}) must precede consumer ({consumer_pos}) in prefix (< {prefix_end})"
        );
        let x1_buf = p.input_buffers.iter().find(|e| e.0 == "x1").unwrap().1;
        let late_buf = p.input_buffers.iter().find(|e| e.0 == "late").unwrap().1;
        assert!(prep.inputs.contains(&x1_buf));
        assert!(!prep.inputs.contains(&late_buf));
    }
}
