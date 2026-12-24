//! Lower graph nodes into dispatches.

use super::*;
use crate::kernels::attention_grad::{self, AttentionGrad, Part};
use crate::kernels::conv;

fn scalar_flash_attention(shader: &ShaderEntry) -> bool {
    match *shader {
        ShaderEntry::FlashAttention => true,
        ShaderEntry::AttentionGrad(kernel) => kernel.path == attention_grad::Path::Flash,
        _ => false,
    }
}

/// Columns one workgroup of [`ShaderEntry::ArgMaxSplit`] scans: eight loads
/// for each of its 256 lanes.
const ARGMAX_CHUNK: u32 = 2048;

/// Storage of an explicit reduced-precision dense product, which runs on the
/// typed cooperative kernel: any BF16 operand, or two F16 operands. `None`
/// for ordinary products and other operations.
fn typed_product_storage(graph: &Graph, node: &Node) -> Option<DType> {
    if !matches!(
        node.op,
        Op::MatMul
            | Op::MatMulAT
            | Op::MatMulBT
            | Op::FusedMatMulAdd
            | Op::FusedMatMulATAdd
            | Op::FusedMatMulBTAdd
    ) {
        return None;
    }
    let [a, b] = [0, 1].map(|i| graph.node(node.inputs[i]).ty.dtype);
    if a == DType::BF16 || b == DType::BF16 {
        Some(DType::BF16)
    } else if a == DType::F16 && b == DType::F16 {
        Some(DType::F16)
    } else {
        None
    }
}

impl<'a> Compiler<'a> {
    pub(super) fn new_with_options(
        graph: &'a Graph,
        options: CompileOptions,
        coop_caps: crate::codegen::CoopCaps,
        shared_memory_bytes: u32,
        allow_reduced_precision_attention_backward: bool,
    ) -> Self {
        for node in graph.nodes() {
            if node.ty.dtype == DType::BF16 {
                assert!(
                    matches!(node.op, Op::ToBF16 | Op::Identity | Op::StopGradient),
                    "BF16 currently supports internal conversion storage only"
                );
                assert!(
                    !graph.outputs().contains(&node.id),
                    "widen BF16 graph outputs with from_bf16"
                );
            }
            if node
                .inputs
                .iter()
                .any(|&id| graph.node(id).ty.dtype == DType::BF16)
            {
                assert!(
                    matches!(
                        node.op,
                        Op::FromBF16
                            | Op::Identity
                            | Op::StopGradient
                            | Op::MatMul
                            | Op::MatMulAT
                            | Op::MatMulBT
                            | Op::FusedMatMulAdd
                            | Op::FusedMatMulATAdd
                            | Op::FusedMatMulBTAdd
                            | Op::Conv2d { .. }
                    ),
                    "BF16 input to unsupported operation {:?}",
                    node.op
                );
            }
            // Ordinary dense kernels honor reduced storage only in B, through
            // its `WeightFormat`. They would read any other operand as F32.
            if matches!(
                node.op,
                Op::MatMul
                    | Op::MatMulAT
                    | Op::MatMulBT
                    | Op::FusedMatMulAdd
                    | Op::FusedMatMulATAdd
                    | Op::FusedMatMulBTAdd
            ) && typed_product_storage(graph, node).is_none()
            {
                let left = graph.node(node.inputs[0]).ty.dtype;
                assert_eq!(
                    left,
                    DType::F32,
                    "dense matrix products read the left operand as F32, not {left:?}"
                );
                if let Some(&addend) = node.inputs.get(2) {
                    let addend = graph.node(addend).ty.dtype;
                    assert_eq!(addend, DType::F32, "matrix addends are F32, not {addend:?}");
                }
            }
        }
        if let Some(shape) = options.gemv_shape {
            shape.validate();
        }
        Self {
            graph,
            plan: ExecutionPlan {
                buffers: vec![],
                logical_buffers: Vec::new(),
                param_buffers: vec![],
                param_types: HashMap::new(),
                input_buffers: Vec::new(),
                input_types: HashMap::new(),
                constant_buffers: Vec::new(),
                uniform_constants: Vec::new(),
                dispatches: Vec::new(),
                groups: Vec::new(),
                loss_buffer: None,
                output_buffers: Vec::new(),
                param_grad_pairs: Vec::new(),
                lse_buffers: Vec::new(),
                derived_params: Vec::new(),
                weight_buffers: HashMap::new(),
                node_buffers: Vec::new(),
                node_names: Vec::new(),
                knobs: options.knobs,
            },
            node_buffers: HashMap::new(),
            options,
            coop_caps,
            shared_memory_bytes,
            allow_reduced_precision_attention_backward,
            pending_grad_v_buffers: HashMap::new(),
            attention_row_dots: HashMap::new(),
            group_norm_grad_stats: HashMap::new(),
        }
    }

    pub(super) fn into_plan(mut self) -> ExecutionPlan {
        self.compile();

        // Propagate derived parameter info from graph to plan.
        for derived in &self.graph.derived_params {
            if let Some(&(_, buffer)) = self
                .plan
                .param_buffers
                .iter()
                .find(|entry| entry.0 == derived.name)
            {
                let sources = derived
                    .sources
                    .iter()
                    .map(|entry| (entry.0.clone(), entry.1))
                    .collect();
                self.plan
                    .derived_params
                    .push((buffer, sources, derived.transform.clone()));
            }
        }

        self.plan
    }

    pub(super) fn alloc_buffer(&mut self, size_bytes: usize) -> BufferRef {
        let idx = self.plan.buffers.len() as u32;
        self.plan.buffers.push(size_bytes);
        BufferRef(idx)
    }

    /// How many row slices a cooperative [`ShaderEntry::SumRows`] launch needs.
    ///
    /// Eight lanes already share each column. A tall matrix with few column
    /// groups still leaves those lanes on a long chain and the GPU idle.
    /// Short or wide reductions stay one slice so their rounding is unchanged.
    pub(super) fn row_reduction_splits(rows: u32, cols: u32) -> u32 {
        crate::kernels::occupancy::row_reduction_splits(rows, cols)
    }

    pub(super) fn push_sum_rows(&mut self, rows: u32, cols: u32, src: BufferRef, dst: BufferRef) {
        let splits = Self::row_reduction_splits(rows, cols);
        if splits == 1 {
            self.plan.dispatches.push(Dispatch {
                shader: ShaderEntry::SumRows,
                workgroups: [cols.div_ceil(32), 1, 1],
                input_buffers: vec![src],
                output_buffer: dst,
                extra_outputs: vec![],
                params: vec![rows, cols, 0, 0],
                ..Default::default()
            });
            return;
        }
        let bytes = (splits as usize)
            .checked_mul(cols as usize)
            .and_then(|n| n.checked_mul(4))
            .expect("row-split reduction size");
        let partial = self.alloc_buffer(bytes);
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::SumRows,
            workgroups: [cols.div_ceil(32), splits, 1],
            input_buffers: vec![src],
            output_buffer: partial,
            extra_outputs: vec![],
            params: vec![rows, cols, 0, splits],
            ..Default::default()
        });
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::SumRows,
            workgroups: [cols.div_ceil(32), 1, 1],
            input_buffers: vec![partial],
            output_buffer: dst,
            extra_outputs: vec![],
            params: vec![splits, cols, 0, 0],
            ..Default::default()
        });
    }

    /// The (mean, inv_std) buffer for GroupNorm backward over `input`,
    /// emitting its dispatch the first time either gradient asks for it.
    pub(super) fn group_norm_grad_stats(
        &mut self,
        input: NodeId,
        [batch, channels, spatial, num_groups]: [u32; 4],
        eps: f32,
    ) -> BufferRef {
        let key = (input, [batch, channels, spatial, num_groups], eps.to_bits());
        if let Some(&stats) = self.group_norm_grad_stats.get(&key) {
            return stats;
        }
        let slots = (batch * num_groups) as usize;
        let stats = self.alloc_buffer(slots * 2 * 4);
        let x = self.get_buffer(input);
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::GroupNormGradStats,
            workgroups: [batch * num_groups, 1, 1],
            input_buffers: vec![x],
            output_buffer: stats,
            extra_outputs: vec![],
            params: vec![batch, channels, spatial, num_groups, eps.to_bits(), 0, 0, 0],
            ..Default::default()
        });
        self.group_norm_grad_stats.insert(key, stats);
        stats
    }

    /// Buffer already allocated for a `CrossEntropyLogitsGrad` on the same
    /// `(logits, labels)` pair. Present only on training graphs.
    pub(super) fn ce_logits_grad_buffer(
        &self,
        logits: NodeId,
        labels: NodeId,
    ) -> Option<BufferRef> {
        self.graph.nodes().iter().find_map(|node| {
            if matches!(node.op, Op::CrossEntropyLogitsGrad)
                && node.inputs.first().copied() == Some(logits)
                && node.inputs.get(1).copied() == Some(labels)
            {
                Some(self.get_buffer(node.id))
            } else {
                None
            }
        })
    }

    /// Choose between FlashAttention (BQ>1) and MultiHeadAttn (BQ=1) for
    /// a forward attention dispatch. Returns (shader_entry, workgroups_x).
    pub(super) fn attention_dispatch(
        &self,
        q_seq: u32,
        head_dim: u32,
        num_heads: u32,
        requires_full_precision: bool,
        implementation: Option<crate::graph::AttentionImpl>,
    ) -> (ShaderEntry, [u32; 3]) {
        if implementation == Some(crate::graph::AttentionImpl::CooperativeF32) {
            assert!(
                crate::kernels::attention::admits_cooperative_f32(
                    q_seq,
                    head_dim,
                    num_heads,
                    self.coop_caps,
                    self.shared_memory_bytes,
                ),
                "selected native-f32 attention is unsupported on this target"
            );
            return (
                ShaderEntry::FlashAttentionCoopF32,
                [q_seq.div_ceil(16), num_heads, 1],
            );
        }
        // Pick the coop-matrix flash forward when the GPU has the
        // 16x16 f16 cooperative_matrix path (NVIDIA, RDNA3, Xe-HPG)
        // and the shape is compatible. ~3.2x faster per dispatch than
        // the scalar kernel on Blackwell. The env var
        // `MEGANEURA_FLASH_FWD_COOP=0` opts back to scalar (regression
        // escape hatch).
        let coop_disabled = !self.options.flash_forward_coop;
        if !coop_disabled
            && !requires_full_precision
            && self.coop_caps.supports_16x16_f16()
            && head_dim >= 16
            && head_dim.is_multiple_of(16)
            // Only power-of-two widths have run on cooperative hardware.
            && head_dim.is_power_of_two()
            && q_seq >= 16
            && crate::codegen::attention_coop_shared_bytes(ShaderGroup::FlashAttentionCoop, head_dim)
                <= u64::from(self.shared_memory_bytes)
        {
            return (
                ShaderEntry::FlashAttentionCoop,
                [q_seq.div_ceil(16), num_heads, 1],
            );
        }
        // The lane split must match forward codegen.
        let (_, tpq) = crate::codegen::attention_lanes(head_dim, self.options.knobs.flash_ept_cap);
        let bq = (self.options.knobs.flash.threads / tpq).max(1);
        if bq >= 2 && q_seq >= bq {
            (
                ShaderEntry::FlashAttention,
                [q_seq.div_ceil(bq), num_heads, 1],
            )
        } else {
            (ShaderEntry::MultiHeadAttn, [q_seq, num_heads, 1])
        }
    }

    /// The attention backward kernel for `part` of `node`, its workgroups
    /// and the scalar paths' elements per thread. A schedule's per-node cap
    /// pins a scalar path; otherwise the family picks the preferred kernel
    /// the target admits.
    pub(super) fn attention_grad_kernel(
        &self,
        node: &Node,
        part: Part,
        [rows, other_rows]: [u32; 2],
        heads: u32,
        head_dim: u32,
    ) -> (AttentionGrad, [u32; 3], u32) {
        let knobs = &self.options.knobs;
        let default_ept = match part {
            Part::Q => knobs.flash_grad_q_ept_cap,
            Part::KV => knobs.flash_grad_kv_ept_cap,
        };
        let problem = attention_grad::Problem {
            part,
            rows,
            other_rows,
            heads,
            head_dim,
            ept_cap: node.attention_ept_cap.unwrap_or(default_ept),
            pinned: node.attention_ept_cap.is_some(),
        };
        // Explicit full-precision forward regions retain F32 derivatives.
        let reduced_precision = match node.op {
            Op::MultiHeadAttnGradQ { fwd_node, .. }
            | Op::MultiHeadAttnGradK { fwd_node, .. }
            | Op::MultiHeadAttnGradV { fwd_node, .. } => {
                !self.graph.node(fwd_node).full_precision()
            }
            _ => false,
        };
        let target = attention_grad::Target {
            cooperative_f16: self.coop_caps.f16_attention_rows != 0
                || self.coop_caps.supports_16x16_f16(),
            // Native8 retains its established default. Native16 is an
            // explicitly extracted implementation, chosen by measurement.
            cooperative_f32: self.coop_caps.f32_tile == 8
                || (self.coop_caps.f32_tile == 16
                    && (node.attention_impl.is_some()
                        || self.options.prefer_attention_grad
                            == Some(attention_grad::Path::Cooperative(
                                attention_grad::Operands::F32,
                            )))),
            shared_memory_bytes: self.shared_memory_bytes,
            reduced_precision: reduced_precision && self.allow_reduced_precision_attention_backward,
            prefer: self.options.prefer_attention_grad,
        };
        let kernel = if node.attention_impl == Some(crate::graph::AttentionImpl::CooperativeF32) {
            use crate::kernels::{
                Family,
                attention_grad::{Operands, Path},
            };
            let path = Path::Cooperative(Operands::F32);
            path.admits(&problem, &target)
                .expect("selected native-f32 attention gradient is unsupported on this target");
            AttentionGrad::new(part, path)
        } else {
            AttentionGrad::select(&problem, &target)
        };
        (
            kernel,
            kernel.workgroups_with_threads(&problem, knobs.flash.threads),
            problem.ept_cap,
        )
    }

    pub(super) fn get_buffer(&self, node: NodeId) -> BufferRef {
        self.node_buffers[&node]
    }

    /// Pairs `(reader, write)`: `write` is a cache write, and `reader` is
    /// another node that takes the value it replaces.
    ///
    /// A cache write shares its cache's buffer, so every other reader of
    /// that cache has to be emitted first. Scheduling and fusion then keep
    /// a read ahead of any later write of the same buffer. Two uses that no
    /// order satisfies are refused here, a second write to the cache and
    /// the replaced value as a graph output. The sort refuses the third, a
    /// reader that also depends on the write.
    fn cache_write_order(&self) -> Vec<(NodeId, NodeId)> {
        // The node whose value `id` holds: itself, or the source that a
        // zero-cost alias forwards.
        let value = |mut id: NodeId| {
            loop {
                let node = self.graph.node(id);
                let forwarded = match node.op {
                    Op::Identity | Op::StopGradient => node.inputs.first().copied(),
                    _ => None,
                };
                match forwarded {
                    Some(input) if self.get_buffer(input) == self.get_buffer(id) => id = input,
                    _ => return id,
                }
            }
        };
        // Replaced value → the write that replaces it.
        let mut writes = HashMap::new();
        for node in self.graph.nodes() {
            if matches!(node.op, Op::CacheWrite | Op::CacheWritePrefix) {
                let replaced = value(node.inputs[1]);
                if let Some(other) = writes.insert(replaced, node.id) {
                    panic!(
                        "cache writes %{other} and %{} both replace the value of %{replaced}; \
                         a cache has one successor, so chain the second write onto the first",
                        node.id,
                    );
                }
            }
        }
        for (index, &output) in self.graph.outputs().iter().enumerate() {
            if let Some(write) = writes.get(&value(output)) {
                panic!(
                    "output {index} returns the value of %{output}, which cache write %{write} \
                     replaces in place; return `Graph::materialize` of it",
                );
            }
        }
        let mut order = Vec::new();
        for node in self.graph.nodes() {
            // An alias forwards the value. Its own readers are the ones that count.
            if value(node.id) != node.id {
                continue;
            }
            for &input in &node.inputs {
                match writes.get(&value(input)) {
                    Some(&write) if write != node.id => order.push((node.id, write)),
                    _ => {}
                }
            }
        }
        order
    }

    pub(super) fn is_f32_unit_constant(&self, node: NodeId) -> bool {
        let node = self.graph.node(node);
        node.ty.dtype == DType::F32
            && match node.op {
                Op::Constant { ref data } => {
                    !data.is_empty()
                        && data
                            .iter()
                            .all(|value| value.to_bits() == 1.0_f32.to_bits())
                }
                Op::Fill { value } => {
                    node.ty.num_elements() > 0 && value.to_bits() == 1.0_f32.to_bits()
                }
                _ => false,
            }
    }

    pub(super) fn emit_sum_inner(
        &mut self,
        input: BufferRef,
        output: BufferRef,
        rows: u32,
        inner: u32,
    ) {
        self.emit_packed_inner_reduction(
            crate::schedule::ReduceOp::Sum,
            input,
            output,
            rows,
            inner,
        );
    }

    /// `[rows, inner]` → `[rows, 1]`, packing narrow rows into one
    /// workgroup so short reductions do not launch mostly idle lanes.
    pub(super) fn emit_packed_inner_reduction(
        &mut self,
        op: crate::schedule::ReduceOp,
        input: BufferRef,
        output: BufferRef,
        rows: u32,
        inner: u32,
    ) {
        const WORKGROUP_SIZE: u32 = 256;
        // About 16 elements a lane: wider rows keep a whole workgroup, and
        // short ones share it. ResNet-50's BatchNorm sums over a 7×7 stage
        // (8192 rows of 49) took 29.6 µs on one row a workgroup and 4.7 on
        // 64; 4096 rows of 196 17.2 → 4.9 (RTX 5070, profiled).
        let rows_per_workgroup = if inner <= 32 {
            WORKGROUP_SIZE
        } else {
            WORKGROUP_SIZE / inner.div_ceil(16).next_power_of_two().min(WORKGROUP_SIZE)
        };
        self.emit_inner_reduction(op, input, output, rows, inner, rows_per_workgroup);
    }

    pub(super) fn emit_sum_inner_with_rows_per_workgroup(
        &mut self,
        input: BufferRef,
        output: BufferRef,
        rows: u32,
        inner: u32,
        rows_per_workgroup: u32,
    ) {
        self.emit_inner_reduction(
            crate::schedule::ReduceOp::Sum,
            input,
            output,
            rows,
            inner,
            rows_per_workgroup,
        );
    }

    /// `[rows, inner]` → `[rows, 1]` with `op` combining each row.
    pub(super) fn emit_inner_reduction(
        &mut self,
        op: crate::schedule::ReduceOp,
        input: BufferRef,
        output: BufferRef,
        rows: u32,
        inner: u32,
        rows_per_workgroup: u32,
    ) {
        const WORKGROUP_SIZE: u32 = 256;
        let kernel = ReductionKernel {
            op,
            prologue: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0)],
                output: 0,
            },
            extra_prologues: vec![],
            epilogue: None,
            n_per_elem: 1,
            n_per_row: 0,
            workgroup_size: WORKGROUP_SIZE,
            rows_per_workgroup,
            gather_elem: Vec::new(),
            input_row_repeats: Vec::new(),
            preserve_tree_order: false,
        };
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            workgroups: [rows.div_ceil(rows_per_workgroup), 1, 1],
            input_buffers: vec![input],
            output_buffer: output,
            extra_outputs: vec![],
            params: vec![rows, inner, 1.0_f32.to_bits(), 0],

            kernel: Kernel::Reduction(kernel),
            ..Default::default()
        });
    }

    /// Argmax of each row longer than [`ARGMAX_CHUNK`] columns. One workgroup
    /// scanning a vocabulary-sized row waits on its loads one after another,
    /// so a workgroup per chunk writes the chunk's first largest value and
    /// column, and one more per row picks the first largest of those.
    fn emit_argmax_split(&mut self, input: BufferRef, output: BufferRef, rows: u32, columns: u32) {
        let parts = columns.div_ceil(ARGMAX_CHUNK);
        let winners = self.alloc_buffer((rows * parts * 2) as usize * 4);
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::ArgMaxSplit,
            workgroups: [rows * parts, 1, 1],
            input_buffers: vec![input],
            output_buffer: winners,
            extra_outputs: vec![],
            params: vec![columns, 0, ARGMAX_CHUNK, 0],
            ..Default::default()
        });
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::ArgMaxSplit,
            workgroups: [rows, 1, 1],
            input_buffers: vec![winners],
            output_buffer: output,
            extra_outputs: vec![],
            params: vec![parts, 0, 0, 0],
            ..Default::default()
        });
    }

    /// Sum or mean of a whole tensor into `output[0]`.
    ///
    /// One workgroup streams up to 32K elements; beyond that, up to 256
    /// workgroups write partial sums of grid-strided slices and one more
    /// finishes them (and divides, for a mean), so a large loss is not
    /// limited to a single workgroup.
    pub(super) fn emit_reduce_all(
        &mut self,
        shader: ShaderEntry,
        input: BufferRef,
        output: BufferRef,
        len: u32,
    ) {
        const PER_WORKGROUP: u32 = 16 * 1024;
        let groups = (len / PER_WORKGROUP).clamp(1, 256);
        if groups == 1 {
            self.plan.dispatches.push(Dispatch {
                shader,
                workgroups: [1, 1, 1],
                input_buffers: vec![input],
                output_buffer: output,
                extra_outputs: vec![],
                params: vec![len, 0, 0, 0],

                ..Default::default()
            });
            return;
        }
        let partials = self.alloc_buffer(groups as usize * 4);
        self.plan.dispatches.push(Dispatch {
            shader: shader.clone(),
            workgroups: [groups, 1, 1],
            input_buffers: vec![input],
            output_buffer: partials,
            extra_outputs: vec![],
            params: vec![len, 0, 0, 0],
            ..Default::default()
        });
        self.plan.dispatches.push(Dispatch {
            shader,
            workgroups: [1, 1, 1],
            input_buffers: vec![partials],
            output_buffer: output,
            extra_outputs: vec![],
            params: vec![groups, len, 0, 0],
            ..Default::default()
        });
    }

    /// D[row] = dot(d_out[row], o[row]) over `head_dim`-wide rows, for the
    /// attention backward kernels. Sharing D keeps dQ and dK/dV ready at the
    /// same dependency level, preserving overlap and projection-gradient batching.
    pub(super) fn emit_attention_row_dot(
        &mut self,
        d_out: BufferRef,
        o: BufferRef,
        rows: u32,
        head_dim: u32,
    ) -> BufferRef {
        use crate::schedule::ReduceOp;

        let key = (d_out, o, rows, head_dim);
        if let Some(&row_dot) = self.attention_row_dots.get(&key) {
            return row_dot;
        }
        const WORKGROUP_SIZE: u32 = 256;
        let lanes = head_dim.next_power_of_two().clamp(2, WORKGROUP_SIZE);
        let row_dot = self.alloc_buffer(rows as usize * 4);
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            workgroups: [rows.div_ceil(WORKGROUP_SIZE / lanes), 1, 1],
            input_buffers: vec![d_out, o],
            output_buffer: row_dot,
            extra_outputs: vec![],
            params: vec![rows, head_dim, 1.0_f32.to_bits(), 0],
            kernel: Kernel::Reduction(ReductionKernel {
                op: ReduceOp::Sum,
                prologue: PointwiseDAG {
                    n_inputs: 2,
                    ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Mul(0, 1)],
                    output: 2,
                },
                extra_prologues: vec![],
                epilogue: None,
                n_per_elem: 2,
                n_per_row: 0,
                workgroup_size: WORKGROUP_SIZE,
                rows_per_workgroup: WORKGROUP_SIZE / lanes,
                gather_elem: Vec::new(),
                input_row_repeats: Vec::new(),
                preserve_tree_order: false,
            }),
            ..Default::default()
        });
        self.attention_row_dots.insert(key, row_dot);
        row_dot
    }

    /// Copy into `output`, of extents `dims` (rank 4, leading unit axes
    /// for lower ranks), the input element at `Σ index · strides`: a
    /// permutation, or a broadcast where a stride is zero.
    pub(super) fn emit_strided_copy(
        &mut self,
        input: BufferRef,
        output: BufferRef,
        dims: [u32; 4],
        strides: [u32; 4],
    ) {
        let total = dims
            .iter()
            .try_fold(1u32, |n, &d| n.checked_mul(d))
            .expect("strided copy size exceeds u32");
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Permute,
            workgroups: linear_grid(total.div_ceil(256)),
            input_buffers: vec![input],
            output_buffer: output,
            params: [&[total, dims[1], dims[2], dims[3]][..], &strides].concat(),
            ..Default::default()
        });
    }

    pub(super) fn emit_broadcast_inner(
        &mut self,
        input: BufferRef,
        output: BufferRef,
        rows: u32,
        inner: u32,
    ) {
        let total = rows
            .checked_mul(inner)
            .expect("inner broadcast element count exceeds u32");
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::GlobalAvgPoolGrad,
            workgroups: [total.div_ceil(256), 1, 1],
            input_buffers: vec![input],
            output_buffer: output,
            extra_outputs: vec![],
            params: vec![total, inner, 1, 0],

            ..Default::default()
        });
    }

    pub(super) fn compile(&mut self) {
        // First pass: allocate buffers for all nodes
        for node in self.graph.nodes() {
            // Cache outputs must alias before allocating views of the result.
            if matches!(node.op, Op::CacheWrite | Op::CacheWritePrefix) {
                let cache = self.get_buffer(node.inputs[1]);
                self.node_buffers.insert(node.id, cache);
                continue;
            }
            // Identity and StopGradient are zero-cost: alias the input
            // buffer. (Identity may also reshape; StopGradient is forward-
            // identity with backward zero, handled in autodiff.)
            if matches!(node.op, Op::Identity | Op::StopGradient) && !node.inputs.is_empty() {
                if let Some(&input_buf) = self.node_buffers.get(&node.inputs[0]) {
                    self.node_buffers.insert(node.id, input_buf);
                    continue;
                }
            }
            let buf = self.alloc_buffer(node.ty.size_bytes());
            self.node_buffers.insert(node.id, buf);

            match node.op {
                Op::Parameter { ref name } => {
                    self.plan.param_buffers.push((name.clone(), buf));
                    self.plan.param_types.insert(buf, node.ty.clone());
                    let wf = WeightFormat::from_dtype(node.ty.dtype);
                    if wf.uses_reduced_storage() {
                        let shape = &node.ty.shape;
                        let (rows, cols) = if shape.len() >= 2 {
                            (shape[0], shape[1])
                        } else {
                            (shape[0], 1)
                        };
                        self.plan.weight_buffers.insert(buf, (wf, rows, cols));
                    }
                }
                Op::Input { ref name } => {
                    self.plan.input_buffers.push((name.clone(), buf));
                    self.plan.input_types.insert(buf, node.ty.clone());
                }
                Op::Constant { .. } | Op::Fill { .. } => {}
                Op::MultiHeadAttnGradV { fwd_node, .. } => {
                    self.pending_grad_v_buffers.insert(fwd_node, buf);
                }
                Op::MultiHeadAttn { num_heads, .. }
                | Op::CausalAttention { num_heads, .. }
                | Op::CausalAttentionRoPE { num_heads, .. }
                | Op::SlidingWindowAttention { num_heads, .. }
                | Op::FullAttention { num_heads, .. }
                | Op::BlockCausalAttention { num_heads, .. }
                | Op::CrossAttention { num_heads, .. } => {
                    let q_seq = node.ty.shape[0];
                    // LSE buffer: [0..q_seq*num_heads*2): LSE data (max_score, log_sum_exp per pos×head)
                    let lse_part = q_seq * num_heads as usize * 2;
                    let lse_buf = self.alloc_buffer(lse_part * 4);
                    self.plan.lse_buffers.push((node.id, lse_buf));
                }
                _ => {}
            }
        }

        // Second pass: emit dispatches in topological order.
        // The optimizer may create new nodes at high IDs that are referenced
        // by existing nodes at lower IDs (e.g. SwiGLU concat fusion creates
        // a new MatMul at the end, referenced by the original SwiGLU node).
        // Processing in ID order would dispatch consumers before producers.
        let topo = topological_order(self.graph, &self.cache_write_order());
        for &node_id in &topo {
            let first_new = self.plan.dispatches.len();
            self.compile_node(&self.graph.nodes()[node_id as usize]);
            // Stamp provenance on every dispatch this node emitted.
            for d in &mut self.plan.dispatches[first_new..] {
                d.origin.push(node_id);
            }
        }

        // Record the node → buffer map and node names for debug readback.
        let mut node_buffers: Vec<(NodeId, BufferRef)> =
            self.node_buffers.iter().map(|(&n, &b)| (n, b)).collect();
        node_buffers.sort_unstable_by_key(|&(n, _)| n);
        self.plan.node_buffers = node_buffers;
        self.plan.node_names = self
            .graph
            .nodes()
            .iter()
            .filter_map(|n| n.name.clone().map(|name| (n.id, name)))
            .collect();

        // Generate labels for profiling
        for d in &mut self.plan.dispatches {
            d.label = match d.shader {
                // A generated kernel is named after the op that produced it.
                ShaderEntry::Generated => {
                    let op = d.origin.first().map_or_else(
                        || "Generated".to_string(),
                        |&n| {
                            let op = format!("{:?}", self.graph.node(n).op);
                            op.split(|c: char| !c.is_ascii_alphanumeric())
                                .next()
                                .unwrap_or_default()
                                .to_string()
                        },
                    );
                    format!("{op}[{}x{}]", d.params[0], d.params[1])
                }
                ShaderEntry::BlockMatMul
                | ShaderEntry::BlockMatMulAT
                | ShaderEntry::BlockMatMulBT
                | ShaderEntry::BatchMatMul
                | ShaderEntry::BatchMatMulAT
                | ShaderEntry::BatchMatMulBT => {
                    format!(
                        "{:?}[g={},{}x{}x{}]",
                        d.shader, d.params[3], d.params[0], d.params[1], d.params[2]
                    )
                }
                ShaderEntry::MatMul
                | ShaderEntry::FusedMatMulAdd
                | ShaderEntry::MatMulGemv
                | ShaderEntry::MatMulGemvAdd => {
                    format!(
                        "{:?}[{}x{}x{}]",
                        d.shader, d.params[0], d.params[2], d.params[1]
                    )
                }
                ShaderEntry::MatMulAT
                | ShaderEntry::MatMulBT
                | ShaderEntry::MatMulGemvBT
                | ShaderEntry::MatMulGemvBTAdd
                | ShaderEntry::FusedMatMulATAdd
                | ShaderEntry::FusedMatMulBTAdd => {
                    format!(
                        "{:?}[{}x{}x{}]",
                        d.shader, d.params[0], d.params[1], d.params[2]
                    )
                }
                ShaderEntry::MultiHeadAttn
                | ShaderEntry::AttentionGrad(AttentionGrad {
                    path: attention_grad::Path::Rowwise,
                    ..
                }) => {
                    let nh = d.params[2] >> 16;
                    let nkv = d.params[2] & 0xFFFF;
                    format!(
                        "{:?}[q={},kv={},h={}/{}]",
                        d.shader, d.params[0], d.params[1], nh, nkv
                    )
                }
                ShaderEntry::RmsNormGradW
                | ShaderEntry::RmsNormGradWRowPar
                | ShaderEntry::RmsNormGradX
                | ShaderEntry::LayerNormGradWB
                | ShaderEntry::LayerNormGradX => {
                    format!("{:?}[{}x{}]", d.shader, d.params[0], d.params[1])
                }
                _ => {
                    if d.params[0] > 0 {
                        format!("{:?}[{}]", d.shader, d.params[0])
                    } else {
                        format!("{:?}", d.shader)
                    }
                }
            };
            // Prefix the graph-level name when the originating node has one,
            // so profiler rows and dumps read "blk3.mlp.gate: MatMul[...]"
            // instead of a dozen identical "MatMul[...]" entries.
            if let Some(name) = d.origin.iter().find_map(|&n| self.graph.node_name(n)) {
                d.label = format!("{name}: {}", d.label);
            }
        }

        // Outputs layout (from autodiff): [user_outputs..., param_grads...],
        // where the trailing entries are the gradients `param_grads()` pairs
        // with their parameters. For inference (no autodiff) there are none
        // and every output is user-facing.
        let outputs = self.graph.outputs();

        // Collect user-facing output buffers (accessible via read_output_by_index).
        for &out_id in &outputs[..self.graph.num_user_outputs()] {
            self.plan.output_buffers.push(self.get_buffer(out_id));
        }
        if let Some(&loss_id) = outputs.first() {
            self.plan.loss_buffer = Some(self.get_buffer(loss_id));
        }

        // Only parameters the loss reaches are paired. The optimizer walks
        // these pairs, so a frozen or unused parameter is never updated.
        for (param, grad) in self.graph.param_grads() {
            let (param_node, grad_node) = (self.graph.node(param), self.graph.node(grad));
            assert_eq!(
                grad_node.ty.num_elements(),
                param_node.ty.num_elements(),
                "the gradient of {:?} does not match its size",
                param_node.op,
            );
            self.plan
                .param_grad_pairs
                .push((self.get_buffer(param), self.get_buffer(grad)));
        }
    }

    /// A dense product `A·B`, `Aᵀ·B` or `A·Bᵀ`, optionally plus `D`: the
    /// 64-wide tiled kernel, or the GEMV or unit-constant specialization its
    /// layout admits.
    fn emit_dense_matmul(&mut self, node: &Node, out_buf: BufferRef) {
        use crate::kernels::matmul::Layout;
        let layout = match node.op {
            Op::MatMul => Layout::Plain,
            Op::FusedMatMulAdd => Layout::PlainAdd,
            Op::MatMulAT => Layout::TransposedA,
            Op::FusedMatMulATAdd => Layout::TransposedAAdd,
            Op::MatMulBT => Layout::TransposedB,
            Op::FusedMatMulBTAdd => Layout::TransposedBAdd,
            _ => unreachable!("{:?} is not a dense product", node.op),
        };
        let a = self.get_buffer(node.inputs[0]);
        let mut input_buffers = vec![a, self.get_buffer(node.inputs[1])];
        if layout.has_addend() {
            input_buffers.push(self.get_buffer(node.inputs[2]));
        }
        let wf = WeightFormat::from_dtype(self.graph.node(node.inputs[1]).ty.dtype);
        let plain = matches!(layout, Layout::Plain | Layout::PlainAdd);
        let transposed_b = matches!(layout, Layout::TransposedB | Layout::TransposedBAdd);
        // Block-quantized weights pack along the parameter's first
        // dimension, which is N for a transposed B, while every packed
        // decoder indexes along K. There is no correct reading of a block
        // format on this op, so refuse at compile time rather than emit a
        // kernel that returns plausible numbers. Graph rewrites can fuse
        // `Add(MatMulBT, ?)` before compile, so the addend form checks too.
        // f16 is unaffected: it is an elementwise cast at the same index,
        // not a block layout.
        assert!(
            !(transposed_b && wf.is_quantized()),
            "matmul_bt does not support block-quantized weights: their blocks \
             run along the parameter's first dimension, which is N here, not K"
        );
        let a_shape = &self.graph.node(node.inputs[0]).ty.shape;
        let b_shape = &self.graph.node(node.inputs[1]).ty.shape;
        let [m, k, n] = match layout {
            Layout::Plain | Layout::PlainAdd => [a_shape[0], a_shape[1], b_shape[1]],
            // A is [K, M] and B is [K, N].
            Layout::TransposedA | Layout::TransposedAAdd => [a_shape[1], a_shape[0], b_shape[1]],
            // A is [M, K] and B is [N, K].
            Layout::TransposedB | Layout::TransposedBAdd => [a_shape[0], a_shape[1], b_shape[0]],
        }
        .map(|dimension| dimension as u32);
        if layout == Layout::Plain && n == 1 && k <= 32 && self.is_f32_unit_constant(node.inputs[1])
        {
            // A narrow multiplication by an all-ones column is a
            // scalar-order row sum. Keep MatMul in the graph so its
            // autodiff topology and accumulation order are unchanged;
            // specialize only the physical forward dispatch.
            self.emit_sum_inner(a, out_buf, m, k);
            return;
        }
        if layout == Layout::TransposedB && k == 1 && self.is_f32_unit_constant(node.inputs[1]) {
            // MatMul's input gradient against a unit column is an
            // exact row broadcast. Preserve the MatMulBT graph node
            // and its dependency order while avoiding tiled GEMM.
            self.emit_broadcast_inner(a, out_buf, m, n);
            return;
        }
        // K-split GEMVs. The forward ones may group adjacent output vec4s
        // within a workgroup for contiguous weight reads; the transposed
        // ones only ever see f32 and f16, since the assert above turned
        // every block format away.
        let gemv = m == 1
            && match layout {
                Layout::Plain | Layout::PlainAdd => n.is_multiple_of(4),
                Layout::TransposedB | Layout::TransposedBAdd => k.is_multiple_of(4),
                Layout::TransposedA | Layout::TransposedAAdd => false,
            };
        let shader = match (layout, gemv) {
            (Layout::Plain, false) => ShaderEntry::MatMul,
            (Layout::Plain, true) => ShaderEntry::MatMulGemv,
            (Layout::PlainAdd, false) => ShaderEntry::FusedMatMulAdd,
            (Layout::PlainAdd, true) => ShaderEntry::MatMulGemvAdd,
            (Layout::TransposedA, _) => ShaderEntry::MatMulAT,
            (Layout::TransposedAAdd, _) => ShaderEntry::FusedMatMulATAdd,
            (Layout::TransposedB, false) => ShaderEntry::MatMulBT,
            (Layout::TransposedB, true) => ShaderEntry::MatMulGemvBT,
            (Layout::TransposedBAdd, false) => ShaderEntry::FusedMatMulBTAdd,
            (Layout::TransposedBAdd, true) => ShaderEntry::MatMulGemvBTAdd,
        };
        // Small-batch (M in 2..=8) Q8_1-activation integer-dot path for GGML
        // Q4_0 and Meganeura Q8 weights: quantizes all M activation rows once
        // per 32-column tile in workgroup memory and reuses each loaded weight
        // block across all M rows.
        let small_batch_int_dot = plain
            && (2..=8).contains(&m)
            && self.options.quantized_activations
            && matches!(wf, WeightFormat::Q40 | WeightFormat::Q8)
            && k.is_multiple_of(32);
        let mut dispatch = Dispatch {
            shader,
            input_buffers,
            output_buffer: out_buf,
            params: layout.params_words(m, n, k),
            weight_format: wf,
            ..Default::default()
        };
        dispatch.workgroups = if small_batch_int_dot {
            dispatch.kernel = Kernel::SmallBatchIntDot;
            [n.div_ceil(32), 1, 1]
        } else if !gemv {
            dispatch
                .product()
                .expect("dense product")
                .launch(crate::kernels::matmul::Variant::DefaultScalar, 1)
                .workgroups
        } else {
            let group = dispatch.shader.shader_group();
            dispatch.kernel = self.options.gemv_kernel(group, wf, self.coop_caps, n);
            if plain {
                gemv_workgroups(n, dispatch.gemv_shape().unwrap())
            } else {
                row_gemv_workgroups(n.div_ceil(self.options.gemv_shape.map_or(1, |s| s.bt_rows)))
            }
        };
        self.plan.dispatches.push(dispatch);
    }

    pub(super) fn compile_node(&mut self, node: &Node) {
        let out_buf = self.get_buffer(node.id);
        let dispatch_start = self.plan.dispatches.len();

        if let Some(storage) = typed_product_storage(self.graph, node) {
            assert!(
                node.inputs[..2]
                    .iter()
                    .all(|&id| self.graph.node(id).ty.dtype == storage),
                "{storage:?} matrix products require two {storage:?} operands"
            );
            let a = &self.graph.node(node.inputs[0]).ty.shape;
            let b = &self.graph.node(node.inputs[1]).ty.shape;
            let transpose_a = matches!(node.op, Op::MatMulAT | Op::FusedMatMulATAdd);
            let transpose_b = matches!(node.op, Op::MatMulBT | Op::FusedMatMulBTAdd);
            let addend = node.inputs.len() == 3;
            if addend {
                assert_eq!(self.graph.node(node.inputs[2]).ty.dtype, DType::F32);
            }
            let (m, k) = if transpose_a {
                (a[1], a[0])
            } else {
                (a[0], a[1])
            };
            let n = if transpose_b { b[0] } else { b[1] };
            let [m, n, k] = [m, n, k]
                .map(|dimension| u32::try_from(dimension).expect("typed matrix dimension"));
            for (rows, columns) in [(m, k), (k, n), (m, n)] {
                rows.checked_mul(columns)
                    .expect("typed matrix address space");
            }
            // Leave fused epilogues intact. Partitions must be reduced in F32
            // before any explicit BF16 output conversion.
            let splits = if addend {
                1
            } else {
                crate::kernels::matmul::matrix_splits(m, n, k)
            };
            let layout = match node.op {
                Op::MatMul => crate::kernels::matmul::Layout::Plain,
                Op::MatMulAT => crate::kernels::matmul::Layout::TransposedA,
                Op::MatMulBT => crate::kernels::matmul::Layout::TransposedB,
                Op::FusedMatMulAdd => crate::kernels::matmul::Layout::PlainAdd,
                Op::FusedMatMulATAdd => crate::kernels::matmul::Layout::TransposedAAdd,
                Op::FusedMatMulBTAdd => crate::kernels::matmul::Layout::TransposedBAdd,
                _ => unreachable!(),
            };
            let types = crate::codegen::MatrixTypes::reduced(storage);
            let product = crate::kernels::matmul::Product {
                layout,
                m,
                n,
                k,
                weights: WeightFormat::F32,
                types: Some(types),
            };
            let grid = product
                .launch(
                    crate::kernels::matmul::Variant::CooperativeTyped { specialize: false },
                    splits,
                )
                .workgroups;
            assert!(workgroups_within_portable_limits(grid));
            let partial = if splits > 1 {
                self.alloc_buffer((m as usize) * (n as usize) * (splits as usize) * 4)
            } else {
                out_buf
            };
            let dispatch = Dispatch {
                shader: layout.entry_ref().clone(),
                kernel: super::Kernel::CooperativeTyped {
                    types,
                    splits,
                    specialize: false,
                },
                workgroups: grid,
                input_buffers: node.inputs.iter().map(|&id| self.get_buffer(id)).collect(),
                output_buffer: partial,
                params: layout.params_words(m, n, k),
                fusion_barrier: true,
                // The typed kernel is fixed by storage, not by a schedule:
                // kernel selection keeps it, and tuning only varies K
                // partitions within the partial buffer.
                schedule_locked: false,
                origin: vec![node.id],
                ..Default::default()
            };
            let reduction = dispatch.partial_sum(partial, out_buf, m * n, splits, true);
            self.plan.dispatches.push(dispatch);
            if splits > 1 {
                self.plan.dispatches.push(reduction);
            }
            return;
        }

        match node.op {
            // Leaf nodes and dead nodes: no dispatch needed
            Op::Input { .. }
            | Op::Parameter { .. }
            | Op::Constant { .. }
            | Op::Fill { .. }
            | Op::Nop
            | Op::Identity
            | Op::StopGradient
            | Op::CrossEntropyLogitsGrad => {}

            Op::Materialize => {
                let input = self.get_buffer(node.inputs[0]);
                let len = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, 0, 0, 0],
                    kernel: Kernel::Pointwise(PointwiseDAG {
                        n_inputs: 1,
                        ops: vec![Pw::LoadInput(0)],
                        output: 0,
                    }),
                    fusion_barrier: true,
                    ..Default::default()
                });
            }

            Op::MatMul
            | Op::MatMulAT
            | Op::MatMulBT
            | Op::FusedMatMulAdd
            | Op::FusedMatMulATAdd
            | Op::FusedMatMulBTAdd => self.emit_dense_matmul(node, out_buf),

            Op::BlockMatMul
            | Op::BlockMatMulAT { .. }
            | Op::BlockMatMulBT
            | Op::BatchMatMul
            | Op::BatchMatMulAT
            | Op::BatchMatMulBT => {
                let a = self.get_buffer(node.inputs[0]);
                let b = self.get_buffer(node.inputs[1]);
                let a_ty = &self.graph.node(node.inputs[0]).ty;
                let b_ty = &self.graph.node(node.inputs[1]).ty;
                assert_eq!(a_ty.dtype, crate::graph::DType::F32);
                assert_eq!(b_ty.dtype, crate::graph::DType::F32);
                for ty in [a_ty, b_ty, &node.ty] {
                    let elements = ty
                        .shape
                        .iter()
                        .try_fold(1usize, |n, &d| n.checked_mul(d))
                        .expect("block tensor size overflow");
                    assert!(
                        elements <= u32::MAX as usize,
                        "block tensor exceeds shader index range"
                    );
                }
                let (shader, groups, m, n, k) = match node.op {
                    Op::BlockMatMul => (
                        ShaderEntry::BlockMatMul,
                        b_ty.shape[0],
                        a_ty.shape[0],
                        b_ty.shape[2],
                        b_ty.shape[1],
                    ),
                    Op::BlockMatMulAT { groups } => (
                        ShaderEntry::BlockMatMulAT,
                        groups,
                        a_ty.shape[1] / groups,
                        b_ty.shape[1] / groups,
                        a_ty.shape[0],
                    ),
                    Op::BlockMatMulBT => (
                        ShaderEntry::BlockMatMulBT,
                        b_ty.shape[0],
                        a_ty.shape[0],
                        b_ty.shape[1],
                        b_ty.shape[2],
                    ),
                    // The output is `[B, M, N]` and the reduction runs along
                    // the side of `a` that does not land in the output.
                    Op::BatchMatMul => (
                        ShaderEntry::BatchMatMul,
                        node.ty.shape[0],
                        node.ty.shape[1],
                        node.ty.shape[2],
                        a_ty.shape[2],
                    ),
                    Op::BatchMatMulAT => (
                        ShaderEntry::BatchMatMulAT,
                        node.ty.shape[0],
                        node.ty.shape[1],
                        node.ty.shape[2],
                        a_ty.shape[1],
                    ),
                    Op::BatchMatMulBT => (
                        ShaderEntry::BatchMatMulBT,
                        node.ty.shape[0],
                        node.ty.shape[1],
                        node.ty.shape[2],
                        a_ty.shape[2],
                    ),
                    _ => unreachable!(),
                };
                let [m, n, k, groups] = [m, n, k, groups].map(|d| u32::try_from(d).unwrap());
                assert!(
                    groups <= 65535,
                    "block count exceeds portable dispatch limit"
                );
                // Match the ordinary scalar per-block tile choice. This
                // operator does not opt into GEMV or cooperative variants.
                let small = m.div_ceil(64) * n.div_ceil(64) < 16;
                let tile = if small { 32 } else { 64 };
                let workgroups = [n.div_ceil(tile), m.div_ceil(tile), groups];
                assert!(workgroups.iter().all(|&v| v <= 65535));
                self.plan.dispatches.push(Dispatch {
                    shader,
                    workgroups,
                    input_buffers: vec![a, b],
                    output_buffer: out_buf,
                    params: vec![m, n, k, groups],
                    kernel: if small {
                        Kernel::SmallTile
                    } else {
                        Kernel::Default
                    },
                    ..Default::default()
                });
            }

            Op::Add => {
                self.emit_pointwise(pointwise(2, [Pw::Add(0, 1)]), node, out_buf);
            }
            Op::Mul => {
                self.emit_pointwise(pointwise(2, [Pw::Mul(0, 1)]), node, out_buf);
            }
            Op::Greater => {
                self.emit_pointwise(pointwise(2, [Pw::Greater(0, 1)]), node, out_buf);
            }

            Op::BiasAdd => self.emit_row_broadcast(crate::schedule::Pw::Add(0, 1), node, out_buf),

            Op::BiasMul => self.emit_row_broadcast(crate::schedule::Pw::Mul(0, 1), node, out_buf),

            Op::Relu => {
                self.emit_pointwise(pointwise(1, [Pw::Relu(0)]), node, out_buf);
            }
            Op::Sigmoid => {
                self.emit_pointwise(pointwise(1, [Pw::Sigmoid(0)]), node, out_buf);
            }
            Op::Tanh => {
                self.emit_pointwise(pointwise(1, [Pw::Tanh(0)]), node, out_buf);
            }
            Op::Neg => {
                self.emit_pointwise(pointwise(1, [Pw::Neg(0)]), node, out_buf);
            }
            Op::Abs => {
                self.emit_pointwise(pointwise(1, [Pw::Abs(0)]), node, out_buf);
            }
            Op::Log => {
                self.emit_pointwise(pointwise(1, [Pw::Log(0)]), node, out_buf);
            }
            Op::Recip => {
                self.emit_pointwise(pointwise(1, [Pw::Recip(0)]), node, out_buf);
            }
            Op::Exp => {
                self.emit_generated_unary(Pw::Exp(0), node, out_buf);
            }
            Op::Erf => {
                self.emit_generated_unary(Pw::Erf(0), node, out_buf);
            }
            Op::Sin => {
                self.emit_generated_unary(Pw::Sin(0), node, out_buf);
            }
            Op::Cos => {
                self.emit_generated_unary(Pw::Cos(0), node, out_buf);
            }
            Op::ToF32 => {
                self.emit_generated_unary(Pw::U32ToF32(0), node, out_buf);
            }
            Op::ToU32 => {
                self.emit_generated_unary(Pw::F32ToU32(0), node, out_buf);
            }
            Op::Sqrt => {
                self.emit_generated_unary(Pw::Sqrt(0), node, out_buf);
            }
            Op::Rsqrt => {
                self.emit_generated_unary(Pw::Rsqrt(0), node, out_buf);
            }
            Op::Offset { value } => {
                let dag = PointwiseDAG {
                    n_inputs: 1,
                    ops: vec![Pw::LoadInput(0), Pw::const_f32(value), Pw::Add(0, 1)],
                    output: 2,
                };
                self.emit_pointwise(dag, node, out_buf);
            }
            Op::Softplus { beta } => {
                let input = self.get_buffer(node.inputs[0]);
                let len = node.ty.num_elements() as u32;
                let pointwise = softplus::forward(beta);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    params: vec![len, 0, 0, 0],
                    kernel: Kernel::Pointwise(pointwise),
                    ..Default::default()
                });
            }
            Op::Clamp { min, max } => {
                let input = self.get_buffer(node.inputs[0]);
                let len = node.ty.num_elements() as u32;
                // Use native min/max rather than a ReLU identity. The latter
                // loses every in-range low-magnitude value to cancellation
                // when the bounds are large (for example ±1e10).
                let pointwise = PointwiseDAG {
                    n_inputs: 1,
                    ops: vec![
                        Pw::LoadInput(0),
                        Pw::const_f32(min),
                        Pw::const_f32(max),
                        Pw::Max(0, 1),
                        Pw::Min(3, 2),
                    ],
                    output: 4,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    params: vec![len, 0, 0, 0],
                    kernel: Kernel::Pointwise(pointwise),
                    ..Default::default()
                });
            }
            Op::Scale { factor } => {
                let input = self.get_buffer(node.inputs[0]);
                let len = node.ty.num_elements() as u32;
                let pointwise = PointwiseDAG {
                    n_inputs: 1,
                    ops: vec![Pw::LoadInput(0), Pw::const_f32(factor), Pw::Mul(0, 1)],
                    output: 2,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    params: vec![len, 0, 0, 0],
                    kernel: Kernel::Pointwise(pointwise),
                    ..Default::default()
                });
            }
            Op::SoftplusGrad { beta } => {
                let grad_output = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let len = node.ty.num_elements() as u32;
                let pointwise = softplus::backward(beta);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![grad_output, input],
                    output_buffer: out_buf,
                    params: vec![len, 0, 0, 0],
                    kernel: Kernel::Pointwise(pointwise),
                    ..Default::default()
                });
            }

            Op::SumAll => {
                let input = self.get_buffer(node.inputs[0]);
                let len = self.graph.node(node.inputs[0]).ty.num_elements() as u32;
                self.emit_reduce_all(ShaderEntry::SumAll, input, out_buf, len);
            }

            Op::MeanAll => {
                let input = self.get_buffer(node.inputs[0]);
                let len = self.graph.node(node.inputs[0]).ty.num_elements() as u32;
                self.emit_reduce_all(ShaderEntry::MeanAll, input, out_buf, len);
            }

            Op::SumRows => {
                // [M, N] → [N]. Tall narrow shapes are sliced across extra
                // workgroups; short and wide shapes stay one reduction.
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let m = in_shape[0] as u32;
                let n = in_shape[1] as u32;
                self.push_sum_rows(m, n, input, out_buf);
            }

            Op::ExclusiveCumsum { reverse } => {
                // One invocation handles one row. This is deliberately
                // linear in N; the dense-matmul spelling is quadratic.
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let m = in_shape[0] as u32;
                let n = in_shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GlobalAvgPoolGrad,
                    workgroups: [m.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![m, n, 3, u32::from(reverse)],

                    ..Default::default()
                });
            }

            Op::ShiftInner { offset } => {
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let m = in_shape[0] as u32;
                let n = in_shape[1] as u32;
                let len = m
                    .checked_mul(n)
                    .expect("shift_inner element count exceeds u32");
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GlobalAvgPoolGrad,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, n, 2, offset as u32],

                    ..Default::default()
                });
            }

            Op::SumInner => {
                // [M, N] → [M, 1]: per-row reduction over the inner axis.
                // Pack narrow rows into one workgroup so SH-width reductions
                // do not launch hundreds of idle lanes per output scalar.
                // Wide reductions keep the existing producer-fusion path.
                // A one-lane packed path retains scalar column-order
                // summation while still allowing pointwise and gather
                // producers to fold into the reduction prologue.
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let m = in_shape[0] as u32;
                let n = in_shape[1] as u32;
                self.emit_sum_inner(input, out_buf, m, n);
            }

            Op::MaxInner => {
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let (m, n) = (in_shape[0] as u32, in_shape[1] as u32);
                self.emit_packed_inner_reduction(
                    crate::schedule::ReduceOp::Max,
                    input,
                    out_buf,
                    m,
                    n,
                );
            }

            Op::ArgMaxInner => {
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let (rows, cols) = (in_shape[0] as u32, in_shape[1] as u32);
                if cols > ARGMAX_CHUNK && rows * cols.div_ceil(ARGMAX_CHUNK) <= 65535 {
                    self.emit_argmax_split(input, out_buf, rows, cols);
                } else {
                    // A narrow row takes a power-of-two lane group of its own.
                    let rows_per_workgroup = if cols <= 32 {
                        256 / cols.next_power_of_two()
                    } else {
                        1
                    };
                    self.emit_inner_reduction(
                        crate::schedule::ReduceOp::ArgMax,
                        input,
                        out_buf,
                        rows,
                        cols,
                        rows_per_workgroup,
                    );
                }
            }

            Op::BroadcastInner { inner } => {
                let input = self.get_buffer(node.inputs[0]);
                let rows = node.ty.shape[0] as u32;
                self.emit_broadcast_inner(input, out_buf, rows, inner);
            }

            Op::NormalizeInnerSum { inner, floor } => {
                let input = self.get_buffer(node.inputs[0]);
                let rows = u32::try_from(node.ty.shape[0])
                    .expect("normalize_inner_sum row count exceeds u32");
                let floor = Pw::const_f32(floor);
                let kernel = ReductionKernel {
                    op: crate::schedule::ReduceOp::Sum,
                    prologue: PointwiseDAG {
                        n_inputs: 1,
                        ops: vec![Pw::LoadInput(0)],
                        output: 0,
                    },
                    extra_prologues: vec![],
                    epilogue: Some(ReductionEpilogue {
                        dag: PointwiseDAG {
                            n_inputs: 2,
                            ops: vec![
                                Pw::LoadInput(0),
                                Pw::LoadInput(1),
                                floor,
                                Pw::Sub(1, 2),
                                Pw::Relu(3),
                                Pw::Add(4, 2),
                                Pw::Recip(5),
                                Pw::Mul(0, 6),
                            ],
                            output: 7,
                        },
                        n_per_col_inputs: 0,
                    }),
                    n_per_elem: 1,
                    n_per_row: 0,
                    workgroup_size: 256,
                    rows_per_workgroup: 256,
                    gather_elem: vec![],
                    input_row_repeats: vec![],
                    preserve_tree_order: false,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [rows.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, inner, 1.0_f32.to_bits(), 0],

                    kernel: Kernel::Reduction(kernel),
                    ..Default::default()
                });
            }

            Op::NormalizeInnerSumGrad { inner, floor } => {
                let grad_output = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let rows = u32::try_from(node.ty.shape[0])
                    .expect("normalize_inner_sum gradient row count exceeds u32");
                let sum = self.alloc_buffer(rows as usize * std::mem::size_of::<f32>());
                self.emit_sum_inner_with_rows_per_workgroup(input, sum, rows, inner, 256);
                let floor = Pw::const_f32(floor);
                let kernel = ReductionKernel {
                    op: crate::schedule::ReduceOp::Sum,
                    prologue: PointwiseDAG {
                        n_inputs: 3,
                        ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Mul(0, 1)],
                        output: 2,
                    },
                    extra_prologues: vec![],
                    epilogue: Some(ReductionEpilogue {
                        dag: PointwiseDAG {
                            n_inputs: 4,
                            ops: vec![
                                Pw::LoadInput(0),
                                Pw::LoadInput(1),
                                Pw::LoadInput(2),
                                Pw::LoadInput(3),
                                floor,
                                Pw::Sub(2, 4),
                                Pw::Relu(5),
                                Pw::Add(6, 4),
                                Pw::Recip(7),
                                Pw::Mul(8, 8),
                                Pw::Neg(9),
                                Pw::Mul(3, 10),
                                Pw::Greater(2, 4),
                                Pw::Mul(11, 12),
                                Pw::Mul(0, 8),
                                Pw::Add(14, 13),
                            ],
                            output: 15,
                        },
                        n_per_col_inputs: 0,
                    }),
                    n_per_elem: 2,
                    n_per_row: 1,
                    workgroup_size: 256,
                    rows_per_workgroup: 256,
                    gather_elem: vec![],
                    input_row_repeats: vec![],
                    preserve_tree_order: false,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [rows.div_ceil(256), 1, 1],
                    input_buffers: vec![grad_output, input, sum],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, inner, 1.0_f32.to_bits(), 0],

                    kernel: Kernel::Reduction(kernel),
                    ..Default::default()
                });
            }

            Op::PairwiseSquaredDistance { pairs } => {
                let left = self.get_buffer(node.inputs[0]);
                let right = self.get_buffer(node.inputs[1]);
                let inner = u32::try_from(self.graph.node(node.inputs[0]).ty.shape[1])
                    .expect("pairwise distance width exceeds u32");
                let total = u32::try_from(node.ty.num_elements())
                    .expect("pairwise distance output element count exceeds u32");
                let kernel = ReductionKernel {
                    op: crate::schedule::ReduceOp::Sum,
                    prologue: PointwiseDAG {
                        n_inputs: 2,
                        ops: vec![
                            Pw::LoadInput(0),
                            Pw::LoadInput(1),
                            Pw::Sub(0, 1),
                            Pw::Mul(2, 2),
                        ],
                        output: 3,
                    },
                    extra_prologues: vec![],
                    epilogue: None,
                    n_per_elem: 2,
                    n_per_row: 0,
                    workgroup_size: 256,
                    rows_per_workgroup: 256,
                    gather_elem: vec![],
                    input_row_repeats: vec![pairs, 1],
                    preserve_tree_order: false,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![left, right],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![total, inner, 1.0_f32.to_bits(), 0],

                    kernel: Kernel::Reduction(kernel),
                    ..Default::default()
                });
            }

            Op::PairwiseGrad { kind, inner, pairs } => {
                let grad_output = self.get_buffer(node.inputs[0]);
                let first = self.get_buffer(node.inputs[1]);
                let second = self.get_buffer(node.inputs[2]);
                let total = u32::try_from(node.ty.num_elements())
                    .expect("pairwise gradient element count exceeds u32");
                let mode = match kind {
                    PairwiseGradKind::DistanceLeft => 0,
                    PairwiseGradKind::DistanceRight => 1,
                    PairwiseGradKind::RejectionDirections => 2,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::PairwiseGrad,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![grad_output, first, second],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![total, inner, pairs, mode],

                    ..Default::default()
                });
            }

            Op::PairwiseVectorRejection { pairs } => {
                let vectors = self.get_buffer(node.inputs[0]);
                let directions = self.get_buffer(node.inputs[1]);
                let inner = u32::try_from(self.graph.node(node.inputs[1]).ty.shape[1])
                    .expect("pairwise vector width exceeds u32");
                let vector_rows =
                    u32::try_from(node.ty.shape[0]).expect("pairwise vector row count exceeds u32");
                let kernel = ReductionKernel {
                    op: crate::schedule::ReduceOp::Sum,
                    prologue: PointwiseDAG {
                        n_inputs: 2,
                        ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Mul(0, 1)],
                        output: 2,
                    },
                    extra_prologues: vec![],
                    epilogue: Some(ReductionEpilogue {
                        dag: PointwiseDAG {
                            n_inputs: 3,
                            ops: vec![
                                Pw::LoadInput(0),
                                Pw::LoadInput(1),
                                Pw::LoadInput(2),
                                Pw::Mul(1, 2),
                                Pw::Sub(0, 3),
                            ],
                            output: 4,
                        },
                        n_per_col_inputs: 0,
                    }),
                    n_per_elem: 2,
                    n_per_row: 0,
                    workgroup_size: 256,
                    rows_per_workgroup: 256,
                    gather_elem: vec![],
                    input_row_repeats: vec![1, pairs],
                    preserve_tree_order: false,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [vector_rows.div_ceil(256), 1, 1],
                    input_buffers: vec![vectors, directions],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![vector_rows, inner, 1.0_f32.to_bits(), 0],

                    kernel: Kernel::Reduction(kernel),
                    ..Default::default()
                });
            }

            Op::Softmax => {
                let input = self.get_buffer(node.inputs[0]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let batch = shape[0] as u32;
                let features = shape[1] as u32;
                self.emit_softmax_schedule(input, out_buf, batch, features, false);
            }

            Op::LogSoftmax => {
                // x - max - log(sum(exp(x - max))) directly: exact for very
                // negative outputs, where log(softmax(x)) loses them.
                let input = self.get_buffer(node.inputs[0]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let batch = shape[0] as u32;
                let features = shape[1] as u32;
                self.emit_softmax_schedule(input, out_buf, batch, features, true);
            }

            Op::CrossEntropyLoss => {
                let logits = self.get_buffer(node.inputs[0]);
                let labels = self.get_buffer(node.inputs[1]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let batch = shape[0] as u32;
                let features = shape[1] as u32;
                // Training autodiff emits CrossEntropyLogitsGrad on the same
                // (logits, labels). Reuse that pre-allocated buffer so the
                // forward kernel's fused grad is the backward value — no
                // second softmax / ones-row matmul. Inference leaves
                // write_grad=0 and binds the loss buffer as a dummy.
                let grad_buf = self.ce_logits_grad_buffer(node.inputs[0], node.inputs[1]);
                let write_grad = u32::from(grad_buf.is_some());
                // One workgroup per batch item (256 threads each), each
                // writing its row's share of the loss. The node's value is
                // their sum, so reduce the rows unless there is only one.
                let partials = if batch > 1 {
                    self.alloc_buffer(batch as usize * 4)
                } else {
                    out_buf
                };
                let grad_buf = grad_buf.unwrap_or(partials);
                self.plan.dispatches.push(Dispatch {
                    shader: if self.graph.node(node.inputs[1]).ty.dtype == DType::U32 {
                        ShaderEntry::CrossEntropyLossIndices
                    } else {
                        ShaderEntry::CrossEntropyLoss
                    },
                    workgroups: [batch, 1, 1],
                    input_buffers: vec![logits, labels],
                    output_buffer: grad_buf,
                    extra_outputs: vec![partials],
                    params: vec![batch, features, write_grad, 0],

                    ..Default::default()
                });
                if batch > 1 {
                    self.emit_reduce_all(ShaderEntry::SumAll, partials, out_buf, batch);
                }
            }

            Op::BceLoss => {
                let pred = self.get_buffer(node.inputs[0]);
                let labels = self.get_buffer(node.inputs[1]);
                let len = self.graph.node(node.inputs[0]).ty.num_elements() as u32;
                let num_wgs = len.div_ceil(256);
                // Each workgroup writes its share of the mean; the node's
                // value is their sum.
                let partials = if num_wgs > 1 {
                    self.alloc_buffer(num_wgs as usize * 4)
                } else {
                    out_buf
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::BceLoss,
                    workgroups: [num_wgs, 1, 1],
                    input_buffers: vec![pred, labels],
                    output_buffer: partials,
                    extra_outputs: vec![],
                    params: vec![len, 0, 0, 0],

                    ..Default::default()
                });
                if num_wgs > 1 {
                    self.emit_reduce_all(ShaderEntry::SumAll, partials, out_buf, num_wgs);
                }
            }

            Op::Transpose => {
                let input = self.get_buffer(node.inputs[0]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let rank = shape.len();
                let m = shape[rank - 2] as u32;
                let n = shape[rank - 1] as u32;
                let batch = shape[..rank - 2].iter().product::<usize>() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Transpose,
                    workgroups: [n.div_ceil(16), m.div_ceil(16), batch],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![m, n, 0, 0],

                    ..Default::default()
                });
            }

            Op::Permute { ref perm } => {
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                // Row-major input strides, then those of each output axis,
                // padded to rank 4 with leading unit axes.
                let mut strides = vec![1usize; in_shape.len()];
                for d in (0..in_shape.len().saturating_sub(1)).rev() {
                    strides[d] = strides[d + 1] * in_shape[d + 1];
                }
                let pad = 4 - perm.len();
                let mut dims = [1u32; 4];
                let mut out_strides = [0u32; 4];
                for (d, &axis) in perm.iter().enumerate() {
                    dims[pad + d] = u32::try_from(in_shape[axis]).expect("permute dim exceeds u32");
                    out_strides[pad + d] =
                        u32::try_from(strides[axis]).expect("permute stride exceeds u32");
                }
                self.emit_strided_copy(input, out_buf, dims, out_strides);
            }

            Op::BroadcastTo => {
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                // Repeated axes read with stride zero.
                let pad = 4 - in_shape.len();
                let mut dims = [1u32; 4];
                let mut strides = [0u32; 4];
                let mut stride = 1usize;
                for d in (0..in_shape.len()).rev() {
                    dims[pad + d] =
                        u32::try_from(node.ty.shape[d]).expect("broadcast dim exceeds u32");
                    if in_shape[d] != 1 {
                        strides[pad + d] =
                            u32::try_from(stride).expect("broadcast stride exceeds u32");
                    }
                    stride *= in_shape[d];
                }
                self.emit_strided_copy(input, out_buf, dims, strides);
            }

            Op::Silu => {
                self.emit_pointwise(pointwise(1, [Pw::Silu(0)]), node, out_buf);
            }

            Op::SwiGLU => {
                self.emit_pointwise(pointwise(2, [Pw::Silu(0), Pw::Mul(2, 1)]), node, out_buf);
            }

            Op::GeGLU => {
                // geglu(gate, up) = gelu(gate) · up
                let mut ops = gelu_ops(0, 2).to_vec();
                ops.push(Pw::Mul(10, 1));
                self.emit_pointwise(pointwise(2, ops), node, out_buf);
            }

            Op::SwiGLUConcat => {
                // input[M, 2*N] → output[M, N]
                let input = self.get_buffer(node.inputs[0]);
                let out_len = node.ty.num_elements() as u32;
                let half_n = node.ty.shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::SwiGLUConcat,
                    workgroups: [out_len.div_ceil(256), 1, 1],
                    input_buffers: vec![input, input], // src_b unused in forward
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![out_len, half_n, 0, 0],

                    ..Default::default()
                });
            }

            Op::GeGLUConcat => {
                let input = self.get_buffer(node.inputs[0]);
                let out_len = node.ty.num_elements() as u32;
                let half_n = node.ty.shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GeGLUConcat,
                    workgroups: [out_len.div_ceil(256), 1, 1],
                    input_buffers: vec![input, input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![out_len, half_n, 0, 0],

                    ..Default::default()
                });
            }

            Op::SwiGLUConcatGrad => {
                // (grad_out[M,N], input[M,2*N]) → grad_input[M,2*N]
                let grad_out = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let grad_out_len = self.graph.node(node.inputs[0]).ty.num_elements() as u32;
                let half_n = self.graph.node(node.inputs[0]).ty.shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::SwiGLUConcatGrad,
                    workgroups: [grad_out_len.div_ceil(256), 1, 1],
                    input_buffers: vec![input, grad_out],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![grad_out_len, half_n, 0, 0],

                    ..Default::default()
                });
            }

            Op::GeGLUConcatGrad => {
                let grad_out = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let grad_out_len = self.graph.node(node.inputs[0]).ty.num_elements() as u32;
                let half_n = self.graph.node(node.inputs[0]).ty.shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GeGLUConcatGrad,
                    workgroups: [grad_out_len.div_ceil(256), 1, 1],
                    input_buffers: vec![input, grad_out],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![grad_out_len, half_n, 0, 0],

                    ..Default::default()
                });
            }

            Op::RmsNorm { eps } => {
                let x = self.get_buffer(node.inputs[0]);
                let w = self.get_buffer(node.inputs[1]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let rows = shape[0] as u32;
                let cols = shape[1] as u32;
                self.emit_rmsnorm_schedule(x, w, out_buf, rows, cols, eps);
            }

            Op::Embedding => {
                let indices = self.get_buffer(node.inputs[0]);
                let table = self.get_buffer(node.inputs[1]);
                let idx_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let tbl_node = self.graph.node(node.inputs[1]);
                let tbl_shape = &tbl_node.ty.shape;
                let seq = idx_shape[0] as u32;
                // The table's storage format picks the gather variant, so an
                // f16 table cannot silently be read by the f32 kernel. A Q8 or
                // Q6_K table is [hidden, vocab], the orientation of a matmul
                // weight.
                let wf = WeightFormat::from_dtype(tbl_node.ty.dtype);
                let (rows, hidden) = if matches!(wf, WeightFormat::Q8 | WeightFormat::Q6K) {
                    (tbl_shape[1] as u32, tbl_shape[0] as u32)
                } else {
                    (tbl_shape[0] as u32, tbl_shape[1] as u32)
                };
                let workgroups = seq
                    .checked_mul(hidden)
                    .expect("embedding output exceeds u32 indexing")
                    .div_ceil(256);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Embedding,
                    workgroups: [workgroups, 1, 1],
                    input_buffers: vec![indices, table],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![seq, hidden, rows, 0],

                    weight_format: wf,
                    ..Default::default()
                });
            }

            Op::ToF16 => {
                // Pack two f16 elements per word without native f16 arithmetic.
                let src = self.get_buffer(node.inputs[0]);
                let len = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::ToF16,
                    workgroups: [len.div_ceil(512), 1, 1],
                    input_buffers: vec![src],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, 0, 0, 0],

                    ..Default::default()
                });
            }

            Op::ToBF16 | Op::FromBF16 => {
                let src = self.get_buffer(node.inputs[0]);
                let len =
                    u32::try_from(node.ty.num_elements()).expect("conversion length exceeds u32");
                self.plan.dispatches.push(Dispatch {
                    shader: if matches!(node.op, Op::ToBF16) {
                        ShaderEntry::ToBF16
                    } else {
                        ShaderEntry::FromBF16
                    },
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![src],
                    output_buffer: out_buf,
                    params: vec![len, 0, 0, 0],
                    ..Default::default()
                });
            }

            Op::ScatterAdd { vocab_size } => {
                let indices = self.get_buffer(node.inputs[0]);
                let src = self.get_buffer(node.inputs[1]);
                let src_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let seq_len = src_shape[0] as u32;
                let embed_dim = src_shape[1] as u32;
                let total = vocab_size as u32 * embed_dim;
                let params = vec![total, seq_len, embed_dim, 0];
                if u64::from(vocab_size as u32) * u64::from(seq_len) > 1_000_000 {
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::Generated,
                        workgroups: [total.div_ceil(256), 1, 1],
                        input_buffers: vec![src],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: vec![total, 0, 0, 0],
                        kernel: Kernel::Pointwise(PointwiseDAG {
                            n_inputs: 1,
                            ops: vec![Pw::const_f32(0.0)],
                            output: 0,
                        }),

                        ..Default::default()
                    });
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::ScatterAddAtomic,
                        workgroups: [(seq_len * embed_dim).div_ceil(256), 1, 1],
                        // The output is also an input so scheduling inserts a
                        // global barrier after the zeroing dispatch.
                        input_buffers: vec![indices, src, out_buf],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params,

                        ..Default::default()
                    });
                } else {
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::ScatterAdd,
                        workgroups: [total.div_ceil(256), 1, 1],
                        input_buffers: vec![indices, src],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params,

                        ..Default::default()
                    });
                }
            }

            Op::RoPE {
                theta,
                pos_offset,
                head_dim,
                ..
            } => {
                let input = self.get_buffer(node.inputs[0]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let seq = shape[0] as u32;
                let dim = shape[1] as u32;
                let params = RoPEParams {
                    pos_offset,
                    ..RoPEParams::new(seq, dim, theta, head_dim)
                };
                if node.inputs.len() == 3 {
                    // Dynamic offset with per-pair divisors.
                    let offset_buf = self.get_buffer(node.inputs[1]);
                    let factors = self.get_buffer(node.inputs[2]);
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::RoPEDynamicFactors,
                        workgroups: linear_grid((seq * dim / 2).div_ceil(256)),
                        input_buffers: vec![input, offset_buf, factors],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: params.to_words(),

                        ..Default::default()
                    });
                } else if node.inputs.len() == 2 {
                    // Dynamic offset: read pos_offset from input buffer
                    let offset_buf = self.get_buffer(node.inputs[1]);
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::RoPEDynamic,
                        workgroups: linear_grid((seq * dim / 2).div_ceil(256)),
                        input_buffers: vec![input, offset_buf],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: params.to_words(),

                        ..Default::default()
                    });
                } else {
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::RoPE,
                        workgroups: linear_grid((seq * dim / 2).div_ceil(256)),
                        input_buffers: vec![input],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: params.to_words(),

                        ..Default::default()
                    });
                }
            }

            Op::RoPEPositions { theta, head_dim } => {
                let input = self.get_buffer(node.inputs[0]);
                let positions = self.get_buffer(node.inputs[1]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let seq = shape[0] as u32;
                let dim = shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::RoPEPositions,
                    workgroups: linear_grid((seq * dim / 2).div_ceil(256)),
                    input_buffers: vec![input, positions],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: RoPEParams::new(seq, dim, theta, head_dim).to_words(),

                    ..Default::default()
                });
            }

            Op::AxialRoPE {
                theta,
                head_dim,
                axes_dim,
            } => {
                let input = self.get_buffer(node.inputs[0]);
                let positions = self.get_buffer(node.inputs[1]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let seq = shape[0] as u32;
                let dim = shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::AxialRoPE,
                    workgroups: linear_grid((seq * dim / 2).div_ceil(256)),
                    input_buffers: vec![input, positions],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: RoPEParams {
                        axes_dim,
                        ..RoPEParams::new(seq, dim, theta, head_dim)
                    }
                    .to_words(),
                    ..Default::default()
                });
            }

            Op::CausalAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            }
            | Op::CausalAttentionRoPE {
                num_heads,
                num_kv_heads,
                head_dim,
                ..
            } => {
                // Route through the unified attention shader. Every row is
                // causal, so the key length grows through the whole sequence.
                let mut q = self.get_buffer(node.inputs[0]);
                let mut k = self.get_buffer(node.inputs[1]);
                let v = self.get_buffer(node.inputs[2]);
                let seq = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                if let Op::CausalAttentionRoPE { rope_theta, .. } = node.op {
                    // The attention kernels have no rotation of their own:
                    // rotate Q and K into scratch first, as the backward
                    // (which differentiates explicit RoPE nodes) assumes.
                    for (operand, input) in [(&mut q, node.inputs[0]), (&mut k, node.inputs[1])] {
                        let ty = &self.graph.node(input).ty;
                        let dim = ty.shape[1] as u32;
                        let rotated = self.alloc_buffer(ty.size_bytes());
                        self.plan.dispatches.push(Dispatch {
                            shader: ShaderEntry::RoPE,
                            workgroups: linear_grid((seq * dim / 2).div_ceil(256)),
                            input_buffers: vec![*operand],
                            output_buffer: rotated,
                            extra_outputs: vec![],
                            params: RoPEParams::new(seq, dim, rope_theta, head_dim).to_words(),
                            ..Default::default()
                        });
                        *operand = rotated;
                    }
                }
                let lse_buf = self.find_lse_buffer(node.id);
                let (shader, workgroups) = self.attention_dispatch(
                    seq,
                    head_dim,
                    num_heads,
                    node.full_precision(),
                    node.attention_impl,
                );
                self.plan.dispatches.push(Dispatch {
                    shader,
                    workgroups,
                    input_buffers: vec![q, k, v],
                    output_buffer: out_buf,
                    extra_outputs: vec![lse_buf],
                    params: AttentionParams {
                        q_seq: seq,
                        kv_seq: seq,
                        packed_heads: (num_heads << 16) | num_kv_heads,
                        head_dim,
                        window_size: 0,
                        causal_rows: seq,
                        _pad1: 0,
                        _pad2: 0,
                    }
                    .to_words(),

                    ..Default::default()
                });
            }

            Op::SlidingWindowAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                window_size,
            } => {
                // Route through unified attention shader. Every row is causal,
                // and window_size limits how many preceding keys remain visible.
                let q = self.get_buffer(node.inputs[0]);
                let k = self.get_buffer(node.inputs[1]);
                let v = self.get_buffer(node.inputs[2]);
                let seq = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                let lse_buf = self.find_lse_buffer(node.id);
                let (shader, workgroups) = self.attention_dispatch(
                    seq,
                    head_dim,
                    num_heads,
                    node.full_precision(),
                    node.attention_impl,
                );
                self.plan.dispatches.push(Dispatch {
                    shader,
                    workgroups,
                    input_buffers: vec![q, k, v],
                    output_buffer: out_buf,
                    extra_outputs: vec![lse_buf],
                    params: AttentionParams {
                        q_seq: seq,
                        kv_seq: seq,
                        packed_heads: (num_heads << 16) | num_kv_heads,
                        head_dim,
                        window_size,
                        causal_rows: seq,
                        _pad1: 0,
                        _pad2: 0,
                    }
                    .to_words(),

                    ..Default::default()
                });
            }

            Op::RoPEGrad {
                theta,
                pos_offset,
                head_dim,
            } => {
                let grad_out = self.get_buffer(node.inputs[0]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let seq = shape[0] as u32;
                let dim = shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::RoPEGrad,
                    workgroups: linear_grid((seq * dim / 2).div_ceil(256)),
                    input_buffers: vec![grad_out],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: RoPEParams {
                        pos_offset,
                        ..RoPEParams::new(seq, dim, theta, head_dim)
                    }
                    .to_words(),

                    ..Default::default()
                });
            }

            Op::GroupNorm {
                num_groups,
                eps,
                channels,
                spatial,
            } => {
                let x = self.get_buffer(node.inputs[0]);
                let weight = self.get_buffer(node.inputs[1]);
                let bias = self.get_buffer(node.inputs[2]);
                let total = node.ty.shape[0] as u32;
                let batch = total / (channels * spatial);
                // Two passes so the parallelism scales with the image: one
                // workgroup per slice of a group, rather than one per group.
                let chunks = group_norm_chunks(batch, channels, spatial, num_groups);
                if chunks == 1 {
                    // On small tensors the original kernel is already busy
                    // enough. Keep its single dispatch instead of paying for
                    // an intermediate buffer, another full tensor pass, and a
                    // global barrier merely to split the group once.
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::GroupNorm,
                        workgroups: [batch * num_groups, 1, 1],
                        input_buffers: vec![x, weight, bias],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: vec![batch, channels, spatial, num_groups, eps.to_bits(), 0, 0, 0],

                        ..Default::default()
                    });
                } else {
                    let slices = batch * num_groups * chunks;
                    let partials = self.alloc_buffer(slices as usize * 2 * 4);
                    let params = vec![
                        batch,
                        channels,
                        spatial,
                        num_groups,
                        eps.to_bits(),
                        chunks,
                        0,
                        0,
                    ];
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::GroupNormStats,
                        workgroups: [slices, 1, 1],
                        input_buffers: vec![x],
                        output_buffer: partials,
                        extra_outputs: vec![],
                        params: params.clone(),
                        ..Default::default()
                    });
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::GroupNormApply,
                        workgroups: [slices, 1, 1],
                        input_buffers: vec![x, partials, weight, bias],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params,

                        ..Default::default()
                    });
                }
            }

            Op::GroupNormSilu {
                num_groups,
                eps,
                channels,
                spatial,
            } => {
                let x = self.get_buffer(node.inputs[0]);
                let weight = self.get_buffer(node.inputs[1]);
                let bias = self.get_buffer(node.inputs[2]);
                let total = node.ty.shape[0] as u32;
                let batch = total / (channels * spatial);
                // Two passes so the parallelism scales with the image: one
                // workgroup per slice of a group, rather than one per group.
                let chunks = group_norm_chunks(batch, channels, spatial, num_groups);
                if chunks == 1 {
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::GroupNormSilu,
                        workgroups: [batch * num_groups, 1, 1],
                        input_buffers: vec![x, weight, bias],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: vec![batch, channels, spatial, num_groups, eps.to_bits(), 0, 0, 0],

                        ..Default::default()
                    });
                } else {
                    let slices = batch * num_groups * chunks;
                    let partials = self.alloc_buffer(slices as usize * 2 * 4);
                    let params = vec![
                        batch,
                        channels,
                        spatial,
                        num_groups,
                        eps.to_bits(),
                        chunks,
                        1,
                        0,
                    ];
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::GroupNormStats,
                        workgroups: [slices, 1, 1],
                        input_buffers: vec![x],
                        output_buffer: partials,
                        extra_outputs: vec![],
                        params: params.clone(),
                        ..Default::default()
                    });
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::GroupNormApply,
                        workgroups: [slices, 1, 1],
                        input_buffers: vec![x, partials, weight, bias],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params,

                        ..Default::default()
                    });
                }
            }

            Op::GroupNormGradInput {
                num_groups,
                eps,
                channels,
                spatial,
            } => {
                let grad_out = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let weight = self.get_buffer(node.inputs[2]);
                let total = node.ty.shape[0] as u32;
                let batch = total / (channels * spatial);
                let stats = self.group_norm_grad_stats(
                    node.inputs[1],
                    [batch, channels, spatial, num_groups],
                    eps,
                );
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GroupNormGradInput,
                    workgroups: [batch * num_groups, 1, 1],
                    input_buffers: vec![grad_out, input, weight, stats],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![batch, channels, spatial, num_groups, eps.to_bits(), 0, 0, 0],

                    ..Default::default()
                });
            }

            Op::GroupNormGradWeightBias {
                num_groups,
                eps,
                channels,
                spatial,
            } => {
                let grad_out = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let go_total = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                let batch = go_total / (channels * spatial);
                let stats = self.group_norm_grad_stats(
                    node.inputs[1],
                    [batch, channels, spatial, num_groups],
                    eps,
                );
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GroupNormGradWeightBias,
                    workgroups: [channels, 1, 1],
                    input_buffers: vec![grad_out, input, stats],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![batch, channels, spatial, num_groups, eps.to_bits(), 0, 0, 0],

                    ..Default::default()
                });
            }

            Op::Concat {
                channels_a,
                channels_b,
                spatial,
            } => {
                let a = self.get_buffer(node.inputs[0]);
                let b = self.get_buffer(node.inputs[1]);
                let total = node.ty.shape[0] as u32;
                let batch = total / ((channels_a + channels_b) * spatial);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Concat,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![a, b],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![batch, channels_a, channels_b, spatial],

                    ..Default::default()
                });
            }

            Op::SplitA {
                channels_a,
                channels_b,
                spatial,
            } => {
                let x = self.get_buffer(node.inputs[0]);
                let total = node.ty.shape[0] as u32;
                let batch = total / (channels_a * spatial);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::SplitA,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![x],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![batch, channels_a, channels_b, spatial],

                    ..Default::default()
                });
            }

            Op::SplitB {
                channels_a,
                channels_b,
                spatial,
            } => {
                let x = self.get_buffer(node.inputs[0]);
                let total = node.ty.shape[0] as u32;
                let batch = total / (channels_b * spatial);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::SplitB,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![x],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![batch, channels_a, channels_b, spatial],

                    ..Default::default()
                });
            }

            Op::Upsample2x {
                channels,
                in_h,
                in_w,
            } => {
                let x = self.get_buffer(node.inputs[0]);
                let total = node.ty.shape[0] as u32;
                let batch = total / (channels * in_h * 2 * in_w * 2);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Upsample2x,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![x],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![batch, channels, in_h, in_w],

                    ..Default::default()
                });
            }

            Op::Upsample2xGrad {
                channels,
                in_h,
                in_w,
            } => {
                let grad = self.get_buffer(node.inputs[0]);
                let total = node.ty.shape[0] as u32;
                let batch = total / (channels * in_h * in_w);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Upsample2xGrad,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![grad],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![batch, channels, in_h, in_w],

                    ..Default::default()
                });
            }

            Op::Conv2d {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            } => {
                let input = self.get_buffer(node.inputs[0]);
                let kernel = self.get_buffer(node.inputs[1]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let out_h = (in_h + 2 * padding_h - kernel_h) / stride + 1;
                let out_w = (in_w + 2 * padding_w - kernel_w) / stride + 1;
                let batch = in_shape[0] as u32 / (in_channels * in_h * in_w);

                if self.graph.node(node.inputs[0]).ty.dtype == DType::BF16 {
                    assert_eq!(self.graph.node(node.inputs[1]).ty.dtype, DType::BF16);
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::Conv2dBF16 {
                            kernel_h,
                            kernel_w,
                            stride,
                            output_bf16: false,
                        },
                        workgroups: [
                            out_channels.div_ceil(32),
                            (out_h * out_w).div_ceil(32),
                            batch,
                        ],
                        input_buffers: vec![input, kernel],
                        output_buffer: out_buf,
                        params: vec![
                            batch,
                            in_channels,
                            in_h,
                            in_w,
                            out_channels,
                            kernel_h,
                            kernel_w,
                            stride,
                            padding_h,
                            out_h,
                            out_w,
                            padding_w,
                        ],
                        fusion_barrier: true,
                        requires_full_precision: node.requires_full_precision,
                        is_derivative: node.is_derivative,
                        ..Default::default()
                    });
                    return;
                }
                assert_eq!(self.graph.node(node.inputs[1]).ty.dtype, DType::F32);

                // No 1×1 MatMul shortcut: the previous one viewed NCHW
                // input as [batch*H*W, Ci] row-major, which is a transposed
                // (pixel-scrambling) read of the actual [Ci, H*W] layout —
                // and its output was [HW, Co] while every consumer expects
                // [Co, HW]. Matching transposed views in the backward
                // shortcuts made training self-consistent, so gradchecks
                // passed while the network fought a fixed scrambler on
                // every residual projection. The general GEMM path is
                // CPU-parity-verified (tests/inference_parity_large.rs)
                // and handles kernel 1×1 as a degenerate im2col.
                {
                    // Use implicit GEMM: output = weight @ im2col(input)^T
                    // M=Co, N=oH*oW, K=Ci*kH*kW, batched in z dimension.
                    let spatial = out_h * out_w;
                    let tile = conv::register_tile(
                        out_channels,
                        spatial,
                        batch,
                        self.coop_caps.f32_tile > 0,
                    );
                    self.plan.dispatches.push(Dispatch {
                        shader: conv::entry(conv::Kind::Forward, tile),
                        workgroups: [spatial.div_ceil(tile), out_channels.div_ceil(tile), batch],
                        input_buffers: vec![input, kernel],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: vec![
                            batch,
                            in_channels,
                            in_h,
                            in_w,
                            out_channels,
                            kernel_h,
                            kernel_w,
                            stride,
                            padding_h,
                            out_h,
                            out_w,
                            padding_w,
                        ],
                        kernel: conv::exact_kernel(),

                        ..Default::default()
                    });
                } // else (non-1x1 conv)
            }

            Op::MulPerChannel { channels, spatial } => {
                let src = self.get_buffer(node.inputs[0]);
                let gate = self.get_buffer(node.inputs[1]);
                let len = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::MulPerChannel,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![src, gate],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, spatial, channels, 0],

                    ..Default::default()
                });
            }

            Op::AddPerChannel { channels, spatial } => {
                let src = self.get_buffer(node.inputs[0]);
                let bias = self.get_buffer(node.inputs[1]);
                let len = node.ty.num_elements() as u32;
                // As a pointwise DAG the bias add fuses with the activation
                // after it, so a conv -> bias -> ReLU block writes one
                // activation instead of two.
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Generated,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![src, bias],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, 0, 0, 0],
                    kernel: Kernel::Pointwise(PointwiseDAG {
                        n_inputs: 2,
                        ops: vec![
                            Pw::LoadInput(0),
                            Pw::LoadBroadcast {
                                input: 1,
                                divisor: spatial,
                                modulus: channels,
                            },
                            Pw::Add(0, 1),
                        ],
                        output: 2,
                    }),
                    ..Default::default()
                });
            }

            Op::Conv2dDw {
                channels,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            } => {
                let input = self.get_buffer(node.inputs[0]);
                let kernel = self.get_buffer(node.inputs[1]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let out_h = (in_h + 2 * padding_h - kernel_h) / stride + 1;
                let out_w = (in_w + 2 * padding_w - kernel_w) / stride + 1;
                let batch = in_shape[0] as u32 / (channels * in_h * in_w);
                // The kernel stages one filter in a 49-entry shared array and
                // puts every (batch, channel) plane on the Z grid axis.
                assert!(
                    kernel_h * kernel_w <= 49,
                    "depthwise convolution supports kernels up to 7x7, got {kernel_h}x{kernel_w}"
                );
                assert!(
                    batch * channels <= 65535,
                    "depthwise convolution batch * channels ({}) exceeds the portable grid limit",
                    batch * channels
                );
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::Conv2dDw,
                    workgroups: [out_w.div_ceil(16), out_h.div_ceil(16), batch * channels],
                    input_buffers: vec![input, kernel],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![
                        batch, channels, in_h, in_w, kernel_h, kernel_w, stride, padding_h, out_h,
                        out_w, padding_w,
                    ],

                    ..Default::default()
                });
            }

            Op::WinogradConv2d {
                in_channels,
                in_h,
                in_w,
                out_channels,
                padding,
                adjoint,
            } => {
                let out_h = in_h + 2 * padding - 2; // 3x3 stride 1
                let out_w = in_w + 2 * padding - 2;
                let batch_size = node.ty.shape[0] as u32 / (out_channels * out_h * out_w);
                let tiles_h = out_h.div_ceil(2);
                let tiles_w = out_w.div_ceil(2);
                let total_tiles = batch_size * tiles_h * tiles_w;

                // Temp buffers
                let input_xform_size = (16 * in_channels * total_tiles * 4) as usize;
                let mm_out_size = (16 * out_channels * total_tiles * 4) as usize;
                let weight_xform =
                    self.alloc_buffer((16 * out_channels * in_channels * 4) as usize);
                let input_xform_buf = self.alloc_buffer(input_xform_size);
                let mm_out_buf = self.alloc_buffer(mm_out_size);

                let input = self.get_buffer(node.inputs[0]);
                let weight = self.get_buffer(node.inputs[1]);

                // Dispatch 0: transform the current weights, [Co·Ci·9] → [16, Co, Ci].
                // A parameter's transform holds until the parameter changes.
                let parameter_invariant =
                    matches!(self.graph.node(node.inputs[1]).op, Op::Parameter { .. });
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::WinogradWeightTransform,
                    parameter_invariant,
                    workgroups: [(out_channels * in_channels).div_ceil(256), 1, 1],
                    input_buffers: vec![weight],
                    output_buffer: weight_xform,
                    extra_outputs: vec![],
                    params: WinogradWeightParams {
                        out_channels,
                        in_channels,
                        adjoint: u32::from(adjoint),
                        _pad1: 0,
                        _pad2: 0,
                        _pad3: 0,
                        _pad4: 0,
                        _pad5: 0,
                    }
                    .to_words(),

                    ..Default::default()
                });

                // Dispatch 1: Input transform
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::WinogradInputTransform,
                    workgroups: [(total_tiles * in_channels).div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: input_xform_buf,
                    extra_outputs: vec![],
                    params: WinogradInputParams {
                        batch: batch_size,
                        in_channels,
                        in_h,
                        in_w,
                        padding,
                        tiles_h,
                        tiles_w,
                        total_tiles,
                    }
                    .to_words(),

                    ..Default::default()
                });

                // Dispatch 2: Batched matmul
                // weight_xform[16, Co, Ci] × input_xform[16, Ci, P] → mm_out[16, Co, P]
                // Small images use only a fraction of a 64-column tile. When
                // 64×64 tiles leave fewer than 64 workgroups over the 16
                // planes, 32×32 tiles give the device four times as many.
                let narrow = total_tiles <= 16;
                let small =
                    !narrow && total_tiles.div_ceil(64) * out_channels.div_ceil(64) * 16 < 64;
                let (tile_m, tile_n) = match (narrow, small) {
                    (true, _) => (32, 16),
                    (false, true) => (32, 32),
                    (false, false) => (64, 64),
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::WinogradBatchedMatMul,
                    workgroups: [
                        total_tiles.div_ceil(tile_n),
                        out_channels.div_ceil(tile_m),
                        16,
                    ],
                    input_buffers: vec![weight_xform, input_xform_buf],
                    output_buffer: mm_out_buf,
                    extra_outputs: vec![],
                    params: vec![out_channels, total_tiles, in_channels, 0],
                    kernel: if narrow || small {
                        Kernel::ScalarMatmul(crate::codegen::ScalarMatmulShape {
                            tile_size: tile_m,
                            tile_n,
                            k_stage: if narrow { 32 } else { 16 },
                            interleave_columns: false,
                            unroll_k: false,
                            vector_fragments: false,
                        })
                    } else {
                        Kernel::Default
                    },
                    ..Default::default()
                });

                // Dispatch 3: Output transform
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::WinogradOutputTransform { fused: false },
                    workgroups: [(total_tiles * out_channels).div_ceil(256), 1, 1],
                    input_buffers: vec![mm_out_buf],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: WinogradOutputParams {
                        batch: batch_size,
                        out_channels,
                        out_h,
                        out_w,
                        tiles_h,
                        tiles_w,
                        total_tiles,
                        _pad: 0,
                    }
                    .to_words(),

                    ..Default::default()
                });
            }

            Op::Conv2dGradInput {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            } => {
                let grad_out = self.get_buffer(node.inputs[0]);
                let kernel = self.get_buffer(node.inputs[1]);
                let out_h = (in_h + 2 * padding_h - kernel_h) / stride + 1;
                let out_w = (in_w + 2 * padding_w - kernel_w) / stride + 1;
                let out_size = node.ty.shape[0] as u32;
                let batch = out_size / (in_channels * in_h * in_w);

                // No 1×1 MatMul shortcut — see the Op::Conv2d arm: the
                // shortcut family used a transposed (NHWC-ish) view of
                // NCHW data. The GEMM path handles kernel 1×1 correctly.
                {
                    // Use implicit GEMM: grad_input = weight_T @ im2col(grad_out)^T
                    // M=Ci, N=H*W, K=Co*kH*kW, batched in z dimension by
                    // image and stride phase.
                    {
                        let phase_columns = in_h.div_ceil(stride) * in_w.div_ceil(stride);
                        let tile = conv::register_tile(
                            in_channels,
                            phase_columns,
                            batch * stride * stride,
                            self.coop_caps.f32_tile > 0,
                        );
                        self.plan.dispatches.push(Dispatch {
                            shader: conv::entry(conv::Kind::GradInput, tile),
                            workgroups: conv::grad_input_workgroups(
                                batch,
                                in_channels,
                                in_h,
                                in_w,
                                stride,
                                tile,
                            ),
                            input_buffers: vec![grad_out, kernel],
                            output_buffer: out_buf,
                            extra_outputs: vec![],
                            params: vec![
                                batch,
                                in_channels,
                                in_h,
                                in_w,
                                out_channels,
                                kernel_h,
                                kernel_w,
                                stride,
                                padding_h,
                                out_h,
                                out_w,
                                padding_w,
                            ],
                            kernel: conv::exact_kernel(),

                            ..Default::default()
                        });
                    }
                }
            }

            Op::Conv2dGradWeight {
                in_channels,
                in_h,
                in_w,
                out_channels,
                kernel_h,
                kernel_w,
                stride,
                padding_h,
                padding_w,
            } => {
                let grad_out = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let out_h = (in_h + 2 * padding_h - kernel_h) / stride + 1;
                let out_w = (in_w + 2 * padding_w - kernel_w) / stride + 1;
                let out_size = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                let batch = out_size / (out_channels * out_h * out_w);

                // No 1×1 MatMulAT shortcut — see the Op::Conv2d arm: the
                // shortcut family used a transposed (NHWC-ish) view of
                // NCHW data. The GEMM path handles kernel 1×1 correctly.
                {
                    // Use GEMM formulation: grad_weight[Co, Ci*kH*kW] = grad_out_flat[Co, N*oH*oW] @ im2col(input)[N*oH*oW, Ci*kH*kW]
                    let n_total = in_channels * kernel_h * kernel_w; // Ci*kH*kW
                    let m_total = out_channels; // Co
                    // Batch is folded into K, so it does not add workgroups.
                    let tile =
                        conv::register_tile(m_total, n_total, 1, self.coop_caps.f32_tile > 0);
                    self.plan.dispatches.push(Dispatch {
                        shader: conv::entry(conv::Kind::GradWeight, tile),
                        workgroups: [n_total.div_ceil(tile), m_total.div_ceil(tile), 1],
                        input_buffers: vec![grad_out, input],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: vec![
                            batch,
                            in_channels,
                            in_h,
                            in_w,
                            out_channels,
                            kernel_h,
                            kernel_w,
                            stride,
                            padding_h,
                            out_h,
                            out_w,
                            padding_w,
                        ],
                        kernel: conv::exact_kernel(),

                        ..Default::default()
                    });
                }
            }

            Op::CacheWrite => {
                let new_kv = self.get_buffer(node.inputs[0]);
                let cache = self.get_buffer(node.inputs[1]);
                let kv_pos_input = self.get_buffer(node.inputs[2]);
                let dim = self.graph.node(node.inputs[0]).ty.shape[1] as u32;
                debug_assert_eq!(out_buf, cache);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::CacheWrite,
                    workgroups: [dim.div_ceil(256), 1, 1],
                    input_buffers: vec![new_kv, cache, kv_pos_input],
                    output_buffer: cache,
                    extra_outputs: vec![],
                    // kv_pos is read from its buffer at run time.
                    params: vec![
                        dim,
                        self.graph.node(node.inputs[1]).ty.shape[0] as u32,
                        0,
                        0,
                    ],

                    ..Default::default()
                });
            }

            Op::CacheWritePrefix => {
                let new_kv = self.get_buffer(node.inputs[0]);
                let cache = self.get_buffer(node.inputs[1]);
                let kv_pos_input = self.get_buffer(node.inputs[2]);
                let valid_len_input = self.get_buffer(node.inputs[3]);
                let new_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let cache_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let block_len = new_shape[0] as u32;
                let dim = new_shape[1] as u32;
                let max_seq = cache_shape[0] as u32;
                let wf = WeightFormat::from_dtype(self.graph.node(node.inputs[1]).ty.dtype);
                let work_items = if wf == WeightFormat::F16 {
                    block_len * (dim / 2)
                } else {
                    block_len * dim
                };
                debug_assert_eq!(out_buf, cache);
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::CacheWritePrefix,
                    workgroups: [work_items.div_ceil(256), 1, 1],
                    input_buffers: vec![new_kv, cache, kv_pos_input, valid_len_input],
                    output_buffer: cache,
                    extra_outputs: vec![],
                    params: vec![dim, block_len, max_seq, 0],
                    weight_format: wf,
                    ..Default::default()
                });
            }

            Op::BiasedAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                scale_bits,
                causal,
            } => {
                let rows = node.ty.shape[0] as u32;
                let keys = self.graph.node(node.inputs[1]).ty.shape[0] as u32;
                let inputs: Vec<_> = node.inputs.iter().map(|&i| self.get_buffer(i)).collect();
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::BiasedAttention,
                    workgroups: [rows, num_heads, 1],
                    // The kernel reads no position here; any buffer binds.
                    input_buffers: vec![inputs[0], inputs[1], inputs[2], inputs[3], inputs[0]],
                    output_buffer: out_buf,
                    params: vec![
                        rows,
                        keys,
                        (num_heads << 16) | num_kv_heads,
                        head_dim,
                        scale_bits,
                        u32::from(causal),
                        rows * keys,
                        keys,
                    ],
                    ..Default::default()
                });
            }

            Op::BiasedCachedAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                scale_bits,
            } => {
                let rows = node.ty.shape[0] as u32;
                let keys = self.graph.node(node.inputs[1]).ty.shape[0] as u32;
                let inputs: Vec<_> = node.inputs.iter().map(|&i| self.get_buffer(i)).collect();
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::BiasedAttention,
                    workgroups: [rows, num_heads, 1],
                    input_buffers: vec![inputs[0], inputs[1], inputs[2], inputs[4], inputs[3]],
                    output_buffer: out_buf,
                    params: vec![
                        rows,
                        keys,
                        (num_heads << 16) | num_kv_heads,
                        head_dim,
                        scale_bits,
                        2,
                        keys,
                        0,
                    ],
                    ..Default::default()
                });
            }

            Op::CachedAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            } => {
                let q = self.get_buffer(node.inputs[0]);
                let k_cache = self.get_buffer(node.inputs[1]);
                let v_cache = self.get_buffer(node.inputs[2]);
                let kv_pos_input = self.get_buffer(node.inputs[3]);
                let q_seq = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                // The single-query kernel is written for 64-wide heads; the
                // generated multi-query kernel takes any width.
                let (shader, block_queries) = if q_seq == 1 && head_dim == 64 {
                    (ShaderEntry::CachedAttention, 1)
                } else {
                    (
                        ShaderEntry::CachedQueryAttention,
                        crate::codegen::cached_attention_queries(head_dim),
                    )
                };
                self.plan.dispatches.push(Dispatch {
                    shader,
                    workgroups: [q_seq.div_ceil(block_queries), num_heads, 1],
                    input_buffers: vec![q, k_cache, v_cache, kv_pos_input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![
                        q_seq,
                        num_heads,
                        num_kv_heads,
                        head_dim,
                        self.graph.node(node.inputs[1]).ty.shape[0] as u32,
                        0,
                        0,
                        0,
                    ],

                    ..Default::default()
                });
            }

            Op::CachedBlockAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                window_size,
            } => {
                let q = self.get_buffer(node.inputs[0]);
                let k_cache = self.get_buffer(node.inputs[1]);
                let v_cache = self.get_buffer(node.inputs[2]);
                let kv_pos_input = self.get_buffer(node.inputs[3]);
                let valid_len_input = self.get_buffer(node.inputs[4]);
                let block_len = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                let max_seq = self.graph.node(node.inputs[1]).ty.shape[0] as u32;
                let kv_wf = WeightFormat::from_dtype(self.graph.node(node.inputs[1]).ty.dtype);
                let mut params = CachedBlockAttentionParams {
                    window_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    block_len,
                    max_seq,
                    splits: 0,
                    _pad: 0,
                };
                let splits = self.options.cached_attention_splits.unwrap_or_else(|| {
                    if block_len == 1 && max_seq > 64 {
                        (max_seq.div_ceil(32)).clamp(2, 16)
                    } else {
                        1
                    }
                });
                assert!(
                    (1..=16).contains(&splits),
                    "cached attention needs 1..=16 splits"
                );
                if splits > 1 {
                    params.splits = splits;
                    let scratch_idx = self.plan.buffers.len() as u32;
                    self.plan.buffers.push(
                        block_len as usize
                            * num_heads as usize
                            * splits as usize
                            * (head_dim + 2) as usize
                            * 4,
                    );
                    let partials = BufferRef(scratch_idx);
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::CachedBlockAttentionSplit,
                        workgroups: [block_len, splits, num_heads],
                        input_buffers: vec![q, k_cache, v_cache, kv_pos_input, valid_len_input],
                        output_buffer: partials,
                        extra_outputs: vec![],
                        params: params.to_words(),
                        weight_format: kv_wf,
                        ..Default::default()
                    });
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::CachedBlockAttentionCombine,
                        workgroups: [block_len, num_heads, 1],
                        input_buffers: vec![partials],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: params.to_words(),

                        ..Default::default()
                    });
                } else {
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::CachedBlockAttention,
                        workgroups: [block_len, num_heads, 1],
                        input_buffers: vec![q, k_cache, v_cache, kv_pos_input, valid_len_input],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: params.to_words(),
                        weight_format: kv_wf,
                        ..Default::default()
                    });
                }
            }

            Op::ChunkedRelativeAttention {
                num_heads,
                head_dim,
                left_context,
                softcap_bits,
            } => {
                let q = self.get_buffer(node.inputs[0]);
                let k = self.get_buffer(node.inputs[1]);
                let v = self.get_buffer(node.inputs[2]);
                let relative_k = self.get_buffer(node.inputs[3]);
                let seq_len = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::ChunkedRelativeAttention,
                    workgroups: [seq_len, num_heads, 1],
                    input_buffers: vec![q, k, v, relative_k],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![
                        seq_len,
                        num_heads,
                        head_dim,
                        left_context,
                        softcap_bits,
                        0,
                        0,
                        0,
                    ],

                    ..Default::default()
                });
            }

            Op::PrefixLast => {
                let input = self.get_buffer(node.inputs[0]);
                let valid_len = self.get_buffer(node.inputs[1]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let rows = shape[0] as u32;
                let cols = shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::PrefixLast,
                    workgroups: [cols.div_ceil(256), 1, 1],
                    input_buffers: vec![input, valid_len],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![cols, rows, 0, 0],

                    ..Default::default()
                });
            }

            Op::TopKIndices { k } => {
                let scores = self.get_buffer(node.inputs[0]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let rows = shape[0] as u32;
                let cols = shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::TopKIndices,
                    workgroups: [rows, 1, 1],
                    input_buffers: vec![scores],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, cols, k, 0],
                    ..Default::default()
                });
            }

            Op::MoeGatherWeights { normalize } => {
                let probs = self.get_buffer(node.inputs[0]);
                let ids = self.get_buffer(node.inputs[1]);
                let p_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let i_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let rows = p_shape[0] as u32;
                let num_experts = p_shape[1] as u32;
                let k = i_shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::MoeGatherWeights,
                    workgroups: [rows.div_ceil(64), 1, 1],
                    input_buffers: vec![probs, ids],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, num_experts, k, u32::from(normalize)],
                    ..Default::default()
                });
            }

            Op::IndexedMatMul {
                num_experts,
                per_slot_input,
            } => {
                let x = self.get_buffer(node.inputs[0]);
                let w = self.get_buffer(node.inputs[1]);
                let ids = self.get_buffer(node.inputs[2]);
                let w_ty = &self.graph.node(node.inputs[1]).ty;
                let i_shape = &self.graph.node(node.inputs[2]).ty.shape;
                let t = i_shape[0] as u32;
                let num_active = i_shape[1] as u32;
                let m = t * num_active;
                let (n_total, k) = if w_ty.dtype.block_geometry().is_some() {
                    (w_ty.shape[1] as u32, w_ty.shape[0] as u32)
                } else {
                    (w_ty.shape[0] as u32, w_ty.shape[1] as u32)
                };
                let n_expert = n_total / num_experts;
                let wf = WeightFormat::from_dtype(w_ty.dtype);
                let params = crate::compile::IndexedMatMulParams {
                    m,
                    n: n_total,
                    k,
                    n_expert,
                    num_active,
                    per_slot_input: u32::from(per_slot_input),
                    _pad1: 0,
                    _pad2: 0,
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::IndexedMatMul,
                    workgroups: [n_expert.div_ceil(4), m, 1],
                    input_buffers: vec![x, w, ids],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: params.to_words(),
                    weight_format: wf,
                    ..Default::default()
                });
            }

            Op::MoeCombine { num_active } => {
                let expert_out = self.get_buffer(node.inputs[0]);
                let weights = self.get_buffer(node.inputs[1]);
                let w_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let e_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let t = w_shape[0] as u32;
                let h = e_shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::MoeCombine,
                    workgroups: [(t * h).div_ceil(256), 1, 1],
                    input_buffers: vec![expert_out, weights],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![t, h, num_active, 0],
                    ..Default::default()
                });
            }

            Op::MaxPool2d {
                channels,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                padding,
            } => {
                let input = self.get_buffer(node.inputs[0]);
                let in_shape = &self.graph.node(node.inputs[0]).ty.shape;
                let batch = in_shape[0] as u32 / (channels * in_h * in_w);
                let out_h = (in_h + 2 * padding - kernel_h) / stride + 1;
                let out_w = (in_w + 2 * padding - kernel_w) / stride + 1;
                let total = batch * channels * out_h * out_w;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::MaxPool2d,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![
                        batch, channels, in_h, in_w, kernel_h, kernel_w, stride, padding, out_h,
                        out_w, 0, 0,
                    ],

                    ..Default::default()
                });
            }

            Op::MaxPool2dGrad {
                channels,
                in_h,
                in_w,
                kernel_h,
                kernel_w,
                stride,
                padding,
            } => {
                let grad_out = self.get_buffer(node.inputs[0]);
                let input = self.get_buffer(node.inputs[1]);
                let total = node.ty.num_elements() as u32;
                let batch = total / (channels * in_h * in_w);
                let out_h = (in_h + 2 * padding - kernel_h) / stride + 1;
                let out_w = (in_w + 2 * padding - kernel_w) / stride + 1;
                // Store each winning index as a u32 for the gather pass.
                let windows = batch * channels * out_h * out_w;
                let winners = self.alloc_buffer(windows as usize * 4);
                for (pass, workgroups, inputs, output) in [
                    (0, windows.div_ceil(256), vec![grad_out, input], winners),
                    (1, total.div_ceil(256), vec![grad_out, winners], out_buf),
                ] {
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::MaxPool2dGrad,
                        workgroups: [workgroups, 1, 1],
                        input_buffers: inputs,
                        output_buffer: output,
                        extra_outputs: vec![],
                        params: vec![
                            batch, channels, in_h, in_w, kernel_h, kernel_w, stride, padding,
                            out_h, out_w, pass, 0,
                        ],
                        ..Default::default()
                    });
                }
            }

            Op::GlobalAvgPool { channels, spatial } if spatial > 32 => {
                // One thread per (batch, channel) plane serialises a whole
                // plane per lane: EfficientNet's squeeze-excite pools
                // 112x112 planes, 32 of them at batch 1. Give each plane a
                // workgroup with contiguous loads instead.
                use crate::schedule::{PointwiseDAG, Pw, ReduceOp, ReductionKernel};
                let input = self.get_buffer(node.inputs[0]);
                let rows = node.ty.num_elements() as u32;
                debug_assert_eq!(rows % channels, 0);
                let kernel = ReductionKernel {
                    op: ReduceOp::Sum,
                    prologue: PointwiseDAG {
                        n_inputs: 1,
                        ops: vec![
                            Pw::LoadInput(0),
                            Pw::const_f32(1.0 / spatial as f32),
                            Pw::Mul(0, 1),
                        ],
                        output: 2,
                    },
                    extra_prologues: vec![],
                    epilogue: None,
                    n_per_elem: 1,
                    n_per_row: 0,
                    workgroup_size: 256,
                    rows_per_workgroup: 1,
                    gather_elem: Vec::new(),
                    input_row_repeats: Vec::new(),
                    preserve_tree_order: false,
                };
                self.plan.dispatches.push(Dispatch {
                    // Generated-reduction routing takes priority over the
                    // sentinel entry in pipeline selection and binding.
                    shader: ShaderEntry::Generated,
                    workgroups: [rows, 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, spatial, 1.0_f32.to_bits(), 0],
                    kernel: Kernel::Reduction(kernel),
                    ..Default::default()
                });
            }

            Op::GlobalAvgPool { channels, spatial } => {
                let input = self.get_buffer(node.inputs[0]);
                let total_out = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GlobalAvgPool,
                    workgroups: [total_out.div_ceil(256), 1, 1],
                    input_buffers: vec![input],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![channels, spatial, total_out, 0],

                    ..Default::default()
                });
            }

            Op::GlobalAvgPoolGrad {
                channels: _,
                spatial,
            } => {
                let grad_output = self.get_buffer(node.inputs[0]);
                let total = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::GlobalAvgPoolGrad,
                    workgroups: [total.div_ceil(256), 1, 1],
                    input_buffers: vec![grad_output],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![total, spatial, 0, 0],

                    ..Default::default()
                });
            }

            Op::Gelu => {
                self.emit_pointwise(pointwise(1, gelu_ops(0, 1)), node, out_buf);
            }

            Op::GeluErf => {
                self.emit_pointwise(pointwise(1, gelu_erf_ops(0, 1)), node, out_buf);
            }

            Op::LayerNorm { eps } => {
                let x = self.get_buffer(node.inputs[0]);
                let w = self.get_buffer(node.inputs[1]);
                let bias = self.get_buffer(node.inputs[2]);
                let shape = &self.graph.node(node.inputs[0]).ty.shape;
                let rows = shape[0] as u32;
                let cols = shape[1] as u32;
                // One workgroup per row. The generated reduction template
                // performs a single reduction per row, which forces the
                // cancelling E[x²] − E[x]² variance; the hand-written
                // kernel takes the mean first, then the squared deviations.
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::LayerNorm,
                    workgroups: [rows, 1, 1],
                    input_buffers: vec![x, w, bias],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, cols, eps.to_bits(), 0],

                    ..Default::default()
                });
            }

            // Full, block-causal and cross attention share one lowering. A
            // nonzero causal_rows applies the causal key limit only to that
            // prefix; zero leaves every query row unmasked.
            Op::BlockCausalAttention {
                num_heads,
                num_kv_heads,
                head_dim,
                ..
            }
            | Op::FullAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            }
            | Op::CrossAttention {
                num_heads,
                num_kv_heads,
                head_dim,
            }
            | Op::MultiHeadAttn {
                num_heads,
                num_kv_heads,
                head_dim,
                ..
            } => {
                let q = self.get_buffer(node.inputs[0]);
                let k = self.get_buffer(node.inputs[1]);
                let v = self.get_buffer(node.inputs[2]);
                let q_seq = self.graph.node(node.inputs[0]).ty.shape[0] as u32;
                let kv_seq = self.graph.node(node.inputs[1]).ty.shape[0] as u32;
                let causal_rows = match node.op {
                    Op::BlockCausalAttention { prefix_len, .. } => prefix_len,
                    _ => 0,
                };
                let lse_buf = self.find_lse_buffer(node.id);
                let (shader, workgroups) = self.attention_dispatch(
                    q_seq,
                    head_dim,
                    num_heads,
                    node.full_precision(),
                    node.attention_impl,
                );
                self.plan.dispatches.push(Dispatch {
                    shader,
                    workgroups,
                    input_buffers: vec![q, k, v],
                    output_buffer: out_buf,
                    extra_outputs: vec![lse_buf],
                    params: AttentionParams {
                        q_seq,
                        kv_seq,
                        packed_heads: (num_heads << 16) | num_kv_heads,
                        head_dim,
                        window_size: 0,
                        causal_rows,
                        _pad1: 0,
                        _pad2: 0,
                    }
                    .to_words(),

                    ..Default::default()
                });
            }

            Op::MultiHeadAttnGradQ {
                fwd_node,
                num_heads,
                num_kv_heads,
                head_dim,
                ..
            } => {
                let d_out = self.get_buffer(node.inputs[0]);
                let q = self.get_buffer(node.inputs[1]);
                let k = self.get_buffer(node.inputs[2]);
                let v = self.get_buffer(node.inputs[3]);
                let fwd_o = self.get_buffer(fwd_node);
                let lse_buf = self.find_lse_buffer(fwd_node);
                let q_seq = self.graph.node(node.inputs[1]).ty.shape[0] as u32;
                let fwd_op = &self.graph.node(fwd_node).op;
                let is_causal = matches!(
                    fwd_op,
                    Op::CausalAttention { .. }
                        | Op::CausalAttentionRoPE { .. }
                        | Op::SlidingWindowAttention { .. }
                );
                let kv_seq = if is_causal {
                    0
                } else {
                    self.graph.node(node.inputs[2]).ty.shape[0] as u32
                };
                let window_size = match *fwd_op {
                    Op::SlidingWindowAttention { window_size, .. } => window_size,
                    _ => 0,
                };
                let dispatch_kv = if is_causal { q_seq } else { kv_seq };
                let (kernel, workgroups, ept_cap) = self.attention_grad_kernel(
                    node,
                    Part::Q,
                    [q_seq, dispatch_kv],
                    num_heads,
                    head_dim,
                );
                let row_source =
                    self.emit_attention_row_dot(d_out, fwd_o, q_seq * num_heads, head_dim);
                self.plan.dispatches.push(Dispatch {
                    kernel: if kernel.takes_ept_cap() {
                        Kernel::AttentionBackward { ept_cap }
                    } else {
                        Kernel::Default
                    },
                    shader: ShaderEntry::AttentionGrad(kernel),
                    workgroups,
                    input_buffers: vec![d_out, q, k, v, lse_buf, row_source],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: AttentionParams {
                        q_seq,
                        kv_seq,
                        packed_heads: (num_heads << 16) | num_kv_heads,
                        head_dim,
                        window_size,
                        causal_rows: 0,
                        _pad1: 0,
                        _pad2: 0,
                    }
                    .to_words(),

                    ..Default::default()
                });
            }

            Op::MultiHeadAttnGradK {
                fwd_node,
                num_heads,
                num_kv_heads,
                head_dim,
                ..
            } => {
                let d_out = self.get_buffer(node.inputs[0]);
                let q = self.get_buffer(node.inputs[1]);
                let k = self.get_buffer(node.inputs[2]);
                let v = self.get_buffer(node.inputs[3]);
                let fwd_o = self.get_buffer(fwd_node);
                let lse_buf = self.find_lse_buffer(fwd_node);
                let q_seq = self.graph.node(node.inputs[1]).ty.shape[0] as u32;
                let fwd_op = &self.graph.node(fwd_node).op;
                let is_causal = matches!(
                    fwd_op,
                    Op::CausalAttention { .. }
                        | Op::CausalAttentionRoPE { .. }
                        | Op::SlidingWindowAttention { .. }
                );
                let kv_seq = if is_causal {
                    0
                } else {
                    self.graph.node(node.inputs[2]).ty.shape[0] as u32
                };
                let window_size = match *fwd_op {
                    Op::SlidingWindowAttention { window_size, .. } => window_size,
                    _ => 0,
                };
                let dispatch_kv = if is_causal { q_seq } else { kv_seq };

                // Use GradV's already-allocated destination, including any
                // views established in the first pass. If there is no GradV
                // node, the fused kernel still needs a scratch destination.
                let dv_buf = match self.pending_grad_v_buffers.remove(&fwd_node) {
                    Some(buf) => buf,
                    None => self.alloc_buffer(self.graph.node(node.inputs[3]).ty.size_bytes()),
                };
                let attention_params = AttentionParams {
                    q_seq,
                    kv_seq,
                    packed_heads: (num_heads << 16) | num_kv_heads,
                    head_dim,
                    window_size,
                    causal_rows: 0,
                    _pad1: 0,
                    _pad2: 0,
                }
                .to_words();
                let (kernel, workgroups, ept_cap) = self.attention_grad_kernel(
                    node,
                    Part::KV,
                    [dispatch_kv, q_seq],
                    num_kv_heads,
                    head_dim,
                );
                // Every dK/dV kernel needs dot(dO, O) for every query row.
                // Reduce it once here; recomputing it in every KV workgroup
                // read O and spent a third of the inner loop's products on it.
                let row_source =
                    self.emit_attention_row_dot(d_out, fwd_o, q_seq * num_heads, head_dim);
                self.plan.dispatches.push(Dispatch {
                    kernel: if kernel.takes_ept_cap() {
                        Kernel::AttentionBackward { ept_cap }
                    } else {
                        Kernel::Default
                    },
                    shader: ShaderEntry::AttentionGrad(kernel),
                    workgroups,
                    input_buffers: vec![d_out, q, k, v, lse_buf, row_source],
                    output_buffer: out_buf,
                    extra_outputs: vec![dv_buf],
                    params: attention_params,

                    ..Default::default()
                });
            }

            Op::MultiHeadAttnGradV { fwd_node, .. } => {
                // GradK emits the fused dK+dV dispatch. Never remap this
                // output here: its views already alias the allocated buffer.
                assert!(
                    !self.pending_grad_v_buffers.contains_key(&fwd_node),
                    "attention GradV for forward node {fwd_node} compiled before fused GradKV"
                );
                return;
            }

            Op::SwiGLUGradGate => {
                // inputs: [grad_out, gate, up]
                let grad_out = self.get_buffer(node.inputs[0]);
                let gate = self.get_buffer(node.inputs[1]);
                let up = self.get_buffer(node.inputs[2]);
                let len = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::SwiGLUGradGate,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![grad_out, gate, up],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, 0, 0, 0],

                    ..Default::default()
                });
            }

            Op::SwiGLUGradUp => {
                // inputs: [grad_out, gate]
                let grad_out = self.get_buffer(node.inputs[0]);
                let gate = self.get_buffer(node.inputs[1]);
                let len = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::SwiGLUGradUp,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![grad_out, gate],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, 0, 0, 0],

                    ..Default::default()
                });
            }

            Op::SiluGrad => {
                // inputs: [grad_out, x]
                let grad_out = self.get_buffer(node.inputs[0]);
                let x = self.get_buffer(node.inputs[1]);
                let len = node.ty.num_elements() as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::SiluGrad,
                    workgroups: [len.div_ceil(256), 1, 1],
                    input_buffers: vec![grad_out, x],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![len, 0, 0, 0],

                    ..Default::default()
                });
            }

            Op::RmsNormGradW { eps } => {
                let dy = self.get_buffer(node.inputs[0]);
                let x = self.get_buffer(node.inputs[1]);
                let w = self.get_buffer(node.inputs[2]);
                let x_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let rows = x_shape[0] as u32;
                let cols = x_shape[1] as u32;
                if rows >= 4 {
                    // Two passes for better GPU occupancy: row blocks write
                    // partial[block, col] = sum(dy * x * rsqrt), then SumRows
                    // reduces the blocks.
                    let block = norm_weight_grad_rows_per_workgroup(rows);
                    let blocks = rows.div_ceil(block);
                    let temp_buf = self.alloc_buffer((blocks as usize) * (cols as usize) * 4);
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::RmsNormGradWRowPar,
                        workgroups: [blocks, 1, 1],
                        input_buffers: vec![dy, x, w],
                        output_buffer: temp_buf,
                        extra_outputs: vec![],
                        params: vec![rows, cols, eps.to_bits(), block],

                        ..Default::default()
                    });
                    self.push_sum_rows(blocks, cols, temp_buf, out_buf);
                } else {
                    // Small row count: single-pass is fine
                    self.plan.dispatches.push(Dispatch {
                        shader: ShaderEntry::RmsNormGradW,
                        workgroups: [cols.div_ceil(256), 1, 1],
                        input_buffers: vec![dy, x, w],
                        output_buffer: out_buf,
                        extra_outputs: vec![],
                        params: vec![rows, cols, eps.to_bits(), 0],

                        ..Default::default()
                    });
                }
            }

            Op::RmsNormGradX { eps } => {
                let dy = self.get_buffer(node.inputs[0]);
                let x = self.get_buffer(node.inputs[1]);
                let w = self.get_buffer(node.inputs[2]);
                let x_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let rows = x_shape[0] as u32;
                let cols = x_shape[1] as u32;
                const WG: u32 = 256;
                let lanes_per_row = if (2..=32).contains(&cols) {
                    cols.next_power_of_two()
                } else {
                    0
                };
                let workgroups = WG
                    .checked_div(lanes_per_row)
                    .map_or(rows, |packed_rows| rows.div_ceil(packed_rows));
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::RmsNormGradX,
                    workgroups: [workgroups, 1, 1],
                    input_buffers: vec![dy, x, w],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, cols, eps.to_bits(), lanes_per_row],

                    ..Default::default()
                });
            }

            Op::LayerNormGradWB { eps } => {
                let dy = self.get_buffer(node.inputs[0]);
                let x = self.get_buffer(node.inputs[1]);
                let w = self.get_buffer(node.inputs[2]);
                let x_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let rows = x_shape[0] as u32;
                let cols = x_shape[1] as u32;
                // Every workgroup writes one row of block sums, so the
                // `[cols]` output can only take them directly from one block.
                let block = norm_weight_grad_rows_per_workgroup(rows);
                let blocks = rows.div_ceil(block);
                let partial = if blocks > 1 {
                    self.alloc_buffer((blocks as usize) * (cols as usize) * 4)
                } else {
                    out_buf
                };
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::LayerNormGradWB,
                    workgroups: [blocks, 1, 1],
                    input_buffers: vec![dy, x, w],
                    output_buffer: partial,
                    extra_outputs: vec![],
                    params: vec![rows, cols, eps.to_bits(), block],

                    ..Default::default()
                });
                if blocks > 1 {
                    self.push_sum_rows(blocks, cols, partial, out_buf);
                }
            }

            Op::LayerNormGradX { eps } => {
                let dy = self.get_buffer(node.inputs[0]);
                let x = self.get_buffer(node.inputs[1]);
                let w = self.get_buffer(node.inputs[2]);
                let x_shape = &self.graph.node(node.inputs[1]).ty.shape;
                let rows = x_shape[0] as u32;
                let cols = x_shape[1] as u32;
                self.plan.dispatches.push(Dispatch {
                    shader: ShaderEntry::LayerNormGradX,
                    workgroups: [rows, 1, 1],
                    input_buffers: vec![dy, x, w],
                    output_buffer: out_buf,
                    extra_outputs: vec![],
                    params: vec![rows, cols, eps.to_bits(), 0],

                    ..Default::default()
                });
            }
        }

        // Apply the extracted layout to the ordinary binding contract. GEMV
        // and packed weights retain their own implementations.
        if let Some(spec) = node.matmul_impl
            && self.plan.dispatches.len() == dispatch_start + 1
            && self.plan.dispatches[dispatch_start].shader.is_matmul()
            && !self.plan.dispatches[dispatch_start]
                .weight_format
                .is_quantized()
        {
            let shape = spec.shape;
            assert!(
                shape.legal() && spec.splits > 0,
                "illegal extracted matmul: {spec:?}"
            );
            let dispatch = &mut self.plan.dispatches[dispatch_start];
            let product = dispatch.product().expect("dense matmul product");
            dispatch.kernel = Kernel::ScalarMatmul(shape);
            dispatch.workgroups = product
                .launch(crate::kernels::matmul::Variant::Scalar(shape), 1)
                .workgroups;
            // If splitting is illegal (e.g. short K), retain this single-pass
            // layout. Plan deduplication and the report see the actual lowering.
            if spec.splits >= 2 {
                let _ = self
                    .plan
                    .split_matmul(dispatch_start, shape, spec.splits, usize::MAX);
            }
            self.plan.dispatches[dispatch_start].schedule_locked = true;
        }

        // A single graph node can lower to multiple dispatches (for example,
        // row-parallel normalization gradients). Preserve the node's numeric
        // policy on every emitted dispatch so runtime kernel selection cannot
        // silently turn f32 autodiff math into f16-input math.
        for dispatch in &mut self.plan.dispatches[dispatch_start..] {
            dispatch.requires_full_precision = node.requires_full_precision;
            dispatch.is_derivative = node.is_derivative;
            // The session policy can still clear this. F16 staging is a
            // measured choice because conversions can cost more than they save.
            dispatch.attention_f16_tiles = scalar_flash_attention(&dispatch.shader)
                && !node.requires_full_precision
                && self.options.flash_f16_tiles;
        }
    }

    pub(super) fn find_lse_buffer(&self, fwd_node: NodeId) -> BufferRef {
        self.plan
            .lse_buffers
            .iter()
            .find(|item| item.0 == fwd_node)
            .expect("LSE buffer not found for MultiHeadAttn forward node")
            .1
    }

    /// Softmax, or log-softmax with `log`, as two row reductions: the row
    /// max, then the sum of `exp(x - max)` with an epilogue producing
    /// `exp(x - max) / sum` or `(x - max) - log(sum)`.
    pub(super) fn emit_softmax_schedule(
        &mut self,
        input: BufferRef,
        out_buf: BufferRef,
        batch: u32,
        features: u32,
        log: bool,
    ) {
        use crate::schedule::{PointwiseDAG, Pw, ReduceOp, ReductionEpilogue, ReductionKernel};

        const WG: u32 = 256;
        // Give each narrow row a power-of-two lane group and fill the rest of
        // the workgroup with independent rows. This keeps the reduction order
        // while avoiding one mostly idle 256-lane workgroup per short row.
        let rows_per_workgroup = if (2..=32).contains(&features) {
            WG / features.next_power_of_two()
        } else {
            1
        };

        // Allocate intermediate row_max buffer: batch × f32.
        let row_max = self.alloc_buffer((batch as usize) * 4);

        // --- Dispatch 1: row-wise max reduction ---
        let max_prologue = PointwiseDAG {
            n_inputs: 1,
            ops: vec![Pw::LoadInput(0)],
            output: 0,
        };
        let max_kernel = ReductionKernel {
            op: ReduceOp::Max,
            prologue: max_prologue,
            extra_prologues: vec![],
            epilogue: None,
            n_per_elem: 1,
            n_per_row: 0,
            workgroup_size: WG,
            rows_per_workgroup,
            gather_elem: Vec::new(),
            input_row_repeats: Vec::new(),
            preserve_tree_order: false,
        };
        self.plan.dispatches.push(Dispatch {
            // Sentinel shader for runtime data-layout selection (UnaryData).
            shader: ShaderEntry::Generated,
            workgroups: [batch.div_ceil(rows_per_workgroup), 1, 1],
            input_buffers: vec![input],
            output_buffer: row_max,
            extra_outputs: vec![],
            params: vec![batch, features, 0, 0],

            kernel: Kernel::Reduction(max_kernel),
            ..Default::default()
        });

        // --- Dispatch 2: sum reduction with exp-subtract prologue + normalize epilogue ---
        // Prologue DAG: inputs are 0=src (per-elem), 1=row_max (per-row).
        //   exp(src - row_max) → scalar contribution.
        let sum_prologue = PointwiseDAG {
            n_inputs: 2,
            ops: vec![
                Pw::LoadInput(0), // v0 = src
                Pw::LoadInput(1), // v1 = row_max
                Pw::Sub(0, 1),    // v2 = src - row_max
                Pw::Exp(2),       // v3 = exp(src - row_max)
            ],
            output: 3,
        };
        // Epilogue: inputs 0=src (per-elem), 1=row_max (per-row),
        //           2=row_sum (reduced scalar, always last).
        let sum_epilogue_dag = PointwiseDAG {
            n_inputs: 3,
            ops: vec![
                Pw::LoadInput(0), // v0 = src
                Pw::LoadInput(1), // v1 = row_max
                Pw::LoadInput(2), // v2 = row_sum
                Pw::Sub(0, 1),    // v3 = src - row_max
                if log {
                    Pw::Log(2) // v4 = log(row_sum)
                } else {
                    Pw::Exp(3) // v4 = exp(src - row_max)
                },
                if log {
                    Pw::Sub(3, 4) // v5 = (src - row_max) - log(row_sum)
                } else {
                    Pw::Div(4, 2) // v5 = exp(...) / row_sum
                },
            ],
            output: 5,
        };
        let sum_kernel = ReductionKernel {
            op: ReduceOp::Sum,
            prologue: sum_prologue,
            extra_prologues: vec![],
            epilogue: Some(ReductionEpilogue {
                dag: sum_epilogue_dag,
                n_per_col_inputs: 0,
            }),
            n_per_elem: 1,
            n_per_row: 1,
            workgroup_size: WG,
            rows_per_workgroup,
            gather_elem: Vec::new(),
            input_row_repeats: Vec::new(),
            preserve_tree_order: false,
        };
        self.plan.dispatches.push(Dispatch {
            // Sentinel for runtime data-layout: 1 per-elem + 1 per-row → 2
            // buffer inputs → we key the runtime off `reduction.is_some()`
            // and the kernel's arity, so the shader field is purely a
            // historical leftover here.
            shader: ShaderEntry::Generated,
            workgroups: [batch.div_ceil(rows_per_workgroup), 1, 1],
            input_buffers: vec![input, row_max],
            output_buffer: out_buf,
            extra_outputs: vec![],
            params: vec![batch, features, 0, 0],

            kernel: Kernel::Reduction(sum_kernel),
            ..Default::default()
        });
    }

    /// Emit LayerNorm as a single schedule-template reduction with two
    /// accumulators:
    ///   prologues: x and x*x (sum and sum-of-squares)
    ///   op: Sum
    ///   epilogue: (x - mean) * rsqrt(var + eps) * weight[col] + bias[col]
    ///   where mean = r0/cols, var = r1/cols - mean².
    /// Emit RmsNorm as a single schedule-template reduction:
    ///   prologue: v*v (sum-of-squares)
    ///   op: Sum
    ///   epilogue: src * rsqrt(sum_sq / cols + eps) * weight[col]
    pub(super) fn emit_rmsnorm_schedule(
        &mut self,
        x: BufferRef,
        w: BufferRef,
        out_buf: BufferRef,
        rows: u32,
        cols: u32,
        eps: f32,
    ) {
        let kernel = rmsnorm_kernel(cols, eps);
        let rows_per_workgroup = kernel.rows_per_workgroup;

        // Uses RmsNormData layout: src + bias (per-col weight) + dst + params.
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            workgroups: [rows.div_ceil(rows_per_workgroup), 1, 1],
            input_buffers: vec![x, w],
            output_buffer: out_buf,
            extra_outputs: vec![],
            // The schedule shader embeds epsilon in its DAG, but retain the
            // bits in dispatch metadata as well: runtime may rewrite this
            // dispatch to RmsNormRsqrt for a cooperative matmul prologue.
            params: vec![rows, cols, eps.to_bits(), 0],

            kernel: Kernel::Reduction(kernel),
            ..Default::default()
        });
    }

    pub(super) fn emit_generated_unary(&mut self, op: Pw, node: &Node, out_buf: BufferRef) {
        let input = self.get_buffer(node.inputs[0]);
        let len = node.ty.num_elements() as u32;
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            workgroups: [len.div_ceil(256), 1, 1],
            input_buffers: vec![input],
            output_buffer: out_buf,
            extra_outputs: vec![],
            params: vec![len, 0, 0, 0],

            kernel: Kernel::Pointwise(PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0), op],
                output: 1,
            }),
            ..Default::default()
        });
    }

    /// One elementwise dispatch computing `dag` over the node's inputs.
    pub(super) fn emit_pointwise(&mut self, dag: PointwiseDAG, node: &Node, out_buf: BufferRef) {
        let input_buffers: Vec<BufferRef> = node
            .inputs
            .iter()
            .map(|&input| self.get_buffer(input))
            .collect();
        assert_eq!(
            input_buffers.len(),
            usize::from(dag.n_inputs),
            "{:?}",
            node.op
        );
        let len = node.ty.num_elements() as u32;
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            workgroups: [len.div_ceil(256), 1, 1],
            input_buffers,
            output_buffer: out_buf,
            extra_outputs: vec![],
            params: vec![len, 0, 0, 0],
            kernel: Kernel::Pointwise(dag),
            ..Default::default()
        });
    }

    /// `out[i] = a[i] (+ or *) b[i % len(b)]`: a bias or scale per column.
    /// As a broadcast pointwise DAG it fuses with its neighbours, and a
    /// constant operand (autodiff broadcasts a row with `zeros + b`) folds
    /// to a literal.
    pub(super) fn emit_row_broadcast(
        &mut self,
        combine: crate::schedule::Pw,
        node: &Node,
        out_buf: BufferRef,
    ) {
        let a = self.get_buffer(node.inputs[0]);
        let b = self.get_buffer(node.inputs[1]);
        let len = node.ty.num_elements() as u32;
        let row_len = self.graph.node(node.inputs[1]).ty.num_elements() as u32;
        self.plan.dispatches.push(Dispatch {
            shader: ShaderEntry::Generated,
            workgroups: [len.div_ceil(256), 1, 1],
            input_buffers: vec![a, b],
            output_buffer: out_buf,
            extra_outputs: vec![],
            params: vec![len, 0, 0, 0],
            kernel: Kernel::Pointwise(PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadBroadcast {
                        input: 1,
                        divisor: 1,
                        modulus: row_len,
                    },
                    combine,
                ],
                output: 2,
            }),
            ..Default::default()
        });
    }
}
