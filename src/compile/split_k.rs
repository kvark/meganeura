use super::{BufferRef, Dispatch, ExecutionPlan, ShaderEntry};
use crate::tune::{MatmulTile, TuneClass, TuneError};

/// Partial-buffer budget of the default weight-gradient splits, charged
/// before aliasing. ResNet-50 at batch 4 charges about 86 MiB.
const DEFAULT_PARTIAL_BYTES: usize = 256 << 20;

impl Dispatch {
    /// The SumRows adding `splits` partial results of this product,
    /// `columns` elements each, from `partial` into `output`. With
    /// `serial_rows` each thread sums a whole column; otherwise eight row
    /// lanes share each column.
    pub(crate) fn partial_sum(
        &self,
        partial: BufferRef,
        output: BufferRef,
        columns: u32,
        splits: u32,
        serial_rows: bool,
    ) -> Dispatch {
        Dispatch {
            shader: ShaderEntry::SumRows,
            workgroups: [columns.div_ceil(sum_rows_columns(serial_rows)), 1, 1],
            input_buffers: vec![partial],
            output_buffer: output,
            params: vec![splits, columns, u32::from(serial_rows), 0],
            requires_full_precision: self.requires_full_precision,
            is_derivative: self.is_derivative,
            fusion_barrier: self.fusion_barrier,
            label: format!("{} split-K reduction", self.label),
            origin: self.origin.clone(),
            ..Default::default()
        }
    }

    /// Byte capacities of the input and output bindings, which must be
    /// distinct for partials to replace the output.
    fn distinct_binding_bytes(&self, buffers: &[usize]) -> Result<Vec<usize>, TuneError> {
        let bindings: Vec<_> = self
            .input_buffers
            .iter()
            .chain([&self.output_buffer])
            .collect();
        let mut bytes = Vec::with_capacity(bindings.len());
        for (i, binding) in bindings.iter().enumerate() {
            if bindings[..i].contains(binding) {
                return Err(TuneError("split-K requires distinct logical bindings"));
            }
            let size = buffers.get(binding.0 as usize);
            bytes.push(*size.ok_or(TuneError("split-K binding index out of range"))?);
        }
        Ok(bytes)
    }
}

impl Dispatch {
    /// Whether this product's store epilogue, if any, can move onto the
    /// `SumRows` that adds its K partitions. See [`epilogue_fits_sum_rows`].
    fn epilogue_fits_sum_rows(&self) -> bool {
        self.matmul_epilogue.as_ref().is_none_or(|epilogue| {
            self.product()
                .is_some_and(|product| epilogue_fits_sum_rows(Some(epilogue), product.n))
        })
    }
}

/// Output columns one SumRows workgroup covers.
fn sum_rows_columns(serial_rows: bool) -> u32 {
    if serial_rows { 256 } else { 32 }
}

/// Validate a K-split partial allocation and its final `SumRows` dispatch
/// against portable limits and `budget`, returning the partial byte size.
pub(crate) fn plan_k_split(
    columns: u32,
    splits: u32,
    serial_rows: bool,
    budget: usize,
) -> Result<usize, TuneError> {
    partial_bytes(columns, splits, serial_rows, budget)
}

/// Bytes of `splits` partial results of `columns` elements each, provided
/// their SumRows fits the portable dispatch limit and they fit `budget`.
fn partial_bytes(
    columns: u32,
    splits: u32,
    serial_rows: bool,
    budget: usize,
) -> Result<usize, TuneError> {
    if columns.div_ceil(sum_rows_columns(serial_rows)) > 65_535 {
        return Err(TuneError(
            "split-K final reduction exceeds portable dispatch limits",
        ));
    }
    let bytes = columns
        .checked_mul(splits)
        .and_then(|elements| usize::try_from(elements).ok())
        .and_then(|elements| elements.checked_mul(4))
        .ok_or(TuneError("split-K partial index overflow"))?;
    if bytes > budget {
        return Err(TuneError("split-K partial byte budget exceeded"));
    }
    Ok(bytes)
}

/// Whether an optional contraction store epilogue can be transferred onto a
/// split-K `SumRows` reduction of an `[m, n]` product: it fits the
/// 8-storage-binding budget alongside `src` and `dst`, and a neighbour stage
/// finds each element's partner in the same row (`n` holds whole column
/// groups) and does not also write a paired output.
pub(crate) fn epilogue_fits_sum_rows(epilogue: Option<&super::MatMulEpilogue>, n: u32) -> bool {
    epilogue.is_none_or(|epi| {
        2 + epi.storage_buffer_count() <= super::MAX_STORAGE_BINDINGS
            && epi.neighbour.as_ref().is_none_or(|stage| {
                let group = stage.footprint().col_group;
                group >= 2
                    && group.is_multiple_of(2)
                    && n.is_multiple_of(group)
                    && epi.paired.is_none()
            })
    })
}

impl ExecutionPlan {
    /// Short partial sums avoid losing small contributions in long scalar
    /// reductions, notably the vocabulary projection's input gradient.
    /// Apply after cooperative selection; preserve explicitly pinned schedules.
    /// Non-neighbour store epilogues (pointwise DAGs + output scatters) are
    /// moved onto the `SumRows` partial-sum reduction instead of refusing.
    pub(crate) fn split_long_scalar_products(&mut self) {
        let mut budget = 32 * 1024 * 1024;
        for index in (0..self.dispatches.len()).rev() {
            let dispatch = &self.dispatches[index];
            if dispatch.use_coop()
                || !dispatch.epilogue_fits_sum_rows()
                || dispatch.schedule_locked
                || dispatch.horizontal_batch >= 2
                || !dispatch.extra_outputs.is_empty()
                || dispatch.workgroups[2] != 1
            {
                continue;
            }
            let Some(product) = dispatch.product().filter(|p| {
                p.k >= crate::kernels::matmul::LONG_SCALAR_K
                    && matches!(
                        p.weights,
                        super::WeightFormat::F32 | super::WeightFormat::F16
                    )
            }) else {
                continue;
            };
            let tile_size = match dispatch.kernel {
                super::Kernel::Default => 64,
                super::Kernel::SmallTile => 32,
                _ => continue,
            };
            let shape = crate::codegen::ScalarMatmulShape {
                tile_size,
                tile_n: 0,
                k_stage: 16,
                interleave_columns: false,
                unroll_k: false,
                vector_fragments: false,
            };
            // Vector shared fragments, and 128-row tiles where M has them: one
            // pass over a vocabulary projection's weights. SmolLM2's input
            // gradient (128 × 576 over K = 49152) took 0.621 ms on 64×64,
            // 0.500 with vector fragments, 0.482 on 128×64 (RTX 5070).
            let rows = if tile_size == 64 && product.m >= 128 {
                128
            } else {
                tile_size
            };
            let wide = crate::codegen::ScalarMatmulShape {
                tile_size: rows,
                tile_n: if rows == 128 { 64 } else { 0 },
                vector_fragments: tile_size == 64 && dispatch.matmul_prologue.is_none(),
                ..shape
            };
            let splits = product.k.div_ceil(1024);
            let buffers = self.buffers.len();
            if self.split_matmul(index, wide, splits, budget).is_ok()
                || self.split_matmul(index, shape, splits, budget).is_ok()
            {
                budget -= self.buffers[buffers];
            }
        }
    }

    /// Split scalar products whose 32×32 output grid cannot occupy the device
    /// into K partitions, as [`crate::kernels::matmul::scalar_partitions`]
    /// chooses. A 64-row product with K = 1024 has 16 workgroups of 32×32,
    /// each walking 32 dependent K stages; partitions give the device
    /// workgroups to switch between while loads are in flight. Input prologues
    /// commute across K partitions and stay fused on the split producer.
    pub(crate) fn split_low_occupancy_scalar_products(&mut self) {
        let mut budget = 32 * 1024 * 1024;
        for index in (0..self.dispatches.len()).rev() {
            let dispatch = &self.dispatches[index];
            if dispatch.use_coop()
                || !dispatch.epilogue_fits_sum_rows()
                || dispatch.schedule_locked
                || dispatch.horizontal_batch >= 2
                || !dispatch.extra_outputs.is_empty()
                || dispatch.workgroups[2] != 1
            {
                continue;
            }
            // A neighbour stage can ride on the SumRows, and a product that
            // must split K keeps it there. This split is a choice, and for
            // the product it was measured on it does not pay: SmolLM2-135M's
            // key projection shares its barrier group with the query
            // projection, which is as deep in K and stays whole, so the
            // group takes as long either way and the split adds a dispatch.
            // Prefill takes 8.60 ms with the rotated product whole and 8.76
            // ms with it split on RTX 5070; 25.41 and 25.32 ms on Arc B570.
            if dispatch
                .matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.neighbour.is_some())
            {
                continue;
            }
            if !matches!(
                dispatch.kernel,
                super::Kernel::Default | super::Kernel::SmallTile
            ) {
                continue;
            }
            let Some(product) = dispatch
                .product()
                .filter(|p| p.weights == super::WeightFormat::F32)
            else {
                continue;
            };
            let Some(splits) =
                crate::kernels::matmul::scalar_partitions(product.m, product.n, product.k)
            else {
                continue;
            };
            let shape = crate::codegen::ScalarMatmulShape {
                tile_size: 32,
                tile_n: 0,
                k_stage: 16,
                interleave_columns: false,
                unroll_k: false,
                vector_fragments: false,
            };
            let buffers = self.buffers.len();
            if self.split_matmul(index, shape, splits, budget).is_ok() {
                budget -= self.buffers[buffers];
            }
        }
    }

    /// Move an unfused cooperative f32 product to the shared-tile native
    /// 16x16 kernel. More than one K partition writes compact M*N partials
    /// that a following SumRows adds up. Preflights before mutating the plan.
    pub(crate) fn tile_native_f32_matmul(
        &mut self,
        index: usize,
        shape: crate::codegen::CooperativeMatmulShape,
        splits: u32,
        max_partial_bytes: usize,
    ) -> Result<(), TuneError> {
        let dispatch = self
            .dispatches
            .get(index)
            .ok_or(TuneError("missing matrix dispatch"))?;
        if dispatch.kernel != super::Kernel::Cooperative
            || dispatch.schedule_locked
            || dispatch.weight_format != super::WeightFormat::F32
            || dispatch.horizontal_batch > 1
            || (splits == 1 && dispatch.matmul_epilogue.is_some())
            || (splits > 1 && !dispatch.epilogue_fits_sum_rows())
            || dispatch.workgroups[2] != 1
            || !dispatch.shader.is_matmul()
        {
            return Err(TuneError(
                "tiled native f32 requires an eligible cooperative product",
            ));
        }
        // Tiled native f32 only supports legacy multiplicative PerRow/PerKCol
        // prologues without an addend.
        if dispatch.matmul_prologue.as_ref().is_some_and(|p| {
            !p.is_simple_multiplicative()
                || matches!(
                    dispatch.shader,
                    ShaderEntry::FusedMatMulAdd
                        | ShaderEntry::FusedMatMulATAdd
                        | ShaderEntry::FusedMatMulBTAdd
                )
        }) {
            return Err(TuneError(
                "tiled native f32 requires a simple multiplicative prologue without addend",
            ));
        }
        let product = dispatch.product().ok_or(TuneError("not a dense product"))?;
        let (m, n, k) = (product.m, product.n, product.k);
        let rows = crate::codegen::CooperativeMatmulShape::ROWS;
        if !shape.fits_dimensions(m, n, k)
            || !(1..=(k / shape.k_stage).min(65535)).contains(&splits)
            || k.checked_add(splits * shape.k_stage).is_none()
            || m / rows > 65535
            || n / shape.columns > 65535
        {
            return Err(TuneError(
                "tiled native f32 needs complete tiles and a K stage per partition",
            ));
        }
        if dispatch.read_buffers().any(|b| b == dispatch.output_buffer) {
            return Err(TuneError(
                "tiled native f32 cannot alias an input with its output",
            ));
        }
        let columns = m.checked_mul(n).ok_or(TuneError("matrix size overflow"))?;
        let binding_fits = |buffer: Option<&BufferRef>, elements: Option<u32>| {
            buffer.zip(elements).is_some_and(|(b, elements)| {
                (elements as usize)
                    .checked_mul(4)
                    .zip(self.buffers.get(b.0 as usize))
                    .is_some_and(|(required, &available)| required <= available)
            })
        };
        if !binding_fits(dispatch.input_buffers.first(), m.checked_mul(k))
            || !binding_fits(dispatch.input_buffers.get(1), n.checked_mul(k))
            || !binding_fits(Some(&dispatch.output_buffer), Some(columns))
            || (product.layout.has_addend()
                && !binding_fits(dispatch.input_buffers.get(2), Some(columns)))
        {
            return Err(TuneError("tiled native f32 binding capacity is too small"));
        }
        let mut producer = dispatch.clone();
        producer.kernel = super::Kernel::CooperativeTiled { shape, splits };
        producer.workgroups = product
            .launch(
                crate::kernels::matmul::Variant::CooperativeTiled(shape),
                splits,
            )
            .workgroups;
        if splits == 1 {
            self.dispatches[index] = producer;
            return Ok(());
        }
        self.splice_k_partials(index, producer, m, n, splits, max_partial_bytes)
    }

    /// Redirect dispatch `index` into a new partial buffer of `splits`
    /// `columns`-element slices and insert its `SumRows` reduction right after.
    pub(crate) fn splice_k_split(
        &mut self,
        index: usize,
        columns: u32,
        splits: u32,
        serial_rows: bool,
        max_partial_bytes: usize,
    ) -> Result<usize, TuneError> {
        let bytes = partial_bytes(columns, splits, serial_rows, max_partial_bytes)?;
        let partial = BufferRef(
            u32::try_from(self.buffers.len()).map_err(|_| TuneError("too many buffers"))?,
        );
        let output = self.dispatches[index].output_buffer;
        let reduction =
            self.dispatches[index].partial_sum(partial, output, columns, splits, serial_rows);
        self.dispatches[index].output_buffer = partial;
        self.buffers.push(bytes);
        self.dispatches.insert(index + 1, reduction);
        Ok(bytes)
    }

    /// Reconfigure an existing `SumRows` reduction reading `partial` to sum
    /// `partitions` slices and grow the partial buffer to at least `bytes`.
    pub(crate) fn update_split_sum_rows(
        &mut self,
        partial: BufferRef,
        partitions: u32,
        bytes: usize,
    ) -> bool {
        if partitions < 2 {
            return false;
        }
        let Some(reduction) = self.dispatches.iter().position(|r| {
            r.shader == ShaderEntry::SumRows
                && r.input_buffers == [partial]
                && r.matmul_epilogue.is_none()
                && r.params.len() == 4
                && r.params[3] == 0
        }) else {
            return false;
        };
        let r = &mut self.dispatches[reduction];
        let serial = partitions <= 16 || r.params[1].div_ceil(32) > 65_535;
        let groups = r.params[1].div_ceil(sum_rows_columns(serial));
        if groups > 65_535 {
            return false;
        }
        r.params[0] = partitions;
        r.params[2] = u32::from(serial);
        r.params[3] = 0;
        r.workgroups = [groups, 1, 1];
        let new_size = self.buffers[partial.0 as usize].max(bytes);
        self.set_buffer_bytes(partial, new_size);
        true
    }

    /// Replace dispatch `index` by `producer`, redirected to a new buffer of
    /// `splits` partial `m * n`-element results, and a `SumRows` of those
    /// partials into the original output. Any non-neighbour `matmul_epilogue`
    /// on `producer` is transferred onto the `SumRows` reduction dispatch.
    fn splice_k_partials(
        &mut self,
        index: usize,
        mut producer: Dispatch,
        mat_m: u32,
        mat_n: u32,
        splits: u32,
        max_partial_bytes: usize,
    ) -> Result<(), TuneError> {
        let columns = mat_m
            .checked_mul(mat_n)
            .ok_or(TuneError("matrix size overflow"))?;
        let bytes = partial_bytes(columns, splits, true, max_partial_bytes)?;
        let partial = BufferRef(
            u32::try_from(self.buffers.len()).map_err(|_| TuneError("too many buffers"))?,
        );
        let dispatch = &self.dispatches[index];
        let mut reduction =
            dispatch.partial_sum(partial, dispatch.output_buffer, columns, splits, true);
        if let Some(epilogue) = producer.matmul_epilogue.take() {
            debug_assert!(epilogue_fits_sum_rows(Some(&epilogue), mat_n));
            reduction.matmul_epilogue = Some(epilogue);
            reduction.params = vec![splits, columns, mat_m, mat_n];
        }
        producer.output_buffer = partial;
        producer.label = format!("{} split-K {splits}", dispatch.label);
        self.buffers.push(bytes);
        self.dispatches
            .splice(index..index + 1, [producer, reduction]);
        Ok(())
    }

    /// Split weight gradients whose grids cannot occupy the device into
    /// reduction partitions: as [`crate::kernels::conv::weight_partitions`]
    /// chooses, or as `options` asks.
    pub(super) fn split_low_occupancy_conv_weights(
        &mut self,
        options: Option<super::ConvWeightSplits>,
    ) {
        if let Some(options) = options {
            assert!(options.reduction_chunk >= 16 && options.reduction_chunk.is_multiple_of(16));
        }
        let budget = options.map_or(DEFAULT_PARTIAL_BYTES, |o| o.max_partial_bytes);
        let mut bytes = 0usize;
        let mut selections = Vec::new();
        for (index, dispatch) in self.dispatches.iter().enumerate() {
            let Some(class) = TuneClass::from_dispatch(dispatch, None).filter(|c| {
                c.shader == ShaderEntry::Conv2dGradWeightGemm
                    && matches!(dispatch.conv_k_tile(), None | Some(16))
                    && dispatch.input_buffers[0] != dispatch.input_buffers[1]
            }) else {
                continue;
            };
            let splits = match options {
                Some(options) => {
                    let groups = dispatch.workgroups[0].saturating_mul(dispatch.workgroups[1]);
                    if groups >= options.workgroup_threshold {
                        continue;
                    }
                    class.k.div_ceil(16).div_ceil(options.reduction_chunk / 16)
                }
                None => match crate::kernels::conv::weight_partitions(class.m, class.n, class.k) {
                    Some(splits) => splits,
                    None => continue,
                },
            };
            if !(2..=65_535).contains(&splits) {
                continue;
            }
            let Some(total) = (class.m as usize)
                .checked_mul(class.n as usize)
                .and_then(|n| n.checked_mul(splits as usize))
                .and_then(|n| n.checked_mul(4))
                .and_then(|n| n.checked_add(bytes))
                .filter(|&n| n <= budget)
            else {
                continue;
            };
            selections.push((index, splits));
            bytes = total;
        }
        if let Err(error) = self.split_conv_weight_gradients(&selections, budget) {
            log::warn!("keeping unsplit convolution gradients: {error}");
        }
    }

    /// Lower one matrix product (with optional addition) to partials + SumRows.
    /// This is a candidate, not a selection: qualify and time the entire sequence.
    pub(crate) fn split_matmul(
        &mut self,
        index: usize,
        shape: crate::codegen::ScalarMatmulShape,
        splits: u32,
        max_partial_bytes: usize,
    ) -> Result<(), TuneError> {
        if !shape.legal() {
            return Err(TuneError("unsupported split-K tile"));
        }
        let dispatch = self
            .dispatches
            .get(index)
            .ok_or(TuneError("missing matrix dispatch"))?;
        let product = dispatch
            .product()
            .filter(|p| {
                matches!(
                    p.weights,
                    super::WeightFormat::F32 | super::WeightFormat::F16
                )
            })
            .ok_or(TuneError("split-K requires a scalar matrix product"))?;
        if dispatch.matmul_prologue.is_some() || dispatch.matmul_epilogue.is_some() {
            let has_gather = dispatch
                .matmul_prologue
                .as_ref()
                .is_some_and(|p| p.gather.is_some());
            if dispatch.use_coop()
                || !dispatch.epilogue_fits_sum_rows()
                || dispatch.schedule_locked
                || dispatch.horizontal_batch >= 2
                || !dispatch.extra_outputs.is_empty()
                || dispatch.workgroups[2] != 1
                || (has_gather
                    && matches!(
                        dispatch.shader,
                        ShaderEntry::MatMulAT | ShaderEntry::FusedMatMulATAdd
                    ))
            {
                return Err(TuneError("split-K requires an eligible scalar product"));
            }
            if dispatch.read_buffers().any(|b| b == dispatch.output_buffer) {
                return Err(TuneError("split-K requires distinct logical bindings"));
            }
            let has_addend = matches!(
                dispatch.shader,
                ShaderEntry::FusedMatMulAdd
                    | ShaderEntry::FusedMatMulATAdd
                    | ShaderEntry::FusedMatMulBTAdd
            );
            let min_inputs = if has_addend { 3 } else { 2 };
            if dispatch.input_buffers.len() < min_inputs {
                return Err(TuneError("split-K missing operand bindings"));
            }
            let fits_bytes = |buf: BufferRef, elems: Option<u32>, elem_bytes: usize| {
                elems
                    .and_then(|e| usize::try_from(e).ok()?.checked_mul(elem_bytes))
                    .zip(self.buffers.get(buf.0 as usize))
                    .is_some_and(|(req, &avail)| req <= avail)
            };
            let b_elem_bytes = if product.weights == super::WeightFormat::F16 {
                2
            } else {
                4
            };
            if (!has_gather
                && !fits_bytes(
                    dispatch.input_buffers[0],
                    product.m.checked_mul(product.k),
                    4,
                ))
                || !fits_bytes(
                    dispatch.input_buffers[1],
                    product.k.checked_mul(product.n),
                    b_elem_bytes,
                )
                || !fits_bytes(dispatch.output_buffer, product.m.checked_mul(product.n), 4)
                || (has_addend
                    && !fits_bytes(
                        dispatch.input_buffers[2],
                        product.m.checked_mul(product.n),
                        4,
                    ))
                || !(2..=0xFFFF).contains(&splits)
                || splits > product.k.div_ceil(shape.k_stage)
                || product.k.checked_add(shape.k_stage - 1).is_none()
                || product.m.div_ceil(shape.rows()) > 0xFFFF
                || product.n.div_ceil(shape.cols()) > 0xFFFF
            {
                return Err(TuneError("illegal split-K dimensions or binding capacity"));
            }
        } else {
            let mut class = TuneClass::from_dispatch(dispatch, None)
                .filter(|c| {
                    c.shader.is_matmul()
                        && matches!(
                            c.weight_format,
                            super::WeightFormat::F32 | super::WeightFormat::F16
                        )
                })
                .ok_or(TuneError("split-K requires a scalar matrix product"))?;
            class.binding_bytes = dispatch.distinct_binding_bytes(&self.buffers)?;
            if !MatmulTile::Scalar(shape).fits(&class)
                || !(2..=0xFFFF).contains(&splits)
                || splits > class.k.div_ceil(shape.k_stage)
                || class.k.checked_add(shape.k_stage - 1).is_none()
                || class.m.div_ceil(shape.rows()) > 0xFFFF
            {
                return Err(TuneError("illegal split-K dimensions or binding capacity"));
            }
        }
        let mut producer = dispatch.clone();
        producer.kernel = super::Kernel::SplitMatmul { shape, splits };
        producer.workgroups = product
            .launch(crate::kernels::matmul::Variant::SplitScalar(shape), splits)
            .workgroups;
        self.splice_k_partials(
            index,
            producer,
            product.m,
            product.n,
            splits,
            max_partial_bytes,
        )
    }

    /// Experimentally lower selected scalar convolution weight gradients to
    /// partials followed by the existing SumRows reduction, before allocating a session.
    ///
    /// Selections are `(dispatch_index, splits)` in this plan's current order.
    /// Preflight every selection before changing anything. The byte cap bounds
    /// the sum of new logical partial capacities, conservatively before aliasing;
    /// the session's ordinary memory preflight still checks actual allocation.
    /// The returned value is this charged sum, not peak memory or tuning scratch.
    ///
    /// This changes reduction order. Callers must qualify numerical behavior and
    /// measure the full sequence; this method neither selects nor qualifies a winner.
    /// The live tile tuner excludes these two-pass entries and cannot swap them.
    pub fn split_conv_weight_gradients(
        &mut self,
        selections: &[(usize, u32)],
        max_partial_bytes: usize,
    ) -> Result<usize, TuneError> {
        let mut selections = selections.to_vec();
        selections.sort_unstable();
        if selections.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(TuneError("duplicate split-K dispatch selection"));
        }
        let mut replacements = Vec::new();
        let mut total_bytes = 0usize;
        for (index, splits) in selections {
            let dispatch = self
                .dispatches
                .get(index)
                .ok_or(TuneError("split-K dispatch index out of range"))?;
            let mut class = TuneClass::from_dispatch(dispatch, None)
                .filter(|class| {
                    class.shader == ShaderEntry::Conv2dGradWeightGemm
                        && matches!(dispatch.conv_k_tile(), None | Some(16))
                })
                .ok_or(TuneError(
                    "split-K requires an unmodified legal scalar weight gradient",
                ))?;
            class.binding_bytes = dispatch.distinct_binding_bytes(&self.buffers)?;
            let tile = MatmulTile::selected(dispatch, None).expect("checked scalar class");
            if !tile.fits(&class) {
                return Err(TuneError("split-K binding capacity is too small"));
            }
            if !(2..=65_535).contains(&splits) || splits > class.k.div_ceil(16) {
                return Err(TuneError(
                    "split-K needs 2..65535 nonempty reduction partitions",
                ));
            }
            let columns = class
                .m
                .checked_mul(class.n)
                .ok_or(TuneError("split-K output index overflow"))?;
            // Every accepted selection keeps the total within the cap.
            // A few partials sum one thread a column: eight row lanes would
            // mostly idle (three chunks took 12.3 µs on 147k columns).
            let serial = splits <= 16;
            let bytes = partial_bytes(columns, splits, serial, max_partial_bytes - total_bytes)?;
            total_bytes += bytes;
            let buffer_index = self
                .buffers
                .len()
                .checked_add(replacements.len())
                .and_then(|index| u32::try_from(index).ok())
                .ok_or(TuneError("split-K buffer index overflow"))?;
            let partial = BufferRef(buffer_index);
            let mut producer = dispatch.clone();
            let mut width = match tile {
                MatmulTile::Tile16 | MatmulTile::SpecializedConv { tile_size: 16, .. } => 16,
                MatmulTile::Tile32 | MatmulTile::SpecializedConv { tile_size: 32, .. } => 32,
                _ => 64,
            };
            // Reduction partitions can fill the device without narrowing the
            // register tile: up to 64 wide where the output covers that tile,
            // otherwise only past the narrowest. Keep wider selections.
            let fill = crate::kernels::conv::register_tile(class.m, class.n, splits, false);
            if fill == 64 && class.m.min(class.n) >= 64 {
                width = 64;
            } else if width == 16 && fill >= 32 {
                width = 32;
            }
            producer.shader = match width {
                16 => ShaderEntry::Conv2dGradWeightGemmSplit16,
                32 => ShaderEntry::Conv2dGradWeightGemmSplitSmall,
                _ => ShaderEntry::Conv2dGradWeightGemmSplit,
            };
            producer.workgroups = [class.n.div_ceil(width), class.m.div_ceil(width), splits];
            producer.output_buffer = partial;
            producer.label = format!("{} split-K partials ({splits})", dispatch.label);
            let reduction =
                dispatch.partial_sum(partial, dispatch.output_buffer, columns, splits, serial);
            replacements.push((index, bytes, producer, reduction));
        }
        self.buffers.extend(replacements.iter().map(|r| r.1));
        for (index, _, producer, reduction) in replacements.into_iter().rev() {
            self.dispatches
                .splice(index..index + 1, [producer, reduction]);
        }
        Ok(total_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Graph;

    #[test]
    fn tiled_native_preflight_and_single_dispatch_tuning() {
        use crate::codegen::{CoopConfig, CooperativeMatmulShape};
        let mut graph = Graph::new();
        let a = graph.input("a", &[128, 256]);
        let b = graph.input("b", &[256, 256]);
        let y = graph.matmul(a, b);
        graph.set_outputs(vec![y]);
        let mut base = super::super::compile(&graph);
        base.dispatches[0].kernel = super::super::Kernel::Cooperative;
        let shape = CooperativeMatmulShape {
            columns: 128,
            k_stage: 16,
            prefetch: false,
        };
        for case in 0..10 {
            let mut plan = base.clone();
            let mut candidate = shape;
            let mut budget = usize::MAX;
            match case {
                0 => candidate.columns = 0,
                1 => candidate.k_stage = 64,
                2 => plan.dispatches[0].params[0] = 96,
                3 => plan.dispatches[0].params[1] = 252,
                4 => plan.dispatches[0].params[2] = 192,
                5 => plan.dispatches[0].schedule_locked = true,
                6 => budget = 128 * 256 * 4 * 4 - 1,
                7 => {
                    let b = plan.dispatches[0].input_buffers[1];
                    plan.buffers[b.0 as usize] -= 4;
                }
                // Four partitions need four K stages.
                8 => plan.dispatches[0].params[1] = 48,
                9 => plan.dispatches[0].output_buffer = plan.dispatches[0].input_buffers[0],
                _ => unreachable!(),
            }
            let before = plan.clone();
            assert!(
                plan.tile_native_f32_matmul(0, candidate, 4, budget)
                    .is_err()
            );
            assert_eq!(plan, before);
        }
        for splits in [1, 4] {
            let mut plan = base.clone();
            plan.tile_native_f32_matmul(0, shape, splits, usize::MAX)
                .unwrap();
            assert_eq!(plan.dispatches[0].workgroups, [2, 2, splits]);
            assert_eq!(plan.output_buffers, base.output_buffers);
            let config = CoopConfig::square(16, false);
            let mut class = TuneClass::from_dispatch(&plan.dispatches[0], Some(&config)).unwrap();
            assert_eq!(class.split_k, splits > 1);
            class.binding_bytes = plan.dispatches[0]
                .input_buffers
                .iter()
                .chain(std::iter::once(&plan.dispatches[0].output_buffer))
                .map(|b| plan.buffers[b.0 as usize])
                .collect();
            let selected = MatmulTile::CooperativeTiled { shape, splits };
            assert!(selected.fits(&class));
            let challengers = class.challengers(selected, Some(&config), &[]);
            if splits == 1 {
                assert_eq!(plan.buffers, base.buffers);
                assert!(
                    challengers
                        .iter()
                        .any(|c| matches!(c, MatmulTile::CooperativeF32 { .. }))
                );
            } else {
                // The SumRows stays: tiles write two to four partitions,
                // as many as the partial buffer holds.
                assert!(
                    challengers
                        .iter()
                        .all(|c| matches!(*c, MatmulTile::CooperativeTiled { splits: 2 | 4, .. }))
                );
                assert!(challengers.contains(&MatmulTile::CooperativeTiled { shape, splits: 2 }));
                assert_eq!(*plan.buffers.last().unwrap(), 128 * 256 * 4 * 4);
                assert_eq!(
                    plan.dispatches[1].input_buffers,
                    [plan.dispatches[0].output_buffer]
                );
                super::super::schedule_dispatches(&mut plan, false, true);
                assert_eq!(plan.groups, [0..1, 1..2]);
            }
            let decoded: ExecutionPlan =
                serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
            assert_eq!(decoded, plan);
        }
    }

    #[test]
    fn tiled_native_f32_covers_transposes_prologues_and_empty_partitions() {
        use super::super::{IndexMap, Kernel, LoadSlot, SlotInput};
        use crate::codegen::CooperativeMatmulShape;
        let gpu = crate::reference::gpu::shared_context();
        if !gpu
            .capabilities()
            .cooperative_matrix
            .f32_shapes
            .contains(&[16, 16, 16])
        {
            return;
        }
        // Each transpose and fusion pairs with one staging shape; the nine
        // pairs visit all eight column, stage and prefetch combinations.
        for index in 0..9 {
            let (transpose, fusion) = (index / 3, index % 3);
            let columns = [64, 128][index % 2];
            let k_stage = [16, 32][(index / 2) % 2];
            let prefetch = (index / 4) % 2 == 1;
            let (m, n, k) = (64usize, 128usize, k_stage as usize * 5);
            let mut graph = Graph::new();
            let a = graph.input("a", &if transpose == 1 { [k, m] } else { [m, k] });
            let b = graph.input("b", &if transpose == 2 { [n, k] } else { [k, n] });
            let y = match transpose {
                1 => graph.matmul_at(a, b),
                2 => graph.matmul_bt(a, b),
                _ => graph.matmul(a, b),
            };
            let y = if fusion == 1 {
                let src = graph.input("src", &[m, n]);
                graph.add(y, src)
            } else {
                y
            };
            graph.set_outputs(vec![y]);
            let mut base = super::super::compile(&crate::optimize::optimize(&graph));
            assert_eq!(base.dispatches.len(), 1);
            base.dispatches[0].kernel = Kernel::Cooperative;
            base.dispatches[0].workgroups = [m as u32 / 32, n as u32 / 32, 1];
            if fusion == 2 {
                let mut inputs = Vec::new();
                for (name, count, map) in [
                    ("row", m, IndexMap::per_row()),
                    ("col", k, IndexMap::per_k_col()),
                ] {
                    let buffer = BufferRef(base.buffers.len() as u32);
                    base.buffers.push(count * 4);
                    base.input_buffers.push((name.to_owned(), buffer));
                    base.dispatches[0].input_buffers.push(buffer);
                    inputs.push(SlotInput { buf: buffer, map });
                }
                base.dispatches[0].matmul_prologue = Some(LoadSlot {
                    inputs,
                    dag: None,
                    gather: None,
                });
            }
            let a: Vec<_> = (0..m * k)
                .map(|i| ((i * 17 % 101) as f32 - 50.0) * 1e-12)
                .collect();
            let b: Vec<_> = (0..k * n)
                .map(|i| ((i * 31 % 97) as f32 - 48.0) * 1e5)
                .collect();
            let src: Vec<_> = (0..m * n)
                .map(|i| ((i * 7 % 31) as f32 - 15.0) * 0.001)
                .collect();
            let row: Vec<_> = (0..m).map(|i| 0.5 + i as f32 * 0.01).collect();
            let col: Vec<_> = (0..k).map(|i| 0.75 + i as f32 * 0.002).collect();
            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut value = if fusion == 1 {
                        f64::from(src[r * n + c])
                    } else {
                        0.0
                    };
                    for j in 0..k {
                        let ai = if transpose == 1 { j * m + r } else { r * k + j };
                        let bi = if transpose == 2 { c * k + j } else { j * n + c };
                        let av = if fusion == 2 {
                            a[ai] * row[r] * col[j]
                        } else {
                            a[ai]
                        };
                        value += f64::from(av) * f64::from(b[bi]);
                    }
                    expected[r * n + c] = value;
                }
            }
            for splits in [1, 4] {
                let shape = CooperativeMatmulShape {
                    columns,
                    k_stage,
                    prefetch,
                };
                let mut plan = base.clone();
                plan.tile_native_f32_matmul(0, shape, splits, usize::MAX)
                    .unwrap();
                let mut session = crate::Session::with_context_opts(
                    plan,
                    gpu.clone(),
                    crate::SessionOptions {
                        coop: crate::CoopPolicy::NativeF32,
                        ..Default::default()
                    },
                );
                session.set_input("a", &a);
                session.set_input("b", &b);
                if fusion == 1 {
                    session.set_input("src", &src);
                }
                if fusion == 2 {
                    session.set_input("row", &row);
                    session.set_input("col", &col);
                }
                session.step();
                session.wait();
                let got = session.read_output(m * n);
                let max_ref = expected.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                let mut error2 = 0.0;
                let mut ref2 = 0.0;
                for (actual, expected) in got.into_iter().zip(&expected) {
                    let error = (f64::from(actual) - expected).abs();
                    assert!(
                        actual.is_finite() && error <= 1e-10 + 3e-5 * max_ref,
                        "{shape:?} transpose={transpose} fusion={fusion} splits={splits}: {actual} != {expected}"
                    );
                    error2 += error * error;
                    ref2 += expected * expected;
                }
                assert!((error2 / ref2).sqrt() <= 1e-5);
            }
        }
    }

    #[test]
    fn opt_in_weight_splits_preserve_defaults_and_respect_budget() {
        let mut graph = Graph::new();
        let x = graph.input("x", &[128 * 3 * 64 * 64]);
        let dy = graph.input("dy", &[128 * 8 * 64 * 64]);
        let dw = graph.conv2d_grad_weight(dy, x, 3, 64, 64, 8, 5, 5, 1, 2, 2);
        graph.set_outputs(vec![dw]);
        let base = super::super::compile(&graph);
        assert_eq!(base.dispatches.len(), 1);
        let capacity = 600 * 1024 * 4;
        for (groups, chunk, budget, expected) in [
            (48, 512, capacity, 2),
            (48, 512, capacity - 1, 1),
            (5, 512, capacity, 1),
            (48, 524288, capacity, 1),
        ] {
            let options = super::super::CompileOptions {
                conv_weight_splits: Some(super::super::ConvWeightSplits {
                    workgroup_threshold: groups,
                    reduction_chunk: chunk,
                    max_partial_bytes: budget,
                }),
                ..Default::default()
            };
            let plan = super::super::compile_with(&graph, &options);
            assert_eq!(plan.dispatches.len(), expected);
            assert_eq!(plan.output_buffers, base.output_buffers);
            if expected == 2 {
                assert_eq!(
                    plan.dispatches[0].shader,
                    ShaderEntry::Conv2dGradWeightGemmSplitSmall
                );
                assert_eq!(plan.dispatches[0].workgroups, [3, 1, 1024]);
                assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumRows);
                assert_eq!(*plan.buffers.last().unwrap(), capacity);
            } else {
                assert_eq!(plan.dispatches, base.dispatches);
            }
        }
    }

    #[test]
    fn split_weight_tiles_account_for_partition_occupancy() {
        for (ci, co, splits, width) in [
            (17u32, 17u32, 63, 16),
            (17, 17, 64, 32),
            (75, 8, 21, 16),
            (75, 8, 22, 32),
            (256, 256, 2, 32),
            (512, 512, 2, 64),
            // A 16-wide grid whose partitions cover the 64-wide tile.
            (147, 64, 86, 64),
        ] {
            let mut graph = Graph::new();
            let x = graph.input("x", &[(ci * 2048) as usize]);
            let dy = graph.input("dy", &[(co * 2048) as usize]);
            let dw = graph.conv2d_grad_weight(dy, x, ci, 1, 2048, co, 1, 1, 1, 0, 0);
            graph.set_outputs(vec![dw]);
            let unsplit = super::super::CompileOptions {
                conv_weight_splits: Some(super::super::ConvWeightSplits {
                    workgroup_threshold: 0,
                    reduction_chunk: 16,
                    max_partial_bytes: 0,
                }),
                ..Default::default()
            };
            let mut plan = super::super::compile_with(&graph, &unsplit);
            let original = plan.clone();
            let bytes = ci as usize * co as usize * splits as usize * 4;
            assert_eq!(
                plan.split_conv_weight_gradients(&[(0, splits)], bytes),
                Ok(bytes)
            );
            let producer = &plan.dispatches[0];
            assert_eq!(
                producer.workgroups,
                [ci.div_ceil(width), co.div_ceil(width), splits]
            );
            assert_eq!(
                producer.shader,
                match width {
                    16 => ShaderEntry::Conv2dGradWeightGemmSplit16,
                    32 => ShaderEntry::Conv2dGradWeightGemmSplitSmall,
                    _ => ShaderEntry::Conv2dGradWeightGemmSplit,
                }
            );
            assert_eq!(producer.params, original.dispatches[0].params);
            assert_eq!(producer.kernel, original.dispatches[0].kernel);
            assert_eq!(producer.input_buffers, original.dispatches[0].input_buffers);
            assert_eq!(plan.output_buffers, original.output_buffers);
        }
    }

    #[test]
    #[ignore = "GPU dense split-K candidate qualification on an idle device"]
    fn dense_split_candidates_preserve_transposition_and_ragged_edges() {
        let gpu = std::sync::Arc::new(
            crate::init_gpu_context_with(crate::GpuOptions::from_env()).unwrap(),
        );
        for case in 0..6 {
            let transpose = case % 3;
            let add = case >= 3;
            let (m, k, n) = (7, 67, 11);
            let mut graph = Graph::new();
            let a = graph.input("a", &if transpose == 1 { [k, m] } else { [m, k] });
            let b = graph.parameter("b", &if transpose == 2 { [n, k] } else { [k, n] });
            let y = match transpose {
                0 => graph.matmul(a, b),
                1 => graph.matmul_at(a, b),
                _ => graph.matmul_bt(a, b),
            };
            let y = if add {
                let c = graph.input("c", &[m, n]);
                graph.add(y, c)
            } else {
                y
            };
            graph.set_outputs(vec![y]);
            let a: Vec<_> = (0..m * k).map(|i| (i as f32 * 0.21).sin()).collect();
            let b: Vec<_> = (0..k * n).map(|i| (i as f32 * 0.13).cos()).collect();
            let mut reference = vec![0.0_f64; m * n];
            for row in 0..m {
                for col in 0..n {
                    reference[row * n + col] = (0..k)
                        .map(|j| {
                            let ai = if transpose == 1 {
                                j * m + row
                            } else {
                                row * k + j
                            };
                            let bi = if transpose == 2 {
                                col * k + j
                            } else {
                                j * n + col
                            };
                            f64::from(a[ai]) * f64::from(b[bi])
                        })
                        .sum::<f64>()
                        + if add { 0.125 } else { 0.0 };
                }
            }
            for (tile_size, tile_n, k_stage, splits, unroll_k) in [
                (32, 0, 8, 3, false),
                (64, 32, 16, 4, true),
                (32, 64, 32, 2, true),
            ] {
                let mut plan = super::super::compile(&crate::optimize::optimize(&graph));
                let shape = crate::codegen::ScalarMatmulShape {
                    tile_size,
                    tile_n,
                    k_stage,
                    interleave_columns: true,
                    unroll_k,
                    vector_fragments: false,
                };
                let before = serde_json::to_value(&plan).unwrap();
                assert!(plan.split_matmul(0, shape, splits, 0).is_err());
                assert_eq!(before, serde_json::to_value(&plan).unwrap());
                plan.split_matmul(0, shape, splits, 1024 * 1024).unwrap();
                assert!(TuneClass::from_dispatch(&plan.dispatches[0], None).is_none());
                let mut session = crate::Session::with_context_opts(
                    plan,
                    gpu.clone(),
                    crate::SessionOptions {
                        coop: crate::CoopPolicy::Disabled,
                        ..Default::default()
                    },
                );
                session.set_input("a", &a);
                session.set_parameter("b", &b);
                if add {
                    session.set_input("c", &vec![0.125; m * n]);
                }
                session.step();
                session.wait();
                for (actual, expected) in session.read_output(m * n).into_iter().zip(&reference) {
                    assert!(
                        actual.is_finite()
                            && (f64::from(actual) - expected).abs() < 2e-5 + 2e-4 * expected.abs(),
                        "{actual} != {expected}"
                    );
                }
            }
        }
    }

    fn plan() -> (ExecutionPlan, usize) {
        let mut graph = Graph::new();
        let x = graph.input("x", &[3 * 3 * 5 * 7]);
        let w = graph.parameter("w", &[5 * 3 * 2 * 3]);
        let y = graph.conv2d(x, w, 3, 3, 5, 7, 5, 2, 3, 1, 0);
        let loss = graph.sum_all(y);
        graph.set_outputs(vec![loss]);
        let plan = super::super::compile(&crate::autodiff::differentiate(&graph));
        let index = plan
            .dispatches
            .iter()
            .position(|d| {
                matches!(
                    d.shader,
                    ShaderEntry::Conv2dGradWeightGemm
                        | ShaderEntry::Conv2dGradWeightGemmSmall
                        | ShaderEntry::Conv2dGradWeightGemm16
                )
            })
            .unwrap();
        (plan, index)
    }

    #[test]
    fn split_sequence_preserves_logical_output_and_provenance() {
        let (mut plan, index) = plan();
        let original = plan.clone();
        let output = original.dispatches[index].output_buffer;
        let bytes = original.buffers[output.0 as usize] * 3;
        assert_eq!(
            plan.split_conv_weight_gradients(&[(index, 3)], bytes),
            Ok(bytes)
        );
        assert_eq!(plan.buffers.len(), original.buffers.len() + 1);
        assert_eq!(plan.buffers.last(), Some(&bytes));
        assert_eq!(plan.dispatches.len(), original.dispatches.len() + 1);
        let a = &plan.dispatches[index];
        let b = &plan.dispatches[index + 1];
        assert_eq!(a.workgroups[2], 3);
        assert_eq!(a.input_buffers, original.dispatches[index].input_buffers);
        assert_eq!(a.params, original.dispatches[index].params);
        assert!(TuneClass::from_dispatch(a, None).is_none());
        assert_eq!(b.shader, ShaderEntry::SumRows);
        assert_eq!(b.input_buffers, [a.output_buffer]);
        assert_eq!(b.output_buffer, output);
        for dispatch in [a, b] {
            assert_eq!(dispatch.origin, original.dispatches[index].origin);
            assert_eq!(
                dispatch.requires_full_precision,
                original.dispatches[index].requires_full_precision
            );
        }
        assert_eq!(plan.node_buffers, original.node_buffers);
        assert_eq!(plan.param_grad_pairs, original.param_grad_pairs);
        assert_eq!(plan.output_buffers, original.output_buffers);
        assert_eq!(plan.loss_buffer, original.loss_buffer);
        let restored: ExecutionPlan =
            serde_json::from_value(serde_json::to_value(&plan).unwrap()).unwrap();
        assert_eq!(restored.dispatches, plan.dispatches);
    }

    fn rejected(mut plan: ExecutionPlan, selections: &[(usize, u32)], cap: usize) {
        let before = serde_json::to_value(&plan).unwrap();
        assert!(plan.split_conv_weight_gradients(selections, cap).is_err());
        assert_eq!(serde_json::to_value(&plan).unwrap(), before);
    }

    #[test]
    fn all_selections_are_checked_before_any_plan_change() {
        let (mut plan, index) = plan();
        let mut second = plan.dispatches[index].clone();
        let size = plan.buffers[second.output_buffer.0 as usize];
        second.output_buffer = BufferRef(plan.buffers.len() as u32);
        plan.buffers.push(size);
        let other = plan.dispatches.len();
        plan.dispatches.push(second);
        for selections in [
            vec![(index, 3), (index, 2)],
            vec![(index, 3), (other, 1)],
            vec![(index, 3), (usize::MAX, 3)],
        ] {
            rejected(plan.clone(), &selections, usize::MAX);
        }
        rejected(plan.clone(), &[(index, 3), (other, 3)], 6 * size - 1);
        let mut reverse = plan.clone();
        assert_eq!(
            plan.split_conv_weight_gradients(&[(index, 3), (other, 3)], 6 * size),
            Ok(6 * size)
        );
        reverse
            .split_conv_weight_gradients(&[(other, 3), (index, 3)], 6 * size)
            .unwrap();
        assert_eq!(
            serde_json::to_value(plan).unwrap(),
            serde_json::to_value(reverse).unwrap()
        );
    }

    #[test]
    fn split_legality_rejects_bad_geometry_capacities_and_modifiers() {
        let (plan, index) = plan();
        for splits in [0, 1, 5, 65_536, u32::MAX] {
            rejected(plan.clone(), &[(index, splits)], usize::MAX);
        }
        rejected(plan.clone(), &[(index, 2)], 0);
        for change in [
            |d: &mut Dispatch| d.kernel = crate::compile::Kernel::Cooperative,
            |d: &mut Dispatch| d.workgroups[2] = 2,
            |d: &mut Dispatch| d.params[6] = 0,
            |d: &mut Dispatch| d.input_buffers[0] = d.output_buffer,
            |d: &mut Dispatch| d.output_buffer = BufferRef(u32::MAX),
        ] {
            let mut changed = plan.clone();
            change(&mut changed.dispatches[index]);
            rejected(changed, &[(index, 2)], usize::MAX);
        }
        let mut small = plan.clone();
        small.buffers[plan.dispatches[index].output_buffer.0 as usize] -= 4;
        rejected(small, &[(index, 2)], usize::MAX);
        let mut unchanged = plan.clone();
        assert_eq!(unchanged.split_conv_weight_gradients(&[], 0), Ok(0));
        assert_eq!(
            serde_json::to_value(unchanged).unwrap(),
            serde_json::to_value(plan).unwrap()
        );
    }

    #[test]
    fn balanced_tile_partitions_cover_uneven_k_without_overflow() {
        for k in [17u32, 31, 32, 33, 41, 60, 65_537, 12_544, u32::MAX - 15] {
            let tiles = k.div_ceil(16);
            for splits in [2, 3, 7, 16, 65_535].into_iter().filter(|&s| s <= tiles) {
                let mut previous = 0u32;
                for split in 0..splits {
                    let per_split = tiles / splits;
                    let extra = tiles % splits;
                    let first = split.checked_mul(per_split).unwrap() + split.min(extra);
                    let last = first + per_split + u32::from(split < extra);
                    let start = first.checked_mul(16).unwrap();
                    let end = last.checked_mul(16).unwrap().min(k);
                    assert_eq!(start, previous);
                    assert!(end > start);
                    previous = end;
                }
                assert_eq!(previous, k);
            }
        }
    }

    #[test]
    fn partial_indices_and_final_reduction_geometry_are_bounded() {
        // Eight row lanes per 32 columns past 16 partials, one thread a
        // column (256 to a workgroup) up to 16.
        for (channels, width, splits, error) in [
            (
                2048,
                1024,
                17,
                "split-K final reduction exceeds portable dispatch limits",
            ),
            (
                4100,
                32,
                2,
                "split-K final reduction exceeds portable dispatch limits",
            ),
            (1024, 1_048_560, 65_535, "split-K partial index overflow"),
        ] {
            let (mut plan, index) = plan();
            let d = &mut plan.dispatches[index];
            d.shader = ShaderEntry::Conv2dGradWeightGemmSmall;
            d.params = vec![1, channels, 1, width, channels, 1, 1, 1, 0, 1, width, 0];
            d.workgroups = [channels.div_ceil(32), channels.div_ceil(32), 1];
            for &buffer in &d.input_buffers {
                plan.buffers[buffer.0 as usize] = channels as usize * width as usize * 4;
            }
            plan.buffers[d.output_buffer.0 as usize] = channels as usize * channels as usize * 4;
            let before = serde_json::to_value(&plan).unwrap();
            assert_eq!(
                plan.split_conv_weight_gradients(&[(index, splits)], usize::MAX),
                Err(TuneError(error))
            );
            assert_eq!(serde_json::to_value(&plan).unwrap(), before);
        }
    }

    #[test]
    fn split_long_scalar_products_preserves_embedding_prologue() {
        let mut g = crate::Graph::new();
        let ids = g.input_u32("ids", &[64]);
        let table = g.parameter("table", &[2, 49_152]);
        let w = g.parameter("w", &[49_152, 576]);
        let emb = g.embedding(ids, table);
        let y = g.matmul(emb, w);
        g.set_outputs(vec![y]);

        let mut plan = crate::compile::compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert!(plan.dispatches[0].matmul_prologue.is_some());
        plan.split_long_scalar_products();
        assert_eq!(plan.dispatches.len(), 2);
        assert!(matches!(
            plan.dispatches[0].kernel,
            crate::compile::Kernel::SplitMatmul { splits: 48, .. }
        ));
        assert!(
            plan.dispatches[0].matmul_prologue.is_some(),
            "split producer must keep its fused Embedding prologue"
        );
        assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumRows);
    }

    #[test]
    fn split_low_occupancy_scalar_products_preserves_paired_slice_prologue() {
        let mut g = crate::Graph::new();
        let x = g.input("x", &[64, 3072]);
        let act = g.swiglu_concat(x);
        let w = g.parameter("w", &[1536, 576]);
        let y = g.matmul(act, w);
        g.set_outputs(vec![y]);

        let mut plan = crate::compile::compile(&g);
        assert_eq!(plan.dispatches.len(), 1);
        assert!(plan.dispatches[0].matmul_prologue.is_some());
        plan.split_low_occupancy_scalar_products();
        assert_eq!(plan.dispatches.len(), 2);
        assert!(matches!(
            plan.dispatches[0].kernel,
            crate::compile::Kernel::SplitMatmul { splits, .. } if splits >= 2
        ));
        assert!(
            plan.dispatches[0].matmul_prologue.is_some(),
            "low-occupancy split producer must keep its fused PairedSlice prologue"
        );
        assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumRows);
    }

    #[test]
    fn split_k_carries_rope_on_sum_rows_where_it_splits() {
        let rotates = |d: &Dispatch| {
            d.matmul_epilogue
                .as_ref()
                .is_some_and(|e| e.neighbour.is_some())
        };
        let rotated_product = |m: usize, k: usize, n: usize| {
            let mut g = crate::Graph::new();
            let x = g.input("x", &[m, k]);
            let w = g.parameter("w", &[k, n]);
            let y = g.matmul(x, w);
            let y = g.rope(y, 10000.0, 64);
            g.set_outputs(vec![y]);
            let plan = crate::compile::compile(&g);
            assert_eq!(plan.dispatches.len(), 1);
            assert!(rotates(&plan.dispatches[0]));
            plan
        };
        let assert_split = |plan: &ExecutionPlan| {
            plan.validate().expect("split plan is valid");
            assert_eq!(plan.dispatches.len(), 2);
            assert!(matches!(
                plan.dispatches[0].kernel,
                crate::compile::Kernel::SplitMatmul { splits, .. } if splits >= 2
            ));
            assert!(
                plan.dispatches[0].matmul_epilogue.is_none(),
                "the partial products are rotated only after they are summed"
            );
            assert_eq!(plan.dispatches[1].shader, ShaderEntry::SumRows);
            assert!(rotates(&plan.dispatches[1]));
        };

        // A long reduction has to split, and keeps the rotation.
        let mut long = rotated_product(8, 8192, 128);
        long.split_long_scalar_products();
        assert_split(&long);

        // SmolLM2-135M's key projection at prefill. Splitting it for
        // occupancy is left alone, and a caller that asks gets the same form.
        let mut prefill = rotated_product(128, 576, 192);
        prefill.split_low_occupancy_scalar_products();
        assert_eq!(prefill.dispatches.len(), 1);
        let shape = crate::codegen::ScalarMatmulShape {
            tile_size: 32,
            tile_n: 0,
            k_stage: 16,
            interleave_columns: false,
            unroll_k: false,
            vector_fragments: false,
        };
        prefill
            .split_matmul(0, shape, 4, 32 << 20)
            .expect("the rotated product can split K");
        assert_split(&prefill);
    }

    #[test]
    fn neighbour_stage_needs_whole_column_groups_on_sum_rows() {
        let stage = |paired| crate::compile::MatMulEpilogue {
            dag: crate::schedule::PointwiseDAG {
                n_inputs: 1,
                ops: vec![crate::schedule::Pw::LoadInput(0)],
                output: 0,
            },
            inputs: vec![],
            neighbour: Some(crate::compile::NeighbourStage::RoPE {
                head_dim: 64,
                theta_bits: 10000.0f32.to_bits(),
                position: crate::compile::RoPEPosition::Static { pos_offset: 0 },
                inverse: false,
            }),
            scatter: None,
            paired,
        };
        assert!(epilogue_fits_sum_rows(Some(&stage(None)), 192));
        assert!(!epilogue_fits_sum_rows(Some(&stage(None)), 96));
        assert!(epilogue_fits_sum_rows(None, 96));
    }
}
