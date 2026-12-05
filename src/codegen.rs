//! Shader codegen via WGSL templates.
//!
//! Shaders are written as `.wgsl` files in `src/shaders/`. The `preprocess()`
//! helper performs `$VAR` substitution for parameterized shaders, and Blade
//! parses the resulting source when it creates a shader.

use crate::compile::WeightFormat;

mod coop_tiled;
mod cooperative;
mod matrix_types;
pub(crate) mod winograd;
mod workgroup;
pub use coop_tiled::{CooperativeMatmulShape, generate_tiled_coop_matmul};
pub use matrix_types::MatrixTypes;
pub(crate) use workgroup::{
    ConvProduct, conv_product_tile, conv_tile, conv_tile_for, generate_workgroup_matmul_for_device,
    native_subgroup_shape, subgroup_kernel_width,
};
pub use workgroup::{WorkgroupMatmulShape, generate_workgroup_matmul};

/// Forward attention staging and lane layout, independent of the EPT cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FlashAttentionShape {
    pub threads: u32,
    pub keys: u32,
    pub interleave: bool,
}

impl Default for FlashAttentionShape {
    fn default() -> Self {
        Self {
            threads: 256,
            keys: 8,
            interleave: false,
        }
    }
}

impl FlashAttentionShape {
    pub(crate) fn fit_shared_memory(&mut self, head_dim: u32, bytes: u32) {
        if bytes == 0 {
            return;
        }
        while self.keys > 1 && self.shared_bytes(head_dim) > u64::from(bytes) {
            self.keys /= 2;
        }
        assert!(
            self.shared_bytes(head_dim) <= u64::from(bytes),
            "attention staging exceeds device shared memory"
        );
    }

    pub(crate) fn shared_bytes(self, head_dim: u32) -> u64 {
        let (keys, threads, head_dim) = (
            u64::from(self.keys),
            u64::from(self.threads),
            u64::from(head_dim),
        );
        4 * (2 * keys * head_dim + keys * threads + threads)
    }
}

/// How a K-split GEMV combines the per-lane partial sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum GemvReduction {
    /// Halving tree through workgroup memory, one `workgroupBarrier` per
    /// level. Portable and the historical default.
    Tree,
    /// One `subgroupAdd` per wave, then a single partial per wave through
    /// workgroup memory. The wave-wide add replaces `log2(wave)` tree levels
    /// and their barriers, so the wider the wave the more it removes — six
    /// levels on AMD's 64-wide wave against five on a 32-wide one.
    ///
    /// Subgroup IDs/counts index the partials without assuming a width or a
    /// mapping from local lanes. A one-subgroup workgroup needs no barrier.
    Subgroup,
}

/// Workgroup geometry and reduction style for the K-split GEMV family.
///
/// Plain, fused-add, reduced-storage and RMSNorm-folded kernels share the
/// width/reduction generator. Dense transposed-B kernels also share row
/// grouping. The winner depends on both device and shape; `Session::tune_with`
/// measures the alternatives without changing the arithmetic or bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GemvShape {
    /// K-reduction lanes per column group: 32, 64, 128 or 256.
    pub threads: u32,
    pub reduction: GemvReduction,
    /// Contiguous rows of transposed B per workgroup: 1, 2 or 4.
    /// Applies only to transposed B.
    #[serde(default = "GemvShape::one_row")]
    pub bt_rows: u32,
    /// Groups of four adjacent output columns in a forward workgroup: 1, 2,
    /// 4 or 8. Grouped columns use the tree reduction and at most 256 total
    /// threads.
    #[serde(default = "GemvShape::one_row")]
    pub column_groups: u32,
}

impl GemvShape {
    /// Widths a K-split GEMV can be generated at.
    pub const WIDTHS: [u32; 4] = [32, 64, 128, 256];
    /// Contiguous row groups supported by the transposed-B GEMV source.
    pub const BT_ROWS: [u32; 3] = [1, 2, 4];

    fn one_row() -> u32 {
        1
    }

    pub(crate) fn for_group(mut self, group: ShaderGroup) -> Self {
        self.validate();
        if !matches!(
            group,
            ShaderGroup::MatMulGemvBT | ShaderGroup::MatMulGemvBTAdd
        ) {
            self.bt_rows = 1;
        } else {
            self.column_groups = 1;
        }
        self
    }

    /// The shape a group is generated with when nothing has chosen one.
    ///
    /// Every GEMV kernel is written at the width that suits its own access
    /// pattern — the non-transposed forms wide enough to hide DRAM latency at
    /// M=1, the transposed forms narrow enough to stay coalesced — so the
    /// default is per group rather than one number.
    ///
    /// [`crate::compile::CompileOptions::gemv_shape`] replaces it, and
    /// measurement challenges whichever is in force.
    pub(crate) fn initial(group: ShaderGroup) -> Self {
        let threads = match group {
            ShaderGroup::MatMulGemv | ShaderGroup::MatMulGemvAdd => 256,
            ShaderGroup::MatMulGemvBT | ShaderGroup::MatMulGemvBTAdd => 32,
            _ => panic!("{group:?} is not a GEMV group"),
        };
        Self {
            threads,
            reduction: GemvReduction::Tree,
            bt_rows: 1,
            column_groups: 1,
        }
    }

    pub(crate) fn valid_columns(self) -> bool {
        self.column_groups == 1
            || (matches!(self.column_groups, 2 | 4 | 8)
                && self.reduction == GemvReduction::Tree
                && self.threads <= 256 / self.column_groups)
    }

    /// Reject geometry no GEMV source can be generated at.
    pub(crate) fn validate(self) {
        assert!(self.valid_columns(), "unsupported GEMV column grouping");
        assert!(
            Self::WIDTHS.contains(&self.threads),
            "GEMV workgroup width must be one of {:?}, got {}",
            Self::WIDTHS,
            self.threads
        );
        assert!(
            Self::BT_ROWS.contains(&self.bt_rows),
            "unsupported GEMV row count"
        );
    }
}

/// Configuration for cooperative matrix tile size and precision.
///
/// Derived from `blade_graphics::CooperativeMatrix` capabilities at runtime.
/// Determines which shader variant is generated for coop matmul.
#[derive(Clone, Copy, Debug)]
pub struct CoopConfig {
    /// Cooperative matrix tile column/K dimension (`8` for Apple Silicon /
    /// lavapipe `8×8×8`, `16` for NVIDIA / RDNA3 `16×16×16` and Intel Xe2
    /// rectangular `8×16×16`).
    pub tile_size: u32,
    /// Cooperative matrix tile row dimension (`8` for Intel Xe2 `8×16×16` and
    /// `8×8×8`; `16` for `16×16×16`; `0` aliases `tile_size`).
    pub tile_rows: u32,
    /// Use f16 input with f32 accumulators when true, or all-f32 when false.
    pub use_f16_input: bool,
}

impl PartialEq for CoopConfig {
    fn eq(&self, other: &Self) -> bool {
        self.tile_size == other.tile_size
            && self.tile_rows() == other.tile_rows()
            && self.use_f16_input == other.use_f16_input
    }
}

impl Eq for CoopConfig {}

impl std::hash::Hash for CoopConfig {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.tile_size.hash(state);
        self.tile_rows().hash(state);
        self.use_f16_input.hash(state);
    }
}

impl CoopConfig {
    /// Construct a square `[tile_size, tile_size, tile_size]` configuration.
    pub const fn square(tile_size: u32, use_f16_input: bool) -> Self {
        Self {
            tile_size,
            tile_rows: tile_size,
            use_f16_input,
        }
    }

    /// Construct from a native hardware cooperative matrix shape `[m, n, k]`
    /// (with `n == k`).
    ///
    /// # Panics
    ///
    /// Panics if `shape[0] == 0`, `shape[1] == 0`, or `shape[1] != shape[2]`.
    pub const fn from_shape(shape: [u32; 3], use_f16_input: bool) -> Self {
        assert!(shape[0] > 0, "cooperative tile rows must be non-zero");
        assert!(shape[1] > 0, "cooperative tile size must be non-zero");
        assert!(
            shape[1] == shape[2],
            "CoopConfig::from_shape requires square N == K hardware tile dimensions"
        );
        Self {
            tile_size: shape[1],
            tile_rows: shape[0],
            use_f16_input,
        }
    }

    /// Effective cooperative matrix tile row dimension.
    pub const fn tile_rows(&self) -> u32 {
        if self.tile_rows == 0 {
            self.tile_size
        } else {
            self.tile_rows
        }
    }

    /// Native hardware cooperative matrix shape `[m, n, k]`.
    pub const fn native_shape(&self) -> [u32; 3] {
        [self.tile_rows(), self.tile_size, self.tile_size]
    }

    /// Output tile per workgroup = 2 × tile_size (2×2 subgroup grid; for
    /// rectangular `8×16×16`, each subgroup stacks 2×1 tiles for the same
    /// 32×32 workgroup tile).
    pub fn output_tile(&self) -> u32 {
        2 * self.tile_size
    }

    /// Dense f32 8x8 cooperative matrices use four independent SIMD groups,
    /// each computing a 16x16 quadrant of a 32x32 workgroup tile.
    /// Convolution retains its separately generated two-by-two layout.
    pub fn matmul_output_tile(&self) -> u32 {
        if self.tile_size == 8 && !self.use_f16_input {
            32
        } else {
            self.output_tile()
        }
    }

    /// Column tile width for dense cooperative matmul. Widens from 32 to 64
    /// on `subgroup_kernel` targets (`16×16` / `8×16×16`) when a fused
    /// `PairwiseStage::RoPE` has `head_dim == 64`, keeping standard 64-dim
    /// Transformer Q/K prefill projections on the cooperative path while
    /// staying under the 16 KiB portable workgroup-memory limit.
    pub fn matmul_output_tile_cols(&self, pairwise_head_dim: Option<u32>) -> u32 {
        let base = self.matmul_output_tile();
        if pairwise_head_dim == Some(64)
            && base == 32
            && !(self.tile_size == 8 && !self.use_f16_input)
        {
            64
        } else {
            base
        }
    }
}

/// Replace `$VAR` occurrences in `source` with the corresponding values.
/// Replacements run in order: insert fragments before filling their slots.
fn preprocess(source: &str, vars: &[(&str, &str)]) -> String {
    let mut s = source.to_string();
    for &(key, val) in vars {
        s = s.replace(key, val);
    }
    s
}

/// Named fragments in WGSL templates are delimited by `// @section NAME`.
fn template_section<'a>(source: &'a str, name: &str) -> &'a str {
    let marker = format!("// @section {name}\n");
    let (_, rest) = source
        .split_once(&marker)
        .unwrap_or_else(|| panic!("missing shader template section: {name}"));
    rest.split_once("// @section ")
        .map_or(rest, |(section, _)| section)
}

/// Explicit subgroup-size metadata for pipelines that rely on full subgroups
/// at a known workgroup geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubgroupRequirement {
    /// Subgroup width the kernel was specialized for, or `0` to request the
    /// device's reported `caps.subgroup_size`.
    pub size: u32,
    /// Entry-point `@workgroup_size(x, y, z)`.
    pub workgroup_size: [u32; 3],
}

/// Generated WGSL source and its diagnostic name.
pub struct ShaderModule {
    /// Parsed only in unit-test builds so validation tests can inspect the IR.
    #[cfg(test)]
    pub(crate) module: naga::Module,
    pub source: String,
    pub hint: &'static str,
    pub subgroup: Option<SubgroupRequirement>,
}

impl ShaderModule {
    pub(crate) fn new(source: &str) -> Self {
        Self::with_hint(source.to_owned(), "")
    }

    pub(crate) fn with_hint(source: String, hint: &'static str) -> Self {
        Self {
            #[cfg(test)]
            module: parse_source(&source).unwrap_or_else(|error| {
                panic!("generated {hint} WGSL failed to parse:\n{error}\n---\n{source}")
            }),
            source,
            hint,
            subgroup: None,
        }
    }

    pub(crate) fn with_subgroup(mut self, size: u32, workgroup_size: [u32; 3]) -> Self {
        self.subgroup = Some(SubgroupRequirement {
            size,
            workgroup_size,
        });
        self
    }

    /// Dump WGSL source into the configured directory.
    pub fn dump(&self, dir: &str) {
        let hint = if self.hint.is_empty() {
            "shader"
        } else {
            self.hint
        };

        let _ = std::fs::create_dir_all(dir);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&self.source, &mut hasher);
        let h = std::hash::Hasher::finish(&hasher);
        let path = std::path::Path::new(&dir).join(format!("{hint}_{h:x}.wgsl"));
        let _ = std::fs::write(path, self.source.as_bytes());
    }
}

pub(crate) fn generate_winograd_output(add: bool) -> ShaderModule {
    generate_winograd_output_with_epilogue(add, None)
}

pub(crate) fn generate_winograd_output_with_epilogue(
    add: bool,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    let hooks = include_str!("shaders/hook_defaults.wgsl");
    let add_expr = if add { " + residual[index]" } else { "" };
    let epi_decl = if let Some(epi) = epilogue {
        let (decls, body) = matmul_epilogue_to_wgsl(epi);
        let out_idx_expr = output_scatter_expr(
            epi.scatter.as_ref(),
            "idx",
            "n * params.out_channels * params.out_h * params.out_w",
            "row",
            "col",
            "params.out_channels",
        );
        format!(
            "{decls}\n\
             fn store_pixel(n: u32, co: u32, oh: u32, ow: u32, index: u32, val_in: f32) {{\n\
                 let col = oh * params.out_w + ow;\n\
                 let idx = index;\n\
                 let row = co;\n\
                 let batch_row = n * params.out_channels + co;\n\
                 let out_idx = {out_idx_expr};\n\
                 var val = val_in{add_expr};\n\
                 {body}\n\
                 dst[out_idx] = val;\n\
             }}"
        )
    } else if add {
        template_section(hooks, "winograd_store_add")
            .trim()
            .to_string()
    } else {
        template_section(hooks, "winograd_store").trim().to_string()
    };
    ShaderModule::new(&preprocess(
        include_str!("shaders/winograd_output_transform.wgsl"),
        &[
            (
                "$ADD_DECL",
                if add {
                    "var<storage> residual: array<f32>;"
                } else {
                    ""
                },
            ),
            ("$EPILOGUE_DECL", &epi_decl),
        ],
    ))
}

#[cfg(test)]
fn parse_source(source: &str) -> Result<naga::Module, naga::front::wgsl::ParseError> {
    naga::front::wgsl::parse_str(source)
}

/// WGSL expression giving the flat destination element offset for an optional
/// scatter [`crate::compile::IndexMap`].
pub(crate) fn output_scatter_expr(
    scatter: Option<&crate::compile::IndexMap>,
    idx: &str,
    c_base: &str,
    row: &str,
    col: &str,
    m: &str,
) -> String {
    let Some(map) = scatter else {
        return idx.to_string();
    };
    assert!(
        map.cache_write_rows().is_none(),
        "CacheWriteRow is handled by GEMV template slots"
    );
    let env = crate::compile::slot::CoordEnv {
        flat: idx,
        plane_base: c_base,
        row,
        col,
        m,
        ..crate::compile::slot::CoordEnv::STORE_DEFAULT
    };
    map.emit_wgsl(&env)
}

/// Emit typed WGSL load/store hook functions for K-split GEMV templates:
///
/// - `fn load_a(tc: u32) -> f32` (used by forward/int-dot loops and norm prologues)
/// - `fn load_a4(kk_v4: u32) -> vec4<f32>` (when `transposed` is true)
/// - `fn store_c4(col4: u32, val_in: vec4<f32>)` (when `transposed` is false)
/// - `fn store_c(col: u32, val_in: f32)` (when `transposed` is true)
///
/// Passing logical coordinates and accumulators explicitly avoids statement
/// splicing and variable-shadowing bugs (such as `bt_rows > 1` addends).
fn gemv_hook_decls(
    transposed: bool,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> String {
    let hooks = include_str!("shaders/hook_defaults.wgsl");
    let epi_uses_erf = epilogue.is_some_and(|e| !e.is_identity_dag() && e.dag.uses_erf());
    let mut decls = String::new();

    if let Some(pro) = prologue {
        let gemv_env = crate::compile::slot::CoordEnv {
            row: "0u",
            k: "tc",
            flat: "tc",
            k_dim: "params.k",
            indirection_buf: "gather_idx_buf",
            ..crate::compile::slot::CoordEnv::STORE_DEFAULT
        };
        let mut factor_exprs = Vec::with_capacity(pro.inputs.len());
        for (i, inp) in pro.inputs.iter().enumerate() {
            let name = format!("prologue_buf_{i}");
            decls.push_str(&format!("var<storage> {name}: array<f32>;\n"));
            factor_exprs.push(format!("{name}[{}]", inp.map.emit_wgsl(&gemv_env)));
        }
        if let Some(ref gather) = pro.gather {
            decls.push_str(&input_gather_elem_decl(gather));
            decls.push('\n');
        }
        if !epi_uses_erf
            && pro
                .dag
                .as_ref()
                .is_some_and(crate::schedule::PointwiseDAG::uses_erf)
        {
            decls.push_str(crate::schedule::ERF_WGSL.trim_end());
            decls.push('\n');
        }
        let load_raw = if pro.gather.is_some() {
            "var a_val = gather_a_elem(0u, tc);"
        } else {
            "var a_val = matrix_a[tc];"
        };
        let paired_expr = pro.gather.as_ref().and_then(|g| {
            g.paired_offset
                .map(|offset| g.map.with_added_base(offset).emit_wgsl(&gemv_env))
        });
        let apply_body = if let Some(ref dag) = pro.dag {
            let expected_inputs = if paired_expr.is_some() { 2 } else { 1 } + factor_exprs.len();
            assert_eq!(
                dag.n_inputs as usize, expected_inputs,
                "GEMV prologue DAG input count ({}) must equal {expected_inputs}",
                dag.n_inputs,
            );
            let body = dag.emit_body(|idx| {
                if idx == 0 {
                    "a_val".to_string()
                } else if let Some(ref second_idx) = paired_expr {
                    if idx == 1 {
                        format!("matrix_a[{second_idx}]")
                    } else {
                        factor_exprs[(idx - 2) as usize].clone()
                    }
                } else {
                    factor_exprs[(idx - 1) as usize].clone()
                }
            });
            format!("{}\na_val = v{};", body.trim_end(), dag.output)
        } else if !factor_exprs.is_empty() {
            format!("a_val = a_val * {};", factor_exprs.join(" * "))
        } else {
            String::new()
        };
        decls.push_str(&format!(
            "fn load_a(tc: u32) -> f32 {{\n\
                 {load_raw}\n\
                 {apply_body}\n\
                 return a_val;\n\
             }}\n"
        ));
        if transposed {
            decls.push_str(template_section(hooks, "gemv_load_a4_from_scalar"));
        }
    } else if transposed {
        decls.push_str(template_section(hooks, "gemv_load_bt"));
    } else {
        decls.push_str(template_section(hooks, "gemv_load_fwd"));
    }

    let Some(epi) = epilogue else {
        if transposed {
            decls.push_str(template_section(hooks, "gemv_store_bt").trim_end());
        } else {
            decls.push_str(template_section(hooks, "gemv_store_fwd").trim_end());
        }
        return decls;
    };

    let cache_rows = epi.scatter.as_ref().map(|scatter| {
        scatter
            .cache_write_rows()
            .unwrap_or_else(|| panic!("unsupported GEMV output scatter: {scatter:?}"))
    });
    let is_identity = epi.inputs.is_empty() && epi.is_identity_dag();
    let (epi_decl, epi_body) = if is_identity {
        (String::new(), String::new())
    } else {
        matmul_epilogue_to_wgsl(epi)
    };

    if !epi_decl.is_empty() {
        decls.push_str(&epi_decl);
        decls.push('\n');
    }
    if cache_rows.is_some() {
        decls.push_str("var<storage> scatter_pos_buf: array<u32>;\n");
    }

    if transposed {
        if is_identity {
            decls.push_str(template_section(hooks, "gemv_store_bt").trim_end());
        } else {
            decls.push_str(&format!(
                "fn store_c(col: u32, val_in: f32) {{\n\
                     var val = val_in;\n\
                     let row = 0u;\n\
                     let batch_row = 0u;\n\
                     let idx = col;\n\
                     let out_idx = col;\n\
                     {epi_body}\n\
                     matrix_c[col] = val;\n\
                 }}"
            ));
        }
    } else {
        let store_stmt = if let Some(rows) = cache_rows {
            format!(
                "let scatter_row = scatter_pos_buf[0]; if scatter_row < {rows}u {{ matrix_c[scatter_row * (params.n / 4u) + col4] = gemv_v; }}"
            )
        } else {
            "matrix_c[col4] = gemv_v;".to_string()
        };
        if is_identity {
            decls.push_str(&format!(
                "fn store_c4(col4: u32, val_in: vec4<f32>) {{\n\
                     let gemv_v = val_in;\n\
                     {store_stmt}\n\
                 }}"
            ));
        } else {
            decls.push_str(&format!(
                "fn store_c4(col4: u32, val_in: vec4<f32>) {{\n\
                     var gemv_v = val_in;\n\
                     for (var epi_lane = 0u; epi_lane < 4u; epi_lane++) {{\n\
                         let row = 0u;\n\
                         let batch_row = 0u;\n\
                         let col = col4 * 4u + epi_lane;\n\
                         let idx = col;\n\
                         let out_idx = col;\n\
                         var val = gemv_v[epi_lane];\n\
                         {epi_body}\n\
                         gemv_v[epi_lane] = val;\n\
                     }}\n\
                     {store_stmt}\n\
                 }}"
            ));
        }
    }
    decls
}

/// WGSL helper metadata for a [`crate::compile::NeighbourStage::RoPE`]:
/// returns `(head_dim, theta_wgsl_expr, pos_wgsl_expr, inverse)`.
pub(crate) fn pairwise_rope_exprs(
    stage: &crate::compile::NeighbourStage,
    row_expr: &str,
) -> (u32, String, String, bool) {
    use crate::compile::{NeighbourStage, RoPEPosition};
    match *stage {
        NeighbourStage::RoPE {
            head_dim,
            theta_bits,
            ref position,
            inverse,
        } => {
            let theta = format!("bitcast<f32>({theta_bits:#x}u)");
            let pos = match *position {
                RoPEPosition::Static { pos_offset: 0 } => row_expr.to_string(),
                RoPEPosition::Static { pos_offset } => {
                    format!("({row_expr} + {pos_offset}u)")
                }
                RoPEPosition::DynamicOffset { pos_offset: 0, .. } => {
                    format!("({row_expr} + pairwise_pos_buf[0])")
                }
                RoPEPosition::DynamicOffset { pos_offset, .. } => {
                    format!("({row_expr} + {pos_offset}u + pairwise_pos_buf[0])")
                }
                RoPEPosition::PerRow { .. } => format!("pairwise_pos_buf[{row_expr}]"),
            };
            (head_dim, theta, pos, inverse)
        }
    }
}

/// Emit WGSL declarations and body for a contraction [`crate::compile::StoreSlot`].
///
/// The DAG's `LoadInput(0)` maps to `val` (the contraction accumulator).
/// `LoadInput(1+)` maps to `epi_buf_{n}` indexed by its canonical
/// [`crate::compile::IndexMap`].
pub fn matmul_epilogue_to_wgsl(epi: &crate::compile::MatMulEpilogue) -> (String, String) {
    matmul_epilogue_to_wgsl_with_env(epi, &crate::compile::slot::CoordEnv::STORE_DEFAULT)
}

pub(crate) fn matmul_epilogue_decls_horizontal(
    epi: &crate::compile::MatMulEpilogue,
    horizontal: bool,
    epilogue_slices: u32,
) -> String {
    let mut decls = Vec::new();
    if !horizontal {
        for i in 0..epi.inputs.len() {
            decls.push(format!("var<storage> epi_buf_{i}: array<f32>;"));
        }
    } else {
        for copy in 0..epilogue_slices {
            for i in 0..epi.inputs.len() {
                decls.push(format!("var<storage> epi_buf_{i}_s{copy}: array<f32>;"));
            }
        }
    }
    if epi.neighbour_pos_buf().is_some() {
        decls.push("var<storage> pairwise_pos_buf: array<u32>;".to_string());
    }
    if epi.dag.uses_erf() || epi.paired.as_ref().is_some_and(|p| p.dag.uses_erf()) {
        decls.push(crate::schedule::ERF_WGSL.trim_end().to_string());
    }
    decls.join("\n")
}

pub(crate) fn matmul_epilogue_body_with_suffix(
    epi: &crate::compile::MatMulEpilogue,
    env: &crate::compile::slot::CoordEnv<'_>,
    slice_suffix: &str,
) -> String {
    emit_store_dag_body(&epi.dag, &epi.inputs, env, slice_suffix)
}

pub(crate) fn matmul_epilogue_paired_body_with_suffix(
    epi: &crate::compile::MatMulEpilogue,
    env: &crate::compile::slot::CoordEnv<'_>,
    slice_suffix: &str,
) -> Option<(String, u32)> {
    let paired = epi.paired.as_ref()?;
    Some((
        emit_store_dag_body(&paired.dag, &epi.inputs, env, slice_suffix),
        paired.offset,
    ))
}

fn emit_store_dag_body(
    dag: &crate::schedule::PointwiseDAG,
    inputs: &[crate::compile::SlotInput],
    env: &crate::compile::slot::CoordEnv<'_>,
    slice_suffix: &str,
) -> String {
    let body = dag.emit_body(|idx| {
        if idx == 0 {
            "val".to_string()
        } else {
            let inp = &inputs[(idx - 1) as usize];
            format!(
                "epi_buf_{}{slice_suffix}[{}]",
                idx - 1,
                inp.map.emit_wgsl(env)
            )
        }
    });
    // The DAG body emits `let v0 = ...; let v1 = ...; ...`. We need to
    // assign the final value back to `val`.
    let assign = format!("val = v{};", dag.output);
    format!("{}\n                {}", body.trim_end(), assign)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HoistScope {
    /// Independent of both row and col (e.g. scalar or batch-only constant).
    Uniform,
    /// Depends on row/batch_row only (e.g. per-channel conv bias).
    PerRow,
    /// Depends on col only (e.g. per-column matmul bias).
    PerCol,
    /// Depends on both row and col (e.g. residual/flat/scattered) or has indirection.
    PerElement,
}

fn classify_store_input_hoist<B>(map: &crate::compile::IndexMap<B>) -> HoistScope {
    use crate::compile::Coord;
    if map.indirection.is_some() {
        return HoistScope::PerElement;
    }
    let mut uses_row = false;
    let mut uses_col = false;
    for t in &map.terms {
        match t.coord {
            Coord::Row | Coord::BatchRow => uses_row = true,
            Coord::Col => uses_col = true,
            Coord::Flat | Coord::ScatteredFlat | Coord::K | Coord::InH | Coord::InW => {
                return HoistScope::PerElement;
            }
            Coord::Batch | Coord::PlaneBase => {}
        }
    }
    match (uses_row, uses_col) {
        (false, false) => HoistScope::Uniform,
        (true, false) => HoistScope::PerRow,
        (false, true) => HoistScope::PerCol,
        (true, true) => HoistScope::PerElement,
    }
}

fn emit_store_dag_body_hoisted(
    dag: &crate::schedule::PointwiseDAG,
    inputs: &[crate::compile::SlotInput],
    env: &crate::compile::slot::CoordEnv<'_>,
    scopes: &[HoistScope],
) -> String {
    let body = dag.emit_body(|idx| {
        if idx == 0 {
            "val".to_string()
        } else {
            let input_idx = (idx - 1) as usize;
            if scopes[input_idx] != HoistScope::PerElement {
                format!("h_{input_idx}")
            } else {
                let inp = &inputs[input_idx];
                format!("epi_buf_{input_idx}[{}]", inp.map.emit_wgsl(env))
            }
        }
    });
    let assign = format!("val = v{};", dag.output);
    format!("{}\n                {}", body.trim_end(), assign)
}

fn hoisted_epilogue_params(scopes: &[HoistScope]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for (idx, &scope) in scopes.iter().enumerate() {
        if scope != HoistScope::PerElement {
            let _ = write!(out, ", h_{idx}: f32");
        }
    }
    out
}

fn hoisted_epilogue_args(scopes: &[HoistScope], col_slot: usize) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for (idx, &scope) in scopes.iter().enumerate() {
        match scope {
            HoistScope::Uniform => {
                let _ = write!(out, ", epi_u_{idx}");
            }
            HoistScope::PerRow => {
                let _ = write!(out, ", epi_r_{idx}");
            }
            HoistScope::PerCol => {
                let _ = write!(out, ", epi_c_{idx}_{col_slot}");
            }
            HoistScope::PerElement => {}
        }
    }
    out
}

pub(crate) fn matmul_epilogue_to_wgsl_with_env(
    epi: &crate::compile::MatMulEpilogue,
    env: &crate::compile::slot::CoordEnv<'_>,
) -> (String, String) {
    (
        matmul_epilogue_decls_horizontal(epi, false, 1),
        matmul_epilogue_body_with_suffix(epi, env, ""),
    )
}

fn matmul_epilogue_to_wgsl_horizontal(
    epi: &crate::compile::MatMulEpilogue,
    env: &crate::compile::slot::CoordEnv<'_>,
    horizontal: bool,
    epilogue_slices: u32,
) -> (String, String) {
    let suffix = if !horizontal { "" } else { "$EPI_SLICE" };
    (
        matmul_epilogue_decls_horizontal(epi, horizontal, epilogue_slices),
        matmul_epilogue_body_with_suffix(epi, env, suffix),
    )
}

/// WGSL declarations and scalar element gather function `gather_a_elem(gr, tc)`
/// for scalar `matmul.wgsl`, GEMV hooks, and Apple 8×8 F32 cooperative matmul.
pub(crate) fn input_gather_elem_decl(gather: &crate::compile::LoadGather) -> String {
    input_gather_elem_decl_with_k(gather, "params.k")
}

/// Same as [`input_gather_elem_decl`], parameterized by the WGSL expression
/// for the K dimension (e.g. `"params.k"` or a specialized constant `"{k}u"`).
pub(crate) fn input_gather_elem_decl_with_k(
    gather: &crate::compile::LoadGather,
    k_expr: &str,
) -> String {
    let env = crate::compile::slot::CoordEnv {
        row: "gr",
        k: "tc",
        flat: "flat",
        k_dim: k_expr,
        indirection_buf: "gather_idx_buf",
        ..crate::compile::slot::CoordEnv::STORE_DEFAULT
    };
    let idx_decl = if gather.map.indirect_buf().is_some() {
        "var<storage> gather_idx_buf: array<u32>;\n"
    } else {
        ""
    };
    let needs_flat = gather
        .map
        .terms
        .iter()
        .any(|t| t.coord == crate::compile::Coord::Flat);
    let flat_stmt = if needs_flat {
        format!("    let flat = gr * {k_expr} + tc;\n")
    } else {
        String::new()
    };
    let expr = gather.map.emit_wgsl(&env);
    format!(
        "{idx_decl}fn gather_a_elem(gr: u32, tc: u32) -> f32 {{\n\
         {flat_stmt}    return matrix_a[{expr}];\n\
         }}"
    )
}

/// WGSL declarations and subgroup gather functions `gather_a` / `gather_a4`
/// matching `workgroup::SubgroupLayout::gather`.
pub(crate) fn input_gather_subgroup_decl(gather: &crate::compile::LoadGather) -> String {
    let elem = input_gather_elem_decl(gather);
    format!(
        "{elem}\n\
         fn gather_a(_img: u32, gr: u32, tc: u32) -> f32 {{\n\
             if gr >= params.m || tc >= params.k {{ return 0.0; }}\n\
             return gather_a_elem(gr, tc);\n\
         }}\n\
         fn gather_a4(_img: u32, gr: u32, tc0: u32, end: u32) -> vec4<f32> {{\n\
             var out = vec4<f32>(0.0);\n\
             if gr >= params.m {{ return out; }}\n\
             let lim = min(end, params.k);\n\
             for (var e = 0u; e < 4u; e++) {{\n\
                 let tc = tc0 + e;\n\
                 if tc < lim {{ out[e] = gather_a_elem(gr, tc); }}\n\
             }}\n\
             return out;\n\
         }}\n"
    )
}

/// Generate WGSL declarations, optional `PerRow` shared-memory cache, and an
/// in-place transform body operating on `var a_val: f32` (with `gr: u32` and
/// `tc: u32` in scope) for a general [`crate::compile::LoadSlot`].
///
/// `include_gather_elem` emits `input_gather_elem_decl` into `decls` when
/// `prologue.gather` is present (used by scalar `matmul.wgsl` and Apple 8×8;
/// `subgroup_kernel` emits `input_gather_subgroup_decl` in its header).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_prologue_body_wgsl(
    prologue: &crate::compile::MatMulPrologue,
    output_tile: u32,
    threads: u32,
    lid_expr: &str,
    row_base: &str,
    m_expr: &str,
    k_expr: &str,
    include_gather_elem: bool,
    include_erf: bool,
) -> (String, String, String, String) {
    let mut decls = Vec::new();
    let mut cache_decls = Vec::new();
    let mut cache_inits = Vec::new();
    let mut factor_exprs = Vec::with_capacity(prologue.inputs.len());
    let mut has_per_row = false;

    let per_row = crate::compile::IndexMap::<()>::per_row();
    let flat_expr = format!("gr * {k_expr} + tc");
    let env = crate::compile::slot::CoordEnv {
        row: "gr",
        k: "tc",
        flat: &flat_expr,
        m: m_expr,
        k_dim: k_expr,
        indirection_buf: "gather_idx_buf",
        ..crate::compile::slot::CoordEnv::STORE_DEFAULT
    };

    for (i, inp) in prologue.inputs.iter().enumerate() {
        let buf_name = format!("prologue_buf_{i}");
        decls.push(format!("var<storage> {buf_name}: array<f32>;"));
        let access = if inp.map == per_row {
            has_per_row = true;
            let cache_name = format!("prologue_cache_{i}");
            cache_decls.push(format!(
                "var<workgroup> {cache_name}: array<f32, {output_tile}>;"
            ));
            cache_inits.push(format!(
                "for (var pi = {lid_expr}; pi < {output_tile}u; pi += {threads}u) {{\n\
                     let gr = {row_base} + pi;\n\
                     var factor = 0.0;\n\
                     if gr < {m_expr} {{ factor = {buf_name}[gr]; }}\n\
                     {cache_name}[pi] = factor;\n\
                 }}"
            ));
            format!("{cache_name}[gr - {row_base}]")
        } else {
            format!("{buf_name}[{}]", inp.map.emit_wgsl(&env))
        };
        factor_exprs.push(access);
    }

    if include_gather_elem && let Some(ref gather) = prologue.gather {
        decls.push(input_gather_elem_decl(gather));
    }
    if include_erf
        && prologue
            .dag
            .as_ref()
            .is_some_and(crate::schedule::PointwiseDAG::uses_erf)
    {
        decls.push(crate::schedule::ERF_WGSL.trim_end().to_string());
    }

    let cache_init = if has_per_row {
        format!("{}\nworkgroupBarrier();", cache_inits.join("\n"))
    } else {
        String::new()
    };

    let paired_expr = prologue.gather.as_ref().and_then(|g| {
        g.paired_offset
            .map(|offset| g.map.with_added_base(offset).emit_wgsl(&env))
    });
    let apply_body = if let Some(ref dag) = prologue.dag {
        let expected_inputs = if paired_expr.is_some() { 2 } else { 1 } + factor_exprs.len();
        assert_eq!(
            dag.n_inputs as usize, expected_inputs,
            "prologue DAG input count ({}) must equal {expected_inputs}",
            dag.n_inputs,
        );
        let body = dag.emit_body(|idx| {
            if idx == 0 {
                "a_val".to_string()
            } else if let Some(ref second_idx) = paired_expr {
                if idx == 1 {
                    format!("matrix_a[{second_idx}]")
                } else {
                    factor_exprs[(idx - 2) as usize].clone()
                }
            } else {
                factor_exprs[(idx - 1) as usize].clone()
            }
        });
        format!("{}\na_val = v{};", body.trim_end(), dag.output)
    } else if !factor_exprs.is_empty() {
        format!("a_val = a_val * {};", factor_exprs.join(" * "))
    } else {
        String::new()
    };

    (
        decls.join("\n"),
        cache_decls.join("\n"),
        cache_init,
        apply_body,
    )
}

/// Tuning knobs for the register-tiled scalar matmul codegen.
///
/// Defaults are what the plain kernel ships with: 32-row K staging and
/// sequential columns. Resolved values come from `TuningKnobs`
/// (`crate::compile`) and travel with `MatMulOptions` — nothing reads a
/// process global.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MatmulKnobs {
    /// K staging depth: how many B rows each shared-memory stage loads
    /// before the accumulator loop consumes them. 8 | 16 | 32.
    pub k_stage: u32,
    /// Stagger the B loads across columns instead of tying a thread to
    /// `tm` consecutive ones.
    pub interleave_columns: bool,
    /// Emit the hardware `dot4I8Packed` in the int-dot GEMV kernels where
    /// the device reports `shader_integer_dot_product`; the exact scalar
    /// expansion is the fallback.
    pub integer_dot: bool,
    /// Straight-line K loop instead of a counted loop.
    pub unroll_k: bool,
    /// Transposed A and 16-byte aligned shared rows, read as vec4 fragments
    /// (4×4 and 8×8 register tiles, plain weights, no column interleave).
    pub vector_fragments: bool,
}

impl Default for MatmulKnobs {
    fn default() -> Self {
        Self {
            k_stage: 32,
            interleave_columns: false,
            integer_dot: false,
            unroll_k: false,
            vector_fragments: false,
        }
    }
}

/// Measured scalar layout for plain F32/F16 weights, with F32 accumulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ScalarMatmulShape {
    /// Rows of C covered by one workgroup.
    pub tile_size: u32,
    /// Columns of C covered by one workgroup. Zero means a square block.
    #[serde(default)]
    pub tile_n: u32,
    pub k_stage: u32,
    pub interleave_columns: bool,
    /// Emit a straight-line K stage. The counted loop remains an alternative.
    #[serde(default)]
    pub unroll_k: bool,
    /// Read 4×4 and 8×8 register tiles from shared memory as vec4 fragments.
    #[serde(default)]
    pub vector_fragments: bool,
}

impl ScalarMatmulShape {
    /// Rows of C covered by one workgroup.
    pub fn rows(self) -> u32 {
        self.tile_size
    }

    /// Columns of C covered by one workgroup.
    pub fn cols(self) -> u32 {
        if self.tile_n == 0 {
            self.tile_size
        } else {
            self.tile_n
        }
    }

    /// The staged tiles have to be an integer number of 256-thread passes,
    /// and each thread's register tile is BM/16 by BN/16.
    pub fn legal(self) -> bool {
        let (bm, bn, k) = (self.rows(), self.cols(), self.k_stage);
        matches!(k, 8 | 16 | 32)
            && matches!(bm, 16 | 32 | 64 | 128)
            && matches!(bn, 16 | 32 | 64 | 128)
            && bm * k % 256 == 0
            && bn * k % 256 == 0
    }

    /// Padded A and B tiles staged by the scalar kernel, in bytes.
    pub(crate) fn shared_bytes(self) -> u32 {
        let (m, n, k) = (self.rows(), self.cols(), self.k_stage);
        if self.vector_fragments && !self.interleave_columns && m % 64 == 0 && n % 64 == 0 {
            4 * k * (m + 4 + n + 4)
        } else {
            4 * (m * (k + 1) + k * (n + 1))
        }
    }

    pub fn geometry(self) -> MatMulTile {
        match (self.rows(), self.cols()) {
            (64, 64) => MatMulTile::Large,
            (32, 32) => MatMulTile::Small,
            (bm, bn) => MatMulTile::Rect { bm, bn },
        }
    }
}

/// How to specialize the matmul the epilogue is fused into.
///
/// [`Default`] is the plain f32 64×64 kernel, so a caller that only wants
/// an epilogue and nothing else can pass `Default::default()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MatMulOptions {
    /// B-buffer storage format: drives its declaration and its load.
    pub format: WeightFormat,
    /// Tile geometry. Must match what the dispatch's workgroup count was
    /// computed for, or the grid and the kernel disagree about coverage.
    pub tile: MatMulTile,
    /// K staging depth and column layout for the tiled skeleton; only
    /// consulted for F32/F16 B storage; block-quantized formats have their own.
    pub knobs: MatmulKnobs,
}

/// Generate a matmul shader module with a fused epilogue chain.
///
/// Used by the runtime when a dispatch carries an epilogue. The ops are
/// compiled into WGSL statements that transform each output element
/// before it is stored. The epilogue never inspects B, so the same
/// `$STORE_BODY` hook serves every weight format.
pub fn generate_matmul_with_epilogue(
    group: ShaderGroup,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    options: MatMulOptions,
) -> ShaderModule {
    generate_matmul_with_modifiers(group, None, epilogue, options)
}

/// Generate a register-tiled scalar matmul with optional fused prologue
/// (gather + pointwise/multiplicative transform on A) and epilogue (pointwise
/// DAG + output scatter on C).
pub fn generate_matmul_with_modifiers(
    group: ShaderGroup,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    options: MatMulOptions,
) -> ShaderModule {
    let epilogue_slices = u32::from(epilogue.is_some());
    generate_partitioned_matmul(group, prologue, epilogue, options, 1, 1, epilogue_slices)
}

pub(crate) fn generate_split_matmul(
    group: ShaderGroup,
    shape: ScalarMatmulShape,
    splits: u32,
    format: WeightFormat,
    prologue: Option<&crate::compile::MatMulPrologue>,
    knobs: MatmulKnobs,
) -> ShaderModule {
    assert!(splits >= 2);
    assert!(group.is_matmul());
    assert!(matches!(format, WeightFormat::F32 | WeightFormat::F16));
    generate_partitioned_matmul(
        group,
        prologue,
        None,
        MatMulOptions {
            format,
            tile: shape.geometry(),
            knobs: MatmulKnobs {
                k_stage: shape.k_stage,
                interleave_columns: shape.interleave_columns,
                unroll_k: shape.unroll_k,
                vector_fragments: shape.vector_fragments,
                ..knobs
            },
        },
        splits,
        1,
        0,
    )
}

fn generate_partitioned_matmul(
    group: ShaderGroup,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    options: MatMulOptions,
    splits: u32,
    copies: u32,
    epilogue_slices: u32,
) -> ShaderModule {
    if matches!(group, ShaderGroup::MatMulBT | ShaderGroup::MatMulBTAdd)
        && options.format.is_quantized()
    {
        panic!(
            "matmul_bt does not support block-quantized weights: their blocks \
             run along the parameter's first dimension, which is N here, not K"
        );
    }
    if prologue.is_some_and(|p| p.gather.is_some()) {
        assert!(
            !matches!(group, ShaderGroup::MatMulAT | ShaderGroup::MatMulATAdd),
            "input gather requires non-transposed A"
        );
    }
    let epi_slices = if epilogue.is_none() {
        0
    } else if epilogue_slices == 0 {
        copies
    } else {
        epilogue_slices
    };
    let (epi_decl, epi_body) = epilogue
        .map(|e| {
            matmul_epilogue_to_wgsl_horizontal(
                e,
                &crate::compile::slot::CoordEnv::STORE_DEFAULT,
                copies > 1,
                epi_slices,
            )
        })
        .unwrap_or_default();
    let epi_paired = epilogue.and_then(|e| {
        matmul_epilogue_paired_body_with_suffix(
            e,
            &crate::compile::slot::CoordEnv::STORE_DEFAULT,
            if copies <= 1 { "" } else { "$EPI_SLICE" },
        )
    });
    let epi_uses_erf = epilogue
        .is_some_and(|e| e.dag.uses_erf() || e.paired.as_ref().is_some_and(|p| p.dag.uses_erf()));
    let (pro_decl, pro_cache_decl, pro_cache_init, pro_body) = prologue
        .map(|p| {
            matmul_prologue_body_wgsl(
                p,
                options.tile.bm(),
                256,
                "tid",
                "tile_row",
                "params.m",
                "params.k",
                true,
                !epi_uses_erf,
            )
        })
        .unwrap_or_default();
    let has_gather = prologue.is_some_and(|p| p.gather.is_some());
    let (a_idx, b_idx, fused_decl, fused_expr) = match group {
        ShaderGroup::MatMul => (MATMUL_A_FWD, MATMUL_B_FWD, "", ""),
        ShaderGroup::MatMulAdd => (
            MATMUL_A_FWD,
            MATMUL_B_FWD,
            "var<storage> src: array<f32>;",
            " + src[idx]",
        ),
        ShaderGroup::MatMulAT => (MATMUL_A_AT, MATMUL_B_FWD, "", ""),
        ShaderGroup::MatMulBT => (MATMUL_A_FWD, MATMUL_B_BT, "", ""),
        ShaderGroup::MatMulATAdd => (
            MATMUL_A_AT,
            MATMUL_B_FWD,
            "var<storage> src: array<f32>;",
            " + src[idx]",
        ),
        ShaderGroup::MatMulBTAdd => (
            MATMUL_A_FWD,
            MATMUL_B_BT,
            "var<storage> src: array<f32>;",
            " + src[idx]",
        ),
        _ => panic!("epilogue fusion not supported for {:?}", group),
    };
    let fused_expr = if splits > 1 && !fused_expr.is_empty() {
        " + select(0.0, src[select(0u, idx, split_id == 0u)], split_id == 0u)"
    } else {
        fused_expr
    };
    let (a_row, a_col, b_row, b_col) = matmul_stage_maps(group);
    let store_idx = output_scatter_expr(
        epilogue.and_then(|e| e.scatter.as_ref()),
        "idx",
        "0u",
        "row",
        "col",
        "params.m",
    );
    matmul_vars_tiled(
        MatMulIndexing {
            a_idx,
            b_idx,
            a_row,
            a_col,
            b_row,
            b_col,
            tile_row: "wgid.y + wgid.z * params._pad",
            c_idx: "row * params.n + col",
        },
        fused_decl,
        fused_expr,
        &pro_decl,
        &pro_cache_decl,
        &pro_cache_init,
        &pro_body,
        has_gather,
        &epi_decl,
        &epi_body,
        epi_paired.as_ref().map(|&(ref b, off)| (b.as_str(), off)),
        epilogue.and_then(|e| e.neighbour.as_ref()),
        &store_idx,
        options,
        splits,
        copies,
        epi_slices,
    )
}

/// Thread-to-element staging maps. The widths are `$BM_U`, `$BN_U` and
/// `$K_TILE_U`, so one mapping covers every scalar matmul tile.
fn matmul_stage_maps(
    group: ShaderGroup,
) -> (&'static str, &'static str, &'static str, &'static str) {
    let a_transposed = matches!(group, ShaderGroup::MatMulAT | ShaderGroup::MatMulATAdd);
    let b_transposed = matches!(group, ShaderGroup::MatMulBT | ShaderGroup::MatMulBTAdd);
    let (a_row, a_col) = if a_transposed {
        (A_ROW_AT, A_COL_AT)
    } else {
        (A_ROW_FWD, A_COL_FWD)
    };
    let (b_row, b_col) = if b_transposed {
        (B_ROW_BT, B_COL_BT)
    } else {
        (B_ROW_FWD, B_COL_FWD)
    };
    (a_row, a_col, b_row, b_col)
}

// ---------------------------------------------------------------------------
// Shader groups — each group is WGSL source with one or more entry points
// ---------------------------------------------------------------------------

/// A shader group corresponds to one WGSL source that may contain multiple
/// entry points (e.g. `Unary` has relu, sigmoid, neg).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderGroup {
    /// Generated pointwise and reduction kernels, lowered from their
    /// dispatch's `kernel` rather than from a module of this group.
    Generated,
    Sgd,
    Adam,
    Transpose,
    MatMul,
    MatMulAdd,
    MatMulAT,
    MatMulBT,
    BlockMatMul,
    BlockMatMulAT,
    BlockMatMulBT,
    BatchMatMul,
    BatchMatMulAT,
    BatchMatMulBT,
    MatMulATAdd,
    MatMulBTAdd,
    /// M=1 matmul (GEMV): `C[1,N] = A[1,K] × B[K,N]`. One thread per
    /// output column; dispatched for batch-1 decode on transformers.
    MatMulGemv,
    /// M=1 matmul with fused residual add: `C[1,N] = A×B + D[1,N]`.
    /// Same shape as MatMulGemv plus one extra storage input.
    MatMulGemvAdd,
    /// M=1 MatMulBT (`B` stored `[N,K]`): `C[1,N] = A × Bᵀ`. K-split with
    /// coalesced contiguous-K vec4 loads.
    MatMulGemvBT,
    MatMulGemvBTAdd,
    Reduce,
    CrossEntropy,
    RmsNormAdd,
    CachedBlockAttentionSplit,
    CachedBlockAttentionCombine,
    Embedding,
    ToF16,
    ToBF16,
    FromBF16,
    RoPE,
    RoPEGrad,
    LayerNorm,
    LayerNormStats,
    MultiHeadAttn,
    /// Flash Attention 2 forward: BQ>1 multi-query tiling with shared K staging.
    FlashAttention,
    /// Cooperative-matrix flash attention forward.
    /// Phase 1: coop_mat for QK^T, scalar softmax + PV. Opt-in via
    /// `MEGANEURA_FLASH_FWD_COOP=1`.
    FlashAttentionCoop,
    /// Forward attention using native 16x16 f32 cooperative matrices.
    FlashAttentionCoopF32,
    /// F16 QK and PV products, with F32 softmax and accumulation.
    FlashAttentionProducts,
    /// Attention backward, generated by its kernel family.
    AttentionGrad(crate::kernels::attention_grad::AttentionGrad),
    SwiGLUGrad,
    SwiGLUConcat,
    SumRows,
    RmsNormGrad,
    RmsNormGradWRowPar,
    LayerNormGrad,
    ScatterAdd,
    ScatterAddAtomic,
    BceLoss,
    RmsNormRsqrt,
    GroupNorm,
    GroupNormMeanRstd,
    GroupNormGrad,
    Concat,
    Split,
    Permute,
    Upsample,
    UpsampleGrad,
    /// Depthwise Conv2d (groups == channels). Used by EfficientNet MBConv.
    Conv2dDw,
    /// Per-channel broadcast mul: `dst[n,c,h,w] = src[n,c,h,w] * gate[n,c]`.
    /// Used by EfficientNet Squeeze-and-Excitation.
    MulPerChannel,
    Conv2dGemm,
    /// Checked implicit GEMM with types supplied by the pipeline.
    Conv2dChecked {
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
    },

    Conv2dPointwiseGradInput,
    Conv2dBF16 {
        kernel_h: u32,
        kernel_w: u32,
        stride: u32,
        output_bf16: bool,
    },
    Conv2dGemmSmall,
    Conv2dGemm16,
    Conv2dGemmCoop,
    Conv2dGradInputGemm,
    Conv2dGradInputGemmSmall,
    Conv2dGradInputGemm16,
    Conv2dGradInputGemmCoop,
    GroupNormSilu,
    WinogradInputTransform,
    WinogradOutputTransform {
        fused: bool,
    },
    WinogradBatchedMatMul,
    WinogradWeightTransform,
    Conv2dGradWeightGemm,
    Conv2dGradWeightGemmSmall,
    Conv2dGradWeightGemm16,
    Conv2dGradWeightGemmSplit,
    Conv2dGradWeightGemmSplitSmall,
    Conv2dGradWeightGemmSplit16,
    CacheWrite,
    CacheWritePrefix,
    CachedAttention,
    BiasedAttention,
    CachedQueryAttention,
    CachedBlockAttention,
    ChunkedRelativeAttention,
    PrefixLast,
    RoPEDynamic,
    MaxPool2d,
    MaxPool2dGrad,
    GlobalAvgPool,
    GlobalAvgPoolGrad,
    PairwiseGrad,
    GradClipNormSq,
    GradClipScale,
    AdaptiveGradClip,
    GradAccum,
}

impl ShaderGroup {
    pub(crate) fn is_checked_convolution(self) -> bool {
        matches!(
            self,
            Self::Conv2dBF16 { .. } | Self::Conv2dChecked { .. } | Self::Conv2dPointwiseGradInput
        )
    }

    pub const fn is_matmul(&self) -> bool {
        matches!(
            self,
            Self::MatMul
                | Self::MatMulAdd
                | Self::MatMulAT
                | Self::MatMulBT
                | Self::MatMulATAdd
                | Self::MatMulBTAdd
        )
    }
}

/// Generate WGSL source for a shader group.
/// Subgroup-reduction LayerNorm for devices advertising non-zero subgroup size.
pub(crate) fn generate_layer_norm_subgroup() -> ShaderModule {
    ShaderModule::new(include_str!("shaders/layer_norm_subgroup.wgsl"))
        .with_subgroup(0, [128, 1, 1])
}

pub fn generate_module(group: ShaderGroup, knobs: MatmulKnobs) -> ShaderModule {
    match group {
        ShaderGroup::Generated => {
            unreachable!("generated kernels are lowered from their dispatch's kernel")
        }
        ShaderGroup::Sgd => optimizer_module(include_str!("shaders/sgd.wgsl")),
        ShaderGroup::Adam => optimizer_module(include_str!("shaders/adam.wgsl")),
        ShaderGroup::Transpose => ShaderModule::new(include_str!("shaders/transpose.wgsl")),
        ShaderGroup::MatMul
        | ShaderGroup::MatMulAdd
        | ShaderGroup::MatMulAT
        | ShaderGroup::MatMulBT
        | ShaderGroup::MatMulATAdd
        | ShaderGroup::MatMulBTAdd => generate_matmul_with_epilogue(
            group,
            None,
            MatMulOptions {
                knobs,
                ..Default::default()
            },
        ),
        ShaderGroup::BlockMatMul
        | ShaderGroup::BlockMatMulAT
        | ShaderGroup::BlockMatMulBT
        | ShaderGroup::BatchMatMul
        | ShaderGroup::BatchMatMulAT
        | ShaderGroup::BatchMatMulBT => gen_block_matmul(group, MatMulOptions::default()),
        ShaderGroup::MatMulGemv
        | ShaderGroup::MatMulGemvAdd
        | ShaderGroup::MatMulGemvBT
        | ShaderGroup::MatMulGemvBTAdd => {
            generate_module_gemv(group, WeightFormat::F32, GemvShape::initial(group))
        }
        ShaderGroup::Reduce => ShaderModule::new(include_str!("shaders/reduce.wgsl")),
        ShaderGroup::CrossEntropy => ShaderModule::new(include_str!("shaders/cross_entropy.wgsl")),
        ShaderGroup::RmsNormAdd => generate_rms_norm_add_module(),
        ShaderGroup::CachedBlockAttentionSplit | ShaderGroup::CachedBlockAttentionCombine => {
            generate_cached_attention_module(group, None)
        }
        ShaderGroup::Embedding => ShaderModule::new(include_str!("shaders/embedding.wgsl")),
        ShaderGroup::ToF16 => ShaderModule::new(include_str!("shaders/to_f16.wgsl")),
        ShaderGroup::RoPE => ShaderModule::new(
            &include_str!("shaders/rope.wgsl").replace("$PARAMS", ROPE_PARAMS_WGSL),
        ),
        ShaderGroup::RoPEGrad => ShaderModule::new(
            &include_str!("shaders/rope_grad.wgsl").replace("$PARAMS", ROPE_PARAMS_WGSL),
        ),
        ShaderGroup::Conv2dChecked { .. } | ShaderGroup::Conv2dPointwiseGradInput => {
            panic!("checked convolution requires explicit matrix types")
        }
        ShaderGroup::Conv2dBF16 { output_bf16, .. } => cooperative::generate(
            group,
            MatrixTypes {
                output: if output_bf16 {
                    crate::DType::BF16
                } else {
                    crate::DType::F32
                },
                ..MatrixTypes::BF16
            },
            [16, 16, 16],
            0,
            TypedMatmulLayout::default(),
        ),
        ShaderGroup::ToBF16 | ShaderGroup::FromBF16 => {
            let narrowing = group == ShaderGroup::ToBF16;
            let source = preprocess(
                include_str!("shaders/bf16_conversion.wgsl"),
                &[
                    ("$ROUND", include_str!("shaders/bf16_round.wgsl")),
                    ("$SRC_TYPE", if narrowing { "f32" } else { "bf16" }),
                    ("$DST_TYPE", if narrowing { "bf16" } else { "f32" }),
                    ("$CONVERT", if narrowing { "round_bf16" } else { "f32" }),
                ],
            );
            ShaderModule::new(&source)
        }
        ShaderGroup::LayerNorm => ShaderModule::new(include_str!("shaders/layer_norm.wgsl")),
        ShaderGroup::LayerNormStats => {
            ShaderModule::new(include_str!("shaders/layer_norm_stats.wgsl"))
        }
        ShaderGroup::MultiHeadAttn => {
            // Default head_dim=64 fallback; runtime calls
            // generate_attention_module(head_dim) directly for the actual value.
            generate_attention_module(64)
        }
        ShaderGroup::FlashAttention => {
            // Default head_dim=64 fallback; runtime calls
            // generate_flash_attention_module(head_dim) directly.
            generate_flash_attention_module(
                64,
                crate::compile::TuningKnobs::default().flash_ept_cap,
                FlashAttentionShape::default(),
            )
        }
        ShaderGroup::FlashAttentionCoop => generate_flash_attention_coop_module(64),
        ShaderGroup::FlashAttentionCoopF32 => generate_flash_attention_coop_f32_module(64),
        ShaderGroup::FlashAttentionProducts => generate_flash_attention_product_module(64, 16),
        ShaderGroup::AttentionGrad(kernel) => {
            // Default head_dim=64; runtime generates for the actual width.
            kernel.generate(64, None, &crate::compile::TuningKnobs::default())
        }
        ShaderGroup::SwiGLUGrad => ShaderModule::new(include_str!("shaders/swiglu_grad.wgsl")),
        ShaderGroup::SwiGLUConcat => generate_gated_module(crate::DType::F32),
        ShaderGroup::SumRows => ShaderModule::new(include_str!("shaders/sum_rows.wgsl")),
        ShaderGroup::RmsNormGrad => ShaderModule::new(include_str!("shaders/rms_norm_grad.wgsl")),
        ShaderGroup::RmsNormGradWRowPar => {
            ShaderModule::new(include_str!("shaders/rms_norm_grad_w_rowpar.wgsl"))
        }
        ShaderGroup::LayerNormGrad => {
            ShaderModule::new(include_str!("shaders/layer_norm_grad.wgsl"))
        }
        ShaderGroup::RmsNormRsqrt => ShaderModule::new(include_str!("shaders/rms_norm_rsqrt.wgsl")),
        ShaderGroup::ScatterAdd => ShaderModule::new(include_str!("shaders/scatter_add.wgsl")),
        ShaderGroup::ScatterAddAtomic => {
            ShaderModule::new(include_str!("shaders/scatter_add_atomic.wgsl"))
        }
        ShaderGroup::BceLoss => ShaderModule::new(include_str!("shaders/bce.wgsl")),
        ShaderGroup::GroupNorm => ShaderModule::new(include_str!("shaders/group_norm.wgsl")),
        ShaderGroup::GroupNormMeanRstd => {
            ShaderModule::new(include_str!("shaders/group_norm_mean_rstd.wgsl"))
        }
        ShaderGroup::GroupNormGrad => {
            ShaderModule::new(include_str!("shaders/group_norm_grad.wgsl"))
        }
        ShaderGroup::Concat => ShaderModule::new(include_str!("shaders/concat.wgsl")),
        ShaderGroup::Split => ShaderModule::new(include_str!("shaders/split.wgsl")),
        ShaderGroup::Permute => ShaderModule::new(include_str!("shaders/permute.wgsl")),
        ShaderGroup::BiasedAttention => {
            ShaderModule::new(include_str!("shaders/biased_attention.wgsl"))
        }
        ShaderGroup::Upsample => ShaderModule::new(include_str!("shaders/upsample.wgsl")),
        ShaderGroup::UpsampleGrad => ShaderModule::new(include_str!("shaders/upsample_grad.wgsl")),
        ShaderGroup::Conv2dDw => ShaderModule::new(include_str!("shaders/conv2d_dw.wgsl")),
        ShaderGroup::MulPerChannel => {
            ShaderModule::new(include_str!("shaders/mul_per_channel.wgsl"))
        }
        ShaderGroup::Conv2dGemm
        | ShaderGroup::Conv2dGemmSmall
        | ShaderGroup::Conv2dGemm16
        | ShaderGroup::Conv2dGradInputGemm
        | ShaderGroup::Conv2dGradInputGemmSmall
        | ShaderGroup::Conv2dGradInputGemm16 => generate_conv_module(group, 16, false, None),
        ShaderGroup::Conv2dGemmCoop | ShaderGroup::Conv2dGradInputGemmCoop => {
            panic!(
                "conv coop kernels are generated per (kernel, stride) via generate_conv2d_coop_module"
            )
        }
        ShaderGroup::GroupNormSilu => {
            ShaderModule::new(include_str!("shaders/group_norm_silu.wgsl"))
        }
        ShaderGroup::WinogradInputTransform => {
            winograd::transform(ShaderGroup::WinogradInputTransform, crate::DType::F32)
        }
        ShaderGroup::WinogradOutputTransform { fused } => generate_winograd_output(fused),
        ShaderGroup::WinogradBatchedMatMul => {
            ShaderModule::new(include_str!("shaders/winograd_matmul.wgsl"))
        }
        ShaderGroup::WinogradWeightTransform => {
            winograd::transform(ShaderGroup::WinogradWeightTransform, crate::DType::F32)
        }
        ShaderGroup::Conv2dGradWeightGemm => {
            conv_grad_weight_tiled(MatMulTile::Large, false, 16, false, None)
        }
        ShaderGroup::Conv2dGradWeightGemmSmall => {
            conv_grad_weight_tiled(MatMulTile::Small, false, 16, false, None)
        }
        ShaderGroup::Conv2dGradWeightGemm16 => {
            conv_grad_weight_tiled(MatMulTile::Occupancy, false, 16, false, None)
        }
        ShaderGroup::Conv2dGradWeightGemmSplit => {
            conv_grad_weight_tiled(MatMulTile::Large, true, 16, false, None)
        }
        ShaderGroup::Conv2dGradWeightGemmSplitSmall => {
            conv_grad_weight_tiled(MatMulTile::Small, true, 16, false, None)
        }
        ShaderGroup::Conv2dGradWeightGemmSplit16 => {
            conv_grad_weight_tiled(MatMulTile::Occupancy, true, 16, false, None)
        }
        ShaderGroup::CacheWrite => ShaderModule::new(include_str!("shaders/cache_write.wgsl")),
        ShaderGroup::CacheWritePrefix => {
            ShaderModule::new(include_str!("shaders/cache_write_prefix.wgsl"))
        }
        ShaderGroup::CachedAttention => {
            ShaderModule::new(include_str!("shaders/cached_attention.wgsl"))
        }
        ShaderGroup::CachedQueryAttention => generate_cached_query_attention_module(64),
        ShaderGroup::CachedBlockAttention => generate_module_block_attention(),
        ShaderGroup::ChunkedRelativeAttention => {
            ShaderModule::new(include_str!("shaders/chunked_relative_attention.wgsl"))
        }
        ShaderGroup::PrefixLast => ShaderModule::new(include_str!("shaders/prefix_last.wgsl")),
        ShaderGroup::RoPEDynamic => ShaderModule::new(
            &include_str!("shaders/rope_dynamic.wgsl").replace("$PARAMS", ROPE_PARAMS_WGSL),
        ),
        ShaderGroup::MaxPool2d => ShaderModule::new(include_str!("shaders/max_pool_2d.wgsl")),
        ShaderGroup::MaxPool2dGrad => {
            ShaderModule::new(include_str!("shaders/max_pool_2d_grad.wgsl"))
        }
        ShaderGroup::GlobalAvgPool => {
            ShaderModule::new(include_str!("shaders/global_avg_pool.wgsl"))
        }
        ShaderGroup::GlobalAvgPoolGrad => {
            ShaderModule::new(include_str!("shaders/global_avg_pool_grad.wgsl"))
        }
        ShaderGroup::PairwiseGrad => ShaderModule::new(include_str!("shaders/pairwise_grad.wgsl")),
        ShaderGroup::GradClipNormSq => {
            optimizer_module(include_str!("shaders/grad_clip_norm_sq.wgsl"))
        }
        ShaderGroup::GradClipScale => {
            optimizer_module(include_str!("shaders/grad_clip_scale.wgsl"))
        }
        ShaderGroup::AdaptiveGradClip => {
            optimizer_module(include_str!("shaders/adaptive_grad_clip.wgsl"))
        }
        ShaderGroup::GradAccum => optimizer_module(include_str!("shaders/grad_accum.wgsl")),
    }
}

fn generate_rms_norm_add_module() -> ShaderModule {
    let source = preprocess(
        include_str!("shaders/rms_norm.wgsl"),
        &[(
            "$EPILOGUE",
            include_str!("shaders/rms_norm_add_epilogue.wgsl"),
        )],
    );
    ShaderModule::new(&source)
}

/// The cooperative-matrix form of a matmul group: whether it fuses a
/// residual add, and which operand (if any) is transposed.
///
/// `None` for groups that have no cooperative form. This is the single
/// definition of that mapping - the module, prologue and epilogue
/// generators all route through it.
pub(crate) fn coop_shape(group: ShaderGroup) -> Option<(bool, MatMulCoopVariant)> {
    Some(match group {
        ShaderGroup::MatMul => (false, MatMulCoopVariant::Normal),
        ShaderGroup::MatMulAdd => (true, MatMulCoopVariant::Normal),
        ShaderGroup::MatMulAT => (false, MatMulCoopVariant::AT),
        ShaderGroup::MatMulATAdd => (true, MatMulCoopVariant::AT),
        ShaderGroup::MatMulBT => (false, MatMulCoopVariant::BT),
        ShaderGroup::MatMulBTAdd => (true, MatMulCoopVariant::BT),
        _ => return None,
    })
}

/// Generate the cooperative-matrix form of a shader group, with the given
/// tile config. Takes the scalar group: cooperative execution is a
/// modifier on a dispatch, not a group of its own.
///
/// Builds for 32-lane subgroups (4 subgroups = 128 threads); the runtime
/// specializes to the device's actual subgroup width internally.
pub fn generate_module_coop(group: ShaderGroup, config: &CoopConfig) -> ShaderModule {
    generate_module_coop_weighted(group, config, WeightFormat::F32, workgroup::SUBGROUP_WIDTH)
}

/// Checked cooperative matmul with explicit operand, multiplication and
/// output types, and F32 accumulation. The group supplies the usual
/// transpose/addend layout; the kernel supplies the types. Checked scalar
/// stores support arbitrary output tails.
pub fn generate_module_coop_typed(group: ShaderGroup, types: MatrixTypes) -> ShaderModule {
    generate_module_coop_typed_with_shape(group, types, [16, 16, 16])
}

/// Keep gated activation arithmetic in F32 and specialize only the final store.
pub(crate) fn generate_gated_module(output: crate::DType) -> ShaderModule {
    use crate::DType;
    let extensions = match output {
        DType::F16 => "enable f16;\n".to_owned(),
        DType::BF16 => format!(
            "enable wgpu_bfloat16;\n{}",
            include_str!("shaders/bf16_round.wgsl")
        ),
        DType::F32 => String::new(),
        _ => panic!("unsupported gated output {output:?}"),
    };
    ShaderModule::new(&preprocess(
        include_str!("shaders/swiglu_concat.wgsl"),
        &[
            ("$EXTENSIONS", &extensions),
            ("$OUT_TYPE", MatrixTypes::name(output)),
            (
                "$STORE",
                if output == DType::BF16 {
                    "round_bf16"
                } else {
                    MatrixTypes::name(output)
                },
            ),
        ],
    ))
}

/// Select a supported native M×N×K tile for the checked cooperative product,
/// from the shapes a device lists for its multiplication type. Prefer the
/// 16-wide square tile, then Xe2's rectangular product, then Apple's 8-wide
/// square tile. All use a 32×32 output block and whole 32-element K partitions.
pub fn checked_cooperative_shape(shapes: &[[u32; 3]]) -> Option<[u32; 3]> {
    [[16, 16, 16], [8, 16, 16], [8, 8, 8]]
        .into_iter()
        .find(|shape| shapes.contains(shape))
}

/// Generate a dense or implicit-GEMM checked product for an advertised device tile.
pub fn generate_module_coop_typed_with_shape(
    group: ShaderGroup,
    types: MatrixTypes,
    shape: [u32; 3],
) -> ShaderModule {
    generate_module_coop_typed_with_layout(group, types, shape, TypedMatmulLayout::default())
}

/// Storage layout specialization of the shared cooperative dense generator.
/// Vector bindings must cover whole vectors; direct matrix stores must cover
/// whole 16×16 per-subgroup output blocks. The generic form safely handles arbitrary tails.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TypedMatmulLayout {
    pub vectorized: bool,
    pub direct_output: bool,
    /// Native operands may bypass staging when all 32x32 K/output tiles fit.
    pub direct_inputs: bool,
    /// Shape-specialized alternative to uniform dimensions. Part of pipeline identity.
    pub dimensions: Option<[u32; 3]>,
}

impl TypedMatmulLayout {
    pub fn for_product(types: MatrixTypes, addend: bool, [m, n, k]: [u32; 3]) -> Self {
        Self {
            dimensions: None,
            vectorized: (u64::from(m) * u64::from(k)).is_multiple_of(4)
                && (u64::from(k) * u64::from(n)).is_multiple_of(4),
            direct_inputs: matches!(types.multiply, crate::DType::F16 | crate::DType::BF16)
                && [m, n, k].into_iter().all(|s| s.is_multiple_of(32))
                && (types.a == types.multiply || types.b == types.multiply),
            direct_output: types.output == crate::DType::F32
                && !addend
                && m.is_multiple_of(16)
                && n.is_multiple_of(16),
        }
    }

    /// Vector products with uniform dimensions on a 16×16×16 tile use the
    /// stored dense kernel, which stages every operand; all others use the
    /// checked generator.
    pub(crate) fn uses_stored_kernel(self, shape: [u32; 3]) -> bool {
        shape == [16, 16, 16] && self.vectorized && self.dimensions.is_none()
    }
}

/// Generate the shared staged dense kernel, or the checked rectangular/
/// implicit-GEMM implementation where the dense square staging does not apply.
pub fn generate_module_coop_typed_with_layout(
    group: ShaderGroup,
    types: MatrixTypes,
    shape: [u32; 3],
    layout: TypedMatmulLayout,
) -> ShaderModule {
    generate_module_coop_typed_with_subgroup(group, types, shape, layout, 0)
}

pub(crate) fn generate_module_coop_typed_with_subgroup(
    group: ShaderGroup,
    types: MatrixTypes,
    shape: [u32; 3],
    layout: TypedMatmulLayout,
    subgroup: u32,
) -> ShaderModule {
    assert!(
        coop_shape(group).is_some() || group.is_checked_convolution(),
        "no cooperative form for {group:?}"
    );
    if let Some((addend, variant)) = coop_shape(group)
        && layout.uses_stored_kernel(shape)
    {
        return gen_matmul_coop_stored(
            addend,
            variant,
            &CoopConfig::square(16, types.multiply != crate::DType::F32),
            None,
            None,
            1,
            0,
            WeightFormat::F32,
            Some((types, layout)),
            subgroup,
        );
    }
    cooperative::generate(group, types, shape, subgroup, layout)
}

pub(crate) fn generate_checked_conv(
    group: ShaderGroup,
    types: MatrixTypes,
    shape: [u32; 3],
    params: &crate::kernels::conv::Params,
    subgroup: u32,
    split: bool,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> Result<ShaderModule, String> {
    // Keep native C stores inside each channel's spatial row.
    let backward = matches!(group, ShaderGroup::Conv2dPointwiseGradInput);
    let pointwise = backward
        || group
            == ShaderGroup::Conv2dChecked {
                kernel_h: 1,
                kernel_w: 1,
                stride: 1,
            };
    // Pointwise products run subgroup-tiled, and so do other forward
    // windows, gathering their im2col elements; `conv_tile` sizes both, as
    // it does their grids. Pointwise input gradients without whole vectors
    // keep the checked kernel and its 32x32 grid.
    if pointwise
        && workgroup::pointwise_conv_subgroup_shape(types, shape, subgroup, params).is_some()
    {
        let product = if backward {
            ConvProduct::InputGradient
        } else {
            ConvProduct::Forward
        };
        return Ok(workgroup::generate_subgroup_pointwise_conv(
            backward,
            conv_tile_for(product, params, subgroup),
            types,
            shape,
            subgroup,
            params,
            epilogue,
        ));
    }
    // Pointwise input gradients without whole vectors gather both operands.
    if backward && workgroup::gathered_conv_subgroup_shape(types, shape, subgroup).is_some() {
        let tile = conv_tile_for(ConvProduct::InputGradient, params, subgroup);
        return Ok(workgroup::generate_subgroup_gathered_pointwise_grad_input(
            tile, types, shape, subgroup, params, split, epilogue,
        ));
    }
    if !backward
        && matches!(group, ShaderGroup::Conv2dChecked { .. })
        && workgroup::gathered_conv_subgroup_shape(types, shape, subgroup).is_some()
    {
        return Ok(workgroup::generate_subgroup_gathered_conv(
            conv_tile_for(ConvProduct::Forward, params, subgroup),
            types,
            shape,
            subgroup,
            params,
            split,
            epilogue,
        ));
    }
    if epilogue.is_some() {
        return Err(
            "non-subgroup checked cooperative convolution does not support store epilogues"
                .to_owned(),
        );
    }
    let (rows, columns, contiguous) = if backward {
        (
            params.in_channels,
            u64::from(params.in_h) * u64::from(params.in_w),
            params.stride == 1,
        )
    } else {
        (
            params.out_channels,
            u64::from(params.out_h) * u64::from(params.out_w),
            true,
        )
    };
    let direct_output = types.output == crate::DType::F32
        && contiguous
        && rows.is_multiple_of(16)
        && columns.is_multiple_of(16);
    Ok(cooperative::generate_with_params(
        group,
        types,
        shape,
        Some(params),
        subgroup,
        TypedMatmulLayout {
            direct_output,
            vectorized: backward && params.vectorized_forward(),
            ..Default::default()
        },
    ))
}

/// A typed input gradient of a strided convolution by stride phases, when
/// the device runs the subgroup-tiled kernel; see
/// [`workgroup::generate_subgroup_phased_grad_input`].
pub(crate) fn generate_subgroup_phased_grad_input(
    types: MatrixTypes,
    shape: [u32; 3],
    subgroup: u32,
    params: &crate::kernels::conv::Params,
    transposed: bool,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> Option<ShaderModule> {
    workgroup::gathered_conv_subgroup_shape(types, shape, subgroup)?;
    let tile = conv_tile_for(ConvProduct::PhasedInputGradient, params, subgroup);
    phased_grad_input(params).then(|| {
        workgroup::generate_subgroup_phased_grad_input(
            tile, types, shape, subgroup, params, transposed, epilogue,
        )
    })
}

/// Whether a phased input gradient reads its weights transposed,
/// `Wt[(ci, ky, kx), co]`, from a Transpose its fill inserts: whole vectors
/// of output channels, windows of several taps, and weights reread at least
/// 16 times (column tiles of a phase over the batch), so the transpose pays.
/// In ResNet-50 (RTX 5070, in the program) the transitions at 56 and 28 went
/// 71.6 → 53.0 and 100.4 → 80.0 µs with their transposes; at 14 (eight
/// rereads) 151.6 → 157.7, and a strided 1×1 0.068 → 0.072 ms.
pub(crate) fn phased_transposed_weights(p: &crate::kernels::conv::Params) -> bool {
    let s = p.stride.max(1);
    let tile = conv_tile(ConvProduct::PhasedInputGradient, p);
    let rereads = p.batch.max(1) * (p.in_h.div_ceil(s) * p.in_w.div_ceil(s)).div_ceil(tile.columns);
    p.out_channels.is_multiple_of(4) && p.kernel_h * p.kernel_w > 1 && rereads >= 16
}

/// Whether the device runs the gathered subgroup-tiled convolutions.
pub(crate) fn gathered_convolutions(types: MatrixTypes, shape: [u32; 3], subgroup: u32) -> bool {
    workgroup::gathered_conv_subgroup_shape(types, shape, subgroup).is_some()
}

/// Whether an input gradient decomposes into stride phases: any strided one.
pub(crate) fn phased_grad_input(params: &crate::kernels::conv::Params) -> bool {
    params.stride > 1
}

/// A typed weight gradient, when the device runs the subgroup-tiled kernel:
/// vector loads for pointwise convolutions
/// ([`workgroup::generate_subgroup_pointwise_weight_grad`]), gathered elements
/// for the rest ([`workgroup::generate_subgroup_gathered_weight_grad`]).
pub(crate) fn generate_subgroup_weight_grad(
    types: MatrixTypes,
    shape: [u32; 3],
    subgroup: u32,
    params: &crate::kernels::conv::Params,
) -> Option<ShaderModule> {
    let tile = conv_tile_for(ConvProduct::WeightGradient, params, subgroup);
    if workgroup::pointwise_conv_subgroup_shape(types, shape, subgroup, params).is_some() {
        return Some(workgroup::generate_subgroup_pointwise_weight_grad(
            tile, types, shape, subgroup, params,
        ));
    }
    workgroup::gathered_conv_subgroup_shape(types, shape, subgroup)?;
    Some(workgroup::generate_subgroup_gathered_weight_grad(
        tile, types, shape, subgroup, params,
    ))
}

/// [`generate_module_coop`] reading B in `format` (`F32`, or `F16` with
/// f16-input tiles, where staging loads the stored half values without a
/// conversion), specialized to `subgroup`-wide subgroups (8, 16, 32, or 64;
/// `0` defaults to 32).
pub fn generate_module_coop_weighted(
    group: ShaderGroup,
    config: &CoopConfig,
    format: WeightFormat,
    subgroup: u32,
) -> ShaderModule {
    let (fused_add, variant) =
        coop_shape(group).unwrap_or_else(|| panic!("no cooperative form for {group:?}"));
    gen_matmul_coop_stored(
        fused_add, variant, config, None, None, 1, 0, format, None, subgroup,
    )
}

/// Pack `count` same-A matmuls into one dispatch (`workgroups.z = count`).
/// Each z-slice uses `matrix_b{i}` / `matrix_c{i}`.
///
/// When `coop` is `Some`, specializes to `subgroup`-wide subgroups (8, 16, 32,
/// or 64; `0` defaults to 32).
pub fn generate_horizontal_matmul(
    group: ShaderGroup,
    count: u32,
    coop: Option<&CoopConfig>,
    subgroup: u32,
) -> ShaderModule {
    generate_horizontal_matmul_with_modifiers(group, count, coop, false, None, None, 0, subgroup)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_horizontal_matmul_with_modifiers(
    group: ShaderGroup,
    count: u32,
    coop: Option<&CoopConfig>,
    small_tile: bool,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    epilogue_slices: u32,
    subgroup: u32,
) -> ShaderModule {
    assert!((2..=3).contains(&count));
    let epi_slices = if epilogue.is_none() {
        0
    } else if epilogue_slices == 0 {
        count
    } else {
        epilogue_slices
    };
    match coop {
        Some(config) => {
            let (fused_add, variant) =
                coop_shape(group).unwrap_or_else(|| panic!("no cooperative form for {group:?}"));
            gen_matmul_coop_stored(
                fused_add,
                variant,
                config,
                prologue,
                epilogue,
                count,
                epi_slices,
                WeightFormat::F32,
                None,
                subgroup,
            )
        }
        None => {
            let options = if small_tile {
                MatMulOptions {
                    tile: MatMulTile::Small,
                    ..MatMulOptions::default()
                }
            } else {
                MatMulOptions::default()
            };
            generate_partitioned_matmul(group, prologue, epilogue, options, 1, count, epi_slices)
        }
    }
}

/// Compose declarations and kernel functions through named slots, before parsing.
fn matmul_module_mixed(
    source: &str,
    bare_source: Option<&str>,
    b_storage: &str,
    coop_threads: Option<u32>,
    count: u32,
    epilogue_slices: u32,
) -> ShaderModule {
    let interface = include_str!("shaders/matmul_entry.wgsl");
    let workgroup_size = coop_threads.map_or_else(|| "16, 16".to_owned(), |n| n.to_string());
    let coop = coop_threads.is_some();
    let entry = |name: &str, compute: bool| {
        preprocess(
            template_section(
                interface,
                if compute {
                    "entry_signature"
                } else {
                    "helper_signature"
                },
            ),
            &[
                ("$NAME", name),
                ("$WORKGROUP_SIZE", &workgroup_size),
                (
                    "$SUBGROUP",
                    if !coop {
                        ""
                    } else if compute {
                        ", @builtin(subgroup_id) sg: u32, @builtin(subgroup_size) sg_size: u32"
                    } else {
                        ", sg: u32, sg_size: u32"
                    },
                ),
            ],
        )
    };
    let mut bindings = String::new();
    let mut kernels = String::new();
    let mut calls = String::new();
    for i in 0..count {
        let suffix = if count == 1 {
            String::new()
        } else {
            i.to_string()
        };
        let b = format!("matrix_b{suffix}");
        let c = format!("matrix_c{suffix}");
        bindings.push_str(&preprocess(
            template_section(interface, "bindings"),
            &[
                ("$B_BUFFER", &b),
                ("$C_BUFFER", &c),
                ("$B_STORAGE", b_storage),
            ],
        ));
        let name = if count == 1 {
            "main".to_owned()
        } else {
            format!("horiz_{i}")
        };
        let epi_slice = if count == 1 {
            String::new()
        } else {
            format!("_s{i}")
        };
        let slice_src = if i < epilogue_slices {
            source
        } else {
            bare_source.unwrap_or(source)
        };
        kernels.push_str(&preprocess(
            template_section(slice_src, "kernel"),
            &[
                ("$ENTRY_SIGNATURE", &entry(&name, count == 1)),
                ("$B_BUFFER", &b),
                ("$C_BUFFER", &c),
                ("$EPI_SLICE", &epi_slice),
            ],
        ));
        if count > 1 {
            let condition = if i == 0 {
                format!("if wgid.z == {i}u")
            } else if i + 1 == count {
                "else".to_owned()
            } else {
                format!("else if wgid.z == {i}u")
            };
            calls.push_str(&preprocess(
                template_section(interface, "call"),
                &[
                    ("$CONDITION", &condition),
                    ("$NAME", &name),
                    ("$SUBGROUP_ARG", if coop { ", sg, sg_size" } else { "" }),
                ],
            ));
        }
    }
    let mut source = preprocess(
        template_section(source, "header"),
        &[("$MATRIX_BINDINGS", &bindings)],
    );
    source.push_str(&kernels);
    if count > 1 {
        source.push_str(&preprocess(
            template_section(interface, "dispatch"),
            &[
                ("$ENTRY_SIGNATURE", &entry("main", true)),
                ("$CALLS", &calls),
            ],
        ));
    }
    let module = ShaderModule::new(&source);
    match coop_threads {
        Some(wg) => module.with_subgroup(0, [wg, 1, 1]),
        None => module,
    }
}

/// Generate WGSL source for a shader group.
pub fn generate_wgsl(group: ShaderGroup) -> String {
    generate_module(group, MatmulKnobs::default()).source
}

// ---------------------------------------------------------------------------
// matmul.wgsl — 4×4 register-tiled matrix multiply (64×64 output tiles)
//
// Workgroup [16, 16, 1] = 256 threads, dispatched as [ceil(N/64), ceil(M/64), 1].
// Each thread computes a 4×4 sub-tile of the output using register blocking.
// Shared memory tiles: shared_a[64*16], shared_b[16*64].
// ---------------------------------------------------------------------------

/// Register-tiled matmul: C = A × B via WGSL with shared memory.
///
/// BM=64, BN=64, KTILE=16, TM=4, TN=4.
/// Workgroup [16, 16, 1], dispatched as [ceil(N/64), ceil(M/64), 1].
///
/// Template variables for global memory indices:
const MATMUL_A_FWD: &str = "a_row * params.k + a_col"; // A[m,k] row-major
const MATMUL_B_FWD: &str = "b_row * params.n + b_col"; // B[k,n] row-major
const MATMUL_A_AT: &str = "a_col * params.m + a_row"; // A^T[m,k] = A[k*M+m]
const MATMUL_B_BT: &str = "b_col * params.k + b_row"; // B^T[k,n] = B[n*K+k]

/// Thread-to-tile mapping for coalesced global memory access.
///
/// Large-tile (64×64) load mappings. Adjacent threads follow each operand's
/// fast dimension: the selected K extent for A[M,K] and B[N,K], or the
/// output tile width for A[K,M] and B[K,N].
const A_ROW_FWD: &str = "flat / $K_TILE_U"; // M varies slowly (good for [M,K])
const A_COL_FWD: &str = "flat % $K_TILE_U"; // K varies fast (coalesced in [M,K])
const A_ROW_AT: &str = "flat % $BM_U"; // M varies fast (coalesced in [K,M])
const A_COL_AT: &str = "flat / $BM_U"; // K varies slowly
const B_ROW_FWD: &str = "flat / $BN_U"; // K varies slowly (good for [K,N])
const B_COL_FWD: &str = "flat % $BN_U"; // N varies fast (coalesced in [K,N])
const B_ROW_BT: &str = "flat % $K_TILE_U"; // K varies fast (coalesced in [N,K])
const B_COL_BT: &str = "flat / $K_TILE_U"; // N varies slowly

/// Tile geometry for the register-tiled scalar matmul skeleton.
///
/// Public because the epilogue generators are driven by the runtime's
/// small-tile demotion: a dispatch whose workgroup count was recomputed
/// for 32×32 tiles must be paired with a 32×32 shader, so the choice
/// travels with `Dispatch::use_small_tiles` into the pipeline key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatMulTile {
    /// BM=BN=64, TM=TN=4 — the default tile.
    #[default]
    Large,
    /// BM=BN=32, TM=TN=2 — 4× more workgroups for low-occupancy shapes.
    Small,
    /// BM=BN=16, TM=TN=1 — one output per thread when 32-wide tiles still
    /// leave the device idle.
    Occupancy,
    /// Short-M or other non-square block. `bm` and `bn` are multiples of 16.
    Rect { bm: u32, bn: u32 },
}

impl MatMulTile {
    fn bm(self) -> u32 {
        match self {
            MatMulTile::Large => 64,
            MatMulTile::Small => 32,
            MatMulTile::Occupancy => 16,
            MatMulTile::Rect { bm, .. } => bm,
        }
    }
    fn bn(self) -> u32 {
        match self {
            MatMulTile::Large => 64,
            MatMulTile::Small => 32,
            MatMulTile::Occupancy => 16,
            MatMulTile::Rect { bn, .. } => bn,
        }
    }
    fn tm(self) -> u32 {
        self.bm() / 16
    }
    fn tn(self) -> u32 {
        self.bn() / 16
    }
}

/// One straight-line copy of the register tile per K step. Each step is its
/// own block so the `let` accumulators can be repeated.
fn unroll_k_math(compute_body: &str, k_tile: u32) -> String {
    let mut out = String::new();
    for kk in 0..k_tile {
        out.push_str("{\n");
        out.push_str(&compute_body.replace("kk", &format!("{kk}u")));
        out.push_str("}\n");
    }
    out
}

/// Generate the unrolled `(acc_decl, compute_body, acc_array)` sections of
/// the tiled-matmul skeleton for a TM×TN register tile.
fn tiled_matmul_body(
    tile: MatMulTile,
    k_tile: u32,
    interleave_columns: bool,
) -> (String, String, String) {
    tiled_gemm_body(
        tile.tm(),
        tile.tn(),
        k_tile + 1,
        tile.bn() + 1,
        interleave_columns,
    )
}

/// An optimizer kernel over the segments of one arena chunk.
fn optimizer_module(source: &str) -> ShaderModule {
    ShaderModule::new(&format!(
        "{}\n{source}",
        include_str!("shaders/optimizer_segments.wgsl")
    ))
}

/// Generate a split-K `SumRows` reduction shader with a fused [`crate::compile::StoreSlot`]
/// (pointwise DAG + optional extra inputs + optional neighbour stage +
/// optional output scatter).
///
/// The `Params` uniform uses `[splits, total_elems, mat_m, mat_n]` (`16 bytes`,
/// matching `UnaryData` layout), always executing the 256-column serial-row
/// reduction (`1 thread per output element`).
///
/// A neighbour stage needs the reduced value of the element's partner in
/// the same row. The thread sums that column of partials as well, so the
/// product ahead of it keeps its K partitions: each thread reads `2 * splits`
/// partial values where the unfused chain read `splits` here and two more in
/// a separate rotation pass.
pub(crate) fn generate_sum_rows_with_epilogue(
    epilogue: &crate::compile::MatMulEpilogue,
) -> ShaderModule {
    use std::fmt::Write;
    assert!(
        epilogue.neighbour.is_none() || epilogue.paired.is_none(),
        "SumRows epilogue does not combine a neighbour stage with a paired store"
    );
    let env = crate::compile::slot::CoordEnv {
        m: "params.mat_m",
        n: "params.mat_n",
        ..crate::compile::slot::CoordEnv::STORE_DEFAULT
    };
    let (epi_decl, epi_body) = matmul_epilogue_to_wgsl_with_env(epilogue, &env);
    let cache_rows = epilogue
        .scatter
        .as_ref()
        .and_then(crate::compile::IndexMap::cache_write_rows);

    let mut s = String::from(
        "struct Params {\n\
             m: u32,\n\
             n: u32,\n\
             mat_m: u32,\n\
             mat_n: u32,\n\
         }\n\n\
         var<storage> src: array<f32>;\n\
         var<storage, read_write> dst: array<f32>;\n\
         var<uniform> params: Params;\n",
    );
    if !epi_decl.is_empty() {
        let _ = writeln!(s, "{epi_decl}");
    }
    if cache_rows.is_some() {
        s.push_str("var<storage> scatter_pos_buf: array<u32>;\n");
    }
    let epi_paired = matmul_epilogue_paired_body_with_suffix(epilogue, &env, "");
    let _ = writeln!(
        s,
        "fn apply_epilogue(val_in: f32, row: u32, col: u32, batch_row: u32, idx: u32, out_idx: u32) -> f32 {{\n    \
             var val = val_in;\n    \
             {epi_body}\n    \
             return val;\n\
         }}"
    );
    if let Some((ref paired_body, _)) = epi_paired {
        let _ = writeln!(
            s,
            "fn apply_epilogue_paired(val_in: f32, row: u32, col: u32, batch_row: u32, idx: u32, out_idx: u32) -> f32 {{\n    \
                 var val = val_in;\n    \
                 {paired_body}\n    \
                 return val;\n\
             }}"
        );
    }
    // Sum the partials of element `at` into `into`. Split-K products
    // commonly leave eight partials; a fixed bound lets the driver unroll.
    let sum = |into: &str, at: &str| {
        format!(
            "        var {into} = 0.0;\n        \
                 if params.m == 8u {{\n            \
                     for (var s = 0u; s < 8u; s += 1u) {{\n                \
                         {into} += src[s * params.n + {at}];\n            \
                     }}\n        \
                 }} else {{\n            \
                     for (var s = 0u; s < params.m; s += 1u) {{\n                \
                         {into} += src[s * params.n + {at}];\n            \
                     }}\n        \
                 }}\n"
        )
    };
    let _ = writeln!(
        s,
        "\n@compute @workgroup_size(32, 8)\n\
         fn sum_rows(\n    \
             @builtin(workgroup_id) wgid: vec3<u32>,\n    \
             @builtin(local_invocation_id) lid: vec3<u32>,\n\
         ) {{\n    \
             let idx = wgid.x * 256u + lid.y * 32u + lid.x;\n    \
             if idx < params.n {{\n        \
                 let batch_row = idx / params.mat_n;\n        \
                 let row = batch_row % params.mat_m;\n        \
                 let col = idx % params.mat_n;"
    );
    s.push_str(&sum("acc", "idx"));
    // `value(out_idx)` is the WGSL expression stored at `out_idx`.
    let value: Box<dyn Fn(&str) -> String> = if let Some(ref stage) = epilogue.neighbour {
        // The stage runs after the pointwise DAG, as in the tiled kernels:
        // both members of the pair go through the DAG at their own
        // coordinates, then rotate.
        let (head_dim, theta_expr, pos_expr, inverse) = pairwise_rope_exprs(stage, "row");
        let sin_expr = if inverse { "-sin(angle)" } else { "sin(angle)" };
        let half_head = head_dim / 2;
        let _ = writeln!(
            s,
            "        let in_head = col % {head_dim}u;\n        \
                 let is_first = in_head < {half_head}u;\n        \
                 let pair_in_head = select(in_head - {half_head}u, in_head, is_first);\n        \
                 let partner_col = select(col - {half_head}u, col + {half_head}u, is_first);\n        \
                 let partner_idx = batch_row * params.mat_n + partner_col;"
        );
        s.push_str(&sum("partner_acc", "partner_idx"));
        let _ = writeln!(
            s,
            "        let own = apply_epilogue(acc, row, col, batch_row, idx, idx);\n        \
                 let partner = apply_epilogue(partner_acc, row, partner_col, batch_row, partner_idx, partner_idx);\n        \
                 let v0 = select(partner, own, is_first);\n        \
                 let v1 = select(own, partner, is_first);\n        \
                 let rope_pos = {pos_expr};\n        \
                 let angle = f32(rope_pos) * pow({theta_expr}, -2.0 * f32(pair_in_head) / f32({head_dim}u));\n        \
                 let cos_v = cos(angle);\n        \
                 let sin_v = {sin_expr};\n        \
                 let rotated = select(v0 * sin_v + v1 * cos_v, v0 * cos_v - v1 * sin_v, is_first);"
        );
        Box::new(|_| "rotated".to_string())
    } else {
        Box::new(|out_idx| format!("apply_epilogue(acc, row, col, batch_row, idx, {out_idx})"))
    };
    if let Some(limit) = cache_rows {
        let _ = writeln!(
            s,
            "        let cache_pos = scatter_pos_buf[0u];\n        \
                 if cache_pos < {limit}u {{\n            \
                     let out_idx = cache_pos * params.mat_n + col;\n            \
                     dst[out_idx] = {};\n        \
                 }}",
            value("out_idx")
        );
    } else {
        let scatter_expr = output_scatter_expr(
            epilogue.scatter.as_ref(),
            "idx",
            "0u",
            "row",
            "col",
            "params.mat_m",
        );
        let _ = writeln!(
            s,
            "        let out_idx = {scatter_expr};\n        \
                 dst[out_idx] = {};",
            value("out_idx")
        );
        if let Some((_, offset)) = epi_paired {
            let _ = writeln!(
                s,
                "        dst[out_idx + {offset}u] = apply_epilogue_paired(acc, row, col, batch_row, idx, out_idx);"
            );
        }
    }
    s.push_str("    }\n}\n");
    ShaderModule::new(&s)
}

/// Generate the direct register-tiled product `C[z] = A[z]·B[z]` for row-major
/// `A` `[m, k]`, `B` `[k, n]` and `C` `[m, n]`, with image `z` on the grid's Z
/// axis and the dimensions baked in.
///
/// Global thread `g` owns rows `(g / (n/4))·R .. +R` and the vec4 column
/// `g % (n/4)`. Per four-deep step it reads four vec4 rows of B and one vec4
/// of A per row (or through a fused `load_a(gr, tc)` hook when `prologue` is
/// present), and accumulates `R` vec4s. Rows past `m` read the last row and are
/// not stored.
///
/// A 1×1 convolution is the same product per image, `out[Co, HW] = W[Co, Ci]
/// · x[Ci, HW]`: it binds its weight as A, shared by every image, its input
/// as B and its output as C ([`ProductBindings::Conv`]).
/// Direct register-blocked matmul (`Kernel::RegisterMatmul`) for `Plain`,
/// `TransposedA`, and `TransposedB` layouts, with optional `LoadSlot` prologue
/// (`Plain`/`TransposedB`) and `StoreSlot` epilogue/scatter.
pub(crate) fn generate_register_matmul(
    [m, n, k]: [u32; 3],
    tile: crate::kernels::matmul::RegisterTile,
    layout: crate::kernels::matmul::Layout,
    bindings: ProductBindings,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    use crate::kernels::matmul::Layout;
    use std::fmt::Write;
    assert!(
        matches!(
            layout,
            Layout::Plain | Layout::TransposedA | Layout::TransposedB
        ),
        "register matmul supports Plain, TransposedA, and TransposedB only, got {layout:?}"
    );
    let transposed_a = layout == Layout::TransposedA;
    let transposed_b = layout == Layout::TransposedB;
    let crate::kernels::matmul::RegisterTile { rows, threads } = tile;
    let (n4, k4) = (n / 4, k / 4);
    let (a, b, c, a_stride) = match bindings {
        ProductBindings::Matmul => ("matrix_a", "matrix_b", "matrix_c", m * k4),
        ProductBindings::Conv => {
            assert_eq!(
                layout,
                Layout::Plain,
                "convolution register product requires Plain layout"
            );
            ("weight", "src", "dst", 0)
        }
    };
    if prologue.is_some() {
        assert_eq!(
            bindings,
            ProductBindings::Matmul,
            "register matmul prologue requires Matmul bindings"
        );
        assert!(
            !transposed_a,
            "register matmul prologue is not supported on TransposedA"
        );
    }
    let scatter = epilogue.and_then(|e| e.scatter.as_ref());
    let m_dim_str = format!("{m}u");
    let n_dim_str = format!("{n}u");
    let k_dim_str = format!("{k}u");
    let epi_env = crate::compile::slot::CoordEnv {
        m: &m_dim_str,
        n: &n_dim_str,
        k_dim: &k_dim_str,
        ..crate::compile::slot::CoordEnv::STORE_DEFAULT
    };
    let epi_scopes: Vec<HoistScope> = epilogue.map_or_else(Vec::new, |e| {
        e.inputs
            .iter()
            .map(|inp| classify_store_input_hoist(&inp.map))
            .collect()
    });
    let epi_hoist_params = hoisted_epilogue_params(&epi_scopes);
    let epi_decl = epilogue
        .map(|e| matmul_epilogue_decls_horizontal(e, false, 1))
        .unwrap_or_default();
    let epi_body = epilogue
        .map(|e| emit_store_dag_body_hoisted(&e.dag, &e.inputs, &epi_env, &epi_scopes))
        .unwrap_or_default();
    let epi_paired = epilogue.and_then(|e| {
        let paired = e.paired.as_ref()?;
        Some((
            emit_store_dag_body_hoisted(&paired.dag, &e.inputs, &epi_env, &epi_scopes),
            paired.offset,
        ))
    });
    let epi_uses_erf = epilogue
        .is_some_and(|e| e.dag.uses_erf() || e.paired.as_ref().is_some_and(|p| p.dag.uses_erf()));
    let a_storage = if prologue.is_some() || transposed_a {
        "array<f32>"
    } else {
        "array<vec4<f32>>"
    };
    let c_storage = if scatter.is_some() {
        "array<f32>"
    } else {
        "array<vec4<f32>>"
    };
    let mut s = String::new();
    let _ = writeln!(
        s,
        "var<storage> {a}: {a_storage};\n\
         var<storage> {b}: array<vec4<f32>>;\n\
         var<storage, read_write> {c}: {c_storage};"
    );
    if let Some(pro) = prologue {
        let m_str = format!("{m}u");
        let k_str = format!("{k}u");
        let flat_expr = format!("gr * {k}u + tc");
        let pro_env = crate::compile::slot::CoordEnv {
            row: "gr",
            k: "tc",
            flat: &flat_expr,
            m: &m_str,
            k_dim: &k_str,
            indirection_buf: "gather_idx_buf",
            ..crate::compile::slot::CoordEnv::STORE_DEFAULT
        };
        let mut factor_exprs = Vec::with_capacity(pro.inputs.len());
        for (i, inp) in pro.inputs.iter().enumerate() {
            let name = format!("prologue_buf_{i}");
            let _ = writeln!(s, "var<storage> {name}: array<f32>;");
            factor_exprs.push(format!("{name}[{}]", inp.map.emit_wgsl(&pro_env)));
        }
        if let Some(ref gather) = pro.gather {
            let _ = writeln!(s, "{}", input_gather_elem_decl_with_k(gather, &k_str));
        }
        if !epi_uses_erf
            && pro
                .dag
                .as_ref()
                .is_some_and(crate::schedule::PointwiseDAG::uses_erf)
        {
            let _ = writeln!(s, "{}", crate::schedule::ERF_WGSL.trim_end());
        }
        let load_raw = if pro.gather.is_some() {
            "var a_val = gather_a_elem(gr, tc);".to_string()
        } else {
            format!("var a_val = matrix_a[gr * {k}u + tc];")
        };
        let paired_expr = pro.gather.as_ref().and_then(|g| {
            g.paired_offset
                .map(|offset| g.map.with_added_base(offset).emit_wgsl(&pro_env))
        });
        let apply_body = if let Some(ref dag) = pro.dag {
            let expected_inputs = if paired_expr.is_some() { 2 } else { 1 } + factor_exprs.len();
            assert_eq!(
                dag.n_inputs as usize, expected_inputs,
                "register matmul prologue DAG input count ({}) must equal {expected_inputs}",
                dag.n_inputs,
            );
            let body = dag.emit_body(|idx| {
                if idx == 0 {
                    "a_val".to_string()
                } else if let Some(ref second_idx) = paired_expr {
                    if idx == 1 {
                        format!("matrix_a[{second_idx}]")
                    } else {
                        factor_exprs[(idx - 2) as usize].clone()
                    }
                } else {
                    factor_exprs[(idx - 1) as usize].clone()
                }
            });
            format!("{}\n    a_val = v{};", body.trim_end(), dag.output)
        } else if !factor_exprs.is_empty() {
            format!("a_val = a_val * {};", factor_exprs.join(" * "))
        } else {
            String::new()
        };
        let _ = writeln!(
            s,
            "fn load_a(gr: u32, tc: u32) -> f32 {{\n    \
                 {load_raw}\n    \
                 {apply_body}\n    \
                 return a_val;\n\
             }}"
        );
    }
    if !epi_decl.is_empty() {
        let _ = writeln!(s, "{epi_decl}");
    }
    if epilogue.is_some() {
        let _ = writeln!(
            s,
            "fn apply_epilogue(val_in: f32, row: u32, col: u32, batch_row: u32, idx: u32, out_idx: u32{epi_hoist_params}) -> f32 {{\n    \
                 var val = val_in;\n    \
                 {epi_body}\n    \
                 return val;\n\
             }}"
        );
        if let Some((ref paired_body, _)) = epi_paired {
            let _ = writeln!(
                s,
                "fn apply_epilogue_paired(val_in: f32, row: u32, col: u32, batch_row: u32, idx: u32, out_idx: u32{epi_hoist_params}) -> f32 {{\n    \
                     var val = val_in;\n    \
                     {paired_body}\n    \
                     return val;\n\
                 }}"
            );
        }
    }
    let bbase_expr = if transposed_b {
        format!("wid.z * {}u + col * {}u", n * k4, 4 * k4)
    } else {
        format!("wid.z * {}u + col", k * n4)
    };
    let _ = writeln!(
        s,
        "\n@compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n    \
             let g = wid.x * {threads}u + lid.x;\n    \
             let col = g % {n4}u;\n    \
             let r0 = (g / {n4}u) * {rows}u;\n    \
             let bbase = {bbase_expr};\n    \
             let cbase = wid.z * {}u + col;",
        m * n4,
    );
    if prologue.is_none() {
        if transposed_a {
            let _ = writeln!(s, "    let abase = wid.z * {}u;", k * m);
        } else {
            let _ = writeln!(s, "    let abase = wid.z * {a_stride}u;");
        }
    }
    // Threads past the last row block, and rows past `m`, read the last row.
    for i in 0..rows {
        if prologue.is_some() || transposed_a {
            let _ = writeln!(s, "    let ar{i} = min(r0 + {i}u, {}u);", m - 1);
        } else {
            let _ = writeln!(
                s,
                "    let a{i} = abase + min(r0 + {i}u, {}u) * {k4}u;",
                m - 1
            );
        }
        let _ = writeln!(s, "    var acc{i} = vec4<f32>();");
    }
    if transposed_b {
        let _ = writeln!(
            s,
            "    for (var t = 0u; t < {k4}u; t++) {{\n        \
                 let b = bbase + t;"
        );
        for q in 0..4 {
            let _ = writeln!(s, "        let b{q} = {b}[b + {}u];", q * k4);
        }
    } else {
        let _ = writeln!(
            s,
            "    for (var t = 0u; t < {k4}u; t++) {{\n        \
                 let b = bbase + t * {}u;",
            4 * n4
        );
        for q in 0..4 {
            let _ = writeln!(s, "        let b{q} = {b}[b + {}u];", q * n4);
        }
    }
    if prologue.is_some() {
        s.push_str("        let k0 = t * 4u;\n");
    } else if transposed_a {
        let _ = writeln!(s, "        let a_row0 = abase + t * {}u;", 4 * m);
    }
    for i in 0..rows {
        if prologue.is_some() {
            let _ = writeln!(
                s,
                "        let x{i} = vec4<f32>(load_a(ar{i}, k0), load_a(ar{i}, k0 + 1u), load_a(ar{i}, k0 + 2u), load_a(ar{i}, k0 + 3u));"
            );
        } else if transposed_a {
            let _ = writeln!(
                s,
                "        let x{i} = vec4<f32>({a}[a_row0 + ar{i}], {a}[a_row0 + {m}u + ar{i}], {a}[a_row0 + {}u + ar{i}], {a}[a_row0 + {}u + ar{i}]);",
                2 * m,
                3 * m
            );
        } else {
            let _ = writeln!(s, "        let x{i} = {a}[a{i} + t];");
        }
        if transposed_b {
            let _ = writeln!(
                s,
                "        acc{i} += vec4<f32>(dot(x{i}, b0), dot(x{i}, b1), dot(x{i}, b2), dot(x{i}, b3));"
            );
        } else {
            let _ = writeln!(
                s,
                "        acc{i} += x{i}.x * b0 + x{i}.y * b1 + x{i}.z * b2 + x{i}.w * b3;"
            );
        }
    }
    s.push_str("    }\n");
    if let Some(epi) = epilogue {
        let has_pre_hoist = epi_scopes
            .iter()
            .any(|s| matches!(s, HoistScope::Uniform | HoistScope::PerCol));
        if has_pre_hoist {
            let _ = writeln!(s, "    if r0 < {m}u {{\n        let ecol0 = col * 4u;");
            for (idx, &scope) in epi_scopes.iter().enumerate() {
                match scope {
                    HoistScope::Uniform => {
                        let expr = epi.inputs[idx].map.emit_wgsl(&epi_env);
                        let _ = writeln!(s, "        let epi_u_{idx} = epi_buf_{idx}[{expr}];");
                    }
                    HoistScope::PerCol => {
                        for lane in 0..4usize {
                            let col_expr = if lane == 0 {
                                "ecol0".to_string()
                            } else {
                                format!("(ecol0 + {lane}u)")
                            };
                            let col_env = crate::compile::slot::CoordEnv {
                                col: &col_expr,
                                ..epi_env
                            };
                            let expr = epi.inputs[idx].map.emit_wgsl(&col_env);
                            let _ = writeln!(
                                s,
                                "        let epi_c_{idx}_{lane} = epi_buf_{idx}[{expr}];"
                            );
                        }
                    }
                    HoistScope::PerRow | HoistScope::PerElement => {}
                }
            }
        }
        let row_env = crate::compile::slot::CoordEnv {
            row: "erow",
            batch_row: "ebr",
            ..epi_env
        };
        let emit_row_hoists = |s: &mut String| {
            for (idx, &scope) in epi_scopes.iter().enumerate() {
                if scope == HoistScope::PerRow {
                    let expr = epi.inputs[idx].map.emit_wgsl(&row_env);
                    let _ = writeln!(s, "        let epi_r_{idx} = epi_buf_{idx}[{expr}];");
                }
            }
        };
        let lane_args: [String; 4] = std::array::from_fn(|l| hoisted_epilogue_args(&epi_scopes, l));
        if scatter.is_some() {
            let c_base_expr = format!("wid.z * {}u", m * n);
            let m_expr = format!("{m}u");
            let scatter_expr =
                output_scatter_expr(scatter, "eidx", &c_base_expr, "erow", "ecol", &m_expr);
            for i in 0..rows {
                let ecol0_decl = if has_pre_hoist {
                    ""
                } else {
                    "\n        let ecol0 = col * 4u;"
                };
                let _ = writeln!(
                    s,
                    "    if r0 + {i}u < {m}u {{\n        \
                         let erow = r0 + {i}u;\n        \
                         let ebr = wid.z * {m}u + erow;{ecol0_decl}\n        \
                         let eidx0 = wid.z * {}u + erow * {n}u + ecol0;",
                    m * n,
                );
                emit_row_hoists(&mut s);
                for (lane, comp) in ["x", "y", "z", "w"].iter().enumerate() {
                    let hargs = &lane_args[lane];
                    let paired_store = if let Some((_, offset)) = epi_paired {
                        format!(
                            "\n            {c}[out_idx + {offset}u] = apply_epilogue_paired(acc{i}.{comp}, erow, ecol, ebr, eidx, out_idx{hargs});"
                        )
                    } else {
                        String::new()
                    };
                    let _ = writeln!(
                        s,
                        "        {{\n            \
                             let ecol = ecol0 + {lane}u;\n            \
                             let eidx = eidx0 + {lane}u;\n            \
                             let out_idx = {scatter_expr};\n            \
                             {c}[out_idx] = apply_epilogue(acc{i}.{comp}, erow, ecol, ebr, eidx, out_idx{hargs});{paired_store}\n        \
                         }}"
                    );
                }
                s.push_str("    }\n");
            }
        } else {
            for i in 0..rows {
                let ecol0_decl = if has_pre_hoist {
                    ""
                } else {
                    "\n        let ecol0 = col * 4u;"
                };
                let _ = writeln!(
                    s,
                    "    if r0 + {i}u < {m}u {{\n        \
                         let erow = r0 + {i}u;\n        \
                         let ebr = wid.z * {m}u + erow;{ecol0_decl}\n        \
                         let eidx0 = wid.z * {}u + erow * {n}u + ecol0;",
                    m * n,
                );
                emit_row_hoists(&mut s);
                let _ = writeln!(
                    s,
                    "        {c}[cbase + erow * {n4}u] = vec4<f32>(\n            \
                         apply_epilogue(acc{i}.x, erow, ecol0, ebr, eidx0, eidx0{h0}),\n            \
                         apply_epilogue(acc{i}.y, erow, ecol0 + 1u, ebr, eidx0 + 1u, eidx0 + 1u{h1}),\n            \
                         apply_epilogue(acc{i}.z, erow, ecol0 + 2u, ebr, eidx0 + 2u, eidx0 + 2u{h2}),\n            \
                         apply_epilogue(acc{i}.w, erow, ecol0 + 3u, ebr, eidx0 + 3u, eidx0 + 3u{h3}),\n        \
                     );\n    \
                 }}",
                    h0 = lane_args[0],
                    h1 = lane_args[1],
                    h2 = lane_args[2],
                    h3 = lane_args[3],
                );
            }
        }
        if has_pre_hoist {
            s.push_str("    }\n");
        }
    } else {
        for i in 0..rows {
            let _ = writeln!(
                s,
                "    if r0 + {i}u < {m}u {{ {c}[cbase + (r0 + {i}u) * {n4}u] = acc{i}; }}"
            );
        }
    }
    s.push_str("}\n");
    ShaderModule::new(&s)
}

/// Which bindings a register product reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ProductBindings {
    /// `matrix_a`, `matrix_b`, `matrix_c`, one A per batch entry.
    Matmul,
    /// A 1×1 convolution's `weight` (A, shared), `src` (B) and `dst` (C).
    Conv,
}

/// Generate the direct register-blocked forward convolution for `params`
/// (the dispatch's `[batch, in_channels, in_h, in_w, out_channels, kernel_h,
/// kernel_w, stride, padding_h, out_h, out_w, padding_w]`), geometry baked in.
///
/// Thread `t` of workgroup `(x, y, z)` owns output channels
/// `y·C .. y·C+C` and the flattened output pixels `(x·T + t)·P .. +P` of image
/// `z`. Each pixel's input origin is decomposed once; the reduction over
/// `(ci, ky, kx)` then reads one weight per channel (the same address across
/// the workgroup) and one bounds-checked input per pixel. Pixels past the
/// end clamp to the last one, so every thread runs the full loop, and only
/// the stores are guarded.
pub(crate) fn generate_register_conv(
    params: &[u32],
    block: crate::kernels::conv::RegisterBlock,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    use std::fmt::Write;
    let &[_, ci, h, w, co, kh, kw, stride, pad_h, oh, ow, pad_w] = params else {
        panic!("Conv2d params layout: {params:?}");
    };
    let crate::kernels::conv::RegisterBlock {
        channels,
        pixels,
        threads,
    } = block;
    let spatial = oh * ow;
    let window = kh * kw;
    let reduction = ci * window;
    let scatter = epilogue.and_then(|e| e.scatter.as_ref());
    let co_dim_str = format!("{co}u");
    let sp_dim_str = format!("{spatial}u");
    let red_dim_str = format!("{reduction}u");
    let epi_env = crate::compile::slot::CoordEnv {
        m: &co_dim_str,
        n: &sp_dim_str,
        k_dim: &red_dim_str,
        ..crate::compile::slot::CoordEnv::STORE_DEFAULT
    };
    let epi_scopes: Vec<HoistScope> = epilogue.map_or_else(Vec::new, |e| {
        e.inputs
            .iter()
            .map(|inp| classify_store_input_hoist(&inp.map))
            .collect()
    });
    let epi_hoist_params = hoisted_epilogue_params(&epi_scopes);
    let epi_decl = epilogue
        .map(|e| matmul_epilogue_decls_horizontal(e, false, 1))
        .unwrap_or_default();
    let epi_body = epilogue
        .map(|e| emit_store_dag_body_hoisted(&e.dag, &e.inputs, &epi_env, &epi_scopes))
        .unwrap_or_default();
    let mut s = String::new();
    let _ = writeln!(
        s,
        "var<storage> src: array<f32>;\n\
         var<storage> weight: array<f32>;\n\
         var<storage, read_write> dst: array<f32>;"
    );
    if !epi_decl.is_empty() {
        let _ = writeln!(s, "{epi_decl}");
    }
    if epilogue.is_some() {
        let _ = writeln!(
            s,
            "fn apply_epilogue(val_in: f32, row: u32, col: u32, batch_row: u32, idx: u32, out_idx: u32{epi_hoist_params}) -> f32 {{\n    \
                 var val = val_in;\n    \
                 {epi_body}\n    \
                 return val;\n\
             }}"
        );
    }
    let _ = writeln!(
        s,
        "\n@compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n    \
             let first = (wid.x * {threads}u + lid.x) * {pixels}u;\n    \
             let co0 = wid.y * {channels}u;\n    \
             let input = wid.z * {}u;\n    \
             let output = wid.z * {}u;",
        ci * h * w,
        co * spatial,
    );
    for j in 0..pixels {
        let _ = writeln!(
            s,
            "    let p{j} = min(first + {j}u, {last}u);\n    \
                 let oy{j} = p{j} / {ow}u;\n    \
                 let iy{j} = i32(oy{j} * {stride}u) - {pad_h};\n    \
                 let ix{j} = i32((p{j} - oy{j} * {ow}u) * {stride}u) - {pad_w};",
            last = spatial - 1,
        );
    }
    // Rows past the output channels read the last row; their sums are
    // dropped. Clamp only when a block can pass the end: on Adreno 740 the
    // clamp made a 2×2 convolution 4× slower, presumably because the weight
    // loads no longer read as uniform across the workgroup.
    let partial = !co.is_multiple_of(channels);
    for i in 0..channels {
        let row = if partial {
            format!("min(co0 + {i}u, {}u)", co - 1)
        } else {
            format!("(co0 + {i}u)")
        };
        let _ = writeln!(s, "    let row{i} = {row} * {reduction}u;");
        for j in 0..pixels {
            let _ = writeln!(s, "    var acc{i}_{j} = 0.0;");
        }
    }
    let _ = writeln!(
        s,
        "    for (var c = 0u; c < {ci}u; c++) {{\n    \
             let plane = input + c * {}u;\n    \
             for (var ky = 0; ky < {kh}; ky++) {{\n    \
             for (var kx = 0; kx < {kw}; kx++) {{\n        \
                 let tap = c * {window}u + u32(ky * {kw} + kx);",
        h * w,
    );
    // Without padding every window lies inside the image, so the loads
    // need no checks. With it, the coordinates are clamped into the image
    // and the value masked. Adreno 740 (driver 0837.0.9) miscompiled the
    // earlier form, a load at a `select`ed index under a `select`ed value:
    // a 2×2 convolution 96 -> 32 at 35×47 with padding 1 and a 16×4 block
    // came out wrong, while the clamped form matches the reference and runs
    // as fast.
    let padded = pad_h != 0 || pad_w != 0;
    for j in 0..pixels {
        let _ = writeln!(
            s,
            "        let y{j} = iy{j} + ky;\n        \
                 let x{j} = ix{j} + kx;"
        );
        if padded {
            let _ = writeln!(
                s,
                "        let in{j} = y{j} >= 0 && y{j} < {h} && x{j} >= 0 && x{j} < {w};\n        \
                     let v{j} = src[plane + u32(clamp(y{j}, 0, {h} - 1)) * {w}u + u32(clamp(x{j}, 0, {w} - 1))] * f32(in{j});"
            );
        } else {
            let _ = writeln!(
                s,
                "        let v{j} = src[plane + u32(y{j}) * {w}u + u32(x{j})];"
            );
        }
    }
    for i in 0..channels {
        let _ = writeln!(s, "        let w{i} = weight[row{i} + tap];");
        for j in 0..pixels {
            let _ = writeln!(s, "        acc{i}_{j} += w{i} * v{j};");
        }
    }
    s.push_str("    }\n    }\n    }\n");
    if let Some(epi) = epilogue {
        let spatial_aligned = spatial.is_multiple_of(pixels);
        let co_expr = format!("{co}u");
        let scatter_expr = output_scatter_expr(scatter, "eidx", "output", "erow", "ecol", &co_expr);
        // When `spatial` is a multiple of `pixels`, `first` is a multiple of
        // `pixels` too, so either all `pixels` lanes are in-bounds or none are.
        if spatial_aligned {
            let _ = writeln!(s, "    if first < {spatial}u {{");
        }
        // Hoist uniform and per-pixel inputs once before the channel loop so
        // they do not repeat once per accumulator (which caused Intel's shader
        // compiler to serialize K-loop scoreboard tokens on register convs).
        for (idx, &scope) in epi_scopes.iter().enumerate() {
            match scope {
                HoistScope::Uniform => {
                    let expr = epi.inputs[idx].map.emit_wgsl(&epi_env);
                    if spatial_aligned {
                        let _ = writeln!(s, "        let epi_u_{idx} = epi_buf_{idx}[{expr}];");
                    } else {
                        let _ = writeln!(
                            s,
                            "    var epi_u_{idx} = 0.0;\n    if first < {spatial}u {{ epi_u_{idx} = epi_buf_{idx}[{expr}]; }}"
                        );
                    }
                }
                HoistScope::PerCol => {
                    for j in 0..pixels {
                        let col_expr = format!("(first + {j}u)");
                        let col_env = crate::compile::slot::CoordEnv {
                            col: &col_expr,
                            ..epi_env
                        };
                        let expr = epi.inputs[idx].map.emit_wgsl(&col_env);
                        if spatial_aligned {
                            let _ =
                                writeln!(s, "        let epi_c_{idx}_{j} = epi_buf_{idx}[{expr}];");
                        } else {
                            let _ = writeln!(
                                s,
                                "    var epi_c_{idx}_{j} = 0.0;\n    if first + {j}u < {spatial}u {{ epi_c_{idx}_{j} = epi_buf_{idx}[{expr}]; }}"
                            );
                        }
                    }
                }
                HoistScope::PerRow | HoistScope::PerElement => {}
            }
        }
        let row_env = crate::compile::slot::CoordEnv {
            row: "erow",
            batch_row: "ebr",
            ..epi_env
        };
        let pixel_args: Vec<String> = (0..pixels as usize)
            .map(|j| hoisted_epilogue_args(&epi_scopes, j))
            .collect();
        for i in 0..channels {
            if partial {
                let _ = writeln!(s, "    if co0 + {i}u < {co}u {{");
            } else {
                s.push_str("    {\n");
            }
            let _ = writeln!(
                s,
                "        let erow = co0 + {i}u;\n        \
                         let ebr = wid.z * {co}u + erow;"
            );
            for (idx, &scope) in epi_scopes.iter().enumerate() {
                if scope == HoistScope::PerRow {
                    let expr = epi.inputs[idx].map.emit_wgsl(&row_env);
                    let _ = writeln!(s, "        let epi_r_{idx} = epi_buf_{idx}[{expr}];");
                }
            }
            for j in 0..pixels {
                let hargs = &pixel_args[j as usize];
                if !spatial_aligned {
                    let _ = writeln!(s, "        if first + {j}u < {spatial}u {{");
                } else {
                    s.push_str("        {\n");
                }
                let _ = writeln!(
                    s,
                    "            let ecol = first + {j}u;\n            \
                                 let eidx = output + erow * {spatial}u + ecol;\n            \
                                 let out_idx = {scatter_expr};\n            \
                                 dst[out_idx] = apply_epilogue(acc{i}_{j}, erow, ecol, ebr, eidx, out_idx{hargs});\n        \
                             }}"
                );
            }
            s.push_str("    }\n");
        }
        if spatial_aligned {
            s.push_str("    }\n");
        }
    } else {
        for i in 0..channels {
            for j in 0..pixels {
                let _ = writeln!(
                    s,
                    "    if co0 + {i}u < {co}u && first + {j}u < {spatial}u {{ \
                     dst[output + (co0 + {i}u) * {spatial}u + first + {j}u] = acc{i}_{j}; }}"
                );
            }
        }
    }
    s.push_str("}\n");
    ShaderModule::new(&s)
}

/// Generate an ordinary scalar convolution with a measured K-tile candidate.
pub(crate) fn generate_conv_module(
    group: ShaderGroup,
    k_tile: u32,
    interleave_columns: bool,
    params: Option<&[u32]>,
) -> ShaderModule {
    generate_conv_module_with_epilogue(group, k_tile, interleave_columns, params, None)
}

/// Generate a scalar convolution with an optional fused epilogue (supported
/// on forward implicit-GEMM convolutions).
pub(crate) fn generate_conv_module_with_epilogue(
    group: ShaderGroup,
    k_tile: u32,
    interleave_columns: bool,
    params: Option<&[u32]>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    let (source, tile) = match group {
        ShaderGroup::Conv2dGemm => {
            return conv_forward_tiled(
                MatMulTile::Large,
                k_tile,
                interleave_columns,
                params,
                epilogue,
            );
        }
        ShaderGroup::Conv2dGemmSmall => {
            return conv_forward_tiled(
                MatMulTile::Small,
                k_tile,
                interleave_columns,
                params,
                epilogue,
            );
        }
        ShaderGroup::Conv2dGemm16 => {
            return conv_forward_tiled(
                MatMulTile::Occupancy,
                k_tile,
                interleave_columns,
                params,
                epilogue,
            );
        }
        ShaderGroup::Conv2dGradInputGemm => (
            include_str!("shaders/conv2d_grad_input_gemm.wgsl"),
            MatMulTile::Large,
        ),
        ShaderGroup::Conv2dGradInputGemmSmall => (
            include_str!("shaders/conv2d_grad_input_gemm.wgsl"),
            MatMulTile::Small,
        ),
        ShaderGroup::Conv2dGradInputGemm16 => (
            include_str!("shaders/conv2d_grad_input_gemm.wgsl"),
            MatMulTile::Occupancy,
        ),
        ShaderGroup::Conv2dGradWeightGemm => {
            return conv_grad_weight_tiled(
                MatMulTile::Large,
                false,
                k_tile,
                interleave_columns,
                params,
            );
        }
        ShaderGroup::Conv2dGradWeightGemmSmall => {
            return conv_grad_weight_tiled(
                MatMulTile::Small,
                false,
                k_tile,
                interleave_columns,
                params,
            );
        }
        ShaderGroup::Conv2dGradWeightGemm16 => {
            return conv_grad_weight_tiled(
                MatMulTile::Occupancy,
                false,
                k_tile,
                interleave_columns,
                params,
            );
        }
        ShaderGroup::Conv2dGradWeightGemmSplit => {
            return conv_grad_weight_tiled(
                MatMulTile::Large,
                true,
                k_tile,
                interleave_columns,
                params,
            );
        }
        ShaderGroup::Conv2dGradWeightGemmSplitSmall => {
            return conv_grad_weight_tiled(
                MatMulTile::Small,
                true,
                k_tile,
                interleave_columns,
                params,
            );
        }
        ShaderGroup::Conv2dGradWeightGemmSplit16 => {
            return conv_grad_weight_tiled(
                MatMulTile::Occupancy,
                true,
                k_tile,
                interleave_columns,
                params,
            );
        }
        _ => panic!("not an ordinary scalar convolution: {group:?}"),
    };
    conv_gemm_tiled(source, tile, k_tile, interleave_columns, params, epilogue)
}

/// Emit typed WGSL `fn store_c(...)` hook for scalar implicit-GEMM conv
/// templates (`conv2d_gemm.wgsl` and `conv2d_grad_input_gemm.wgsl`).
fn conv_store_hook_decl(epilogue: Option<&crate::compile::MatMulEpilogue>) -> String {
    if let Some(epi) = epilogue {
        let (decls, body) = matmul_epilogue_to_wgsl(epi);
        let store_idx = output_scatter_expr(
            epi.scatter.as_ref(),
            "idx",
            "n * output_stride",
            "row",
            "col",
            "m_total",
        );
        format!(
            "{decls}\n\
             fn store_c(n: u32, row: u32, col: u32, m_total: u32, output_stride: u32, idx: u32, val_in: f32) {{\n\
                 let batch_row = n * m_total + row;\n\
                 let out_idx = {store_idx};\n\
                 var val = val_in;\n\
                 {body}\n\
                 dst[out_idx] = val;\n\
             }}"
        )
    } else {
        template_section(include_str!("shaders/hook_defaults.wgsl"), "conv_store")
            .trim()
            .to_string()
    }
}

/// All three implicit-GEMM conv skeletons stage A at stride K and B at
/// stride BM, with BM·K/256 elements per thread.
fn conv_gemm_tiled(
    src: &str,
    tile: MatMulTile,
    k_tile: u32,
    interleave_columns: bool,
    params: Option<&[u32]>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    assert!(matches!(k_tile, 16 | 32));
    let bm = tile.bm();
    let tm = tile.tm();
    // Pad shared-memory strides by one so a wave that spans two rows does not
    // hit the same bank, matching the scalar matmul skeleton. The padding
    // column is never stored or read.
    let a_stride = k_tile + 1;
    let b_stride = bm + 1;
    let (acc_decl, compute_body, acc_array) =
        tiled_gemm_body(tm, tm, a_stride, b_stride, interleave_columns);
    let out_col = if interleave_columns {
        "tx + j * 16u".to_owned()
    } else {
        format!("tx * {tm}u + j")
    };
    let (declaration, divisor) = if let Some(values) = params {
        assert_eq!(values.len(), 16, "Conv2dParams layout");
        let arguments = values.iter().map(|v| format!("{v}u")).collect::<Vec<_>>();
        (
            format!("const params = Params({});", arguments.join(", ")),
            // Divisors are constants in this specialization, so integer `/`
            // is exact and lowers to a short multiply-high. The uniform shader
            // keeps the software reciprocal because its divisor is dynamic.
            crate::divisor::NATIVE_SHADER,
        )
    } else {
        (
            "var<uniform> params: Params;".into(),
            crate::divisor::SHADER,
        )
    };
    let epi_decl = conv_store_hook_decl(epilogue);
    let helpers = format!("{divisor}\n{}", include_str!("shaders/digits.wgsl"));
    let src = preprocess(
        src,
        &[
            ("$DIVISOR", &helpers),
            ("$PARAMS_TYPE", include_str!("shaders/conv2d_params.wgsl")),
            ("$EPILOGUE_DECL", &epi_decl),
            ("$PARAMS_DECL", &declaration),
            ("$BM_U", &format!("{bm}u")),
            ("$TM_U", &format!("{tm}u")),
            ("$KTILE_U", &format!("{k_tile}u")),
            ("$A_STRIDE_U", &format!("{a_stride}u")),
            ("$B_STRIDE_U", &format!("{b_stride}u")),
            ("$STAGE_EPT_U", &format!("{}u", bm * k_tile / 256)),
            ("$SHARED_A_SIZE", &(bm * a_stride).to_string()),
            ("$SHARED_B_SIZE", &(k_tile * b_stride).to_string()),
            ("$ACC_DECL", &acc_decl),
            ("$COMPUTE_BODY", &compute_body),
            ("$ACC_ARRAY", &acc_array),
            ("$OUT_COL", &out_col),
        ],
    );
    ShaderModule::new(&src)
}

/// The forward convolution's B rows can carry their (ci, kh, kw) digits
/// across K stages. The uniform shader splits them once per thread, because
/// its remainders divide by dynamic values. With constant divisors a split
/// per stage is cheap, and it measured faster than carrying the digits.
fn conv_forward_tiled(
    tile: MatMulTile,
    k_tile: u32,
    interleave_columns: bool,
    params: Option<&[u32]>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    let split = |start: &str| {
        format!(
            "var b_k = split_digits({start}tid / $BM_U, params.kernel_h, params.kernel_w, params.kernel_w_multiplier, params.kernel_hw_multiplier);"
        )
    };
    let (once, per_stage) = if params.is_some() {
        (String::new(), split("t + "))
    } else {
        (split(""), String::new())
    };
    let source = preprocess(
        include_str!("shaders/conv2d_gemm.wgsl"),
        &[("$B_DIGITS_ONCE", &once), ("$B_DIGITS_STAGE", &per_stage)],
    );
    conv_gemm_tiled(&source, tile, k_tile, interleave_columns, params, epilogue)
}

fn conv_grad_weight_tiled(
    tile: MatMulTile,
    split_k: bool,
    k_tile: u32,
    interleave_columns: bool,
    params: Option<&[u32]>,
) -> ShaderModule {
    assert!(!split_k || k_tile == 16, "split-K partitioning uses K=16");
    let (counts, range, start, end, offset) = if split_k {
        (
            ", @builtin(num_workgroups) counts: vec3<u32>",
            "let tiles = (k_total + 15u) / 16u;\n\
             let per_split = tiles / counts.z;\n\
             let extra = tiles - per_split * counts.z;\n\
             let first = wgid.z * per_split + min(wgid.z, extra);\n\
             let last = first + per_split + u32(wgid.z < extra);\n\
             let k_end = min(last * 16u, k_total);",
            "first * 16u",
            "k_end",
            "wgid.z * m_total * n_total + ",
        )
    } else {
        ("", "", "0u", "k_total", "")
    };
    let source = preprocess(
        include_str!("shaders/conv2d_grad_weight_gemm.wgsl"),
        &[
            ("$COUNTS", counts),
            ("$K_RANGE", range),
            ("$K_START", start),
            ("$K_END", end),
            ("$OUTPUT_OFFSET", offset),
        ],
    );
    conv_gemm_tiled(&source, tile, k_tile, interleave_columns, params, None)
}

/// Shared unroll generator for every register-tiled GEMM skeleton
/// (matmul.wgsl and the implicit-GEMM conv kernels): accumulator
/// declarations, the KTILE inner-loop FMA body, and the store array,
/// parameterized by register tile size and shared-memory strides.
fn tiled_gemm_body(
    tm: u32,
    tn: u32,
    a_stride: u32,
    b_stride: u32,
    interleave_columns: bool,
) -> (String, String, String) {
    use std::fmt::Write;

    let mut acc_decl = String::new();
    for i in 0..tm {
        for j in 0..tn {
            let _ = write!(acc_decl, "var s{i}_{j} = 0.0; ");
        }
        acc_decl.push_str("\n    ");
    }

    let mut body = String::new();
    for i in 0..tm {
        let _ = writeln!(
            body,
            "            let a{i} = shared_a[(ty * {tm}u + {i}u) * {a_stride}u + kk];"
        );
    }
    for j in 0..tn {
        let column = if interleave_columns {
            format!("tx + {j}u * 16u")
        } else {
            format!("tx * {tn}u + {j}u")
        };
        let _ = writeln!(
            body,
            "            let b{j} = shared_b[kk * {b_stride}u + {column}];"
        );
    }
    for i in 0..tm {
        body.push_str("            ");
        for j in 0..tn {
            let _ = write!(body, "s{i}_{j} += a{i} * b{j}; ");
        }
        body.push('\n');
    }

    let mut acc_array = format!("array<array<f32, {tn}>, {tm}>(\n");
    for i in 0..tm {
        let cols: Vec<String> = (0..tn).map(|j| format!("s{i}_{j}")).collect();
        let _ = writeln!(acc_array, "        array<f32, {tn}>({}),", cols.join(", "));
    }
    acc_array.push_str("    )");

    (acc_decl, body, acc_array)
}

/// Where the tiled skeleton reads A and B.
///
/// `*_idx` address the storage buffers; `*_row`/`*_col` split the flat
/// thread index across the shared tile, so they depend on the tile width
/// as well as on the transposition.
#[derive(Clone, Copy)]
struct MatMulIndexing<'a> {
    a_idx: &'a str,
    b_idx: &'a str,
    a_row: &'a str,
    a_col: &'a str,
    b_row: &'a str,
    b_col: &'a str,
    tile_row: &'a str,
    c_idx: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn matmul_vars_tiled(
    indexing: MatMulIndexing<'_>,
    fused_decl: &str,
    fused_expr: &str,
    prologue_decl: &str,
    prologue_cache_decl: &str,
    prologue_cache_init: &str,
    prologue_body: &str,
    has_gather: bool,
    epilogue_decl: &str,
    epilogue_body: &str,
    epilogue_paired: Option<(&str, u32)>,
    pairwise: Option<&crate::compile::NeighbourStage>,
    store_idx: &str,
    options: MatMulOptions,
    splits: u32,
    copies: u32,
    epilogue_slices: u32,
) -> ShaderModule {
    let MatMulIndexing {
        a_idx,
        b_idx,
        a_row,
        a_col,
        b_row,
        b_col,
        tile_row,
        c_idx,
    } = indexing;
    let MatMulOptions {
        format: b_mode,
        tile,
        knobs,
    } = options;
    let src = include_str!("shaders/matmul.wgsl");
    let full_decl = if epilogue_decl.is_empty() {
        fused_decl.to_string()
    } else {
        format!("{}\n{}", fused_decl, epilogue_decl)
    };
    let (pairwise_cache_decl, store_section) = if let Some(stage) = pairwise {
        let (head_dim, theta_expr, pos_expr, inverse) = pairwise_rope_exprs(stage, "row");
        let sin_expr = if inverse { "-sin(angle)" } else { "sin(angle)" };
        let bn = tile.bn();
        assert!(
            bn >= head_dim && bn.is_multiple_of(head_dim),
            "scalar matmul tile width {bn} must be a multiple of RoPE head_dim {head_dim}"
        );
        let half_head = head_dim / 2;
        let pre_epi = if epilogue_body.is_empty() {
            String::new()
        } else {
            format!(
                "let batch_row = row;\n\
                 let out_idx = idx;\n\
                 {epilogue_body}"
            )
        };
        let extra_decl = if prologue_cache_decl.is_empty() {
            format!("var<workgroup> pairwise_row: array<f32, {}>;", 16 * bn)
        } else {
            format!(
                "{prologue_cache_decl}\nvar<workgroup> pairwise_row: array<f32, {}>;",
                16 * bn
            )
        };
        let section = format!(
            "let s = $ACC_ARRAY;\n\
             for (var i = 0u; i < $TM_U; i++) {{\n\
                 let row = tile_row + ty * $TM_U + i;\n\
                 for (var j = 0u; j < $TN_U; j++) {{\n\
                     let lc = $OUTPUT_COLUMN;\n\
                     let col = tile_col + lc;\n\
                     var val = 0.0;\n\
                     if row < params.m && col < params.n {{\n\
                         let idx = ($C_INDEX) + split_id * params.m * params.n;\n\
                         val = s[i * $TN_U + j]{fused_expr};\n\
                         {pre_epi}\n\
                     }}\n\
                     pairwise_row[ty * $BN_U + lc] = val;\n\
                 }}\n\
                 workgroupBarrier();\n\
                 for (var j = 0u; j < $TN_U; j++) {{\n\
                     let lc = $OUTPUT_COLUMN;\n\
                     let col = tile_col + lc;\n\
                     if row < params.m && col < params.n {{\n\
                         let idx = ($C_INDEX) + split_id * params.m * params.n;\n\
                         let in_head = lc % {head_dim}u;\n\
                         let is_first = in_head < {half_head}u;\n\
                         let pair_in_head = select(in_head - {half_head}u, in_head, is_first);\n\
                         let partner_lc = select(lc - {half_head}u, lc + {half_head}u, is_first);\n\
                         let v0 = pairwise_row[ty * $BN_U + select(partner_lc, lc, is_first)];\n\
                         let v1 = pairwise_row[ty * $BN_U + select(lc, partner_lc, is_first)];\n\
                         let rope_pos = {pos_expr};\n\
                         let angle = f32(rope_pos) * pow({theta_expr}, -2.0 * f32(pair_in_head) / f32({head_dim}u));\n\
                         let cos_v = cos(angle);\n\
                         let sin_v = {sin_expr};\n\
                         let val = select(v0 * sin_v + v1 * cos_v, v0 * cos_v - v1 * sin_v, is_first);\n\
                         let out_idx = {store_idx};\n\
                         $C_BUFFER[out_idx] = val;\n\
                     }}\n\
                 }}\n\
                 workgroupBarrier();\n\
             }}"
        );
        (extra_decl, section)
    } else {
        let store_body = if let Some((paired_body, offset)) = epilogue_paired {
            format!(
                "let batch_row = row;\n                let out_idx = {store_idx};\n                let acc_val = s[i * $TN_U + j]{fused_expr};\n                {{\n                    var val = acc_val;\n                    {epilogue_body}\n                    $C_BUFFER[out_idx] = val;\n                }}\n                {{\n                    var val = acc_val;\n                    {paired_body}\n                    $C_BUFFER[out_idx + {offset}u] = val;\n                }}"
            )
        } else if epilogue_body.is_empty() && store_idx == "idx" {
            format!("$C_BUFFER[idx] = s[i * $TN_U + j]{};", fused_expr)
        } else {
            format!(
                "let batch_row = row;\n                let out_idx = {store_idx};\n                var val = s[i * $TN_U + j]{};\n                {}\n                $C_BUFFER[out_idx] = val;",
                fused_expr, epilogue_body
            )
        };
        let section = format!(
            "let s = $ACC_ARRAY;\n\
             for (var i = 0u; i < $TM_U; i++) {{\n\
                 for (var j = 0u; j < $TN_U; j++) {{\n\
                     let row = tile_row + ty * $TM_U + i;\n\
                     let col = tile_col + $OUTPUT_COLUMN;\n\
                     if row < params.m && col < params.n {{\n\
                         let idx = ($C_INDEX) + split_id * params.m * params.n;\n\
                         {store_body}\n\
                     }}\n\
                 }}\n\
             }}"
        );
        (prologue_cache_decl.to_string(), section)
    };
    let (enable_f16, b_storage, b_load_expr, b_dequant_fn) = match b_mode {
        WeightFormat::F32 => (
            "",
            "array<f32>",
            format!("$B_BUFFER[select(0u, {}, in_bounds)]", b_idx),
            String::new(),
        ),
        WeightFormat::F16 => (
            "",
            "array<u32>",
            // Shift the wanted half into the low bits and convert only it: a
            // dynamic component index converts both halves and selects one.
            format!(
                "unpack2x16float($B_BUFFER[select(0u, {b_idx}, in_bounds) / 2u] >> ((select(0u, {b_idx}, in_bounds) & 1u) << 4u)).x"
            ),
            String::new(),
        ),
        WeightFormat::Q4 => (
            "",
            "array<u32>",
            "dequant_q4(select(0u, b_row, in_bounds), select(0u, b_col, in_bounds))".to_string(),
            format!("{F16_DECODE_FN}{Q4_DEQUANT_FN}"),
        ),
        WeightFormat::Q8 => (
            "",
            "array<u32>",
            "dequant_q8(select(0u, b_row, in_bounds), select(0u, b_col, in_bounds))".to_string(),
            format!("{F16_DECODE_FN}{Q8_DEQUANT_FN}"),
        ),
        WeightFormat::Q40 => (
            "",
            "array<u32>",
            "dequant_q40(select(0u, b_row, in_bounds), select(0u, b_col, in_bounds))".to_string(),
            format!("{F16_DECODE_FN}{Q40_DEQUANT_FN}"),
        ),
        WeightFormat::Q4K => (
            "",
            "array<u32>",
            "dequant_q4k(select(0u, b_row, in_bounds), select(0u, b_col, in_bounds))".to_string(),
            format!("{F16_DECODE_FN}{K_SCALE_MIN_FN}{Q4K_DEQUANT_FN}"),
        ),
        WeightFormat::Q6K => (
            "",
            "array<u32>",
            "dequant_q6k(select(0u, b_row, in_bounds), select(0u, b_col, in_bounds))".to_string(),
            format!("{F16_DECODE_FN}{Q6K_DEQUANT_FN}"),
        ),
        WeightFormat::Q5K => (
            "",
            "array<u32>",
            "dequant_q5k(select(0u, b_row, in_bounds), select(0u, b_col, in_bounds))".to_string(),
            format!("{F16_DECODE_FN}{K_SCALE_MIN_FN}{Q5K_DEQUANT_FN}"),
        ),
        WeightFormat::Q3K => (
            "",
            "array<u32>",
            "dequant_q3k(select(0u, b_row, in_bounds), select(0u, b_col, in_bounds))".to_string(),
            format!("{F16_DECODE_FN}{Q3K_DEQUANT_FN}"),
        ),
    };
    // Nibble-packed large tile: 32×64 B tile, 256 threads → each thread owns
    // 8 consecutive K of one column, which share a block header and, for Q4,
    // a single data word. Small tile and Q8 stay on the per-element path.
    let pack8 = match b_mode {
        WeightFormat::Q4 if tile == MatMulTile::Large => Some("dequant_q4_pack8"),
        WeightFormat::Q4K if tile == MatMulTile::Large => Some("dequant_q4k_pack8"),
        WeightFormat::Q6K if tile == MatMulTile::Large => Some("dequant_q6k_pack8"),
        WeightFormat::Q5K if tile == MatMulTile::Large => Some("dequant_q5k_pack8"),
        WeightFormat::Q3K if tile == MatMulTile::Large => Some("dequant_q3k_pack8"),
        _ => None,
    };
    let a_stage_body = if has_gather || !prologue_body.is_empty() {
        let a_load = if has_gather {
            "gather_a_elem(a_row, a_col)"
        } else {
            "matrix_a[$A_INDEX]"
        };
        let transform = if prologue_body.is_empty() {
            String::new()
        } else {
            format!(
                "\n                let gr = a_row;\n                let tc = a_col;\n                {prologue_body}"
            )
        };
        format!(
            "for (var e = 0u; e < $A_STAGE_EPT_U; e++) {{\n\
                let flat = tid + e * 256u;\n\
                let row_local = $A_ROW;\n\
                let col_local = $A_COL;\n\
                let a_row = tile_row + row_local;\n\
                let a_col = t + col_local;\n\
                var a_val = 0.0;\n\
                if (a_row < params.m) && (a_col < params.k) {{\n\
                    a_val = {a_load};{transform}\n\
                }}\n\
                shared_a[row_local * $A_STRIDE_U + col_local] = a_val;\n\
            }}"
        )
    } else {
        r"for (var e = 0u; e < $A_STAGE_EPT_U; e++) {
            let flat = tid + e * 256u;
            let row_local = $A_ROW;
            let col_local = $A_COL;
            let a_row = tile_row + row_local;
            let a_col = t + col_local;
            let in_bounds = (a_row < params.m) && (a_col < params.k);
            // `select` evaluates both arms: an index past the end reads element 0.
            shared_a[row_local * $A_STRIDE_U + col_local] = select(0.0, matrix_a[select(0u, $A_INDEX, in_bounds)], in_bounds);
        }"
        .to_string()
    };
    let b_stage_body = if let Some(pack8) = pack8 {
        format!(
            "\
        let n_local = tid % $BN_U;\n\
        let k_base = (tid / $BN_U) * 8u;\n\
        let b_col = tile_col + n_local;\n\
        // Blocks are 32 wide, so 8 values from inside K stay inside it;\n\
        // lanes past the matrix decode the first group and discard it.\n\
        let in_group = (t + k_base < params.k) && (b_col < params.n);\n\
        let unpacked = {pack8}(select(0u, t + k_base, in_group), select(0u, b_col, in_group));\n\
        for (var i = 0u; i < 8u; i++) {{\n\
            let b_row = t + k_base + i;\n\
            let in_bounds = (b_row < params.k) && (b_col < params.n);\n\
            shared_b[(k_base + i) * $B_STRIDE_U + n_local] = select(0.0, unpacked[i], in_bounds);\n\
        }}"
        )
    } else {
        "\
        for (var e = 0u; e < $B_STAGE_EPT_U; e++) {\n\
            let flat = tid + e * 256u;\n\
            let row_local = $B_ROW;\n\
            let col_local = $B_COL;\n\
            let b_row = t + row_local;\n\
            let b_col = tile_col + col_local;\n\
            let in_bounds = (b_row < params.k) && (b_col < params.n);\n\
            shared_b[row_local * $B_STRIDE_U + col_local] = select(0.0, $B_LOAD_EXPR, in_bounds);\n\
        }"
        .to_string()
    };
    let bm = tile.bm();
    let bn = tile.bn();
    let tm = tile.tm();
    let tn = tile.tn();
    // Block decoders have fixed layouts; plain F32/F16 share the same skeleton.
    let k_tile = match b_mode {
        WeightFormat::F32 | WeightFormat::F16 => knobs.k_stage,
        _ => 32,
    };
    assert!(
        bm * k_tile % 256 == 0 && bn * k_tile % 256 == 0,
        "matmul stage {bm}x{k_tile} and {bn}x{k_tile} must cover whole warps"
    );
    assert!(
        matches!(knobs.k_stage, 8 | 16 | 32),
        "unsupported scalar matmul K stage: {}",
        knobs.k_stage
    );
    let interleave_columns = !b_mode.is_quantized() && knobs.interleave_columns;
    let (acc_decl, compute_body, _) = tiled_matmul_body(tile, k_tile, interleave_columns);
    // A flat store array: NVIDIA's 595 driver reads rows TN..8 of a nested
    // `array<array<f32, TN>, 8>` as zero when TN < 8.
    let acc_array = format!(
        "array<f32, {}>({})",
        tm * tn,
        (0..tm)
            .flat_map(|i| (0..tn).map(move |j| format!("s{i}_{j}")))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let k_math = if knobs.unroll_k {
        unroll_k_math(&compute_body, k_tile)
    } else {
        compute_body
    };
    // vec4 fragments: A stored transposed ([K][BM + 4]) and B as [K][BN + 4],
    // so a thread's TM values of A and TN values of B for one k are aligned
    // vec4s. One invocation stages all four components of each shared vector.
    let fragments = !has_gather
        && prologue_body.is_empty()
        && knobs.vector_fragments
        && pack8.is_none()
        && !interleave_columns
        && tm.is_multiple_of(4)
        && tn.is_multiple_of(4);
    let (shared_a_decl, shared_b_decl, a_stage_body, b_stage_body, k_math) = if fragments {
        let (bmp, bnp) = (bm + 4, bn + 4);
        let shared_a = format!(
            "var<workgroup> shared_a: array<vec4<f32>, {}>;",
            k_tile * bmp / 4
        );
        let shared_b = format!(
            "var<workgroup> shared_b: array<vec4<f32>, {}>;",
            k_tile * bnp / 4
        );
        let a_stage = r"
            for (var i = tid; i < $BM_U * $K_TILE_U / 4u; i += 256u) {
                let k_local = i % $K_TILE_U;
                let rows = i / $K_TILE_U;
                let a_col = t + k_local;
                var values: vec4<f32>;
                for (var lane = 0u; lane < 4u; lane++) {
                    let a_row = tile_row + rows * 4u + lane;
                    let in_bounds = a_row < params.m && a_col < params.k;
                    values[lane] = select(0.0, matrix_a[select(0u, $A_INDEX, in_bounds)], in_bounds);
                }
                shared_a[k_local * ($BM_U / 4u + 1u) + rows] = values;
            }";
        let b_stage = r"
            for (var i = tid; i < $BN_U * $K_TILE_U / 4u; i += 256u) {
                let k_local = i / ($BN_U / 4u);
                let cols = i % ($BN_U / 4u);
                let b_row = t + k_local;
                var values: vec4<f32>;
                for (var lane = 0u; lane < 4u; lane++) {
                    let b_col = tile_col + cols * 4u + lane;
                    let in_bounds = b_row < params.k && b_col < params.n;
                    values[lane] = select(0.0, $B_LOAD_EXPR, in_bounds);
                }
                shared_b[k_local * ($BN_U / 4u + 1u) + cols] = values;
            }";
        let lanes = ["x", "y", "z", "w"];
        let mut body = String::new();
        for i4 in 0..tm / 4 {
            body += &format!(
                "            let av{i4} = shared_a[(kk * {bmp}u + ty * {tm}u + {o}u) / 4u];\n",
                o = i4 * 4
            );
        }
        for j4 in 0..tn / 4 {
            body += &format!(
                "            let bv{j4} = shared_b[(kk * {bnp}u + tx * {tn}u + {o}u) / 4u];\n",
                o = j4 * 4
            );
        }
        for i in 0..tm {
            body += &format!(
                "            let a{i} = av{}.{};\n",
                i / 4,
                lanes[(i % 4) as usize]
            );
        }
        for j in 0..tn {
            body += &format!(
                "            let b{j} = bv{}.{};\n",
                j / 4,
                lanes[(j % 4) as usize]
            );
        }
        for i in 0..tm {
            body += "            ";
            for j in 0..tn {
                body += &format!("s{i}_{j} += a{i} * b{j}; ");
            }
            body += "\n";
        }
        let math = if knobs.unroll_k {
            unroll_k_math(&body, k_tile)
        } else {
            body
        };
        (
            shared_a,
            shared_b,
            a_stage.to_owned(),
            b_stage.to_owned(),
            math,
        )
    } else {
        (
            format!(
                "var<workgroup> shared_a: array<f32, {}>;",
                bm * (k_tile + 1)
            ),
            format!(
                "var<workgroup> shared_b: array<f32, {}>;",
                k_tile * (bn + 1)
            ),
            a_stage_body,
            b_stage_body,
            k_math,
        )
    };
    let output_column = if interleave_columns {
        "tx + j * 16u".to_string()
    } else {
        format!("tx * {tn}u + j")
    };
    let render_with_store = |store_sec: &str| {
        preprocess(
            src,
            &[
                ("$STORE_SECTION", store_sec),
                ("$COMPUTE_BODY", &k_math),
                (
                    "$K_UNROLL_U",
                    &format!("{}u", if knobs.unroll_k { k_tile } else { 1 }),
                ),
                ("$A_STAGE_BODY", &a_stage_body),
                ("$B_STAGE_BODY", &b_stage_body),
                ("$ENABLE_F16", enable_f16),
                ("$B_LOAD_EXPR", &b_load_expr),
                ("$B_DEQUANT_FN", &b_dequant_fn),
                ("$A_INDEX", a_idx),
                ("$B_INDEX", b_idx),
                ("$TILE_ROW", tile_row),
                ("$C_INDEX", c_idx),
                ("$SPLITS_U", &format!("{splits}u")),
                ("$A_ROW", a_row),
                ("$A_COL", a_col),
                ("$B_ROW", b_row),
                ("$B_COL", b_col),
                ("$FUSED_ADD_DECL", &full_decl),
                ("$PROLOGUE_DECL", prologue_decl),
                ("$PROLOGUE_CACHE_DECL", &pairwise_cache_decl),
                ("$PROLOGUE_CACHE_INIT", prologue_cache_init),
                ("$OUTPUT_COLUMN", &output_column),
                ("$BM_U", &format!("{bm}u")),
                ("$BN_U", &format!("{bn}u")),
                ("$TM_U", &format!("{tm}u")),
                ("$TN_U", &format!("{tn}u")),
                ("$B_STRIDE_U", &format!("{}u", bn + 1)),
                ("$A_STRIDE_U", &format!("{}u", k_tile + 1)),
                ("$K_TILE_U", &format!("{k_tile}u")),
                ("$A_STAGE_EPT_U", &format!("{}u", bm * k_tile / 256)),
                ("$B_STAGE_EPT_U", &format!("{}u", bn * k_tile / 256)),
                ("$SHARED_A_DECL", &shared_a_decl),
                ("$SHARED_B_DECL", &shared_b_decl),
                ("$ACC_DECL", &acc_decl),
                ("$ACC_ARRAY", &acc_array),
            ],
        )
    };
    let rendered = render_with_store(&store_section);
    let bare_rendered =
        (copies > 1 && epilogue_slices > 0 && epilogue_slices < copies).then(|| {
            let bare_store = format!(
                "let s = $ACC_ARRAY;\n\
             for (var i = 0u; i < $TM_U; i++) {{\n\
                 for (var j = 0u; j < $TN_U; j++) {{\n\
                     let row = tile_row + ty * $TM_U + i;\n\
                     let col = tile_col + $OUTPUT_COLUMN;\n\
                     if row < params.m && col < params.n {{\n\
                         let idx = ($C_INDEX) + split_id * params.m * params.n;\n\
                         $C_BUFFER[idx] = s[i * $TN_U + j]{fused_expr};\n\
                     }}\n\
                 }}\n\
             }}"
            );
            render_with_store(&bare_store)
        });
    matmul_module_mixed(
        &rendered,
        bare_rendered.as_deref(),
        b_storage,
        None,
        copies,
        epilogue_slices,
    )
}

/// f16 → f32 for the packed-weight kernels' block scales.
///
/// `unpack2x16float` handles subnormals, Inf and NaN, so imported GGUF
/// scales are not ours to constrain: `0x0100` is 2^-16, which a quantizer
/// emits for a block of very small weights and which the hand-assembled
/// version this replaces folded to zero.
///
/// Every packed format shares this one copy. Naga gates the builtin behind
/// `SHADER_FLOAT16_IN_FLOAT32`, which Blade enables — it stores
/// f16-precision values inside f32 rather than needing the `f16`
/// extension, and lowers to core `GlslStd450 UnpackHalf2x16` on SPIR-V.
const F16_DECODE_FN: &str = include_str!("shaders/dequant_f16_decode.wgsl");

/// Meganeura asymmetric Q4 (Q4_1-style) dequantization helper for WGSL.
/// Buffer layout: [scales as packed f16 pairs (u32)][packed nibble data (u32)].
/// Column-wise blocking: blocks of 32 elements along the K dimension per column.
///
/// `dequant_q4` stays the scalar entry used by GEMV. Tiled staging uses
/// `dequant_q4_pack8`: one (d, m) header and one data word → 8 values.
const Q4_DEQUANT_FN: &str = include_str!("shaders/dequant_q4.wgsl");

/// GGML's own Q4_0: 18-byte blocks of an f16 `d` and 16 nibble bytes, read
/// byte-addressed because 18 is not a whole number of words.
///
/// Distinct from [`Q4_DEQUANT_FN`] in both the arithmetic — symmetric
/// `d * (q - 8)` against Meganeura's `q * d + m` — and the nibble order:
/// GGML splits a block across halves where Meganeura pairs neighbours.
const Q40_DEQUANT_FN: &str = include_str!("shaders/dequant_q40.wgsl");

/// The `get_scale_min_k4` scale/min decoder, shared by Q4_K and Q5_K.
///
/// Both store eight 6-bit pairs in twelve bytes the same way, and both
/// have word-aligned superblocks, so the byte reader is word-indexed.
const K_SCALE_MIN_FN: &str = include_str!("shaders/dequant_k_scale_min.wgsl");

/// GGML Q4_K dequantization, reading GGUF's bytes verbatim.
///
/// A 256-element superblock is 36 u32s: `[d|dmin]`, three words of eight
/// 6-bit scale/min pairs, then 32 words of nibbles. The value is
/// `d * sc_j * q - dmin * m_j` for sub-block `j = (k % 256) / 32`, which is
/// the same `q * scale + min` shape the Q4 kernels already compute — only
/// the pair is derived per sub-block instead of read outright.
///
/// The scale unpacking mirrors `get_scale_min_k4` in `ggml-quants.c`, and
/// the nibble split mirrors `dequantize_row_q4_K`: within each 64-element
/// span the low nibbles feed the first 32 elements and the high nibbles
/// the second.
const Q4K_DEQUANT_FN: &str = include_str!("shaders/dequant_q4k.wgsl");

/// GGML Q6_K dequantization, reading GGUF's bytes verbatim.
///
/// A 256-element superblock is 210 bytes: 128 low-nibble bytes `ql`, 64
/// bytes of high bit-pairs `qh`, sixteen signed 8-bit sub-block scales, and
/// an f16 `d`. Each 6-bit quant is `(ql nibble) | (qh bit-pair << 4)`,
/// biased by 32, and one scale covers 16 elements.
///
/// 210 is not a multiple of 4, so a superblock starts at byte 0 or 2 of a
/// word depending on its index, and every field is read byte-addressed.
/// The f16 `d` at offset 208 lands on 0 or 2 either way, so it never spans
/// two words.
///
/// The element mapping mirrors `dequantize_row_q6_K`: each 128-element half
/// is walked in 32-element strides `j`, drawing the low nibble of
/// `ql[l + (j & 1) * 32]` for `j < 2` and the high nibble for `j >= 2`, with
/// the bit-pair at `qh[l] >> (j * 2)` and the scale at `j * 2 + l / 16`.
const Q6K_DEQUANT_FN: &str = include_str!("shaders/dequant_q6k.wgsl");

/// GGML Q5_K dequantization, reading GGUF's bytes verbatim.
///
/// [`Q4K_DEQUANT_FN`] plus one bit. A 256-element superblock is 44 u32s:
/// `[d|dmin]`, three words of eight 6-bit scale/min pairs, eight words of
/// high bits, then 32 words of nibbles. The 5-bit quant is the nibble with
/// `qh`'s bit for this sub-block contributing 16, so the value is
/// `d * sc_j * (nibble + 16*bit) - dmin * m_j`.
///
/// The scale packing is `get_scale_min_k4`, identical to Q4_K. The high
/// bit lives at `qh[l] >> (e / 32)`, where `l` is the element's position
/// within its 32-element stride — `qh` is indexed by `l` alone and shared
/// across all four 64-element spans, which is why the bit index is the
/// sub-block number rather than an offset into `qh`.
const Q5K_DEQUANT_FN: &str = include_str!("shaders/dequant_q5k.wgsl");

/// GGML Q3_K dequantization, reading GGUF's bytes verbatim.
///
/// A 256-element superblock is 110 bytes: 32 bytes of `hmask`, 64 bytes of
/// 2-bit quants, 12 bytes of packed 6-bit scales, and an f16 `d`. Like
/// Q6_K that is not a whole number of words, so every field is read
/// byte-addressed off a byte base.
///
/// Two things here have no analogue in the other K-quants. The high bit is
/// **inverted** — a *clear* `hmask` bit subtracts 4 — so the quant is
/// `(qs >> 2j) & 3` minus 4 unless the bit is set. And the sixteen 6-bit
/// scales are not `get_scale_min_k4`: they come from a shuffle of the 12
/// bytes that pairs each low or high nibble with two bits drawn from the
/// last four bytes, then biases by 32.
const Q3K_DEQUANT_FN: &str = include_str!("shaders/dequant_q3k.wgsl");

/// Q8_0 dequantization: symmetric 8-bit, 32-element blocks.
/// Layout: [9 u32s per block: 1 scale_u32 + 8 data_u32s].
/// Block i starts at matrix_b[i * 9]. scale_f16 in low 16 bits of first u32.
const Q8_DEQUANT_FN: &str = include_str!("shaders/dequant_q8.wgsl");

/// Generate the 32×32 small-tile form of a matmul group.
pub fn generate_module_small(group: ShaderGroup, knobs: MatmulKnobs) -> ShaderModule {
    match group {
        ShaderGroup::BlockMatMul
        | ShaderGroup::BlockMatMulAT
        | ShaderGroup::BlockMatMulBT
        | ShaderGroup::BatchMatMul
        | ShaderGroup::BatchMatMulAT
        | ShaderGroup::BatchMatMulBT => gen_block_matmul(
            group,
            MatMulOptions {
                tile: MatMulTile::Small,
                ..Default::default()
            },
        ),
        ShaderGroup::MatMul
        | ShaderGroup::MatMulAdd
        | ShaderGroup::MatMulAT
        | ShaderGroup::MatMulBT => generate_matmul_with_epilogue(
            group,
            None,
            MatMulOptions {
                tile: MatMulTile::Small,
                knobs,
                ..Default::default()
            },
        ),
        _ => generate_module(group, knobs),
    }
}

pub(crate) fn gen_block_matmul(group: ShaderGroup, options: MatMulOptions) -> ShaderModule {
    let (ordinary, a_idx, b_idx, c_idx) = match group {
        ShaderGroup::BlockMatMul => (
            ShaderGroup::MatMul,
            "(a_row * params._pad + wgid.z) * params.k + a_col",
            "(wgid.z * params.k + b_row) * params.n + b_col",
            "(row * params._pad + wgid.z) * params.n + col",
        ),
        ShaderGroup::BlockMatMulAT => (
            ShaderGroup::MatMulAT,
            "(a_col * params._pad + wgid.z) * params.m + a_row",
            "(b_row * params._pad + wgid.z) * params.n + b_col",
            "(wgid.z * params.m + row) * params.n + col",
        ),
        ShaderGroup::BlockMatMulBT => (
            ShaderGroup::MatMulBT,
            "(a_row * params._pad + wgid.z) * params.k + a_col",
            "(wgid.z * params.n + b_col) * params.k + b_row",
            "(row * params._pad + wgid.z) * params.n + col",
        ),
        // Batch-major: one whole matrix per `wgid.z`.
        ShaderGroup::BatchMatMul | ShaderGroup::WinogradBatchedMatMul => (
            ShaderGroup::MatMul,
            "(wgid.z * params.m + a_row) * params.k + a_col",
            "(wgid.z * params.k + b_row) * params.n + b_col",
            "(wgid.z * params.m + row) * params.n + col",
        ),
        ShaderGroup::BatchMatMulAT => (
            ShaderGroup::MatMulAT,
            "(wgid.z * params.k + a_col) * params.m + a_row",
            "(wgid.z * params.k + b_row) * params.n + b_col",
            "(wgid.z * params.m + row) * params.n + col",
        ),
        ShaderGroup::BatchMatMulBT => (
            ShaderGroup::MatMulBT,
            "(wgid.z * params.m + a_row) * params.k + a_col",
            "(wgid.z * params.n + b_col) * params.k + b_row",
            "(wgid.z * params.m + row) * params.n + col",
        ),
        _ => unreachable!(),
    };
    let (a_row, a_col, b_row, b_col) = matmul_stage_maps(ordinary);
    matmul_vars_tiled(
        MatMulIndexing {
            a_idx,
            b_idx,
            a_row,
            a_col,
            b_row,
            b_col,
            tile_row: "wgid.y",
            c_idx,
        },
        "",
        "",
        "",
        "",
        "",
        "",
        false,
        "",
        "",
        None,
        None,
        "idx",
        options,
        1,
        1,
        0,
    )
}

pub fn generate_module_weighted(
    group: ShaderGroup,
    format: WeightFormat,
    knobs: MatmulKnobs,
) -> ShaderModule {
    match group {
        ShaderGroup::MatMul
        | ShaderGroup::MatMulAdd
        | ShaderGroup::MatMulAT
        | ShaderGroup::MatMulATAdd
        | ShaderGroup::MatMulBT
        | ShaderGroup::MatMulBTAdd => generate_matmul_with_epilogue(
            group,
            None,
            MatMulOptions {
                format,
                knobs,
                ..Default::default()
            },
        ),
        // The f16 embedding is a variant of the same gather, selected by the
        // table's dtype rather than by a separate op and shader group.
        ShaderGroup::Embedding if format == WeightFormat::F16 => {
            ShaderModule::new(include_str!("shaders/embedding_f16.wgsl"))
        }
        // Every block-packed format takes the same K-split GEMV with its
        // own decoder substituted, so the format picks the helper rather
        // than the arm.
        ShaderGroup::MatMulGemv
        | ShaderGroup::MatMulGemvAdd
        | ShaderGroup::MatMulGemvBT
        | ShaderGroup::MatMulGemvBTAdd => {
            generate_module_gemv(group, format, GemvShape::initial(group))
        }
        // Unsupported packed routes must fail closed: falling through would
        // read compressed bytes as f32 and produce plausible garbage.
        _ if format.is_quantized() => panic!(
            "no {format:?} variant for {group:?}; block-quantized weights are \
             supported on forward tiled matmul groups and K-split GEMV only"
        ),
        _ => generate_module(group, knobs),
    }
}

const ATTENTION_PARAMS_WGSL: &str = include_str!("shaders/attention_params.wgsl");
const ROPE_PARAMS_WGSL: &str = include_str!("shaders/rope_params.wgsl");
const CACHED_ATTENTION_PARAMS_WGSL: &str = include_str!("shaders/cached_attention_params.wgsl");
const GEMV_TEMPLATE: &str = include_str!("shaders/matmul_gemv.wgsl");

/// Apply width and reduction slots shared by floating-point and integer-dot GEMV.
/// `lane_stride` interleaves dense column groups; shared Q8 packing instead
/// keeps each column's K lanes contiguous for its packing group.
fn specialize_gemv(source: &str, shape: GemvShape, lane_stride: u32) -> String {
    shape.validate();
    let (reduction, subgroup_args, total) = match shape.reduction {
        GemvReduction::Tree => {
            let mut body = template_section(GEMV_TEMPLATE, "tree_start").to_owned();
            let mut stride = shape.threads / 2;
            while stride > 1 {
                body.push_str(&preprocess(
                    template_section(GEMV_TEMPLATE, "tree_step"),
                    &[
                        ("$STRIDE", &stride.to_string()),
                        ("$REDUCE_STRIDE", &(stride * lane_stride).to_string()),
                    ],
                ));
                stride /= 2;
            }
            // Read by lane zero within each column group.
            (
                body,
                "",
                format!("reduce_buf[lid.x] + reduce_buf[lid.x + {lane_stride}u]"),
            )
        }
        GemvReduction::Subgroup => (
            template_section(GEMV_TEMPLATE, "subgroup_reduce").to_owned(),
            ", @builtin(subgroup_invocation_id) sg_id: u32, @builtin(subgroup_id) wave_id: u32, @builtin(subgroup_size) wave_size: u32",
            "group_total".to_owned(),
        ),
    };
    preprocess(
        source,
        &[
            ("$REDUCTION", &reduction),
            ("$SUBGROUP_ARGS", subgroup_args),
            ("$TOTAL", &total),
            ("$LANES", &shape.threads.to_string()),
            ("$COLUMN_GROUPS", &shape.column_groups.to_string()),
            (
                "$WORKGROUP_SIZE",
                &(shape.threads * shape.column_groups).to_string(),
            ),
        ],
    )
}

/// Helpers and scalar load function for a block-packed B format.
fn packed_decoder(mode: WeightFormat) -> Option<(String, &'static str)> {
    // Q4_K and Q5_K share the `get_scale_min_k4` block, so it is prepended
    // rather than duplicated in each decoder.
    match mode {
        WeightFormat::Q4 => Some((Q4_DEQUANT_FN.to_string(), "dequant_q4")),
        WeightFormat::Q8 => Some((Q8_DEQUANT_FN.to_string(), "dequant_q8")),
        WeightFormat::Q40 => Some((Q40_DEQUANT_FN.to_string(), "dequant_q40")),
        WeightFormat::Q4K => Some((format!("{K_SCALE_MIN_FN}{Q4K_DEQUANT_FN}"), "dequant_q4k")),
        WeightFormat::Q6K => Some((Q6K_DEQUANT_FN.to_string(), "dequant_q6k")),
        WeightFormat::Q5K => Some((format!("{K_SCALE_MIN_FN}{Q5K_DEQUANT_FN}"), "dequant_q5k")),
        WeightFormat::Q3K => Some((Q3K_DEQUANT_FN.to_string(), "dequant_q3k")),
        _ => None,
    }
}

pub fn generate_module_gemv_rmsnorm(
    group: ShaderGroup,
    shape: GemvShape,
    format: WeightFormat,
) -> ShaderModule {
    generate_module_gemv_rmsnorm_with_modifiers(group, shape, format, None, None)
}

pub(crate) fn generate_module_gemv_rmsnorm_with_modifiers(
    group: ShaderGroup,
    shape: GemvShape,
    format: WeightFormat,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    assert!(matches!(
        group,
        ShaderGroup::MatMulGemv | ShaderGroup::MatMulGemvBT
    ));
    generate_gemv(group, format, shape, true, prologue, epilogue)
}

pub(crate) fn generate_module_gemv(
    group: ShaderGroup,
    format: WeightFormat,
    shape: GemvShape,
) -> ShaderModule {
    generate_gemv(group, format, shape, false, None, None)
}

pub(crate) fn generate_module_gemv_with_modifiers(
    group: ShaderGroup,
    format: WeightFormat,
    shape: GemvShape,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    generate_gemv(group, format, shape, false, prologue, epilogue)
}

fn generate_gemv(
    group: ShaderGroup,
    format: WeightFormat,
    shape: GemvShape,
    norm: bool,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    let (transposed, add) = match group {
        ShaderGroup::MatMulGemv => (false, false),
        ShaderGroup::MatMulGemvAdd => (false, true),
        ShaderGroup::MatMulGemvBT => (true, false),
        ShaderGroup::MatMulGemvBTAdd => (true, true),
        _ => panic!("{group:?} is not a GEMV group"),
    };
    assert!(
        !transposed || !format.is_quantized(),
        "no {format:?} variant for {group:?}; block-quantized weights cannot serve a transposed B"
    );
    let shape = shape.for_group(group);
    assert!(shape.column_groups == 1 || matches!(format, WeightFormat::F32 | WeightFormat::F16));
    let rows = shape.bt_rows;
    let fragment = |name| template_section(GEMV_TEMPLATE, name);
    let b_storage = match format {
        WeightFormat::F32 => "array<vec4<f32>>",
        WeightFormat::F16 => "array<vec2<u32>>",
        _ => "array<u32>",
    };
    let load = |index: &str| {
        if format == WeightFormat::F16 {
            format!(
                "vec4<f32>(unpack2x16float(matrix_b[{index}].x), unpack2x16float(matrix_b[{index}].y))"
            )
        } else {
            format!("matrix_b[{index}]")
        }
    };
    let addend = |index: &str| {
        if add {
            format!(" + src[{index}]")
        } else {
            String::new()
        }
    };
    let (helpers, weight_load) = match packed_decoder(format) {
        Some((helpers, call)) => (
            format!("{F16_DECODE_FN}{helpers}"),
            preprocess(fragment("packed_load"), &[("$DEQUANT", call)]),
        ),
        None => (
            String::new(),
            preprocess(
                fragment("weight_load"),
                &[(
                    "$B_VALUE",
                    &load(if shape.column_groups == 1 {
                        "kk * n_v4 + col4"
                    } else {
                        "select(0u, kk * n_v4 + col4, col4 < n_v4)"
                    }),
                )],
            ),
        ),
    };
    assert!(
        !transposed || epilogue.is_none_or(|e| e.scatter.is_none()),
        "CacheWriteRow scatter requires a forward vec4 GEMV shader"
    );
    let hooks = gemv_hook_decls(transposed, prologue, epilogue);
    let (accumulate, store) = if rows == 1 {
        (
            preprocess(
                fragment("bt_accumulate"),
                &[("$B_VALUE", &load("row_off + kk_v4"))],
            ),
            preprocess(fragment("bt_store"), &[("$ADDEND", &addend("col"))]),
        )
    } else {
        let mut accumulate = String::new();
        let mut store = fragment("bt_total").to_owned();
        for (row, component) in ["x", "y", "z", "w"].iter().take(rows as usize).enumerate() {
            let index = format!("col + {row}u");
            let vars = [
                ("$ROW", row.to_string()),
                ("$COMPONENT", component.to_string()),
                (
                    "$B_VALUE",
                    load(&format!("row_off + {row}u * k_v4 + kk_v4")),
                ),
                ("$ADDEND", addend(&index)),
            ];
            let vars: Vec<_> = vars
                .iter()
                .map(|&(key, ref value)| (key, value.as_str()))
                .collect();
            accumulate.push_str(&preprocess(fragment("bt_row_accumulate"), &vars));
            store.push_str(&preprocess(fragment("bt_row_store"), &vars));
        }
        (accumulate, store)
    };
    let norm_prologue = if norm {
        let norm_src = include_str!("shaders/matmul_gemv_norm_prologue.wgsl");
        format!(
            "{norm_src}{}",
            if transposed {
                fragment("bt_norm_end")
            } else {
                "let rs = inv_rms;"
            }
        )
    } else {
        String::new()
    };
    let acc_type = if rows == 1 {
        "f32".to_owned()
    } else {
        format!("vec{rows}<f32>")
    };
    let bt_a_load = fragment(if norm { "bt_norm_a" } else { "bt_a" });
    let source = preprocess(
        fragment(if transposed { "transposed" } else { "forward" }),
        &[
            ("$GEMV_HOOKS", &hooks),
            (
                "$A_STORAGE",
                if prologue.is_some() {
                    "array<f32>"
                } else {
                    "array<vec4<f32>>"
                },
            ),
            ("$ACCUMULATE", &accumulate),
            ("$STORE", &store),
            ("$WEIGHT_LOAD", &weight_load),
            ("$WEIGHT_HELPERS", &helpers),
            ("$EPS_FIELD", if norm { "eps_bits" } else { "_pad" }),
            (
                "$NORM_WEIGHT",
                if norm { fragment("norm_weight") } else { "" },
            ),
            (
                "$NORM_SCRATCH",
                if norm { fragment("norm_scratch") } else { "" },
            ),
            (
                "$NORM_K",
                if norm && transposed {
                    fragment("norm_k")
                } else {
                    ""
                },
            ),
            ("$NORM_PROLOGUE", &norm_prologue),
            (
                "$EARLY_RETURN",
                if transposed && !norm {
                    fragment("bt_guard")
                } else {
                    ""
                },
            ),
            ("$A_LOAD", bt_a_load),
            ("$A_SCALE", if norm { " * rs * norm_w[kk]" } else { "" }),
            ("$B_STORAGE", b_storage),
            (
                "$ADDEND_DECL",
                if !add {
                    ""
                } else if transposed {
                    fragment("bt_addend")
                } else {
                    fragment("addend")
                },
            ),
            ("$ADDEND", &addend("col4")),
            (
                "$COL_EXPR",
                &if rows == 1 {
                    "wgid.x + grid.x * wgid.y".to_owned()
                } else {
                    format!("(wgid.x + grid.x * wgid.y) * {rows}u")
                },
            ),
            ("$ACC_TYPE", &acc_type),
            (
                "$ACC_ZERO",
                &if rows == 1 {
                    "0.0".to_owned()
                } else {
                    format!("{acc_type}(0.0)")
                },
            ),
        ],
    );
    let module = ShaderModule::new(&specialize_gemv(&source, shape, shape.column_groups));
    if shape.reduction == GemvReduction::Subgroup {
        module.with_subgroup(0, [shape.threads * shape.column_groups, 1, 1])
    } else {
        module
    }
}

/// Forward K-split GEMV (`MatMulGemv` / `MatMulGemvAdd`) with a fused
/// [`crate::compile::PairwiseStage::RoPE`] epilogue (plus optional folded
/// `RmsNorm`, pre-RoPE `PointwiseDAG`, and trailing `CacheWriteRow` scatter).
///
/// Each pair-unit computes TWO partner vec4 columns `(col4_lo, col4_hi = col4_lo + head_dim/8)`
/// in the same workgroup so `matrix_a` (and any `RmsNorm`) is read ONCE and
/// both RoPE halves live in registers for zero-barrier rotation + direct store.
pub(crate) fn generate_gemv_rope(
    group: ShaderGroup,
    format: WeightFormat,
    shape: GemvShape,
    norm: bool,
    epi: &crate::compile::MatMulEpilogue,
) -> ShaderModule {
    use std::fmt::Write as _;

    let add = match group {
        ShaderGroup::MatMulGemv => false,
        ShaderGroup::MatMulGemvAdd => true,
        _ => panic!("generate_gemv_rope only supports forward GEMV groups, got {group:?}"),
    };
    let stage = epi
        .neighbour
        .as_ref()
        .expect("generate_gemv_rope requires NeighbourStage");
    let (head_dim, theta_wgsl, pos_expr, inverse) = pairwise_rope_exprs(stage, "0u");
    let sin_expr = if inverse { "-sin(angle)" } else { "sin(angle)" };
    assert!(
        head_dim >= 8 && head_dim.is_multiple_of(8),
        "GEMV RoPE requires head_dim >= 8 and divisible by 8, got {head_dim}"
    );
    let half_head_v4 = head_dim / 8;

    let shape = shape.for_group(group);
    let cols = shape.column_groups.max(1);
    let lanes = shape.threads;
    let wg_size = lanes * cols;
    let b_storage = match format {
        WeightFormat::F32 => "array<vec4<f32>>",
        WeightFormat::F16 => "array<vec2<u32>>",
        _ => "array<u32>",
    };
    let load_b = |col4_var: &str| -> String {
        let idx = if cols == 1 && !norm {
            format!("kk * n_v4 + {col4_var}")
        } else {
            format!("select(0u, kk * n_v4 + {col4_var}, pair4 < n_v8)")
        };
        if format == WeightFormat::F16 {
            format!(
                "vec4<f32>(unpack2x16float(matrix_b[{idx}].x), unpack2x16float(matrix_b[{idx}].y))"
            )
        } else {
            format!("matrix_b[{idx}]")
        }
    };
    let (helpers, load_b0_b1) = match packed_decoder(format) {
        Some((helpers, call)) => (
            format!("{F16_DECODE_FN}{helpers}"),
            format!(
                "let c_lo = select(0u, col4_lo, pair4 < n_v8) * 4u;\n\
                 let c_hi = select(0u, col4_hi, pair4 < n_v8) * 4u;\n\
                 let b0 = vec4<f32>({call}(kk, c_lo), {call}(kk, c_lo + 1u), {call}(kk, c_lo + 2u), {call}(kk, c_lo + 3u));\n\
                 let b1 = vec4<f32>({call}(kk, c_hi), {call}(kk, c_hi + 1u), {call}(kk, c_hi + 2u), {call}(kk, c_hi + 3u));"
            ),
        ),
        None => (
            String::new(),
            format!(
                "let b0 = {};\n        let b1 = {};",
                load_b("col4_lo"),
                load_b("col4_hi")
            ),
        ),
    };

    let (epi_decl, epi_body) = if epi.is_identity_dag() {
        let pos_decl = if epi.neighbour_pos_buf().is_some() {
            "var<storage> pairwise_pos_buf: array<u32>;".to_string()
        } else {
            String::new()
        };
        (pos_decl, String::new())
    } else {
        matmul_epilogue_to_wgsl(epi)
    };
    let cache_rows = epi.scatter.as_ref().map(|scatter| {
        scatter
            .cache_write_rows()
            .unwrap_or_else(|| panic!("unsupported GEMV RoPE output scatter: {scatter:?}"))
    });

    let mut extra_decls = String::new();
    if !epi_decl.is_empty() {
        extra_decls.push_str(&epi_decl);
        extra_decls.push('\n');
    }
    if cache_rows.is_some() {
        extra_decls.push_str("var<storage> scatter_pos_buf: array<u32>;\n");
    }
    if norm {
        extra_decls.push_str(template_section(
            include_str!("shaders/hook_defaults.wgsl"),
            "gemv_load_fwd",
        ));
    }
    let norm_prologue = if norm {
        let prologue = include_str!("shaders/matmul_gemv_norm_prologue.wgsl");
        format!("{prologue}    let rs = inv_rms;\n")
    } else {
        String::new()
    };

    let (ext, sg_args, reduce_code, total0, total1) = match shape.reduction {
        GemvReduction::Tree => {
            let mut red = String::new();
            for (acc_name, tot_name, sep_barrier) in
                [("acc0", "total0", true), ("acc1", "total1", false)]
            {
                let _ = writeln!(red, "    reduce_buf[lid.x] = {acc_name};");
                red.push_str("    workgroupBarrier();\n");
                let mut stride = lanes / 2;
                while stride >= 1 {
                    let _ = writeln!(
                        red,
                        "    if lane < {stride}u {{ reduce_buf[lid.x] += reduce_buf[lid.x + {}u]; }}",
                        stride * cols
                    );
                    red.push_str("    workgroupBarrier();\n");
                    stride /= 2;
                }
                let _ = writeln!(red, "    let {tot_name} = reduce_buf[lid.x];");
                if sep_barrier {
                    red.push_str("    workgroupBarrier();\n");
                }
            }
            ("", "", red, "total0", "total1")
        }
        GemvReduction::Subgroup => {
            assert_eq!(
                cols, 1,
                "subgroup GEMV reduction requires column_groups == 1"
            );
            let red = format!(
                "    let wave_count = ({lanes}u + wave_size - 1u) / wave_size;\n\
                 var group_total0 = subgroupAdd(acc0);\n\
                 var group_total1 = subgroupAdd(acc1);\n\
                 if wave_count > 1u {{\n\
                     if sg_id == subgroupBroadcastFirst(sg_id) {{\n\
                         reduce_buf[wave_id] = group_total0;\n\
                     }}\n\
                     workgroupBarrier();\n\
                     if lane == 0u {{\n\
                         group_total0 = reduce_buf[0];\n\
                         for (var g = 1u; g < wave_count; g += 1u) {{\n\
                             group_total0 += reduce_buf[g];\n\
                         }}\n\
                     }}\n\
                     workgroupBarrier();\n\
                     if sg_id == subgroupBroadcastFirst(sg_id) {{\n\
                         reduce_buf[wave_id] = group_total1;\n\
                     }}\n\
                     workgroupBarrier();\n\
                     if lane == 0u {{\n\
                         group_total1 = reduce_buf[0];\n\
                         for (var g = 1u; g < wave_count; g += 1u) {{\n\
                             group_total1 += reduce_buf[g];\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            (
                "",
                ", @builtin(subgroup_invocation_id) sg_id: u32, @builtin(subgroup_id) wave_id: u32, @builtin(subgroup_size) wave_size: u32",
                red,
                "group_total0",
                "group_total1",
            )
        }
    };

    let pre_rope_dag = if epi_body.is_empty() {
        String::new()
    } else {
        format!(
            "for (var epi_lane = 0u; epi_lane < 4u; epi_lane++) {{\n\
                 let row = 0u;\n\
                 let batch_row = 0u;\n\
                 {{ let col = col4_lo * 4u + epi_lane; let idx = col; let out_idx = col; var val = gemv_v0[epi_lane]; {epi_body} gemv_v0[epi_lane] = val; }}\n\
                 {{ let col = col4_hi * 4u + epi_lane; let idx = col; let out_idx = col; var val = gemv_v1[epi_lane]; {epi_body} gemv_v1[epi_lane] = val; }}\n\
             }}\n"
        )
    };
    let store_code = if let Some(rows) = cache_rows {
        format!(
            "let scatter_row = scatter_pos_buf[0];\n\
             if scatter_row < {rows}u {{\n\
                 let row_base = scatter_row * n_v4;\n\
                 matrix_c[row_base + col4_lo] = gemv_v0;\n\
                 matrix_c[row_base + col4_hi] = gemv_v1;\n\
             }}"
        )
    } else {
        "matrix_c[col4_lo] = gemv_v0;\n        matrix_c[col4_hi] = gemv_v1;".to_string()
    };

    let eps_field = if norm { "eps_bits" } else { "_pad" };
    let norm_weight_decl = if norm {
        "var<storage> norm_w: array<f32>;\n"
    } else {
        ""
    };
    let norm_scratch_decl = if norm {
        format!("var<workgroup> scale_buf: array<f32, {wg_size}u>;\nvar<workgroup> inv_rms: f32;\n")
    } else {
        String::new()
    };
    let addend_decl = if add {
        "var<storage> src: array<vec4<f32>>;\n"
    } else {
        ""
    };
    let addend_lo = if add { " + src[col4_lo]" } else { "" };
    let addend_hi = if add { " + src[col4_hi]" } else { "" };
    let a_scale = if norm { " * rs * norm_w[kk]" } else { "" };
    let early_return = if !norm && cols == 1 {
        "    if pair4 >= n_v8 { return; }\n"
    } else {
        ""
    };

    let source = format!(
        "{ext}struct Params {{\n\
             m: u32,\n\
             n: u32,\n\
             k: u32,\n\
             {eps_field}: u32,\n\
         }}\n\
         var<storage> matrix_a: array<f32>;\n\
         {norm_weight_decl}\
         var<storage> matrix_b: {b_storage};\n\
         var<storage, read_write> matrix_c: array<vec4<f32>>;\n\
         {addend_decl}\
         {extra_decls}\
         var<uniform> params: Params;\n\
         const LANES: u32 = {lanes}u;\n\
         const COLUMNS: u32 = {cols}u;\n\
         {norm_scratch_decl}\
         var<workgroup> reduce_buf: array<vec4<f32>, {wg_size}u>;\n\
         {helpers}\n\
         @compute @workgroup_size({wg_size})\n\
         fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>{sg_args}) {{\n\
             let pair4 = wgid.x * COLUMNS + lid.x % COLUMNS;\n\
             let lane = lid.x / COLUMNS;\n\
             let n_v4 = params.n / 4u;\n\
             let n_v8 = params.n / 8u;\n\
         {early_return}\
             let head = pair4 / {half_head_v4}u;\n\
             let off_v4 = pair4 % {half_head_v4}u;\n\
             let col4_lo = head * {}u + off_v4;\n\
             let col4_hi = col4_lo + {half_head_v4}u;\n\
             let k = params.k;\n\
         {norm_prologue}\
             var acc0 = vec4<f32>(0.0);\n\
             var acc1 = vec4<f32>(0.0);\n\
             var kk = lane;\n\
             loop {{\n\
                 if kk >= k {{ break; }}\n\
                 let a = matrix_a[kk]{a_scale};\n\
                 {load_b0_b1}\n\
                 acc0 = acc0 + vec4<f32>(a) * b0;\n\
                 acc1 = acc1 + vec4<f32>(a) * b1;\n\
                 kk += LANES;\n\
             }}\n\
         {reduce_code}\n\
             if lane == 0u && pair4 < n_v8 {{\n\
                 var gemv_v0 = {total0}{addend_lo};\n\
                 var gemv_v1 = {total1}{addend_hi};\n\
                 {pre_rope_dag}\
                 let rope_pos = {pos_expr};\n\
                 for (var epi_lane = 0u; epi_lane < 4u; epi_lane++) {{\n\
                     let pair_in_head = off_v4 * 4u + epi_lane;\n\
                     let angle = f32(rope_pos) * pow({theta_wgsl}, -2.0 * f32(pair_in_head) / f32({head_dim}u));\n\
                     let cos_v = cos(angle);\n\
                     let sin_v = {sin_expr};\n\
                     let v0 = gemv_v0[epi_lane];\n\
                     let v1 = gemv_v1[epi_lane];\n\
                     gemv_v0[epi_lane] = v0 * cos_v - v1 * sin_v;\n\
                     gemv_v1[epi_lane] = v0 * sin_v + v1 * cos_v;\n\
                 }}\n\
                 {store_code}\n\
             }}\n\
         }}\n",
        half_head_v4 * 2,
    );
    let source = preprocess(&source, &[("$WORKGROUP_SIZE", &wg_size.to_string())]);
    let module = ShaderModule::new(&source);
    if shape.reduction == GemvReduction::Subgroup {
        module.with_subgroup(0, [wg_size, 1, 1])
    } else {
        module
    }
}

/// The Q8_1-activation, integer-dot GEMV at an explicit shape.
///
/// The weight format selects the kernel: GGML Q4_0 feeds
/// `dot_q4_q8_packed` through its split-nibble blocks, which hand out two
/// int8x4 vectors of consecutive elements per word, exactly what
/// `dot4I8Packed` wants. Meganeura Q8 stores four int8s per whole word and
/// pairs directly as `dot_q8_q8_packed`. See the two shader files.
///
/// `packed_dot` selects the hardware `dot4I8Packed` (DP4A) intrinsic where
/// the device reports `shader_integer_dot_product`; other devices run the
/// exact scalar expansion of the same integer arithmetic. `norm` folds an
/// RmsNorm prologue in, matching the non-integer fused form.
pub(crate) fn generate_module_gemv_int_dot_with_modifiers(
    group: ShaderGroup,
    format: WeightFormat,
    shape: GemvShape,
    packed_dot: bool,
    norm: bool,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
) -> ShaderModule {
    assert!(
        shape.column_groups == 1 || format == WeightFormat::Q8,
        "grouped integer-dot GEMV requires Q8 weights",
    );
    let dot_helpers = if packed_dot {
        include_str!("shaders/matmul_gemv_int_dot_packed.wgsl")
    } else {
        include_str!("shaders/matmul_gemv_int_dot_scalar.wgsl")
    };
    let (addend_decl, addend) = match group {
        ShaderGroup::MatMulGemv => ("", ""),
        ShaderGroup::MatMulGemvAdd => ("var<storage> src: array<vec4<f32>>;", " + src[col4]"),
        _ => panic!("no int-dot variant for {group:?}"),
    };
    let base = match format {
        WeightFormat::Q40 => include_str!("shaders/matmul_gemv_q40_q8.wgsl"),
        WeightFormat::Q8 if shape.column_groups > 1 => {
            include_str!("shaders/matmul_gemv_q8_q8_grouped.wgsl")
        }
        WeightFormat::Q8 => include_str!("shaders/matmul_gemv_q8_q8.wgsl"),
        WeightFormat::Q4K | WeightFormat::Q5K | WeightFormat::Q6K | WeightFormat::Q3K => {
            include_str!("shaders/matmul_gemv_qk_q8.wgsl")
        }
        _ => unreachable!("checked above"),
    };
    let weight_helpers = match format {
        WeightFormat::Q40 | WeightFormat::Q8 => String::new(),
        WeightFormat::Q4K | WeightFormat::Q5K | WeightFormat::Q6K | WeightFormat::Q3K => {
            preprocess(
                include_str!("shaders/matmul_gemv_qk_helpers.wgsl"),
                &[
                    ("$F16_DECODE_FN", F16_DECODE_FN),
                    ("$K_SCALE_MIN_FN", K_SCALE_MIN_FN),
                ],
            )
        }
        _ => unreachable!("checked above"),
    };
    let block_dot = match format {
        WeightFormat::Q4K => "q4k_block_dot",
        WeightFormat::Q5K => "q5k_block_dot",
        WeightFormat::Q6K => "q6k_block_dot",
        WeightFormat::Q3K => "q3k_block_dot",
        WeightFormat::Q40 | WeightFormat::Q8 => "",
        _ => unreachable!("checked above"),
    };
    let (norm_decl, a_fn, norm_prologue) = if norm {
        (
            include_str!("shaders/matmul_gemv_int_dot_norm_decl.wgsl"),
            include_str!("shaders/matmul_gemv_int_dot_norm_a.wgsl"),
            include_str!("shaders/matmul_gemv_norm_prologue.wgsl"),
        )
    } else {
        ("", include_str!("shaders/matmul_gemv_int_dot_a.wgsl"), "")
    };
    let hooks = gemv_hook_decls(false, prologue, epilogue);
    let source = preprocess(
        base,
        &[
            ("$GEMV_HOOKS", &hooks),
            ("$PACKED_DOT_HELPER", dot_helpers),
            ("$A_FN_DECL", a_fn),
            ("$NORM_DECL", norm_decl),
            ("$NORM_PROLOGUE", norm_prologue),
            ("$ADDEND_DECL", addend_decl),
            ("$ADDEND", addend),
            ("$WEIGHT_HELPERS", weight_helpers.as_str()),
            ("$BLOCK_DOT", block_dot),
        ],
    );
    let module = ShaderModule::new(&specialize_gemv(&source, shape, 1));
    if shape.reduction == GemvReduction::Subgroup {
        module.with_subgroup(0, [shape.threads, 1, 1])
    } else {
        module
    }
}

/// Generate coop matmul with optional [`crate::compile::MatMulPrologue`] and
/// [`crate::compile::MatMulEpilogue`], specialized to `subgroup`-wide
/// subgroups (8, 16, 32, or 64; `0` defaults to 32).
pub fn gen_matmul_coop_with_modifiers(
    fused_add: bool,
    variant: MatMulCoopVariant,
    config: &CoopConfig,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    format: WeightFormat,
    subgroup: u32,
) -> ShaderModule {
    let epilogue_slices = u32::from(epilogue.is_some());
    gen_matmul_coop_stored(
        fused_add,
        variant,
        config,
        prologue,
        epilogue,
        1,
        epilogue_slices,
        format,
        None,
        subgroup,
    )
}

/// Generate coop matmul with an optional [`crate::compile::MatMulPrologue`],
/// specialized to `subgroup`-wide subgroups (8, 16, 32, or 64; `0` defaults to 32).
pub fn gen_matmul_coop_with_prologue(
    fused_add: bool,
    variant: MatMulCoopVariant,
    config: &CoopConfig,
    prologue: &crate::compile::MatMulPrologue,
    format: WeightFormat,
    subgroup: u32,
) -> ShaderModule {
    gen_matmul_coop_with_modifiers(
        fused_add,
        variant,
        config,
        Some(prologue),
        None,
        format,
        subgroup,
    )
}

/// Generate a cooperative matmul that stages its f32 accumulators through
/// workgroup memory before applying a scalar PointwiseDAG epilogue,
/// specialized to `subgroup`-wide subgroups (8, 16, 32, or 64; `0` defaults to 32).
///
/// Cooperative matrix stores do not expose individual accumulator lanes.
/// The workgroup staging step is therefore the portable bridge between the
/// matrix operation and arbitrary per-element WGSL (unary or multi-input DAGs).
pub fn generate_coop_matmul_with_dag_epilogue(
    group: ShaderGroup,
    config: &CoopConfig,
    epilogue: &crate::compile::MatMulEpilogue,
    format: WeightFormat,
    subgroup: u32,
) -> ShaderModule {
    let (fused_add, variant) = coop_shape(group)
        .unwrap_or_else(|| panic!("cooperative epilogue not supported for {group:?}"));
    gen_matmul_coop_stored(
        fused_add,
        variant,
        config,
        None,
        Some(epilogue),
        1,
        1,
        format,
        None,
        subgroup,
    )
}

#[cfg(test)]
fn gen_matmul_coop_wgsl_full(
    fused_add: bool,
    variant: MatMulCoopVariant,
    config: &CoopConfig,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    copies: u32,
    b_format: WeightFormat,
) -> ShaderModule {
    let epilogue_slices = if epilogue.is_some() { copies } else { 0 };
    gen_matmul_coop_stored(
        fused_add,
        variant,
        config,
        prologue,
        epilogue,
        copies,
        epilogue_slices,
        b_format,
        None,
        workgroup::SUBGROUP_WIDTH,
    )
}

/// One subgroup-tiled cooperative implementation for promoted F32/F16 operands
/// and explicit F16/BF16 storage, lowered through `workgroup::subgroup_kernel`.
#[allow(clippy::too_many_arguments)]
fn gen_matmul_coop_stored(
    fused_add: bool,
    variant: MatMulCoopVariant,
    config: &CoopConfig,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    copies: u32,
    epilogue_slices: u32,
    b_format: WeightFormat,
    typed: Option<(MatrixTypes, TypedMatmulLayout)>,
    subgroup: u32,
) -> ShaderModule {
    use crate::DType;
    if let Some((types, layout)) = typed {
        types.validate();
        assert!(
            layout.vectorized,
            "typed scalar bindings use the checked kernel"
        );
        assert!(config.tile_size == 16 && copies == 1);
        assert!(prologue.is_none() && epilogue.is_none());
        assert!(!layout.direct_output || (types.output == DType::F32 && !fused_add));
    }
    let b_f16 = match b_format {
        WeightFormat::F32 => false,
        WeightFormat::F16 => true,
        other => panic!("no cooperative kernel reads {other:?} weights"),
    };
    // Staging converts B to f16 for the tiles; stored f16 needs no conversion,
    // but f32 tiles need the f32 value.
    assert!(
        !b_f16 || (config.use_f16_input && copies == 1),
        "f16 weights need plain f16-input cooperative tiles"
    );
    if config.tile_size == 8 && !config.use_f16_input {
        return gen_matmul_coop_f32_8x8(
            fused_add,
            variant,
            prologue,
            epilogue,
            copies,
            epilogue_slices,
        );
    }
    let output_tile = config.output_tile();
    let subgroup = workgroup::checked_subgroup_kernel_width(subgroup);
    let types = match typed {
        Some((types, _)) => types,
        None => MatrixTypes {
            a: DType::F32,
            b: if b_f16 { DType::F16 } else { DType::F32 },
            multiply: if config.use_f16_input {
                DType::F16
            } else {
                DType::F32
            },
            output: DType::F32,
        },
    };
    let k_stage = if types.multiply == DType::F32 { 16 } else { 32 };
    let pairwise_hd = epilogue
        .and_then(|e| e.neighbour.as_ref())
        .map(crate::compile::NeighbourStage::head_dim);
    let tile_cols = config.matmul_output_tile_cols(pairwise_hd);
    let shape = workgroup::WorkgroupMatmulShape {
        rows: output_tile,
        columns: tile_cols,
        k_stage,
        threads: 4 * subgroup,
        stage_operands: false,
        subgroup_rows: 2,
        prefetch: false,
    };
    let partition_field = if typed.is_some() { "splits" } else { "_pad" };
    let a_type = MatrixTypes::name(types.a);
    let b_type = MatrixTypes::name(types.b);
    let out_type = MatrixTypes::name(types.output);
    let a_gather = prologue.and_then(|p| p.gather.as_ref());
    if a_gather.is_some() {
        assert!(
            variant != MatMulCoopVariant::AT && types.a == DType::F32,
            "cooperative input gather requires non-transposed F32 A"
        );
    }
    let a_array = if a_gather.is_some() {
        format!("array<{a_type}>")
    } else {
        format!("array<vec4<{a_type}>>")
    };
    let mut header = format!(
        "struct Params {{ m: u32, n: u32, k: u32, {partition_field}: u32 }}
         var<storage> matrix_a: {a_array};
"
    );
    if copies == 1 {
        header += &format!(
            "var<storage> matrix_b: array<vec4<{b_type}>>;
             var<storage, read_write> matrix_c: array<{out_type}>;
"
        );
    } else {
        for i in 0..copies {
            header += &format!(
                "var<storage> matrix_b{i}: array<vec4<{b_type}>>;
                 var<storage, read_write> matrix_c{i}: array<{out_type}>;
"
            );
        }
    }
    if fused_add {
        header += "var<storage> src: array<f32>;
";
    }
    header += "var<uniform> params: Params;
";
    if let Some(gather) = a_gather {
        header += &input_gather_subgroup_decl(gather);
    }
    workgroup::subgroup_kernel(
        shape,
        types,
        config.native_shape(),
        subgroup,
        &workgroup::SubgroupLayout {
            variant,
            header,
            dimensions: "let m = params.m;
let n = params.n;
let k = params.k;"
                .into(),
            a: "matrix_a",
            b: "matrix_b",
            c: "matrix_c",
            addend: fused_add.then_some("src"),
            prologue,
            epilogue,
            images: None,
            fixed_splits: if typed.is_some() { None } else { Some(1) },
            unaligned_loads: true,
            copies,
            epilogue_slices,
            row_bounds: true,
            column_bounds: true,
            gather: [
                a_gather.map(|_| workgroup::Gather {
                    name: "gather_a",
                    vector: true,
                }),
                None,
            ],
            scatter: None,
            scatter_spatial: None,
        },
    )
}

/// F32 8x8 cooperative matrices: four SIMD groups own disjoint
/// output quadrants, sharing 32 values along K between barriers.
fn gen_matmul_coop_f32_8x8(
    fused_add: bool,
    variant: MatMulCoopVariant,
    prologue: Option<&crate::compile::MatMulPrologue>,
    epilogue: Option<&crate::compile::MatMulEpilogue>,
    copies: u32,
    epilogue_slices: u32,
) -> ShaderModule {
    let a_gather = prologue.and_then(|p| p.gather.as_ref());
    if a_gather.is_some() {
        assert!(
            variant != MatMulCoopVariant::AT,
            "cooperative input gather requires non-transposed A"
        );
    }
    let epi_paired = epilogue.and_then(|e| {
        matmul_epilogue_paired_body_with_suffix(
            e,
            &crate::compile::slot::CoordEnv::STORE_DEFAULT,
            "",
        )
    });
    let epi_uses_erf = epilogue
        .is_some_and(|e| e.dag.uses_erf() || e.paired.as_ref().is_some_and(|p| p.dag.uses_erf()));
    let (prologue_decl, cache_decl, cache_init, a_transform) = prologue
        .map(|p| {
            matmul_prologue_body_wgsl(
                p,
                32,
                128,
                "lid.x",
                "tile_row",
                "m",
                "k",
                true,
                !epi_uses_erf,
            )
        })
        .unwrap_or_default();
    let epi_slices = if epilogue.is_none() {
        0
    } else if epilogue_slices == 0 {
        copies
    } else {
        epilogue_slices
    };
    let (epilogue_decl, epilogue_body) = epilogue
        .map(|e| {
            matmul_epilogue_to_wgsl_horizontal(
                e,
                &crate::compile::slot::CoordEnv::STORE_DEFAULT,
                copies > 1,
                epi_slices,
            )
        })
        .unwrap_or_default();
    // Always load along the contiguous global axis. Transposed variants
    // scatter the four components into the shared tile after the load.
    // Keep scalar storage elements: a trailing partial vec4 must not extend
    // beyond the logical buffer binding, even when an allocation is padded.
    let stage = |is_a: bool, transposed: bool| {
        if is_a && a_gather.is_some() {
            let mut body = String::new();
            for lane in 0u32..4 {
                let shared_index = format!("local_row * 32u + local_col + {lane}u");
                let apply = if a_transform.is_empty() {
                    String::new()
                } else {
                    format!(" let gr = gr_global; let tc = gc + {lane}u; {a_transform}")
                };
                body.push_str(&format!(
                    "{{\n\
                        var a_val = 0.0;\n\
                        if gr_global < m && gc + {lane}u < k {{\n\
                            a_val = gather_a_elem(gr_global, gc + {lane}u);{apply}\n\
                        }}\n\
                        shared_a[{shared_index}] = a_val;\n\
                    }}\n"
                ));
            }
            return format!(
                "for (var flat = lid.x; flat < 256u; flat += 128u) {{\n\
                    let local_row = flat / 8u;\n\
                    let local_col = (flat % 8u) * 4u;\n\
                    let gr_global = tile_row + local_row;\n\
                    let gc = t + local_col;\n\
                    {body}\
                }}"
            );
        }
        let (buffer, shared, row_base, col_base, rows, stride) = match (is_a, transposed) {
            (true, false) => ("matrix_a", "shared_a", "tile_row", "t", "m", "k"),
            (true, true) => ("matrix_a", "shared_a", "t", "tile_row", "k", "m"),
            (false, false) => ("$B_BUFFER", "shared_b", "t", "tile_col", "k", "n"),
            (false, true) => ("$B_BUFFER", "shared_b", "tile_col", "t", "n", "k"),
        };
        let mut fast = String::new();
        let mut edge = String::new();
        for (lane, component) in ["x", "y", "z", "w"].iter().enumerate() {
            let shared_index = if transposed {
                format!("(local_col + {lane}u) * 32u + local_row")
            } else {
                format!("local_row * 32u + local_col + {lane}u")
            };
            let apply_prologue = is_a && !a_transform.is_empty();
            let coordinates = if apply_prologue {
                if transposed {
                    format!("let gr = gc + {lane}u; let tc = gr_global;\n")
                } else {
                    format!("let gr = gr_global; let tc = gc + {lane}u;\n")
                }
            } else {
                String::new()
            };
            if apply_prologue {
                fast.push_str(&format!(
                    "{{ {coordinates} var a_val = v.{component}; {a_transform} {shared}[{shared_index}] = a_val; }}\n"
                ));
                edge.push_str(&format!(
                    "{{\n\
                        var a_val = 0.0;\n\
                        if gr_global < {rows} && gc + {lane}u < {stride} {{\n\
                            let address = gr_global * {stride} + gc + {lane}u;\n\
                            {coordinates}\
                            a_val = {buffer}[address];\n\
                            {a_transform}\n\
                        }}\n\
                        {shared}[{shared_index}] = a_val;\n\
                    }}\n"
                ));
            } else {
                fast.push_str(&format!(
                    "{{ {shared}[{shared_index}] = v.{component}; }}\n"
                ));
                edge.push_str(&format!(
                    "{{\n\
                        var value = 0.0;\n\
                        if gr_global < {rows} && gc + {lane}u < {stride} {{\n\
                            let address = gr_global * {stride} + gc + {lane}u;\n\
                            value = {buffer}[address];\n\
                        }}\n\
                        {shared}[{shared_index}] = value;\n\
                    }}\n"
                ));
            }
        }
        format!(
            "for (var flat = lid.x; flat < 256u; flat += 128u) {{\n\
                let local_row = flat / 8u;\n\
                let local_col = (flat % 8u) * 4u;\n\
                let gr_global = {row_base} + local_row;\n\
                let gc = {col_base} + local_col;\n\
                if gr_global < {rows} && gc + 4u <= {stride} {{\n\
                    let address = gr_global * {stride} + gc;\n\
                    let v = vec4<f32>({buffer}[address], {buffer}[address + 1u], {buffer}[address + 2u], {buffer}[address + 3u]);\n\
                    {fast}\n\
                }} else {{\n\
                    {edge}\n\
                }}\n\
            }}"
        )
    };
    let a_stage = stage(true, variant == MatMulCoopVariant::AT);
    let b_stage = stage(false, variant == MatMulCoopVariant::BT);
    let mut acc_init = String::new();
    let mut result_store = String::new();
    let mut bare_result_store = String::new();
    for (name, row, col) in [("00", 0, 0), ("01", 0, 8), ("10", 8, 0), ("11", 8, 8)] {
        let offset = format!("(tile_row + sg_row + {row}u) * n + tile_col + sg_col + {col}u");
        // Hoist pointer indices before the cooperative store statement.
        // Naga's SPIR-V backend needs their scalar expressions emitted first.
        acc_init.push_str(&format!("let c{name} = {offset};\n"));
        let init = if fused_add {
            acc_init.push_str(&format!(
                "let add{name} = (sg_row + {row}u) * 32u + sg_col + {col}u;\n"
            ));
            format!("coopLoadT<coop_mat8x8<f32,C>>(&shared_a[add{name}], 32u)")
        } else {
            "coop_mat8x8<f32,C>()".to_owned()
        };
        acc_init.push_str(&format!("var acc{name} = {init};\n"));
        let bare_stmt = format!(
            "if tile_sg < 4u && tile_row + sg_row + {row}u < m && tile_col + sg_col + {col}u < n {{\n\
             coopStoreT(acc{name}, &$C_BUFFER[c{name}], n);\n}}\n"
        );
        bare_result_store.push_str(&bare_stmt);
        if epilogue.is_some() {
            acc_init.push_str(&format!(
                "let s{name} = (sg_row + {row}u) * 32u + sg_col + {col}u;\n"
            ));
            result_store.push_str(&format!(
                "if tile_sg < 4u {{ coopStoreT(acc{name}, &shared_c[s{name}], 32u); }}\n"
            ));
        } else {
            result_store.push_str(&bare_stmt);
        }
    }
    if let Some(epi) = epilogue {
        let out_idx_expr =
            output_scatter_expr(epi.scatter.as_ref(), "idx", "0u", "row", "col", "m");
        if let Some(ref stage) = epi.neighbour {
            let (head_dim, theta_expr, pos_expr, inverse) = pairwise_rope_exprs(stage, "row");
            let sin_expr = if inverse { "-sin(angle)" } else { "sin(angle)" };
            assert!(
                head_dim <= 32 && 32u32.is_multiple_of(head_dim),
                "Apple 8x8 F32 coop matmul tile width 32 must be a multiple of RoPE head_dim {head_dim}"
            );
            let half_head = head_dim / 2;
            result_store.push_str("workgroupBarrier();\n");
            if !epi.is_identity_dag() {
                result_store.push_str(&format!(
                    "for (var local_idx = lid.x; local_idx < 1024u; local_idx += 128u) {{\n\
                         let lr = local_idx / 32u;\n\
                         let lc = local_idx % 32u;\n\
                         let row = tile_row + lr;\n\
                         let col = tile_col + lc;\n\
                         let owner = (lr / 16u) * 2u + (lc / 16u);\n\
                         if row < m && col < n && owner >= group_base && owner < group_base + 128u / sg_size {{\n\
                             let idx = row * n + col;\n\
                             let batch_row = row;\n\
                             let out_idx = idx;\n\
                             var val = shared_c[local_idx];\n\
                             {epilogue_body}\n\
                             shared_c[local_idx] = val;\n\
                         }}\n\
                     }}\n\
                     workgroupBarrier();\n"
                ));
            }
            result_store.push_str(&format!(
                "for (var local_idx = lid.x; local_idx < 1024u; local_idx += 128u) {{\n\
                     let lr = local_idx / 32u;\n\
                     let lc = local_idx % 32u;\n\
                     let row = tile_row + lr;\n\
                     let col = tile_col + lc;\n\
                     let owner = (lr / 16u) * 2u + (lc / 16u);\n\
                     if row < m && col < n && owner >= group_base && owner < group_base + 128u / sg_size {{\n\
                         let idx = row * n + col;\n\
                         let in_head = lc % {head_dim}u;\n\
                         let is_first = in_head < {half_head}u;\n\
                         let pair_in_head = select(in_head - {half_head}u, in_head, is_first);\n\
                         let partner_lc = select(lc - {half_head}u, lc + {half_head}u, is_first);\n\
                         let v0 = shared_c[lr * 32u + select(partner_lc, lc, is_first)];\n\
                         let v1 = shared_c[lr * 32u + select(lc, partner_lc, is_first)];\n\
                         let rope_pos = {pos_expr};\n\
                         let angle = f32(rope_pos) * pow({theta_expr}, -2.0 * f32(pair_in_head) / f32({head_dim}u));\n\
                         let cos_v = cos(angle);\n\
                         let sin_v = {sin_expr};\n\
                         let val = select(v0 * sin_v + v1 * cos_v, v0 * cos_v - v1 * sin_v, is_first);\n\
                         let out_idx = {out_idx_expr};\n\
                         $C_BUFFER[out_idx] = val;\n\
                     }}\n\
                 }}"
            ));
        } else {
            let transpose_scratch = epi
                .scatter
                .as_ref()
                .is_some_and(crate::compile::IndexMap::is_row_contiguous_transpose);
            let (coords, read_shared) = if transpose_scratch {
                (
                    "let lc = local_idx / 32u;\n\
                     let lr = local_idx % 32u;",
                    "shared_c[lr * 32u + lc]",
                )
            } else {
                (
                    "let lr = local_idx / 32u;\n\
                     let lc = local_idx % 32u;",
                    "shared_c[local_idx]",
                )
            };
            let store_ops = if let Some((ref paired_body, offset)) = epi_paired {
                format!(
                    "let acc_val = {read_shared};\n\
                     {{\n\
                         var val = acc_val;\n\
                         {epilogue_body}\n\
                         $C_BUFFER[out_idx] = val;\n\
                     }}\n\
                     {{\n\
                         var val = acc_val;\n\
                         {paired_body}\n\
                         $C_BUFFER[out_idx + {offset}u] = val;\n\
                     }}"
                )
            } else {
                format!(
                    "var val = {read_shared};\n\
                     {epilogue_body}\n\
                     $C_BUFFER[out_idx] = val;"
                )
            };
            result_store.push_str(&format!(
                "workgroupBarrier();\n\
                 for (var local_idx = lid.x; local_idx < 1024u; local_idx += 128u) {{\n\
                     {coords}\n\
                     let row = tile_row + lr;\n\
                     let col = tile_col + lc;\n\
                     let owner = (lr / 16u) * 2u + (lc / 16u);\n\
                     if row < m && col < n && owner >= group_base && owner < group_base + 128u / sg_size {{\n\
                         let idx = row * n + col;\n\
                         let batch_row = row;\n\
                         let out_idx = {out_idx_expr};\n\
                         {store_ops}\n\
                     }}\n\
                 }}"
            ));
        }
    }
    let render_coop8 = |store: &str| {
        preprocess(
            include_str!("shaders/matmul_coop_f32_8x8.wgsl"),
            &[
                ("$PROLOGUE_DECL", &prologue_decl),
                ("$PROLOGUE_CACHE_DECL", &cache_decl),
                ("$PROLOGUE_CACHE_INIT", &cache_init),
                ("$EPILOGUE_DECL", &epilogue_decl),
                ("$A_STAGE", &a_stage),
                ("$B_STAGE", &b_stage),
                ("$ACC_INIT", &acc_init),
                (
                    "$ADDEND_STAGE",
                    if fused_add {
                        "for (var flat = lid.x; flat < 1024u; flat += 128u) {\n\
                            let row = tile_row + flat / 32u;\n\
                            let col = tile_col + flat % 32u;\n\
                            var value = 0.0;\n\
                            if row < m && col < n { value = src[row * n + col]; }\n\
                            shared_a[flat] = value;\n\
                        }\n\
                        workgroupBarrier();"
                    } else {
                        ""
                    },
                ),
                (
                    "$ACC_READY",
                    if fused_add { "workgroupBarrier();" } else { "" },
                ),
                ("$RESULT_STORE", store),
                (
                    "$FUSED_ADD_DECL",
                    if fused_add {
                        "var<storage> src: array<f32>;"
                    } else {
                        ""
                    },
                ),
                (
                    "$RESULT_SHARED_DECL",
                    if epilogue.is_some() {
                        "var<workgroup> shared_c: array<f32, 1024>;"
                    } else {
                        ""
                    },
                ),
            ],
        )
    };
    let src = render_coop8(&result_store);
    let bare_src = (copies > 1 && epilogue.is_some() && epi_slices < copies)
        .then(|| render_coop8(&bare_result_store));
    matmul_module_mixed(
        &src,
        bare_src.as_deref(),
        "array<f32>",
        Some(128),
        copies,
        epi_slices,
    )
}

/// Variant selector for gen_matmul_coop_inner.
#[derive(Clone, Copy, PartialEq)]
pub enum MatMulCoopVariant {
    /// C = A @ B  (standard)
    Normal,
    /// `C = A @ B^T` (`B` is `[N,K]`, accessed transposed)
    BT,
    /// `C = A^T @ B` (`A` is `[K,M]`, accessed transposed)
    AT,
}

/// Cooperative-matrix tile sizes supported by the device, filtered by precision policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CoopCaps {
    pub f16_tile: u32,
    pub f32_tile: u32,
    /// Native F16 shape `[rows, 16, 16]` for attention products and scaled gradients,
    /// or zero when unavailable.
    #[serde(default)]
    pub f16_attention_rows: u32,
}

impl CoopCaps {
    pub fn is_supported(&self) -> bool {
        self.f16_tile > 0 || self.f32_tile > 0 || self.f16_attention_rows > 0
    }
    /// True when the kernels that hardcode `coop_mat16x16<f16, ...>`
    /// can run (NVIDIA, RDNA3, Xe-HPG). False on Apple's 8x8 f32 path
    /// or any GPU without KHR_cooperative_matrix at the right tile size.
    pub fn supports_16x16_f16(&self) -> bool {
        self.f16_tile == 16
    }

    /// Best native F16×F16→F32 cooperative matrix shape `[M, N, K]`,
    /// including rectangular `[8, 16, 16]` (Intel Xe2 / XMX) alongside
    /// square `[16, 16, 16]` and `[8, 8, 8]`.
    pub fn f16_shape(&self) -> Option<[u32; 3]> {
        if self.f16_tile == 16 {
            Some([16, 16, 16])
        } else if self.f16_attention_rows > 0 {
            Some([self.f16_attention_rows, 16, 16])
        } else if self.f16_tile > 0 {
            Some([self.f16_tile; 3])
        } else {
            None
        }
    }
}

#[cfg(test)]
mod coop_caps_tests {
    use super::CoopCaps;

    #[test]
    fn cooperative_caps_respect_tile_and_precision_requirements() {
        assert!(
            CoopCaps {
                f16_attention_rows: 8,
                ..Default::default()
            }
            .is_supported()
        );
        assert_eq!(
            CoopCaps {
                f16_attention_rows: 8,
                ..Default::default()
            }
            .f16_shape(),
            Some([8, 16, 16])
        );
        assert_eq!(
            CoopCaps {
                f16_tile: 16,
                f32_tile: 0,
                f16_attention_rows: 16,
            }
            .f16_shape(),
            Some([16, 16, 16])
        );
        assert_eq!(
            CoopCaps {
                f16_tile: 8,
                f32_tile: 0,
                f16_attention_rows: 0,
            }
            .f16_shape(),
            Some([8, 8, 8])
        );
        assert_eq!(CoopCaps::default().f16_shape(), None);
        assert!(
            CoopCaps {
                f16_tile: 16,
                f32_tile: 0,
                f16_attention_rows: 0,
            }
            .supports_16x16_f16()
        );
        for tile in [0, 8, 32] {
            assert!(
                !CoopCaps {
                    f16_tile: tile,
                    f32_tile: 0,
                    f16_attention_rows: 0,
                }
                .supports_16x16_f16(),
                "hard-coded 16x16 shaders must reject tile {tile}",
            );
        }
        use crate::CoopPolicy;
        for f32_tile in [0, 8, 16] {
            let caps = CoopCaps {
                f16_tile: 16,
                f32_tile,
                f16_attention_rows: 16,
            };
            let strict = CoopPolicy::NativeF32.filter_caps(caps);
            assert_eq!(strict.f32_tile, f32_tile);
            assert!(!strict.supports_16x16_f16());
            assert_eq!(strict.f16_attention_rows, 0);
            assert_eq!(strict.is_supported(), f32_tile != 0);
            assert_eq!(CoopPolicy::Disabled.filter_caps(caps), CoopCaps::default());
            assert_eq!(CoopPolicy::Auto.filter_caps(caps), caps);
            let f16_only = CoopPolicy::AllowF16.filter_caps(caps);
            assert_eq!(f16_only.f16_tile, caps.f16_tile);
            assert_eq!(f16_only.f16_attention_rows, caps.f16_attention_rows);
        }
    }

    #[test]
    fn coop_config_canonicalizes_zero_tile_rows_for_eq_and_hash() {
        use super::CoopConfig;
        use std::hash::{Hash, Hasher};

        let explicit = CoopConfig::square(16, true);
        let legacy_zero = CoopConfig {
            tile_size: 16,
            tile_rows: 0,
            use_f16_input: true,
        };
        assert_eq!(explicit, legacy_zero);
        let hash_of = |c: CoopConfig| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            c.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash_of(explicit), hash_of(legacy_zero));
        assert_eq!(
            CoopConfig::from_shape([8, 16, 16], true).native_shape(),
            [8, 16, 16]
        );
    }

    #[test]
    #[should_panic(expected = "N == K")]
    fn coop_config_from_shape_rejects_mismatched_n_and_k() {
        let _ = super::CoopConfig::from_shape([16, 16, 32], true);
    }
}

mod attention;
pub(crate) mod attention_block_grad;
mod conv_coop;
pub use attention::*;
pub use conv_coop::{Conv2dCoopDirection, generate_conv2d_coop_module};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::attention_grad::{AttentionGrad, Operands, Part, Path};

    const COOP_F16: Path = Path::Cooperative(Operands::F16);

    #[test]
    fn ordinary_weight_gradients_have_no_split_partition_logic() {
        for tile in [MatMulTile::Small, MatMulTile::Large] {
            let ordinary = conv_grad_weight_tiled(tile, false, 16, false, None);
            assert!(!ordinary.source.contains("num_workgroups"));
            assert!(!ordinary.source.contains("k_end"));
            assert!(ordinary.source.contains("var t = 0u;"));
            let split = conv_grad_weight_tiled(tile, true, 16, false, None);
            assert!(split.source.contains("num_workgroups"));
            assert!(split.source.contains("var t = first * 16u;"));
        }
    }

    #[test]
    fn all_shaders_generate_valid_modules() {
        let groups = [
            (
                ShaderGroup::ChunkedRelativeAttention,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::Sgd, naga::valid::Capabilities::empty()),
            (ShaderGroup::Adam, naga::valid::Capabilities::empty()),
            (ShaderGroup::Transpose, naga::valid::Capabilities::empty()),
            (ShaderGroup::MatMul, naga::valid::Capabilities::empty()),
            (ShaderGroup::MatMulAdd, naga::valid::Capabilities::empty()),
            (ShaderGroup::MatMulAT, naga::valid::Capabilities::empty()),
            (ShaderGroup::MatMulBT, naga::valid::Capabilities::empty()),
            (ShaderGroup::BlockMatMul, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::BlockMatMulAT,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::BlockMatMulBT,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::BatchMatMul, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::BatchMatMulAT,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::BatchMatMulBT,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::MatMulATAdd, naga::valid::Capabilities::empty()),
            (ShaderGroup::MatMulBTAdd, naga::valid::Capabilities::empty()),
            // The GEMV family's reduction is a generation-time choice, and
            // the subgroup form needs `SUBGROUP`. Derive the requirement from
            // the shape these groups are actually generated with rather than
            // asserting the tree's, or this table silently stops describing
            // what `generate_module` emits.
            (ShaderGroup::MatMulGemv, gemv_caps(ShaderGroup::MatMulGemv)),
            (
                ShaderGroup::MatMulGemvAdd,
                gemv_caps(ShaderGroup::MatMulGemvAdd),
            ),
            (
                ShaderGroup::MatMulGemvBT,
                gemv_caps(ShaderGroup::MatMulGemvBT),
            ),
            (
                ShaderGroup::MatMulGemvBTAdd,
                gemv_caps(ShaderGroup::MatMulGemvBTAdd),
            ),
            (ShaderGroup::Reduce, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::CrossEntropy,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::RmsNormAdd, naga::valid::Capabilities::empty()),
            (ShaderGroup::Embedding, naga::valid::Capabilities::empty()),
            (ShaderGroup::ToF16, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::ToBF16,
                naga::valid::Capabilities::SHADER_BFLOAT16,
            ),
            (
                ShaderGroup::FromBF16,
                naga::valid::Capabilities::SHADER_BFLOAT16,
            ),
            (ShaderGroup::RoPE, naga::valid::Capabilities::empty()),
            (ShaderGroup::RoPEGrad, naga::valid::Capabilities::empty()),
            (ShaderGroup::LayerNorm, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::LayerNormStats,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::GroupNormMeanRstd,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::MultiHeadAttn,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::FlashAttention,
                naga::valid::Capabilities::SUBGROUP,
            ),
            (
                ShaderGroup::FlashAttentionCoop,
                naga::valid::Capabilities::COOPERATIVE_MATRIX
                    | naga::valid::Capabilities::SHADER_FLOAT16
                    | naga::valid::Capabilities::SUBGROUP,
            ),
            (
                ShaderGroup::FlashAttentionProducts,
                naga::valid::Capabilities::COOPERATIVE_MATRIX
                    | naga::valid::Capabilities::SHADER_FLOAT16
                    | naga::valid::Capabilities::SUBGROUP,
            ),
            (
                ShaderGroup::FlashAttentionCoopF32,
                naga::valid::Capabilities::COOPERATIVE_MATRIX | naga::valid::Capabilities::SUBGROUP,
            ),
            (ShaderGroup::SwiGLUGrad, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::SwiGLUConcat,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::SumRows, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::Conv2dGradWeightGemm,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::Conv2dGradWeightGemmSmall,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::Conv2dGradWeightGemm16,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::Conv2dGradWeightGemmSplit,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::Conv2dGradWeightGemmSplitSmall,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::Conv2dGradWeightGemmSplit16,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::RmsNormGrad, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::RmsNormGradWRowPar,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::ScatterAdd, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::ScatterAddAtomic,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::BceLoss, naga::valid::Capabilities::empty()),
            (
                ShaderGroup::GlobalAvgPoolGrad,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::PairwiseGrad,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::GradClipNormSq,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::GradClipScale,
                naga::valid::Capabilities::empty(),
            ),
            (
                ShaderGroup::AdaptiveGradClip,
                naga::valid::Capabilities::empty(),
            ),
            (ShaderGroup::GradAccum, naga::valid::Capabilities::empty()),
        ];
        let groups: Vec<_> = groups
            .iter()
            .copied()
            .chain(
                AttentionGrad::ALL
                    .map(|kernel| (ShaderGroup::AttentionGrad(kernel), kernel.capabilities())),
            )
            .collect();

        let flags = naga::valid::ValidationFlags::all() ^ naga::valid::ValidationFlags::BINDINGS;
        for &(group, caps) in &groups {
            let sm = generate_module(group, MatmulKnobs::default());
            naga::valid::Validator::new(flags, caps)
                .validate(&sm.module)
                .unwrap_or_else(|e| {
                    panic!("{group:?}: generated module failed validation: {e:#?}")
                });
        }

        // Subgroup LayerNorm is selected at runtime when the device exposes subgroups.
        let ln_sub = generate_layer_norm_subgroup();
        naga::valid::Validator::new(flags, naga::valid::Capabilities::SUBGROUP)
            .validate(&ln_sub.module)
            .unwrap_or_else(|e| {
                panic!("LayerNorm (subgroup): generated module failed validation: {e:#?}")
            });

        // Cooperative execution is a modifier rather than a group, so its
        // modules are reached through the scalar group they derive from.
        let coop_caps = naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::SUBGROUP;
        let config = CoopConfig::square(16, true);
        for &(group, caps) in &groups {
            if coop_shape(group).is_none() {
                continue;
            }
            let sm = generate_module_coop(group, &config);
            naga::valid::Validator::new(flags, caps | coop_caps)
                .validate(&sm.module)
                .unwrap_or_else(|e| {
                    panic!("{group:?} (coop): generated module failed validation: {e:#?}")
                });
        }
    }

    /// Verify the generated modules contain the expected entry points.
    #[test]
    fn entry_points_present() {
        let m = generate_module(ShaderGroup::Reduce, MatmulKnobs::default());
        let names: Vec<&str> = m
            .module
            .entry_points
            .iter()
            .map(|ep| ep.name.as_str())
            .collect();
        assert!(names.contains(&"sum_all"));
        assert!(names.contains(&"mean_all"));

        let m = generate_module(ShaderGroup::SumRows, MatmulKnobs::default());
        let names: Vec<&str> = m
            .module
            .entry_points
            .iter()
            .map(|ep| ep.name.as_str())
            .collect();
        assert!(names.contains(&"sum_rows"));
    }

    #[test]
    fn cooperative_attention_staging_types_and_storage() {
        for head_dim in [16, 32, 64, 128, 256, 512] {
            for (group, shader, scalar_arrays) in [
                (
                    ShaderGroup::FlashAttentionCoop,
                    generate_flash_attention_coop_module(head_dim),
                    &["shared_v"][..],
                ),
                (
                    ShaderGroup::FlashAttentionCoopF32,
                    generate_flash_attention_coop_f32_module(head_dim),
                    &["shared_q", "shared_k_t", "shared_v"][..],
                ),
                (
                    ShaderGroup::AttentionGrad(AttentionGrad::new(Part::Q, COOP_F16)),
                    generate_flash_grad_q_coop_f16_module(head_dim),
                    &[
                        "shared_result",
                        "shared_score",
                        "shared_dp",
                        "shared_anchor",
                    ][..],
                ),
                (
                    ShaderGroup::AttentionGrad(AttentionGrad::new(Part::KV, COOP_F16)),
                    generate_flash_grad_kv_coop_f16_module(head_dim),
                    &[
                        "shared_result",
                        "shared_score",
                        "shared_dp",
                        "shared_anchor",
                    ][..],
                ),
            ] {
                for &name in scalar_arrays {
                    let (_, var) = shader
                        .module
                        .global_variables
                        .iter()
                        .find(|&(_, var)| var.name.as_deref() == Some(name))
                        .expect("scalar staging array");
                    let naga::TypeInner::Array { base, .. } = shader.module.types[var.ty].inner
                    else {
                        panic!("{group:?}: {name} must be an array");
                    };
                    assert!(
                        matches!(
                            shader.module.types[base].inner,
                            naga::TypeInner::Scalar(naga::Scalar {
                                kind: naga::ScalarKind::Float,
                                width: 4
                            })
                        ),
                        "{group:?}: {name} must preserve f32 precision"
                    );
                }
                let mut layout = naga::proc::Layouter::default();
                layout.update(shader.module.to_ctx()).unwrap();
                let mut bytes = 0u32;
                for (_, var) in shader.module.global_variables.iter() {
                    if var.space == naga::AddressSpace::WorkGroup {
                        let ty = layout[var.ty];
                        bytes = ty.alignment.round_up(bytes) + ty.size;
                    }
                }
                assert_eq!(
                    attention_coop_shared_bytes(group, head_dim),
                    u64::from(bytes),
                    "{group:?}, head_dim={head_dim}",
                );
            }
        }
    }

    /// Scalar backward kernels validate and stay inside the 16 KiB staging
    /// budget at every head width, cap, precision and default subgroup
    /// width. A width covering a query's lanes, and only such a width, makes
    /// a subgroup kernel, which reads the live width to check it.
    #[test]
    fn scalar_attention_backward_staging_fits_16_kib() {
        use crate::kernels::attention_grad::Part;
        for head_dim in [16, 32, 64, 80, 128, 256, 512, 1024] {
            for cap in [4, 8, 16, 32, 64] {
                let (_, tpq) = attention_lanes(head_dim, cap);
                for subgroup in [0, 32, 64] {
                    for part in [Part::Q, Part::KV] {
                        for f16 in [false, true] {
                            let shader =
                                generate_flash_grad_module(part, head_dim, cap, subgroup, 256, f16);
                            let what = format!(
                                "{part:?} head={head_dim} cap={cap} subgroup={subgroup} f16={f16}"
                            );
                            naga::valid::Validator::new(
                                naga::valid::ValidationFlags::all()
                                    & !naga::valid::ValidationFlags::BINDINGS,
                                naga::valid::Capabilities::all(),
                            )
                            .validate(&shader.module)
                            .unwrap_or_else(|error| panic!("{what}: {error:?}"));
                            assert!(workgroup_bytes(&shader) <= 16384, "{what}");
                            let reads_width = shader.module.entry_points[0]
                                .function
                                .arguments
                                .iter()
                                .any(|argument| {
                                    argument.binding
                                        == Some(naga::Binding::BuiltIn(naga::BuiltIn::SubgroupSize))
                                });
                            let covers =
                                tpq > 1 && subgroup >= tpq && subgroup % tpq == 0 && 256 / tpq > 1;
                            assert_eq!(reads_width, covers, "{what}");
                        }
                    }
                }
            }
        }
        // F16 tiles round Q/K/V once at the load. dO stays f32: Whisper's
        // upstream gradients are smaller than the f16 normal range, and an
        // f16 dO tile flushes v_proj to zero.
        let kv = generate_flash_grad_module(Part::KV, 64, 16, 64, 128, true);
        assert_eq!(
            workgroup_element(&kv, "shared_q"),
            (naga::ScalarKind::Float, 2)
        );
        assert_eq!(
            workgroup_element(&kv, "shared_do"),
            (naga::ScalarKind::Float, 4)
        );
    }

    fn workgroup_bytes(shader: &ShaderModule) -> u32 {
        let mut layout = naga::proc::Layouter::default();
        layout.update(shader.module.to_ctx()).unwrap();
        let mut bytes = 0;
        for (_, var) in shader.module.global_variables.iter() {
            if var.space == naga::AddressSpace::WorkGroup {
                let ty = layout[var.ty];
                bytes = ty.alignment.round_up(bytes) + ty.size;
            }
        }
        bytes
    }

    /// Kind and byte width of the elements of workgroup array `name`.
    fn workgroup_element(shader: &ShaderModule, name: &str) -> (naga::ScalarKind, u8) {
        let module = &shader.module;
        let (_, var) = module
            .global_variables
            .iter()
            .find(|&(_, var)| var.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("no workgroup array {name}"));
        let naga::TypeInner::Array { base, .. } = module.types[var.ty].inner else {
            panic!("{name} is not an array");
        };
        let scalar = match module.types[base].inner {
            naga::TypeInner::Scalar(scalar) | naga::TypeInner::Vector { scalar, .. } => scalar,
            ref other => panic!("{name} holds {other:?}"),
        };
        (scalar.kind, scalar.width)
    }

    #[test]
    fn coop_f32_attention_staging_preserves_f32_and_matches_storage_gate() {
        for (shader, expected_bytes) in [
            (
                generate_flash_grad_q_coop_f32_module_with_tile(64, 16),
                FLASH_GRAD_COOP_F32_SHARED_BYTES,
            ),
            (
                generate_flash_grad_kv_coop_f32_module_with_tile(64, 16),
                FLASH_GRAD_COOP_F32_SHARED_BYTES,
            ),
            (
                generate_flash_grad_q_coop_f32_module(64),
                FLASH_GRAD_COOP_F32_SHARED_BYTES,
            ),
            (
                generate_flash_grad_kv_coop_f32_module(64),
                FLASH_GRAD_COOP_F32_SHARED_BYTES,
            ),
        ] {
            assert!(!shader.source.contains("f16"));
            let mut layout = naga::proc::Layouter::default();
            layout.update(shader.module.to_ctx()).unwrap();
            let mut bytes = 0;
            for (_, var) in shader.module.global_variables.iter() {
                if var.space != naga::AddressSpace::WorkGroup {
                    continue;
                }
                let naga::TypeInner::Array { base, .. } = shader.module.types[var.ty].inner else {
                    panic!("f32 cooperative attention workgroup storage must be an f32 array");
                };
                assert!(matches!(
                    shader.module.types[base].inner,
                    naga::TypeInner::Scalar(naga::Scalar {
                        kind: naga::ScalarKind::Float,
                        width: 4
                    })
                ));
                bytes += layout[var.ty].size;
            }
            assert_eq!(bytes, expected_bytes);
        }
    }

    #[test]
    fn test_flash_attention_wgsl() {
        let mut shape = FlashAttentionShape::default();
        shape.fit_shared_memory(1024, 32768);
        assert_eq!(shape.keys, 2);
        assert!(shape.shared_bytes(1024) <= 32768);
        for hd in [32, 64, 128, 256] {
            for ept in [8, 16, 32] {
                for interleave in [false, true] {
                    for (threads, keys) in [(256, 8), (128, 16), (256, 2), (128, 4)] {
                        let sm = generate_flash_attention_module(
                            hd,
                            ept,
                            FlashAttentionShape {
                                threads,
                                keys,
                                interleave,
                            },
                        );
                        naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all()
                                ^ naga::valid::ValidationFlags::BINDINGS,
                            naga::valid::Capabilities::SUBGROUP,
                        )
                        .validate(&sm.module)
                        .unwrap();
                    }
                }
            }
        }
        // F16 keys widen in the dot product; V stays F32 so a peaked
        // softmax keeps its value.
        let keys_only = generate_flash_attention_module_for_device(
            64,
            16,
            FlashAttentionShape {
                threads: 256,
                keys: 8,
                interleave: true,
            },
            true,
            true,
        );
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all() ^ naga::valid::ValidationFlags::BINDINGS,
            naga::valid::Capabilities::SUBGROUP | naga::valid::Capabilities::SHADER_FLOAT16,
        )
        .validate(&keys_only.module)
        .unwrap();
        assert_eq!(
            workgroup_element(&keys_only, "shared_k"),
            (naga::ScalarKind::Float, 2)
        );
        assert_eq!(
            workgroup_element(&keys_only, "shared_v"),
            (naga::ScalarKind::Float, 4)
        );
    }

    #[test]
    fn flash_f16_staging_keeps_dot_accumulators_f32() {
        for shader in [
            generate_flash_attention_module_for_device(
                64,
                4,
                FlashAttentionShape::default(),
                true,
                true,
            ),
            generate_flash_attention_module_for_device(
                64,
                4,
                FlashAttentionShape::default(),
                false,
                true,
            ),
            generate_flash_attention_module_for_device(
                64,
                4,
                FlashAttentionShape::default(),
                true,
                false,
            ),
            generate_flash_grad_module(
                crate::kernels::attention_grad::Part::Q,
                64,
                4,
                32,
                256,
                true,
            ),
            generate_flash_grad_module(
                crate::kernels::attention_grad::Part::KV,
                64,
                4,
                32,
                256,
                true,
            ),
        ] {
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all() & !naga::valid::ValidationFlags::BINDINGS,
                naga::valid::Capabilities::all(),
            )
            .validate(&shader.module)
            .unwrap();
            let mut dots = 0;
            for (index, entry) in shader.module.entry_points.iter().enumerate() {
                for (handle, expression) in entry.function.expressions.iter() {
                    if matches!(
                        expression,
                        naga::Expression::Math {
                            fun: naga::MathFunction::Dot,
                            ..
                        }
                    ) {
                        dots += 1;
                        assert_eq!(
                            info.get_entry_point(index)[handle]
                                .ty
                                .inner_with(&shader.module.types),
                            &naga::TypeInner::Scalar(naga::Scalar::F32),
                            "{}",
                            shader.hint
                        );
                    }
                }
            }
            assert!(dots > 0, "{}", shader.hint);
        }
    }

    #[test]
    fn grad_clip_norm_avoids_device_scope_storage_atomics() {
        let module = generate_module(ShaderGroup::GradClipNormSq, MatmulKnobs::default());
        assert!(!module.source.contains("array<atomic"));
        assert!(!module.source.contains("atomicLoad"));
    }

    #[test]
    fn scatter_add_uses_float_cas() {
        let module = generate_module(ShaderGroup::ScatterAddAtomic, MatmulKnobs::default());
        assert!(module.source.contains("array<atomic"));
        assert!(module.source.contains("atomicLoad"));
        assert!(module.source.contains("atomicCompareExchangeWeak"));
    }

    #[test]
    fn horizontal_matmul_modules_validate() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let coops = [
            CoopConfig::square(16, true),
            CoopConfig::from_shape([8, 16, 16], true),
        ];
        for count in [2u32, 3] {
            for group in [
                ShaderGroup::MatMul,
                ShaderGroup::MatMulAT,
                ShaderGroup::MatMulBT,
            ] {
                let module =
                    generate_horizontal_matmul(group, count, None, workgroup::SUBGROUP_WIDTH);
                assert!(module.source.contains("matrix_b0"));
                assert!(module.source.contains("horiz_0"));
                Validator::new(flags, Capabilities::empty())
                    .validate(&module.module)
                    .unwrap_or_else(|e| panic!("horizontal {group:?} {count} failed: {e:#?}"));
            }
            for coop in &coops {
                let module = generate_horizontal_matmul(
                    ShaderGroup::MatMul,
                    count,
                    Some(coop),
                    workgroup::SUBGROUP_WIDTH,
                );
                assert!(module.source.contains("matrix_b0"));
                Validator::new(
                    flags,
                    Capabilities::COOPERATIVE_MATRIX
                        | Capabilities::SHADER_FLOAT16
                        | Capabilities::SUBGROUP,
                )
                .validate(&module.module)
                .unwrap_or_else(|e| {
                    panic!(
                        "horizontal coop {count} {:?} failed: {e:#?}",
                        coop.native_shape()
                    )
                });
            }
        }
    }

    #[test]
    fn coop_f32_multi_simd_matmul_modules_validate() {
        use crate::compile::{BufferRef, IndexMap, MatMulEpilogue, MatMulPrologue, SlotInput};
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        let config = CoopConfig::square(8, false);
        assert_eq!(config.matmul_output_tile(), 32);
        assert_eq!(
            config.output_tile(),
            16,
            "convolution geometry is unchanged"
        );
        let prologue = MatMulPrologue {
            inputs: vec![
                SlotInput {
                    buf: BufferRef(3),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(4),
                    map: IndexMap::per_k_col(),
                },
            ],
            dag: None,
            gather: None,
        };
        let epilogue = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0), Pw::Relu(0)],
                output: 1,
            },
            inputs: Vec::new(),
            neighbour: None,
            scatter: None,
            paired: None,
        };
        for group in [
            ShaderGroup::MatMul,
            ShaderGroup::MatMulAdd,
            ShaderGroup::MatMulAT,
            ShaderGroup::MatMulATAdd,
            ShaderGroup::MatMulBT,
            ShaderGroup::MatMulBTAdd,
        ] {
            for copies in [1, 2, 3] {
                for (prologue, epilogue) in [
                    (None, None),
                    (Some(&prologue), None),
                    (None, Some(&epilogue)),
                ] {
                    let (fused_add, variant) = coop_shape(group).unwrap();
                    let module = gen_matmul_coop_wgsl_full(
                        fused_add,
                        variant,
                        &config,
                        prologue,
                        epilogue,
                        copies,
                        WeightFormat::F32,
                    );
                    assert_eq!(module.module.entry_points[0].workgroup_size, [128, 1, 1]);
                    assert!(!module.source.contains("enable f16"));
                    assert!(module.source.contains("group_base += 128u / sg_size"));
                    Validator::new(
                        ValidationFlags::all() ^ ValidationFlags::BINDINGS,
                        Capabilities::COOPERATIVE_MATRIX | Capabilities::SUBGROUP,
                    )
                    .validate(&module.module)
                    .unwrap_or_else(|error| panic!("{group:?}, {copies} copies: {error:#?}"));
                }
            }
        }
    }

    #[test]
    fn cooperative_matmul_epilogue_stages_and_validates() {
        use crate::compile::MatMulEpilogue;
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let epilogue = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0), Pw::Silu(0), Pw::Relu(1)],
                output: 2,
            },
            inputs: Vec::new(),
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let config = CoopConfig::square(16, true);
        let capabilities = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SHADER_FLOAT16
            | Capabilities::SUBGROUP;
        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;

        for group in [
            ShaderGroup::MatMul,
            ShaderGroup::MatMulAdd,
            ShaderGroup::MatMulAT,
            ShaderGroup::MatMulBT,
        ] {
            let module = generate_coop_matmul_with_dag_epilogue(
                group,
                &config,
                &epilogue,
                WeightFormat::F32,
                workgroup::SUBGROUP_WIDTH,
            );
            assert!(module.source.contains("var<workgroup> scratch: array<f32,"));
            assert!(module.source.contains("var val = scratch["));
            Validator::new(flags, capabilities)
                .validate(&module.module)
                .unwrap_or_else(|error| {
                    panic!("{group:?} cooperative epilogue failed validation: {error:#?}")
                });
        }
    }

    /// f16-input tiles, square and rectangular, read stored f16 weights
    /// directly in every layout, with and without a fused epilogue.
    #[test]
    fn cooperative_matmul_reads_f16_weights() {
        use crate::compile::{BufferRef, IndexMap, MatMulEpilogue, MatMulPrologue, SlotInput};
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let epilogue = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0), Pw::Silu(0)],
                output: 1,
            },
            inputs: Vec::new(),
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let prologue = MatMulPrologue {
            inputs: vec![
                SlotInput {
                    buf: BufferRef(3),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(4),
                    map: IndexMap::per_k_col(),
                },
            ],
            dag: None,
            gather: None,
        };
        let capabilities = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SHADER_FLOAT16
            | Capabilities::SUBGROUP;
        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let configs = [
            CoopConfig::square(16, true),
            CoopConfig::from_shape([8, 16, 16], true),
        ];
        for (config, group) in configs.iter().flat_map(|config| {
            [
                ShaderGroup::MatMul,
                ShaderGroup::MatMulAdd,
                ShaderGroup::MatMulAT,
                ShaderGroup::MatMulBT,
                ShaderGroup::MatMulBTAdd,
            ]
            .map(|group| (config, group))
        }) {
            let plain = generate_module_coop_weighted(
                group,
                config,
                WeightFormat::F16,
                workgroup::SUBGROUP_WIDTH,
            );
            assert!(plain.source.contains("vec4<f16>"), "{group:?}");
            let fused = generate_coop_matmul_with_dag_epilogue(
                group,
                config,
                &epilogue,
                WeightFormat::F16,
                workgroup::SUBGROUP_WIDTH,
            );
            let (add, variant) = coop_shape(group).unwrap();
            let with_prologue = gen_matmul_coop_with_prologue(
                add,
                variant,
                config,
                &prologue,
                WeightFormat::F16,
                workgroup::SUBGROUP_WIDTH,
            );
            for module in [plain, fused, with_prologue] {
                Validator::new(flags, capabilities)
                    .validate(&module.module)
                    .unwrap_or_else(|error| {
                        panic!(
                            "{group:?} {:?} f16 weights: {error:#?}",
                            config.native_shape()
                        )
                    });
            }
        }
    }

    /// Verify every shader group compiles to SPIR-V without panics.
    /// This catches "Expression [N] is not cached!" bugs in hand-built IR.
    /// Skipped on Apple targets where naga's spv-out backend is not available.
    #[test]
    #[cfg(not(target_vendor = "apple"))]
    fn all_shaders_compile_to_spirv() {
        let empty = naga::valid::Capabilities::empty();
        let coop = naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::SUBGROUP;
        let groups: &[(ShaderGroup, naga::valid::Capabilities)] = &[
            (ShaderGroup::Sgd, empty),
            (ShaderGroup::Adam, empty),
            (ShaderGroup::Transpose, empty),
            (ShaderGroup::MatMul, empty),
            (ShaderGroup::MatMulAdd, empty),
            (ShaderGroup::MatMulAT, empty),
            (ShaderGroup::MatMulBT, empty),
            (ShaderGroup::BlockMatMul, empty),
            (ShaderGroup::BlockMatMulAT, empty),
            (ShaderGroup::BlockMatMulBT, empty),
            (ShaderGroup::BatchMatMul, empty),
            (ShaderGroup::BatchMatMulAT, empty),
            (ShaderGroup::BatchMatMulBT, empty),
            (ShaderGroup::MatMulATAdd, empty),
            (ShaderGroup::MatMulBTAdd, empty),
            (ShaderGroup::Reduce, empty),
            (ShaderGroup::CrossEntropy, empty),
            (ShaderGroup::RmsNormAdd, empty),
            (ShaderGroup::Embedding, empty),
            (ShaderGroup::ToF16, empty),
            (
                ShaderGroup::ToBF16,
                naga::valid::Capabilities::SHADER_BFLOAT16,
            ),
            (
                ShaderGroup::FromBF16,
                naga::valid::Capabilities::SHADER_BFLOAT16,
            ),
            (ShaderGroup::RoPE, empty),
            (ShaderGroup::RoPEGrad, empty),
            (ShaderGroup::LayerNorm, empty),
            (ShaderGroup::LayerNormStats, empty),
            (ShaderGroup::GroupNormMeanRstd, empty),
            (ShaderGroup::MultiHeadAttn, empty),
            (
                ShaderGroup::FlashAttention,
                naga::valid::Capabilities::SUBGROUP,
            ),
            (ShaderGroup::FlashAttentionCoop, coop),
            (ShaderGroup::FlashAttentionCoopF32, coop),
            (ShaderGroup::SwiGLUGrad, empty),
            (ShaderGroup::SwiGLUConcat, empty),
            (ShaderGroup::SumRows, empty),
            (ShaderGroup::Conv2dGradWeightGemm, empty),
            (ShaderGroup::Conv2dGradWeightGemmSmall, empty),
            (ShaderGroup::Conv2dGradWeightGemm16, empty),
            (ShaderGroup::Conv2dGradWeightGemmSplit, empty),
            (ShaderGroup::Conv2dGradWeightGemmSplitSmall, empty),
            (ShaderGroup::Conv2dGradWeightGemmSplit16, empty),
            (ShaderGroup::RmsNormGrad, empty),
            (ShaderGroup::RmsNormGradWRowPar, empty),
            (ShaderGroup::ScatterAdd, empty),
            (ShaderGroup::ScatterAddAtomic, empty),
            (ShaderGroup::BceLoss, empty),
            (ShaderGroup::GlobalAvgPoolGrad, empty),
            (ShaderGroup::PairwiseGrad, empty),
            (ShaderGroup::GradClipNormSq, empty),
            (ShaderGroup::GradClipScale, empty),
            (ShaderGroup::AdaptiveGradClip, empty),
            (ShaderGroup::GradAccum, empty),
        ];
        let groups: Vec<_> = groups
            .iter()
            .copied()
            .chain(
                AttentionGrad::ALL
                    .map(|kernel| (ShaderGroup::AttentionGrad(kernel), kernel.capabilities())),
            )
            .collect();

        let flags = naga::valid::ValidationFlags::all() ^ naga::valid::ValidationFlags::BINDINGS;
        let options = naga::back::spv::Options {
            lang_version: (1, 0),
            flags: naga::back::spv::WriterFlags::empty(),
            capabilities: None,
            bounds_check_policies: naga::proc::BoundsCheckPolicies::default(),
            binding_map: Default::default(),
            ..Default::default()
        };

        let mut failed = Vec::new();
        for &(group, caps) in &groups {
            // See note in all_shaders_generate_valid_modules
            if matches!(
                group,
                ShaderGroup::Conv2dGemmCoop | ShaderGroup::Conv2dGradInputGemmCoop
            ) {
                continue;
            }
            let sm = generate_module(group, MatmulKnobs::default());
            let info = match naga::valid::Validator::new(flags, caps).validate(&sm.module) {
                Ok(info) => info,
                Err(e) => {
                    failed.push(format!("{group:?}: validation failed: {e}"));
                    continue;
                }
            };
            // Try each entry point
            for ep in &sm.module.entry_points {
                let pipeline_options = naga::back::spv::PipelineOptions {
                    shader_stage: naga::ShaderStage::Compute,
                    entry_point: ep.name.clone(),
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    naga::back::spv::write_vec(&sm.module, &info, &options, Some(&pipeline_options))
                }));
                match result {
                    Ok(Ok(_)) => {}
                    Ok(Err(e)) => failed.push(format!("{group:?}/{}: SPIR-V error: {e}", ep.name)),
                    Err(e) => {
                        let msg = e
                            .downcast_ref::<String>()
                            .map(|s| s.as_str())
                            .or_else(|| e.downcast_ref::<&str>().copied())
                            .unwrap_or("unknown panic");
                        failed.push(format!("{group:?}/{}: SPIR-V panic: {msg}", ep.name));
                    }
                }
            }
        }
        if !failed.is_empty() {
            panic!("SPIR-V compilation failures:\n{}", failed.join("\n"));
        }
    }

    fn assert_params_layout<P: crate::compile::DispatchParams>(module: &naga::Module) {
        let params = module
            .global_variables
            .iter()
            .find(|&(_, gv)| gv.name.as_deref() == Some("params"))
            .expect("missing params uniform")
            .1;
        let naga::TypeInner::Struct { ref members, span } = module.types[params.ty].inner else {
            panic!("params must be a struct");
        };
        assert_eq!(span as usize, std::mem::size_of::<P>(), "uniform size");
        let fields: Vec<_> = members
            .iter()
            .map(|member| (member.name.as_deref().unwrap(), member.offset as usize))
            .collect();
        assert_eq!(fields, P::FIELDS, "uniform member names and offsets");
    }

    #[test]
    #[should_panic(expected = "uniform member names and offsets")]
    fn params_layout_rejects_same_size_field_swap() {
        let source = ROPE_PARAMS_WGSL
            .replace("theta_bits:", "swapped:")
            .replace("pos_offset:", "theta_bits:")
            .replace("swapped:", "pos_offset:");
        let module =
            naga::front::wgsl::parse_str(&format!("{source}\nvar<uniform> params: Params;"))
                .unwrap();
        assert_params_layout::<crate::compile::RoPEParams>(&module);
    }

    #[test]
    #[should_panic(expected = "uniform member names and offsets")]
    fn params_layout_rejects_offset_change() {
        let mut module = naga::front::wgsl::parse_str(&format!(
            "{ROPE_PARAMS_WGSL}\nvar<uniform> params: Params;"
        ))
        .unwrap();
        let params_type = module.global_variables.iter().next().unwrap().1.ty;
        let mut ty = module.types[params_type].clone();
        let naga::TypeInner::Struct {
            ref mut members, ..
        } = ty.inner
        else {
            unreachable!();
        };
        // Keep names and total size unchanged, isolating the offset check.
        // A WGSL vec3 must start at 16 here, unlike an unaligned Rust array.
        let axes = members
            .iter_mut()
            .find(|m| m.name.as_deref() == Some("axes_dim"))
            .unwrap();
        assert_eq!(axes.offset, 16);
        axes.offset = 12;
        module.types.replace(params_type, ty);
        assert_params_layout::<crate::compile::RoPEParams>(&module);
    }

    /// Verify that shader global variable names match the runtime ShaderData
    /// struct field names. Blade resolves bindings by name — a mismatch causes
    /// a runtime panic ("Unable to resolve binding for ...").
    #[test]
    fn shader_globals_match_runtime_bindings() {
        use crate::compile::{
            AttentionParams, CachedBlockAttentionParams, RoPEParams, ShaderEntry,
            WinogradInputParams, WinogradOutputParams, WinogradWeightParams,
        };
        use std::collections::HashSet;

        // Expected global variable names for each ShaderEntry, derived from
        // the runtime ShaderData structs. Workgroup vars (tile_a, tile_b) and
        // builtin args are not bound by blade and can be ignored.
        fn expected_globals(entry: &ShaderEntry) -> Vec<&'static str> {
            match *entry {
                // Generated kernels bind by their kernel's own layout.
                ShaderEntry::Generated => Vec::new(),
                ShaderEntry::BlockMatMul
                | ShaderEntry::BlockMatMulAT
                | ShaderEntry::BlockMatMulBT
                | ShaderEntry::BatchMatMul
                | ShaderEntry::BatchMatMulAT
                | ShaderEntry::BatchMatMulBT => vec!["matrix_a", "matrix_b", "matrix_c", "params"],
                ShaderEntry::MatMul
                | ShaderEntry::MatMulAT
                | ShaderEntry::MatMulBT
                | ShaderEntry::MatMulGemv
                | ShaderEntry::MatMulGemvBT => {
                    vec!["matrix_a", "matrix_b", "matrix_c", "params"]
                }
                ShaderEntry::MatMulGemvAdd | ShaderEntry::MatMulGemvBTAdd => {
                    vec!["matrix_a", "matrix_b", "matrix_c", "src", "params"]
                }
                ShaderEntry::FusedMatMulAdd
                | ShaderEntry::FusedMatMulATAdd
                | ShaderEntry::FusedMatMulBTAdd => {
                    vec!["matrix_a", "matrix_b", "matrix_c", "src", "params"]
                }
                ShaderEntry::SumAll
                | ShaderEntry::MeanAll
                | ShaderEntry::SumRows
                | ShaderEntry::RoPE
                | ShaderEntry::RoPEGrad => vec!["src", "dst", "params"],
                ShaderEntry::SgdUpdate => vec!["segments", "param", "grad", "params"],
                ShaderEntry::AdamUpdate => vec![
                    "segments",
                    "param",
                    "grad",
                    "m",
                    "v",
                    "grouped_grad_norm",
                    "params",
                ],
                ShaderEntry::ScatterAdd => vec!["indices", "src", "dst", "params"],
                ShaderEntry::ScatterAddAtomic => {
                    vec!["indices", "src", "row_scale", "dst", "params"]
                }
                ShaderEntry::BceLoss => vec!["pred", "labels", "loss_out", "params"],
                ShaderEntry::CrossEntropyLoss | ShaderEntry::CrossEntropyLossIndices => {
                    vec!["logits", "labels", "grad_out", "loss_out", "params"]
                }
                ShaderEntry::Transpose => vec!["src", "dst", "params"],
                ShaderEntry::RmsNormAdd => vec!["src", "bias", "residual", "dst", "params"],
                ShaderEntry::Embedding => vec!["indices", "src", "dst", "params"],
                ShaderEntry::ToF16 | ShaderEntry::ToBF16 | ShaderEntry::FromBF16 => {
                    vec!["src", "dst", "params"]
                }
                ShaderEntry::LayerNorm => vec!["src", "src_b", "bias", "dst", "params"],
                ShaderEntry::MultiHeadAttn
                | ShaderEntry::FlashAttention
                | ShaderEntry::FlashAttentionCoop
                | ShaderEntry::FlashAttentionProducts
                | ShaderEntry::FlashAttentionCoopF32 => {
                    vec!["src_a", "src_b", "bias", "dst", "lse", "params"]
                }
                ShaderEntry::AttentionGrad(kernel) => kernel.globals().to_vec(),
                // All three SwiGLUGrad entries share the same module globals
                ShaderEntry::SwiGLUGradGate | ShaderEntry::SwiGLUGradUp | ShaderEntry::SiluGrad => {
                    vec!["src_a", "src_b", "src_c", "dst", "params"]
                }
                ShaderEntry::SwiGLUConcat
                | ShaderEntry::SwiGLUConcatGrad
                | ShaderEntry::GeGLUConcat
                | ShaderEntry::GeGLUConcatGrad => {
                    vec!["src_a", "src_b", "dst", "params"]
                }
                ShaderEntry::RmsNormGradW
                | ShaderEntry::RmsNormGradWRowPar
                | ShaderEntry::RmsNormGradX => {
                    vec!["src_a", "src_b", "bias", "dst", "params"]
                }
                ShaderEntry::LayerNormGradWB | ShaderEntry::LayerNormGradX => {
                    vec!["src_a", "src_b", "bias", "dst", "params"]
                }
                ShaderEntry::RmsNormRsqrt => vec!["src", "dst", "params"],
                ShaderEntry::CacheWrite => vec!["src", "dst", "kv_pos_buf", "params"],
                ShaderEntry::CacheWritePrefix => {
                    vec!["src", "dst", "kv_pos_buf", "valid_len_buf", "params"]
                }
                ShaderEntry::CachedAttention | ShaderEntry::CachedQueryAttention => {
                    vec!["src_a", "src_b", "bias", "kv_pos_buf", "dst", "params"]
                }
                ShaderEntry::CachedBlockAttention | ShaderEntry::CachedBlockAttentionSplit => {
                    vec![
                        "src_a",
                        "src_b",
                        "bias",
                        "kv_pos_buf",
                        "valid_len_buf",
                        "dst",
                        "params",
                    ]
                }
                ShaderEntry::CachedBlockAttentionCombine => {
                    vec!["partials", "dst", "params"]
                }
                ShaderEntry::ChunkedRelativeAttention => {
                    vec!["src_a", "src_b", "bias", "relative_k", "dst", "params"]
                }
                ShaderEntry::PrefixLast => vec!["src", "valid_len_buf", "dst", "params"],
                ShaderEntry::GroupNorm | ShaderEntry::GroupNormSilu => {
                    vec!["src", "src_b", "bias", "dst", "params"]
                }
                ShaderEntry::GroupNormApply => {
                    vec!["src", "src_b", "bias", "dst", "partials", "params"]
                }
                ShaderEntry::GroupNormStats => vec!["src", "dst", "params"],
                ShaderEntry::LayerNormStats
                | ShaderEntry::GroupNormMeanRstd
                | ShaderEntry::GroupNormCombineStats => {
                    vec!["src", "mean_out", "rstd_out", "params"]
                }
                ShaderEntry::GroupNormGradInput
                | ShaderEntry::GroupNormGradWeightBias
                | ShaderEntry::GroupNormGradStats => {
                    vec!["src_a", "src_b", "bias", "dst", "stats", "params"]
                }
                ShaderEntry::Concat => vec!["src_a", "src_b", "dst", "params"],
                ShaderEntry::BiasedAttention => {
                    vec!["q", "k", "v", "bias", "kv_pos", "dst", "params"]
                }
                ShaderEntry::SplitA | ShaderEntry::SplitB | ShaderEntry::Permute => {
                    vec!["src", "dst", "params"]
                }
                ShaderEntry::Upsample2x | ShaderEntry::Upsample2xGrad => {
                    vec!["src", "dst", "params"]
                }
                ShaderEntry::Conv2dDw => {
                    vec!["src", "weight", "dst", "params"]
                }
                ShaderEntry::MulPerChannel => vec!["src", "gate", "dst", "params"],
                ShaderEntry::Conv2dGemm
                | ShaderEntry::Conv2dBF16 { .. }
                | ShaderEntry::Conv2dGemmSmall
                | ShaderEntry::Conv2dGemm16
                | ShaderEntry::Conv2dGemmCoopGen(..) => vec!["src", "weight", "dst", "params"],
                ShaderEntry::Conv2dGradInputGemm
                | ShaderEntry::Conv2dGradInputGemmSmall
                | ShaderEntry::Conv2dGradInputGemm16
                | ShaderEntry::Conv2dGradInputGemmCoopGen(..) => {
                    vec!["grad_out", "weight", "dst", "params"]
                }
                ShaderEntry::Conv2dGradWeightGemm
                | ShaderEntry::Conv2dGradWeightGemmSmall
                | ShaderEntry::Conv2dGradWeightGemm16
                | ShaderEntry::Conv2dGradWeightGemmSplit
                | ShaderEntry::Conv2dGradWeightGemmSplitSmall
                | ShaderEntry::Conv2dGradWeightGemmSplit16 => {
                    vec!["grad_out", "src", "dst", "params"]
                }
                ShaderEntry::RoPEDynamic | ShaderEntry::RoPEPositions | ShaderEntry::AxialRoPE => {
                    vec!["src", "dst", "pos_offset_buf", "params"]
                }
                ShaderEntry::RoPEDynamicFactors => {
                    vec!["src", "dst", "pos_offset_buf", "factors", "params"]
                }
                ShaderEntry::MaxPool2d
                | ShaderEntry::GlobalAvgPool
                | ShaderEntry::GlobalAvgPoolGrad => vec!["src", "dst", "params"],
                ShaderEntry::MaxPool2dGrad => vec!["grad_out", "src", "dst", "params"],
                ShaderEntry::PairwiseGrad => {
                    vec!["src_a", "src_b", "src_c", "dst", "params"]
                }
                ShaderEntry::WinogradInputTransform
                | ShaderEntry::WinogradOutputTransform { fused: false } => {
                    vec!["src", "dst", "params"]
                }
                ShaderEntry::WinogradOutputTransform { fused: true } => {
                    vec!["src", "dst", "params", "residual"]
                }
                ShaderEntry::WinogradBatchedMatMul => {
                    vec!["matrix_a", "matrix_b", "matrix_c", "params"]
                }
                ShaderEntry::WinogradWeightTransform => vec!["src", "dst", "params"],
                ShaderEntry::GradClipNormSq
                | ShaderEntry::GradClipScale
                | ShaderEntry::GradAccum => vec!["segments", "grad", "acc", "params"],
                ShaderEntry::AdaptiveGradClip => {
                    vec!["segments", "param", "grad", "partials", "scales", "params"]
                }
            }
        }

        let entries = [
            ShaderEntry::BlockMatMul,
            ShaderEntry::BlockMatMulAT,
            ShaderEntry::BlockMatMulBT,
            ShaderEntry::BatchMatMul,
            ShaderEntry::BatchMatMulAT,
            ShaderEntry::BatchMatMulBT,
            ShaderEntry::MatMul,
            ShaderEntry::MatMulAT,
            ShaderEntry::MatMulBT,
            ShaderEntry::MatMulGemv,
            ShaderEntry::MatMulGemvAdd,
            ShaderEntry::MatMulGemvBT,
            ShaderEntry::MatMulGemvBTAdd,
            ShaderEntry::FusedMatMulAdd,
            ShaderEntry::FusedMatMulATAdd,
            ShaderEntry::FusedMatMulBTAdd,
            ShaderEntry::SgdUpdate,
            ShaderEntry::GradClipNormSq,
            ShaderEntry::GradClipScale,
            ShaderEntry::AdaptiveGradClip,
            ShaderEntry::GradAccum,
            ShaderEntry::SumAll,
            ShaderEntry::MeanAll,
            ShaderEntry::CrossEntropyLoss,
            ShaderEntry::CrossEntropyLossIndices,
            ShaderEntry::Transpose,
            ShaderEntry::Embedding,
            ShaderEntry::RoPE,
            ShaderEntry::RoPEGrad,
            ShaderEntry::LayerNorm,
            ShaderEntry::MultiHeadAttn,
            ShaderEntry::FlashAttention,
            ShaderEntry::FlashAttentionCoop,
            ShaderEntry::FlashAttentionCoopF32,
            ShaderEntry::FlashAttentionProducts,
            ShaderEntry::SwiGLUGradGate,
            ShaderEntry::SwiGLUGradUp,
            ShaderEntry::SwiGLUConcat,
            ShaderEntry::SwiGLUConcatGrad,
            ShaderEntry::GeGLUConcat,
            ShaderEntry::GeGLUConcatGrad,
            ShaderEntry::SiluGrad,
            ShaderEntry::RmsNormGradW,
            ShaderEntry::RmsNormGradWRowPar,
            ShaderEntry::RmsNormGradX,
            ShaderEntry::LayerNormGradWB,
            ShaderEntry::LayerNormGradX,
            ShaderEntry::RmsNormRsqrt,
            ShaderEntry::LayerNormStats,
            ShaderEntry::AdamUpdate,
            ShaderEntry::ScatterAdd,
            ShaderEntry::ScatterAddAtomic,
            ShaderEntry::BceLoss,
            ShaderEntry::GroupNorm,
            ShaderEntry::GroupNormSilu,
            ShaderEntry::GroupNormStats,
            ShaderEntry::GroupNormMeanRstd,
            ShaderEntry::GroupNormCombineStats,
            ShaderEntry::GroupNormApply,
            ShaderEntry::GroupNormGradInput,
            ShaderEntry::GroupNormGradWeightBias,
            ShaderEntry::GroupNormGradStats,
            ShaderEntry::Concat,
            ShaderEntry::SplitA,
            ShaderEntry::SplitB,
            ShaderEntry::Permute,
            ShaderEntry::BiasedAttention,
            ShaderEntry::Upsample2x,
            ShaderEntry::Upsample2xGrad,
            ShaderEntry::Conv2dDw,
            ShaderEntry::MulPerChannel,
            ShaderEntry::Conv2dGemm,
            ShaderEntry::Conv2dGemmSmall,
            ShaderEntry::Conv2dGemm16,
            ShaderEntry::Conv2dGradInputGemm,
            ShaderEntry::Conv2dGradInputGemmSmall,
            ShaderEntry::Conv2dGradInputGemm16,
            ShaderEntry::Conv2dGradWeightGemm,
            ShaderEntry::Conv2dGradWeightGemmSmall,
            ShaderEntry::Conv2dGradWeightGemm16,
            ShaderEntry::Conv2dGradWeightGemmSplit,
            ShaderEntry::Conv2dGradWeightGemmSplitSmall,
            ShaderEntry::Conv2dGradWeightGemmSplit16,
            ShaderEntry::WinogradInputTransform,
            ShaderEntry::WinogradOutputTransform { fused: false },
            ShaderEntry::WinogradOutputTransform { fused: true },
            ShaderEntry::WinogradBatchedMatMul,
            ShaderEntry::WinogradWeightTransform,
            ShaderEntry::CacheWrite,
            ShaderEntry::CacheWritePrefix,
            ShaderEntry::CachedAttention,
            ShaderEntry::CachedQueryAttention,
            ShaderEntry::CachedBlockAttention,
            ShaderEntry::CachedBlockAttentionSplit,
            ShaderEntry::CachedBlockAttentionCombine,
            ShaderEntry::ChunkedRelativeAttention,
            ShaderEntry::PrefixLast,
            ShaderEntry::RoPEDynamic,
            ShaderEntry::RoPEDynamicFactors,
            ShaderEntry::RoPEPositions,
            ShaderEntry::AxialRoPE,
            ShaderEntry::MaxPool2d,
            ShaderEntry::MaxPool2dGrad,
            ShaderEntry::GlobalAvgPool,
            ShaderEntry::GlobalAvgPoolGrad,
            ShaderEntry::PairwiseGrad,
        ];
        let entries: Vec<_> = entries
            .into_iter()
            .chain(AttentionGrad::ALL.map(ShaderEntry::AttentionGrad))
            .collect();

        for entry in &entries {
            let group = entry.shader_group();
            let expected: HashSet<&str> = expected_globals(entry).into_iter().collect();

            let sm = generate_module(group, MatmulKnobs::default());
            match *entry {
                ShaderEntry::RoPE
                | ShaderEntry::RoPEGrad
                | ShaderEntry::RoPEDynamic
                | ShaderEntry::RoPEDynamicFactors
                | ShaderEntry::RoPEPositions
                | ShaderEntry::AxialRoPE => assert_params_layout::<RoPEParams>(&sm.module),
                ShaderEntry::MultiHeadAttn
                | ShaderEntry::FlashAttention
                | ShaderEntry::FlashAttentionCoop
                | ShaderEntry::FlashAttentionProducts
                | ShaderEntry::FlashAttentionCoopF32
                | ShaderEntry::AttentionGrad(_) => {
                    assert_params_layout::<AttentionParams>(&sm.module)
                }
                ShaderEntry::CachedBlockAttention
                | ShaderEntry::CachedBlockAttentionSplit
                | ShaderEntry::CachedBlockAttentionCombine => {
                    assert_params_layout::<CachedBlockAttentionParams>(&sm.module);
                }
                ShaderEntry::WinogradInputTransform => {
                    assert_params_layout::<WinogradInputParams>(&sm.module)
                }
                ShaderEntry::WinogradOutputTransform { .. } => {
                    assert_params_layout::<WinogradOutputParams>(&sm.module)
                }
                ShaderEntry::WinogradWeightTransform => {
                    assert_params_layout::<WinogradWeightParams>(&sm.module)
                }
                _ => {}
            }
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all() ^ naga::valid::ValidationFlags::BINDINGS,
                naga::valid::Capabilities::all(),
            )
            .validate(&sm.module)
            .unwrap();
            let ep_index = sm
                .module
                .entry_points
                .iter()
                .position(|ep| ep.name == entry.entry_point())
                .unwrap();
            let ep_info = info.get_entry_point(ep_index);

            let actual: HashSet<&str> = sm
                .module
                .global_variables
                .iter()
                .filter_map(|(handle, gv)| {
                    // Blade binds only resources used by this entry point.
                    if gv.space == naga::AddressSpace::WorkGroup || ep_info[handle].is_empty() {
                        return None;
                    }
                    gv.name.as_deref()
                })
                .collect();

            assert!(
                actual.is_subset(&expected),
                "{entry:?} (group {group:?}): shader globals {actual:?} include resources \
                 absent from the runtime bindings {expected:?}"
            );
        }
    }

    /// Verify that `generate_conv2d_coop_module` produces Naga-valid WGSL for
    /// various kernel configs, both forward and backward.
    #[test]
    fn generated_conv2d_coop_modules_are_valid() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let coop_caps = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SHADER_FLOAT16
            | Capabilities::SUBGROUP;
        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let configs = [
            CoopConfig::square(8, false),
            CoopConfig::square(16, false),
            CoopConfig::square(16, true),
            CoopConfig::from_shape([8, 16, 16], true),
        ];

        // Test several kernel configs x direction combinations
        let cases = [
            (1, 1, 1, Conv2dCoopDirection::Forward),
            (1, 1, 1, Conv2dCoopDirection::GradInput),
            (3, 3, 1, Conv2dCoopDirection::Forward),
            (3, 3, 1, Conv2dCoopDirection::GradInput),
            (3, 3, 2, Conv2dCoopDirection::Forward),
            (3, 3, 2, Conv2dCoopDirection::GradInput),
            (2, 4, 1, Conv2dCoopDirection::GradInput),
            (3, 2, 2, Conv2dCoopDirection::GradInput),
            (5, 5, 1, Conv2dCoopDirection::GradInput),
            (7, 7, 2, Conv2dCoopDirection::Forward),
        ];

        for config in configs {
            for &(kh, kw, stride, direction) in &cases {
                let sm = generate_conv2d_coop_module(
                    kh,
                    kw,
                    stride,
                    direction,
                    &config,
                    workgroup::SUBGROUP_WIDTH,
                    None,
                );
                let mut validator = Validator::new(flags, coop_caps);
                let result = validator.validate(&sm.module);
                assert!(
                    result.is_ok(),
                    "Conv2d coop gen (tile {} {kh}x{kw} s{stride} {direction:?}) failed validation: {:?}",
                    config.tile_size,
                    result.err()
                );
                // Every direction stores fully covered workgroups directly and
                // stages ragged edge tiles through shared memory with bounds
                // checks.
                let tile = config.output_tile();
                assert!(
                    sm.source
                        .contains(&format!("if (row + {tile}u <= m) & (col + {tile}u <= n)"))
                );
                assert!(sm.source.contains("var<workgroup> scratch: array<f32,"));
            }
        }
    }

    #[test]
    fn multi_input_epilogues_validate_across_contractions() {
        use crate::compile::{BufferRef, IndexMap, MatMulEpilogue, SlotInput};
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let coop_caps = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SHADER_FLOAT16
            | Capabilities::SUBGROUP;

        // val + epi_buf_0[col] + epi_buf_1[row] + epi_buf_2[batch_row] + epi_buf_3[idx] → relu
        let epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 5,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::LoadInput(2),
                    Pw::LoadInput(3),
                    Pw::LoadInput(4),
                    Pw::Add(0, 1),
                    Pw::Add(5, 2),
                    Pw::Add(6, 3),
                    Pw::Add(7, 4),
                    Pw::Relu(8),
                ],
                output: 9,
            },
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_col(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(12),
                    map: IndexMap::per_batch_row(),
                },
                SlotInput {
                    buf: BufferRef(13),
                    map: IndexMap::per_element(),
                },
            ],
            neighbour: None,
            scatter: None,
            paired: None,
        };

        let scalar_mm = generate_matmul_with_epilogue(
            ShaderGroup::MatMul,
            Some(&epi),
            MatMulOptions::default(),
        );
        Validator::new(flags, Capabilities::empty())
            .validate(&scalar_mm.module)
            .expect("scalar matmul multi-input epilogue should validate");

        let coop_cfg = CoopConfig::square(16, true);
        let coop_mm = generate_coop_matmul_with_dag_epilogue(
            ShaderGroup::MatMul,
            &coop_cfg,
            &epi,
            WeightFormat::F32,
            workgroup::SUBGROUP_WIDTH,
        );
        Validator::new(flags, coop_caps)
            .validate(&coop_mm.module)
            .expect("coop matmul multi-input epilogue should validate");

        let scalar_conv = generate_conv_module_with_epilogue(
            ShaderGroup::Conv2dGemm,
            16,
            false,
            None,
            Some(&epi),
        );
        Validator::new(flags, Capabilities::empty())
            .validate(&scalar_conv.module)
            .expect("scalar conv2d multi-input epilogue should validate");

        let coop_conv = generate_conv2d_coop_module(
            1,
            1,
            1,
            Conv2dCoopDirection::Forward,
            &coop_cfg,
            workgroup::SUBGROUP_WIDTH,
            Some(&epi),
        );
        Validator::new(flags, coop_caps)
            .validate(&coop_conv.module)
            .expect("coop conv2d multi-input epilogue should validate");

        for fused in [false, true] {
            let winograd = generate_winograd_output_with_epilogue(fused, Some(&epi));
            Validator::new(flags, Capabilities::empty())
                .validate(&winograd.module)
                .expect("winograd output multi-input epilogue should validate");
        }
    }

    #[test]
    fn output_scatter_epilogues_validate_across_contractions() {
        use crate::compile::{BufferRef, IndexMap, MatMulEpilogue, SlotInput};
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let coop_caps = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SHADER_FLOAT16
            | Capabilities::SUBGROUP;
        let coop_cfg = CoopConfig::square(16, true);

        for scatter in [
            IndexMap::transpose_2d(),
            IndexMap::permute(&[16, 4, 64], &[64, 1024, 1]),
        ] {
            // val + pre_bias[col] → relu + post_pos[out_idx] → scatter store
            let epi = MatMulEpilogue {
                dag: PointwiseDAG {
                    n_inputs: 3,
                    ops: vec![
                        Pw::LoadInput(0),
                        Pw::LoadInput(1),
                        Pw::Add(0, 1),
                        Pw::Relu(2),
                        Pw::LoadInput(2),
                        Pw::Add(3, 4),
                    ],
                    output: 5,
                },
                inputs: vec![
                    SlotInput {
                        buf: BufferRef(10),
                        map: IndexMap::per_col(),
                    },
                    SlotInput {
                        buf: BufferRef(11),
                        map: IndexMap::per_scattered_element(),
                    },
                ],
                neighbour: None,
                scatter: Some(scatter.clone()),
                paired: None,
            };

            let scalar_mm = generate_matmul_with_epilogue(
                ShaderGroup::MatMul,
                Some(&epi),
                MatMulOptions::default(),
            );
            Validator::new(flags, Capabilities::empty())
                .validate(&scalar_mm.module)
                .expect("scalar matmul scatter epilogue should validate");

            for cfg in [coop_cfg, CoopConfig::square(8, false)] {
                let coop_mm = generate_coop_matmul_with_dag_epilogue(
                    ShaderGroup::MatMul,
                    &cfg,
                    &epi,
                    WeightFormat::F32,
                    workgroup::SUBGROUP_WIDTH,
                );
                if scatter == IndexMap::transpose_2d() {
                    assert!(
                        coop_mm.source.contains("let lc = e /")
                            || coop_mm.source.contains("let lc = local_idx / 32u;"),
                        "Transpose2D should read scratch column-major for coalesced stores"
                    );
                    assert!(
                        coop_mm.source.contains("[out_idx] = val;"),
                        "Transpose2D must store at out_idx"
                    );
                }
                Validator::new(flags, coop_caps)
                    .validate(&coop_mm.module)
                    .expect("coop matmul scatter epilogue should validate");
            }

            let scalar_conv = generate_conv_module_with_epilogue(
                ShaderGroup::Conv2dGemm,
                16,
                false,
                None,
                Some(&epi),
            );
            Validator::new(flags, Capabilities::empty())
                .validate(&scalar_conv.module)
                .expect("scalar conv2d scatter epilogue should validate");

            let coop_conv = generate_conv2d_coop_module(
                1,
                1,
                1,
                Conv2dCoopDirection::Forward,
                &coop_cfg,
                workgroup::SUBGROUP_WIDTH,
                Some(&epi),
            );
            Validator::new(flags, coop_caps)
                .validate(&coop_conv.module)
                .expect("coop conv2d scatter epilogue should validate");

            let winograd = generate_winograd_output_with_epilogue(false, Some(&epi));
            Validator::new(flags, Capabilities::empty())
                .validate(&winograd.module)
                .expect("winograd output scatter epilogue should validate");

            let reg_mm = generate_register_matmul(
                [64, 64, 64],
                crate::kernels::matmul::RegisterTile {
                    rows: 4,
                    threads: 64,
                },
                crate::kernels::matmul::Layout::Plain,
                ProductBindings::Conv,
                None,
                Some(&epi),
            );
            Validator::new(flags, Capabilities::empty())
                .validate(&reg_mm.module)
                .expect("register matmul scatter epilogue should validate");

            let reg_conv = generate_register_conv(
                &[1, 32, 16, 16, 64, 3, 3, 1, 1, 16, 16, 1],
                crate::kernels::conv::RegisterBlock {
                    channels: 8,
                    pixels: 2,
                    threads: 64,
                },
                Some(&epi),
            );
            Validator::new(flags, Capabilities::empty())
                .validate(&reg_conv.module)
                .expect("register conv scatter epilogue should validate");
        }

        // GEMV + CacheWriteRow across plain, RmsNorm, quantized, and int-dot variants.
        let shape = GemvShape::initial(ShaderGroup::MatMulGemv);
        let gemv_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::SUBGROUP;
        let cache_epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0)],
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: None,
            scatter: Some(IndexMap::cache_write_row(BufferRef(12), 256)),
            paired: None,
        };
        for (format, norm) in [
            (WeightFormat::F32, false),
            (WeightFormat::F32, true),
            (WeightFormat::F16, false),
            (WeightFormat::Q40, true),
        ] {
            let sm = if norm {
                generate_module_gemv_rmsnorm_with_modifiers(
                    ShaderGroup::MatMulGemv,
                    shape,
                    format,
                    None,
                    Some(&cache_epi),
                )
            } else {
                generate_module_gemv_with_modifiers(
                    ShaderGroup::MatMulGemv,
                    format,
                    shape,
                    None,
                    Some(&cache_epi),
                )
            };
            Validator::new(flags, gemv_caps)
                .validate(&sm.module)
                .expect("GEMV CacheWriteRow should validate");
        }
        let int_dot_cw = generate_module_gemv_int_dot_with_modifiers(
            ShaderGroup::MatMulGemv,
            WeightFormat::Q40,
            shape,
            false,
            true,
            None,
            Some(&cache_epi),
        );
        Validator::new(flags, gemv_caps)
            .validate(&int_dot_cw.module)
            .expect("int-dot GEMV RmsNorm CacheWriteRow should validate");
    }

    #[test]
    fn gemv_and_conv2d_grad_input_epilogues_validate() {
        use crate::compile::{BufferRef, IndexMap, MatMulEpilogue, SlotInput};
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let gemv_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::SUBGROUP;
        let coop_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SUBGROUP;

        // Multi-input DAG: silu(val + bias[col]) + residual[idx]
        let multi_dag = PointwiseDAG {
            n_inputs: 3,
            ops: vec![
                Pw::LoadInput(0),
                Pw::LoadInput(1),
                Pw::Add(0, 1),
                Pw::Silu(2),
                Pw::LoadInput(2),
                Pw::Add(3, 4),
            ],
            output: 5,
        };
        let epi_plain = MatMulEpilogue {
            dag: multi_dag.clone(),
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_col(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_element(),
                },
            ],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let epi_cache = MatMulEpilogue {
            dag: multi_dag,
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_col(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_element(),
                },
            ],
            neighbour: None,
            scatter: Some(IndexMap::cache_write_row(BufferRef(12), 256)),
            paired: None,
        };

        // 1. Forward vec4 GEMV (F32, F16, Q40, RmsNorm, int-dot, Add) with & without CacheWriteRow.
        let fwd_shape = GemvShape::initial(ShaderGroup::MatMulGemv);
        for (group, format, norm, epi) in [
            (
                ShaderGroup::MatMulGemv,
                WeightFormat::F32,
                false,
                &epi_plain,
            ),
            (ShaderGroup::MatMulGemv, WeightFormat::F32, true, &epi_plain),
            (
                ShaderGroup::MatMulGemv,
                WeightFormat::F16,
                false,
                &epi_plain,
            ),
            (ShaderGroup::MatMulGemv, WeightFormat::Q40, true, &epi_plain),
            (
                ShaderGroup::MatMulGemvAdd,
                WeightFormat::F32,
                false,
                &epi_plain,
            ),
            (ShaderGroup::MatMulGemv, WeightFormat::F32, true, &epi_cache),
            (
                ShaderGroup::MatMulGemvAdd,
                WeightFormat::F32,
                false,
                &epi_cache,
            ),
        ] {
            let sm = if norm {
                generate_module_gemv_rmsnorm_with_modifiers(
                    group,
                    fwd_shape,
                    format,
                    None,
                    Some(epi),
                )
            } else {
                generate_module_gemv_with_modifiers(group, format, fwd_shape, None, Some(epi))
            };
            Validator::new(flags, gemv_caps)
                .validate(&sm.module)
                .unwrap_or_else(|e| {
                    panic!("GEMV {group:?} ({format:?}, norm={norm}) epilogue failed: {e}")
                });
        }
        for epi in [&epi_plain, &epi_cache] {
            let sm = generate_module_gemv_int_dot_with_modifiers(
                ShaderGroup::MatMulGemv,
                WeightFormat::Q40,
                fwd_shape,
                false,
                true,
                None,
                Some(epi),
            );
            Validator::new(flags, gemv_caps)
                .validate(&sm.module)
                .expect("int-dot GEMV RmsNorm epilogue should validate");
        }

        // 2. BT GEMV: 1-row (`matrix_c[col]`) and 4-row (`matrix_c[col + Ru]`), plain + Add + RmsNorm.
        for bt_rows in [1u32, 4u32] {
            let mut bt_shape = GemvShape::initial(ShaderGroup::MatMulGemvBT);
            bt_shape.bt_rows = bt_rows;
            for (group, norm) in [
                (ShaderGroup::MatMulGemvBT, false),
                (ShaderGroup::MatMulGemvBT, true),
                (ShaderGroup::MatMulGemvBTAdd, false),
            ] {
                let sm = if norm {
                    generate_module_gemv_rmsnorm_with_modifiers(
                        group,
                        bt_shape,
                        WeightFormat::F32,
                        None,
                        Some(&epi_plain),
                    )
                } else {
                    generate_module_gemv_with_modifiers(
                        group,
                        WeightFormat::F32,
                        bt_shape,
                        None,
                        Some(&epi_plain),
                    )
                };
                Validator::new(flags, gemv_caps)
                    .validate(&sm.module)
                    .unwrap_or_else(|e| {
                        panic!("BT GEMV {group:?} (bt_rows={bt_rows}, norm={norm}) failed: {e}")
                    });
            }
        }

        // 3. Conv2dGradInputGemm scalar (64/32/16 tiles) + cooperative (16x16 F16 and Apple 8x8 F32,
        //    stride 1 and stride 2) with ReluGrad + Add epilogue.
        let grad_epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 3,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::const_f32(0.0),
                    Pw::Greater(1, 2),
                    Pw::Mul(0, 3),
                    Pw::LoadInput(2),
                    Pw::Add(4, 5),
                ],
                output: 6,
            },
            inputs: vec![
                SlotInput {
                    buf: BufferRef(20),
                    map: IndexMap::per_element(),
                },
                SlotInput {
                    buf: BufferRef(21),
                    map: IndexMap::per_element(),
                },
            ],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        for group in [
            ShaderGroup::Conv2dGradInputGemm,
            ShaderGroup::Conv2dGradInputGemmSmall,
            ShaderGroup::Conv2dGradInputGemm16,
        ] {
            let sm = generate_conv_module_with_epilogue(group, 16, false, None, Some(&grad_epi));
            Validator::new(flags, Capabilities::empty())
                .validate(&sm.module)
                .unwrap_or_else(|e| panic!("scalar {group:?} epilogue failed: {e}"));
        }
        for stride in [1u32, 2u32] {
            for cfg in [CoopConfig::square(16, true), CoopConfig::square(8, false)] {
                let sm = generate_conv2d_coop_module(
                    3,
                    3,
                    stride,
                    Conv2dCoopDirection::GradInput,
                    &cfg,
                    workgroup::SUBGROUP_WIDTH,
                    Some(&grad_epi),
                );
                Validator::new(flags, coop_caps)
                    .validate(&sm.module)
                    .unwrap_or_else(|e| {
                        panic!("coop Conv2dGradInput (stride={stride}, cfg={cfg:?}) failed: {e}")
                    });
            }
        }
    }

    #[test]
    fn paired_slice_and_winograd_input_prologues_validate() {
        use crate::compile::{
            BufferRef, IndexMap, LoadGather, MatMulEpilogue, MatMulPrologue, SlotInput,
        };
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let gemv_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::SUBGROUP;
        let coop_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SUBGROUP;
        let wino_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::SHADER_BFLOAT16;

        // SwiGLU PairedSlice prologue: silu(a0) * a1 with zero extra buffers.
        let swiglu_pro = MatMulPrologue {
            inputs: Vec::new(),
            dag: Some(PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Silu(0),
                    Pw::Mul(2, 1),
                ],
                output: 3,
            }),
            gather: Some(LoadGather::paired(128, 64)),
        };
        let bias_epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
                output: 2,
            },
            inputs: vec![SlotInput {
                buf: BufferRef(10),
                map: IndexMap::per_col(),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        };

        // 1. Scalar, subgroup coop (16x16 F16), and Apple 8x8 F32 matmul generators.
        for group in [ShaderGroup::MatMul, ShaderGroup::MatMulBT] {
            let scalar = generate_matmul_with_modifiers(
                group,
                Some(&swiglu_pro),
                Some(&bias_epi),
                MatMulOptions::default(),
            );
            Validator::new(flags, Capabilities::empty())
                .validate(&scalar.module)
                .unwrap_or_else(|e| panic!("scalar {group:?} PairedSlice failed: {e}"));

            let (add, variant) = coop_shape(group).unwrap();
            for cfg in [CoopConfig::square(16, true), CoopConfig::square(8, false)] {
                let coop = gen_matmul_coop_with_modifiers(
                    add,
                    variant,
                    &cfg,
                    Some(&swiglu_pro),
                    Some(&bias_epi),
                    WeightFormat::F32,
                    workgroup::SUBGROUP_WIDTH,
                );
                Validator::new(flags, coop_caps)
                    .validate(&coop.module)
                    .unwrap_or_else(|e| panic!("coop {group:?} ({cfg:?}) PairedSlice failed: {e}"));
            }
        }

        // 2. GEMV: forward (F32, F16, Q40, int-dot) + BT (1-row & 4-row), with epilogue & CacheWriteRow.
        let fwd_shape = GemvShape::initial(ShaderGroup::MatMulGemv);
        let cw_epi = MatMulEpilogue {
            neighbour: None,
            scatter: Some(IndexMap::cache_write_row(BufferRef(11), 128)),
            ..bias_epi.clone()
        };
        for format in [WeightFormat::F32, WeightFormat::F16, WeightFormat::Q40] {
            let sm = generate_module_gemv_with_modifiers(
                ShaderGroup::MatMulGemv,
                format,
                fwd_shape,
                Some(&swiglu_pro),
                Some(&cw_epi),
            );
            Validator::new(flags, gemv_caps)
                .validate(&sm.module)
                .unwrap_or_else(|e| panic!("GEMV ({format:?}) PairedSlice+epilogue failed: {e}"));
        }
        let int_dot_mod = generate_module_gemv_int_dot_with_modifiers(
            ShaderGroup::MatMulGemv,
            WeightFormat::Q40,
            fwd_shape,
            false,
            false,
            Some(&swiglu_pro),
            Some(&bias_epi),
        );
        Validator::new(flags, gemv_caps)
            .validate(&int_dot_mod.module)
            .expect("int-dot GEMV PairedSlice+epilogue should validate");

        for bt_rows in [1u32, 4u32] {
            let mut bt_shape = GemvShape::initial(ShaderGroup::MatMulGemvBT);
            bt_shape.bt_rows = bt_rows;
            let sm = generate_module_gemv_with_modifiers(
                ShaderGroup::MatMulGemvBT,
                WeightFormat::F32,
                bt_shape,
                Some(&swiglu_pro),
                Some(&bias_epi),
            );
            Validator::new(flags, gemv_caps)
                .validate(&sm.module)
                .unwrap_or_else(|e| panic!("BT GEMV (rows={bt_rows}) PairedSlice failed: {e}"));
        }

        // 3. WinogradInputTransform with Upsample2x + SiLU + Broadcast bias across F32/F16/BF16.
        let wino_pro = MatMulPrologue {
            inputs: vec![SlotInput {
                buf: BufferRef(20),
                map: IndexMap::broadcast(256, 64),
            }],
            dag: Some(PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Add(0, 1),
                    Pw::Silu(2),
                ],
                output: 3,
            }),
            gather: Some(LoadGather::new(IndexMap::upsample_2x(8, 8))),
        };
        for storage in [crate::DType::F32, crate::DType::F16, crate::DType::BF16] {
            let sm = winograd::transform_with_prologue(
                ShaderGroup::WinogradInputTransform,
                storage,
                Some(&wino_pro),
            );
            Validator::new(flags, wino_caps)
                .validate(&sm.module)
                .unwrap_or_else(|e| {
                    panic!("WinogradInputTransform ({storage:?}) Upsample2x+DAG failed: {e}")
                });
        }
    }

    #[test]
    fn pairwise_rope_epilogues_validate() {
        use crate::compile::{
            BufferRef, IndexMap, MatMulEpilogue, NeighbourStage, RoPEPosition, SlotInput,
        };
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let gemv_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::SUBGROUP;
        let coop_caps = Capabilities::SHADER_FLOAT16
            | Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SUBGROUP;

        let bias_dag = PointwiseDAG {
            n_inputs: 2,
            ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
            output: 2,
        };

        // 1. Scalar matmul.wgsl (interleaved & plain) + subgroup coop 16x16 F16 (head_dim=64)
        //    + Apple 8x8 F32 (head_dim=32) across Static, DynamicOffset, PerRow RoPE + scatter.
        for pos in [
            RoPEPosition::Static { pos_offset: 3 },
            RoPEPosition::DynamicOffset {
                pos_buf: BufferRef(12),
                pos_offset: 0,
            },
            RoPEPosition::PerRow {
                pos_buf: BufferRef(12),
            },
        ] {
            let epi64 = MatMulEpilogue {
                dag: bias_dag.clone(),
                inputs: vec![SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_col(),
                }],
                neighbour: Some(NeighbourStage::RoPE {
                    head_dim: 64,
                    theta_bits: 10000.0f32.to_bits(),
                    position: pos.clone(),
                    inverse: false,
                }),
                scatter: Some(IndexMap::transpose_2d()),
                paired: None,
            };
            for interleave in [false, true] {
                let mut opts = MatMulOptions::default();
                opts.knobs.interleave_columns = interleave;
                let sm = generate_matmul_with_epilogue(ShaderGroup::MatMulAdd, Some(&epi64), opts);
                Validator::new(flags, Capabilities::empty())
                    .validate(&sm.module)
                    .unwrap_or_else(|e| {
                        panic!("scalar RoPE ({pos:?}, interleave={interleave}) failed: {e}")
                    });
            }

            let wg_shape = workgroup::WorkgroupMatmulShape {
                rows: 64,
                columns: 64,
                k_stage: 32,
                threads: 4 * workgroup::SUBGROUP_WIDTH,
                stage_operands: false,
                subgroup_rows: 2,
                prefetch: false,
            };
            let wg64 = generate_workgroup_matmul_for_device(
                ShaderGroup::MatMulBT,
                wg_shape,
                MatrixTypes::F32_AS_F16,
                [16, 16, 16],
                workgroup::SUBGROUP_WIDTH,
                true,
                None,
                Some(&epi64),
            );
            Validator::new(flags, coop_caps)
                .validate(&wg64.module)
                .unwrap_or_else(|e| panic!("workgroup coop 64x64 RoPE ({pos:?}) failed: {e}"));

            let epi32 = MatMulEpilogue {
                neighbour: Some(NeighbourStage::RoPE {
                    head_dim: 32,
                    theta_bits: 10000.0f32.to_bits(),
                    position: pos.clone(),
                    inverse: false,
                }),
                ..epi64.clone()
            };
            let coop16 = gen_matmul_coop_with_modifiers(
                false,
                MatMulCoopVariant::BT,
                &CoopConfig::square(16, true),
                None,
                Some(&epi32),
                WeightFormat::F32,
                workgroup::SUBGROUP_WIDTH,
            );
            Validator::new(flags, coop_caps)
                .validate(&coop16.module)
                .unwrap_or_else(|e| panic!("coop16 32x32 RoPE ({pos:?}) failed: {e}"));

            for cfg in [
                CoopConfig::square(16, true),
                CoopConfig::from_shape([8, 16, 16], true),
            ] {
                let coop16_64 = gen_matmul_coop_with_modifiers(
                    false,
                    MatMulCoopVariant::Normal,
                    &cfg,
                    None,
                    Some(&epi64),
                    WeightFormat::F32,
                    workgroup::SUBGROUP_WIDTH,
                );
                Validator::new(flags, coop_caps)
                    .validate(&coop16_64.module)
                    .unwrap_or_else(|e| {
                        panic!("coop 32x64 RoPE head_dim=64 ({cfg:?}, {pos:?}) failed: {e}")
                    });
            }

            let coop8 = gen_matmul_coop_with_modifiers(
                false,
                MatMulCoopVariant::Normal,
                &CoopConfig::square(8, false),
                None,
                Some(&epi32),
                WeightFormat::F32,
                workgroup::SUBGROUP_WIDTH,
            );
            Validator::new(flags, coop_caps)
                .validate(&coop8.module)
                .unwrap_or_else(|e| panic!("Apple 8x8 F32 RoPE ({pos:?}) failed: {e}"));
        }

        // 2. Paired-column GEMV RoPE across F32/F16/Q40/Q4K, RmsNorm, Add, Tree(cols=1,2), Subgroup, CacheWriteRow.
        let gemv_epi = MatMulEpilogue {
            dag: bias_dag,
            inputs: vec![SlotInput {
                buf: BufferRef(10),
                map: IndexMap::per_col(),
            }],
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 64,
                theta_bits: 10000.0f32.to_bits(),
                position: RoPEPosition::DynamicOffset {
                    pos_buf: BufferRef(11),
                    pos_offset: 0,
                },
                inverse: false,
            }),
            scatter: Some(IndexMap::cache_write_row(BufferRef(11), 256)),
            paired: None,
        };
        let mut tree_cols2 = GemvShape::initial(ShaderGroup::MatMulGemv);
        tree_cols2.reduction = GemvReduction::Tree;
        tree_cols2.threads = 128;
        tree_cols2.column_groups = 2;
        let mut sg_shape = GemvShape::initial(ShaderGroup::MatMulGemv);
        sg_shape.reduction = GemvReduction::Subgroup;
        sg_shape.column_groups = 1;
        for (group, format, shape, norm) in [
            (
                ShaderGroup::MatMulGemv,
                WeightFormat::F32,
                tree_cols2,
                false,
            ),
            (ShaderGroup::MatMulGemv, WeightFormat::F32, sg_shape, true),
            (ShaderGroup::MatMulGemv, WeightFormat::F16, sg_shape, true),
            (ShaderGroup::MatMulGemv, WeightFormat::Q40, sg_shape, true),
            (ShaderGroup::MatMulGemv, WeightFormat::Q4K, sg_shape, false),
            (
                ShaderGroup::MatMulGemvAdd,
                WeightFormat::F32,
                sg_shape,
                false,
            ),
        ] {
            let sm = generate_gemv_rope(group, format, shape, norm, &gemv_epi);
            Validator::new(flags, gemv_caps)
                .validate(&sm.module)
                .unwrap_or_else(|e| {
                    panic!("GEMV RoPE ({group:?}, {format:?}, {shape:?}, norm={norm}) failed: {e}")
                });
        }
    }

    /// The BT groups are deliberately absent: Q4 blocks run along the
    /// parameter's first dimension while the decoder indexes along K, so
    /// the shader this used to generate read the wrong block. Covered by
    /// `quantized_formats_refuse_transposed_b`.
    #[test]
    fn q4_matmul_shader_generates() {
        for group in [
            ShaderGroup::MatMul,
            ShaderGroup::MatMulAdd,
            ShaderGroup::MatMulAT,
            ShaderGroup::MatMulATAdd,
        ] {
            let sm = generate_module_weighted(group, WeightFormat::Q4, MatmulKnobs::default());
            assert!(
                sm.source.contains("dequant_q4"),
                "Q4 {group:?}: missing dequant_q4"
            );
            assert!(
                sm.source.contains("array<u32>"),
                "Q4 {group:?}: missing array<u32>"
            );
            if group == ShaderGroup::MatMul {
                assert!(
                    sm.source.contains("let unpacked = dequant_q4_pack8("),
                    "Q4 tiled MatMul must call pack8 from its B staging"
                );
            }
            eprintln!("Q4 {group:?} shader: {} chars", sm.source.len());
        }
    }

    /// Naga capabilities a GEMV group's generated module needs.
    fn gemv_caps(group: ShaderGroup) -> naga::valid::Capabilities {
        match GemvShape::initial(group).reduction {
            GemvReduction::Tree => naga::valid::Capabilities::empty(),
            GemvReduction::Subgroup => naga::valid::Capabilities::SUBGROUP,
        }
    }

    #[test]
    fn every_gemv_shape_composes_with_every_weight_format() {
        let legacy: GemvShape =
            serde_json::from_str(r#"{"threads":32,"reduction":"Tree"}"#).unwrap();
        assert_eq!(legacy.bt_rows, 1);
        assert_eq!(legacy.column_groups, 1);
        let formats = [
            (WeightFormat::F32, "matrix_b: array<vec4<f32>>"),
            (WeightFormat::F16, "array<vec2<u32>>"),
            (WeightFormat::Q4, "dequant_q4("),
            (WeightFormat::Q8, "dequant_q8("),
            (WeightFormat::Q40, "dequant_q40("),
            (WeightFormat::Q4K, "dequant_q4k("),
            (WeightFormat::Q6K, "dequant_q6k("),
            (WeightFormat::Q5K, "dequant_q5k("),
            (WeightFormat::Q3K, "dequant_q3k("),
        ];
        for (format, marker) in formats {
            for group in [
                ShaderGroup::MatMulGemv,
                ShaderGroup::MatMulGemvAdd,
                ShaderGroup::MatMulGemvBT,
                ShaderGroup::MatMulGemvBTAdd,
            ] {
                if format.is_quantized()
                    && matches!(
                        group,
                        ShaderGroup::MatMulGemvBT | ShaderGroup::MatMulGemvBTAdd
                    )
                {
                    continue;
                }
                for threads in [32, 64, 128, 256] {
                    for reduction in [GemvReduction::Tree, GemvReduction::Subgroup] {
                        for bt_rows in GemvShape::BT_ROWS {
                            let shape = GemvShape {
                                threads,
                                reduction,
                                bt_rows,
                                column_groups: 1,
                            }
                            .for_group(group);
                            if shape.bt_rows != bt_rows {
                                continue;
                            }
                            let module = generate_module_gemv(group, format, shape);
                            let caps = match reduction {
                                GemvReduction::Tree => naga::valid::Capabilities::empty(),
                                GemvReduction::Subgroup => naga::valid::Capabilities::SUBGROUP,
                            } | match format {
                                // Half weights and block scales decode into f32.
                                f if f == WeightFormat::F16 || f.is_quantized() => {
                                    naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                                }
                                _ => naga::valid::Capabilities::empty(),
                            };
                            let flags = naga::valid::ValidationFlags::all()
                                ^ naga::valid::ValidationFlags::BINDINGS;
                            naga::valid::Validator::new(flags, caps)
                                .validate(&module.module)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "{format:?} {group:?} {shape:?} failed validation: {e:#?}"
                                    )
                                });
                            let source = module.source;
                            assert!(
                                source.contains(marker),
                                "{format:?} {group:?} {shape:?} lost its B representation"
                            );
                            assert!(
                                source.contains(&format!("const LANES: u32 = {threads}u;")),
                                "{format:?} {group:?} {shape:?} kept the declared width"
                            );
                            let subgroup = reduction == GemvReduction::Subgroup;
                            assert_eq!(
                                source.contains("subgroupAdd"),
                                subgroup,
                                "{format:?} {group:?} {shape:?} reduction mismatch"
                            );
                            // The tree leaves two partials; the subgroup form produces a total.
                            assert_eq!(
                                source.contains("reduce_buf[lid.x] + reduce_buf[lid.x + 1u]"),
                                !subgroup,
                                "{format:?} {group:?} {shape:?} store expression mismatch"
                            );
                            // The fused add is applied after the reduction.
                            if group == ShaderGroup::MatMulGemvAdd {
                                assert!(
                                    source.contains("src[col4]"),
                                    "{format:?} {shape:?} dropped the fused addend"
                                );
                            }
                            if group == ShaderGroup::MatMulGemvBTAdd {
                                assert!(source.contains(if bt_rows == 1 {
                                    "src[col]"
                                } else {
                                    "src[col + 0u]"
                                }));
                            }
                        }
                    }
                }
            }
        }
    }

    /// Every legal column grouping validates for dense weights, with and
    /// without the folded RMSNorm, in one workgroup of up to 256 threads.
    #[test]
    fn grouped_gemv_columns_validate() {
        for format in [WeightFormat::F32, WeightFormat::F16] {
            let caps = if format == WeightFormat::F16 {
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
            } else {
                naga::valid::Capabilities::empty()
            };
            for column_groups in [2, 4, 8] {
                for threads in GemvShape::WIDTHS {
                    let shape = GemvShape {
                        threads,
                        reduction: GemvReduction::Tree,
                        bt_rows: 1,
                        column_groups,
                    };
                    if !shape.valid_columns() {
                        continue;
                    }
                    for (group, norm) in [
                        (ShaderGroup::MatMulGemv, false),
                        (ShaderGroup::MatMulGemvAdd, false),
                        (ShaderGroup::MatMulGemv, true),
                    ] {
                        let module = if norm {
                            generate_module_gemv_rmsnorm(group, shape, format)
                        } else {
                            generate_module_gemv(group, format, shape)
                        };
                        naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all()
                                ^ naga::valid::ValidationFlags::BINDINGS,
                            caps,
                        )
                        .validate(&module.module)
                        .unwrap_or_else(|e| panic!("{format:?} {group:?} {shape:?}: {e:#?}"));
                        assert_eq!(
                            module.module.entry_points[0].workgroup_size,
                            [threads * column_groups, 1, 1]
                        );
                    }
                }
            }
        }
    }

    /// Integer-dot templates share the shape slots and select hardware or scalar dot products.
    #[test]
    fn the_int_dot_gemv_takes_every_shape() {
        for group in [ShaderGroup::MatMulGemv, ShaderGroup::MatMulGemvAdd] {
            for format in [
                crate::compile::WeightFormat::Q40,
                crate::compile::WeightFormat::Q8,
            ] {
                let dot_call = match format {
                    crate::compile::WeightFormat::Q40 => "return dot4I8Packed(q4, q8)",
                    crate::compile::WeightFormat::Q8 => "return dot4I8Packed(a, b)",
                    _ => unreachable!(),
                };
                let helper_name = match format {
                    crate::compile::WeightFormat::Q40 => "fn dot_q4_q8_packed",
                    crate::compile::WeightFormat::Q8 => "fn dot_q8_q8_packed",
                    _ => unreachable!(),
                };
                for threads in [32, 64, 128, 256] {
                    for (reduction, column_groups) in [
                        (GemvReduction::Tree, 1),
                        (GemvReduction::Subgroup, 1),
                        (GemvReduction::Tree, 2),
                        (GemvReduction::Tree, 4),
                        (GemvReduction::Tree, 8),
                    ] {
                        let shape = GemvShape {
                            threads,
                            reduction,
                            bt_rows: 1,
                            column_groups,
                        };
                        if !shape.valid_columns()
                            || (column_groups > 1 && format != WeightFormat::Q8)
                        {
                            continue;
                        }
                        for packed_dot in [true, false] {
                            for norm in [false, true] {
                                let module = generate_module_gemv_int_dot_with_modifiers(
                                    group, format, shape, packed_dot, norm, None, None,
                                );
                                let caps = naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                                    | match reduction {
                                        GemvReduction::Tree => naga::valid::Capabilities::empty(),
                                        GemvReduction::Subgroup => {
                                            naga::valid::Capabilities::SUBGROUP
                                        }
                                    };
                                let flags = naga::valid::ValidationFlags::all()
                                    ^ naga::valid::ValidationFlags::BINDINGS;
                                naga::valid::Validator::new(flags, caps)
                                    .validate(&module.module)
                                    .unwrap_or_else(|e| panic!("{group:?} {shape:?}: {e:#?}"));
                                assert!(module.source.contains(helper_name));
                                assert_eq!(
                                    module.source.contains(dot_call),
                                    packed_dot,
                                    "{group:?} {format:?} {shape:?}: wrong packed-dot implementation"
                                );
                                assert_eq!(
                                    module.source.contains("src[col4]"),
                                    group == ShaderGroup::MatMulGemvAdd,
                                    "{group:?} {shape:?}: wrong residual handling"
                                );
                                assert!(
                                    module
                                        .source
                                        .contains(&format!("const LANES: u32 = {threads}u;")),
                                    "{group:?} {format:?} {shape:?}: wrong width"
                                );
                                assert!(module.source.contains(if column_groups > 1 {
                                    "tile += LANES;"
                                } else {
                                    "blk += LANES;"
                                }));
                                assert_eq!(
                                    module.source.contains("subgroupAdd"),
                                    reduction == GemvReduction::Subgroup,
                                    "{group:?} {shape:?}: reduction mismatch"
                                );
                                assert_eq!(
                                    module.source.contains("params.eps_bits"),
                                    norm,
                                    "{group:?} {format:?}: wrong norm prologue"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_gemv_rmsnorm_keeps_the_decoder() {
        for format in [
            WeightFormat::F32,
            WeightFormat::F16,
            WeightFormat::Q40,
            WeightFormat::Q4K,
            WeightFormat::Q8,
        ] {
            for group in [ShaderGroup::MatMulGemv, ShaderGroup::MatMulGemvBT] {
                if group == ShaderGroup::MatMulGemvBT && format.is_quantized() {
                    continue;
                }
                let sm = generate_module_gemv_rmsnorm(
                    group,
                    GemvShape {
                        threads: 64,
                        reduction: GemvReduction::Subgroup,
                        bt_rows: 4,
                        column_groups: 1,
                    },
                    format,
                );
                let flags =
                    naga::valid::ValidationFlags::all() ^ naga::valid::ValidationFlags::BINDINGS;
                naga::valid::Validator::new(flags, naga::valid::Capabilities::all())
                    .validate(&sm.module)
                    .unwrap();
                assert!(
                    sm.source.contains("inv_rms"),
                    "{format:?} fused GEMV lost the RmsNorm prologue"
                );
                assert!(
                    sm.source.contains("norm_w"),
                    "{format:?} fused GEMV lost the norm-weight binding"
                );
                match format {
                    WeightFormat::F32 => assert!(sm.source.contains("matrix_b: array<vec4<f32>>")),
                    WeightFormat::Q40 => assert!(sm.source.contains("dequant_q40(")),
                    WeightFormat::Q4K => assert!(sm.source.contains("dequant_q4k(")),
                    WeightFormat::Q8 => assert!(sm.source.contains("dequant_q8(")),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn subgroup_reduction_replaces_the_barrier_chain() {
        let barriers = |shape| {
            generate_module_gemv(ShaderGroup::MatMulGemv, WeightFormat::F32, shape)
                .source
                .matches("workgroupBarrier()")
                .count()
        };
        for threads in [32, 64, 128, 256] {
            let tree = barriers(GemvShape {
                threads,
                reduction: GemvReduction::Tree,
                bt_rows: 1,
                column_groups: 1,
            });
            let subgroup = barriers(GemvShape {
                threads,
                reduction: GemvReduction::Subgroup,
                bt_rows: 1,
                column_groups: 1,
            });
            // The only barrier gathers partials when there is more than
            // one subgroup; a single subgroup keeps its sum in registers.
            assert_eq!(
                subgroup, 1,
                "the subgroup reduction needs one conditional barrier at {threads} threads"
            );
            assert_eq!(
                tree,
                threads.ilog2() as usize,
                "the tree needs one barrier per halving level at {threads} threads"
            );
        }
    }

    #[test]
    fn reduced_storage_gemv_variants_decode_weights() {
        for (format, marker) in [
            (WeightFormat::F16, "array<vec2<u32>>"),
            (WeightFormat::Q4, "dequant_q4("),
            (WeightFormat::Q8, "dequant_q8("),
            (WeightFormat::Q40, "dequant_q40("),
            (WeightFormat::Q4K, "dequant_q4k("),
            (WeightFormat::Q6K, "dequant_q6k("),
            (WeightFormat::Q5K, "dequant_q5k("),
            (WeightFormat::Q3K, "dequant_q3k("),
        ] {
            for group in [ShaderGroup::MatMulGemv, ShaderGroup::MatMulGemvAdd] {
                let source = generate_module_weighted(group, format, MatmulKnobs::default()).source;
                assert!(
                    source.contains(marker) && !source.contains("matrix_b: array<vec4<f32>>"),
                    "{format:?} {group:?} did not retain its B representation"
                );
            }
        }
    }

    #[test]
    fn q4_matmul_with_sigmoid_epilogue_keeps_packed_b() {
        use crate::compile::MatMulEpilogue;
        use crate::schedule::{PointwiseDAG, Pw};

        let epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0), Pw::Sigmoid(0)],
                output: 1,
            },
            inputs: vec![],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let sm = generate_matmul_with_epilogue(
            ShaderGroup::MatMul,
            Some(&epi),
            MatMulOptions {
                format: WeightFormat::Q4,
                ..Default::default()
            },
        );
        assert!(
            sm.source.contains("dequant_q4"),
            "Q4+sigmoid must keep the packed B path"
        );
        assert!(
            sm.source.contains("array<u32>"),
            "Q4+sigmoid must declare matrix_b as array<u32>"
        );
        assert!(
            !sm.source.contains("matrix_b: array<f32>"),
            "Q4+sigmoid must not fall back to f32 B"
        );
        assert!(
            sm.source.contains("exp(-"),
            "Q4+sigmoid must emit a store-side sigmoid"
        );
    }

    #[test]
    #[should_panic(expected = "does not support block-quantized")]
    fn quantized_bt_epilogue_is_refused() {
        let _ = generate_matmul_with_epilogue(
            ShaderGroup::MatMulBTAdd,
            None,
            MatMulOptions {
                format: WeightFormat::Q4K,
                ..Default::default()
            },
        );
    }

    /// Q4_K is read out of a GGUF file unmodified, so the shader must
    /// declare B as words and decode superblocks rather than load floats.
    #[test]
    fn q6k_shaders_read_packed_superblocks() {
        for group in [
            ShaderGroup::MatMul,
            ShaderGroup::MatMulAdd,
            ShaderGroup::MatMulAT,
        ] {
            let sm = generate_module_weighted(group, WeightFormat::Q6K, MatmulKnobs::default());
            assert!(
                sm.source.contains("dequant_q6k"),
                "Q6_K {group:?}: missing the superblock decoder"
            );
            assert!(
                sm.source.contains("array<u32>") && !sm.source.contains("matrix_b: array<f32>"),
                "Q6_K {group:?}: B must be words, not floats"
            );
            // 210-byte superblocks, read byte-addressed.
            assert!(
                sm.source.contains("210u"),
                "Q6_K {group:?}: missing the 210-byte superblock stride"
            );
            assert!(
                sm.source.contains("select(0, 256, raw >= 128u)"),
                "Q6_K {group:?}: sub-block scales are signed and must sign-extend"
            );
        }
        let tiled = generate_module_weighted(
            ShaderGroup::MatMul,
            WeightFormat::Q6K,
            MatmulKnobs::default(),
        );
        assert!(
            tiled.source.contains("let unpacked = dequant_q6k_pack8("),
            "Q6_K tiled MatMul must call batched staging"
        );
    }

    #[test]
    fn q4k_shaders_read_packed_superblocks() {
        for group in [
            ShaderGroup::MatMul,
            ShaderGroup::MatMulAdd,
            ShaderGroup::MatMulAT,
        ] {
            let sm = generate_module_weighted(group, WeightFormat::Q4K, MatmulKnobs::default());
            assert!(
                sm.source.contains("dequant_q4k"),
                "Q4_K {group:?}: missing the superblock decoder"
            );
            assert!(
                sm.source.contains("array<u32>") && !sm.source.contains("matrix_b: array<f32>"),
                "Q4_K {group:?}: B must be words, not floats"
            );
            // 36 u32s per superblock is the layout the decoder assumes.
            assert!(
                sm.source.contains("36u"),
                "Q4_K {group:?}: missing the 144-byte superblock stride"
            );
        }
        // The large tile stages eight elements per thread through one scale
        // unpack; losing that silently falls back to eight scalar decodes.
        let tiled = generate_module_weighted(
            ShaderGroup::MatMul,
            WeightFormat::Q4K,
            MatmulKnobs::default(),
        );
        assert!(
            tiled.source.contains("let unpacked = dequant_q4k_pack8("),
            "Q4_K tiled MatMul must call batched staging"
        );
    }

    #[test]
    fn block_formats_refuse_groups_without_a_variant() {
        for format in [
            WeightFormat::Q4,
            WeightFormat::Q8,
            WeightFormat::Q40,
            WeightFormat::Q4K,
            WeightFormat::Q6K,
            WeightFormat::Q5K,
            WeightFormat::Q3K,
        ] {
            assert!(
                std::panic::catch_unwind(|| {
                    generate_module_weighted(
                        ShaderGroup::MatMulGemvBT,
                        format,
                        MatmulKnobs::default(),
                    )
                })
                .is_err(),
                "{format:?} GEMV-BT fell through to an f32 shader"
            );
        }
    }

    /// Packing runs along the parameter's first dimension; every packed
    /// decoder indexes along K. Those are the same axis for a forward
    /// `[K, N]` weight and different axes for a transposed `[N, K]` one, so
    /// no block format has a correct reading on the BT groups — Q4 and Q8
    /// included, whose arms here were dead and wrong rather than unused.
    /// Q5_K and Q3_K read GGUF bytes directly, so the shader must declare
    /// B as words and carry each format's own superblock stride.
    ///
    /// The batched-staging check looks for the *call*, not the helper name:
    /// the decoder block always declares `fn dequant_*_pack8`, so a
    /// `contains` on the name alone stays true even when the staging
    /// selector has dropped the format back to the scalar path.
    #[test]
    fn new_k_quant_shaders_read_packed_superblocks() {
        for (mode, decoder, stride) in [
            (WeightFormat::Q5K, "dequant_q5k", "44u"),
            (WeightFormat::Q3K, "dequant_q3k", "110u"),
        ] {
            for group in [
                ShaderGroup::MatMul,
                ShaderGroup::MatMulAdd,
                ShaderGroup::MatMulAT,
            ] {
                let sm = generate_module_weighted(group, mode, MatmulKnobs::default());
                assert!(
                    sm.source.contains(decoder),
                    "{mode:?} {group:?}: missing the superblock decoder"
                );
                assert!(
                    sm.source.contains("array<u32>") && !sm.source.contains("matrix_b: array<f32>"),
                    "{mode:?} {group:?}: B must be words, not floats"
                );
                assert!(
                    sm.source.contains(stride),
                    "{mode:?} {group:?}: missing the superblock stride"
                );
            }
            let tiled = generate_module_weighted(ShaderGroup::MatMul, mode, MatmulKnobs::default());
            assert!(
                tiled
                    .source
                    .contains(&format!("let unpacked = {decoder}_pack8(")),
                "{mode:?} tiled MatMul must call batched staging"
            );
        }
        // Q3_K's high bit is inverted: a clear hmask bit subtracts 4.
        let q3 = generate_module_weighted(
            ShaderGroup::MatMul,
            WeightFormat::Q3K,
            MatmulKnobs::default(),
        );
        assert!(
            q3.source.contains("select(4, 0, hbit == 1u)"),
            "Q3_K must subtract 4 when the hmask bit is clear"
        );
    }

    #[test]
    fn quantized_formats_refuse_transposed_b() {
        for group in [ShaderGroup::MatMulBT, ShaderGroup::MatMulBTAdd] {
            for mode in [
                WeightFormat::Q4,
                WeightFormat::Q8,
                WeightFormat::Q4K,
                WeightFormat::Q6K,
                WeightFormat::Q5K,
                WeightFormat::Q3K,
            ] {
                let caught = std::panic::catch_unwind(|| {
                    let _ = generate_module_weighted(group, mode, MatmulKnobs::default());
                });
                assert!(
                    caught.is_err(),
                    "{mode:?} on {group:?} must be refused, not decoded along the wrong axis"
                );
            }
        }
        // f16 is an elementwise cast at the same index, so it still works.
        assert!(
            generate_module_weighted(
                ShaderGroup::MatMulBT,
                WeightFormat::F16,
                MatmulKnobs::default()
            )
            .source
            .contains("unpack2x16float")
        );
        // The forward groups are unaffected.
        assert!(
            generate_module_weighted(
                ShaderGroup::MatMul,
                WeightFormat::Q4K,
                MatmulKnobs::default()
            )
            .source
            .contains("dequant_q4k")
        );
    }

    /// The epilogue skeleton has to be specialized for the tile the
    /// dispatch was sized for, staging maps included: a 64-wide map over
    /// a 32-wide tile reads the wrong elements into shared memory.
    #[test]
    fn small_tile_epilogue_uses_small_tile_geometry() {
        for group in [
            ShaderGroup::MatMul,
            ShaderGroup::MatMulAdd,
            ShaderGroup::MatMulAT,
            ShaderGroup::MatMulBT,
        ] {
            let relu = crate::compile::MatMulEpilogue {
                dag: crate::schedule::PointwiseDAG {
                    n_inputs: 1,
                    ops: vec![
                        crate::schedule::Pw::LoadInput(0),
                        crate::schedule::Pw::Relu(0),
                    ],
                    output: 1,
                },
                inputs: Vec::new(),
                neighbour: None,
                scatter: None,
                paired: None,
            };
            let small = generate_matmul_with_epilogue(
                group,
                Some(&relu),
                MatMulOptions {
                    tile: MatMulTile::Small,
                    ..Default::default()
                },
            );
            let large = generate_matmul_with_epilogue(group, Some(&relu), MatMulOptions::default());
            assert_ne!(
                small.source, large.source,
                "{group:?}: small and large epilogue shaders must differ"
            );
            let k_stage = crate::codegen::MatMulOptions::default().knobs.k_stage;
            assert!(
                small
                    .source
                    .contains(&format!("array<f32, {}>", 32 * (k_stage + 1)))
                    && small
                        .source
                        .contains(&format!("array<f32, {}>", k_stage * 33)),
                "{group:?}: small epilogue must stage 32-wide tiles at the requested K depth"
            );
            assert!(
                !small.source.contains("flat / 64u") && !small.source.contains("flat % 64u"),
                "{group:?}: small epilogue must not use 64-wide staging maps"
            );
        }
    }

    #[test]
    fn register_matmul_and_conv_epilogues_validate() {
        use crate::compile::{BufferRef, IndexMap, MatMulEpilogue, SlotInput};
        use crate::schedule::{PointwiseDAG, Pw};

        let epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 3,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Add(0, 1),
                    Pw::LoadInput(2),
                    Pw::Add(2, 3),
                    Pw::Relu(4),
                ],
                output: 5,
            },
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_element(),
                },
            ],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let tile = crate::kernels::matmul::RegisterTile {
            rows: 4,
            threads: 64,
        };
        for bindings in [ProductBindings::Matmul, ProductBindings::Conv] {
            let mut m = generate_register_matmul(
                [64, 64, 64],
                tile,
                crate::kernels::matmul::Layout::Plain,
                bindings,
                None,
                Some(&epi),
            );
            validate_shader_for_test(&mut m.module, naga::valid::Capabilities::empty(), (1, 5))
                .unwrap_or_else(|e| panic!("register matmul {bindings:?}: {e}"));
        }
        for layout in [
            crate::kernels::matmul::Layout::TransposedA,
            crate::kernels::matmul::Layout::TransposedB,
        ] {
            let mut plain_m = generate_register_matmul(
                [64, 64, 64],
                tile,
                layout,
                ProductBindings::Matmul,
                None,
                None,
            );
            validate_shader_for_test(
                &mut plain_m.module,
                naga::valid::Capabilities::empty(),
                (1, 5),
            )
            .unwrap_or_else(|e| panic!("register matmul {layout:?} plain: {e}"));
            let mut epi_m = generate_register_matmul(
                [64, 64, 64],
                tile,
                layout,
                ProductBindings::Matmul,
                None,
                Some(&epi),
            );
            validate_shader_for_test(
                &mut epi_m.module,
                naga::valid::Capabilities::empty(),
                (1, 5),
            )
            .unwrap_or_else(|e| panic!("register matmul {layout:?} epilogue: {e}"));
        }
        let params = [1, 32, 16, 16, 64, 3, 3, 1, 1, 16, 16, 1];
        let block = crate::kernels::conv::RegisterBlock {
            channels: 8,
            pixels: 2,
            threads: 64,
        };
        let mut m = generate_register_conv(&params, block, Some(&epi));
        validate_shader_for_test(&mut m.module, naga::valid::Capabilities::empty(), (1, 5))
            .expect("register conv epilogue");
    }

    #[test]
    fn input_gather_and_dag_prologues_validate_across_matmul_generators() {
        use crate::compile::{
            BufferRef, IndexMap, LoadGather, MatMulEpilogue, MatMulPrologue, SlotInput,
        };
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let coop_caps = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SHADER_FLOAT16
            | Capabilities::SUBGROUP;

        // LayerNorm/GELU-style DAG prologue using PerRow + PerKCol + PerElement + Erf.
        let dag_pro_with_embed = MatMulPrologue {
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_k_col(),
                },
                SlotInput {
                    buf: BufferRef(12),
                    map: IndexMap::per_element(),
                },
            ],
            dag: Some(PointwiseDAG {
                n_inputs: 4,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::LoadInput(2),
                    Pw::LoadInput(3),
                    Pw::Mul(0, 1),
                    Pw::Add(4, 2),
                    Pw::Erf(5),
                    Pw::Add(6, 3),
                ],
                output: 7,
            }),
            gather: Some(LoadGather::new(IndexMap::embedding(BufferRef(13), 128))),
        };

        let permute_pro = MatMulPrologue {
            inputs: Vec::new(),
            dag: None,
            gather: Some(LoadGather::new(IndexMap::permute(
                &[1, 4, 8, 16],
                &[0, 128, 1, 8],
            ))),
        };

        // Epilogue also uses Erf + PerCol + Transpose2D so we verify ERF_WGSL
        // is emitted once when both prologue and epilogue use Erf.
        let erf_epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Add(0, 1),
                    Pw::Erf(2),
                ],
                output: 3,
            },
            inputs: vec![SlotInput {
                buf: BufferRef(20),
                map: IndexMap::per_col(),
            }],
            neighbour: None,
            scatter: Some(IndexMap::transpose_2d()),
            paired: None,
        };

        let coop_16 = CoopConfig::square(16, true);
        let coop_8_f32 = CoopConfig::square(8, false);

        for (label, pro) in [
            ("embed+dag", &dag_pro_with_embed),
            ("permute", &permute_pro),
        ] {
            for group in [
                ShaderGroup::MatMul,
                ShaderGroup::MatMulAdd,
                ShaderGroup::MatMulBT,
                ShaderGroup::MatMulBTAdd,
            ] {
                let scalar = generate_matmul_with_modifiers(
                    group,
                    Some(pro),
                    Some(&erf_epi),
                    MatMulOptions::default(),
                );
                Validator::new(flags, Capabilities::empty())
                    .validate(&scalar.module)
                    .unwrap_or_else(|e| {
                        panic!(
                            "scalar {group:?} ({label}) failed: {e:?}\n{}",
                            scalar.source
                        )
                    });

                let (add, variant) = coop_shape(group).unwrap();
                for (cfg_name, cfg) in [("coop16-f16", &coop_16), ("coop8-f32", &coop_8_f32)] {
                    let coop = gen_matmul_coop_with_modifiers(
                        add,
                        variant,
                        cfg,
                        Some(pro),
                        Some(&erf_epi),
                        WeightFormat::F32,
                        workgroup::SUBGROUP_WIDTH,
                    );
                    Validator::new(flags, coop_caps)
                        .validate(&coop.module)
                        .unwrap_or_else(|e| {
                            panic!(
                                "{cfg_name} {group:?} ({label}) failed: {e:?}\n{}",
                                coop.source
                            )
                        });
                }
            }
        }

        // Non-gather prologue + epilogue also validates on MatMulAT across all 3 generators.
        let rms_pro = MatMulPrologue {
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_k_col(),
                },
            ],
            dag: None,
            gather: None,
        };
        let scalar_at = generate_matmul_with_modifiers(
            ShaderGroup::MatMulAT,
            Some(&rms_pro),
            Some(&erf_epi),
            MatMulOptions::default(),
        );
        Validator::new(flags, Capabilities::empty())
            .validate(&scalar_at.module)
            .expect("scalar MatMulAT prologue+epilogue should validate");
        for cfg in [&coop_16, &coop_8_f32] {
            let coop_at = gen_matmul_coop_with_modifiers(
                false,
                MatMulCoopVariant::AT,
                cfg,
                Some(&rms_pro),
                Some(&erf_epi),
                WeightFormat::F32,
                workgroup::SUBGROUP_WIDTH,
            );
            Validator::new(flags, coop_caps)
                .validate(&coop_at.module)
                .expect("coop MatMulAT prologue+epilogue should validate");
        }
    }

    #[test]
    fn rectangular_coop_and_split_k_prologues_validate() {
        use crate::compile::{
            BufferRef, IndexMap, LoadGather, MatMulEpilogue, MatMulPrologue, SlotInput,
        };
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::Capabilities;

        let coop_caps = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SHADER_FLOAT16
            | Capabilities::SUBGROUP;
        let rect = CoopConfig::from_shape([8, 16, 16], true);
        assert_eq!(rect.native_shape(), [8, 16, 16]);
        assert_eq!(rect.output_tile(), 32);
        assert_eq!(rect.matmul_output_tile(), 32);

        // 1. Plain, F16-weight, horizontal, and modified matmuls on rectangular 8×16×16.
        let swiglu_pro = MatMulPrologue {
            inputs: vec![],
            dag: Some(PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::Silu(0),
                    Pw::LoadInput(1),
                    Pw::Mul(1, 2),
                ],
                output: 3,
            }),
            gather: Some(LoadGather::paired(256, 128)),
        };
        let bias_epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
                output: 2,
            },
            inputs: vec![SlotInput {
                buf: BufferRef(9),
                map: IndexMap::per_col(),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        for group in [
            ShaderGroup::MatMul,
            ShaderGroup::MatMulBT,
            ShaderGroup::MatMulAdd,
        ] {
            for format in [WeightFormat::F32, WeightFormat::F16] {
                let mut m = generate_module_coop_weighted(group, &rect, format, 32);
                validate_shader_for_test(&mut m.module, coop_caps, (1, 6))
                    .unwrap_or_else(|e| panic!("rect {group:?} {format:?}: {e}"));
            }
        }
        let mut horiz = generate_horizontal_matmul(ShaderGroup::MatMul, 2, Some(&rect), 32);
        validate_shader_for_test(&mut horiz.module, coop_caps, (1, 6))
            .expect("rect horizontal matmul");
        let mut modded = gen_matmul_coop_with_modifiers(
            false,
            MatMulCoopVariant::Normal,
            &rect,
            Some(&swiglu_pro),
            Some(&bias_epi),
            WeightFormat::F32,
            32,
        );
        validate_shader_for_test(&mut modded.module, coop_caps, (1, 6))
            .expect("rect modified matmul");

        // 2. Forward and GradInput Conv2d coop on rectangular 8×16×16 (including epilogue).
        for direction in [Conv2dCoopDirection::Forward, Conv2dCoopDirection::GradInput] {
            let mut m = generate_conv2d_coop_module(3, 3, 1, direction, &rect, 32, Some(&bias_epi));
            validate_shader_for_test(&mut m.module, coop_caps, (1, 6))
                .unwrap_or_else(|e| panic!("rect conv2d {direction:?}: {e}"));
        }

        // 3. Scalar split-K matmul with PairedSlice SwiGLU and RmsNorm prologues.
        let rms_pro = MatMulPrologue {
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_k_col(),
                },
            ],
            dag: None,
            gather: None,
        };
        let shape = ScalarMatmulShape {
            tile_size: 32,
            tile_n: 0,
            k_stage: 16,
            interleave_columns: false,
            unroll_k: false,
            vector_fragments: false,
        };
        for (name, pro) in [("swiglu", &swiglu_pro), ("rmsnorm", &rms_pro)] {
            for format in [WeightFormat::F32, WeightFormat::F16] {
                let mut m = generate_split_matmul(
                    ShaderGroup::MatMul,
                    shape,
                    4,
                    format,
                    Some(pro),
                    MatmulKnobs::default(),
                );
                let caps = if format == WeightFormat::F16 {
                    Capabilities::SHADER_FLOAT16 | Capabilities::SHADER_FLOAT16_IN_FLOAT32
                } else {
                    Capabilities::empty()
                };
                validate_shader_for_test(&mut m.module, caps, (1, 5))
                    .unwrap_or_else(|e| panic!("split-K {name} {format:?}: {e}"));
            }
        }
    }

    #[test]
    fn register_matmul_prologue_and_sum_rows_epilogue_validate() {
        use crate::compile::{
            BufferRef, IndexMap, LoadGather, MatMulEpilogue, MatMulPrologue, SlotInput,
        };
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::Capabilities;

        let tile = crate::kernels::matmul::RegisterTile {
            rows: 4,
            threads: 64,
        };
        // 1. RegisterMatmul with Embedding + PerRow/PerKCol/Erf prologue AND Bias + Erf + Transpose2D epilogue.
        let embed_erf_pro = MatMulPrologue {
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_k_col(),
                },
            ],
            dag: Some(PointwiseDAG {
                n_inputs: 3,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::LoadInput(2),
                    Pw::Mul(0, 1),
                    Pw::Erf(3),
                    Pw::Add(4, 2),
                ],
                output: 5,
            }),
            gather: Some(LoadGather::new(IndexMap::embedding(BufferRef(12), 128))),
        };
        let swiglu_pro = MatMulPrologue {
            inputs: vec![],
            dag: Some(PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::Silu(0),
                    Pw::LoadInput(1),
                    Pw::Mul(1, 2),
                ],
                output: 3,
            }),
            gather: Some(LoadGather::paired(128, 64)),
        };
        let scatter_epi = MatMulEpilogue {
            dag: PointwiseDAG {
                n_inputs: 3,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Add(0, 1),
                    Pw::Erf(2),
                    Pw::LoadInput(2),
                    Pw::Add(3, 4),
                ],
                output: 5,
            },
            inputs: vec![
                SlotInput {
                    buf: BufferRef(20),
                    map: IndexMap::per_col(),
                },
                SlotInput {
                    buf: BufferRef(21),
                    map: IndexMap::per_scattered_element(),
                },
            ],
            neighbour: None,
            scatter: Some(IndexMap::transpose_2d()),
            paired: None,
        };
        for layout in [
            crate::kernels::matmul::Layout::Plain,
            crate::kernels::matmul::Layout::TransposedB,
        ] {
            for (label, pro) in [("embed+erf", &embed_erf_pro), ("swiglu", &swiglu_pro)] {
                let mut m = generate_register_matmul(
                    [64, 64, 64],
                    tile,
                    layout,
                    ProductBindings::Matmul,
                    Some(pro),
                    Some(&scatter_epi),
                );
                validate_shader_for_test(&mut m.module, Capabilities::empty(), (1, 5))
                    .unwrap_or_else(|e| {
                        panic!("register matmul {layout:?} {label} prologue+epilogue: {e}")
                    });
            }
        }
        let mut at_scatter = generate_register_matmul(
            [64, 64, 64],
            tile,
            crate::kernels::matmul::Layout::TransposedA,
            ProductBindings::Matmul,
            None,
            Some(&scatter_epi),
        );
        validate_shader_for_test(&mut at_scatter.module, Capabilities::empty(), (1, 5))
            .expect("register matmul TransposedA scatter epilogue");

        // 2. Split-K SumRows with multi-input DAG + None, Transpose2D, Permute, and CacheWriteRow scatters.
        for (label, scatter) in [
            ("plain", None),
            ("transpose2d", Some(IndexMap::transpose_2d())),
            (
                "permute",
                Some(IndexMap::permute(&[16, 4, 64], &[64, 1024, 1])),
            ),
            (
                "cache_write_row",
                Some(IndexMap::cache_write_row(BufferRef(22), 256)),
            ),
        ] {
            let epi = MatMulEpilogue {
                scatter,
                ..scatter_epi.clone()
            };
            let mut m = generate_sum_rows_with_epilogue(&epi);
            validate_shader_for_test(&mut m.module, Capabilities::empty(), (1, 5))
                .unwrap_or_else(|e| panic!("SumRows epilogue ({label}): {e}"));
        }
    }

    #[test]
    fn sum_rows_neighbour_epilogues_validate() {
        use crate::compile::{
            BufferRef, IndexMap, NeighbourStage, RoPEPosition, SlotInput, StoreSlot,
        };
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::Capabilities;

        let rope = |position, inverse| NeighbourStage::RoPE {
            head_dim: 64,
            theta_bits: 10000.0f32.to_bits(),
            position,
            inverse,
        };
        let identity = PointwiseDAG {
            n_inputs: 1,
            ops: vec![Pw::LoadInput(0)],
            output: 0,
        };
        let bias = PointwiseDAG {
            n_inputs: 2,
            ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
            output: 2,
        };
        let bias_input = SlotInput {
            buf: BufferRef(10),
            map: IndexMap::per_col(),
        };
        let cases = [
            (
                "static",
                StoreSlot {
                    dag: identity.clone(),
                    inputs: vec![],
                    neighbour: Some(rope(RoPEPosition::Static { pos_offset: 3 }, false)),
                    scatter: None,
                    paired: None,
                },
            ),
            (
                "bias, dynamic offset, inverse",
                StoreSlot {
                    dag: bias.clone(),
                    inputs: vec![bias_input.clone()],
                    neighbour: Some(rope(
                        RoPEPosition::DynamicOffset {
                            pos_buf: BufferRef(11),
                            pos_offset: 0,
                        },
                        true,
                    )),
                    scatter: None,
                    paired: None,
                },
            ),
            (
                "bias, per-row positions, cache write",
                StoreSlot {
                    dag: bias,
                    inputs: vec![bias_input],
                    neighbour: Some(rope(
                        RoPEPosition::PerRow {
                            pos_buf: BufferRef(11),
                        },
                        false,
                    )),
                    scatter: Some(IndexMap::cache_write_row(BufferRef(12), 256)),
                    paired: None,
                },
            ),
        ];
        for (label, epilogue) in cases {
            let mut m = generate_sum_rows_with_epilogue(&epilogue);
            validate_shader_for_test(&mut m.module, Capabilities::empty(), (1, 5))
                .unwrap_or_else(|e| panic!("SumRows neighbour epilogue ({label}): {e}"));
        }
    }

    #[test]
    fn horizontal_matmul_with_prologue_and_per_slice_epilogues_validate() {
        use crate::compile::{BufferRef, IndexMap, LoadSlot, SlotInput, StoreSlot};
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let bias_relu = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Add(0, 1),
                    Pw::Relu(2),
                ],
                output: 3,
            },
            inputs: vec![SlotInput {
                buf: BufferRef(10),
                map: IndexMap::per_col(),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let unary_scatter = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0), Pw::Relu(0)],
                output: 1,
            },
            inputs: Vec::new(),
            neighbour: None,
            scatter: Some(IndexMap::transpose_2d()),
            paired: None,
        };
        let rmsnorm_pro = LoadSlot {
            inputs: vec![
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::per_row(),
                },
                SlotInput {
                    buf: BufferRef(12),
                    map: IndexMap::per_k_col(),
                },
            ],
            dag: None,
            gather: None,
        };

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let coop16 = CoopConfig::square(16, true);
        let coop8 = CoopConfig::square(8, false);
        let coop_caps = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SUBGROUP
            | Capabilities::SHADER_FLOAT16;

        for (label, coop, small_tile, caps) in [
            ("scalar64", None, false, Capabilities::empty()),
            ("scalar32", None, true, Capabilities::empty()),
            ("coop16_f16", Some(&coop16), false, coop_caps),
            ("coop8_f32", Some(&coop8), false, coop_caps),
        ] {
            // 2-way with per-slice Bias+ReLU epilogue.
            let m_epi = generate_horizontal_matmul_with_modifiers(
                ShaderGroup::MatMul,
                2,
                coop,
                small_tile,
                None,
                Some(&bias_relu),
                2,
                workgroup::SUBGROUP_WIDTH,
            );
            assert!(
                m_epi.source.contains("epi_buf_0_s0") && m_epi.source.contains("epi_buf_0_s1"),
                "{label}: expected per-slice epilogue buffer declarations"
            );
            Validator::new(flags, caps)
                .validate(&m_epi.module)
                .unwrap_or_else(|e| panic!("{label} horiz2 bias+relu: {e}"));

            // 2-way mixed: slice 0 Bias+ReLU, slice 1 bare.
            let m_mixed = generate_horizontal_matmul_with_modifiers(
                ShaderGroup::MatMul,
                2,
                coop,
                small_tile,
                None,
                Some(&bias_relu),
                1,
                workgroup::SUBGROUP_WIDTH,
            );
            assert!(
                m_mixed.source.contains("epi_buf_0_s0") && !m_mixed.source.contains("epi_buf_0_s1"),
                "{label}: expected only slice 0 epilogue buffer declaration in mixed batch"
            );
            Validator::new(flags, caps)
                .validate(&m_mixed.module)
                .unwrap_or_else(|e| panic!("{label} horiz2 mixed bias+bare: {e}"));

            // 2-way with shared RmsNorm prologue.
            let m_pro = generate_horizontal_matmul_with_modifiers(
                ShaderGroup::MatMul,
                2,
                coop,
                small_tile,
                Some(&rmsnorm_pro),
                None,
                0,
                workgroup::SUBGROUP_WIDTH,
            );
            Validator::new(flags, caps)
                .validate(&m_pro.module)
                .unwrap_or_else(|e| panic!("{label} horiz2 rmsnorm prologue: {e}"));

            // 3-way with unary ReLU + Transpose2D scatter.
            let m_scat = generate_horizontal_matmul_with_modifiers(
                ShaderGroup::MatMul,
                3,
                coop,
                small_tile,
                None,
                Some(&unary_scatter),
                3,
                workgroup::SUBGROUP_WIDTH,
            );
            Validator::new(flags, caps)
                .validate(&m_scat.module)
                .unwrap_or_else(|e| panic!("{label} horiz3 relu+transpose: {e}"));

            // Mixed RoPE + bare horizontal batches (GQA 2-way K+V and MHA 3-way Q+K+V).
            if !small_tile {
                let head_dim = if label == "coop8_f32" { 32 } else { 64 };
                let rope_epi = StoreSlot {
                    dag: PointwiseDAG {
                        n_inputs: 1,
                        ops: vec![Pw::LoadInput(0)],
                        output: 0,
                    },
                    inputs: vec![],
                    neighbour: Some(crate::compile::NeighbourStage::RoPE {
                        head_dim,
                        theta_bits: 10000.0f32.to_bits(),
                        position: crate::compile::RoPEPosition::Static { pos_offset: 0 },
                        inverse: false,
                    }),
                    scatter: None,
                    paired: None,
                };
                for (count, epi_slices) in [(2, 1), (3, 2)] {
                    let m_rope = generate_horizontal_matmul_with_modifiers(
                        ShaderGroup::MatMul,
                        count,
                        coop,
                        false,
                        None,
                        Some(&rope_epi),
                        epi_slices,
                        workgroup::SUBGROUP_WIDTH,
                    );
                    Validator::new(flags, caps)
                        .validate(&m_rope.module)
                        .unwrap_or_else(|e| {
                            panic!("{label} horiz{count} mixed rope({epi_slices}): {e}")
                        });
                }
            }
        }
    }

    #[test]
    fn register_conv_and_matmul_hoist_invariant_epilogue_loads() {
        use crate::compile::{BufferRef, Coord, IndexMap, SlotInput, StoreSlot};
        use crate::kernels::conv::RegisterBlock;
        use crate::kernels::matmul::{Layout, RegisterTile};
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let caps = Capabilities::empty();

        // Bias (Row) + Residual (Flat) + ReLU epilogue for register conv.
        let conv_epi = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 3,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::Add(0, 1),
                    Pw::LoadInput(2),
                    Pw::Add(2, 3),
                    Pw::Const(0.0f32.to_bits()),
                    Pw::Max(4, 5),
                ],
                output: 6,
            },
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::axis(Coord::Row),
                },
                SlotInput {
                    buf: BufferRef(11),
                    map: IndexMap::axis(Coord::Flat),
                },
            ],
            neighbour: None,
            scatter: None,
            paired: None,
        };

        for (block, co, oh, ow, expected_bias_loads) in [
            (
                RegisterBlock {
                    channels: 16,
                    pixels: 4,
                    threads: 32,
                },
                128,
                28,
                28,
                16,
            ),
            (
                RegisterBlock {
                    channels: 8,
                    pixels: 8,
                    threads: 32,
                },
                128,
                28,
                28,
                8,
            ),
            (
                RegisterBlock {
                    channels: 8,
                    pixels: 4,
                    threads: 32,
                },
                35,
                7,
                7,
                8,
            ),
        ] {
            let params = [4, 64, oh, ow, co, 1, 1, 1, 0, oh, ow, 0];
            let m = generate_register_conv(&params, block, Some(&conv_epi));
            let bias_loads = m.source.matches("epi_buf_0[").count();
            assert_eq!(
                bias_loads, expected_bias_loads,
                "block={block:?} co={co} {oh}x{ow}: expected {expected_bias_loads} hoisted bias loads, got {bias_loads}"
            );
            assert_eq!(
                m.source.matches("epi_buf_1[").count(),
                1,
                "per-element residual should remain inside apply_epilogue"
            );
            Validator::new(flags, caps)
                .validate(&m.module)
                .unwrap_or_else(|e| panic!("register conv hoisted epilogue {block:?}: {e}"));
        }

        // Register matmul (rows=8) with per-column bias: 4 loads instead of 32.
        let mm_bias = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 2,
                ops: vec![Pw::LoadInput(0), Pw::LoadInput(1), Pw::Add(0, 1)],
                output: 2,
            },
            inputs: vec![SlotInput {
                buf: BufferRef(10),
                map: IndexMap::axis(Coord::Col),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let tile = RegisterTile {
            rows: 8,
            threads: 64,
        };
        let mm = generate_register_matmul(
            [64, 64, 64],
            tile,
            Layout::Plain,
            ProductBindings::Matmul,
            None,
            Some(&mm_bias),
        );
        assert_eq!(
            mm.source.matches("epi_buf_0[").count(),
            4,
            "register matmul should hoist per-column bias to 4 vec4-lane loads"
        );
        Validator::new(flags, caps)
            .validate(&mm.module)
            .unwrap_or_else(|e| panic!("register matmul hoisted col bias: {e}"));

        // 1x1 conv via register matmul (`ProductBindings::Conv`) with per-row bias:
        // 8 loads (one per row) instead of 32 (4 per row).
        let conv1x1_bias = StoreSlot {
            dag: mm_bias.dag.clone(),
            inputs: vec![SlotInput {
                buf: BufferRef(10),
                map: IndexMap::axis(Coord::Row),
            }],
            neighbour: None,
            scatter: None,
            paired: None,
        };
        let c1 = generate_register_matmul(
            [64, 64, 64],
            tile,
            Layout::Plain,
            ProductBindings::Conv,
            None,
            Some(&conv1x1_bias),
        );
        assert_eq!(
            c1.source.matches("epi_buf_0[").count(),
            8,
            "register 1x1 conv should hoist per-row bias to 8 row loads"
        );
        Validator::new(flags, caps)
            .validate(&c1.module)
            .unwrap_or_else(|e| panic!("register 1x1 conv hoisted row bias: {e}"));
    }

    #[test]
    fn paired_store_and_inverse_rope_validate_with_naga() {
        use crate::compile::{
            BufferRef, IndexMap, NeighbourStage, PairedStore, RoPEPosition, SlotInput, StoreSlot,
        };
        use crate::schedule::{PointwiseDAG, Pw};
        use naga::valid::{Capabilities, ValidationFlags, Validator};

        let paired_epi = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 3,
                ops: vec![
                    Pw::LoadInput(0),
                    Pw::LoadInput(1),
                    Pw::LoadInput(2),
                    Pw::Sigmoid(1),
                    Pw::Mul(1, 3),
                    Pw::Const(1.0f32.to_bits()),
                    Pw::Sub(5, 3),
                    Pw::Mul(4, 6),
                    Pw::Add(3, 7),
                    Pw::Mul(0, 2),
                    Pw::Mul(9, 8),
                ],
                output: 10,
            },
            inputs: vec![
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::row_strided_col(128, 0),
                },
                SlotInput {
                    buf: BufferRef(10),
                    map: IndexMap::row_strided_col(128, 64),
                },
            ],
            neighbour: None,
            scatter: Some(IndexMap::row_strided_col(128, 0)),
            paired: Some(PairedStore {
                dag: PointwiseDAG {
                    n_inputs: 3,
                    ops: vec![
                        Pw::LoadInput(0),
                        Pw::LoadInput(1),
                        Pw::Sigmoid(1),
                        Pw::Mul(1, 2),
                        Pw::Mul(0, 3),
                    ],
                    output: 4,
                },
                offset: 64,
            }),
        };

        let inv_rope_epi = StoreSlot {
            dag: PointwiseDAG {
                n_inputs: 1,
                ops: vec![Pw::LoadInput(0)],
                output: 0,
            },
            inputs: Vec::new(),
            neighbour: Some(NeighbourStage::RoPE {
                head_dim: 32,
                theta_bits: 10000.0f32.to_bits(),
                position: RoPEPosition::Static { pos_offset: 0 },
                inverse: true,
            }),
            scatter: None,
            paired: None,
        };

        let flags = ValidationFlags::all() ^ ValidationFlags::BINDINGS;
        let coop16 = CoopConfig::square(16, true);
        let coop8 = CoopConfig::square(8, false);
        let coop_caps = Capabilities::COOPERATIVE_MATRIX
            | Capabilities::SUBGROUP
            | Capabilities::SHADER_FLOAT16;

        // 1. PairedStore on Scalar, SmallTile, Register, Cooperative F16, Apple 8x8 F32, SumRows.
        let m_scalar = generate_matmul_with_modifiers(
            ShaderGroup::MatMulBT,
            None,
            Some(&paired_epi),
            MatMulOptions::default(),
        );
        Validator::new(flags, Capabilities::empty())
            .validate(&m_scalar.module)
            .expect("scalar paired store");

        let m_reg = generate_register_matmul(
            [64, 64, 64],
            crate::kernels::matmul::RegisterTile {
                rows: 4,
                threads: 64,
            },
            crate::kernels::matmul::Layout::TransposedB,
            ProductBindings::Matmul,
            None,
            Some(&paired_epi),
        );
        Validator::new(flags, Capabilities::empty())
            .validate(&m_reg.module)
            .expect("register paired store");

        let m_coop16 = gen_matmul_coop_with_modifiers(
            false,
            MatMulCoopVariant::BT,
            &coop16,
            None,
            Some(&paired_epi),
            WeightFormat::F32,
            workgroup::SUBGROUP_WIDTH,
        );
        Validator::new(flags, coop_caps)
            .validate(&m_coop16.module)
            .expect("coop16 paired store");

        let m_coop8 = gen_matmul_coop_with_modifiers(
            false,
            MatMulCoopVariant::BT,
            &coop8,
            None,
            Some(&paired_epi),
            WeightFormat::F32,
            workgroup::SUBGROUP_WIDTH,
        );
        Validator::new(flags, coop_caps)
            .validate(&m_coop8.module)
            .expect("coop8 paired store");

        let m_sum = generate_sum_rows_with_epilogue(&paired_epi);
        Validator::new(flags, Capabilities::empty())
            .validate(&m_sum.module)
            .expect("sum_rows paired store");

        // 2. Inverse RoPE (RoPEGrad) on Scalar, Coop16, Coop8, and GEMV.
        let m_rope_scalar = generate_matmul_with_modifiers(
            ShaderGroup::MatMulBT,
            None,
            Some(&inv_rope_epi),
            MatMulOptions::default(),
        );
        assert!(m_rope_scalar.source.contains("-sin(angle)"));
        Validator::new(flags, Capabilities::empty())
            .validate(&m_rope_scalar.module)
            .expect("scalar inverse rope");

        let m_rope_coop16 = gen_matmul_coop_with_modifiers(
            false,
            MatMulCoopVariant::BT,
            &coop16,
            None,
            Some(&inv_rope_epi),
            WeightFormat::F32,
            workgroup::SUBGROUP_WIDTH,
        );
        assert!(m_rope_coop16.source.contains("-sin(angle)"));
        Validator::new(flags, coop_caps)
            .validate(&m_rope_coop16.module)
            .expect("coop16 inverse rope");

        let m_rope_coop8 = gen_matmul_coop_with_modifiers(
            false,
            MatMulCoopVariant::BT,
            &coop8,
            None,
            Some(&inv_rope_epi),
            WeightFormat::F32,
            workgroup::SUBGROUP_WIDTH,
        );
        assert!(m_rope_coop8.source.contains("-sin(angle)"));
        Validator::new(flags, coop_caps)
            .validate(&m_rope_coop8.module)
            .expect("coop8 inverse rope");

        let m_rope_gemv = generate_gemv_rope(
            ShaderGroup::MatMulGemv,
            WeightFormat::F32,
            GemvShape::initial(ShaderGroup::MatMulGemv),
            false,
            &inv_rope_epi,
        );
        assert!(m_rope_gemv.source.contains("-sin(angle)"));
        Validator::new(flags, Capabilities::empty())
            .validate(&m_rope_gemv.module)
            .expect("gemv inverse rope");
    }
}

/// Assign test bindings, validate the module and exercise SPIR-V emission.
#[cfg(test)]
pub(crate) fn validate_shader_for_test(
    module: &mut naga::Module,
    caps: naga::valid::Capabilities,
    version: (u8, u8),
) -> Result<(), String> {
    let mut binding = 0;
    for (_, global) in module.global_variables.iter_mut() {
        if matches!(
            global.space,
            naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. }
        ) {
            global.binding = Some(naga::ResourceBinding { group: 0, binding });
            binding += 1;
        }
    }
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
        .validate(module)
        .map_err(|e| format!("{e:?}"))?;
    let words = naga::back::spv::write_vec(
        module,
        &info,
        &naga::back::spv::Options {
            lang_version: version,
            flags: naga::back::spv::WriterFlags::empty(),
            ..Default::default()
        },
        None,
    )
    .map_err(|e| format!("{e:?}"))?;
    assert!(!words.is_empty());
    Ok(())
}
