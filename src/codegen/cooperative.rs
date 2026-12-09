use super::{
    MatMulCoopVariant, MatrixTypes, ShaderGroup, ShaderModule, TypedMatmulLayout, coop_shape,
    preprocess,
};
use crate::{DType, kernels::conv::Params};

// Keep partition boundaries identical across native tile shapes.
// A 32-element block contains whole 8-wide or 16-wide K tiles.
pub(super) const SPLIT_RANGE: &str = "let blocks = (k + 31u) / 32u;\n\
    let base = blocks / params.splits;\n\
    let extra = blocks % params.splits;\n\
    let first = (wgid.z * base + min(wgid.z, extra)) * 32u;\n\
    let count = base + select(0u, 1u, wgid.z < extra);\n\
    let end = min(first + count * 32u, k);";

/// Dense and implicit-GEMM convolutions share the same checked cooperative
/// loop. Aligned native operands load directly; conversions and tails stage
/// in the multiplication type. Accumulators and split partials remain F32.
pub(super) fn generate(
    group: ShaderGroup,
    types: MatrixTypes,
    shape: [u32; 3],
    subgroup: u32,
    layout: TypedMatmulLayout,
) -> ShaderModule {
    generate_with_params(group, types, shape, None, subgroup, layout)
}

pub(super) fn generate_with_params(
    group: ShaderGroup,
    types: MatrixTypes,
    shape: [u32; 3],
    params: Option<&Params>,
    subgroup: u32,
    layout: TypedMatmulLayout,
) -> ShaderModule {
    types.validate();
    assert!(
        super::checked_cooperative_shape(&[shape]).is_some(),
        "unsupported cooperative tile {shape:?}"
    );
    let [m, n, k] = shape;
    let pointwise = group == ShaderGroup::Conv2dPointwiseGradInput;
    let variant = if pointwise {
        Some(MatMulCoopVariant::AT)
    } else {
        coop_shape(group).map(|(_, variant)| variant)
    };
    assert!(
        (layout.dimensions.is_none() && layout.blocks.is_none()) || coop_shape(group).is_some(),
        "only dense products specialize dimensions or visit tiles in blocks"
    );
    // A blocked grid spends its layers on blocks, so the product is whole.
    let (layer, grid_row, grid_column) = match layout.blocks {
        Some([across, rows, columns]) => (
            "0u",
            format!("((group.z % {across}u) * {rows}u + group.x)"),
            format!("((group.z / {across}u) * {columns}u + group.y)"),
        ),
        None => ("group.z", "group.x".to_owned(), "group.y".to_owned()),
    };
    let split_range = SPLIT_RANGE.replace("wgid.z", layer);
    let dense_index = format!("({layer} * m + r) * n + c");
    let dense_dimensions = match layout.dimensions {
        Some([rows, columns, depth]) => {
            format!("let m = {rows}u; let n = {columns}u; let k = {depth}u;")
        }
        None => "let m = params.m; let n = params.n; let k = params.k;".to_owned(),
    };
    let vector_conv = !pointwise && params.is_some_and(Params::vectorized_forward);
    let vector_dense = layout.vectorized && variant.is_some();
    let global_a = layout.direct_inputs && vector_dense && types.a == types.multiply;
    let global_b = layout.direct_inputs && vector_dense && types.b == types.multiply;
    let (declaration, dimensions, range, a, b, index, destination, add) = match group {
        ShaderGroup::MatMul
        | ShaderGroup::MatMulAT
        | ShaderGroup::MatMulBT
        | ShaderGroup::MatMulAdd
        | ShaderGroup::MatMulATAdd
        | ShaderGroup::MatMulBTAdd => {
            let (addend, variant) = coop_shape(group).unwrap();
            let mut declaration = String::from(
                "struct Params { m: u32, n: u32, k: u32, splits: u32 }\n\
                 var<storage> matrix_a: array<$A_TYPE>;\n\
                 var<storage> matrix_b: array<$B_TYPE>;\n\
                 var<storage, read_write> matrix_c: array<$OUT_TYPE>;\n\
                 var<uniform> params: Params;\n",
            );
            if addend {
                declaration.push_str("var<storage> src: array<f32>;\n");
            }
            if vector_dense {
                if !global_a {
                    declaration = declaration.replace("array<$A_TYPE>", "array<vec4<$A_TYPE>>");
                }
                if !global_b {
                    declaration = declaration.replace("array<$B_TYPE>", "array<vec4<$B_TYPE>>");
                }
            }
            (
                declaration,
                dense_dimensions.as_str(),
                split_range.as_str(),
                if variant == MatMulCoopVariant::AT {
                    "$DENSE_A_AT"
                } else {
                    "$DENSE_A_NN"
                },
                if variant == MatMulCoopVariant::BT {
                    "$DENSE_B_BT"
                } else {
                    "$DENSE_B_NN"
                },
                dense_index.as_str(),
                "matrix_c",
                if addend { " + src[index]" } else { "" },
            )
        }
        ShaderGroup::Conv2dBF16 { .. }
        | ShaderGroup::Conv2dChecked { .. }
        | ShaderGroup::Conv2dPointwiseGradInput => {
            let (kernel_h, kernel_w, stride) = match group {
                ShaderGroup::Conv2dBF16 {
                    kernel_h,
                    kernel_w,
                    stride,
                    ..
                }
                | ShaderGroup::Conv2dChecked {
                    kernel_h,
                    kernel_w,
                    stride,
                } => (kernel_h, kernel_w, stride),
                ShaderGroup::Conv2dPointwiseGradInput => (1, 1, 1),
                _ => unreachable!(),
            };
            assert!(kernel_h > 0 && kernel_w > 0 && stride > 0);
            if let ShaderGroup::Conv2dBF16 { output_bf16, .. } = group {
                assert_eq!(
                    types,
                    MatrixTypes {
                        output: if output_bf16 { DType::BF16 } else { DType::F32 },
                        ..MatrixTypes::BF16
                    }
                );
            }
            let declaration = format!(
                "{}\n{}\nconst KH: u32 = {kernel_h}u;\nconst KW: u32 = {kernel_w}u;\n\
                 const STRIDE: u32 = {stride}u;\n{}",
                include_str!("../shaders/conv2d_params.wgsl"),
                if params.is_some() {
                    crate::divisor::NATIVE_SHADER
                } else {
                    crate::divisor::SHADER
                },
                if vector_conv {
                    "var<storage> src: array<vec4<$B_TYPE>>;\nvar<storage> weight: array<vec4<$A_TYPE>>;\nvar<storage, read_write> dst: array<$OUT_TYPE>;"
                } else if pointwise && vector_dense {
                    "var<storage> grad_out: array<vec4<$B_TYPE>>; var<storage> weight: array<vec4<$A_TYPE>>; var<storage,read_write> dst: array<$OUT_TYPE>;"
                } else if pointwise {
                    "var<storage> grad_out: array<$B_TYPE>; var<storage> weight: array<$A_TYPE>; var<storage,read_write> dst: array<$OUT_TYPE>;"
                } else {
                    include_str!("../shaders/conv2d_checked.wgsl")
                }
            );
            let params_decl = match params {
                Some(p) => format!(
                    "const params = Params({}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u, {}u);",
                    p.batch,
                    p.in_channels,
                    p.in_h,
                    p.in_w,
                    p.out_channels,
                    p.kernel_h,
                    p.kernel_w,
                    p.stride,
                    p.padding_h,
                    p.out_h,
                    p.out_w,
                    p.padding_w,
                    p.kernel_w_multiplier,
                    p.kernel_hw_multiplier,
                    p.column_width_multiplier,
                    p.output_spatial_multiplier,
                ),
                None => "var<uniform> params: Params;".to_owned(),
            };
            (
                format!("{declaration}\n{params_decl}"),
                if pointwise {
                    "let m=params.in_channels; let n=params.in_h*params.in_w; let k=params.out_channels;"
                } else {
                    "let m = params.out_channels; let n = params.out_h * params.out_w; let k = params.in_channels * KH * KW;"
                },
                "let first = 0u; let end = k;",
                if pointwise {
                    "weight[ak * m + ar]"
                } else {
                    "weight[ar * k + ak]"
                },
                if pointwise {
                    "grad_out[(group.z * k + bk) * n + bc]"
                } else {
                    "load_pixel(group.z, bk, bc)"
                },
                "(group.z * m + r) * n + c",
                "dst",
                "",
            )
        }
        _ => unreachable!(),
    };
    assert!(!layout.direct_output || (types.output == DType::F32 && add.is_empty()));
    let direct_output = layout.direct_output;
    // Callers select this only for whole native output tiles. Partial 32x32
    // workgroups still guard each subgroup's tile before the global store.
    let result_pointer = |rows: u32, columns: u32| {
        if direct_output {
            format!(
                "&{destination}[({layer} * m + row + a_offset / 32u + {rows}u) * n + col + b_offset + {columns}u]"
            )
        } else {
            format!("&result[a_offset + b_offset + {}u]", rows * 32 + columns)
        }
    };
    let template = include_str!("../shaders/matmul_checked.wgsl");
    let scatter = super::template_section(template, "scatter");
    let mut extensions = String::from("enable wgpu_cooperative_matrix;\n");
    if types.uses(DType::F16) {
        extensions.push_str("enable f16;\n");
    }
    if types.uses(DType::BF16) {
        extensions.push_str("enable wgpu_bfloat16;\n");
    }
    // F32 storage reaches a BF16 multiplication through nearest-even
    // rounding; every other operand conversion is exact or a plain cast.
    let cast = |storage| {
        if types.multiply == DType::BF16 && storage == DType::F32 {
            "round_bf16"
        } else {
            MatrixTypes::name(types.multiply)
        }
    };
    let (a_cast, b_cast) = (cast(types.a), cast(types.b));
    let convert = |value: &str, storage| {
        let cast = cast(storage);
        if types.multiply == DType::BF16 && storage == DType::F32 {
            format!(
                "vec4<bf16>({cast}({value}.x), {cast}({value}.y), {cast}({value}.z), {cast}({value}.w))"
            )
        } else {
            format!("vec4<{cast}>({value})")
        }
    };
    // Logical output and K coordinates map to one storage index for both
    // vector staging and direct cooperative loads.
    let operand = |a_side: bool| {
        let transposed = variant
            == Some(if a_side {
                MatMulCoopVariant::AT
            } else {
                MatMulCoopVariant::BT
            });
        let (name, base, limit) = if a_side {
            ("a", "row", "m")
        } else {
            ("b", "col", "n")
        };
        (name, base, limit, transposed, a_side != transposed)
    };
    let address = |a_side: bool, output: &str, reduction: &str| {
        let (_, _, limit, _, output_outer) = operand(a_side);
        let (index, stride) = if output_outer {
            (format!("({output}) * k + ({reduction})"), "k")
        } else {
            (format!("({reduction}) * {limit} + ({output})"), limit)
        };
        (
            if pointwise && !a_side {
                format!("group.z * k * n + ({index})")
            } else {
                index
            },
            stride,
        )
    };
    let stage = if vector_dense {
        let mut body = String::new();
        for (a_side, global, storage) in [(true, global_a, types.a), (false, global_b, types.b)] {
            if global {
                continue;
            }
            let (name, base, limit, transposed, output_outer) = operand(a_side);
            body += &preprocess(
                include_str!("../shaders/matmul_checked_vector.wgsl"),
                &[
                    ("$OPERAND", name),
                    (
                        "$STORAGE",
                        if pointwise {
                            if a_side { "weight" } else { "grad_out" }
                        } else if a_side {
                            "matrix_a"
                        } else {
                            "matrix_b"
                        },
                    ),
                    ("$OUTPUT_BASE", base),
                    ("$OUTPUT_LIMIT", limit),
                    ("$OUTPUT_OUTER", if output_outer { "true" } else { "false" }),
                    ("$TRANSPOSE", if transposed { "true" } else { "false" }),
                    ("$GLOBAL_INDEX", &address(a_side, "out_pos", "k_pos").0),
                    (
                        "$UNCHECKED",
                        if global_a || global_b {
                            "true"
                        } else {
                            "false"
                        },
                    ),
                    ("$VECTOR", &convert("raw", storage)),
                    ("$CAST", cast(storage)),
                ],
            );
        }
        if body.is_empty() {
            body
        } else {
            format!("for (var index = lane; index < 256u; index += $THREADSu) {{\n{body}}}\n")
        }
    } else if vector_conv {
        include_str!("../shaders/conv2d_checked_vector.wgsl").to_owned()
    } else {
        include_str!("../shaders/matmul_checked_stage.wgsl").to_owned()
    };
    let matrix_load = |a_side: bool, extra_output: &str| {
        let (name, base, _, transposed, _) = operand(a_side);
        let ty = if a_side { "$A_TILE" } else { "$B_TILE" };
        if if a_side { global_a } else { global_b } {
            let tile_output = if a_side { "a_offset / 32u" } else { "b_offset" };
            let (index, stride) = address(
                a_side,
                &format!("{base} + {tile_output} + {extra_output}"),
                "start + inner",
            );
            let load = if transposed { "coopLoad" } else { "coopLoadT" };
            format!("{load}<{ty}>(&matrix_{name}[{index}], {stride})")
        } else if a_side {
            // Output offsets count rows; each scratch row spans 32 elements.
            format!("coopLoadT<{ty}>(&stage_a[a_offset + {extra_output} * 32u + inner], 32u)")
        } else {
            format!("coopLoadT<{ty}>(&stage_b[b_offset + inner * 32u + {extra_output}], 32u)")
        }
    };
    let rounds = types.output == DType::BF16
        || (types.multiply == DType::BF16 && (types.a == DType::F32 || types.b == DType::F32));
    let multiply = MatrixTypes::name(types.multiply);
    // Use one subgroup per rectangular convolution tile where possible. The
    // runtime width may differ, so the shader still pairs or loops over tiles.
    let threads = if m == 8 && group.is_checked_convolution() {
        if subgroup == 0 {
            256
        } else {
            (8 * subgroup).clamp(128, 256)
        }
    } else {
        128
    };
    ShaderModule::new(&preprocess(
        super::template_section(template, "main"),
        &[
            ("$STAGE", &stage),
            (
                "$A_STAGE_DECL",
                if global_a {
                    String::new()
                } else {
                    format!("var<workgroup> stage_a: array<{multiply}, 1024>;")
                }
                .as_str(),
            ),
            (
                "$B_STAGE_DECL",
                if global_b {
                    String::new()
                } else {
                    format!("var<workgroup> stage_b: array<{multiply}, 1024>;")
                }
                .as_str(),
            ),
            (
                "$INPUT_BARRIER",
                if global_a && global_b {
                    ""
                } else {
                    "workgroupBarrier();"
                },
            ),
            ("$A_MATRIX", &matrix_load(true, "0u")),
            ("$A_LOWER_MATRIX", &matrix_load(true, "lower_row")),
            ("$B_MATRIX", &matrix_load(false, "0u")),
            ("$B_RIGHT_MATRIX", &matrix_load(false, "right_col")),
            (
                "$RESULT_DECL",
                if direct_output {
                    ""
                } else {
                    "var<workgroup> result: array<f32, 1024>;"
                },
            ),
            ("$RESULT_SCATTER", if direct_output { "" } else { scatter }),
            (
                "$STORE_VALID",
                if direct_output {
                    " && row + a_offset / 32u < m && col + b_offset < n"
                } else {
                    ""
                },
            ),
            ("$RESULT_STRIDE", if direct_output { "n" } else { "32u" }),
            ("$C_LOWER_RIGHT", &result_pointer(8, 8)),
            ("$C_LOWER", &result_pointer(8, 0)),
            ("$C_RIGHT", &result_pointer(0, 8)),
            ("$C_BASE", &result_pointer(0, 0)),
            ("$THREADS", &threads.to_string()),
            (
                "$TRANSPOSE_A",
                if variant == Some(MatMulCoopVariant::AT) {
                    "true"
                } else {
                    "false"
                },
            ),
            (
                "$TRANSPOSE_B",
                if variant == Some(MatMulCoopVariant::BT) {
                    "true"
                } else {
                    "false"
                },
            ),
            ("$A_VECTOR", &convert("v", types.a)),
            ("$B_VECTOR", &convert("v", types.b)),
            ("$EXTENSIONS", &extensions),
            ("$DECL", &declaration),
            ("$DIMS", dimensions),
            ("$RANGE", range),
            ("$GRID_ROW", &grid_row),
            ("$GRID_COLUMN", &grid_column),
            ("$A_LOAD", a),
            ("$B_LOAD", b),
            (
                "$DENSE_A_AT",
                if vector_dense {
                    "matrix_a[(ak * m + ar) / 4u][(ak * m + ar) % 4u]"
                } else {
                    "matrix_a[ak * m + ar]"
                },
            ),
            (
                "$DENSE_A_NN",
                if vector_dense {
                    "matrix_a[(ar * k + ak) / 4u][(ar * k + ak) % 4u]"
                } else {
                    "matrix_a[ar * k + ak]"
                },
            ),
            (
                "$DENSE_B_BT",
                if vector_dense {
                    "matrix_b[(bc * k + bk) / 4u][(bc * k + bk) % 4u]"
                } else {
                    "matrix_b[bc * k + bk]"
                },
            ),
            (
                "$DENSE_B_NN",
                if vector_dense {
                    "matrix_b[(bk * n + bc) / 4u][(bk * n + bc) % 4u]"
                } else {
                    "matrix_b[bk * n + bc]"
                },
            ),
            ("$INDEX", index),
            ("$DEST", destination),
            (
                "$ROUND",
                if rounds {
                    include_str!("../shaders/bf16_round.wgsl")
                } else {
                    ""
                },
            ),
            ("$A_TYPE", MatrixTypes::name(types.a)),
            ("$B_TYPE", MatrixTypes::name(types.b)),
            ("$A_CAST", a_cast),
            ("$B_CAST", b_cast),
            ("$OUT_TYPE", MatrixTypes::name(types.output)),
            (
                "$STORE",
                if types.output == DType::BF16 {
                    "round_bf16"
                } else {
                    MatrixTypes::name(types.output)
                },
            ),
            ("$ADD", add),
            // WGSL names cooperative matrices columns × rows, whereas device
            // capabilities and the product shape are M × N × K.
            ("$A_TILE", &format!("coop_mat{k}x{m}<{multiply}, A>")),
            ("$B_TILE", &format!("coop_mat{n}x{k}<{multiply}, B>")),
            ("$C_TILE", &format!("coop_mat{n}x{m}<f32, C>")),
            ("$MULTIPLY_TYPE", multiply),
            ("$TILE_M", &m.to_string()),
            ("$TILE_N", &n.to_string()),
            ("$TILE_K", &k.to_string()),
        ],
    ))
    .with_subgroup(0, [threads, 1, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_shape_selection_requires_an_implemented_product() {
        use crate::codegen::checked_cooperative_shape as select;
        assert_eq!(select(&[]), None);
        assert_eq!(select(&[[16, 8, 16], [8, 16, 32]]), None);
        assert_eq!(select(&[[8, 8, 8]]), Some([8, 8, 8]));
        assert_eq!(select(&[[8, 16, 16]]), Some([8, 16, 16]));
        assert_eq!(select(&[[8, 8, 8], [8, 16, 16]]), Some([8, 16, 16]));
        assert_eq!(select(&[[8, 16, 16], [16, 16, 16]]), Some([16, 16, 16]));
    }

    #[test]
    fn typed_operand_combinations_are_validated() {
        for types in [
            MatrixTypes::BF16,
            MatrixTypes::reduced(DType::F16),
            MatrixTypes::reduced(DType::F32),
            MatrixTypes {
                a: DType::F32,
                b: DType::F16,
                multiply: DType::F16,
                output: DType::BF16,
            },
            MatrixTypes {
                a: DType::BF16,
                b: DType::F16,
                multiply: DType::F32,
                output: DType::F32,
            },
        ] {
            assert!(types.is_valid(), "{types:?}");
        }
        for types in [
            // Neither half-precision format converts exactly to the other.
            MatrixTypes {
                b: DType::F16,
                ..MatrixTypes::BF16
            },
            MatrixTypes {
                output: DType::U32,
                ..MatrixTypes::BF16
            },
        ] {
            assert!(!types.is_valid(), "{types:?}");
        }
    }

    /// Every group meets every valid operand, multiply and output type;
    /// tile shapes and staging layouts cycle so each group meets every pair.
    #[test]
    fn convolution_and_dense_modules_validate_and_emit_spirv() {
        let capabilities = naga::valid::Capabilities::SHADER_BFLOAT16
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SUBGROUP;
        let shapes = [[16, 16, 16], [8, 16, 16], [8, 8, 8]];
        let mut cases = Vec::new();
        for (i, output) in [DType::F32, DType::BF16].into_iter().enumerate() {
            for (j, &shape) in shapes.iter().enumerate() {
                let output_bf16 = output == DType::BF16;
                cases.push((
                    ShaderGroup::Conv2dBF16 {
                        kernel_h: 2,
                        kernel_w: 4,
                        stride: 2,
                        output_bf16,
                    },
                    MatrixTypes {
                        output,
                        ..MatrixTypes::BF16
                    },
                    shape,
                    i + j,
                ));
            }
        }
        let mut types = Vec::new();
        for output in [DType::F32, DType::BF16] {
            for storage in [DType::BF16, DType::F16, DType::F32] {
                for multiply in [DType::BF16, DType::F16, DType::F32] {
                    for b in [DType::F32, multiply] {
                        let candidate = MatrixTypes {
                            a: storage,
                            b,
                            multiply,
                            output,
                        };
                        if candidate.is_valid() && !types.contains(&candidate) {
                            types.push(candidate);
                        }
                    }
                }
            }
        }
        let mut index = 0;
        for group in [
            ShaderGroup::Conv2dChecked {
                kernel_h: 2,
                kernel_w: 4,
                stride: 2,
            },
            ShaderGroup::MatMul,
            ShaderGroup::MatMulAT,
            ShaderGroup::MatMulBT,
            ShaderGroup::MatMulAdd,
            ShaderGroup::MatMulATAdd,
            ShaderGroup::MatMulBTAdd,
        ] {
            for &types in &types {
                cases.push((group, types, shapes[(index / 3) % 3], index));
                index += 1;
            }
        }
        for (group, types, shape, index) in cases {
            let layout = super::super::TypedMatmulLayout {
                dimensions: (coop_shape(group).is_some() && index % 2 == 0).then_some([64, 96, 32]),
                // A grid of [1, 3, 2]: two blocks of one tile row.
                blocks: (coop_shape(group).is_some() && index % 5 == 0).then_some([2, 1, 3]),
                ..[
                    super::super::TypedMatmulLayout::default(),
                    super::super::TypedMatmulLayout {
                        vectorized: true,
                        direct_output: false,
                        ..Default::default()
                    },
                    super::super::TypedMatmulLayout::for_product(
                        types,
                        coop_shape(group).is_some_and(|(addend, _)| addend),
                        [64, 64, 64],
                    ),
                ][index % 3]
            };
            let subgroup = if layout.vectorized { 16 } else { 32 };
            let mut module = super::super::generate_module_coop_typed_with_subgroup(
                group, types, shape, layout, subgroup,
            );
            if layout.dimensions.is_some() {
                for field in ["params.m", "params.n", "params.k"] {
                    assert!(!module.source.contains(field));
                }
                assert!(module.source.contains("params.splits"));
            }
            if layout.blocks.is_some() {
                // The layers are blocks, so no layer is a K partition.
                for mapping in [
                    "let row = ((group.z % 2u) * 1u + group.x) * 32u;",
                    "let col = ((group.z / 2u) * 3u + group.y) * 32u;",
                    "let first = (0u * base + min(0u, extra)) * 32u;",
                ] {
                    assert!(module.source.contains(mapping), "{mapping}");
                }
                assert!(!module.source.contains("group.z *"));
            }
            if shape[0] == 8 && group.is_checked_convolution() {
                assert_eq!(
                    module.module.entry_points[0].workgroup_size,
                    [8 * subgroup, 1, 1]
                );
            }
            super::super::validate_shader_for_test(&mut module.module, capabilities, (1, 3))
                .unwrap_or_else(|error| panic!("{group:?} {types:?} {shape:?}: {error}"));
        }
    }

    #[test]
    fn specialized_convolutions_validate() {
        let capabilities = naga::valid::Capabilities::SHADER_BFLOAT16
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SUBGROUP;
        for shape in [[16, 16, 16], [8, 16, 16], [8, 8, 8]] {
            for multiply in [DType::F16, DType::BF16] {
                for (h, w, ci, kh, kw, stride, pad) in [
                    (14, 14, 64, 1, 1, 1, 0),
                    (7, 7, 64, 1, 1, 1, 0),
                    (11, 13, 3, 3, 3, 2, 1),
                ] {
                    let params = Params {
                        batch: 2,
                        in_channels: ci,
                        in_h: h,
                        in_w: w,
                        out_channels: 65,
                        kernel_h: kh,
                        kernel_w: kw,
                        stride,
                        padding_h: pad,
                        out_h: (h + 2 * pad - kh) / stride + 1,
                        out_w: (w + 2 * pad - kw) / stride + 1,
                        padding_w: pad,
                        kernel_w_multiplier: 0,
                        kernel_hw_multiplier: 0,
                        column_width_multiplier: 0,
                        output_spatial_multiplier: 0,
                    };
                    for (subgroup, threads) in [(0, 256), (16, 128), (32, 256)] {
                        let mut module = generate_with_params(
                            ShaderGroup::Conv2dChecked {
                                kernel_h: kh,
                                kernel_w: kw,
                                stride,
                            },
                            MatrixTypes {
                                multiply,
                                ..MatrixTypes::F32_AS_F16
                            },
                            shape,
                            Some(&params),
                            subgroup,
                            TypedMatmulLayout::default(),
                        );
                        assert_eq!(
                            module.module.entry_points[0].workgroup_size,
                            [if shape[0] == 8 { threads } else { 128 }, 1, 1],
                        );
                        let mut binding = 0;
                        for (_, global) in module.module.global_variables.iter_mut() {
                            if matches!(
                                global.space,
                                naga::AddressSpace::Uniform | naga::AddressSpace::Storage { .. }
                            ) {
                                global.binding = Some(naga::ResourceBinding { group: 0, binding });
                                binding += 1;
                            }
                        }
                        let info = naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(),
                            capabilities,
                        )
                        .validate(&module.module)
                        .unwrap();
                        naga::back::spv::write_vec(
                            &module.module,
                            &info,
                            &naga::back::spv::Options::default(),
                            None,
                        )
                        .unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn typed_dense_uses_shared_staging_and_register_tiles() {
        use super::super::{TypedMatmulLayout, generate_module_coop_typed_with_layout};
        for storage in [DType::F16, DType::BF16] {
            let types = MatrixTypes::reduced(storage);
            let layout = TypedMatmulLayout::for_product(types, false, [64, 64, 64]);
            let module = generate_module_coop_typed_with_layout(
                ShaderGroup::MatMul,
                types,
                [16, 16, 16],
                layout,
            );
            assert!(module.source.contains(&format!(
                "matrix_a: array<vec4<{}>>",
                MatrixTypes::name(storage)
            )));
            assert!(
                module
                    .source
                    .contains("acc0_0 = coopMultiplyAdd(a0_0, b0_0, acc0_0)")
            );
            assert!(
                module
                    .source
                    .contains("coopStoreT(acc0_0, &matrix_c[c_base +")
            );
            assert!(module.source.contains("group.z * m * n"));
        }
    }
}
