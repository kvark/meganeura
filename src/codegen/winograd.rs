use super::{MatrixTypes, ShaderGroup, ShaderModule, preprocess};
use crate::DType;

fn extension(storage: DType) -> &'static str {
    match storage {
        DType::F32 => "",
        DType::F16 => "enable f16;",
        DType::BF16 => "enable wgpu_bfloat16;",
        _ => unreachable!(),
    }
}

pub(crate) fn transform(group: ShaderGroup, storage: DType) -> ShaderModule {
    transform_with_prologue(group, storage, None)
}

pub(crate) fn transform_with_prologue(
    group: ShaderGroup,
    storage: DType,
    prologue: Option<&crate::compile::MatMulPrologue>,
) -> ShaderModule {
    use crate::compile::{InputGather, PrologueLoadKind};

    let source = match group {
        ShaderGroup::WinogradInputTransform => {
            include_str!("../shaders/winograd_input_transform.wgsl")
        }
        ShaderGroup::WinogradWeightTransform => {
            assert!(
                prologue.is_none(),
                "WinogradWeightTransform does not support a prologue"
            );
            include_str!("../shaders/winograd_weight_transform.wgsl")
        }
        _ => unreachable!(),
    };
    let (prologue_decl, load_pixel) = if let Some(pro) = prologue {
        let mut decls = Vec::new();
        let mut factor_exprs = Vec::with_capacity(pro.factors.len());
        for (i, entry) in pro.factors.iter().enumerate() {
            let name = format!("prologue_buf_{i}");
            decls.push(format!("var<storage> {name}: array<f32>;"));
            let access = match entry.1 {
                PrologueLoadKind::PerRow => format!("{name}[ci]"),
                PrologueLoadKind::PerKCol => format!("{name}[ih * params.in_w + iw]"),
                PrologueLoadKind::PerElement => format!("{name}[flat]"),
                PrologueLoadKind::Broadcast { divisor, modulus } => {
                    format!("{name}[(flat / {divisor}u) % {modulus}u]")
                }
            };
            factor_exprs.push(access);
        }
        if pro
            .dag
            .as_ref()
            .is_some_and(crate::schedule::PointwiseDAG::uses_erf)
        {
            decls.push(crate::schedule::ERF_WGSL.trim_end().to_string());
        }
        let load_raw = match pro.gather {
            None => "var a_val = src[flat];".to_string(),
            Some(InputGather::Upsample2x { in_h, in_w }) => format!(
                "let u_hw = {in_h}u * {in_w}u;\n\
                 var a_val = src[(n * params.in_channels + ci) * u_hw + (ih / 2u) * {in_w}u + (iw / 2u)];"
            ),
            Some(InputGather::Permute { dims, in_strides }) => {
                let [_, d1, d2, d3] = dims;
                let [s0, s1, s2, s3] = in_strides;
                format!(
                    "let o3 = flat % {d3}u;\n\
                     let r2 = flat / {d3}u;\n\
                     let o2 = r2 % {d2}u;\n\
                     let r1 = r2 / {d2}u;\n\
                     let o1 = r1 % {d1}u;\n\
                     let o0 = r1 / {d1}u;\n\
                     var a_val = src[o0 * {s0}u + o1 * {s1}u + o2 * {s2}u + o3 * {s3}u];"
                )
            }
            Some(ref other) => {
                panic!("unsupported WinogradInputTransform input gather: {other:?}")
            }
        };
        let apply_body = if let Some(ref dag) = pro.dag {
            let body = dag.emit_body(|idx| {
                if idx == 0 {
                    "a_val".to_string()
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
        decls.push(format!(
            "fn load_winograd_pixel(n: u32, ci: u32, ih: u32, iw: u32, flat: u32) -> f32 {{\n\
                 {load_raw}\n\
                 {apply_body}\n\
                 return a_val;\n\
             }}"
        ));
        (
            decls.join("\n"),
            "val = load_winograd_pixel(n, ci, u32(ih), u32(iw), input_base + u32(ih) * params.in_w + u32(iw));"
                .to_string(),
        )
    } else {
        (
            String::new(),
            "val = src[input_base + u32(ih) * params.in_w + u32(iw)];".to_string(),
        )
    };
    let mut source = preprocess(
        source,
        &[
            ("$EXTENSIONS", extension(storage)),
            ("$OUTPUT", MatrixTypes::name(storage)),
            (
                "$STORE",
                if storage == DType::BF16 {
                    "round_bf16"
                } else {
                    MatrixTypes::name(storage)
                },
            ),
            ("$PROLOGUE_DECL", &prologue_decl),
            ("$LOAD_PIXEL", &load_pixel),
        ],
    );
    if storage == DType::BF16 {
        source.push_str(include_str!("../shaders/bf16_round.wgsl"));
    }
    ShaderModule::new(&source)
}

/// Whether [`matmul`] runs subgroup-tiled for these tiles. That kernel takes
/// rows from workgroup X, so its grid is `[M, N, 16]` in tiles; the typed
/// kernel's is `[N, M, 16]`.
pub(crate) fn subgroup_tiled(native: [u32; 3], tile: [u32; 2], subgroup: u32) -> bool {
    let [nm, nn, _] = native;
    super::checked_cooperative_shape(&[native]).is_some()
        && super::workgroup::supported_subgroup_width(subgroup)
        && tile[0] >= nm
        && tile[1] >= nn
        && tile[0].is_multiple_of(nm)
        && tile[1].is_multiple_of(nn)
        && super::workgroup::winograd_subgroup_shape(tile, native, subgroup).is_some()
}

pub(crate) fn matmul(
    storage: DType,
    native: [u32; 3],
    tile: [u32; 2],
    subgroup: u32,
) -> ShaderModule {
    let [m, n, k] = native;
    let [rows, columns] = tile;
    assert!(matches!(storage, DType::F16 | DType::BF16));
    // Subgroup-tiled on the same grid, where the device's subgroups and
    // native cooperative tiles allow it.
    if subgroup_tiled(native, tile, subgroup) {
        return super::workgroup::generate_subgroup_winograd(storage, tile, native, subgroup);
    }
    assert!(super::checked_cooperative_shape(&[native]).is_some());
    assert!(rows.is_multiple_of(m) && columns.is_multiple_of(n));
    // The reported subgroup width is a sizing hint. Cover wider runtime
    // subgroups too; the shader distributes tiles using the actual width.
    let threads = (rows / m * (columns / n) * subgroup).max(128);
    assert!(threads > 0 && threads <= 256);
    let ty = MatrixTypes::name(storage);
    ShaderModule::new(&preprocess(
        include_str!("../shaders/winograd_matmul_half.wgsl"),
        &[
            ("$EXTENSIONS", extension(storage)),
            ("$TYPE", ty),
            ("$THREADS", &threads.to_string()),
            ("$ROWS", &rows.to_string()),
            ("$COLUMNS", &columns.to_string()),
            ("$M", &m.to_string()),
            ("$N", &n.to_string()),
            ("$K", &k.to_string()),
            ("$A_TILE", &format!("coop_mat{k}x{m}<{ty}, A>")),
            ("$B_TILE", &format!("coop_mat{n}x{k}<{ty}, B>")),
            ("$C_TILE", &format!("coop_mat{n}x{m}<f32, C>")),
        ],
    ))
    .with_subgroup(0, [threads, 1, 1])
}
