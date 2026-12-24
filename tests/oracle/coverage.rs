//! Every `Op` must be exercised by this suite. Adding a variant fails
//! `every_op_is_covered` until it is listed here with the code that builds
//! it in a test, or with the reason it cannot be tested.

use Coverage::{Covered, CoveredAll, Exempt};

enum Coverage {
    /// Text that appears in a test which builds the op.
    Covered(&'static str),
    /// Every listed text must appear in a test (for parameterized ops whose
    /// modes each need dedicated coverage).
    CoveredAll(&'static [&'static str]),
    /// Why no test builds the op.
    Exempt(&'static str),
}

const TABLE: &[(&str, Coverage)] = &[
    ("Parameter", Covered(".parameter(")),
    ("Input", Covered(".input(")),
    ("Constant", Covered(".constant(")),
    ("Fill", Covered(".fill(")),
    (
        "MatMul",
        CoveredAll(&[
            ".matmul(",
            ".matmul_at(",
            ".matmul_bt(",
            ".block_matmul(",
            ".block_matmul_at(",
            ".block_matmul_bt(",
            ".batch_matmul(",
            ".batch_matmul_at(",
            ".batch_matmul_bt(",
            "Op::fused_matmul_add(MatMulTranspose::None)",
            "Op::fused_matmul_add(MatMulTranspose::A)",
            "Op::fused_matmul_add(MatMulTranspose::B)",
            "batch_matmul_add_",
            "block_matmul_add_",
            ".indexed_matmul(",
        ]),
    ),
    ("Add", Covered(".add(")),
    ("Mul", Covered(".mul(")),
    ("Relu", Covered(".relu(")),
    ("Sigmoid", Covered(".sigmoid(")),
    ("Tanh", Covered(".tanh(")),
    ("Neg", Covered(".neg(")),
    ("Abs", Covered(".abs(")),
    ("Log", Covered(".log(")),
    ("Recip", Covered(".recip(")),
    ("Exp", Covered(".exp(")),
    ("Erf", Covered(".erf(")),
    ("Sin", Covered(".sin(")),
    ("Cos", Covered(".cos(")),
    ("ToF32", Covered(".to_f32(")),
    ("ToU32", Covered(".to_u32(")),
    ("Sqrt", Covered(".sqrt(")),
    ("Rsqrt", Covered(".rsqrt(")),
    ("Offset", Covered(".add_scalar(")),
    ("Softplus", Covered(".softplus(")),
    ("SoftplusGrad", Covered("Op::SoftplusGrad")),
    ("Clamp", Covered(".clamp(")),
    ("Scale", Covered(".scale(")),
    ("SumAll", Covered(".sum_all(")),
    ("MeanAll", Covered(".mean_all(")),
    ("SumRows", Covered(".sum_rows(")),
    ("SumInner", Covered(".sum_inner(")),
    ("MaxInner", Covered(".max_inner(")),
    ("TopK", CoveredAll(&[".argmax_inner(", ".top_k("])),
    ("BroadcastInner", Covered(".broadcast_inner(")),
    ("NormalizeInnerSum", Covered(".normalize_inner_sum(")),
    (
        "NormalizeInnerSumGrad",
        Covered("Op::NormalizeInnerSumGrad"),
    ),
    (
        "PairwiseSquaredDistance",
        Covered(".pairwise_squared_distance("),
    ),
    (
        "PairwiseVectorRejection",
        Covered(".pairwise_vector_rejection("),
    ),
    ("PairwiseGrad", Covered("Op::PairwiseGrad")),
    ("ExclusiveCumsum", Covered(".exclusive_cumsum(")),
    ("ShiftInner", Covered(".shift_inner(")),
    ("Softmax", Covered(".softmax(")),
    ("CrossEntropyLoss", Covered(".cross_entropy_loss(")),
    ("BceLoss", Covered(".bce_loss(")),
    (
        "CrossEntropyLogitsGrad",
        Covered("Op::CrossEntropyLogitsGrad"),
    ),
    ("Greater", Covered(".greater(")),
    ("Transpose", Covered(".transpose(")),
    ("Permute", Covered(".permute(")),
    ("BroadcastTo", Covered(".broadcast_to(")),
    ("BiasAdd", Covered(".bias_add(")),
    ("BiasMul", Covered(".bias_mul(")),
    ("Identity", Covered(".reshape(")),
    ("Materialize", Covered(".materialize(")),
    ("StopGradient", Covered(".stop_gradient(")),
    ("LogSoftmax", Covered(".log_softmax(")),
    ("ScatterAdd", Covered(".scatter_add(")),
    ("Silu", Covered(".silu(")),
    ("SwiGLU", Covered(".swiglu(")),
    ("SwiGLUConcat", Covered(".swiglu_concat(")),
    ("SwiGLUConcatGrad", Covered("Op::SwiGLUConcatGrad")),
    ("GeGLU", Covered(".geglu(")),
    ("GeGLUConcat", Covered(".geglu_concat(")),
    ("GeGLUConcatGrad", Covered("Op::GeGLUConcatGrad")),
    ("SwiGLUGradGate", Covered(".swiglu_grad_gate(")),
    ("SwiGLUGradUp", Covered(".swiglu_grad_up(")),
    ("SiluGrad", Covered(".silu_grad(")),
    ("RmsNorm", Covered(".rms_norm(")),
    ("Embedding", Covered(".embedding(")),
    ("ToF16", Covered(".to_f16(")),
    ("ToBF16", Covered(".to_bf16(")),
    ("FromBF16", Covered(".from_bf16(")),
    ("RoPE", Covered(".rope(")),
    ("RoPEGrad", Covered(".rope_grad(")),
    ("RoPEPositions", Covered(".rope_with_positions(")),
    ("AxialRoPE", Covered(".axial_rope_with_positions(")),
    ("CausalAttention", Covered("Kind::Causal")),
    ("CausalAttentionRoPE", Covered("Kind::Rope")),
    ("BlockCausalAttention", Covered(".block_causal_attention(")),
    ("Gelu", Covered(".gelu(")),
    ("GeluErf", Covered(".gelu_erf(")),
    ("LayerNorm", Covered(".layer_norm(")),
    ("FullAttention", Covered("Kind::Full")),
    ("CrossAttention", Covered("Kind::Cross")),
    ("MultiHeadAttn", Covered("multi_head_attn(")),
    ("MultiHeadAttnGradQ", Covered("Op::MultiHeadAttnGradQ")),
    ("MultiHeadAttnGradK", Covered("Op::MultiHeadAttnGradK")),
    ("MultiHeadAttnGradV", Covered("Op::MultiHeadAttnGradV")),
    ("RmsNormGradW", Covered(".rms_norm_grad_w(")),
    ("RmsNormGradX", Covered(".rms_norm_grad_x(")),
    ("LayerNormGradWB", Covered(".layer_norm_grad_wb(")),
    ("LayerNormGradX", Covered(".layer_norm_grad_x(")),
    ("Conv2d", Covered(".conv2d_hw(")),
    ("MulPerChannel", Covered(".mul_per_channel(")),
    ("AddPerChannel", Covered(".add_per_channel(")),
    ("Conv2dDw", Covered(".conv2d_dw(")),
    ("Conv2dGradInput", Covered(".conv2d_grad_input(")),
    ("Conv2dGradWeight", Covered(".conv2d_grad_weight(")),
    ("MaxPool2d", Covered(".max_pool_2d(")),
    ("MaxPool2dGrad", Covered("Op::MaxPool2dGrad")),
    ("GlobalAvgPool", Covered(".global_avg_pool(")),
    ("GlobalAvgPoolGrad", Covered("Op::GlobalAvgPoolGrad")),
    ("GroupNorm", Covered(".group_norm(")),
    ("WinogradConv2d", Covered("no_winograd = false")),
    ("GroupNormSilu", Covered("Op::GroupNormSilu")),
    ("GroupNormGradInput", Covered(".group_norm_grad_input(")),
    (
        "GroupNormGradWeightBias",
        Covered(".group_norm_grad_weight_bias("),
    ),
    ("Concat", Covered(".concat(")),
    ("SplitA", Covered(".split_a(")),
    ("SplitB", Covered(".split_b(")),
    ("Upsample2x", Covered(".upsample_2x(")),
    ("Upsample2xGrad", Covered(".upsample_2x_grad(")),
    (
        "SlidingWindowAttention",
        Covered(".sliding_window_attention("),
    ),
    ("CacheWrite", Covered(".cache_write(")),
    ("CacheWritePrefix", Covered(".cache_write_prefix(")),
    ("CachedAttention", Covered(".cached_attention(")),
    ("CachedBlockAttention", Covered(".cached_block_attention(")),
    (
        "ChunkedRelativeAttention",
        Covered(".chunked_relative_attention("),
    ),
    ("BiasedAttention", Covered(".biased_attention(")),
    (
        "BiasedCachedAttention",
        Covered(".biased_cached_attention("),
    ),
    ("PrefixLast", Covered(".prefix_last(")),
    (
        "Nop",
        Exempt("a dead node left by fusion; it has no value to compare"),
    ),
];

const SUITE: &[&str] = &[
    include_str!("attention.rs"),
    include_str!("autodiff.rs"),
    include_str!("basic.rs"),
    include_str!("blocks.rs"),
    include_str!("fuzz.rs"),
    include_str!("losses.rs"),
    include_str!("norm.rs"),
    include_str!("primitives.rs"),
    include_str!("regressions.rs"),
    include_str!("smoke.rs"),
    include_str!("vision.rs"),
];

/// Variant names of `pub enum Op`, read from the source.
fn op_variants() -> Vec<String> {
    let source = include_str!("../../src/graph.rs");
    let start = source.find("pub enum Op {").expect("Op enum");
    let body = &source[start..];
    assert!(body.lines().any(|line| line == "}"), "end of Op enum");
    body.lines()
        .take_while(|line| *line != "}")
        .filter_map(|line| {
            let name = line.strip_prefix("    ")?;
            let first = name.chars().next()?;
            if !first.is_ascii_uppercase() {
                return None;
            }
            Some(
                name.split(|c: char| !c.is_ascii_alphanumeric())
                    .next()?
                    .to_string(),
            )
        })
        .collect()
}

#[test]
fn every_op_is_covered() {
    let variants = op_variants();
    assert!(
        variants.len() > 80,
        "parsed only {} variants",
        variants.len()
    );
    let mut problems = Vec::new();
    for variant in &variants {
        match TABLE.iter().find(|entry| entry.0 == variant) {
            None => problems.push(format!("{variant} is not in the coverage table")),
            Some(&(_, Covered(needle))) => {
                if !SUITE.iter().any(|source| source.contains(needle)) {
                    problems.push(format!("{variant}: no test contains {needle:?}"));
                }
            }
            Some(&(_, CoveredAll(needles))) => {
                for needle in needles {
                    if !SUITE.iter().any(|source| source.contains(needle)) {
                        problems.push(format!("{variant}: no test contains {needle:?}"));
                    }
                }
            }
            Some(&(_, Exempt(reason))) => {
                if reason.is_empty() {
                    problems.push(format!("{variant} is exempt without a reason"));
                }
            }
        }
    }
    for (name, _) in TABLE {
        if !variants.iter().any(|v| v == name) {
            problems.push(format!("{name} is listed but is no longer an Op"));
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
