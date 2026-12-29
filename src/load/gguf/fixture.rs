//! Synthetic GGUF models for tests.
//!
//! Building a real file would mean shipping weights; these assemble a
//! [`GgufModel`] in memory instead, with every tensor the architecture
//! implies at the shape it implies, so the builder and the weight loader
//! can be exercised against a complete inventory.

use std::collections::HashMap;

use super::arch::ModelConfig;
use super::graph;
use super::{GgmlType, GgufModel, GgufTensor, GgufValue};

/// A model whose metadata describes `arch` at small but realistic
/// dimensions, and whose tensors are whatever [`ModelConfig`] then implies.
///
/// Values are a cheap deterministic ramp rather than zeros: a zeroed model
/// makes transposes and orderings invisible, so a test could pass on a
/// wrong layout.
pub fn model(arch: &str) -> GgufModel {
    let mut m = GgufModel {
        metadata: super::arch::test_metadata(arch),
        tensors: HashMap::new(),
    };
    // A first pass over metadata alone settles the dimensions; the tensor
    // list then follows from them.
    let config = ModelConfig::from_gguf(&m).expect("fixture metadata describes a known model");
    for (name, dims) in tensor_shapes(&config) {
        let tensor = if name == "rope_freqs.weight" {
            let mut factors = vec![1.0e30; dims[0]];
            factors[..(config.rope_dim / 8) as usize].fill(1.0);
            f32_values_tensor(dims, factors)
        } else if name.ends_with(".layer_output_scale.weight") {
            filled_f32_tensor(dims, 1.0)
        } else {
            f32_tensor(dims)
        };
        m.tensors.insert(name, tensor);
    }
    if config.architecture.uses_per_layer_embeddings() {
        let span = config.num_layers * config.per_layer_embed_size;
        m.tensors.insert(
            "per_layer_token_embd.weight".to_string(),
            f32_tensor(vec![span, config.vocab_size]),
        );
    }
    m
}

/// [`model`], then whatever `edit` does to it before the config is read
/// again. For tests that need one tensor at a different type or shape.
pub fn model_with(arch: &str, edit: impl FnOnce(&mut GgufModel)) -> GgufModel {
    let mut m = model(arch);
    edit(&mut m);
    m
}

/// Set a metadata key on the architecture's own namespace.
pub fn set_arch_key(m: &mut GgufModel, suffix: &str, value: GgufValue) {
    let arch = m
        .architecture()
        .expect("fixture always declares an architecture")
        .to_string();
    m.metadata.insert(format!("{arch}.{suffix}"), value);
}

/// Every tensor the architecture needs, in GGUF's own dimension order
/// (fastest-varying first).
pub fn tensor_shapes(config: &ModelConfig) -> Vec<(String, Vec<usize>)> {
    let hidden = config.hidden_size;
    let mut names = graph::parameter_names(config);
    names.extend(optional_names_present(config));
    names
        .into_iter()
        .map(|name| {
            let layer = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|number| number.parse::<usize>().ok());
            let ffn = layer
                .map(|index| config.layer_ffn_size(index))
                .unwrap_or(config.intermediate_size);
            let head_dim = layer
                .map(|index| config.head_dim_at(index) as usize)
                .unwrap_or(config.head_dim as usize);
            let q_dim = layer
                .map(|index| config.num_heads as usize * config.head_dim_at(index) as usize)
                .unwrap_or_else(|| config.q_dim());
            let kv_dim = layer
                .map(|index| config.kv_dim_at(index))
                .unwrap_or_else(|| config.kv_dim_at(0));
            let dims = match name.rsplit_once('.').map(|(_, last)| last) {
                // Norm weights and biases are one row wide, named by
                // whatever they normalize.
                Some("bias") => vec![bias_width(&name, config)],
                _ if name == "rope_freqs.weight" => vec![(config.rope_dim / 2) as usize],
                _ if name.ends_with(".layer_output_scale.weight") => vec![1],
                _ if name == "per_layer_proj_norm.weight" => {
                    vec![config.per_layer_embed_size]
                }
                _ if name.ends_with("_norm.weight") || name == "output_norm.weight" => {
                    if name.contains("attn_q_norm") || name.contains("attn_k_norm") {
                        vec![head_dim]
                    } else {
                        vec![hidden]
                    }
                }
                _ => match () {
                    _ if name == graph::TOKEN_EMBD => vec![hidden, config.vocab_size],
                    _ if name == graph::OUTPUT => vec![hidden, config.vocab_size],
                    _ if name == graph::PER_LAYER_PROJ => {
                        vec![hidden, config.num_layers * config.per_layer_embed_size]
                    }
                    _ if name.ends_with(".inp_gate.weight") => {
                        vec![hidden, config.per_layer_embed_size]
                    }
                    _ if name.ends_with(".proj.weight") => {
                        vec![config.per_layer_embed_size, hidden]
                    }
                    _ if name.ends_with("attn_q.weight") => vec![hidden, q_dim],
                    _ if name.ends_with("attn_k.weight") => vec![hidden, kv_dim],
                    _ if name.ends_with("attn_v.weight") => vec![hidden, kv_dim],
                    _ if name.ends_with("attn_output.weight") => vec![q_dim, hidden],
                    _ if name.ends_with("ffn_gate.weight") => vec![hidden, ffn],
                    _ if name.ends_with("ffn_up.weight") => vec![hidden, ffn],
                    _ if name.ends_with("ffn_down.weight") => vec![ffn, hidden],
                    _ => unreachable!("fixture has no shape for {name}"),
                },
            };
            (name, dims)
        })
        .collect()
}

fn filled_f32_tensor(dims: Vec<usize>, value: f32) -> GgufTensor {
    let count: usize = dims.iter().product();
    let bytes = (0..count).flat_map(|_| value.to_le_bytes()).collect();
    GgufTensor::new(dims, GgmlType::F32, bytes)
}

fn f32_values_tensor(dims: Vec<usize>, values: Vec<f32>) -> GgufTensor {
    assert_eq!(dims.iter().product::<usize>(), values.len());
    let bytes = values.into_iter().flat_map(f32::to_le_bytes).collect();
    GgufTensor::new(dims, GgmlType::F32, bytes)
}

/// The optional tensors a representative GGUF file of this architecture carries.
///
/// Not simply every optional name: Qwen2 biases Q, K and V but leaves the
/// attention output unbiased, and Gemma4's layer-output scale is optional.
/// A fixture that invented a bias would hide exactly the mismatch that
/// broke real Qwen2 files.
fn optional_names_present(config: &ModelConfig) -> Vec<String> {
    let arch = config.architecture;
    let mut names = Vec::new();
    for layer in 0..config.num_layers {
        let p = format!("blk.{layer}");
        if matches!(
            arch,
            super::arch::Architecture::Qwen2 | super::arch::Architecture::Phi2
        ) {
            for part in ["attn_q", "attn_k", "attn_v"] {
                names.push(format!("{p}.{part}.bias"));
            }
        }
        if arch == super::arch::Architecture::Phi2 {
            names.push(format!("{p}.attn_output.bias"));
            names.push(format!("{p}.ffn_up.bias"));
            names.push(format!("{p}.ffn_down.bias"));
        }
        if arch.scales_block_outputs() {
            names.push(format!("{p}.layer_output_scale.weight"));
        }
    }
    names
}

fn bias_width(name: &str, config: &ModelConfig) -> usize {
    if name.ends_with("attn_q.bias") {
        config.q_dim()
    } else if name.ends_with("attn_k.bias") || name.ends_with("attn_v.bias") {
        config.kv_dim_at(0)
    } else if name.ends_with("ffn_up.bias") {
        config.intermediate_size
    } else {
        config.hidden_size
    }
}

/// An f32 tensor of `dims`, filled with a bounded deterministic ramp.
pub fn f32_tensor(dims: Vec<usize>) -> GgufTensor {
    salted_f32_tensor(dims, 0)
}

/// An f32 tensor of `dims` filled with a bounded deterministic ramp keyed by
/// `salt`, so distinct weights do not accidentally share values.
pub fn salted_f32_tensor(dims: Vec<usize>, salt: usize) -> GgufTensor {
    let count: usize = dims.iter().product();
    let vals: Vec<f32> = (0..count)
        .map(|i| (((i * 37 + salt * 101) % 211) as f32 / 211.0 - 0.5) * 0.5)
        .collect();
    f32_values_tensor(dims, vals)
}

/// A Gemma 4 MoE (`26B-A4B`-shaped) fixture built on [`model`] with PLE
/// disabled, `k_eq_v` on the global layer (no `blk.1.attn_v.weight`), and
/// either fused `ffn_gate_up_exps` or separate `ffn_gate_exps` + `ffn_up_exps`
/// carrying the exact same canonical weights.
pub fn gemma4_moe(fused_gate_up: bool) -> GgufModel {
    let mut m = model("gemma4");
    set_arch_key(
        &mut m,
        "embedding_length_per_layer_input",
        GgufValue::U32(0),
    );
    m.tensors.retain(|k, _| {
        !k.starts_with("per_layer_")
            && !k.ends_with(".inp_gate.weight")
            && !k.ends_with(".proj.weight")
            && !k.ends_with(".post_norm.weight")
    });
    let (n_expert, n_used, ffn_exp) = (8usize, 2usize, 32usize);
    set_arch_key(&mut m, "expert_count", GgufValue::U32(n_expert as u32));
    set_arch_key(&mut m, "expert_used_count", GgufValue::U32(n_used as u32));
    set_arch_key(
        &mut m,
        "expert_feed_forward_length",
        GgufValue::Array(vec![
            GgufValue::U32(ffn_exp as u32),
            GgufValue::U32(ffn_exp as u32),
        ]),
    );
    let h = ModelConfig::from_gguf(&m).unwrap().hidden_size;
    for l in 0..2 {
        let p = format!("blk.{l}");
        m.tensors.insert(
            format!("{p}.pre_ffw_norm_2.weight"),
            salted_f32_tensor(vec![h], 10 + l),
        );
        m.tensors.insert(
            format!("{p}.post_ffw_norm_1.weight"),
            salted_f32_tensor(vec![h], 20 + l),
        );
        m.tensors.insert(
            format!("{p}.post_ffw_norm_2.weight"),
            salted_f32_tensor(vec![h], 30 + l),
        );
        m.tensors.insert(
            format!("{p}.ffn_gate_inp.weight"),
            salted_f32_tensor(vec![h, n_expert], 40 + l),
        );
        // Stronger router scale so `1/sqrt(H)` moves router softmax noticeably.
        let r_scale: Vec<f32> = (0..h)
            .map(|i| 2.0 + (((i * 19 + l * 7) % 13) as f32) * 0.25)
            .collect();
        m.tensors.insert(
            format!("{p}.ffn_gate_inp.scale"),
            f32_values_tensor(vec![h], r_scale),
        );
        let d_scale: Vec<f32> = (0..n_expert)
            .map(|e| 0.6 + (e as f32) * 0.15 + (l as f32) * 0.05)
            .collect();
        m.tensors.insert(
            format!("{p}.ffn_down_exps.scale"),
            f32_values_tensor(vec![n_expert], d_scale),
        );
        let gu_vals: Vec<f32> = (0..h * 2 * ffn_exp * n_expert)
            .map(|i| (((i * 37 + (50 + l) * 101) % 211) as f32 / 211.0 - 0.5) * 0.5)
            .collect();
        if fused_gate_up {
            m.tensors.insert(
                format!("{p}.ffn_gate_up_exps.weight"),
                f32_values_tensor(vec![h, 2 * ffn_exp, n_expert], gu_vals),
            );
        } else {
            let (stride, half) = (h * 2 * ffn_exp, h * ffn_exp);
            let mut gate = Vec::with_capacity(half * n_expert);
            let mut up = Vec::with_capacity(half * n_expert);
            for e in 0..n_expert {
                gate.extend_from_slice(&gu_vals[e * stride..e * stride + half]);
                up.extend_from_slice(&gu_vals[e * stride + half..(e + 1) * stride]);
            }
            m.tensors.insert(
                format!("{p}.ffn_gate_exps.weight"),
                f32_values_tensor(vec![h, ffn_exp, n_expert], gate),
            );
            m.tensors.insert(
                format!("{p}.ffn_up_exps.weight"),
                f32_values_tensor(vec![h, ffn_exp, n_expert], up),
            );
        }
        m.tensors.insert(
            format!("{p}.ffn_down_exps.weight"),
            salted_f32_tensor(vec![ffn_exp, h, n_expert], 60 + l),
        );
    }
    m
}
