//! The graph a GGUF file implies.
//!
//! GGUF stores no operations, only a description — an architecture name and
//! a set of dimensions — plus tensors named by a convention
//! (`blk.0.attn_q.weight`). This module turns that description into a
//! [`Graph`], declaring each parameter under the file's own tensor name and
//! in the dtype the file already stores it in, so [`super::weights`] can
//! hand the bytes over without converting them.
//!
//! # One graph for prefill and decode
//!
//! The graph takes a *block* of `block_size` token slots, of which the first
//! `valid` are real, starting at absolute position `position`. Three inputs
//! carry that:
//!
//! | input | type | meaning |
//! |-------|------|---------|
//! | `token_ids` | `[block_size]` u32 | the block's tokens, unused slots arbitrary |
//! | `position`  | `[1]` u32 | absolute position of row 0 |
//! | `valid`     | `[1]` u32 | how many rows are real |
//!
//! Row `i` is at absolute position `position + i`, which is what
//! [`Graph::rope_dynamic_offset`] and [`Graph::cached_block_attention`] both
//! assume, so one shape serves a whole prompt (`valid = prompt_len`) and a
//! single decode step (`valid = 1`) alike. The K/V caches live in the
//! session as parameters and [`Graph::cache_write_prefix`] updates them in
//! place, so nothing round-trips through the host between steps.
//!
//! Only the last valid row can predict the next token, so
//! [`Graph::prefix_last`] narrows the residual to one row *before* the output
//! head. The head is the widest matmul in the model — `hidden × vocab` — and
//! this way it runs once per step rather than `block_size` times.
//!
//! # Where a parameter's bytes come from
//!
//! A parameter is usually a tensor of its own, but not always: Phi packs Q,
//! K and V into one `attn_qkv.weight`, and Phi3 packs the feed-forward gate
//! and up into one double-width `ffn_up.weight`. `source_of` resolves a
//! parameter name to the tensor and row range backing it, and both this
//! module and [`super::weights`] go through it, so the shape a parameter is
//! declared with and the bytes it is filled from cannot disagree.
//!
//! Biases are *optional*. GGUF families are inconsistent about them in ways
//! not worth a variant each — Qwen2 biases Q, K and V but leaves the
//! attention output unbiased — and an absent bias is a zero bias, which is
//! the graph without the add.
//!
//! # What is refused
//!
//! An architecture whose graph cannot be expressed exactly is rejected by
//! name rather than approximated, because a decoder that is subtly wrong
//! still emits fluent text and gives nothing to debug against. Two such
//! limits exist today, both in the ops rather than here:
//!
//! - **Partial RoPE** (`rope.dimension_count < head_dim`, as Phi2 uses)
//!   would need to rotate part of each head and leave the rest, which needs
//!   a strided split the IR has no op for.
//! - **Attention logit softcapping** (Gemma2's `attn_logit_softcapping`) has
//!   no parameter on the cached attention ops. *Final* logit softcapping is
//!   supported, being expressible after the head.

use std::collections::HashSet;

use crate::graph::{DType, Graph, NodeId, Op};

use super::arch::{Architecture, ModelConfig};
use super::{GgmlType, GgufError, GgufModel};

/// The graph's interface: what to read out, and what the caller must set.
///
/// Returned by [`build`]. The caller marks [`Self::outputs`] on the graph;
/// the individual node lists are kept so a caller that wants the caches at
/// different output indices can arrange its own.
#[derive(Clone, Debug)]
pub struct ModelGraph {
    /// Logits for the last valid row, `[1, vocab_size]`; under
    /// [`BuildOptions::greedy`], the id of their largest entry, `[1, 1]`.
    pub logits: NodeId,
    /// Per-layer key caches after this block's write: `[max_seq_len, kv_dim]`
    /// by default, or `[(window + shared_block_size - 1).min(max_seq_len), kv_dim]`
    /// on windowed layers when [`BuildOptions::shared_block_size`] is `Some`.
    pub k_caches: Vec<NodeId>,
    /// Per-layer value caches after this block's write.
    pub v_caches: Vec<NodeId>,
    /// Token slots per step.
    pub block_size: usize,
    /// Cache depth — the longest sequence this graph can attend over.
    pub max_seq_len: usize,
}

impl ModelGraph {
    /// Graph outputs in the order [`super::weights`] and
    /// [`super::generate`] expect: logits, then every key cache, then every
    /// value cache.
    pub fn outputs(&self) -> Vec<NodeId> {
        let mut out = Vec::with_capacity(1 + self.k_caches.len() + self.v_caches.len());
        out.push(self.logits);
        out.extend_from_slice(&self.k_caches);
        out.extend_from_slice(&self.v_caches);
        out
    }

    /// The parameter name of layer `layer`'s key cache.
    pub fn k_cache_name(layer: usize) -> String {
        format!("cache.{layer}.k")
    }

    /// The parameter name of layer `layer`'s value cache.
    pub fn v_cache_name(layer: usize) -> String {
        format!("cache.{layer}.v")
    }
}

/// Options for [`build_with_options`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildOptions {
    /// Store KV caches as portable packed-u32 f16 (`pack2x16float` /
    /// `unpack2x16float`). Defaults to `false` (F32).
    pub f16_kv_cache: bool,
    /// End the graph in `argmax_inner`, so output 0 is `[1, 1]` holding the
    /// winning token id (as `f32`) rather than `[1, vocab_size]` logits. A
    /// greedy decoder then reads 4 bytes back per step, not the whole
    /// vocabulary. Defaults to `false`.
    pub greedy: bool,
    /// Opt into ring-buffered sliding-window KV caches sized for the largest
    /// write block sharing this graph's caches (e.g., `Some(prefill_block)`
    /// when prefill and decode alias one cache).
    ///
    /// When `None` (the default), every KV cache keeps the full linear
    /// `[max_seq_len, kv_dim]` shape so direct callers of [`build`] that share
    /// caches across arbitrary block sizes remain compatible. When `Some(b)`,
    /// windowed layers whose caches are read only by windowed layers allocate
    /// `(window_size + b.max(block_size) - 1).min(max_seq_len)` rows.
    pub shared_block_size: Option<usize>,
}

/// Build the decoder `config` describes into `g`.
///
/// `block_size` is how many token slots one step consumes and `max_seq_len`
/// how far back attention can reach; the latter bounds the KV cache and so
/// the session's memory.
///
/// Parameters are declared under GGUF's own tensor names and in the dtype
/// `model` stores each one in, which is why the file is a parameter here:
/// the graph is a reading of it, not a template it is poured into.
pub fn build(
    g: &mut Graph,
    model: &GgufModel,
    config: &ModelConfig,
    block_size: usize,
    max_seq_len: usize,
) -> Result<ModelGraph, GgufError> {
    build_with_options(
        g,
        model,
        config,
        block_size,
        max_seq_len,
        BuildOptions::default(),
    )
}

/// [`build`] with the KV cache storage and the output chosen by `options`.
pub fn build_with_options(
    g: &mut Graph,
    model: &GgufModel,
    config: &ModelConfig,
    block_size: usize,
    max_seq_len: usize,
    options: BuildOptions,
) -> Result<ModelGraph, GgufError> {
    let f16_kv_cache = options.f16_kv_cache;
    check_expressible(model, config)?;
    if block_size == 0 {
        return Err(GgufError::BadMetadata("block_size must be > 0".into()));
    }
    if max_seq_len == 0 {
        return Err(GgufError::BadMetadata("max_seq_len must be > 0".into()));
    }
    if f16_kv_cache {
        for layer in 0..config.num_layers {
            let head_dim = config.head_dim_at(layer);
            if !head_dim.is_multiple_of(2) {
                return Err(GgufError::BadMetadata(format!(
                    "f16_kv_cache requires even head_dim, got {head_dim} at layer {layer}"
                )));
            }
        }
    }

    let arch = config.architecture;
    let hidden = config.hidden_size;
    let eps = config.norm_eps;

    let token_ids = g.input_u32("token_ids", &[block_size]);
    let position = g.input_u32("position", &[1]);
    let valid = g.input_u32("valid", &[1]);

    // A Q8_0 or Q6_K table keeps its blocks: they run along `hidden`, so
    // the table is a [hidden, vocab] matmul weight that a tied head
    // multiplies by directly. Any other table is declared f16 whatever the
    // file stores, because the gather has no other block variant, and
    // because a tied head reads it through `matmul_bt`, where block formats
    // would run along N rather than K. f16 serves both and halves the bytes
    // per row.
    let packed_table = model.tensors.get(TOKEN_EMBD).and_then(kept_table_type);
    let (embed, mut x) = match packed_table {
        Some(GgmlType::Q8_0) => {
            let embed = g.parameter_q8(TOKEN_EMBD, &[hidden, config.vocab_size]);
            (embed, g.embedding_q8(token_ids, embed))
        }
        Some(GgmlType::Q6K) => {
            let embed = g.parameter_q6k(TOKEN_EMBD, &[hidden, config.vocab_size]);
            (embed, g.embedding_q6k(token_ids, embed))
        }
        _ => {
            let embed = g.parameter_f16(TOKEN_EMBD, &[config.vocab_size, hidden]);
            (embed, g.embedding_f16(token_ids, embed))
        }
    };

    // Gemma scales the embedding by sqrt(n_embd) on the way in. It is a
    // constant factor, so it folds into the graph rather than the weights —
    // the table is shared with the output head, which must not see it.
    if arch.scales_embeddings() {
        x = g.scale(x, (hidden as f32).sqrt());
    }

    // Gemma4's per-layer embeddings: every block projects the residual
    // through one wide projection into all layers' PLE rows, normed per
    // row, and adds the token's gathered per-layer embedding — the latter
    // read on the host, since the table is block-quantized and the gather
    // has no quantized variant.
    // Token-major rows: row (t, l) is token t's layer-l PLE row, which is
    // what a one-hot matmul over the row axis selects from later.
    let ple_rows = config.num_layers * block_size;
    let ple = if config.has_per_layer_embeddings() {
        let ple_size = config.per_layer_embed_size;
        let table = require_tensor(model, "per_layer_token_embd.weight")?;
        let expected_ple_width = config.num_layers * ple_size;
        if table.dims.as_slice() != [expected_ple_width, config.vocab_size] {
            return Err(GgufError::BadShape(format!(
                "`per_layer_token_embd.weight` has shape {:?}, expected GGUF dimensions [{expected_ple_width}, {}]",
                table.dims, config.vocab_size
            )));
        }
        let w_proj = projection(
            g,
            model,
            config,
            PER_LAYER_PROJ,
            &[hidden, config.num_layers * ple_size],
        )?;
        let proj_norm_name = "per_layer_proj_norm.weight";
        check_vector(
            proj_norm_name,
            require_tensor(model, proj_norm_name)?,
            ple_size,
        )?;
        let proj_norm = g.parameter(proj_norm_name, &[ple_size]);
        let layered = project(g, x, w_proj);
        let layered = g.scale(layered, 1.0 / (hidden as f32).sqrt());
        let layered = g.reshape(layered, &[ple_rows, ple_size]);
        let layered = g.rms_norm(layered, proj_norm, eps);
        let ple_in = g.input("ple", &[ple_rows, ple_size]);
        let layered = g.add(layered, ple_in);
        Some(g.scale(layered, 1.0 / 2.0f32.sqrt()))
    } else if model.tensors.contains_key("per_layer_token_embd.weight")
        || model.tensors.contains_key(PER_LAYER_PROJ)
        || model.tensors.contains_key("per_layer_proj_norm.weight")
    {
        return Err(GgufError::BadMetadata(
            "the file carries per-layer embedding tensors but embedding_length_per_layer_input is absent or zero"
                .to_string(),
        ));
    } else {
        None
    };
    let rope_factors = if arch.uses_rope_factors() {
        Some(g.parameter("rope_freqs.weight", &[(config.rope_dim / 2) as usize]))
    } else {
        None
    };

    let mut k_caches = Vec::with_capacity(config.num_layers);
    let mut v_caches = Vec::with_capacity(config.num_layers);
    let mut k_updated: Vec<Option<NodeId>> = vec![None; config.num_layers];
    let mut v_updated: Vec<Option<NodeId>> = vec![None; config.num_layers];

    for layer in 0..config.num_layers {
        let p = format!("blk.{layer}");
        let head_dim = config.head_dim_at(layer);
        let kv_dim = config.kv_dim_at(layer);
        let q_dim = config.num_heads as usize * head_dim as usize;

        let normed = norm(g, model, config, &format!("{p}.attn_norm"), x, eps)?;

        // Phi2 feeds one normed input to attention and feed-forward
        // together; everything else re-norms between them.
        let attn_in = normed;

        let q = projection(
            g,
            model,
            config,
            &format!("{p}.attn_q.weight"),
            &[hidden, q_dim],
        )?;
        let mut q = project(g, attn_in, q);

        // Optional rather than gated on the architecture: Qwen2 biases Q,
        // K and V but not the attention output, and requiring all four
        // would fail on every real Qwen2 file. K/V biases apply where the
        // projections exist; a shared-KV layer has none of either.
        q = optional_bias(g, model, &format!("{p}.attn_q.bias"), q, q_dim)?;

        // Qwen3 norms each head of Q and K before the rotation. The weight
        // is one head wide and shared across heads, which is exactly what
        // rms_norm over a [rows*heads, head_dim] view does.
        if arch.qk_norm() {
            q = per_head_norm(
                g,
                model,
                &format!("{p}.attn_q_norm.weight"),
                q,
                block_size,
                config.num_heads,
                head_dim,
                eps,
            )?;
        }

        // Row i sits at absolute position `position + i`, which is the
        // offset form's own rule, so one call covers a whole prompt block
        // and a single decode step alike.
        // Gemma3 rotates its local layers with a smaller base than its
        // global ones, so the base is read per layer rather than once.
        let layer_theta = config.layer_rope_theta(layer);
        let freqs = if config.layer_is_windowed(layer) {
            None
        } else {
            rope_factors
        };
        let q = match freqs {
            Some(freqs) => g.rope_dynamic_offset_factors(q, layer_theta, position, head_dim, freqs),
            None => g.rope_dynamic_offset(q, layer_theta, position, head_dim),
        };
        // CachedBlockAttention applies the conventional 1/sqrt(head_dim)
        // score scale internally. Gemma4 deliberately uses a unit attention
        // scale, so compensate on Q before entering the primitive.
        let q = if arch.uses_unit_attention_scale() {
            g.scale(q, (head_dim as f32).sqrt())
        } else {
            q
        };

        // Layers sharing a KV cache have no K/V projections and no cache
        // write: their attention reads the owning layer's cache, written
        // earlier in the same block.
        let source = config.kv_source(layer);
        let (k_written, v_written) = if source == layer {
            let w_k = projection(
                g,
                model,
                config,
                &format!("{p}.attn_k.weight"),
                &[hidden, kv_dim],
            )?;
            let mut k = project(g, attn_in, w_k);
            // Gemma 4 global (non-windowed) layers can omit `attn_v.weight`
            // and share the pre-norm K projection output as V (`k_eq_v`),
            // while still applying Gemma 4's unit-weight RMSNorm to V below.
            let v_name = format!("{p}.attn_v.weight");
            let mut v = if arch == Architecture::Gemma4
                && !config.layer_is_windowed(layer)
                && !model.tensors.contains_key(&v_name)
            {
                k
            } else {
                let w_v = projection(g, model, config, &v_name, &[hidden, kv_dim])?;
                project(g, attn_in, w_v)
            };
            if arch.qk_norm() {
                k = per_head_norm(
                    g,
                    model,
                    &format!("{p}.attn_k_norm.weight"),
                    k,
                    block_size,
                    config.num_kv_heads_at(layer),
                    head_dim,
                    eps,
                )?;
            }
            if arch.norms_values() {
                // Gemma4 norms V with an all-ones weight — the same
                // head-wide rsqrt as Q and K, but no learned scale.
                let ones = g.constant(vec![1.0; head_dim as usize], &[head_dim as usize]);
                let wide = g.reshape(
                    v,
                    &[
                        block_size * config.num_kv_heads_at(layer) as usize,
                        head_dim as usize,
                    ],
                );
                let normed = g.rms_norm(wide, ones, eps);
                v = g.reshape(normed, &[block_size, kv_dim]);
            }
            let k = match freqs {
                Some(freqs) => {
                    g.rope_dynamic_offset_factors(k, layer_theta, position, head_dim, freqs)
                }
                None => g.rope_dynamic_offset(k, layer_theta, position, head_dim),
            };
            let owner_all_windowed = config.layer_is_windowed(source)
                && config.sliding_window.is_some_and(|w| w > 0)
                && (0..config.num_layers)
                    .all(|l| config.kv_source(l) != source || config.layer_is_windowed(l));
            let cache_rows = match options.shared_block_size {
                Some(shared) if owner_all_windowed => {
                    let write_block = shared.max(block_size);
                    (config.sliding_window.unwrap() + write_block - 1).min(max_seq_len)
                }
                _ => max_seq_len,
            };
            let use_ring = owner_all_windowed && cache_rows < max_seq_len;
            let k_cache = if f16_kv_cache {
                g.parameter_f16(&ModelGraph::k_cache_name(layer), &[cache_rows, kv_dim])
            } else {
                g.parameter(&ModelGraph::k_cache_name(layer), &[cache_rows, kv_dim])
            };
            let v_cache = if f16_kv_cache {
                g.parameter_f16(&ModelGraph::v_cache_name(layer), &[cache_rows, kv_dim])
            } else {
                g.parameter(&ModelGraph::v_cache_name(layer), &[cache_rows, kv_dim])
            };
            // Only the valid rows enter the cache, and attention must read
            // the *written* caches: with no data dependency the scheduler
            // may order this block's write after the attention that should
            // see it.
            let (k_written, v_cache_w) = if use_ring {
                (
                    g.cache_write_prefix_ring(k, k_cache, position, valid),
                    g.cache_write_prefix_ring(v, v_cache, position, valid),
                )
            } else {
                (
                    g.cache_write_prefix(k, k_cache, position, valid),
                    g.cache_write_prefix(v, v_cache, position, valid),
                )
            };
            (k_written, Some(v_cache_w))
        } else {
            (
                k_updated[source].expect("a shared layer's source is always earlier"),
                None,
            )
        };

        let v_written = match v_written {
            Some(w) => w,
            None => v_updated[source].expect("a shared layer's source is always earlier"),
        };

        // `window_size = 0` is the op's spelling of "attend to the whole
        // prefix"; Gemma2 alternates, so the layer index decides.
        let window = if config.layer_is_windowed(layer) {
            config.sliding_window.unwrap_or(0) as u32
        } else {
            0
        };
        let is_ring = g.node(k_written).ty.shape[0] < max_seq_len;
        let attn = if is_ring {
            g.cached_block_attention_ring(
                q,
                k_written,
                v_written,
                position,
                valid,
                config.num_heads,
                config.num_kv_heads_at(layer),
                head_dim,
                window,
            )
        } else {
            g.cached_block_attention(
                q,
                k_written,
                v_written,
                position,
                valid,
                config.num_heads,
                config.num_kv_heads_at(layer),
                head_dim,
                window,
            )
        };

        k_updated[layer] = Some(k_written);
        v_updated[layer] = Some(v_written);
        if source == layer {
            k_caches.push(k_written);
            v_caches.push(v_written);
        }

        let wo = projection(
            g,
            model,
            config,
            &format!("{p}.attn_output.weight"),
            &[q_dim, hidden],
        )?;
        let mut attn_out = project(g, attn, wo);
        attn_out = optional_bias(g, model, &format!("{p}.attn_output.bias"), attn_out, hidden)?;
        // Gemma2 norms each block's output before it rejoins the residual.
        if arch.post_block_norms() {
            attn_out = norm(
                g,
                model,
                config,
                &format!("{p}.post_attention_norm"),
                attn_out,
                eps,
            )?;
        }

        if arch.parallel_residual() {
            // Attention and feed-forward read the same normed input and
            // both add into the residual, rather than composing.
            let ffn_out = feed_forward(g, model, config, &p, attn_in, block_size)?;
            let both = g.add(attn_out, ffn_out);
            x = g.add(x, both);
        } else if arch == Architecture::Gemma4
            && config.is_moe()
            && model
                .tensors
                .contains_key(&format!("{p}.ffn_gate_inp.weight"))
        {
            x = g.add(x, attn_out);
            let ffn_out = gemma4_moe_feed_forward(g, model, config, &p, layer, x, block_size, eps)?;
            x = g.add(x, ffn_out);
        } else {
            x = g.add(x, attn_out);
            let ffn_in = norm(g, model, config, &format!("{p}.ffn_norm"), x, eps)?;
            let mut ffn_out = feed_forward(g, model, config, &p, ffn_in, block_size)?;
            if arch.post_block_norms() {
                ffn_out = norm(
                    g,
                    model,
                    config,
                    &format!("{p}.post_ffw_norm"),
                    ffn_out,
                    eps,
                )?;
            }
            x = g.add(x, ffn_out);
        }

        // Gemma4's per-layer embedding mixing: the block gates its own
        // output against the layer's PLE row, projects, normed, and adds.
        if let Some(ple) = ple {
            let ple_size = config.per_layer_embed_size;
            let w_gate = projection(
                g,
                model,
                config,
                &format!("{p}.inp_gate.weight"),
                &[hidden, ple_size],
            )?;
            let w_proj = projection(
                g,
                model,
                config,
                &format!("{p}.proj.weight"),
                &[ple_size, hidden],
            )?;
            let post_name = format!("{p}.post_norm.weight");
            check_vector(&post_name, require_tensor(model, &post_name)?, hidden)?;
            let post = g.parameter(&post_name, &[hidden]);

            // The table is token-major, so token `t`'s row for this layer
            // is `t * num_layers + layer`: a gather, exact and free of the
            // zeros a one-hot product multiplied (a [block, layers * block]
            // constant per layer, 2.75 MB each at a 128-token block).
            let rows: Vec<u32> = (0..block_size)
                .map(|t| (t * config.num_layers + layer) as u32)
                .collect();
            let rows = g.constant_u32(&rows, &[block_size]);
            let ple_layer = g.embedding(rows, ple);

            let gated = project(g, x, w_gate);
            let gated = g.gelu(gated);
            let mixed = g.mul(gated, ple_layer);
            let mixed = project(g, mixed, w_proj);
            let mixed = g.rms_norm(mixed, post, eps);
            x = g.add(x, mixed);
        }
        if arch.scales_block_outputs() {
            let name = format!("{p}.layer_output_scale.weight");
            if let Some(tensor) = model.tensors.get(&name) {
                check_vector(&name, tensor, 1)?;
                let scale = tensor.to_f32()?;
                x = g.scale(x, scale[0]);
            }
        }
    }

    let x = norm(g, model, config, OUTPUT_NORM, x, eps)?;

    // An expert tensor the graph never read means the file is not the model
    // built here.
    let read: HashSet<&str> = g
        .nodes()
        .iter()
        .filter_map(|node| match node.op {
            Op::Parameter { ref name } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    if let Some(name) = model
        .tensors
        .keys()
        .filter(|name| is_expert_tensor(name) && !read.contains(name.as_str()))
        .min()
    {
        return Err(GgufError::UnsupportedArchitecture(format!(
            "{arch}: expert tensor `{name}` has no graph path"
        )));
    }

    // Narrow to the one row that can predict the next token before the
    // output head, the widest matmul in the model, rather than after.
    let last = g.prefix_last(x, valid);

    let mut logits = if config.tie_word_embeddings && packed_table.is_some() {
        g.matmul(last, embed)
    } else if config.tie_word_embeddings {
        // The table is [vocab, hidden] and `matmul_bt` wants B as [N, K],
        // which is the same orientation — no transposed copy is needed.
        g.matmul_bt(last, embed)
    } else {
        let head = projection(g, model, config, OUTPUT, &[hidden, config.vocab_size])?;
        project(g, last, head)
    };

    if options.greedy {
        // The softcap (`cap * tanh(x / cap)`, `cap > 0`) never reverses two
        // logits. It can only tie them, where `tanh` rounds to the same F32,
        // and then this still picks the larger one.
        logits = g.argmax_inner(logits);
    } else if let Some(cap) = config.final_logit_softcap {
        logits = softcap(g, logits, cap);
    }

    Ok(ModelGraph {
        logits,
        k_caches,
        v_caches,
        block_size,
        max_seq_len,
    })
}

/// The block type the [`TOKEN_EMBD`] tensor keeps (Q8_0 or Q6_K), or `None`
/// when it becomes f16. [`super::weights`] reads this too, so the loader
/// uploads the form the graph declared.
pub(super) fn kept_table_type(tensor: &super::GgufTensor) -> Option<GgmlType> {
    let block = match tensor.ggml_type {
        GgmlType::Q8_0 => 32,
        GgmlType::Q6K => 256,
        _ => return None,
    };
    tensor.dims[0]
        .is_multiple_of(block)
        .then_some(tensor.ggml_type)
}

/// The embedding table's tensor name, which is also the tied output head.
pub const TOKEN_EMBD: &str = "token_embd.weight";
/// The final norm before the output head.
pub const OUTPUT_NORM: &str = "output_norm";
/// The output head, absent when the model ties it to [`TOKEN_EMBD`].
pub const OUTPUT: &str = "output.weight";
/// The per-layer embedding projection: all layers' PLE rows in one wide
/// output, which each block normed per row and added the gathered table
/// row onto.
pub const PER_LAYER_PROJ: &str = "per_layer_model_proj.weight";

/// Reject what the ops cannot express, naming the reason.
fn check_expressible(model: &GgufModel, config: &ModelConfig) -> Result<(), GgufError> {
    if config.rope_dim != config.head_dim {
        return Err(GgufError::UnsupportedArchitecture(format!(
            "{}: rope.dimension_count {} is narrower than the {}-wide head, and \
             rotating part of a head needs a strided split with no op behind it",
            config.architecture, config.rope_dim, config.head_dim
        )));
    }
    if !config.head_dim.is_multiple_of(2) {
        return Err(GgufError::UnsupportedArchitecture(format!(
            "{}: RoPE needs an even head width, got {}",
            config.architecture, config.head_dim
        )));
    }
    if config.head_dim > 512 {
        return Err(GgufError::UnsupportedArchitecture(format!(
            "{}: cached attention supports heads up to 512 wide, got {}",
            config.architecture, config.head_dim
        )));
    }
    for layer in 0..config.num_layers {
        let head_dim = config.head_dim_at(layer);
        if !head_dim.is_multiple_of(2) {
            return Err(GgufError::UnsupportedArchitecture(format!(
                "{}: RoPE needs an even head width at layer {layer}, got {head_dim}",
                config.architecture
            )));
        }
        if head_dim > 512 {
            return Err(GgufError::UnsupportedArchitecture(format!(
                "{}: cached attention supports heads up to 512 wide, got {head_dim} at layer {layer}",
                config.architecture
            )));
        }
        let rope_dim = config.rope_dim_at(layer);
        if rope_dim != head_dim {
            return Err(GgufError::UnsupportedArchitecture(format!(
                "{}: RoPE rotates {rope_dim} dimensions of the {head_dim}-wide head at layer {layer}; this graph requires whole-head rotation",
                config.architecture
            )));
        }
    }
    if config.attn_logit_softcap.is_some() {
        return Err(GgufError::UnsupportedArchitecture(format!(
            "{}: attn_logit_softcapping has no parameter on the cached attention \
             ops, and dropping it would change every attention distribution",
            config.architecture
        )));
    }
    // Position scaling changes the angle at every position, so reading the
    // base and ignoring the scheme loads a different model that still
    // produces fluent text. Refuse rather than approximate.
    if let Some(ref scaling) = config.rope_scaling {
        return Err(GgufError::UnsupportedArchitecture(format!(
            "{}: the file declares RoPE scaling ({scaling}), which the graph \
             has no op for — it emits base-theta rotation only, so honouring \
             the base alone would rotate every position wrongly",
            config.architecture
        )));
    }
    if config.architecture.uses_rope_factors() {
        // Gemma4's file-wide factors encode proportional RoPE on full-
        // attention layers. Those layers require exactly this tensor.
        let name = "rope_freqs.weight";
        let tensor = model
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::MissingTensor(format!("the file has no `{name}`")))?;
        let freqs = tensor.to_f32()?;
        let expected = (config.rope_dim / 2) as usize;
        if tensor.dims.as_slice() != [expected] || freqs.len() != expected {
            return Err(GgufError::BadShape(format!(
                "{name} has shape {:?}, expected [{expected}] for the {}-wide full-attention head",
                tensor.dims, config.rope_dim
            )));
        }
        for (i, &f) in freqs.iter().enumerate() {
            if !f.is_finite() || f <= 0.0 {
                return Err(GgufError::BadMetadata(format!(
                    "{name} pair {i} carries {f}, which is not a rope divisor"
                )));
            }
        }
        if let Some(extra) = model.tensors.keys().find(|candidate| {
            candidate.as_str() != name
                && (candidate.contains("rope_freqs") || candidate.contains("rope_factors"))
        }) {
            return Err(GgufError::UnsupportedArchitecture(format!(
                "{}: the extra RoPE correction `{extra}` has no graph path",
                config.architecture
            )));
        }
    } else if let Some(name) = rope_factor_tensor(model) {
        return Err(GgufError::UnsupportedArchitecture(format!(
            "{}: the file carries `{name}`, a per-frequency RoPE correction \
             that the graph cannot apply; dropping it would rotate long \
             positions wrongly",
            config.architecture
        )));
    }
    let supports_moe = config.architecture == Architecture::Gemma4 && config.is_moe();
    if supports_moe {
        if config.expert_used_count > config.expert_count || config.expert_used_count > 32 {
            return Err(GgufError::BadMetadata(format!(
                "expert_used_count {} is invalid for expert_count {} (max top-k is 32)",
                config.expert_used_count, config.expert_count
            )));
        }
    } else {
        for key in ["expert_count", "expert_used_count"] {
            if let Some(value) = model.arch_key(key) {
                let count = value.as_u64().ok_or_else(|| {
                    GgufError::BadMetadata(format!("{key} is not an unsigned integer: {value:?}"))
                })?;
                if count > 0 {
                    return Err(GgufError::UnsupportedArchitecture(format!(
                        "{}: MoE metadata `{key} = {count}` has no graph path",
                        config.architecture
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Whether `name` is a mixture-of-experts tensor.
fn is_expert_tensor(name: &str) -> bool {
    name.contains(".experts.") || name.contains("ffn_gate_inp") || name.contains("_exps")
}

/// The name of a RoPE correction tensor, if the file carries one.
///
/// Llama 3.1 writes `rope_freqs.weight` and Phi3's long-context variants
/// write per-layer `rope_factors_long` / `rope_factors_short`. Upstream
/// passes these into `ggml_rope_ext`; there is nowhere to put them here,
/// and a file that ships them is not a plain-RoPE model however ordinary
/// its architecture name looks. Gemma4's `rope_freqs.weight` is handled
/// separately because its factors encode proportional RoPE on full layers.
fn rope_factor_tensor<'a>(model: &'a GgufModel) -> Option<&'a str> {
    let mut found: Option<&str> = None;
    for name in model.tensors.keys() {
        if name.contains("rope_freqs") || name.contains("rope_factors") {
            // Deterministic across runs, since `tensors` is a HashMap.
            found = Some(match found {
                Some(seen) if seen <= name.as_str() => seen,
                _ => name.as_str(),
            });
        }
    }
    found
}

/// `cap * tanh(x / cap)` — a smooth ceiling on the logits.
fn softcap(g: &mut Graph, x: NodeId, cap: f32) -> NodeId {
    let scaled = g.scale(x, 1.0 / cap);
    let squashed = g.tanh(scaled);
    g.scale(squashed, cap)
}

/// The block's feed-forward, gated or not.
fn feed_forward(
    g: &mut Graph,
    model: &GgufModel,
    config: &ModelConfig,
    prefix: &str,
    input: NodeId,
    _block_size: usize,
) -> Result<NodeId, GgufError> {
    let arch = config.architecture;
    let hidden = config.hidden_size;
    let ffn = config.layer_ffn_size(layer_index(prefix));

    let hidden_act = if arch.gated_ffn() {
        let w_gate = projection(
            g,
            model,
            config,
            &format!("{prefix}.ffn_gate.weight"),
            &[hidden, ffn],
        )?;
        let w_up = projection(
            g,
            model,
            config,
            &format!("{prefix}.ffn_up.weight"),
            &[hidden, ffn],
        )?;
        let gate = project(g, input, w_gate);
        let up = project(g, input, w_up);
        if arch.gates_with_gelu() {
            // Gemma gates with GELU where llama gates with SiLU. The
            // multiply is the same; only the activation differs, so this
            // cannot go through the fused `swiglu`.
            let activated = g.gelu(gate);
            g.mul(activated, up)
        } else {
            g.swiglu(gate, up)
        }
    } else {
        let w_up = projection(
            g,
            model,
            config,
            &format!("{prefix}.ffn_up.weight"),
            &[hidden, ffn],
        )?;
        let mut up = project(g, input, w_up);
        up = optional_bias(g, model, &format!("{prefix}.ffn_up.bias"), up, ffn)?;
        g.gelu(up)
    };

    let w_down = projection(
        g,
        model,
        config,
        &format!("{prefix}.ffn_down.weight"),
        &[ffn, hidden],
    )?;
    let mut out = project(g, hidden_act, w_down);
    out = optional_bias(g, model, &format!("{prefix}.ffn_down.bias"), out, hidden)?;
    Ok(out)
}

/// Declare a 3-D `[K, N, E]` GGUF expert weight stack as `[E * N, K]` in the
/// tensor's own dtype for [`Graph::indexed_matmul`].
fn expert_projection(
    g: &mut Graph,
    model: &GgufModel,
    name: &str,
    k: usize,
    n: usize,
    num_experts: usize,
) -> Result<NodeId, GgufError> {
    let tensor = require_tensor(model, name)?;
    if tensor.dims.as_slice() != [k, n, num_experts] {
        return Err(GgufError::BadShape(format!(
            "`{name}` has shape {:?}, expected GGUF dimensions [{k}, {n}, {num_experts}]",
            tensor.dims
        )));
    }
    let dtype = weight_dtype(tensor)?;
    if let Some((block, _)) = dtype.block_geometry()
        && !k.is_multiple_of(block)
    {
        return Err(GgufError::BadShape(format!(
            "`{name}` has K={k} which is not a multiple of {dtype:?}'s {block}-element block"
        )));
    }
    let shape = if dtype.block_geometry().is_some() {
        [k, num_experts * n]
    } else {
        [num_experts * n, k]
    };
    Ok(parameter_of(g, name, &shape, dtype))
}

/// Gemma 4 parallel dense-shared + sparse-MoE feed-forward block (`26B-A4B`).
///
/// Mirrors `llama.cpp`'s `gemma4.cpp`:
/// - Shared dense GeGLU branch: `post_ffw_norm_1(ffn(ffn_norm(x)))`
/// - Router on `x`: `softmax((rms_norm(x, ffn_gate_inp.scale, eps) / sqrt(H)) @ ffn_gate_inp.weight)`
/// - Top-k selection + row renormalization (multiplied by optional `ffn_down_exps.scale`)
/// - Sparse GeGLU branch: `post_ffw_norm_2(moe_combine(down_exps(geglu(gate_up_exps(pre_ffw_norm_2(x)))), weights))`
/// - Combined output: `post_ffw_norm(cur_mlp + cur_moe)`
#[allow(clippy::too_many_arguments)]
fn gemma4_moe_feed_forward(
    g: &mut Graph,
    model: &GgufModel,
    config: &ModelConfig,
    prefix: &str,
    layer: usize,
    x: NodeId,
    block_size: usize,
    eps: f32,
) -> Result<NodeId, GgufError> {
    let hidden = config.hidden_size;
    let n_expert = config.expert_count;
    let n_used = config.expert_used_count;
    let n_ff_exp = config.expert_ffn_size_at(layer);
    if n_ff_exp == 0 {
        return Err(GgufError::BadMetadata(format!(
            "expert_feed_forward_length is zero on layer {layer}"
        )));
    }

    // 1. Shared dense MLP branch.
    let mlp_in = norm(g, model, config, &format!("{prefix}.ffn_norm"), x, eps)?;
    let mut cur_mlp = feed_forward(g, model, config, prefix, mlp_in, block_size)?;
    cur_mlp = norm(
        g,
        model,
        config,
        &format!("{prefix}.post_ffw_norm_1"),
        cur_mlp,
        eps,
    )?;

    // 2. Router operates on `x` (attn_out).
    let r_scale_name = format!("{prefix}.ffn_gate_inp.scale");
    check_vector(&r_scale_name, require_tensor(model, &r_scale_name)?, hidden)?;
    let r_scale = g.parameter(&r_scale_name, &[hidden]);
    let r = g.rms_norm(x, r_scale, eps);
    let r = g.scale(r, 1.0 / (hidden as f32).sqrt());
    let w_router = projection(
        g,
        model,
        config,
        &format!("{prefix}.ffn_gate_inp.weight"),
        &[hidden, n_expert],
    )?;
    let router_logits = project(g, r, w_router);
    let router_probs = g.softmax(router_logits);
    let expert_ids_f32 = g.top_k(router_probs, n_used as u32);
    let expert_ids = g.to_u32(expert_ids_f32);

    // Gather `router_probs[t, expert_ids[t, s]]` via `Embedding` on the
    // flattened `[T * E, 1]` probability table, then normalize each row using
    // `max(sum, 2^-14)`.
    let flat_probs = g.reshape(router_probs, &[block_size * n_expert, 1]);
    let flat_prob_ids = if block_size == 1 {
        g.reshape(expert_ids, &[n_used])
    } else {
        let offsets: Vec<f32> = (0..block_size)
            .flat_map(|t| std::iter::repeat_n((t * n_expert) as f32, n_used))
            .collect();
        let row_offsets = g.constant(offsets, &[block_size, n_used]);
        let flat_f32 = g.add(expert_ids_f32, row_offsets);
        let flat_u32 = g.to_u32(flat_f32);
        g.reshape(flat_u32, &[block_size * n_used])
    };
    let gathered_probs = g.embedding(flat_prob_ids, flat_probs);
    let gathered_probs = g.reshape(gathered_probs, &[block_size, n_used]);
    let mut expert_weights = g.normalize_inner_sum(gathered_probs, 1.0 / 16384.0);

    let down_scale_name = format!("{prefix}.ffn_down_exps.scale");
    if let Some(scale_tensor) = model.tensors.get(&down_scale_name) {
        check_vector(&down_scale_name, scale_tensor, n_expert)?;
        let scale_param = g.parameter(&down_scale_name, &[n_expert, 1]);
        let flat_ids = g.reshape(expert_ids, &[block_size * n_used]);
        let gathered = g.embedding(flat_ids, scale_param);
        let gathered = g.reshape(gathered, &[block_size, n_used]);
        expert_weights = g.mul(expert_weights, gathered);
    }

    // 3. Sparse MoE GeGLU branch.
    let moe_in = norm(
        g,
        model,
        config,
        &format!("{prefix}.pre_ffw_norm_2"),
        x,
        eps,
    )?;
    let gate_up_name = format!("{prefix}.ffn_gate_up_exps.weight");
    let act = if model.tensors.contains_key(&gate_up_name) {
        let w_gu = expert_projection(g, model, &gate_up_name, hidden, 2 * n_ff_exp, n_expert)?;
        let gu = g.indexed_matmul(moe_in, w_gu, expert_ids, n_expert as u32, false);
        g.geglu_concat(gu)
    } else {
        let w_gate = expert_projection(
            g,
            model,
            &format!("{prefix}.ffn_gate_exps.weight"),
            hidden,
            n_ff_exp,
            n_expert,
        )?;
        let w_up = expert_projection(
            g,
            model,
            &format!("{prefix}.ffn_up_exps.weight"),
            hidden,
            n_ff_exp,
            n_expert,
        )?;
        let gate = g.indexed_matmul(moe_in, w_gate, expert_ids, n_expert as u32, false);
        let up = g.indexed_matmul(moe_in, w_up, expert_ids, n_expert as u32, false);
        g.geglu(gate, up)
    };
    let w_down = expert_projection(
        g,
        model,
        &format!("{prefix}.ffn_down_exps.weight"),
        n_ff_exp,
        hidden,
        n_expert,
    )?;
    let expert_out = g.indexed_matmul(act, w_down, expert_ids, n_expert as u32, true);
    let w_3d = g.reshape(expert_weights, &[block_size, 1, n_used]);
    let out_3d = g.reshape(expert_out, &[block_size, n_used, hidden]);
    let cur_moe = g.batch_matmul(w_3d, out_3d);
    let mut cur_moe = g.reshape(cur_moe, &[block_size, hidden]);
    cur_moe = norm(
        g,
        model,
        config,
        &format!("{prefix}.post_ffw_norm_2"),
        cur_moe,
        eps,
    )?;

    // 4. Combine shared + MoE branches and apply block post-FFW norm.
    let combined = g.add(cur_mlp, cur_moe);
    norm(
        g,
        model,
        config,
        &format!("{prefix}.post_ffw_norm"),
        combined,
        eps,
    )
}

/// Whichever normalization the architecture uses, under `name.weight`
/// (and `name.bias` for LayerNorm).
fn norm(
    g: &mut Graph,
    model: &GgufModel,
    config: &ModelConfig,
    name: &str,
    x: NodeId,
    eps: f32,
) -> Result<NodeId, GgufError> {
    let hidden = g.node(x).ty.shape[1];
    let weight_name = format!("{name}.weight");
    check_vector(&weight_name, require_tensor(model, &weight_name)?, hidden)?;
    let w = g.parameter(&weight_name, &[hidden]);
    if config.architecture.uses_layer_norm() {
        let bias_name = format!("{name}.bias");
        check_vector(&bias_name, require_tensor(model, &bias_name)?, hidden)?;
        let b = g.parameter(&bias_name, &[hidden]);
        Ok(g.layer_norm(x, w, b, eps))
    } else {
        Ok(g.rms_norm(x, w, eps))
    }
}

/// RMSNorm applied within each head rather than across the row.
///
/// Qwen3's Q/K norms are one head wide and shared by every head, so the
/// rows are reshaped to `[rows * heads, head_dim]`, normed, and reshaped
/// back — the norm's own per-row behaviour then *is* the per-head one.
fn per_head_norm(
    g: &mut Graph,
    model: &GgufModel,
    name: &str,
    x: NodeId,
    rows: usize,
    heads: u32,
    head_dim: u32,
    eps: f32,
) -> Result<NodeId, GgufError> {
    check_vector(name, require_tensor(model, name)?, head_dim as usize)?;
    let w = g.parameter(name, &[head_dim as usize]);
    let wide = g.reshape(x, &[rows * heads as usize, head_dim as usize]);
    let normed = g.rms_norm(wide, w, eps);
    Ok(g.reshape(normed, &[rows, heads as usize * head_dim as usize]))
}

/// Add a bias vector, if the file carries one.
///
/// Biases are optional because GGUF families are inconsistent about them
/// in ways that are not worth a variant each: Qwen2 biases Q, K and V but
/// *not* the attention output, and producers differ over the
/// feed-forward. An absent bias is a zero bias, which is exactly the graph
/// without the add — so a missing tensor here means "no bias", not an
/// error. A bias of the wrong *width* is still an error.
fn optional_bias(
    g: &mut Graph,
    model: &GgufModel,
    name: &str,
    x: NodeId,
    width: usize,
) -> Result<NodeId, GgufError> {
    let Some(tensor) = model.tensors.get(name) else {
        return Ok(x);
    };
    check_vector(name, tensor, width)?;
    let b = g.parameter(name, &[width]);
    Ok(g.bias_add(x, b))
}

/// A 1-D tensor must be exactly as wide as the thing it applies to.
///
/// Without this a norm weight of the wrong length reaches the runtime's
/// buffer-size assertion and panics, where a mis-shaped *projection*
/// already returns an error.
fn check_vector(name: &str, tensor: &super::GgufTensor, width: usize) -> Result<(), GgufError> {
    if tensor.dims.as_slice() != [width] {
        return Err(GgufError::MissingTensor(format!(
            "`{name}` is {:?}, but the architecture makes it [{width}]",
            tensor.dims
        )));
    }
    Ok(())
}

/// Where a parameter's values live in the file.
///
/// Usually a tensor of its own, but Phi packs Q, K and V into one
/// `attn_qkv.weight` and Phi3 packs the feed-forward gate and up into one
/// double-width `ffn_up.weight`. Those parameters name a *row range*
/// within the packed tensor, which [`super::weights`] slices out. Rows are
/// output features, and GGUF blocks along the other axis, so a row range
/// is a contiguous run of bytes whatever the encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Source {
    /// The tensor to read, as the file names it.
    pub tensor: String,
    /// Output rows to take from it, or `None` for all of them.
    pub rows: Option<std::ops::Range<usize>>,
}

impl Source {
    fn whole(name: &str) -> Self {
        Self {
            tensor: name.to_string(),
            rows: None,
        }
    }

    fn slice(name: &str, rows: std::ops::Range<usize>) -> Self {
        Self {
            tensor: name.to_string(),
            rows: Some(rows),
        }
    }
}

/// Resolve a parameter name to the tensor and rows backing it.
///
/// Both the builder and the loader go through this, so they cannot
/// disagree about which bytes a parameter is made of.
pub(super) fn layer_index(prefix: &str) -> usize {
    prefix
        .strip_prefix("blk.")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

pub(super) fn source_of(config: &ModelConfig, param: &str) -> Source {
    let arch = config.architecture;
    if !arch.packs_qkv() && !arch.packs_gate_up() {
        return Source::whole(param);
    }
    // `blk.0.attn_q.weight` splits into the block prefix `blk.0` and the
    // leaf `attn_q.weight` — two dotted components, not one, which is why
    // a single `rsplit_once` is not enough.
    let Some((prefix, leaf)) = split_block_leaf(param) else {
        return Source::whole(param);
    };

    let q = config.q_dim();
    let kv = config.kv_dim_at(0);
    let ffn = config.intermediate_size;

    if arch.packs_qkv() {
        let packed = format!("{prefix}.attn_qkv.weight");
        match leaf {
            "attn_q.weight" => return Source::slice(&packed, 0..q),
            "attn_k.weight" => return Source::slice(&packed, q..q + kv),
            "attn_v.weight" => return Source::slice(&packed, q + kv..q + 2 * kv),
            _ => {}
        }
    }
    if arch.packs_gate_up() {
        // Gate first, then up — the order llama.cpp's converter writes
        // them in. Reversed, the gate would silently become the value it
        // is supposed to multiply.
        let packed = format!("{prefix}.ffn_up.weight");
        match leaf {
            "ffn_gate.weight" => return Source::slice(&packed, 0..ffn),
            "ffn_up.weight" => return Source::slice(&packed, ffn..2 * ffn),
            _ => {}
        }
    }
    Source::whole(param)
}

/// Split `blk.<n>.<part>.<kind>` into `blk.<n>` and `<part>.<kind>`.
fn split_block_leaf(param: &str) -> Option<(&str, &str)> {
    let (head, kind) = param.rsplit_once('.')?;
    let (prefix, part) = head.rsplit_once('.')?;
    let leaf_start = param.len() - (part.len() + 1 + kind.len());
    Some((prefix, &param[leaf_start..]))
}

/// Declare a projection weight in the dtype the file stores it in.
///
/// Dense weights retain GGUF's contiguous `[N, K]` rows for `MatMulBT`.
/// Block formats keep the existing `[K, N]` logical shape and decoder layout.
fn projection(
    g: &mut Graph,
    model: &GgufModel,
    config: &ModelConfig,
    name: &str,
    shape: &[usize; 2],
) -> Result<NodeId, GgufError> {
    let source = source_of(config, name);
    let tensor = require_tensor(model, &source.tensor)?;
    // A sliced source only has to *contain* the rows taken from it — the
    // other slices account for the rest. A whole one must match exactly:
    // nothing would read the surplus rows of an oversized tensor, so
    // accepting it would silently load a differently shaped model.
    let fits = tensor.dims.len() == 2
        && tensor.dims[0] == shape[0]
        && match source.rows.as_ref() {
            Some(rows) => tensor.dims[1] >= rows.end && rows.len() == shape[1],
            None => tensor.dims[1] == shape[1],
        };
    if !fits {
        let needed = match source.rows.as_ref() {
            Some(rows) => format!("rows {}..{} of [{}, _]", rows.start, rows.end, shape[0]),
            None => format!("{shape:?}"),
        };
        return Err(GgufError::MissingTensor(format!(
            "`{}` is {:?}, but `{name}` needs {needed}",
            source.tensor, tensor.dims,
        )));
    }
    let dtype = weight_dtype(tensor)?;
    let shape = if matches!(dtype, DType::F32 | DType::F16) {
        [shape[1], shape[0]]
    } else {
        *shape
    };
    Ok(parameter_of(g, name, &shape, dtype))
}

fn project(g: &mut Graph, input: NodeId, weight: NodeId) -> NodeId {
    if matches!(g.node(weight).ty.dtype, DType::F32 | DType::F16) {
        g.matmul_bt(input, weight)
    } else {
        g.matmul(input, weight)
    }
}

/// The dtype a projection weight is declared — and so must be *filled* —
/// with.
///
/// [`super::weights`] reads this too, so the loader cannot disagree with
/// the graph about whether a tensor arrives packed or as f32.
pub(super) fn weight_dtype(tensor: &super::GgufTensor) -> Result<DType, GgufError> {
    Ok(match tensor.ggml_type {
        super::GgmlType::F32 => DType::F32,
        super::GgmlType::F16 => DType::F16,
        // BF16 has no packed Meganeura form; f32 holds every bf16 value
        // exactly, so that is the lossless spelling.
        super::GgmlType::BF16 => DType::F32,
        // Anything block-packed keeps the file's own encoding: going
        // through f32 would requantize on the way back in and roughly
        // double the error the file already carries.
        _ => tensor.packed_dtype()?,
    })
}

/// Declare a parameter of a given dtype, choosing the constructor that
/// carries the block-size assertions for it.
fn parameter_of(g: &mut Graph, name: &str, shape: &[usize; 2], dtype: DType) -> NodeId {
    match dtype {
        DType::F32 => g.parameter(name, shape),
        DType::F16 => g.parameter_f16(name, shape),
        DType::Q40 => g.parameter_q40(name, shape),
        DType::Q4_0 => g.parameter_q4(name, shape),
        DType::Q8_0 => g.parameter_q8(name, shape),
        DType::Q4K => g.parameter_q4k(name, shape),
        DType::Q6K => g.parameter_q6k(name, shape),
        DType::Q5K => g.parameter_q5k(name, shape),
        DType::Q3K => g.parameter_q3k(name, shape),
        // `projection` only ever produces the dtypes above; a new one
        // reaching here means a missing arm rather than a bad file.
        other => unreachable!("no parameter constructor for {other:?}"),
    }
}

fn require_tensor<'a>(
    model: &'a GgufModel,
    name: &str,
) -> Result<&'a super::GgufTensor, GgufError> {
    model
        .tensors
        .get(name)
        .ok_or_else(|| GgufError::MissingTensor(format!("the file has no `{name}`")))
}

/// Every parameter name [`build`] declares, in no particular order.
///
/// Useful for checking a file against an architecture before compiling
/// anything, and for reporting which tensors a load will consume.
pub fn parameter_names(config: &ModelConfig) -> Vec<String> {
    let arch = config.architecture;
    let mut names = vec![TOKEN_EMBD.to_string(), format!("{OUTPUT_NORM}.weight")];
    if arch.uses_layer_norm() {
        names.push(format!("{OUTPUT_NORM}.bias"));
    }
    if arch.uses_rope_factors() && config.rope_dim > 0 {
        names.push("rope_freqs.weight".to_string());
    }
    if config.has_per_layer_embeddings() {
        names.push(PER_LAYER_PROJ.to_string());
        names.push("per_layer_proj_norm.weight".to_string());
    }
    if !config.tie_word_embeddings {
        names.push(OUTPUT.to_string());
    }
    for layer in 0..config.num_layers {
        let p = format!("blk.{layer}");
        names.push(format!("{p}.attn_norm.weight"));
        if arch.uses_layer_norm() {
            names.push(format!("{p}.attn_norm.bias"));
        }
        // Layers sharing a KV cache declare no K/V projections of their
        // own: their attention reads the owning layer's cache, which
        // `weights::load` fills from the owner's tensors. Gemma 4 global
        // (non-windowed) layers may also omit `attn_v.weight` (`k_eq_v`),
        // so that tensor lives in `optional_parameter_names`.
        let has_kv = config.kv_source(layer) == layer;
        let attn_v_optional = arch == Architecture::Gemma4 && !config.layer_is_windowed(layer);
        for (part, needed) in [
            ("attn_q", true),
            ("attn_k", has_kv),
            ("attn_v", has_kv && !attn_v_optional),
            ("attn_output", true),
        ] {
            if needed {
                names.push(format!("{p}.{part}.weight"));
            }
        }
        if arch.qk_norm() {
            names.push(format!("{p}.attn_q_norm.weight"));
            if has_kv {
                names.push(format!("{p}.attn_k_norm.weight"));
            }
        }
        if arch.post_block_norms() {
            names.push(format!("{p}.post_attention_norm.weight"));
            names.push(format!("{p}.post_ffw_norm.weight"));
        }
        if !arch.parallel_residual() {
            names.push(format!("{p}.ffn_norm.weight"));
        }
        if arch.gated_ffn() {
            names.push(format!("{p}.ffn_gate.weight"));
        }
        names.push(format!("{p}.ffn_up.weight"));
        names.push(format!("{p}.ffn_down.weight"));
        if config.has_per_layer_embeddings() {
            for part in ["inp_gate.weight", "proj.weight", "post_norm.weight"] {
                names.push(format!("{p}.{part}"));
            }
        }
    }
    names
}

/// The bias parameters [`build`] will add *if* the file carries them.
///
/// Separate from [`parameter_names`] because these are not required: an
/// absent bias is a zero bias and the graph simply omits the add. The
/// loader needs the list to fill the ones that are present.
pub fn optional_parameter_names(config: &ModelConfig) -> Vec<String> {
    let mut names = Vec::new();
    for layer in 0..config.num_layers {
        let p = format!("blk.{layer}");
        for part in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            names.push(format!("{p}.{part}.bias"));
        }
        names.push(format!("{p}.ffn_up.bias"));
        names.push(format!("{p}.ffn_down.bias"));
        if config.architecture == Architecture::Gemma4
            && config.kv_source(layer) == layer
            && !config.layer_is_windowed(layer)
        {
            names.push(format!("{p}.attn_v.weight"));
        }
        if config.architecture == Architecture::Gemma4 && config.is_moe() {
            for part in [
                "ffn_gate_inp.weight",
                "ffn_gate_inp.scale",
                "pre_ffw_norm_2.weight",
                "post_ffw_norm_1.weight",
                "post_ffw_norm_2.weight",
                "ffn_gate_up_exps.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_down_exps.scale",
            ] {
                names.push(format!("{p}.{part}"));
            }
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_declared_rope_scaling_is_refused_rather_than_ignored() {
        // The graph emits base-theta rotation only. Honouring the base and
        // dropping the scheme would rotate every position wrongly while
        // still producing fluent text.
        for (kind, factor) in [("linear", 4.0), ("yarn", 8.0), ("longrope", 2.0)] {
            let model = fixture::model_with("llama", |m| {
                fixture::set_arch_key(m, "rope.scaling.type", GgufValue::String(kind.into()));
                fixture::set_arch_key(m, "rope.scaling.factor", GgufValue::F32(factor));
            });
            let config = ModelConfig::from_gguf(&model).unwrap();
            let mut g = crate::Graph::new();
            let err = build(&mut g, &model, &config, 4, 16).unwrap_err();
            assert!(format!("{err}").contains(kind), "{err}");
        }
    }

    #[test]
    fn an_identity_scaling_declaration_is_not_a_refusal() {
        // Producers write the keys even when they mean "none"; a factor of
        // one changes nothing and must not reject the file.
        for (kind, factor) in [("none", 8.0), ("linear", 1.0)] {
            let model = fixture::model_with("llama", |m| {
                fixture::set_arch_key(m, "rope.scaling.type", GgufValue::String(kind.into()));
                fixture::set_arch_key(m, "rope.scaling.factor", GgufValue::F32(factor));
            });
            let config = ModelConfig::from_gguf(&model).unwrap();
            assert_eq!(config.rope_scaling, None, "{kind} {factor}");
            let mut g = crate::Graph::new();
            build(&mut g, &model, &config, 4, 16).expect("identity scaling should build");
        }
    }

    #[test]
    fn a_legacy_linear_scale_is_refused_too() {
        let model = fixture::model_with("llama", |m| {
            fixture::set_arch_key(m, "rope.scale_linear", GgufValue::F32(4.0));
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = crate::Graph::new();
        assert!(build(&mut g, &model, &config, 4, 16).is_err());
    }

    #[test]
    fn a_rope_correction_tensor_is_refused_by_name() {
        // Llama 3.1 ships `rope_freqs.weight`; Phi3's long-context
        // variants ship per-layer factors. Either makes the file something
        // other than a plain-RoPE model, whatever its architecture says.
        for name in ["rope_freqs.weight", "blk.0.rope_factors_long.weight"] {
            let model = fixture::model_with("llama", |m| {
                m.tensors
                    .insert(name.to_string(), fixture::f32_tensor(vec![8]));
            });
            let config = ModelConfig::from_gguf(&model).unwrap();
            let mut g = crate::Graph::new();
            let err = build(&mut g, &model, &config, 4, 16).unwrap_err();
            assert!(format!("{err}").contains(name), "{err}");
        }
    }

    /// Every architecture builds the same plan from its decomposition into
    /// primitives, prefilling a block and decoding a token.
    #[test]
    fn decomposed_models_build_the_same_plans() {
        use crate::train::{Mode, compile_plan};
        let plan = |g: &crate::Graph| {
            let plan = compile_plan(
                g,
                Mode::Inference,
                crate::OptimizeConfig::default(),
                &crate::CompileOptions::default(),
            );
            (plan.dispatch_inventory(), plan.dataflow_digest())
        };
        for arch in [
            "llama", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "phi2", "phi3", "gemma4",
        ] {
            let mut model = fixture::model(arch);
            let config = ModelConfig::from_gguf(&model).unwrap();
            pack_like_the_converter(&mut model, &config);
            for block in [4, 1] {
                let mut g = crate::Graph::new();
                let built = build(&mut g, &model, &config, block, 16)
                    .unwrap_or_else(|e| panic!("{arch}: {e}"));
                g.set_outputs(built.outputs());
                assert!(
                    g.nodes()
                        .iter()
                        .all(|n| n.op.class() != crate::graph::OpClass::Private),
                    "{arch} builds a private op"
                );
                let decomposed = g.decompose();
                assert!(
                    decomposed.nodes().iter().all(|n| n.op.is_primitive()),
                    "{arch}: decomposition left a non-primitive"
                );
                let (original, rebuilt) = (plan(&g), plan(&decomposed));
                if original != rebuilt {
                    let only = |a: &[String], b: &[String]| {
                        a.iter()
                            .filter(|x| !b.contains(x))
                            .map(|s| s.chars().take(160).collect::<String>())
                            .collect::<Vec<_>>()
                    };
                    panic!(
                        "{arch} block {block}: plans differ\n  only original: {:#?}\n  only decomposed: {:#?}",
                        only(&original.0, &rebuilt.0),
                        only(&rebuilt.0, &original.0)
                    );
                }
            }
        }
    }

    /// Replace the fixture's per-projection tensors by the packed ones an
    /// architecture's files carry: Q, K and V as one `attn_qkv`, gate and
    /// up as one `ffn_up`.
    fn pack_like_the_converter(model: &mut GgufModel, config: &ModelConfig) {
        let arch = config.architecture;
        for layer in 0..config.num_layers {
            let mut pack = |parts: &[&str], packed: &str| {
                let names: Vec<String> = parts
                    .iter()
                    .map(|p| format!("blk.{layer}.{p}.weight"))
                    .collect();
                let Some(first) = model.tensors.get(&names[0]) else {
                    return;
                };
                let rows = first.dims[0];
                let width: usize = names.iter().map(|n| model.tensors[n].dims[1]).sum();
                for name in &names {
                    model.tensors.remove(name);
                }
                model.tensors.insert(
                    format!("blk.{layer}.{packed}.weight"),
                    fixture::f32_tensor(vec![rows, width]),
                );
            };
            if arch.packs_qkv() {
                pack(&["attn_q", "attn_k", "attn_v"], "attn_qkv");
            }
            if arch.packs_gate_up() {
                pack(&["ffn_gate", "ffn_up"], "ffn_up");
            }
        }
    }

    #[test]
    fn an_oversized_whole_tensor_is_rejected() {
        // Nothing reads the surplus rows, so accepting it would load a
        // differently shaped model than the one declared.
        let model = fixture::model_with("llama", |m| {
            let dims = m.tensors["blk.0.attn_q.weight"].dims.clone();
            m.tensors.insert(
                "blk.0.attn_q.weight".to_string(),
                fixture::f32_tensor(vec![dims[0], dims[1] + 1]),
            );
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = crate::Graph::new();
        let err = build(&mut g, &model, &config, 4, 16).unwrap_err();
        assert!(format!("{err}").contains("attn_q.weight"), "{err}");
    }
    use crate::load::gguf::fixture;
    use crate::load::gguf::{GgmlType, GgufTensor, GgufValue};
    use std::collections::HashMap;

    /// Build the graph for a fixture model, returning the graph and its
    /// interface.
    fn build_fixture(arch: &str) -> (Graph, ModelGraph, ModelConfig) {
        let model = fixture::model(arch);
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        let built = build(&mut g, &model, &config, 4, 16).unwrap();
        g.set_outputs(built.outputs());
        (g, built, config)
    }

    /// Every `Op::Parameter` the graph declares, with its declared shape.
    fn declared_parameters(g: &Graph) -> HashMap<String, Vec<usize>> {
        g.nodes()
            .iter()
            .filter_map(|node| match node.op {
                crate::graph::Op::Parameter { ref name } => {
                    Some((name.clone(), node.ty.shape.clone()))
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn the_llama_graph_declares_exactly_the_files_tensors() {
        let (g, _, config) = build_fixture("llama");
        let declared = declared_parameters(&g);
        let mut expected: Vec<String> = parameter_names(&config);
        // The caches are parameters too, but they are state rather than
        // weights and so are not in the file.
        for layer in 0..config.num_layers {
            expected.push(ModelGraph::k_cache_name(layer));
            expected.push(ModelGraph::v_cache_name(layer));
        }
        expected.sort();
        let mut actual: Vec<String> = declared.keys().cloned().collect();
        actual.sort();
        assert_eq!(actual, expected);
    }

    #[test]
    fn the_gemma4_graph_declares_every_weight_the_loader_must_fill() {
        let (g, _, config) = build_fixture("gemma4");
        let declared = declared_parameters(&g);
        let mut expected = parameter_names(&config);
        for layer in 0..config.num_layers {
            if config.kv_source(layer) == layer {
                expected.push(ModelGraph::k_cache_name(layer));
                expected.push(ModelGraph::v_cache_name(layer));
            }
        }
        expected.sort();
        let mut actual: Vec<String> = declared.keys().cloned().collect();
        actual.sort();
        assert_eq!(actual, expected);
        for name in [
            PER_LAYER_PROJ,
            "per_layer_proj_norm.weight",
            "blk.0.inp_gate.weight",
            "blk.0.proj.weight",
            "blk.0.post_norm.weight",
        ] {
            assert!(
                parameter_names(&config).iter().any(|param| param == name),
                "{name}"
            );
        }
    }

    /// The per-layer table is token-major: token `t`'s row for layer `l` is
    /// `t * num_layers + l`. Every block gathers exactly its own row of each
    /// token, so the blocks together read the table once.
    #[test]
    fn gemma4_blocks_gather_their_own_token_major_ple_rows() {
        let (g, _, config) = build_fixture("gemma4");
        let nodes = g.nodes();
        let block = 4;
        let table_shape = [block * config.num_layers, config.per_layer_embed_size];
        let gathers: Vec<Vec<usize>> = nodes
            .iter()
            .filter_map(|node| {
                if !matches!(node.op, crate::graph::Op::Embedding) {
                    return None;
                }
                let indices = &nodes[node.inputs[0] as usize];
                let table = &nodes[node.inputs[1] as usize];
                let crate::graph::Op::Constant { ref data } = indices.op else {
                    return None;
                };
                (table.ty.shape == table_shape).then(|| data.iter().map(|&v| v as usize).collect())
            })
            .collect();
        // Blocks are built in layer order.
        let expected: Vec<Vec<usize>> = (0..config.num_layers)
            .map(|layer| (0..block).map(|t| t * config.num_layers + layer).collect())
            .collect();
        assert_eq!(gathers, expected);
    }

    #[test]
    fn gemma4_rope_factors_apply_only_to_full_attention_layers() {
        let (g, _, config) = build_fixture("gemma4");
        let declared = declared_parameters(&g);
        assert_eq!(
            declared["blk.0.attn_k.weight"],
            vec![config.kv_dim_at(0), config.hidden_size]
        );
        assert_eq!(
            declared["blk.1.attn_k.weight"],
            vec![config.kv_dim_at(1), config.hidden_size]
        );
        let kv_heads: Vec<_> = g
            .nodes()
            .iter()
            .filter_map(|node| match node.op {
                crate::graph::Op::CachedBlockAttention { num_kv_heads, .. } => Some(num_kv_heads),
                _ => None,
            })
            .collect();
        assert_eq!(kv_heads, vec![1, 2]);
        let factors: Vec<_> = g
            .nodes()
            .iter()
            .filter_map(|node| match node.op {
                crate::graph::Op::RoPE {
                    head_dim,
                    freq_factors: true,
                    ..
                } => Some(head_dim),
                _ => None,
            })
            .collect();
        assert_eq!(factors, vec![config.head_dim; 2]);
    }

    #[test]
    fn gemma4_cancels_the_cached_attention_score_scale() {
        let (g, _, config) = build_fixture("gemma4");
        let attention = g
            .nodes()
            .iter()
            .find(|node| matches!(node.op, crate::graph::Op::CachedBlockAttention { .. }))
            .expect("cached attention");
        let q = g.node(attention.inputs[0]);
        let crate::graph::Op::Scale { factor } = q.op else {
            panic!("Gemma4 attention Q must compensate the primitive's implicit scale");
        };
        assert_eq!(factor, (config.head_dim_at(0) as f32).sqrt());
        assert!(matches!(
            g.node(q.inputs[0]).op,
            crate::graph::Op::RoPE { .. }
        ));

        let (llama, _, _) = build_fixture("llama");
        let attention = llama
            .nodes()
            .iter()
            .find(|node| matches!(node.op, crate::graph::Op::CachedBlockAttention { .. }))
            .expect("cached attention");
        assert!(!matches!(
            llama.node(attention.inputs[0]).op,
            crate::graph::Op::Scale { .. }
        ));
    }

    #[test]
    fn gemma4_refuses_unsupported_local_rotary_width_and_moe() {
        let mut missing_factors = fixture::model("gemma4");
        missing_factors.tensors.remove("rope_freqs.weight");
        let config = ModelConfig::from_gguf(&missing_factors).unwrap();
        assert!(matches!(
            build(&mut Graph::new(), &missing_factors, &config, 4, 16),
            Err(GgufError::MissingTensor(_))
        ));

        let mut local_rope = fixture::model("gemma4");
        fixture::set_arch_key(
            &mut local_rope,
            "rope.dimension_count_swa",
            GgufValue::U32(4),
        );
        let config = ModelConfig::from_gguf(&local_rope).unwrap();
        assert!(matches!(
            build(&mut Graph::new(), &local_rope, &config, 4, 16),
            Err(GgufError::UnsupportedArchitecture(_))
        ));

        for key in ["expert_count", "expert_used_count"] {
            let mut moe = fixture::model("gemma4");
            fixture::set_arch_key(&mut moe, key, GgufValue::U32(128));
            let config = ModelConfig::from_gguf(&moe).unwrap();
            assert!(matches!(
                build(&mut Graph::new(), &moe, &config, 4, 16),
                Err(GgufError::UnsupportedArchitecture(_))
            ));
        }
    }

    #[test]
    fn gemma4_layer_output_scale_is_optional_but_must_be_scalar_when_present() {
        let mut model = fixture::model("gemma4");
        model.tensors.remove("blk.0.layer_output_scale.weight");
        let config = ModelConfig::from_gguf(&model).unwrap();
        assert!(build(&mut Graph::new(), &model, &config, 4, 16).is_ok());

        model.tensors.insert(
            "blk.0.layer_output_scale.weight".to_string(),
            fixture::f32_tensor(vec![2]),
        );
        assert!(matches!(
            build(&mut Graph::new(), &model, &config, 4, 16),
            Err(GgufError::MissingTensor(_))
        ));
    }

    #[test]
    fn projection_shapes_follow_the_files_dimensions() {
        let (g, _, config) = build_fixture("llama");
        let declared = declared_parameters(&g);
        assert_eq!(
            declared["blk.0.attn_q.weight"],
            vec![config.q_dim(), config.hidden_size]
        );
        assert_eq!(
            declared["blk.0.attn_k.weight"],
            vec![config.kv_dim_at(0), config.hidden_size]
        );
        assert_eq!(
            declared["blk.0.ffn_down.weight"],
            vec![config.hidden_size, config.intermediate_size]
        );
        assert_eq!(
            declared[TOKEN_EMBD],
            vec![config.vocab_size, config.hidden_size],
            "the table retains its token-major rows"
        );
    }

    #[test]
    fn the_embedding_table_is_q8_or_f16() {
        // Q4_K would be the natural reading of a quantized table, but the
        // gather has no Q4_K variant and a tied head could not read it
        // through matmul_bt either. Q8_0 has both: its own gather, and its
        // blocks run along K for a tied head that multiplies by the table.
        // Q6_K has them too, but its 256-element superblocks do not tile
        // this 64-wide hidden, so it falls back to f16.
        let (hidden, vocab) = (64, 32);
        for (ggml, bytes, dtype, shape) in [
            (GgmlType::Q4K, 144 / 8, DType::F16, [vocab, hidden]),
            (GgmlType::Q6K, 210 / 8, DType::F16, [vocab, hidden]),
            (GgmlType::Q8_0, 34, DType::Q8_0, [hidden, vocab]),
        ] {
            let model = fixture::model_with("llama", |m| {
                m.tensors.insert(
                    TOKEN_EMBD.to_string(),
                    GgufTensor::new(
                        vec![hidden, vocab],
                        ggml,
                        vec![0; hidden * vocab / 32 * bytes],
                    ),
                );
            });
            let config = ModelConfig::from_gguf(&model).unwrap();
            assert!(config.tie_word_embeddings);
            let mut g = Graph::new();
            let built = build(&mut g, &model, &config, 4, 16).unwrap();
            let table = g
                .nodes()
                .iter()
                .find(|n| {
                    matches!(n.op, crate::graph::Op::Parameter { ref name } if name == TOKEN_EMBD)
                })
                .unwrap();
            assert_eq!(table.ty.dtype, dtype, "{ggml:?}");
            assert_eq!(table.ty.shape, shape, "{ggml:?}");
            let head = g.node(built.logits);
            let tied = match head.op.dense_matmul() {
                Some(crate::graph::DenseProduct {
                    transpose: crate::graph::MatMulTranspose::None,
                    addend: false,
                }) => dtype == DType::Q8_0,
                Some(crate::graph::DenseProduct {
                    transpose: crate::graph::MatMulTranspose::B,
                    addend: false,
                }) => dtype == DType::F16,
                _ => false,
            };
            assert!(
                tied && head.inputs[1] == table.id,
                "{ggml:?}: {:?}",
                head.op
            );
        }
    }

    #[test]
    fn a_quantized_projection_keeps_the_files_own_encoding() {
        let model = fixture::model_with("llama", |m| {
            // Q4_0 blocks 32 elements, which divides the fixture's 64-wide
            // reduction; Q4_K's 256-element superblock would not.
            m.tensors.insert(
                "blk.0.attn_q.weight".to_string(),
                GgufTensor::new(vec![64, 64], GgmlType::Q4_0, vec![0; (64 * 64 / 32) * 18]),
            );
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        build(&mut g, &model, &config, 4, 16).unwrap();
        let w = g
            .nodes()
            .iter()
            .find(|n| {
                matches!(n.op, crate::graph::Op::Parameter { ref name }
                    if name == "blk.0.attn_q.weight")
            })
            .unwrap();
        assert_eq!(
            w.ty.dtype,
            crate::graph::DType::Q40,
            "going through f32 would requantize and double the error"
        );
    }

    #[test]
    fn the_logits_are_one_row_wide_however_big_the_block() {
        let model = fixture::model("llama");
        let config = ModelConfig::from_gguf(&model).unwrap();
        for block in [1, 4, 32] {
            let mut g = Graph::new();
            let built = build(&mut g, &model, &config, block, 64).unwrap();
            assert_eq!(
                g.node(built.logits).ty.shape,
                vec![1, config.vocab_size],
                "block {block} should still predict one token"
            );
        }
    }

    #[test]
    fn caches_are_sized_by_max_seq_len_not_the_block() {
        let model = fixture::model("llama");
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        let built = build(&mut g, &model, &config, 4, 128).unwrap();
        let declared = declared_parameters(&g);
        assert_eq!(
            declared[&ModelGraph::k_cache_name(0)],
            vec![128, config.kv_dim_at(0)]
        );
        assert_eq!(built.k_caches.len(), config.num_layers);
        assert_eq!(built.v_caches.len(), config.num_layers);
    }

    #[test]
    fn outputs_are_logits_then_keys_then_values() {
        let (_, built, config) = build_fixture("llama");
        let outputs = built.outputs();
        assert_eq!(outputs.len(), 1 + 2 * config.num_layers);
        assert_eq!(outputs[0], built.logits);
        assert_eq!(&outputs[1..1 + config.num_layers], &built.k_caches[..]);
        assert_eq!(&outputs[1 + config.num_layers..], &built.v_caches[..]);
    }

    #[test]
    fn a_tied_model_declares_no_output_head() {
        let (g, _, config) = build_fixture("llama");
        assert!(
            config.tie_word_embeddings,
            "the fixture omits output.weight"
        );
        assert!(!declared_parameters(&g).contains_key(OUTPUT));
    }

    #[test]
    fn an_untied_model_declares_its_own_head() {
        let model = fixture::model_with("llama", |m| {
            m.tensors
                .insert(OUTPUT.to_string(), fixture::f32_tensor(vec![64, 32]));
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        assert!(!config.tie_word_embeddings);
        let mut g = Graph::new();
        build(&mut g, &model, &config, 4, 16).unwrap();
        assert_eq!(
            declared_parameters(&g)[OUTPUT],
            vec![config.vocab_size, config.hidden_size]
        );
    }

    #[test]
    fn qwen2_adds_qkv_biases_and_qwen3_replaces_them_with_head_norms() {
        let (qwen2, _, _) = build_fixture("qwen2");
        let d2 = declared_parameters(&qwen2);
        assert!(d2.contains_key("blk.0.attn_q.bias"));
        assert!(!d2.contains_key("blk.0.attn_q_norm.weight"));

        let (qwen3, _, config) = build_fixture("qwen3");
        let d3 = declared_parameters(&qwen3);
        assert!(!d3.contains_key("blk.0.attn_q.bias"));
        assert_eq!(
            d3["blk.0.attn_q_norm.weight"],
            vec![config.head_dim as usize],
            "the Q/K norm is one head wide and shared across heads"
        );
    }

    #[test]
    fn gemma2_adds_a_second_pair_of_norms_per_block() {
        let (gemma, _, _) = build_fixture("gemma");
        let dg = declared_parameters(&gemma);
        assert!(!dg.contains_key("blk.0.post_attention_norm.weight"));

        let (gemma2, _, _) = build_fixture("gemma2");
        let d2 = declared_parameters(&gemma2);
        assert!(d2.contains_key("blk.0.post_attention_norm.weight"));
        assert!(d2.contains_key("blk.0.post_ffw_norm.weight"));
    }

    #[test]
    fn a_missing_tensor_names_itself_rather_than_panicking() {
        let model = fixture::model_with("llama", |m| {
            m.tensors.remove("blk.1.ffn_down.weight");
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        let err = build(&mut g, &model, &config, 4, 16).unwrap_err();
        assert!(
            matches!(&err, GgufError::MissingTensor(m) if m.contains("blk.1.ffn_down.weight")),
            "{err:?}"
        );
    }

    #[test]
    fn a_tensor_of_the_wrong_shape_is_reported_against_the_architecture() {
        let model = fixture::model_with("llama", |m| {
            m.tensors.insert(
                "blk.0.attn_q.weight".to_string(),
                fixture::f32_tensor(vec![64, 63]),
            );
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        let err = build(&mut g, &model, &config, 4, 16).unwrap_err();
        assert!(
            matches!(&err, GgufError::MissingTensor(m)
                if m.contains("attn_q.weight") && m.contains("[64, 63]")),
            "{err:?}"
        );
    }

    #[test]
    fn a_partial_rope_is_refused_rather_than_rotated_whole() {
        let model = fixture::model_with("llama", |m| {
            fixture::set_arch_key(m, "rope.dimension_count", GgufValue::U32(8));
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        let err = build(&mut g, &model, &config, 4, 16).unwrap_err();
        assert!(
            matches!(&err, GgufError::UnsupportedArchitecture(m)
                if m.contains("rope.dimension_count")),
            "{err:?}"
        );
    }

    #[test]
    fn attention_softcapping_is_refused_rather_than_dropped() {
        let model = fixture::model_with("gemma2", |m| {
            fixture::set_arch_key(m, "attn_logit_softcapping", GgufValue::F32(50.0));
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        let err = build(&mut g, &model, &config, 4, 16).unwrap_err();
        assert!(
            matches!(&err, GgufError::UnsupportedArchitecture(m)
                if m.contains("attn_logit_softcapping")),
            "{err:?}"
        );
    }

    #[test]
    fn final_softcapping_is_expressible_and_so_is_applied() {
        let plain = fixture::model("gemma2");
        let config_plain = ModelConfig::from_gguf(&plain).unwrap();
        let mut g0 = Graph::new();
        build(&mut g0, &plain, &config_plain, 4, 16).unwrap();

        let capped = fixture::model_with("gemma2", |m| {
            fixture::set_arch_key(m, "final_logit_softcapping", GgufValue::F32(30.0));
        });
        let config = ModelConfig::from_gguf(&capped).unwrap();
        assert_eq!(config.final_logit_softcap, Some(30.0));
        let mut g1 = Graph::new();
        build(&mut g1, &capped, &config, 4, 16).unwrap();

        let tanhs = |g: &Graph| {
            g.nodes()
                .iter()
                .filter(|n| matches!(n.op, crate::graph::Op::Tanh))
                .count()
        };
        assert_eq!(tanhs(&g0), 0);
        assert_eq!(tanhs(&g1), 1, "cap * tanh(x / cap) after the head");
    }

    #[test]
    fn a_sliding_window_reaches_the_attention_op() {
        let model = fixture::model_with("gemma2", |m| {
            fixture::set_arch_key(m, "attention.sliding_window", GgufValue::U32(8));
        });
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        build(&mut g, &model, &config, 4, 16).unwrap();
        let windows: Vec<u32> = g
            .nodes()
            .iter()
            .filter_map(|n| match n.op {
                crate::graph::Op::CachedBlockAttention { window_size, .. } => Some(window_size),
                _ => None,
            })
            .collect();
        // Gemma2 alternates, starting windowed.
        assert_eq!(windows, vec![8, 0], "layer 0 windowed, layer 1 full");
    }

    #[test]
    fn a_model_with_no_window_attends_fully_in_every_layer() {
        let (g, _, _) = build_fixture("llama");
        let windows: Vec<u32> = g
            .nodes()
            .iter()
            .filter_map(|n| match n.op {
                crate::graph::Op::CachedBlockAttention { window_size, .. } => Some(window_size),
                _ => None,
            })
            .collect();
        assert_eq!(windows, vec![0, 0]);
    }

    #[test]
    fn gemma_scales_its_embeddings_and_llama_does_not() {
        let scales = |arch: &str| {
            let (g, _, _) = build_fixture(arch);
            g.nodes()
                .iter()
                .filter(|n| matches!(n.op, crate::graph::Op::Scale { .. }))
                .count()
        };
        assert_eq!(scales("llama"), 0);
        assert!(scales("gemma") >= 1);
    }

    #[test]
    fn gemma_gates_with_gelu_where_llama_uses_the_fused_swiglu() {
        let count = |arch: &str, f: fn(&crate::graph::Op) -> bool| {
            let (g, _, _) = build_fixture(arch);
            g.nodes().iter().filter(|n| f(&n.op)).count()
        };
        assert_eq!(
            count("llama", |op| matches!(op, crate::graph::Op::SwiGLU)),
            2
        );
        assert_eq!(count("llama", |op| matches!(op, crate::graph::Op::Gelu)), 0);
        assert_eq!(
            count("gemma", |op| matches!(op, crate::graph::Op::SwiGLU)),
            0
        );
        assert_eq!(count("gemma", |op| matches!(op, crate::graph::Op::Gelu)), 2);
    }

    #[test]
    fn a_zero_block_or_cache_is_rejected() {
        let model = fixture::model("llama");
        let config = ModelConfig::from_gguf(&model).unwrap();
        let mut g = Graph::new();
        assert!(build(&mut g, &model, &config, 0, 16).is_err());
        assert!(build(&mut g, &model, &config, 4, 0).is_err());
    }

    #[test]
    fn gemma4_global_layer_handles_optional_attn_v_for_k_eq_v() {
        // Layer 0 in the gemma4 fixture is windowed; layer 1 is global.
        let mut model = fixture::model("gemma4");
        let config = ModelConfig::from_gguf(&model).unwrap();
        assert!(config.layer_is_windowed(0));
        assert!(!config.layer_is_windowed(1));

        // Omitting `blk.1.attn_v.weight` (real 26B-A4B layout) builds and
        // does not declare `blk.1.attn_v.weight` as a parameter.
        model.tensors.remove("blk.1.attn_v.weight");
        let mut g_k_eq_v = Graph::new();
        build(&mut g_k_eq_v, &model, &config, 4, 16).expect("k_eq_v global layer should build");
        let declared = declared_parameters(&g_k_eq_v);
        assert!(declared.contains_key("blk.0.attn_v.weight"));
        assert!(!declared.contains_key("blk.1.attn_v.weight"));

        // Providing `blk.1.attn_v.weight` declares and uses it via
        // `optional_parameter_names`.
        model.tensors.insert(
            "blk.1.attn_v.weight".to_string(),
            fixture::f32_tensor(vec![config.hidden_size, config.kv_dim_at(1)]),
        );
        let mut g_with_v = Graph::new();
        build(&mut g_with_v, &model, &config, 4, 16).expect("explicit global attn_v should build");
        assert!(declared_parameters(&g_with_v).contains_key("blk.1.attn_v.weight"));
        assert!(
            optional_parameter_names(&config)
                .iter()
                .any(|n| n == "blk.1.attn_v.weight")
        );

        // A windowed layer still requires `attn_v.weight`.
        model.tensors.remove("blk.0.attn_v.weight");
        let err = build(&mut Graph::new(), &model, &config, 4, 16).unwrap_err();
        assert!(
            matches!(err, GgufError::MissingTensor(ref m) if m.contains("blk.0.attn_v.weight"))
        );
    }

    #[test]
    fn gemma4_refuses_ple_tensors_when_ple_width_is_zero() {
        let mut model = fixture::model("gemma4");
        fixture::set_arch_key(
            &mut model,
            "embedding_length_per_layer_input",
            GgufValue::U32(0),
        );
        let config = ModelConfig::from_gguf(&model).unwrap();
        assert!(!config.has_per_layer_embeddings());
        let err = build(&mut Graph::new(), &model, &config, 4, 16).unwrap_err();
        assert!(matches!(err, GgufError::BadMetadata(_)), "{err:?}");
    }

    #[test]
    fn gemma4_moe_validation_rejects_bad_per_layer_widths_and_extra_expert_tensors() {
        // Sanity: the baseline MoE fixture builds cleanly.
        let baseline = fixture::gemma4_moe(true);
        let cfg = ModelConfig::from_gguf(&baseline).unwrap();
        build(&mut Graph::new(), &baseline, &cfg, 4, 16).expect("baseline moe fixture builds");

        // Zero expert width on layer 1 (not layer 0) must be rejected.
        let mut zero_l1 = fixture::gemma4_moe(true);
        fixture::set_arch_key(
            &mut zero_l1,
            "expert_feed_forward_length",
            GgufValue::Array(vec![GgufValue::U32(32), GgufValue::U32(0)]),
        );
        let cfg = ModelConfig::from_gguf(&zero_l1).unwrap();
        let err = build(&mut Graph::new(), &zero_l1, &cfg, 4, 16).unwrap_err();
        assert!(matches!(err, GgufError::BadMetadata(_)), "{err:?}");

        // Unknown expert bias tensor must be rejected.
        let mut extra_bias = fixture::gemma4_moe(true);
        extra_bias.tensors.insert(
            "blk.0.ffn_gate_exps.bias".to_string(),
            fixture::f32_tensor(vec![32, 8]),
        );
        let cfg = ModelConfig::from_gguf(&extra_bias).unwrap();
        let err = build(&mut Graph::new(), &extra_bias, &cfg, 4, 16).unwrap_err();
        assert!(
            matches!(err, GgufError::UnsupportedArchitecture(ref m) if m.contains("ffn_gate_exps.bias"))
        );

        // Carrying both fused and separate expert weights must be rejected.
        let mut duplicate = fixture::gemma4_moe(true);
        duplicate.tensors.insert(
            "blk.0.ffn_gate_exps.weight".to_string(),
            fixture::f32_tensor(vec![64, 32, 8]),
        );
        let cfg = ModelConfig::from_gguf(&duplicate).unwrap();
        let err = build(&mut Graph::new(), &duplicate, &cfg, 4, 16).unwrap_err();
        assert!(
            matches!(err, GgufError::UnsupportedArchitecture(ref m) if m.contains("ffn_gate_exps.weight"))
        );

        // `.experts.` style tensor must be rejected even on Gemma 4 MoE.
        let mut dotted = fixture::gemma4_moe(true);
        dotted.tensors.insert(
            "blk.0.experts.0.w1.weight".to_string(),
            fixture::f32_tensor(vec![64, 32]),
        );
        let cfg = ModelConfig::from_gguf(&dotted).unwrap();
        let err = build(&mut Graph::new(), &dotted, &cfg, 4, 16).unwrap_err();
        assert!(
            matches!(err, GgufError::UnsupportedArchitecture(ref m) if m.contains("experts.0"))
        );

        // Expert tensors on a layer missing `ffn_gate_inp.weight` must be rejected.
        let mut orphan = fixture::gemma4_moe(true);
        orphan.tensors.remove("blk.1.ffn_gate_inp.weight");
        let cfg = ModelConfig::from_gguf(&orphan).unwrap();
        let err = build(&mut Graph::new(), &orphan, &cfg, 4, 16).unwrap_err();
        assert!(
            matches!(err, GgufError::UnsupportedArchitecture(_)),
            "{err:?}"
        );
    }

    /// Independent `f64` reference for a single Gemma 4 MoE layer checking both
    /// the pre-`post_ffw_norm_2` sparse expert sum (`cur_moe`) and the full
    /// combined layer output (`ffn_out`) with a tight relative tolerance, plus
    /// exact fused-vs-separate agreement. Checking `cur_moe` before its norm
    /// makes router `1/sqrt(H)` scaling, `2^-14` renorm, `ffn_down_exps.scale`,
    /// and gate/up ordering immediately visible.
    #[test]
    fn gemma4_moe_layer_matches_f64_reference_and_fused_separate_agree() {
        let fused_model = fixture::gemma4_moe(true);
        let sep_model = fixture::gemma4_moe(false);
        let cfg = ModelConfig::from_gguf(&fused_model).unwrap();
        let (t, h, ffn_w, n_expert, n_used, ffn_exp) = (
            3usize,
            cfg.hidden_size,
            cfg.layer_ffn_size(0),
            cfg.expert_count,
            cfg.expert_used_count,
            cfg.expert_ffn_size_at(0),
        );
        let eps = cfg.norm_eps as f64;
        let x_in: Vec<f32> = (0..t * h)
            .map(|i| (((i * 29 + 11) % 199) as f32 / 199.0 - 0.5) * 1.6)
            .collect();

        // Direct f64 reference for layer 0 from raw GGUF tensors.
        let mat = |name: &str| -> Vec<f64> {
            fused_model.tensors[name]
                .to_f32_rows()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect()
        };
        let vec1 = |name: &str| -> Vec<f64> {
            fused_model.tensors[name]
                .to_f32()
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect()
        };
        let rms = |x: &[f64], w: &[f64]| -> Vec<f64> {
            let inv = 1.0 / (x.iter().map(|&v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
            x.iter().zip(w).map(|(&v, &s)| v * inv * s).collect()
        };
        let mv = |x: &[f64], w: &[f64], rows: usize, cols: usize| -> Vec<f64> {
            (0..rows)
                .map(|r| {
                    w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x)
                        .map(|(&a, &b)| a * b)
                        .sum()
                })
                .collect()
        };
        let gelu = |v: f64| -> f64 {
            v / (1.0 + (-2.0 * 0.7978845608028654 * (v + 0.044715 * v * v * v)).exp())
        };

        let mut ref_cur_moe = Vec::with_capacity(t * h);
        let mut ref_out = Vec::with_capacity(t * h);
        let gu_all = mat("blk.0.ffn_gate_up_exps.weight");
        let down_all = mat("blk.0.ffn_down_exps.weight");
        let down_scale = vec1("blk.0.ffn_down_exps.scale");
        for row in 0..t {
            let x: Vec<f64> = x_in[row * h..(row + 1) * h]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let mlp_in = rms(&x, &vec1("blk.0.ffn_norm.weight"));
            let g0 = mv(&mlp_in, &mat("blk.0.ffn_gate.weight"), ffn_w, h);
            let u0 = mv(&mlp_in, &mat("blk.0.ffn_up.weight"), ffn_w, h);
            let a0: Vec<f64> = g0.iter().zip(&u0).map(|(&g, &u)| gelu(g) * u).collect();
            let cur_mlp = rms(
                &mv(&a0, &mat("blk.0.ffn_down.weight"), h, ffn_w),
                &vec1("blk.0.post_ffw_norm_1.weight"),
            );

            let r_scaled: Vec<f64> = rms(&x, &vec1("blk.0.ffn_gate_inp.scale"))
                .into_iter()
                .map(|v| v / (h as f64).sqrt())
                .collect();
            let r_logits = mv(&r_scaled, &mat("blk.0.ffn_gate_inp.weight"), n_expert, h);
            let r_max = r_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = r_logits.iter().map(|&v| (v - r_max).exp()).collect();
            let exps_sum: f64 = exps.iter().sum();
            let probs: Vec<f64> = exps.into_iter().map(|v| v / exps_sum).collect();
            let mut order: Vec<usize> = (0..n_expert).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            let top = &order[..n_used];
            let top_sum = top
                .iter()
                .map(|&e| probs[e])
                .sum::<f64>()
                .max(1.0 / 16384.0);

            let moe_in = rms(&x, &vec1("blk.0.pre_ffw_norm_2.weight"));
            let mut cur_moe = vec![0.0f64; h];
            for &e in top {
                let w = (probs[e] / top_sum) * down_scale[e];
                let stride = 2 * ffn_exp * h;
                let half = ffn_exp * h;
                let eg = mv(&moe_in, &gu_all[e * stride..e * stride + half], ffn_exp, h);
                let eu = mv(
                    &moe_in,
                    &gu_all[e * stride + half..(e + 1) * stride],
                    ffn_exp,
                    h,
                );
                let ea: Vec<f64> = eg.iter().zip(&eu).map(|(&g, &u)| gelu(g) * u).collect();
                let eo = mv(
                    &ea,
                    &down_all[e * h * ffn_exp..(e + 1) * h * ffn_exp],
                    h,
                    ffn_exp,
                );
                for d in 0..h {
                    cur_moe[d] += w * eo[d];
                }
            }
            ref_cur_moe.extend_from_slice(&cur_moe);
            let moe_normed = rms(&cur_moe, &vec1("blk.0.post_ffw_norm_2.weight"));
            let combined: Vec<f64> = cur_mlp
                .iter()
                .zip(&moe_normed)
                .map(|(&a, &b)| a + b)
                .collect();
            ref_out.extend(rms(&combined, &vec1("blk.0.post_ffw_norm.weight")));
        }

        let run_layer = |model: &GgufModel| -> (Vec<f32>, Vec<f32>) {
            let mut g = Graph::new();
            let x = g.input("x", &[t, h]);
            let out = gemma4_moe_feed_forward(&mut g, model, &cfg, "blk.0", 0, x, t, cfg.norm_eps)
                .unwrap();
            // Locate `cur_moe` directly before `post_ffw_norm_2` so the norm
            // cannot mask scale/renorm/router-temperature bugs.
            let post2_param = g
                .nodes()
                .iter()
                .find(|n| matches!(&n.op, Op::Parameter { name } if name == "blk.0.post_ffw_norm_2.weight"))
                .unwrap()
                .id;
            let pre_post2 = g
                .nodes()
                .iter()
                .find(|n| matches!(n.op, Op::RmsNorm { .. }) && n.inputs[1] == post2_param)
                .unwrap()
                .inputs[0];
            g.set_outputs(vec![pre_post2, out]);

            let mut session = crate::build_inference_session(&g);
            crate::load::gguf::weights::load(&mut session, model, &cfg).unwrap();
            session.set_input("x", &x_in);
            session.step();
            session.wait();
            let mut moe = vec![0.0f32; t * h];
            let mut full = vec![0.0f32; t * h];
            session.read_output_by_index(0, &mut moe);
            session.read_output_by_index(1, &mut full);
            (moe, full)
        };

        let rel_err = |a: &[f32], b: &[f64]| -> f64 {
            let num: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| (f64::from(x) - y).abs())
                .fold(0.0, f64::max);
            let den: f64 = b.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-12);
            num / den
        };

        let (fused_moe, fused_out) = run_layer(&fused_model);
        let (sep_moe, sep_out) = run_layer(&sep_model);

        assert!(
            rel_err(&fused_moe, &ref_cur_moe) < 1e-4,
            "fused pre-norm cur_moe rel_err={}",
            rel_err(&fused_moe, &ref_cur_moe)
        );
        assert!(
            rel_err(&fused_out, &ref_out) < 1e-4,
            "fused ffn_out rel_err={}",
            rel_err(&fused_out, &ref_out)
        );
        assert!(
            rel_err(&sep_moe, &ref_cur_moe) < 1e-4,
            "separate pre-norm cur_moe rel_err={}",
            rel_err(&sep_moe, &ref_cur_moe)
        );
        let sep_vs_fused_moe = rel_err(
            &sep_moe,
            &fused_moe.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        let sep_vs_fused_out = rel_err(
            &sep_out,
            &fused_out.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        assert!(
            sep_vs_fused_moe < 1e-5 && sep_vs_fused_out < 1e-5,
            "fused vs separate differ: moe={sep_vs_fused_moe}, out={sep_vs_fused_out}"
        );
    }

    #[test]
    fn gemma4_windowed_layers_use_ring_kv_cache_and_global_stays_linear() {
        let model = fixture::model("gemma4");
        let config = ModelConfig::from_gguf(&model).unwrap();
        // Fixture has layer 0 windowed and layer 1 global.
        let window = config.sliding_window.expect("gemma4 fixture has window");
        assert!(config.layer_is_windowed(0));
        assert!(!config.layer_is_windowed(1));

        // Direct `build` (default `shared_block_size: None`) keeps linear
        // `[max_seq_len, kv_dim]` caches so arbitrary block sizes share buffers.
        let mut g_lin_pre = Graph::new();
        let lin_pre = build(&mut g_lin_pre, &model, &config, 5, 256).unwrap();
        g_lin_pre.set_outputs(lin_pre.outputs());
        let mut g_lin_dec = Graph::new();
        let lin_dec = build(&mut g_lin_dec, &model, &config, 1, 256).unwrap();
        g_lin_dec.set_outputs(lin_dec.outputs());
        assert_eq!(g_lin_pre.node(lin_pre.k_caches[0]).ty.shape[0], 256);
        assert_eq!(g_lin_dec.node(lin_dec.k_caches[0]).ty.shape[0], 256);
        let mut s_pre = crate::build_inference_session(&g_lin_pre);
        let mut cfg = crate::SessionConfig::inference_from_env_on(s_pre.context());
        cfg.share_parameters_from = Some(&mut s_pre);
        let s_dec = crate::build(&g_lin_dec, cfg).0;
        for layer in 0..2 {
            assert!(s_dec.shares_parameter(&s_pre, &ModelGraph::k_cache_name(layer)));
            assert!(s_dec.shares_parameter(&s_pre, &ModelGraph::v_cache_name(layer)));
        }

        // Opting in with `shared_block_size: Some(5)` gives layer 0 a ring of
        // `window + 4` rows while layer 1 stays linear, and both still share.
        let opts = BuildOptions {
            shared_block_size: Some(5),
            ..Default::default()
        };
        let mut g_prefill = Graph::new();
        let built_prefill = build_with_options(&mut g_prefill, &model, &config, 5, 256, opts)
            .expect("prefill graph builds");
        g_prefill.set_outputs(built_prefill.outputs());
        let mut g_decode = Graph::new();
        let built_decode = build_with_options(&mut g_decode, &model, &config, 1, 256, opts)
            .expect("decode graph builds");
        g_decode.set_outputs(built_decode.outputs());

        for (g, built) in [(&g_prefill, &built_prefill), (&g_decode, &built_decode)] {
            assert_eq!(g.node(built.k_caches[0]).ty.shape[0], window + 4);
            assert_eq!(g.node(built.v_caches[0]).ty.shape[0], window + 4);
            assert_eq!(g.node(built.k_caches[1]).ty.shape[0], 256);
            assert_eq!(g.node(built.v_caches[1]).ty.shape[0], 256);

            let rings: Vec<bool> = g
                .nodes()
                .iter()
                .filter_map(|n| match n.op {
                    crate::graph::Op::CachedBlockAttention { ring, .. } => Some(ring),
                    _ => None,
                })
                .collect();
            assert_eq!(rings, vec![true, false]);
        }
        let mut r_pre = crate::build_inference_session(&g_prefill);
        let mut r_cfg = crate::SessionConfig::inference_from_env_on(r_pre.context());
        r_cfg.share_parameters_from = Some(&mut r_pre);
        let r_dec = crate::build(&g_decode, r_cfg).0;
        for layer in 0..2 {
            assert!(r_dec.shares_parameter(&r_pre, &ModelGraph::k_cache_name(layer)));
            assert!(r_dec.shares_parameter(&r_pre, &ModelGraph::v_cache_name(layer)));
        }
    }
}
