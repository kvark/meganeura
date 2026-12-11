//! SmolLM2 model definition for meganeura.
//!
//! Builds the computation graph for SmolLM2-135M inference.
//! Architecture: decoder-only transformer with GQA, RoPE, RMSNorm, SwiGLU.

use crate::graph::{Graph, NodeId};

/// How the large projection weights are stored on the GPU.
///
/// This is a deployment choice, not a model hyperparameter, so it is a
/// builder argument rather than a [`Config`] field — that struct
/// mirrors the published `config.json`.
///
/// Only the seven per-layer projections (q/k/v/o, gate/up/down) and an
/// untied `lm_head` are affected by [`ProjectionWeights::Q4`]. With
/// [`ProjectionWeights::Q8`] and `hidden_size % 32 == 0`, the embedding table
/// is also stored as Q8_0 (`[hidden, vocab]`), sharing one buffer across
/// `embedding_q8` and a tied `matmul` LM head. Norm weights stay f32.
/// On SmolLM2-135M the projections are ~106M of the 135M parameters.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ProjectionWeights {
    /// Full precision.
    #[default]
    F32,
    /// Asymmetric Q4 (~5 bits/element), dequantized in the matmul.
    Q4,
    /// Symmetric Q8_0 (~9 bits/element) for projections and (when
    /// `hidden_size % 32 == 0`) the embedding table / tied LM head.
    ///
    /// Note: when stored as Q8_0, `model.embed_tokens.weight` has shape
    /// `[hidden, vocab]` (transposed relative to `[vocab, hidden]`) so its
    /// blocks run along `hidden` for both `embedding_q8` and tied `matmul`.
    Q8,
}

/// A projection weight in the requested format.
///
/// Block formats pack 32 elements along K, so a K that is not a multiple of 32
/// stays f32; every SmolLM2 shape in this file satisfies the constraint, so
/// this only guards hand-written configs.
fn projection(g: &mut Graph, weights: ProjectionWeights, name: &str, shape: &[usize]) -> NodeId {
    if !shape[0].is_multiple_of(32) {
        return g.parameter(name, shape);
    }
    match weights {
        ProjectionWeights::F32 => g.parameter(name, shape),
        ProjectionWeights::Q4 => g.parameter_q4(name, shape),
        ProjectionWeights::Q8 => g.parameter_q8(name, shape),
    }
}

fn embedding_input(
    g: &mut Graph,
    weights: ProjectionWeights,
    config: &Config,
    token_ids: NodeId,
) -> (NodeId, NodeId, bool) {
    let hidden = config.hidden_size;
    if weights == ProjectionWeights::Q8 && hidden.is_multiple_of(32) {
        let embed_weight =
            g.parameter_q8("model.embed_tokens.weight", &[hidden, config.vocab_size]);
        let x = g.embedding_q8(token_ids, embed_weight);
        (embed_weight, x, true)
    } else {
        let embed_weight = g.parameter("model.embed_tokens.weight", &[config.vocab_size, hidden]);
        let x = g.embedding(token_ids, embed_weight);
        (embed_weight, x, false)
    }
}

/// Hyperparameters for a SmolLM2 model instance.
///
/// Values correspond to the `config.json` published alongside the
/// HuggingFace model weights.
pub struct Config {
    /// Vocabulary size (number of token embeddings).
    pub vocab_size: usize,
    /// Dimensionality of the transformer hidden state.
    pub hidden_size: usize,
    /// Number of transformer decoder blocks.
    pub num_hidden_layers: usize,
    /// Number of query heads in grouped-query attention (GQA).
    pub num_attention_heads: u32,
    /// Number of key/value heads (fewer than query heads for GQA).
    pub num_key_value_heads: u32,
    /// Inner dimension of the SwiGLU feed-forward network.
    pub intermediate_size: usize,
    /// Epsilon for RMSNorm numerical stability.
    pub rms_norm_eps: f32,
    /// Base frequency for Rotary Position Embeddings (RoPE).
    pub rope_theta: f32,
    /// Whether lm_head shares weights with embed_tokens (default: true for Llama-style).
    pub tie_word_embeddings: bool,
}

impl Config {
    /// SmolLM2-135M configuration.
    pub fn smollm2_135m() -> Self {
        Self {
            vocab_size: 49152,
            hidden_size: 576,
            num_hidden_layers: 30,
            num_attention_heads: 9,
            num_key_value_heads: 3,
            intermediate_size: 1536,
            rms_norm_eps: 1e-5,
            // SmolLM2 publishes this under rope_scaling.rope_theta rather
            // than the legacy top-level rope_theta field.
            rope_theta: 100000.0,
            tie_word_embeddings: true,
        }
    }

    /// Tiny configuration for unit tests (fast compilation and execution).
    pub fn small_test() -> Self {
        Self {
            vocab_size: 64,
            hidden_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            tie_word_embeddings: true,
        }
    }

    /// Medium configuration for gradient flow tests (enough layers to trigger
    /// optimizer fusions, but fast enough for CI).
    pub fn medium_test() -> Self {
        Self {
            vocab_size: 64,
            hidden_size: 128,
            num_hidden_layers: 8,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            intermediate_size: 256,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            tie_word_embeddings: true,
        }
    }

    pub fn head_dim(&self) -> u32 {
        self.hidden_size as u32 / self.num_attention_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads as usize * self.head_dim() as usize
    }
}

/// Build the SmolLM2 inference graph.
///
/// Returns the logits output node ID. The graph expects:
/// - Input "token_ids": U32 tensor of shape `[seq_len]`
/// - Parameters named following the safetensors convention:
///   `model.embed_tokens.weight`, `model.layers.{i}.input_layernorm.weight`, etc.
pub fn build_graph(g: &mut Graph, config: &Config, seq_len: usize) -> NodeId {
    let hidden = config.hidden_size;
    let kv_dim = config.kv_dim();
    let ffn = config.intermediate_size;
    let eps = config.rms_norm_eps;
    let theta = config.rope_theta;

    // Token embedding
    let token_ids = g.input_u32("token_ids", &[seq_len]);
    let embed_weight = g.parameter("model.embed_tokens.weight", &[config.vocab_size, hidden]);
    let mut x = g.embedding(token_ids, embed_weight);

    // Transformer layers
    for i in 0..config.num_hidden_layers {
        let prefix = format!("model.layers.{}", i);

        // Pre-attention RMSNorm
        let ln1_w = g.parameter(&format!("{}.input_layernorm.weight", prefix), &[hidden]);
        let h = g.rms_norm(x, ln1_w, eps);

        // QKV projections (weights are [out, in] in HF, we transpose during loading)
        let wq = g.parameter(
            &format!("{}.self_attn.q_proj.weight", prefix),
            &[hidden, hidden],
        );
        let wk = g.parameter(
            &format!("{}.self_attn.k_proj.weight", prefix),
            &[hidden, kv_dim],
        );
        let wv = g.parameter(
            &format!("{}.self_attn.v_proj.weight", prefix),
            &[hidden, kv_dim],
        );

        let q = g.matmul(h, wq); // [seq, hidden]
        let k = g.matmul(h, wk); // [seq, kv_dim]
        let v = g.matmul(h, wv); // [seq, kv_dim]

        // RoPE
        let q = g.rope(q, theta, config.head_dim());
        let k = g.rope(k, theta, config.head_dim());

        // Causal attention with GQA
        let attn = g.causal_attention(
            q,
            k,
            v,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim(),
        );

        // Output projection
        let wo = g.parameter(
            &format!("{}.self_attn.o_proj.weight", prefix),
            &[hidden, hidden],
        );
        let attn_out = g.matmul(attn, wo);

        // Residual connection
        x = g.add(x, attn_out);

        // Post-attention RMSNorm
        let ln2_w = g.parameter(
            &format!("{}.post_attention_layernorm.weight", prefix),
            &[hidden],
        );
        let h = g.rms_norm(x, ln2_w, eps);

        // SwiGLU FFN
        let w_gate = g.parameter(&format!("{}.mlp.gate_proj.weight", prefix), &[hidden, ffn]);
        let w_up = g.parameter(&format!("{}.mlp.up_proj.weight", prefix), &[hidden, ffn]);
        let w_down = g.parameter(&format!("{}.mlp.down_proj.weight", prefix), &[ffn, hidden]);

        let gate = g.matmul(h, w_gate); // [seq, ffn]
        let up = g.matmul(h, w_up); // [seq, ffn]
        let ffn_out = g.swiglu(gate, up);
        let ffn_out = g.matmul(ffn_out, w_down); // [seq, hidden]

        // Residual connection
        x = g.add(x, ffn_out);
    }

    // Final RMSNorm
    let final_ln_w = g.parameter("model.norm.weight", &[hidden]);
    x = g.rms_norm(x, final_ln_w, eps);

    // LM head
    if config.tie_word_embeddings {
        // Weight tying: reuse embed_tokens (shape [vocab, hidden]) via matmul_bt
        // x @ embed_weight^T = [seq, hidden] @ [hidden, vocab] = [seq, vocab]
        g.matmul_bt(x, embed_weight)
    } else {
        let lm_head = g.parameter("lm_head.weight", &[hidden, config.vocab_size]);
        g.matmul(x, lm_head) // [seq, vocab]
    }
}

/// Build the SmolLM2 training graph (forward + cross-entropy loss).
///
/// Returns the loss node. The graph expects:
/// - Input "token_ids": U32 tensor of shape `[seq_len]`
/// - Input "labels": f32 one-hot tensor of shape `[seq_len, vocab_size]`
pub fn build_training_graph(config: &Config, seq_len: usize) -> Graph {
    let mut g = Graph::new();
    let logits = build_graph(&mut g, config, seq_len);
    let labels = g.input("labels", &[seq_len, config.vocab_size]);
    let loss = g.cross_entropy_loss(logits, labels);
    g.set_outputs(vec![loss]);
    g
}

/// Build the SmolLM2 prefill graph.
///
/// Processes the full prompt and outputs logits plus K/V tensors per layer
/// as graph outputs for initializing the decode cache.
///
/// Returns (logits, k_outputs, v_outputs) where k/v_outputs are per-layer.
pub fn build_prefill_graph(
    g: &mut Graph,
    config: &Config,
    seq_len: usize,
) -> (NodeId, Vec<NodeId>, Vec<NodeId>) {
    build_prefill_graph_with(g, config, seq_len, ProjectionWeights::F32)
}

/// [`build_prefill_graph`] with the projection weight format chosen.
///
/// Prefill runs `seq_len` rows, so its matmuls take the tiled path,
/// which has had a Q4 variant all along.
pub fn build_prefill_graph_with(
    g: &mut Graph,
    config: &Config,
    seq_len: usize,
    weights: ProjectionWeights,
) -> (NodeId, Vec<NodeId>, Vec<NodeId>) {
    let hidden = config.hidden_size;
    let kv_dim = config.kv_dim();
    let ffn = config.intermediate_size;
    let eps = config.rms_norm_eps;
    let theta = config.rope_theta;

    let token_ids = g.input_u32("token_ids", &[seq_len]);
    let (embed_weight, mut x, embed_q8) = embedding_input(g, weights, config, token_ids);

    let mut k_outputs = Vec::new();
    let mut v_outputs = Vec::new();

    for i in 0..config.num_hidden_layers {
        let prefix = format!("model.layers.{}", i);

        let ln1_w = g.parameter(&format!("{}.input_layernorm.weight", prefix), &[hidden]);
        let h = g.rms_norm(x, ln1_w, eps);

        let wq = projection(
            g,
            weights,
            &format!("{}.self_attn.q_proj.weight", prefix),
            &[hidden, hidden],
        );
        let wk = projection(
            g,
            weights,
            &format!("{}.self_attn.k_proj.weight", prefix),
            &[hidden, kv_dim],
        );
        let wv = projection(
            g,
            weights,
            &format!("{}.self_attn.v_proj.weight", prefix),
            &[hidden, kv_dim],
        );

        let q = g.matmul(h, wq);
        let k = g.matmul(h, wk);
        let v = g.matmul(h, wv);

        let q = g.rope(q, theta, config.head_dim());
        let k = g.rope(k, theta, config.head_dim());

        // Save K/V for cache initialization
        k_outputs.push(k);
        v_outputs.push(v);

        let attn = g.causal_attention(
            q,
            k,
            v,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim(),
        );

        let wo = projection(
            g,
            weights,
            &format!("{}.self_attn.o_proj.weight", prefix),
            &[hidden, hidden],
        );
        let attn_out = g.matmul(attn, wo);
        x = g.add(x, attn_out);

        let ln2_w = g.parameter(
            &format!("{}.post_attention_layernorm.weight", prefix),
            &[hidden],
        );
        let h = g.rms_norm(x, ln2_w, eps);

        let w_gate = projection(
            g,
            weights,
            &format!("{}.mlp.gate_proj.weight", prefix),
            &[hidden, ffn],
        );
        let w_up = projection(
            g,
            weights,
            &format!("{}.mlp.up_proj.weight", prefix),
            &[hidden, ffn],
        );
        let w_down = projection(
            g,
            weights,
            &format!("{}.mlp.down_proj.weight", prefix),
            &[ffn, hidden],
        );

        let gate = g.matmul(h, w_gate);
        let up = g.matmul(h, w_up);
        let ffn_out = g.swiglu(gate, up);
        let ffn_out = g.matmul(ffn_out, w_down);

        x = g.add(x, ffn_out);
    }

    let final_ln_w = g.parameter("model.norm.weight", &[hidden]);
    x = g.rms_norm(x, final_ln_w, eps);

    let logits = if config.tie_word_embeddings {
        if embed_q8 {
            g.matmul(x, embed_weight)
        } else {
            g.matmul_bt(x, embed_weight)
        }
    } else {
        let lm_head = projection(g, weights, "lm_head.weight", &[hidden, config.vocab_size]);
        g.matmul(x, lm_head)
    };

    (logits, k_outputs, v_outputs)
}

/// Build the SmolLM2 decode graph (single-token with KV cache).
///
/// Processes 1 token, reads/writes KV cache, returns logits for 1 position.
/// `max_seq_len` is the pre-allocated cache size.
///
/// Returns (logits, k_cache_params, v_cache_params) where cache params are
/// the parameter NodeIds for pre-allocated cache buffers.
pub fn build_decode_graph(
    g: &mut Graph,
    config: &Config,
    max_seq_len: usize,
) -> (NodeId, Vec<NodeId>, Vec<NodeId>) {
    build_decode_graph_with(g, config, max_seq_len, ProjectionWeights::F32)
}

/// [`build_decode_graph`] with the projection weight format chosen.
///
/// Decode is a single row, which `compile.rs` sends to the K-split GEMV;
/// that shader has a Q4 variant, so quantized projections stay on the
/// fast path here.
pub fn build_decode_graph_with(
    g: &mut Graph,
    config: &Config,
    max_seq_len: usize,
    weights: ProjectionWeights,
) -> (NodeId, Vec<NodeId>, Vec<NodeId>) {
    let hidden = config.hidden_size;
    let kv_dim = config.kv_dim();
    let ffn = config.intermediate_size;
    let eps = config.rms_norm_eps;
    let theta = config.rope_theta;

    // Single token input
    let token_ids = g.input_u32("token_ids", &[1]);
    // Dynamic position for cache write (u32 scalar)
    let kv_pos = g.input_u32("kv_pos", &[1]);

    let (embed_weight, mut x, embed_q8) = embedding_input(g, weights, config, token_ids);

    let mut k_cache_params = Vec::new();
    let mut v_cache_params = Vec::new();

    for i in 0..config.num_hidden_layers {
        let prefix = format!("model.layers.{}", i);

        let ln1_w = g.parameter(&format!("{}.input_layernorm.weight", prefix), &[hidden]);
        let h = g.rms_norm(x, ln1_w, eps);

        let wq = projection(
            g,
            weights,
            &format!("{}.self_attn.q_proj.weight", prefix),
            &[hidden, hidden],
        );
        let wk = projection(
            g,
            weights,
            &format!("{}.self_attn.k_proj.weight", prefix),
            &[hidden, kv_dim],
        );
        let wv = projection(
            g,
            weights,
            &format!("{}.self_attn.v_proj.weight", prefix),
            &[hidden, kv_dim],
        );

        let q = g.matmul(h, wq); // [1, hidden]
        let k = g.matmul(h, wk); // [1, kv_dim]
        let v = g.matmul(h, wv); // [1, kv_dim]

        // RoPE with dynamic position offset from kv_pos input
        let q = g.rope_dynamic_offset(q, theta, kv_pos, config.head_dim());
        let k = g.rope_dynamic_offset(k, theta, kv_pos, config.head_dim());

        // Pre-allocated KV cache buffers (treated as mutable parameters)
        let k_cache = g.parameter(&format!("kv_cache.layer.{}.k", i), &[max_seq_len, kv_dim]);
        let v_cache = g.parameter(&format!("kv_cache.layer.{}.v", i), &[max_seq_len, kv_dim]);
        k_cache_params.push(k_cache);
        v_cache_params.push(v_cache);

        // Write new K/V into cache at kv_pos
        let k_updated = g.cache_write(k, k_cache, kv_pos);
        let v_updated = g.cache_write(v, v_cache, kv_pos);

        // Cached attention: Q attends to the full cache. It must consume the
        // *written* caches, not the raw parameters: with no data dependency
        // the scheduler is free to order the K write after the attention
        // that reads it, which leaves the current token's K missing from
        // the cache and makes the result racy.
        let attn = g.cached_attention(
            q,
            k_updated,
            v_updated,
            kv_pos,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim(),
        );

        let wo = projection(
            g,
            weights,
            &format!("{}.self_attn.o_proj.weight", prefix),
            &[hidden, hidden],
        );
        let attn_out = g.matmul(attn, wo);
        x = g.add(x, attn_out);

        let ln2_w = g.parameter(
            &format!("{}.post_attention_layernorm.weight", prefix),
            &[hidden],
        );
        let h = g.rms_norm(x, ln2_w, eps);

        let w_gate = projection(
            g,
            weights,
            &format!("{}.mlp.gate_proj.weight", prefix),
            &[hidden, ffn],
        );
        let w_up = projection(
            g,
            weights,
            &format!("{}.mlp.up_proj.weight", prefix),
            &[hidden, ffn],
        );
        let w_down = projection(
            g,
            weights,
            &format!("{}.mlp.down_proj.weight", prefix),
            &[ffn, hidden],
        );

        let gate = g.matmul(h, w_gate);
        let up = g.matmul(h, w_up);
        let ffn_out = g.swiglu(gate, up);
        let ffn_out = g.matmul(ffn_out, w_down);

        x = g.add(x, ffn_out);
    }

    let final_ln_w = g.parameter("model.norm.weight", &[hidden]);
    x = g.rms_norm(x, final_ln_w, eps);

    let logits = if config.tie_word_embeddings {
        if embed_q8 {
            g.matmul(x, embed_weight) // [1, vocab]
        } else {
            g.matmul_bt(x, embed_weight)
        }
    } else {
        let lm_head = projection(g, weights, "lm_head.weight", &[hidden, config.vocab_size]);
        g.matmul(x, lm_head) // [1, vocab]
    };

    (logits, k_cache_params, v_cache_params)
}

/// Get all weight parameter names for SmolLM2.
pub fn weight_names(config: &Config) -> Vec<String> {
    let mut names = Vec::new();
    names.push("model.embed_tokens.weight".to_string());

    for i in 0..config.num_hidden_layers {
        let p = format!("model.layers.{}", i);
        names.push(format!("{}.input_layernorm.weight", p));
        names.push(format!("{}.self_attn.q_proj.weight", p));
        names.push(format!("{}.self_attn.k_proj.weight", p));
        names.push(format!("{}.self_attn.v_proj.weight", p));
        names.push(format!("{}.self_attn.o_proj.weight", p));
        names.push(format!("{}.post_attention_layernorm.weight", p));
        names.push(format!("{}.mlp.gate_proj.weight", p));
        names.push(format!("{}.mlp.up_proj.weight", p));
        names.push(format!("{}.mlp.down_proj.weight", p));
    }

    names.push("model.norm.weight".to_string());
    if !config.tie_word_embeddings {
        names.push("lm_head.weight".to_string());
    }
    names
}

/// Names of weight tensors that need transposing (linear layer weights).
pub fn transposed_weight_names(config: &Config) -> Vec<String> {
    let mut names = Vec::new();
    for i in 0..config.num_hidden_layers {
        let p = format!("model.layers.{}", i);
        names.push(format!("{}.self_attn.q_proj.weight", p));
        names.push(format!("{}.self_attn.k_proj.weight", p));
        names.push(format!("{}.self_attn.v_proj.weight", p));
        names.push(format!("{}.self_attn.o_proj.weight", p));
        names.push(format!("{}.mlp.gate_proj.weight", p));
        names.push(format!("{}.mlp.up_proj.weight", p));
        names.push(format!("{}.mlp.down_proj.weight", p));
    }
    if !config.tie_word_embeddings {
        names.push("lm_head.weight".to_string());
    }
    names
}
