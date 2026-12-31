//! Whisper model definition for meganeura.
//!
//! Encoder: 2 Conv1d layers → positional embedding → N transformer layers → LayerNorm.
//! Decoder: token and positional embeddings → N layers of cached
//! self-attention, attention over the encoder's states and an FFN →
//! LayerNorm → logits over the tied token embedding. It decodes a token a
//! run, as [`super::smollm2::build_decode_graph`] does.
//!
//! [`log_mel_spectrogram`] is the front end of both: the audio as the
//! encoder reads it.
//!
//! Reference: <https://arxiv.org/abs/2212.04356>
//! Weights: `openai/whisper-tiny` on HuggingFace

use crate::graph::{Graph, NodeId};

pub struct Config {
    pub d_model: usize,
    pub n_heads: u32,
    pub n_layers: usize,
    pub ffn_dim: usize,
    pub n_mels: usize,
    pub max_source_positions: usize,
    pub layer_norm_eps: f32,
    pub n_decoder_layers: usize,
    pub vocab_size: usize,
    /// The most tokens the decoder reads: the rows of its caches.
    pub max_target_positions: usize,
}

impl Config {
    pub fn whisper_tiny() -> Self {
        Self {
            d_model: 384,
            n_heads: 6,
            n_layers: 4,
            ffn_dim: 1536,
            n_mels: 80,
            max_source_positions: 1500,
            layer_norm_eps: 1e-5,
            n_decoder_layers: 4,
            vocab_size: 51865,
            max_target_positions: 448,
        }
    }

    pub fn whisper_base() -> Self {
        Self {
            d_model: 512,
            n_heads: 8,
            n_layers: 6,
            ffn_dim: 2048,
            n_decoder_layers: 6,
            ..Self::whisper_tiny()
        }
    }

    pub fn head_dim(&self) -> u32 {
        self.d_model as u32 / self.n_heads
    }
}

/// Build the Whisper encoder inference graph.
///
/// Input: `"mel"` with shape `[batch * n_mels * mel_len]` (flat NCHW with H=1).
/// Output: encoder hidden states `[batch * seq_len, d_model]` where
/// `seq_len = mel_len / 2` (due to stride-2 in conv2).
///
/// Weight names follow the HuggingFace convention:
/// `model.encoder.conv1.weight`, `model.encoder.layers.0.self_attn.q_proj.weight`, etc.
pub fn build_encoder(g: &mut Graph, config: &Config, batch: u32, mel_len: u32) -> NodeId {
    let d = config.d_model;
    let prefix = "model.encoder";

    // --- Conv stem ---
    // Conv1d is emulated as Conv2d with W=1, temporal axis on H.
    // Input layout: [batch, n_mels, mel_len, 1] (NCHW with W=1).
    // kernel: [out_c, in_c, kernel_h=3, kernel_w=1], padding on H only.
    let mel = g.input("mel", &[(batch * config.n_mels as u32 * mel_len) as usize]);

    // Conv1: (n_mels → d_model, kernel=3, stride=1, padding=1)
    let conv1_w = g.parameter(&format!("{prefix}.conv1.weight"), &[d * config.n_mels * 3]);
    let conv1_b = g.parameter(&format!("{prefix}.conv1.fused_bias"), &[d]);
    // Conv1d as Conv2d with H=mel_len, W=1. Padding on H only (temporal axis).
    let x = g.conv2d_hw(
        mel,
        conv1_w,
        batch,
        config.n_mels as u32,
        mel_len,
        1,
        d as u32,
        3,
        1,
        1,
        1,
        0,
    );
    let x = g.add_per_channel(x, conv1_b, d as u32, mel_len);
    let x = g.gelu_erf(x);

    // Conv2: (d_model → d_model, kernel=3, stride=2, padding=1 on H only)
    let seq_len = (mel_len + 2 - 3) / 2 + 1;
    let conv2_w = g.parameter(&format!("{prefix}.conv2.weight"), &[d * d * 3]);
    let conv2_b = g.parameter(&format!("{prefix}.conv2.fused_bias"), &[d]);
    let x = g.conv2d_hw(
        x, conv2_w, batch, d as u32, mel_len, 1, d as u32, 3, 1, 2, 1, 0,
    );
    let x = g.add_per_channel(x, conv2_b, d as u32, seq_len);
    let x = g.gelu_erf(x);

    // The conv output is [batch * d_model * seq_len] in NCHW(flat).
    // We need it as [batch * seq_len, d_model] for the transformer.
    // This is a reshape/transpose — since our IR is flat, we treat the
    // conv output as already shaped for the transformer by transposing
    // the channel and spatial dims. For now, use a parameter-based
    // positional embedding that adds directly.

    // Conv output is [d * seq_len] (1D flat, NCHW with batch=1, W=1).
    // Reshape to [d, seq_len] then transpose to [seq_len, d] for transformer.
    assert_eq!(batch, 1, "Whisper encoder currently supports batch=1 only");
    let x = g.reshape(x, &[d, seq_len as usize]);
    let x = g.transpose(x); // [d, seq_len] → [seq_len, d]

    // Add positional embedding
    let pos_embed = g.parameter(
        &format!("{prefix}.embed_positions.weight"),
        &[seq_len as usize, d],
    );
    // Hugging Face Whisper keeps its sinusoidal positional table frozen.
    let pos_embed = g.stop_gradient(pos_embed);
    let mut x = g.add(x, pos_embed);

    for i in 0..config.n_layers {
        let lname = format!("{prefix}.layers.{i}");
        let ln1_w = g.parameter(&format!("{lname}.self_attn_layer_norm.weight"), &[d]);
        let ln1_b = g.parameter(&format!("{lname}.self_attn_layer_norm.bias"), &[d]);
        let h = g.layer_norm(x, ln1_w, ln1_b, config.layer_norm_eps);

        // Self-attention: Q, K, V projections (k_proj has no bias in Whisper)
        let wq = g.parameter(&format!("{lname}.self_attn.q_proj.weight"), &[d, d]);
        let wk = g.parameter(&format!("{lname}.self_attn.k_proj.weight"), &[d, d]);
        let wv = g.parameter(&format!("{lname}.self_attn.v_proj.weight"), &[d, d]);
        let q_b = g.parameter(&format!("{lname}.self_attn.q_proj.bias"), &[d]);
        let v_b = g.parameter(&format!("{lname}.self_attn.v_proj.bias"), &[d]);

        let q = g.matmul(h, wq);
        let q = g.bias_add(q, q_b);
        let k = g.matmul(h, wk);
        let v = g.matmul(h, wv);
        let v = g.bias_add(v, v_b);

        let attn = g.full_attention(
            q,
            k,
            v,
            config.n_heads,
            config.n_heads, // no GQA in whisper
            config.head_dim(),
        );

        let wo = g.parameter(&format!("{lname}.self_attn.out_proj.weight"), &[d, d]);
        let wo_b = g.parameter(&format!("{lname}.self_attn.out_proj.bias"), &[d]);
        let attn_out = g.matmul(attn, wo);
        let attn_out = g.bias_add(attn_out, wo_b);
        x = g.add(x, attn_out);

        // FFN: LayerNorm → Linear → GELU → Linear → residual
        let ln2_w = g.parameter(&format!("{lname}.final_layer_norm.weight"), &[d]);
        let ln2_b = g.parameter(&format!("{lname}.final_layer_norm.bias"), &[d]);
        let h = g.layer_norm(x, ln2_w, ln2_b, config.layer_norm_eps);

        let ff1_w = g.parameter(&format!("{lname}.fc1.weight"), &[d, config.ffn_dim]);
        let ff1_b = g.parameter(&format!("{lname}.fc1.bias"), &[config.ffn_dim]);
        let h = g.matmul(h, ff1_w);
        let h = g.bias_add(h, ff1_b);
        let h = g.gelu_erf(h);

        let ff2_w = g.parameter(&format!("{lname}.fc2.weight"), &[config.ffn_dim, d]);
        let ff2_b = g.parameter(&format!("{lname}.fc2.bias"), &[d]);
        let h = g.matmul(h, ff2_w);
        let h = g.bias_add(h, ff2_b);
        x = g.add(x, h);
    }

    // Final layer norm
    let final_ln_w = g.parameter(&format!("{prefix}.layer_norm.weight"), &[d]);
    let final_ln_b = g.parameter(&format!("{prefix}.layer_norm.bias"), &[d]);
    g.layer_norm(x, final_ln_w, final_ln_b, config.layer_norm_eps)
}

/// The keys and values that the decoder's layers attend to, from the
/// encoder's states.
///
/// `audio` is the encoder's output, `[seq_len, d_model]`. Returns a key
/// and a value of that shape for every decoder layer. They depend on the
/// audio only, so a graph of their own computes them once for all the
/// tokens of a transcript: its outputs are the `cross` of
/// [`build_decode_graph`], through [`cross_inputs`].
pub fn build_cross_states(g: &mut Graph, config: &Config, audio: NodeId) -> Vec<(NodeId, NodeId)> {
    let d = config.d_model;
    (0..config.n_decoder_layers)
        .map(|i| {
            let attn = format!("model.decoder.layers.{i}.encoder_attn");
            let wk = g.parameter(&format!("{attn}.k_proj.weight"), &[d, d]);
            let wv = g.parameter(&format!("{attn}.v_proj.weight"), &[d, d]);
            let v_b = g.parameter(&format!("{attn}.v_proj.bias"), &[d]);
            let k = g.matmul(audio, wk);
            let v = g.matmul(audio, wv);
            let v = g.bias_add(v, v_b);
            (k, v)
        })
        .collect()
}

/// The outputs of [`build_cross_states`] as inputs of another graph:
/// `"cross.{layer}.k"` and `"cross.{layer}.v"`, each `[seq_len, d_model]`.
pub fn cross_inputs(g: &mut Graph, config: &Config, seq_len: usize) -> Vec<(NodeId, NodeId)> {
    (0..config.n_decoder_layers)
        .map(|i| {
            let k = g.input(&format!("cross.{i}.k"), &[seq_len, config.d_model]);
            let v = g.input(&format!("cross.{i}.v"), &[seq_len, config.d_model]);
            (k, v)
        })
        .collect()
}

/// Build the Whisper decode graph (single token with KV cache).
///
/// Inputs: `"token_ids"`, the token to read, and `"kv_pos"`, its position
/// in the transcript, each one `u32`. `cross` is a key and a value for
/// every layer, from [`build_cross_states`] in this graph or, through
/// [`cross_inputs`], in another.
///
/// Returns (logits, k_cache_params, v_cache_params): the logits of the
/// next token, `[1, vocab_size]`, and the parameters of the caches of the
/// self-attention, `"kv_cache.layer.{i}.k"` and `.v`, each
/// `[max_target_positions, d_model]`. A transcript starts at `kv_pos` 0:
/// what the caches held of an earlier one is never read.
pub fn build_decode_graph(
    g: &mut Graph,
    config: &Config,
    cross: &[(NodeId, NodeId)],
) -> (NodeId, Vec<NodeId>, Vec<NodeId>) {
    assert_eq!(cross.len(), config.n_decoder_layers);
    let d = config.d_model;
    let eps = config.layer_norm_eps;
    let prefix = "model.decoder";

    let token_ids = g.input_u32("token_ids", &[1]);
    let kv_pos = g.input_u32("kv_pos", &[1]);

    let embed_tokens = g.parameter(
        &format!("{prefix}.embed_tokens.weight"),
        &[config.vocab_size, d],
    );
    // Learned positions: a row of the table per position, as the token
    // embedding is a row per token.
    let embed_positions = g.parameter(
        &format!("{prefix}.embed_positions.weight"),
        &[config.max_target_positions, d],
    );
    let tokens = g.embedding(token_ids, embed_tokens);
    let positions = g.embedding(kv_pos, embed_positions);
    let mut x = g.add(tokens, positions);

    let mut k_cache_params = Vec::new();
    let mut v_cache_params = Vec::new();

    for (i, &(cross_k, cross_v)) in cross.iter().enumerate() {
        let lname = format!("{prefix}.layers.{i}");

        // Self-attention over the tokens so far (k_proj has no bias in Whisper).
        let ln_w = g.parameter(&format!("{lname}.self_attn_layer_norm.weight"), &[d]);
        let ln_b = g.parameter(&format!("{lname}.self_attn_layer_norm.bias"), &[d]);
        let h = g.layer_norm(x, ln_w, ln_b, eps);

        let wq = g.parameter(&format!("{lname}.self_attn.q_proj.weight"), &[d, d]);
        let wk = g.parameter(&format!("{lname}.self_attn.k_proj.weight"), &[d, d]);
        let wv = g.parameter(&format!("{lname}.self_attn.v_proj.weight"), &[d, d]);
        let q_b = g.parameter(&format!("{lname}.self_attn.q_proj.bias"), &[d]);
        let v_b = g.parameter(&format!("{lname}.self_attn.v_proj.bias"), &[d]);
        let q = g.matmul(h, wq);
        let q = g.bias_add(q, q_b);
        let k = g.matmul(h, wk);
        let v = g.matmul(h, wv);
        let v = g.bias_add(v, v_b);

        let k_cache = g.parameter(
            &format!("kv_cache.layer.{i}.k"),
            &[config.max_target_positions, d],
        );
        let v_cache = g.parameter(
            &format!("kv_cache.layer.{i}.v"),
            &[config.max_target_positions, d],
        );
        k_cache_params.push(k_cache);
        v_cache_params.push(v_cache);
        // The attention reads the written caches, not the parameters: see
        // `smollm2::build_decode_graph_with`.
        let k_updated = g.cache_write(k, k_cache, kv_pos);
        let v_updated = g.cache_write(v, v_cache, kv_pos);
        let attn = g.cached_attention(
            q,
            k_updated,
            v_updated,
            kv_pos,
            config.n_heads,
            config.n_heads,
            config.head_dim(),
        );

        let wo = g.parameter(&format!("{lname}.self_attn.out_proj.weight"), &[d, d]);
        let wo_b = g.parameter(&format!("{lname}.self_attn.out_proj.bias"), &[d]);
        let attn = g.matmul(attn, wo);
        let attn = g.bias_add(attn, wo_b);
        x = g.add(x, attn);

        // Attention over the encoder's states.
        let ln_w = g.parameter(&format!("{lname}.encoder_attn_layer_norm.weight"), &[d]);
        let ln_b = g.parameter(&format!("{lname}.encoder_attn_layer_norm.bias"), &[d]);
        let h = g.layer_norm(x, ln_w, ln_b, eps);

        let wq = g.parameter(&format!("{lname}.encoder_attn.q_proj.weight"), &[d, d]);
        let q_b = g.parameter(&format!("{lname}.encoder_attn.q_proj.bias"), &[d]);
        let q = g.matmul(h, wq);
        let q = g.bias_add(q, q_b);
        let attn = g.cross_attention(
            q,
            cross_k,
            cross_v,
            config.n_heads,
            config.n_heads,
            config.head_dim(),
        );

        let wo = g.parameter(&format!("{lname}.encoder_attn.out_proj.weight"), &[d, d]);
        let wo_b = g.parameter(&format!("{lname}.encoder_attn.out_proj.bias"), &[d]);
        let attn = g.matmul(attn, wo);
        let attn = g.bias_add(attn, wo_b);
        x = g.add(x, attn);

        // FFN: LayerNorm → Linear → GELU → Linear → residual
        let ln_w = g.parameter(&format!("{lname}.final_layer_norm.weight"), &[d]);
        let ln_b = g.parameter(&format!("{lname}.final_layer_norm.bias"), &[d]);
        let h = g.layer_norm(x, ln_w, ln_b, eps);

        let ff1_w = g.parameter(&format!("{lname}.fc1.weight"), &[d, config.ffn_dim]);
        let ff1_b = g.parameter(&format!("{lname}.fc1.bias"), &[config.ffn_dim]);
        let h = g.matmul(h, ff1_w);
        let h = g.bias_add(h, ff1_b);
        let h = g.gelu_erf(h);

        let ff2_w = g.parameter(&format!("{lname}.fc2.weight"), &[config.ffn_dim, d]);
        let ff2_b = g.parameter(&format!("{lname}.fc2.bias"), &[d]);
        let h = g.matmul(h, ff2_w);
        let h = g.bias_add(h, ff2_b);
        x = g.add(x, h);
    }

    let ln_w = g.parameter(&format!("{prefix}.layer_norm.weight"), &[d]);
    let ln_b = g.parameter(&format!("{prefix}.layer_norm.bias"), &[d]);
    let x = g.layer_norm(x, ln_w, ln_b, eps);

    // The output projection is the token embedding, transposed.
    let logits = g.matmul_bt(x, embed_tokens);

    (logits, k_cache_params, v_cache_params)
}

/// Samples of audio in a second, as Whisper reads it.
pub const SAMPLE_RATE: usize = 16_000;
/// Samples between two frames of the spectrogram: 100 frames a second.
pub const HOP_LENGTH: usize = 160;
/// Samples under the window of a frame.
const N_FFT: usize = 400;

/// The log-mel spectrogram of `samples`: the `"mel"` input of the encoder.
///
/// `samples` is mono audio at [`SAMPLE_RATE`], in -1 to 1. It is cut or
/// padded with silence to `mel_len` frames, 3000 for the 30 seconds the
/// model was trained on. Returns `[n_mels * mel_len]`, a row of frames
/// per mel band: the same values as OpenAI's `log_mel_spectrogram` gives.
///
/// The transform is the plain sum over a frame's samples, of tables: a
/// fifth of a second for 30 seconds of audio, on one thread.
pub fn log_mel_spectrogram(config: &Config, samples: &[f32], mel_len: usize) -> Vec<f32> {
    let bins = N_FFT / 2 + 1;
    let n_mels = config.n_mels;

    // The audio at its length, then reflected by half a window at both
    // ends, as `torch.stft` centers its frames.
    let len = mel_len * HOP_LENGTH;
    let at = |i: usize| samples.get(i).copied().unwrap_or(0.0) as f64;
    let pad = N_FFT / 2;
    assert!(
        len > pad,
        "audio of {mel_len} frames is too short to reflect"
    );
    let padded: Vec<f64> = (0..len + 2 * pad)
        .map(|i| {
            if i < pad {
                at(pad - i)
            } else if i < pad + len {
                at(i - pad)
            } else {
                at(2 * len + pad - i - 2)
            }
        })
        .collect();

    let turn = 2.0 * std::f64::consts::PI / N_FFT as f64;
    let window: Vec<f64> = (0..N_FFT)
        .map(|n| 0.5 - 0.5 * (turn * n as f64).cos())
        .collect();
    let (sin, cos): (Vec<f64>, Vec<f64>) = (0..N_FFT).map(|n| (turn * n as f64).sin_cos()).unzip();

    let filters = mel_filters(n_mels, bins);
    let mut mel = vec![0f32; n_mels * mel_len];
    let mut frame = vec![0f64; N_FFT];
    let mut power = vec![0f64; bins];
    for t in 0..mel_len {
        let start = t * HOP_LENGTH;
        for (n, value) in frame.iter_mut().enumerate() {
            *value = padded[start + n] * window[n];
        }
        for (k, power) in power.iter_mut().enumerate() {
            let (mut re, mut im) = (0.0, 0.0);
            let mut phase = 0;
            for &value in &frame {
                re += value * cos[phase];
                im -= value * sin[phase];
                phase += k;
                if phase >= N_FFT {
                    phase -= N_FFT;
                }
            }
            *power = re * re + im * im;
        }
        for (m, filter) in filters.chunks_exact(bins).enumerate() {
            let energy: f64 = filter.iter().zip(&power).map(|(f, p)| f * p).sum();
            mel[m * mel_len + t] = energy.max(1e-10).log10() as f32;
        }
    }

    // Within 8 of the loudest value, in units of 4 around -4.
    let floor = mel.iter().fold(f32::MIN, |max, &v| max.max(v)) - 8.0;
    for value in &mut mel {
        *value = (value.max(floor) + 4.0) / 4.0;
    }
    mel
}

/// The triangles of the mel bands over the bins of the transform,
/// `[n_mels * bins]`: librosa's `filters.mel` on Slaney's scale, each of
/// an area that its width divides, from 0 Hz to half the sample rate.
fn mel_filters(n_mels: usize, bins: usize) -> Vec<f64> {
    // Slaney's scale: linear to 1 kHz, logarithmic above it.
    const LINEAR: f64 = 200.0 / 3.0;
    const KNEE_HZ: f64 = 1000.0;
    const KNEE_MEL: f64 = KNEE_HZ / LINEAR;
    let step = 6.4f64.ln() / 27.0;
    let to_mel = |hz: f64| {
        if hz < KNEE_HZ {
            hz / LINEAR
        } else {
            KNEE_MEL + (hz / KNEE_HZ).ln() / step
        }
    };
    let to_hz = |mel: f64| {
        if mel < KNEE_MEL {
            mel * LINEAR
        } else {
            KNEE_HZ * (step * (mel - KNEE_MEL)).exp()
        }
    };

    let nyquist = SAMPLE_RATE as f64 / 2.0;
    let top = to_mel(nyquist);
    let edges: Vec<f64> = (0..n_mels + 2)
        .map(|i| to_hz(top * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut filters = vec![0f64; n_mels * bins];
    for (m, filter) in filters.chunks_exact_mut(bins).enumerate() {
        let (low, peak, high) = (edges[m], edges[m + 1], edges[m + 2]);
        for (bin, weight) in filter.iter_mut().enumerate() {
            let hz = nyquist * bin as f64 / (bins - 1) as f64;
            let rise = (hz - low) / (peak - low);
            let fall = (high - hz) / (high - peak);
            *weight = rise.min(fall).max(0.0) * 2.0 / (high - low);
        }
    }
    filters
}

/// Build a Whisper encoder training graph (forward + MSE loss on encoder output).
///
/// This synthetic objective keeps the timed work focused on the encoder and
/// matches the reference benchmark's `mean(encoder_output²)` objective.
pub fn build_training_graph(config: &Config, batch: u32, mel_len: u32) -> Graph {
    let mut g = Graph::new();
    let encoder_out = build_encoder(&mut g, config, batch, mel_len);
    let squared = g.mul(encoder_out, encoder_out);
    let loss = g.mean_all(squared);
    g.set_outputs(vec![loss]);
    g
}

/// Names of parameters that need transposing when loaded from HuggingFace.
///
/// HuggingFace stores Linear weights as `[out, in]`; meganeura expects `[in, out]`.
/// The token embedding is not one of them: the logits are a product with
/// its transpose as it is stored.
pub fn transposed_weight_names(config: &Config) -> Vec<String> {
    let mut names = Vec::new();
    for i in 0..config.n_layers {
        let l = format!("model.encoder.layers.{i}");
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            names.push(format!("{l}.self_attn.{proj}.weight"));
        }
        names.push(format!("{l}.fc1.weight"));
        names.push(format!("{l}.fc2.weight"));
    }
    for i in 0..config.n_decoder_layers {
        let l = format!("model.decoder.layers.{i}");
        for attn in ["self_attn", "encoder_attn"] {
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                names.push(format!("{l}.{attn}.{proj}.weight"));
            }
        }
        names.push(format!("{l}.fc1.weight"));
        names.push(format!("{l}.fc2.weight"));
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of OpenAI's `mel_filters.npz`, which the model was trained on.
    #[test]
    fn mel_filters_are_whispers() {
        let bins = N_FFT / 2 + 1;
        let filters = mel_filters(80, bins);
        let rows: [(usize, usize, &[f64]); 4] = [
            (0, 1, &[0.02486259490251541]),
            (1, 1, &[0.001990821911022067, 0.022871771827340126]),
            (
                45,
                51,
                &[
                    0.005156961735337973,
                    0.011507894843816757,
                    0.007301822770386934,
                    0.0011901655234396458,
                ],
            ),
            (
                79,
                186,
                &[
                    0.000366741674952209,
                    0.0008330700220540166,
                    0.0012993983691558242,
                ],
            ),
        ];
        for (band, first, values) in rows {
            let row = &filters[band * bins..][..bins];
            for (bin, &got) in row.iter().enumerate() {
                match bin.checked_sub(first).and_then(|at| values.get(at)) {
                    Some(&want) => assert!(
                        (got - want).abs() < 1e-8,
                        "band {band}, bin {bin}: {got} is not {want}"
                    ),
                    // Past the values listed of the last band, its triangle goes on.
                    None if band == 79 && bin > first => {}
                    None => assert_eq!(got, 0.0, "band {band}, bin {bin}"),
                }
            }
        }
    }

    #[test]
    fn silence_is_flat() {
        let config = Config::whisper_tiny();
        let mel = log_mel_spectrogram(&config, &[], 20);
        assert_eq!(mel.len(), config.n_mels * 20);
        // log10 of the floor of the energy, 1e-10, in units of 4 around -4.
        assert!(mel.iter().all(|&v| v == -1.5), "{:?}", &mel[..4]);
    }

    #[test]
    fn a_tone_is_its_band() {
        let config = Config::whisper_tiny();
        // Half a second at 1 kHz, bin 25 of the transform, then silence.
        let samples: Vec<f32> = (0..SAMPLE_RATE / 2)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let frames = 100;
        let mel = log_mel_spectrogram(&config, &samples, frames);
        let at = |band: usize, frame: usize| mel[band * frames + frame];

        // Band 26 is the one whose triangle peaks at bin 25.
        let loudest = (0..config.n_mels)
            .max_by(|&a, &b| at(a, 25).total_cmp(&at(b, 25)))
            .unwrap();
        assert_eq!(loudest, 26);
        // Nothing is more than 8 below the loudest value, 2 in these
        // units: the silence after the tone is at that floor.
        let top = mel.iter().fold(f32::MIN, |max, &v| max.max(v));
        assert!((0..frames).any(|frame| at(26, frame) == top));
        assert!((0..config.n_mels).all(|band| at(band, 90) == top - 2.0));
    }
}
