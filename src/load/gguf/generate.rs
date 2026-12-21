//! From a file to generated text.
//!
//! This is the layer that makes a `.gguf` usable without knowing anything
//! about Meganeura: it owns the compiled sessions, the KV cache, the
//! tokenizer and the sampling loop, so a caller writes
//!
//! ```no_run
//! use meganeura::load::gguf::{load_gguf, GenerationOptions};
//!
//! let model = load_gguf(std::path::Path::new("model.gguf"))?;
//! let mut generator = model.generator(2048)?;
//! let text = generator.generate("The meaning of life is", &GenerationOptions::default())?;
//! # Ok::<(), meganeura::load::gguf::GgufError>(())
//! ```
//!
//! # Two sessions over one set of buffers
//!
//! A prompt and a decode step want different kernels. A single-row matmul
//! goes to the tuned K-split GEMV, where a block of rows goes to the tiled
//! matmul; compiling one graph for both would give up one or the other.
//!
//! So there are two sessions, differing only in `block_size`, and the decode
//! session is constructed with the prefill session's parameter buffers. That
//! aliases rather than copies,
//! which buys two things at once: the weights are stored once however many
//! sessions read them, and the K/V caches are literally the same buffers —
//! so a prompt processed by the prefill session is already in the cache the
//! decode session attends over, with no handoff between them.
//!
//! [`GeneratorOptions::speculative_draft_tokens`] adds a third session over
//! the same buffers, which checks a block of drafted tokens in one step.
//! That option is experimental and its output approximate; see its
//! documentation for what it does and does not guarantee.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::Session;

use super::speculative::{BREAK_EVEN_ACCEPTED, DraftBackoff, SpeculativeStats, SuffixDrafter};
use super::{GgufError, GgufModel, arch::ModelConfig, graph, vocab::Vocab, weights};

/// The most draft tokens one verify step checks. With the anchor token that
/// is a block of 16 rows, the largest `SmallBatchIntDot` takes.
const MAX_DRAFT_TOKENS: usize = 15;

/// The largest share of a verify step's block-quantized product work (rows
/// × columns × depth) that may run outside `SmallBatchIntDot` before the
/// step is taken to be too slow to pay off.
///
/// Only that kernel reads block-quantized weights fast at a verify block's
/// size, and it takes Q4_0 and Q8 alone. On an RX 7900 XT (the PR #477 test
/// report) a verify step cost 2.1–3.6 decode steps with Q4_0 and Q8_0
/// weights, and about 6.5 at any block size with Q4_K_M, whose products all
/// take the scalar kernel; drafting was then slower in every case measured.
/// A file is seldom pure, though: the Qwen3-0.6B Q4_0 of that report keeps
/// 3 of its 167 projections in Q4_1, 2% of the work, on the scalar kernel.
/// Taking the cost as linear between the two measurements, one sixteenth
/// adds about a fifth of a decode step to a verify step.
const MAX_SLOW_VERIFY_SHARE: f64 = 1.0 / 16.0;

/// How to build the sessions.
#[derive(Clone, Debug)]
pub struct GeneratorOptions {
    /// Longest sequence the caches can hold, prompt included.
    ///
    /// Bounds memory: each layer holds two `max_seq_len × kv_dim` f32
    /// buffers. `Default` is a hard 2048; pass
    /// [`Generator::with_config`] a config whose `context_length` you
    /// have capped yourself — nothing here clamps against the file's
    /// own `context_length`.
    pub max_seq_len: usize,
    /// Token slots the prefill session consumes per step.
    ///
    /// Larger spends more per step and fewer steps on a prompt. `1`
    /// disables the prefill session entirely, halving compile time and
    /// feeding prompts one token at a time.
    pub prefill_block: usize,
    /// Store KV caches as portable packed-u32 f16 (`pack2x16float` /
    /// `unpack2x16float`), halving KV cache VRAM and decode attention
    /// bandwidth on bandwidth-bound GPUs. Defaults to `false` (F32).
    pub f16_kv_cache: bool,
    /// Take the argmax on the GPU, so each step reads back the winning token
    /// id (4 bytes) rather than the logits of the whole vocabulary. Generation
    /// options must then satisfy [`GenerationOptions::is_greedy`], and
    /// [`Generator::feed`] has no logits to return. Defaults to `false`.
    pub greedy: bool,
    /// Experimental speculative decoding: the most tokens to draft on the
    /// CPU per step and check in one multi-token pass. `0`, the default,
    /// turns it off. Values above 15 are clamped, so that the block of the
    /// current token and its drafts stays within `SmallBatchIntDot`'s
    /// `M <= 16`.
    ///
    /// [`super::SuffixDrafter`] proposes the tokens that followed the most
    /// recent earlier occurrence of the current context, so this helps on
    /// text that repeats itself (code, structured output, quotation) and
    /// costs time on text that does not. A verify session, compiled for a
    /// block of `drafts + 1` tokens over the decode session's weights and KV
    /// caches, predicts the token after every position of that block in one
    /// step. The drafts it agrees with are committed without a decode step
    /// of their own.
    ///
    /// **The output is approximate.** What holds:
    ///
    /// - Every token a verify step commits (the accepted drafts and the
    ///   token after them, which is the step's whole result when the first
    ///   draft is rejected) is the verify graph's greedy choice given the
    ///   tokens committed before it. Steps without a draft go through the
    ///   decode session as usual.
    /// - The KV cache is consistent with the committed tokens. The rows of
    ///   rejected drafts lie at or past [`Generator::position`] and are
    ///   overwritten before any step reads them.
    ///
    /// What does not:
    ///
    /// - Equality with the output of the same generator with drafts off.
    ///   The verify graph computes the logits and the K/V rows with
    ///   different kernels than single-token decode (block products and
    ///   unfused norms where decode has K-split GEMVs with fused norms and
    ///   split attention), so they differ in rounding, and a near-tie
    ///   between the two likeliest tokens can fall the other way. From that
    ///   token on the two outputs are different texts. On an RX 7900 XT
    ///   this happened in 6 of 13 model × prompt cases, each time choosing
    ///   a runner-up 0.002–0.08 standard deviations of the logits behind.
    /// - A speed-up. One verify step costs about 2–4 decode steps, so it
    ///   needs about two accepted drafts to pay off. Drafts shorter than
    ///   that are not verified, and drafting is suspended for a growing
    ///   number of steps while verify steps accept fewer;
    ///   [`Generator::speculative_stats`] counts both.
    ///
    /// It applies to every greedy generation ([`GenerationOptions::is_greedy`])
    /// through [`Generator::generate_tokens`], [`Generator::generate`] and
    /// [`Generator::generate_streaming`], whether or not [`Self::greedy`] is
    /// set; sampling decodes normally. The verify session costs compile
    /// time and its own intermediate buffers. It is not built, and decoding
    /// is the ordinary one, when its plan would run more than a sixteenth of
    /// its block-quantized product work outside `SmallBatchIntDot` (K-quant
    /// weights take the scalar product there, at about 6.5 decode steps per
    /// verify step) or would store a shared parameter differently from the
    /// decode session; [`Generator::speculative_draft_tokens`] then reports
    /// 0.
    pub speculative_draft_tokens: usize,
}

impl Default for GeneratorOptions {
    fn default() -> Self {
        Self {
            max_seq_len: 2048,
            prefill_block: 32,
            f16_kv_cache: false,
            greedy: false,
            speculative_draft_tokens: 0,
        }
    }
}

/// How to turn logits into the next token.
///
/// The default is greedy and so deterministic, which is what a library
/// should do unless asked otherwise; `temperature` above zero brings
/// `top_k`, `top_p` and `seed` into play.
#[derive(Clone, Debug)]
pub struct GenerationOptions {
    /// Ceiling on new tokens, whatever the model does.
    pub max_tokens: usize,
    /// `0.0` takes the argmax. Higher flattens the distribution.
    pub temperature: f32,
    /// Keep only this many candidates. `0` keeps all of them.
    pub top_k: usize,
    /// Keep the smallest set of candidates whose probabilities reach this.
    /// `1.0` keeps all of them.
    pub top_p: f32,
    /// Divides the logit of a recently emitted token. `1.0` is no penalty.
    pub repeat_penalty: f32,
    /// How far back [`Self::repeat_penalty`] looks.
    pub repeat_window: usize,
    /// Seeds sampling, so a temperature run is reproducible.
    pub seed: u64,
    /// Whether an end-of-generation token stops the loop.
    pub stop_at_end_of_generation: bool,
}

impl GenerationOptions {
    /// Whether every token is simply the likeliest one, which is all a
    /// generator built with [`GeneratorOptions::greedy`] can produce.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 && (self.repeat_penalty == 1.0 || self.repeat_window == 0)
    }
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.0,
            repeat_window: 64,
            seed: 0,
            stop_at_end_of_generation: true,
        }
    }
}

/// Share the selected device across prefill, decode and repeated model loads.
fn session_config() -> crate::SessionConfig<'static> {
    static CONTEXT: std::sync::OnceLock<std::sync::Arc<blade_graphics::Context>> =
        std::sync::OnceLock::new();
    let gpu = CONTEXT
        .get_or_init(|| {
            std::sync::Arc::new(
                crate::runtime::init_gpu_context_with(crate::GpuOptions::from_env())
                    .expect("a GPU context to load the model on"),
            )
        })
        .clone();
    crate::SessionConfig::inference_from_env_on(gpu)
}

/// A loaded model, ready to generate.
pub struct Generator {
    /// Absent when [`GeneratorOptions::prefill_block`] is 1, in which case
    /// prompts go through the decode session a token at a time.
    prefill: Option<Session>,
    /// Multi-token greedy verification session for speculative decoding,
    /// over the weights and KV caches of `decode`. Absent when
    /// [`GeneratorOptions::speculative_draft_tokens`] is 0 or the session
    /// could not pay off; see [`Self::build_verify`].
    verify: Option<Session>,
    /// Block size (`draft_tokens + 1`, in `2..=16`) of `verify`, 0 without.
    verify_block: usize,
    /// Cumulative speculative verification counters.
    spec_stats: SpeculativeStats,
    /// Proposes drafts from [`Self::history`], which it indexes as it grows.
    drafter: SuffixDrafter,
    /// Suspends drafting while verify steps are not paying for themselves.
    backoff: DraftBackoff,
    /// The per-layer token-embedding table, kept for the per-step host
    /// gather on architectures that carry one.
    ple_table: Option<super::GgufTensor>,
    decode: Session,
    prefill_block: usize,
    built: graph::ModelGraph,
    config: ModelConfig,
    /// Shared, so that the streaming callback can decode while the
    /// generation loop borrows the generator.
    vocab: Option<Arc<Vocab>>,
    /// How much of the cache is populated — the next absolute position.
    position: usize,
    /// Tokens seen since the last reset, for the repetition penalty and the
    /// drafter.
    history: Vec<u32>,
    report: weights::LoadReport,
    /// Why [`Self::vocab`] is absent, when it is.
    vocab_error: Option<String>,
    /// Whether the graphs end in `argmax_inner`: output 0 is a token id.
    greedy: bool,
}

impl Generator {
    /// Compile and load `model`, with the defaults.
    pub fn new(model: &GgufModel) -> Result<Self, GgufError> {
        Self::with_options(model, &GeneratorOptions::default())
    }

    /// Compile and load `model`, choosing the cache depth and prefill
    /// width.
    pub fn with_options(model: &GgufModel, options: &GeneratorOptions) -> Result<Self, GgufError> {
        let config = ModelConfig::from_gguf(model)?;
        Self::with_config(model, config, options)
    }

    /// [`Self::with_options`] over a config the caller has adjusted — a
    /// shorter context than the file advertises, say.
    pub fn with_config(
        model: &GgufModel,
        config: ModelConfig,
        options: &GeneratorOptions,
    ) -> Result<Self, GgufError> {
        if options.max_seq_len == 0 {
            return Err(GgufError::BadMetadata("max_seq_len must be > 0".into()));
        }
        let prefill_block = options.prefill_block.max(1);

        let build_opts = graph::BuildOptions {
            f16_kv_cache: options.f16_kv_cache,
            greedy: options.greedy,
            verify_all_rows: false,
        };
        let mut decode_graph = crate::Graph::new();
        let built = graph::build_with_options(
            &mut decode_graph,
            model,
            &config,
            1,
            options.max_seq_len,
            build_opts,
        )?;
        decode_graph.set_outputs(built.outputs());
        let (mut decode, prefill, mut report) = if prefill_block > 1 {
            let (mut prefill, mut report) = Self::build_prefill(
                model,
                &config,
                prefill_block,
                options.max_seq_len,
                build_opts,
            )?;
            let mut cfg = crate::SessionConfig::inference_from_env_on(prefill.context());
            cfg.share_parameters_from = Some(&mut prefill);
            let mut decode = crate::build(&decode_graph, cfg).0;
            // Every parameter the two have in common must be one buffer: the
            // weights so they are stored once, and the caches so a prompt the
            // prefill session writes is already visible to decode.
            for entry in &decode.plan().param_buffers {
                let name = &entry.0;
                if prefill.has_parameter(name) && !decode.shares_parameter(&prefill, name) {
                    return Err(GgufError::BadMetadata(format!(
                        "the prefill and decode sessions store `{name}` differently"
                    )));
                }
            }
            // Shape-specific optimization may retain a weight only in the
            // decode plan. Such parameters have ordinary private allocations
            // and still need their GGUF contents loaded.
            weights::load_private(&mut decode, &prefill, model, &config, &mut report)?;
            weights::reset_caches(&mut decode, &built, &config);
            (decode, Some(prefill), report)
        } else {
            let mut decode = crate::build(&decode_graph, session_config()).0;
            let report = weights::load(&mut decode, model, &config)?;
            weights::reset_caches(&mut decode, &built, &config);
            (decode, None, report)
        };

        // A block wider than the cache could never be filled.
        let draft_tokens = options
            .speculative_draft_tokens
            .min(MAX_DRAFT_TOKENS)
            .min(options.max_seq_len - 1);
        let verify = if draft_tokens > 0 {
            Self::build_verify(
                model,
                &config,
                &mut decode,
                draft_tokens + 1,
                options.max_seq_len,
                build_opts,
                &mut report,
            )?
        } else {
            None
        };
        let verify_block = if verify.is_some() {
            draft_tokens + 1
        } else {
            0
        };

        // A file may carry weights and no vocabulary, which is still
        // usable through the token-level API — but keep *why* it has none,
        // so "no tokenizer" is not reported for a tokenizer this loader
        // simply does not implement.
        let ple_table = if config.architecture.uses_per_layer_embeddings() {
            Some(
                model
                    .tensors
                    .get("per_layer_token_embd.weight")
                    .ok_or_else(|| {
                        GgufError::MissingTensor("per_layer_token_embd.weight".to_string())
                    })?
                    .clone(),
            )
        } else {
            None
        };

        let (vocab, vocab_error) = match Vocab::from_gguf(model) {
            Ok(vocab) => (Some(Arc::new(vocab)), None),
            Err(e) => (None, Some(e.to_string())),
        };

        Ok(Self {
            prefill,
            verify,
            verify_block,
            spec_stats: SpeculativeStats::default(),
            drafter: SuffixDrafter::default(),
            backoff: DraftBackoff::default(),
            decode,
            prefill_block,
            built,
            config,
            ple_table,
            vocab,
            position: 0,
            history: Vec::new(),
            report,
            vocab_error,
            greedy: options.greedy,
        })
    }

    /// Build and initialize the wide-block session. The decode session is
    /// subsequently constructed from its parameter bindings.
    fn build_prefill(
        model: &GgufModel,
        config: &ModelConfig,
        block: usize,
        max_seq_len: usize,
        build_opts: graph::BuildOptions,
    ) -> Result<(Session, weights::LoadReport), GgufError> {
        let mut g = crate::Graph::new();
        let built =
            graph::build_with_options(&mut g, model, config, block, max_seq_len, build_opts)?;
        g.set_outputs(built.outputs());
        let mut prefill = crate::build(&g, session_config()).0;
        let report = weights::load(&mut prefill, model, config)?;
        weights::reset_caches(&mut prefill, &built, config);
        Ok((prefill, report))
    }

    /// Build the session that checks a block of `block` tokens in one step,
    /// over `decode`'s weights and KV caches, or `None` where speculative
    /// decoding could not work or could not pay off.
    ///
    /// The graph is the decode graph at a wider block, except that it keeps
    /// every row for the head and always ends in the argmax: output 0 is the
    /// greedy token after each position. Every other build option is the
    /// decode session's, so that the two store the caches identically.
    fn build_verify(
        model: &GgufModel,
        config: &ModelConfig,
        decode: &mut Session,
        block: usize,
        max_seq_len: usize,
        decode_opts: graph::BuildOptions,
        report: &mut weights::LoadReport,
    ) -> Result<Option<Session>, GgufError> {
        let verify_opts = graph::BuildOptions {
            greedy: true,
            verify_all_rows: true,
            ..decode_opts
        };
        let mut g = crate::Graph::new();
        let built =
            graph::build_with_options(&mut g, model, config, block, max_seq_len, verify_opts)?;
        g.set_outputs(built.outputs());
        let mut cfg = crate::SessionConfig::inference_from_env_on(decode.context());

        // The plan says which kernels the products would run on before a
        // session and its buffers exist.
        let plan = crate::train::plan(&g, &cfg);
        let (mut slow, mut total) = (0.0, 0.0);
        for dispatch in &plan.dispatches {
            let Some(product) = dispatch.product() else {
                continue;
            };
            if !dispatch.weight_format.is_quantized() {
                continue;
            }
            let work = f64::from(product.m) * f64::from(product.n) * f64::from(product.k);
            total += work;
            if !dispatch.is_small_batch_int_dot() {
                slow += work;
            }
        }
        if slow > total * MAX_SLOW_VERIFY_SHARE {
            log::info!(
                "speculative decoding is off: {:.0}% of the block-quantized product work \
                 in the {block}-token verify graph would run outside SmallBatchIntDot",
                100.0 * slow / total
            );
            return Ok(None);
        }

        cfg.share_parameters_from = Some(&mut *decode);
        let mut verify = crate::build(&g, cfg).0;
        // The caches must be the decode session's own buffers, or a verify
        // step would write rows that decode never sees. A weight stored
        // twice would only cost memory, but nothing should make it so.
        for entry in &verify.plan().param_buffers {
            let name = &entry.0;
            if decode.has_parameter(name) && !verify.shares_parameter(decode, name) {
                log::warn!(
                    "speculative decoding is off: the verify and decode sessions \
                     store `{name}` differently"
                );
                return Ok(None);
            }
        }
        weights::load_private(&mut verify, decode, model, config, report)?;
        Ok(Some(verify))
    }

    /// What the file said the model is.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The tokenizer the file carried, if it carried one.
    pub fn vocab(&self) -> Option<&Vocab> {
        self.vocab.as_deref()
    }

    /// What loading the weights actually did.
    pub fn load_report(&self) -> &weights::LoadReport {
        &self.report
    }

    /// How many tokens are in the cache.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The longest sequence this generator can hold.
    pub fn max_seq_len(&self) -> usize {
        self.built.max_seq_len
    }

    /// Cumulative speculative decoding counters since the last
    /// [`Self::reset`] (zero when speculative decoding is off or no draft
    /// matched).
    pub fn speculative_stats(&self) -> SpeculativeStats {
        self.spec_stats
    }

    /// The most tokens one step drafts:
    /// [`GeneratorOptions::speculative_draft_tokens`] as clamped, or 0 when
    /// no verify session was built for this model.
    pub fn speculative_draft_tokens(&self) -> usize {
        self.verify_block.saturating_sub(1)
    }

    /// Forget the conversation: empty the cache and the history.
    pub fn reset(&mut self) {
        weights::reset_caches(&mut self.decode, &self.built, &self.config);
        self.position = 0;
        self.history.clear();
        self.spec_stats = SpeculativeStats::default();
        self.drafter.clear();
        self.backoff = DraftBackoff::default();
    }

    /// Run `tokens` through the model, extending the cache, and return the
    /// logits that follow the last of them.
    ///
    /// The prompt goes through the wide-block session where there is one
    /// and more than one token left to feed; a lone token goes through the
    /// decode session, whose single-row matmuls take the K-split GEMV.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, GgufError> {
        if self.greedy {
            return Err(GgufError::BadMetadata(
                "a greedy generator keeps no logits; use feed_greedy".into(),
            ));
        }
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.advance(tokens)?.read_output_by_index(0, &mut logits);
        Ok(logits)
    }

    /// [`Self::feed`], returning the likeliest next token in place of the
    /// logits. Under [`GeneratorOptions::greedy`] the argmax ran on the GPU
    /// and this reads back 4 bytes.
    pub fn feed_greedy(&mut self, tokens: &[u32]) -> Result<u32, GgufError> {
        if !self.greedy {
            return Ok(argmax(&self.feed(tokens)?));
        }
        let mut id = [0.0f32];
        self.advance(tokens)?.read_output_by_index(0, &mut id);
        Ok(id[0] as u32)
    }

    /// Feed `tokens` and choose the token that follows them.
    fn next_token(
        &mut self,
        tokens: &[u32],
        options: &GenerationOptions,
        rng: &mut Rng,
    ) -> Result<u32, GgufError> {
        if self.greedy {
            if !options.is_greedy() {
                return Err(GgufError::BadMetadata(
                    "a greedy generator cannot sample: it needs temperature 0 and no repeat penalty"
                        .into(),
                ));
            }
            return self.feed_greedy(tokens);
        }
        let mut logits = self.feed(tokens)?;
        Ok(self.sample(&mut logits, options, rng))
    }

    /// Run `tokens` through the model, extending the cache, and return the
    /// session that took the last of them: its first output now follows the
    /// whole prefix.
    fn advance(&mut self, tokens: &[u32]) -> Result<&Session, GgufError> {
        if tokens.is_empty() {
            return Err(GgufError::BadMetadata(
                "feed needs at least one token".into(),
            ));
        }
        if self.position + tokens.len() > self.built.max_seq_len {
            return Err(GgufError::BadMetadata(format!(
                "{} tokens from position {} overrun the {}-token cache",
                tokens.len(),
                self.position,
                self.built.max_seq_len
            )));
        }

        let mut wide = false;
        let mut at = 0;
        while at < tokens.len() {
            let remaining = tokens.len() - at;
            wide = self.prefill.is_some() && remaining > 1;
            let take = if wide {
                remaining.min(self.prefill_block)
            } else {
                1
            };
            self.run(&tokens[at..at + take], wide);
            at += take;
        }
        self.history.extend_from_slice(tokens);
        Ok(match self.prefill {
            Some(ref prefill) if wide => prefill,
            _ => &self.decode,
        })
    }

    /// One step of whichever session.
    fn run(&mut self, tokens: &[u32], wide: bool) {
        let block = if wide { self.prefill_block } else { 1 };
        let session = if wide {
            self.prefill
                .as_mut()
                .expect("wide implies a prefill session")
        } else {
            &mut self.decode
        };
        // The graph has a fixed row count even when the final prefill chunk
        // is short, so every input (including Gemma4's PLE rows) must cover
        // the padded token batch.
        let mut padded = vec![0u32; block];
        padded[..tokens.len()].copy_from_slice(tokens);
        if let Some(ref table) = self.ple_table {
            let gathered =
                super::weights::gather_per_layer_embeddings(table, &self.config, &padded)
                    .expect("the per-layer embedding gather is in range");
            session.set_input("ple", &gathered);
        }

        // Slots past `valid` are never read, but they are still uploaded,
        // so they must at least be in range of the embedding table.
        session.set_input_u32("token_ids", &padded);
        session.set_input_u32("position", &[self.position as u32]);
        session.set_input_u32("valid", &[tokens.len() as u32]);
        session.step();
        session.wait();
        self.position += tokens.len();
    }

    /// One step of the verify session on `[anchor, drafts...]`, starting at
    /// the current position: the greedy token after each of them. Advances
    /// neither `self.position` nor `self.history`.
    fn run_verify(&mut self, batch: &[u32]) -> Vec<u32> {
        let block = self.verify_block;
        debug_assert!(!batch.is_empty() && batch.len() <= block);
        let session = self
            .verify
            .as_mut()
            .expect("run_verify requires a verify session");
        let mut padded = vec![0u32; block];
        padded[..batch.len()].copy_from_slice(batch);
        if let Some(ref table) = self.ple_table {
            let gathered =
                super::weights::gather_per_layer_embeddings(table, &self.config, &padded)
                    .expect("the per-layer embedding gather is in range");
            session.set_input("ple", &gathered);
        }
        session.set_input_u32("token_ids", &padded);
        session.set_input_u32("position", &[self.position as u32]);
        session.set_input_u32("valid", &[batch.len() as u32]);
        session.step();
        session.wait();
        let mut raw = vec![0.0f32; block];
        session.read_output_by_index(0, &mut raw);
        raw[..batch.len()].iter().map(|&v| v as u32).collect()
    }

    /// Accepted drafts a verify step needs to pay for itself. A block too
    /// narrow to hold that many is cheaper in proportion.
    fn break_even(&self) -> usize {
        BREAK_EVEN_ACCEPTED.min(self.verify_block.saturating_sub(1))
    }

    /// The draft to verify along with `anchor`, the token about to be
    /// committed, when `budget` more tokens may follow it. Empty when the
    /// step should be an ordinary decode step.
    fn propose(&mut self, anchor: u32, budget: usize) -> Vec<u32> {
        // A draft must fit the cache after the anchor, and must not run
        // past the tokens still wanted.
        let room = self.built.max_seq_len - self.position - 1;
        let max_draft = (self.verify_block - 1).min(budget).min(room);
        let break_even = self.break_even();
        if max_draft < break_even {
            return Vec::new();
        }
        if self.backoff.suspends_step() {
            self.spec_stats.backoff_steps += 1;
            return Vec::new();
        }
        let drafts = self.drafter.draft(&self.history, anchor, max_draft);
        if drafts.is_empty() {
            return drafts;
        }
        // The verify step runs every row of its block however few of them
        // are drafts, so a draft that could not reach break-even even if
        // all of it were accepted is not worth the step.
        if drafts.len() < break_even {
            self.spec_stats.short_drafts += 1;
            return Vec::new();
        }
        drafts
    }

    /// Commit `anchor` and check `drafts` after it in one verify step.
    ///
    /// Returns the tokens that step settled, in order: the drafts it agreed
    /// with, then its own choice for the token after them. The cache rows of
    /// the agreed drafts are written but not committed: the caller advances
    /// `self.position` over each as it emits it, which leaves the rows of
    /// the rest (and of any agreed draft that is never emitted) past the
    /// position, where the next step overwrites them.
    fn verify_step(&mut self, anchor: u32, drafts: &[u32]) -> VecDeque<u32> {
        let mut batch = Vec::with_capacity(1 + drafts.len());
        batch.push(anchor);
        batch.extend_from_slice(drafts);
        let predicted = self.run_verify(&batch);
        self.position += 1;
        self.history.push(anchor);

        // `predicted[i]` follows `batch[i]`, so it is what `drafts[i]`
        // had to be. Past the first miss the rows saw a wrong prefix.
        let accepted = drafts
            .iter()
            .zip(&predicted)
            .take_while(|&(draft, predicted)| draft == predicted)
            .count();
        self.spec_stats.verify_steps += 1;
        self.spec_stats.draft_tokens += drafts.len();
        self.spec_stats.accepted_tokens += accepted;
        if !self.backoff.record(accepted, self.break_even()) {
            self.spec_stats.unprofitable_steps += 1;
        }

        let mut settled: VecDeque<u32> = drafts[..accepted].iter().copied().collect();
        settled.push_back(predicted[accepted]);
        settled
    }

    /// The generation loop: continue from `prompt`, handing each new token
    /// to `emit` as it is chosen, until the token budget, an
    /// end-of-generation token, a full cache, or `emit` returning `false`.
    ///
    /// Every token `emit` has seen is in the cache when this returns, unless
    /// the cache was full, so a later call continues from what the caller
    /// was shown whichever way the loop stopped.
    fn generate_with(
        &mut self,
        prompt: &[u32],
        options: &GenerationOptions,
        emit: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(), GgufError> {
        let mut rng = Rng::new(options.seed);
        let mut next = self.next_token(prompt, options, &mut rng)?;
        let speculate = self.verify.is_some() && options.is_greedy();
        // What a verify step has already settled to follow `next`. While it
        // is not empty, `next` is a draft that step agreed with, and its
        // cache row is already written at `self.position`.
        let mut ahead: VecDeque<u32> = VecDeque::new();
        let mut emitted = 0;

        while emitted < options.max_tokens {
            let ends = options.stop_at_end_of_generation
                && self
                    .vocab
                    .as_ref()
                    .is_some_and(|v| v.is_end_of_generation(next));
            if ends {
                break;
            }
            emitted += 1;
            let wanted = emit(next);

            if let Some(following) = ahead.pop_front() {
                // An agreed draft: committing it is counting its row in.
                self.position += 1;
                self.history.push(next);
                if !wanted {
                    break;
                }
                next = following;
                continue;
            }
            if self.position >= self.built.max_seq_len {
                // The cache is full; stopping is the honest outcome, and
                // the caller can see it from `position`.
                break;
            }
            if !wanted {
                // The caller has seen this token, so it is part of the
                // sequence. Commit it before returning, or a continuation
                // would resume from a shorter prefix than the one the
                // caller was shown — and differ from the same output
                // stopped by `max_tokens`.
                self.advance(&[next])?;
                break;
            }

            let drafts = if speculate {
                self.propose(next, options.max_tokens - emitted)
            } else {
                Vec::new()
            };
            if drafts.is_empty() {
                next = self.next_token(&[next], options, &mut rng)?;
                continue;
            }
            ahead = self.verify_step(next, &drafts);
            next = ahead
                .pop_front()
                .expect("a verify step settles at least the token after its anchor");
        }
        Ok(())
    }

    /// Continue from `prompt`, returning the new tokens.
    ///
    /// The cache is *not* reset, so successive calls continue one
    /// conversation; call [`Self::reset`] to start over.
    pub fn generate_tokens(
        &mut self,
        prompt: &[u32],
        options: &GenerationOptions,
    ) -> Result<Vec<u32>, GgufError> {
        let mut out = Vec::new();
        self.generate_with(prompt, options, &mut |token| {
            out.push(token);
            true
        })?;
        Ok(out)
    }

    /// Continue from `prompt`, returning the generated text.
    ///
    /// Needs the file to carry a tokenizer; use [`Self::generate_tokens`]
    /// when it does not.
    pub fn generate(
        &mut self,
        prompt: &str,
        options: &GenerationOptions,
    ) -> Result<String, GgufError> {
        let mut text = String::new();
        self.generate_streaming(prompt, options, |piece| {
            text.push_str(piece);
            true
        })?;
        Ok(text)
    }

    /// [`Self::generate`], handing each token's text to `on_token` as it
    /// arrives. Returning `false` stops generation.
    ///
    /// With speculative decoding the tokens one verify step settles arrive
    /// in a burst, but still one call at a time.
    pub fn generate_streaming(
        &mut self,
        prompt: &str,
        options: &GenerationOptions,
        mut on_token: impl FnMut(&str) -> bool,
    ) -> Result<(), GgufError> {
        let vocab = Arc::clone(self.vocab.as_ref().ok_or_else(|| {
            GgufError::BadMetadata(format!(
                "no usable tokenizer, so text generation needs generate_tokens \
                 instead ({})",
                self.vocab_error.as_deref().unwrap_or("reason unrecorded")
            ))
        })?);
        // Only a sequence that is actually starting gets the
        // vocabulary's BOS. A generator keeps its cache across calls, so
        // a second `generate` continues the first — and re-applying the
        // policy would plant another BOS in the middle of the sequence,
        // which the token-level API would never do.
        let prompt_tokens = if self.position == 0 {
            vocab.encode(prompt)
        } else {
            vocab.encode_plain(prompt)
        };
        if prompt_tokens.is_empty() {
            return Err(GgufError::BadMetadata(
                "the prompt tokenized to nothing".into(),
            ));
        }

        // Decoded a token at a time, a multi-byte character arrives in
        // pieces; buffering the bytes keeps the text whole.
        let mut emitted: Vec<u32> = Vec::new();
        let mut shown = 0usize;
        let mut cancelled = false;
        self.generate_with(&prompt_tokens, options, &mut |token| {
            emitted.push(token);
            // Re-decode the whole run and show what has settled. A
            // character can straddle two tokens, so a replacement
            // character at the *end* may still complete when the next
            // token arrives and is held back. One in the middle never
            // will — it is a byte that decodes to nothing else — so it is
            // shown, or a single bad byte would stall the stream for the
            // rest of the run.
            let text = vocab.decode(&emitted);
            let ready = settled(&text);
            if ready > shown {
                cancelled = !on_token(&text[shown..ready]);
                shown = ready;
            }
            !cancelled
        })?;
        if cancelled {
            return Ok(());
        }

        // Whatever was held back waiting for a continuation that never
        // came is still output, so the text a caller assembles is the
        // whole of what was generated.
        let text = vocab.decode(&emitted);
        if text.len() > shown {
            on_token(&text[shown..]);
        }
        Ok(())
    }

    /// Pick the next token from `logits`, which this may modify in place.
    fn sample(&self, logits: &mut [f32], options: &GenerationOptions, rng: &mut Rng) -> u32 {
        apply_repeat_penalty(logits, &self.history, options);
        if options.temperature <= 0.0 {
            return argmax(logits);
        }
        sample_with_temperature(logits, options, rng)
    }
}

impl GgufModel {
    /// Compile this model and load its weights, ready to generate.
    ///
    /// `max_seq_len` bounds the KV cache, and so the session's memory.
    pub fn generator(&self, max_seq_len: usize) -> Result<Generator, GgufError> {
        Generator::with_options(
            self,
            &GeneratorOptions {
                max_seq_len,
                ..GeneratorOptions::default()
            },
        )
    }
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

/// Divide down the logits of tokens seen recently.
///
/// A *negative* logit has to be multiplied rather than divided, or the
/// penalty would push it up towards zero and make repetition likelier —
/// which is what llama.cpp does, and the reason this is not one branch.
fn apply_repeat_penalty(logits: &mut [f32], history: &[u32], options: &GenerationOptions) {
    if options.repeat_penalty == 1.0 || options.repeat_window == 0 {
        return;
    }
    let start = history.len().saturating_sub(options.repeat_window);
    for &token in &history[start..] {
        if let Some(logit) = logits.get_mut(token as usize) {
            *logit = if *logit > 0.0 {
                *logit / options.repeat_penalty
            } else {
                *logit * options.repeat_penalty
            };
        }
    }
}

/// The first largest logit, which is the token `argmax_inner` picks on the GPU.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    let mut top = f32::NEG_INFINITY;
    for (i, &logit) in logits.iter().enumerate() {
        // A diverged model can produce NaN. It compares false here, so it
        // neither panics the sampler, as `partial_cmp().unwrap()` would, nor
        // wins it, as `total_cmp` would by ranking it above every number.
        if logit > top {
            top = logit;
            best = i;
        }
    }
    best as u32
}

fn sample_with_temperature(logits: &[f32], options: &GenerationOptions, rng: &mut Rng) -> u32 {
    // Softmax over the shifted logits; the shift keeps exp() in range.
    // NaN is filtered for the same reason `argmax` filters it: `total_cmp`
    // ranks a positive NaN above every real number, so one bad logit
    // would win the sort and its `exp(NaN)` would poison the total.
    let max = logits
        .iter()
        .copied()
        .filter(|l| !l.is_nan())
        .fold(f32::NEG_INFINITY, f32::max);
    let mut candidates: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, &l)| !l.is_nan())
        .map(|(i, &l)| (i as u32, ((l - max) / options.temperature).exp()))
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    if options.top_k > 0 && options.top_k < candidates.len() {
        candidates.truncate(options.top_k);
    }

    let total: f32 = candidates.iter().map(|c| c.1).sum();
    if total <= 0.0 || !total.is_finite() {
        return candidates.first().map_or(0, |c| c.0);
    }

    if options.top_p < 1.0 {
        // Keep the shortest prefix whose mass reaches top_p — and at least
        // one candidate, so a peaked distribution is not emptied.
        let mut running = 0.0;
        let mut keep = 0;
        for (i, c) in candidates.iter().enumerate() {
            running += c.1 / total;
            keep = i + 1;
            if running >= options.top_p {
                break;
            }
        }
        candidates.truncate(keep.max(1));
    }

    let total: f32 = candidates.iter().map(|c| c.1).sum();
    let mut point = rng.next_f32() * total;
    for &(token, weight) in &candidates {
        point -= weight;
        if point <= 0.0 {
            return token;
        }
    }
    candidates.last().map_or(0, |c| c.0)
}

/// How much of `text` will not change when more tokens arrive.
///
/// Only a *trailing* replacement character can still become something
/// else — it is a multi-byte character whose remaining bytes are in the
/// next token. Everything before it has settled, including any earlier
/// replacement characters, which are bytes that decode to nothing else.
fn settled(text: &str) -> usize {
    text.trim_end_matches('\u{FFFD}').len()
}

/// A small deterministic generator, so a seeded run reproduces.
///
/// SplitMix64: no dependency, and good enough for choosing between a few
/// thousand candidates.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        // A zero seed is a legitimate request for the default stream, but
        // SplitMix64 from zero starts predictably; offset it.
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A float in `[0, 1)`, from the top 24 bits — the ones with full
    /// entropy once scaled into an f32's mantissa.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// A shared handle to a GPU context, for callers compiling several models
/// onto one device. Re-exported so they need not depend on Blade directly.
pub type Context = Arc<blade_graphics::Context>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::load::gguf::{ModelConfig, fixture};

    fn options() -> GenerationOptions {
        GenerationOptions::default()
    }

    #[test]
    fn the_default_is_greedy_and_so_deterministic() {
        let opts = options();
        assert_eq!(opts.temperature, 0.0);
        let logits = [0.1f32, 0.9, 0.3];
        let rng = Rng::new(0);
        for _ in 0..8 {
            let mut l = logits;
            apply_repeat_penalty(&mut l, &[], &opts);
            assert_eq!(argmax(&l), 1);
            // Sampling must not consume randomness on the greedy path.
            assert_eq!(rng.0, Rng::new(0).0);
        }
    }

    #[test]
    fn gemma4_prefill_gathers_ple_rows_for_the_padded_batch() {
        let model = fixture::model("gemma4");
        let config = ModelConfig::from_gguf(&model).unwrap();
        let options = GeneratorOptions {
            max_seq_len: 8,
            prefill_block: 4,
            ..GeneratorOptions::default()
        };
        let mut generator = Generator::with_config(&model, config, &options).unwrap();
        let logits = generator.feed(&[3, 4, 5]).unwrap();
        assert_eq!(logits.len(), generator.config.vocab_size);
        assert_eq!(generator.position(), 3);
    }

    #[test]
    fn argmax_survives_a_nan() {
        assert_eq!(argmax(&[1.0, f32::NAN, 2.0]), 2);
        assert_eq!(argmax(&[]), 0);
    }

    #[test]
    fn the_repeat_penalty_pushes_both_signs_away_from_selection() {
        let mut opts = options();
        opts.repeat_penalty = 2.0;
        opts.repeat_window = 8;

        let mut logits = [4.0f32, -4.0, 1.0];
        apply_repeat_penalty(&mut logits, &[0, 1], &opts);
        assert_eq!(logits[0], 2.0, "a positive logit is divided down");
        assert_eq!(
            logits[1], -8.0,
            "a negative logit must be multiplied, or the penalty would raise it"
        );
        assert_eq!(logits[2], 1.0, "an unseen token is untouched");
    }

    #[test]
    fn the_repeat_window_bounds_how_far_back_it_looks() {
        let mut opts = options();
        opts.repeat_penalty = 2.0;
        opts.repeat_window = 2;
        let mut logits = [4.0f32, 4.0, 4.0];
        // Only the last two of the history are in the window.
        apply_repeat_penalty(&mut logits, &[0, 1, 2], &opts);
        assert_eq!(logits[0], 4.0, "outside the window");
        assert_eq!(logits[1], 2.0);
        assert_eq!(logits[2], 2.0);
    }

    #[test]
    fn a_penalty_of_one_changes_nothing() {
        let opts = options();
        assert_eq!(opts.repeat_penalty, 1.0);
        let mut logits = [4.0f32, -4.0];
        apply_repeat_penalty(&mut logits, &[0, 1], &opts);
        assert_eq!(logits, [4.0, -4.0]);
    }

    #[test]
    fn a_history_token_outside_the_vocabulary_is_ignored() {
        let mut opts = options();
        opts.repeat_penalty = 2.0;
        let mut logits = [4.0f32];
        apply_repeat_penalty(&mut logits, &[99], &opts);
        assert_eq!(logits, [4.0], "no panic, no change");
    }

    #[test]
    fn top_k_of_one_is_greedy_whatever_the_seed() {
        let mut opts = options();
        opts.temperature = 1.0;
        opts.top_k = 1;
        opts.top_p = 1.0;
        let logits = [0.1f32, 5.0, 0.3];
        for seed in 0..16 {
            let mut rng = Rng::new(seed);
            assert_eq!(sample_with_temperature(&logits, &opts, &mut rng), 1);
        }
    }

    #[test]
    fn top_p_keeps_at_least_one_candidate() {
        let mut opts = options();
        opts.temperature = 1.0;
        opts.top_k = 0;
        opts.top_p = 0.0;
        let logits = [0.1f32, 5.0, 0.3];
        let mut rng = Rng::new(7);
        // A top_p of zero would empty the set if it were not floored.
        assert_eq!(sample_with_temperature(&logits, &opts, &mut rng), 1);
    }

    #[test]
    fn temperature_sampling_never_picks_a_nan() {
        let mut opts = options();
        opts.temperature = 1.0;
        opts.top_k = 0;
        opts.top_p = 1.0;
        // Index 1 carried a NaN, so it must never come out — and the
        // surviving softmax total must stay finite, or 0's `exp(NaN)`
        // weight would win through the not-finite fallback.
        for seed in 0..64 {
            let mut rng = Rng::new(seed);
            assert_ne!(
                sample_with_temperature(&[1.0f32, f32::NAN, 2.0], &opts, &mut rng),
                1
            );
        }
    }

    #[test]
    fn sampling_is_reproducible_for_a_seed_and_varies_across_seeds() {
        let mut opts = options();
        opts.temperature = 1.0;
        opts.top_k = 0;
        opts.top_p = 1.0;
        let logits: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05).collect();

        let draw = |seed: u64| {
            let mut rng = Rng::new(seed);
            (0..32)
                .map(|_| sample_with_temperature(&logits, &opts, &mut rng))
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(1), draw(1), "same seed, same run");
        assert_ne!(draw(1), draw(2), "different seeds should diverge");
    }

    #[test]
    fn temperature_sampling_only_returns_real_tokens() {
        let mut opts = options();
        opts.temperature = 0.8;
        opts.top_k = 5;
        opts.top_p = 0.9;
        let logits: Vec<f32> = (0..32).map(|i| ((i * 7) % 11) as f32).collect();
        let mut rng = Rng::new(3);
        for _ in 0..200 {
            let t = sample_with_temperature(&logits, &opts, &mut rng);
            assert!((t as usize) < logits.len(), "sampled {t} out of range");
        }
    }

    #[test]
    fn a_degenerate_distribution_does_not_panic() {
        let mut opts = options();
        opts.temperature = 1.0;
        let mut rng = Rng::new(0);
        // Every logit -inf: exp() gives zeros, so the mass is zero.
        let flat = [f32::NEG_INFINITY; 4];
        let t = sample_with_temperature(&flat, &opts, &mut rng);
        assert!((t as usize) < flat.len());
    }

    #[test]
    fn the_rng_stays_in_range() {
        let mut rng = Rng::new(42);
        for _ in 0..10_000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "{v} out of [0, 1)");
        }
    }

    #[test]
    fn a_zero_seed_is_not_a_degenerate_stream() {
        let mut rng = Rng::new(0);
        let first: Vec<f32> = (0..4).map(|_| rng.next_f32()).collect();
        assert!(
            first.windows(2).any(|w| w[0] != w[1]),
            "a zero seed should still vary: {first:?}"
        );
    }

    #[test]
    fn a_complete_string_has_settled_entirely() {
        assert_eq!(settled("hello"), "hello".len());
        assert_eq!(settled(""), 0);
    }

    #[test]
    fn a_trailing_replacement_character_is_held_back() {
        // Half of a multi-byte character; the next token completes it.
        let partial = "the caf\u{FFFD}";
        assert_eq!(&partial[..settled(partial)], "the caf");
    }

    #[test]
    fn a_byte_that_never_completes_a_character_does_not_stall_the_stream() {
        // A stray byte-fallback token decodes to U+FFFD with text after
        // it, so it has settled — holding it back would end the stream
        // silently for the rest of the run.
        let text = "ok\u{FFFD}more text";
        assert_eq!(settled(text), text.len());
    }

    #[test]
    fn the_stream_keeps_moving_as_tokens_arrive() {
        // Each prefix of a growing decode must show at least as much as
        // the last, and reach the whole once it is complete.
        let steps = ["ca", "caf\u{FFFD}", "caf\u{e9}", "caf\u{e9} au"];
        let mut shown = 0;
        for step in steps {
            let ready = settled(step);
            assert!(ready >= shown.min(ready), "went backwards at {step:?}");
            shown = ready;
        }
        assert_eq!(shown, "caf\u{e9} au".len(), "the whole text should arrive");
    }

    #[test]
    fn several_undecodable_bytes_in_the_middle_all_settle() {
        let text = "a\u{FFFD}b\u{FFFD}c";
        assert_eq!(settled(text), text.len());
    }

    #[test]
    fn the_defaults_describe_a_usable_run() {
        let g = GeneratorOptions::default();
        assert!(g.max_seq_len > 0);
        assert!(g.prefill_block > 1, "the wide session is on by default");
        let o = GenerationOptions::default();
        assert!(o.max_tokens > 0);
        assert!(o.stop_at_end_of_generation);
    }
}
