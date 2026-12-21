//! End-to-end GGUF model loading: metadata to graph to generated tokens.
//!
//! The model is synthesized rather than read from disk — a real `.gguf`
//! would mean shipping weights — but it goes through exactly the public
//! path a file does, since [`GgufModel`] is what `load_gguf` returns.
//!
//! The load-bearing test here is
//! [`a_wide_prefill_agrees_with_one_token_at_a_time`]: the prefill and
//! decode sessions share their K/V cache buffers, so feeding a prompt as
//! one wide block and feeding it a token at a time must reach the same
//! logits. That single equality covers the cache aliasing, the
//! `cache_write_prefix` bounds, the per-row RoPE offsets and `prefix_last`
//! all at once — if any of them is off by one, the two paths diverge.

use std::collections::HashMap;

use meganeura::load::gguf::{
    GenerationOptions, Generator, GeneratorOptions, GgmlType, GgufModel, GgufTensor, GgufValue,
    ModelConfig, SpeculativeStats,
};

const HIDDEN: usize = 64;
const LAYERS: usize = 2;
const HEADS: u32 = 4;
const KV_HEADS: u32 = 2;
const FFN: usize = 128;
const VOCAB: usize = 32;
const HEAD_DIM: usize = HIDDEN / HEADS as usize;
/// The vocabulary covers `VOCAB` consecutive bytes from here. Printable
/// ASCII, so a test prompt is readable and every byte has a token.
const FIRST_BYTE: u8 = b'a';
const KV_DIM: usize = KV_HEADS as usize * HEAD_DIM;

/// Small, bounded, and different at every index, so a transposed or
/// misindexed weight changes the answer rather than hiding in symmetry.
fn ramp(count: usize, salt: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * 4);
    for i in 0..count {
        let x = ((i * 37 + salt * 101) % 211) as f32 / 211.0 - 0.5;
        bytes.extend_from_slice(&(x * 0.25).to_le_bytes());
    }
    bytes
}

fn tensor(dims: Vec<usize>, salt: usize) -> GgufTensor {
    let count: usize = dims.iter().product();
    GgufTensor::new(dims, GgmlType::F32, ramp(count, salt))
}

/// A complete llama-shaped model: metadata, weights, and a tiny
/// byte-level BPE vocabulary.
fn tiny_llama() -> GgufModel {
    let mut metadata: HashMap<String, GgufValue> = HashMap::new();
    let mut set = |k: &str, v: GgufValue| {
        metadata.insert(k.to_string(), v);
    };
    set("general.architecture", GgufValue::String("llama".into()));
    set("llama.embedding_length", GgufValue::U32(HIDDEN as u32));
    set("llama.block_count", GgufValue::U32(LAYERS as u32));
    set("llama.attention.head_count", GgufValue::U32(HEADS));
    set("llama.attention.head_count_kv", GgufValue::U32(KV_HEADS));
    set("llama.feed_forward_length", GgufValue::U32(FFN as u32));
    set(
        "llama.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1.0e-5),
    );
    set("llama.rope.freq_base", GgufValue::F32(10_000.0));
    set("llama.context_length", GgufValue::U32(512));

    // A byte-level vocabulary over a printable run, so ASCII text in this
    // range encodes to one token per byte and round-trips exactly.
    let tokens: Vec<GgufValue> = (0..VOCAB)
        .map(|i| GgufValue::String(byte_alphabet_char(FIRST_BYTE + i as u8).to_string()))
        .collect();
    set("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    set("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    set("tokenizer.ggml.merges", GgufValue::Array(Vec::new()));
    set("tokenizer.ggml.add_bos_token", GgufValue::Bool(false));

    let mut tensors = HashMap::new();
    let mut salt = 0;
    let mut add = |tensors: &mut HashMap<String, GgufTensor>, name: &str, dims: Vec<usize>| {
        salt += 1;
        tensors.insert(name.to_string(), tensor(dims, salt));
    };

    // GGUF names dimensions fastest-first, so a weight is [K, N] and the
    // embedding table is [n_embd, n_vocab].
    add(&mut tensors, "token_embd.weight", vec![HIDDEN, VOCAB]);
    add(&mut tensors, "output_norm.weight", vec![HIDDEN]);
    for layer in 0..LAYERS {
        let p = format!("blk.{layer}");
        add(&mut tensors, &format!("{p}.attn_norm.weight"), vec![HIDDEN]);
        add(
            &mut tensors,
            &format!("{p}.attn_q.weight"),
            vec![HIDDEN, HIDDEN],
        );
        add(
            &mut tensors,
            &format!("{p}.attn_k.weight"),
            vec![HIDDEN, KV_DIM],
        );
        add(
            &mut tensors,
            &format!("{p}.attn_v.weight"),
            vec![HIDDEN, KV_DIM],
        );
        add(
            &mut tensors,
            &format!("{p}.attn_output.weight"),
            vec![HIDDEN, HIDDEN],
        );
        add(&mut tensors, &format!("{p}.ffn_norm.weight"), vec![HIDDEN]);
        add(
            &mut tensors,
            &format!("{p}.ffn_gate.weight"),
            vec![HIDDEN, FFN],
        );
        add(
            &mut tensors,
            &format!("{p}.ffn_up.weight"),
            vec![HIDDEN, FFN],
        );
        add(
            &mut tensors,
            &format!("{p}.ffn_down.weight"),
            vec![FFN, HIDDEN],
        );
    }

    GgufModel { metadata, tensors }
}

/// GPT-2's printable stand-in for a byte, matching the loader's own table.
fn byte_alphabet_char(b: u8) -> char {
    let printable = |b: u8| (b'!'..=b'~').contains(&b) || (0xA1..=0xAC).contains(&b) || b >= 0xAE;
    if printable(b) {
        return b as char;
    }
    let rank = (0..b).filter(|&x| !printable(x)).count();
    char::from_u32(0x100 + rank as u32).unwrap()
}

fn generator(prefill_block: usize) -> Generator {
    Generator::with_options(
        &tiny_llama(),
        &GeneratorOptions {
            max_seq_len: 32,
            prefill_block,
            ..GeneratorOptions::default()
        },
    )
    .expect("the synthetic model describes a complete llama")
}

fn close(a: &[f32], b: &[f32], tolerance: f32) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= tolerance * (1.0 + x.abs().max(y.abs())))
}

#[test]
fn the_config_is_read_entirely_from_the_file() {
    let config = ModelConfig::from_gguf(&tiny_llama()).unwrap();
    assert_eq!(config.hidden_size, HIDDEN);
    assert_eq!(config.num_layers, LAYERS);
    assert_eq!(config.num_heads, HEADS);
    assert_eq!(config.num_kv_heads, KV_HEADS);
    assert_eq!(config.head_dim, HEAD_DIM as u32);
    assert_eq!(config.vocab_size, VOCAB);
    assert!(
        config.tie_word_embeddings,
        "no output.weight means a tied head"
    );
}

#[test]
fn a_loaded_model_produces_logits_for_the_whole_vocabulary() {
    let mut model_gen = generator(1);
    let logits = model_gen.feed(&[1, 2, 3]).unwrap();
    assert_eq!(logits.len(), VOCAB);
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "every logit should be finite: {logits:?}"
    );
    assert!(
        logits.windows(2).any(|w| w[0] != w[1]),
        "a uniform output would mean the weights never reached the GPU"
    );
    assert_eq!(model_gen.position(), 3);
}

/// The test this file exists for.
#[test]
fn a_wide_prefill_agrees_with_one_token_at_a_time() {
    let prompt: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];

    // One wide block through the prefill session...
    let mut wide = generator(8);
    let wide_logits = wide.feed(&prompt).unwrap();

    // ...and the same prompt a token at a time through the decode session.
    let mut narrow = generator(1);
    let mut narrow_logits = Vec::new();
    for &token in &prompt {
        narrow_logits = narrow.feed(&[token]).unwrap();
    }

    assert_eq!(wide.position(), narrow.position());
    assert!(
        close(&wide_logits, &narrow_logits, 2.0e-3),
        "prefill and decode disagree.\n wide: {:?}\n narrow: {:?}",
        &wide_logits[..8.min(wide_logits.len())],
        &narrow_logits[..8.min(narrow_logits.len())]
    );
}

#[test]
fn a_prompt_longer_than_one_block_spans_several() {
    // 11 tokens through a 4-wide session is three steps, the last partial.
    let prompt: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    let mut chunked = generator(4);
    let chunked_logits = chunked.feed(&prompt).unwrap();

    let mut narrow = generator(1);
    let mut narrow_logits = Vec::new();
    for &token in &prompt {
        narrow_logits = narrow.feed(&[token]).unwrap();
    }
    assert!(
        close(&chunked_logits, &narrow_logits, 2.0e-3),
        "a prompt spanning blocks should reach the same state"
    );
}

#[test]
fn continuing_after_a_prefill_matches_continuing_without_one() {
    let prompt: Vec<u32> = vec![7, 7, 1, 2];
    let options = GenerationOptions {
        max_tokens: 6,
        stop_at_end_of_generation: false,
        ..GenerationOptions::default()
    };

    let mut wide = generator(8);
    let from_wide = wide.generate_tokens(&prompt, &options).unwrap();

    let mut narrow = generator(1);
    let from_narrow = narrow.generate_tokens(&prompt, &options).unwrap();

    assert_eq!(
        from_wide, from_narrow,
        "the decode loop should not depend on how the prompt was fed"
    );
    assert_eq!(from_wide.len(), 6);
}

#[test]
fn greedy_generation_is_deterministic() {
    let options = GenerationOptions {
        max_tokens: 5,
        stop_at_end_of_generation: false,
        ..GenerationOptions::default()
    };
    let mut model_gen = generator(4);
    let first = model_gen.generate_tokens(&[2, 3, 4], &options).unwrap();
    model_gen.reset();
    let second = model_gen.generate_tokens(&[2, 3, 4], &options).unwrap();
    assert_eq!(first, second);
}

#[test]
fn resetting_returns_the_generator_to_an_empty_prefix() {
    let mut model_gen = generator(4);
    let before = model_gen.feed(&[5, 6, 7]).unwrap();
    assert_eq!(model_gen.position(), 3);

    model_gen.reset();
    assert_eq!(model_gen.position(), 0);
    let after = model_gen.feed(&[5, 6, 7]).unwrap();
    assert!(
        close(&before, &after, 1.0e-5),
        "a reset generator should see the same prompt the same way"
    );
}

#[test]
fn a_prompt_that_overruns_the_cache_is_an_error_not_a_corruption() {
    let mut model_gen = generator(4);
    let too_long: Vec<u32> = (0..64).map(|i| (i % VOCAB) as u32).collect();
    let err = model_gen.feed(&too_long).unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("overrun") || message.contains("cache"),
        "unhelpful message: {message}"
    );
}

#[test]
fn generation_stops_when_the_cache_fills() {
    let mut model_gen = generator(4);
    let options = GenerationOptions {
        max_tokens: 1000,
        stop_at_end_of_generation: false,
        ..GenerationOptions::default()
    };
    let out = model_gen.generate_tokens(&[1, 2], &options).unwrap();
    assert!(
        out.len() < 1000,
        "the loop should stop at the cache, not run to max_tokens"
    );
    assert!(model_gen.position() <= model_gen.max_seq_len());
}

#[test]
fn the_vocabulary_comes_from_the_file_and_round_trips() {
    let model_gen = generator(1);
    let vocab = model_gen.vocab().expect("the fixture carries a vocabulary");
    let text = "hello";
    let ids = vocab.encode(text);
    assert_eq!(ids.len(), 5, "no merges, so one token per byte");
    assert_eq!(vocab.decode(&ids), text);
}

#[test]
fn text_generation_goes_from_a_prompt_to_a_string() {
    let mut model_gen = generator(4);
    let options = GenerationOptions {
        max_tokens: 4,
        stop_at_end_of_generation: false,
        ..GenerationOptions::default()
    };
    let text = model_gen.generate("cab", &options).unwrap();
    // Every token in this vocabulary is one printable byte, so four
    // tokens is four characters.
    assert_eq!(text.chars().count(), 4, "got {text:?}");
    assert!(
        text.bytes()
            .all(|b| (FIRST_BYTE..FIRST_BYTE + VOCAB as u8).contains(&b)),
        "generation left the vocabulary's byte range: {text:?}"
    );
}

#[test]
fn every_weight_in_the_file_reaches_the_session() {
    let model_gen = generator(1);
    let report = model_gen.load_report();
    // Nine tensors per layer, plus the embedding table and the final norm.
    assert_eq!(report.packed + report.dequantized, LAYERS * 9 + 2);
    assert!(
        report.skipped.is_empty(),
        "nothing should be left unloaded: {:?}",
        report.skipped
    );
}

#[test]
fn an_architecture_with_no_builder_is_refused_by_name() {
    let mut model = tiny_llama();
    model.metadata.insert(
        "general.architecture".to_string(),
        GgufValue::String("mamba".to_string()),
    );
    let Err(err) = Generator::new(&model) else {
        panic!("an unknown architecture should not compile a graph");
    };
    assert!(
        err.to_string().contains("mamba"),
        "the error should name the architecture: {err}"
    );
}

// ---------------------------------------------------------------------------
// Through a real file
//
// Everything above builds a `GgufModel` directly. These serialize one to
// GGUF bytes and read it back with the public loader, so the container
// parser, the metadata typing and the tensor offsets are on the path too —
// which is what a `.gguf` on disk actually exercises.
// ---------------------------------------------------------------------------

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Serialize a value with its GGUF type tag.
fn push_value(out: &mut Vec<u8>, value: &GgufValue) {
    match *value {
        GgufValue::U32(v) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        GgufValue::F32(v) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        GgufValue::Bool(v) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(v));
        }
        GgufValue::String(ref v) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            push_str(out, v);
        }
        GgufValue::Array(ref items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            // Arrays carry one element type for the whole run; the
            // fixtures only ever build arrays of strings.
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                push_str(out, item.as_str().expect("fixture arrays hold strings"));
            }
        }
        ref other => panic!("the fixture writer has no case for {other:?}"),
    }
}

/// Write `model` out as a GGUF v3 file.
fn to_gguf_bytes(model: &GgufModel) -> Vec<u8> {
    const ALIGNMENT: usize = 32;

    // A HashMap has no order, but a file does; sorting keeps the bytes
    // reproducible so a failure is the same failure twice.
    let mut keys: Vec<&String> = model.metadata.keys().collect();
    keys.sort();
    let mut kv = Vec::new();
    for key in &keys {
        push_str(&mut kv, key);
        push_value(&mut kv, &model.metadata[*key]);
    }

    let mut names: Vec<&String> = model.tensors.keys().collect();
    names.sort();
    let mut infos = Vec::new();
    let mut data = Vec::new();
    for name in &names {
        let tensor = &model.tensors[*name];
        push_str(&mut infos, name);
        infos.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
        for &d in &tensor.dims {
            infos.extend_from_slice(&(d as u64).to_le_bytes());
        }
        infos.extend_from_slice(&tensor.ggml_type.tag().to_le_bytes());
        infos.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(tensor.data());
        while !data.len().is_multiple_of(ALIGNMENT) {
            data.push(0);
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(names.len() as u64).to_le_bytes());
    out.extend_from_slice(&(keys.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv);
    out.extend_from_slice(&infos);
    while !out.len().is_multiple_of(ALIGNMENT) {
        out.push(0);
    }
    out.extend_from_slice(&data);
    out
}

#[test]
fn a_serialized_model_reads_back_identically() {
    let original = tiny_llama();
    let bytes = to_gguf_bytes(&original);
    let reloaded = meganeura::load::gguf::load_gguf_bytes(&bytes).expect("valid GGUF");

    assert_eq!(reloaded.tensors.len(), original.tensors.len());
    assert_eq!(reloaded.architecture(), Some("llama"));
    for (name, tensor) in &original.tensors {
        let round_tripped = reloaded
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("{name} did not survive the file"));
        assert_eq!(&round_tripped.dims, &tensor.dims, "{name} dims");
        assert_eq!(round_tripped.data(), tensor.data(), "{name} bytes");
    }
}

#[test]
fn generation_from_parsed_file_bytes_matches_the_in_memory_model() {
    let options = GenerationOptions {
        max_tokens: 4,
        stop_at_end_of_generation: false,
        ..GenerationOptions::default()
    };

    let mut direct = generator(4);
    let from_memory = direct.generate_tokens(&[1, 2, 3], &options).unwrap();

    let bytes = to_gguf_bytes(&tiny_llama());
    let parsed = meganeura::load::gguf::load_gguf_bytes(&bytes).unwrap();
    let mut from_file = Generator::with_options(
        &parsed,
        &GeneratorOptions {
            max_seq_len: 32,
            prefill_block: 4,
            ..GeneratorOptions::default()
        },
    )
    .unwrap();
    let from_disk = from_file.generate_tokens(&[1, 2, 3], &options).unwrap();

    assert_eq!(
        from_memory, from_disk,
        "going through the container should change nothing"
    );
}

// ---------------------------------------------------------------------------
// Quantized weights
// ---------------------------------------------------------------------------

/// Quantize to GGML Q4_0: per 32 elements, an f16 scale and 16 nibble
/// bytes holding `q` such that the value is `d * (q - 8)`.
fn quantize_q4_0(values: &[f32]) -> Vec<u8> {
    assert!(values.len().is_multiple_of(32));
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for block in values.chunks(32) {
        // GGML picks the scale from the largest magnitude, signed, so
        // that the extreme value lands on -8.
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in block {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -8.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        let quants: Vec<u8> = block
            .iter()
            .map(|&v| (((v * inv) + 8.5) as i32).clamp(0, 15) as u8)
            .collect();
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for j in 0..16 {
            out.push(quants[j] | (quants[j + 16] << 4));
        }
    }
    out
}

/// The same model with every 2-D weight stored as Q4_0 instead of f32.
fn tiny_llama_q4_0() -> GgufModel {
    q4_0(tiny_llama())
}

/// `model` with every 2-D weight but the embedding table stored as Q4_0.
fn q4_0(mut model: GgufModel) -> GgufModel {
    let names: Vec<String> = model.tensors.keys().cloned().collect();
    for name in names {
        let tensor = &model.tensors[&name];
        // Norms stay f32, and the embedding table is dequantized on load
        // anyway, so quantizing it would only add noise to the comparison.
        if tensor.dims.len() != 2 || name == "token_embd.weight" {
            continue;
        }
        let values = tensor.to_f32_rows().unwrap();
        if !values.len().is_multiple_of(32) {
            continue;
        }
        let dims = tensor.dims.clone();
        model.tensors.insert(
            name,
            GgufTensor::new(dims, GgmlType::Q4_0, quantize_q4_0(&values)),
        );
    }
    model
}

/// `model` with every quantized tensor replaced by its exact f32
/// dequantization — the same numbers, stored unpacked.
fn dequantized(model: &GgufModel) -> GgufModel {
    let mut out = model.clone();
    let names: Vec<String> = out.tensors.keys().cloned().collect();
    for name in names {
        let tensor = &out.tensors[&name];
        if matches!(tensor.ggml_type, GgmlType::F32) {
            continue;
        }
        let values = tensor.to_f32_rows().unwrap();
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let dims = tensor.dims.clone();
        out.tensors
            .insert(name, GgufTensor::new(dims, GgmlType::F32, bytes));
    }
    out
}

#[test]
fn quantized_weights_take_the_packed_path() {
    let model = tiny_llama_q4_0();
    let model_gen = Generator::with_options(
        &model,
        &GeneratorOptions {
            max_seq_len: 32,
            prefill_block: 4,
            ..GeneratorOptions::default()
        },
    )
    .unwrap();
    let report = model_gen.load_report();
    assert!(
        report.packed >= LAYERS * 5,
        "the projections should keep their block encoding, got {report:?}"
    );
    assert!(report.skipped.is_empty(), "{:?}", report.skipped);
}

/// The test that says the quantized path is *correct* rather than merely
/// taken: a Q4_0 model and an f32 model holding the identical dequantized
/// weights must agree within Q8_1 activation-quantization tolerance (both the
/// M=4 prefill block and the M=1 decode step use integer-dot Q8_1 activations).
/// Any error in the repack, the packed upload or the quantized shader shows up
/// here.
#[test]
fn a_quantized_model_agrees_with_its_own_dequantization() {
    let quantized = tiny_llama_q4_0();
    let unpacked = dequantized(&quantized);

    let feed = |model: &GgufModel| {
        let mut model_gen = Generator::with_options(
            model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 4,
                ..GeneratorOptions::default()
            },
        )
        .unwrap();
        model_gen.feed(&[2, 5, 1, 7, 3]).unwrap()
    };

    let from_packed = feed(&quantized);
    let from_f32 = feed(&unpacked);
    assert!(
        close(&from_packed, &from_f32, 5.0e-3),
        "the packed and unpacked forms of the same weights disagree.\n \
         packed: {:?}\n f32: {:?}",
        &from_packed[..6.min(from_packed.len())],
        &from_f32[..6.min(from_f32.len())],
    );
}

/// Quantize to GGML Q8_0: per 32 elements, an f16 scale and 32 int8s.
fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    assert!(values.len().is_multiple_of(32));
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.chunks(32) {
        let d = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        out.extend(block.iter().map(|&v| (v * inv).round() as i8 as u8));
    }
    out
}

/// A Q8_0 embedding table keeps its blocks for both the gather and the
/// tied head, and the model agrees with the same table dequantized, which
/// loads as f16 and reaches the head through `matmul_bt` instead.
#[test]
fn a_q8_0_table_stays_packed_and_agrees_with_its_dequantization() {
    let mut quantized = tiny_llama();
    let table = quantized.tensors["token_embd.weight"]
        .to_f32_rows()
        .unwrap();
    quantized.tensors.insert(
        "token_embd.weight".to_string(),
        GgufTensor::new(vec![HIDDEN, VOCAB], GgmlType::Q8_0, quantize_q8_0(&table)),
    );
    let unpacked = dequantized(&quantized);
    let mut generators = [&quantized, &unpacked].map(|model| {
        Generator::with_options(
            model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 4,
                ..GeneratorOptions::default()
            },
        )
        .unwrap()
    });
    assert_eq!(generators[0].load_report().packed, 1);
    assert_eq!(generators[1].load_report().packed, 0);
    let [from_packed, from_f32] = generators
        .each_mut()
        .map(|generator| generator.feed(&[2, 5, 1, 7, 3]).unwrap());
    assert!(
        close(&from_packed, &from_f32, 5.0e-3),
        "the packed and unpacked forms of the same table disagree.\n \
         packed: {:?}\n f32: {:?}",
        &from_packed[..6],
        &from_f32[..6],
    );
}

/// A guard on the test above: if quantizing were a no-op, that agreement
/// would be trivially true. Q4_0 is lossy, so the quantized model must
/// differ measurably from the f32 original it was made from.
#[test]
fn quantizing_actually_changes_the_weights() {
    let feed = |model: &GgufModel| {
        let mut model_gen = Generator::with_options(
            model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 4,
                ..GeneratorOptions::default()
            },
        )
        .unwrap();
        model_gen.feed(&[2, 5, 1, 7, 3]).unwrap()
    };
    let original = feed(&tiny_llama());
    let quantized = feed(&tiny_llama_q4_0());
    assert!(
        !close(&original, &quantized, 1.0e-6),
        "Q4_0 is lossy, so these should not match to 1e-6; \
         if they do, the quantization never took effect"
    );
}

// ---------------------------------------------------------------------------
// Packed tensors
//
// Phi packs Q, K and V into one `attn_qkv.weight` and Phi3 packs the
// feed-forward gate and up into one double-width `ffn_up.weight`. Qwen2
// builds the *same graph* — RMSNorm, gated SwiGLU, no embedding scale, no
// per-head norms, half-split RoPE — from separate tensors, so the two must
// agree when given the same numbers. That is what makes this a test of the
// slicing rather than of Phi3.
// ---------------------------------------------------------------------------

/// Re-key `tiny_llama`'s metadata under another architecture name.
fn rekeyed(arch: &str) -> GgufModel {
    let mut model = tiny_llama();
    let mut moved = HashMap::new();
    for (key, value) in &model.metadata {
        match key.strip_prefix("llama.") {
            Some(suffix) => {
                moved.insert(format!("{arch}.{suffix}"), value.clone());
            }
            None => {
                moved.insert(key.clone(), value.clone());
            }
        }
    }
    moved.insert(
        "general.architecture".to_string(),
        GgufValue::String(arch.to_string()),
    );
    model.metadata = moved;
    model
}

/// Concatenate tensors along their output rows, which in GGUF's
/// fastest-first order is `dims[1]`.
fn concat_rows(parts: &[&GgufTensor]) -> GgufTensor {
    let k = parts[0].dims[0];
    let rows: usize = parts.iter().map(|t| t.dims[1]).sum();
    let mut bytes = Vec::new();
    for part in parts {
        assert_eq!(part.dims[0], k, "concatenated rows must be the same width");
        bytes.extend_from_slice(part.data());
    }
    GgufTensor::new(vec![k, rows], GgmlType::F32, bytes)
}

#[test]
fn a_phi3_packed_model_matches_the_same_weights_split_apart() {
    let split = rekeyed("qwen2");

    let mut packed = rekeyed("phi3");
    for layer in 0..LAYERS {
        let p = format!("blk.{layer}");
        let qkv = concat_rows(&[
            &split.tensors[&format!("{p}.attn_q.weight")],
            &split.tensors[&format!("{p}.attn_k.weight")],
            &split.tensors[&format!("{p}.attn_v.weight")],
        ]);
        let gate_up = concat_rows(&[
            &split.tensors[&format!("{p}.ffn_gate.weight")],
            &split.tensors[&format!("{p}.ffn_up.weight")],
        ]);
        packed.tensors.remove(&format!("{p}.attn_q.weight"));
        packed.tensors.remove(&format!("{p}.attn_k.weight"));
        packed.tensors.remove(&format!("{p}.attn_v.weight"));
        packed.tensors.remove(&format!("{p}.ffn_gate.weight"));
        packed.tensors.insert(format!("{p}.attn_qkv.weight"), qkv);
        packed.tensors.insert(format!("{p}.ffn_up.weight"), gate_up);
    }

    let feed = |model: &GgufModel| {
        let mut model_gen = Generator::with_options(
            model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 4,
                ..GeneratorOptions::default()
            },
        )
        .unwrap();
        model_gen.feed(&[4, 2, 9, 1]).unwrap()
    };

    let from_packed = feed(&packed);
    let from_split = feed(&split);
    assert!(
        close(&from_packed, &from_split, 1.0e-5),
        "slicing the packed tensors should recover the separate ones.\n \
         packed: {:?}\n split: {:?}",
        &from_packed[..6.min(from_packed.len())],
        &from_split[..6.min(from_split.len())],
    );
}

#[test]
fn the_llama_family_unpermutes_its_rope_pairs_and_qwen_does_not() {
    // The same numbers under two architecture names must *disagree*: one
    // un-permutes Q and K on load and the other does not, so an
    // implementation that quietly skipped the permutation would make these
    // match. The prompt is long because the two conventions differ by the
    // rotation angle, which is near zero at position 0 — a three-token
    // prompt separates them by less than this model's own rounding.
    let prompt: Vec<u32> = (0..24).map(|i| i * 5 % VOCAB as u32).collect();
    let feed = |model: &GgufModel| {
        let mut model_gen = Generator::with_options(
            model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 8,
                ..GeneratorOptions::default()
            },
        )
        .unwrap();
        model_gen.feed(&prompt).unwrap()
    };
    let as_llama = feed(&tiny_llama());
    let as_qwen = feed(&rekeyed("qwen2"));

    let spread = as_llama
        .iter()
        .zip(&as_qwen)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let scale = as_llama.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    // Identical weights give bit-identical logits here — the same-prompt
    // determinism test above relies on that — so any measurable gap is the
    // permutation and nothing else. The threshold is loose because these
    // fixture weights are a smooth ramp and attention over them is close
    // to uniform, which damps the difference; the permutation itself is
    // pinned exactly by the unit tests in `load::gguf::weights`.
    assert!(
        spread > 1.0e-5 * scale,
        "llama should un-permute Q and K where qwen2 should not, but the \
         logits differ by only {spread} against a scale of {scale}"
    );
}

// ---------------------------------------------------------------------------
// Generation state across calls
//
// A generator keeps its KV cache between calls, so a second `generate` is a
// continuation of the first. Two things have to agree with that: the
// sequence markers the tokenizer inserts, and what a cancelled callback
// leaves behind. Both are only visible by comparing a text-level run
// against the equivalent token-level one.
// ---------------------------------------------------------------------------

/// `tiny_llama`, but the vocabulary declares an automatic BOS.
fn bos_bearing_model() -> GgufModel {
    let mut model = tiny_llama();
    model.metadata.insert(
        "tokenizer.ggml.add_bos_token".to_string(),
        GgufValue::Bool(true),
    );
    model
        .metadata
        .insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::U32(0));
    model
}

fn generator_for(model: &GgufModel) -> Generator {
    Generator::with_options(
        model,
        &GeneratorOptions {
            max_seq_len: 64,
            prefill_block: 4,
            ..GeneratorOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn continuing_a_text_generation_does_not_insert_a_second_bos() {
    let model = bos_bearing_model();

    // Two text calls in a row. The second continues the first, so only the
    // first may carry the automatic BOS.
    let mut streamed = generator_for(&model);
    streamed
        .generate(
            "ab",
            &GenerationOptions {
                max_tokens: 2,
                ..Default::default()
            },
        )
        .unwrap();
    let after_first = streamed.position();
    streamed
        .generate(
            "cd",
            &GenerationOptions {
                max_tokens: 2,
                ..Default::default()
            },
        )
        .unwrap();

    // The same sequence fed as tokens, which never inserts markers.
    let vocab_model = bos_bearing_model();
    let vocab = Generator::with_options(
        &vocab_model,
        &GeneratorOptions {
            max_seq_len: 64,
            prefill_block: 4,
            ..GeneratorOptions::default()
        },
    )
    .unwrap();
    let continuation = vocab.vocab().unwrap().encode_plain("cd");
    drop(vocab);

    let mut tokened = generator_for(&model);
    tokened
        .generate(
            "ab",
            &GenerationOptions {
                max_tokens: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        tokened.position(),
        after_first,
        "the first calls must agree"
    );
    tokened.feed(&continuation).unwrap();

    assert_eq!(
        streamed.position() - after_first,
        // The text call also appends its two generated tokens.
        tokened.position() - after_first + 2,
        "the continuation should add the prompt's tokens and no marker"
    );
}

#[test]
fn a_cancelled_callback_leaves_the_same_state_as_stopping_by_max_tokens() {
    let model = tiny_llama();
    let options = GenerationOptions {
        max_tokens: 8,
        ..Default::default()
    };

    // Stop after the first shown piece by returning false.
    let mut cancelled = generator_for(&model);
    let mut seen = String::new();
    cancelled
        .generate_streaming("ab", &options, |piece| {
            seen.push_str(piece);
            false
        })
        .unwrap();

    // The same one token of output, stopped by the budget instead.
    let mut budgeted = generator_for(&model);
    let text = budgeted
        .generate(
            "ab",
            &GenerationOptions {
                max_tokens: 1,
                ..options
            },
        )
        .unwrap();

    assert_eq!(seen, text, "both should show the same output");
    assert_eq!(
        cancelled.position(),
        budgeted.position(),
        "a token the caller was shown belongs in the cache either way"
    );
}

#[test]
fn f16_kv_cache_matches_f32_across_prefill_and_split_decode() {
    // max_seq_len = 128 (> 64) exercises both the unsplit prefill path
    // (`CachedBlockAttention`) and the split-K decode path
    // (`CachedBlockAttentionSplit` + `Combine`), plus shared F16 KV buffers
    // between prefill and decode sessions.
    let model = tiny_llama();
    let prompt = [2u32, 5, 1, 7, 3, 4, 6];
    let run = |f16_kv_cache: bool| {
        let mut g = Generator::with_options(
            &model,
            &GeneratorOptions {
                max_seq_len: 128,
                prefill_block: 4,
                f16_kv_cache,
                ..Default::default()
            },
        )
        .unwrap();
        let after_prompt = g.feed(&prompt).unwrap();
        let after_step = g.feed(&[1]).unwrap();
        g.reset();
        let after_reset = g.feed(&prompt).unwrap();
        assert_eq!(
            after_reset, after_prompt,
            "reset() should reproduce prompt logits"
        );
        (after_prompt, after_step)
    };
    let (f32_prompt, f32_step) = run(false);
    let (f16_prompt, f16_step) = run(true);
    assert!(
        close(&f16_prompt, &f32_prompt, 5.0e-3),
        "F16 KV prefill+decode logits drifted from F32:\n f16={:?}\n f32={:?}",
        &f16_prompt[..6.min(f16_prompt.len())],
        &f32_prompt[..6.min(f32_prompt.len())],
    );
    assert!(
        close(&f16_step, &f32_step, 5.0e-3),
        "F16 KV split-decode step logits drifted from F32:\n f16={:?}\n f32={:?}",
        &f16_step[..6.min(f16_step.len())],
        &f32_step[..6.min(f32_step.len())],
    );
}

#[test]
fn f16_kv_cache_halves_buffer_bytes_and_matches_f32_head_dim_128() {
    use meganeura::Graph;
    use meganeura::compile::{CompileOptions, ShaderEntry, WeightFormat};
    use meganeura::train::{Mode, SessionConfig};

    let (max_seq, heads, kv_heads, head_dim) = (128usize, 8u32, 2u32, 128u32);
    let q_dim = (heads * head_dim) as usize;
    let kv_dim = (kv_heads * head_dim) as usize;
    let block = 4usize;

    let build = |f16: bool, splits: u32| {
        let mut g = Graph::new();
        let q = g.input("q", &[block, q_dim]);
        let k = g.input("k", &[block, kv_dim]);
        let v = g.input("v", &[block, kv_dim]);
        let pos = g.input_u32("pos", &[1]);
        let valid = g.input_u32("valid", &[1]);
        let kc = if f16 {
            g.parameter_f16("k_cache", &[max_seq, kv_dim])
        } else {
            g.parameter("k_cache", &[max_seq, kv_dim])
        };
        let vc = if f16 {
            g.parameter_f16("v_cache", &[max_seq, kv_dim])
        } else {
            g.parameter("v_cache", &[max_seq, kv_dim])
        };
        let kw = g.cache_write_prefix(k, kc, pos, valid);
        let vw = g.cache_write_prefix(v, vc, pos, valid);
        let out = g.cached_block_attention(q, kw, vw, pos, valid, heads, kv_heads, head_dim, 0);
        g.set_outputs(vec![out, kw, vw]);
        let (mut session, _) = meganeura::build(
            &g,
            SessionConfig {
                mode: Mode::Inference,
                options: CompileOptions {
                    cached_attention_splits: Some(splits),
                    ..CompileOptions::from_env()
                },
                ..Default::default()
            },
        );
        let plan = session.plan();
        let k_ref = plan
            .param_buffers
            .iter()
            .find(|(name, _)| name == "k_cache")
            .unwrap()
            .1;
        let k_bytes = plan.buffers[k_ref.0 as usize];
        let expected_wf = if f16 {
            WeightFormat::F16
        } else {
            WeightFormat::F32
        };
        assert!(plan.dispatches.iter().any(|d| {
            d.shader == ShaderEntry::CacheWritePrefix && d.weight_format == expected_wf
        }));
        let attn_shader = if splits > 1 {
            ShaderEntry::CachedBlockAttentionSplit
        } else {
            ShaderEntry::CachedBlockAttention
        };
        assert!(
            plan.dispatches
                .iter()
                .any(|d| { d.shader == attn_shader && d.weight_format == expected_wf })
        );
        session.set_parameter("k_cache", &vec![0.0; max_seq * kv_dim]);
        session.set_parameter("v_cache", &vec![0.0; max_seq * kv_dim]);
        (session, k_bytes)
    };

    let q_data: Vec<f32> = (0..block * q_dim)
        .map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.02)
        .collect();
    let k_data: Vec<f32> = (0..block * kv_dim)
        .map(|i| ((i * 23 % 89) as f32 - 44.0) * 0.02)
        .collect();
    let v_data: Vec<f32> = (0..block * kv_dim)
        .map(|i| ((i * 31 % 83) as f32 - 41.0) * 0.02)
        .collect();

    for splits in [1u32, 4] {
        let (mut s32, bytes32) = build(false, splits);
        let (mut s16, bytes16) = build(true, splits);
        assert_eq!(
            bytes16 * 2,
            bytes32,
            "F16 KV cache must be half the F32 size"
        );

        for s in [&mut s32, &mut s16] {
            for step in 0..3u32 {
                s.set_input("q", &q_data);
                s.set_input("k", &k_data);
                s.set_input("v", &v_data);
                s.set_input_u32("pos", &[step * block as u32]);
                s.set_input_u32("valid", &[block as u32]);
                s.step();
                s.wait();
            }
        }
        let out32 = s32.read_output(block * q_dim);
        let out16 = s16.read_output(block * q_dim);
        assert!(
            close(&out16, &out32, 5.0e-3),
            "splits={splits}: F16 KV attention drifted from F32"
        );

        // Logical readback of additional F16 cache outputs must widen packed
        // halves cleanly instead of panicking or reinterpreting bytes as F32.
        let mut k32_out = vec![0.0f32; max_seq * kv_dim];
        let mut k16_out = vec![0.0f32; max_seq * kv_dim];
        s32.read_output_by_index(1, &mut k32_out);
        s16.read_output_by_index(1, &mut k16_out);
        assert!(
            close(&k16_out, &k32_out, 5.0e-3),
            "splits={splits}: read_output_by_index on F16 K cache drifted from F32"
        );
        let mut v32_out = vec![0.0f32; max_seq * kv_dim];
        let mut v16_out = vec![0.0f32; max_seq * kv_dim];
        s32.read_output_by_index(2, &mut v32_out);
        s16.read_output_by_index(2, &mut v16_out);
        assert!(
            close(&v16_out, &v32_out, 5.0e-3),
            "splits={splits}: read_output_by_index on F16 V cache drifted from F32"
        );
    }
}

#[test]
fn f16_kv_cache_wide_heads_live_splits_and_window_match_f32() {
    use meganeura::Graph;
    use meganeura::compile::{CompileOptions, ShaderEntry, WeightFormat};
    use meganeura::train::{Mode, SessionConfig};

    // Exercise MAX_PAIRS_PER_THREAD > 1 (head_dim 256, 512), non-power-of-two
    // head_dim (96), multiple live splits (kv_len=80 with splits=4), and a
    // sliding attention window (window_size=48).
    let (max_seq, heads, kv_heads, block, kv_len, window_size) =
        (96usize, 4u32, 2u32, 8usize, 80usize, 48u32);

    for &head_dim in &[96u32, 256, 512] {
        let q_dim = (heads * head_dim) as usize;
        let kv_dim = (kv_heads * head_dim) as usize;
        let build = |f16: bool, splits: u32| {
            let mut g = Graph::new();
            let q = g.input("q", &[block, q_dim]);
            let k = g.input("k", &[block, kv_dim]);
            let v = g.input("v", &[block, kv_dim]);
            let pos = g.input_u32("pos", &[1]);
            let valid = g.input_u32("valid", &[1]);
            let kc = if f16 {
                g.parameter_f16("k_cache", &[max_seq, kv_dim])
            } else {
                g.parameter("k_cache", &[max_seq, kv_dim])
            };
            let vc = if f16 {
                g.parameter_f16("v_cache", &[max_seq, kv_dim])
            } else {
                g.parameter("v_cache", &[max_seq, kv_dim])
            };
            let kw = g.cache_write_prefix(k, kc, pos, valid);
            let vw = g.cache_write_prefix(v, vc, pos, valid);
            let out = g.cached_block_attention(
                q,
                kw,
                vw,
                pos,
                valid,
                heads,
                kv_heads,
                head_dim,
                window_size,
            );
            g.set_outputs(vec![out, kw, vw]);
            let (mut session, _) = meganeura::build(
                &g,
                SessionConfig {
                    mode: Mode::Inference,
                    options: CompileOptions {
                        cached_attention_splits: Some(splits),
                        ..CompileOptions::from_env()
                    },
                    ..Default::default()
                },
            );
            let expected_wf = if f16 {
                WeightFormat::F16
            } else {
                WeightFormat::F32
            };
            let attn_shader = if splits > 1 {
                ShaderEntry::CachedBlockAttentionSplit
            } else {
                ShaderEntry::CachedBlockAttention
            };
            assert!(
                session
                    .plan()
                    .dispatches
                    .iter()
                    .any(|d| { d.shader == attn_shader && d.weight_format == expected_wf })
            );
            session.set_parameter("k_cache", &vec![0.0; max_seq * kv_dim]);
            session.set_parameter("v_cache", &vec![0.0; max_seq * kv_dim]);
            session
        };

        let steps = kv_len / block;
        let q_data: Vec<f32> = (0..block * q_dim)
            .map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.015)
            .collect();
        let k_steps: Vec<Vec<f32>> = (0..steps)
            .map(|s| {
                (0..block * kv_dim)
                    .map(|i| (((i * 23 + s * 13) % 89) as f32 - 44.0) * 0.015)
                    .collect()
            })
            .collect();
        let v_steps: Vec<Vec<f32>> = (0..steps)
            .map(|s| {
                (0..block * kv_dim)
                    .map(|i| (((i * 31 + s * 7) % 83) as f32 - 41.0) * 0.015)
                    .collect()
            })
            .collect();

        for splits in [1u32, 4] {
            let mut s32 = build(false, splits);
            let mut s16 = build(true, splits);
            for s in [&mut s32, &mut s16] {
                for step in 0..steps {
                    s.set_input("q", &q_data);
                    s.set_input("k", &k_steps[step]);
                    s.set_input("v", &v_steps[step]);
                    s.set_input_u32("pos", &[(step * block) as u32]);
                    s.set_input_u32("valid", &[block as u32]);
                    s.step();
                    s.wait();
                }
            }
            let out32 = s32.read_output(block * q_dim);
            let out16 = s16.read_output(block * q_dim);
            assert!(
                close(&out16, &out32, 5.0e-3),
                "head_dim={head_dim} splits={splits}: F16 KV attention drifted from F32"
            );
        }
    }
}

/// A greedy generator takes the argmax on the GPU and reads back the token
/// id alone. Across a wide prefill and single-token decode it must produce
/// the tokens a host argmax over the logits does, and it has no logits to
/// sample from.
#[test]
fn greedy_generator_matches_host_argmax() {
    let model = tiny_llama();
    let generator = |greedy: bool| {
        Generator::with_options(
            &model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 4,
                greedy,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let mut full = generator(false);
    let mut greedy = generator(true);

    let options = GenerationOptions {
        max_tokens: 12,
        temperature: 0.0,
        repeat_penalty: 1.0,
        stop_at_end_of_generation: false,
        ..Default::default()
    };
    let prompt = [0u32, 1, 2, 3, 4];
    let want = full.generate_tokens(&prompt, &options).unwrap();
    assert_eq!(want.len(), 12);
    assert_eq!(greedy.generate_tokens(&prompt, &options).unwrap(), want);

    let sampled = GenerationOptions {
        temperature: 0.8,
        ..options
    };
    assert!(greedy.generate_tokens(&[0], &sampled).is_err());
    assert!(greedy.feed(&[0]).is_err());
}

// ---------------------------------------------------------------------------
// Speculative decoding
//
// The ramp-weight fixture above settles into repeating one token, where a
// suffix draft is a single token and never worth a verify step, and it has
// near-ties (two logits 3e-5 standard deviations apart after `[0, 1, 2, 3]`)
// that the verify graph may break either way. These tests need a model whose
// greedy continuation is known in advance and decided by a wide margin, so
// that what they assert about tokens holds on every GPU, and they compare
// logits within a tolerance wherever the cache contents are in question.
// ---------------------------------------------------------------------------

/// One entry of a 64 × 64 Hadamard matrix, whose rows are orthogonal.
fn hadamard(row: usize, col: usize) -> f32 {
    if (row & col).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

fn f32_tensor(dims: Vec<usize>, values: &[f32]) -> GgufTensor {
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    GgufTensor::new(dims, GgmlType::F32, bytes)
}

/// `tiny_llama` taught to count: after token `t` comes `t + 1`, wrapping at
/// the vocabulary.
///
/// Token `t` embeds as a Hadamard row, and an untied head scores that row
/// about 64 for token `t + 1` and about 0 for every other. The layers keep
/// their ramp weights. What they add to the residual stream is small beside
/// the embedding: enough to move the logits with the context, so that a
/// wrong cache row shows in them, and far too little to change the winner.
fn counting_llama() -> GgufModel {
    assert_eq!(HIDDEN, 64);
    let mut model = tiny_llama();
    let row_of = |token: usize| token + 1;
    let table: Vec<f32> = (0..VOCAB)
        .flat_map(|t| (0..HIDDEN).map(move |h| 0.25 * hadamard(row_of(t), h)))
        .collect();
    let head: Vec<f32> = (0..VOCAB)
        .flat_map(|next| {
            let token = (next + VOCAB - 1) % VOCAB;
            (0..HIDDEN).map(move |h| hadamard(row_of(token), h))
        })
        .collect();
    let mut set = |name: &str, tensor: GgufTensor| {
        model.tensors.insert(name.to_string(), tensor);
    };
    set("token_embd.weight", f32_tensor(vec![HIDDEN, VOCAB], &table));
    set(
        "output_norm.weight",
        f32_tensor(vec![HIDDEN], &[1.0; HIDDEN]),
    );
    set("output.weight", f32_tensor(vec![HIDDEN, VOCAB], &head));
    model
}

/// `len` tokens counting up from `first`, as [`counting_llama`] generates.
fn count_from(first: u32, len: usize) -> Vec<u32> {
    (0..len as u32)
        .map(|i| (first + i) % VOCAB as u32)
        .collect()
}

/// Greedy generation of `max_tokens` tokens, whatever they are.
fn greedy_run(max_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        max_tokens,
        stop_at_end_of_generation: false,
        ..Default::default()
    }
}

/// How far apart two generators' logits may be when their caches hold the
/// same tokens written by different kernels. `CACHE_ROW_TOLERANCE` in
/// [`close`]'s terms; one wrong row moves them much further, which
/// [`assert_caches_agree`] checks each time.
const CACHE_ROW_TOLERANCE: f32 = 5.0e-3;

/// Check that `generator`'s cache holds exactly `tokens`, by feeding one
/// more token to it and to a fresh generator that was fed `tokens` directly.
/// Both generators must return logits, so neither is `greedy`.
fn assert_caches_agree(
    label: &str,
    model: &GgufModel,
    options: &GeneratorOptions,
    generator: &mut Generator,
    tokens: &[u32],
) {
    assert_eq!(generator.position(), tokens.len(), "{label}: position");
    let plain = GeneratorOptions {
        speculative_draft_tokens: 0,
        ..options.clone()
    };
    let probe = 17;
    let replay = |tokens: &[u32]| {
        let mut fresh = Generator::with_options(model, &plain).unwrap();
        fresh.feed(tokens).unwrap();
        fresh.feed(&[probe]).unwrap()
    };
    let got = generator.feed(&[probe]).unwrap();
    let want = replay(tokens);
    assert!(
        close(&got, &want, CACHE_ROW_TOLERANCE),
        "{label}: the cache does not hold the committed tokens:\n got={:?}\n want={:?}",
        &got[..6],
        &want[..6],
    );
    // The comparison has to be able to fail: one different token in the
    // middle of the cache must take the logits out of tolerance.
    let mut altered = tokens.to_vec();
    let middle = altered.len() / 2;
    altered[middle] = (altered[middle] + 5) % VOCAB as u32;
    assert!(
        !close(&replay(&altered), &want, CACHE_ROW_TOLERANCE),
        "{label}: the logits do not tell one cache row from another"
    );
}

/// A prompt on which the first draft is wrong from its first token, the
/// second is right for three tokens of five, and the rest are right.
fn prompt_with_a_decoy() -> Vec<u32> {
    // A run the generation will reach and can copy from.
    let mut prompt = count_from(10, 15);
    // `3, 4` followed by something other than 5: the generation starts
    // with `3 -> 4`, so this is the first match, and it is wrong.
    prompt.extend([3, 4, 7, 7]);
    // A second run that is right up to 12 and then is not.
    prompt.extend([6, 7, 8, 9, 10, 11, 12, 30, 30, 30]);
    prompt.extend([20, 3]);
    prompt
}

/// Rejected, partly accepted and fully accepted drafts in one run, then a
/// continuation, against the same generator without drafts.
fn check_rollback(label: &str, model: &GgufModel, f16_kv_cache: bool) {
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 96,
        prefill_block: 4,
        f16_kv_cache,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    let mut plain = Generator::with_options(model, &options(0)).unwrap();
    let mut spec = Generator::with_options(model, &options(5)).unwrap();
    assert_eq!(plain.speculative_draft_tokens(), 0);
    assert_eq!(spec.speculative_draft_tokens(), 5);

    let prompt = prompt_with_a_decoy();
    let want = plain.generate_tokens(&prompt, &greedy_run(22)).unwrap();
    assert_eq!(want, count_from(4, 22), "{label}: the fixture counts");
    let got = spec.generate_tokens(&prompt, &greedy_run(22)).unwrap();
    assert_eq!(got, want, "{label}: tokens");
    assert_eq!(spec.position(), plain.position(), "{label}: position");
    // `4` is verified with the decoy `7, 7, 6, 7, 8`, which is rejected
    // whole; that suspends drafting for the four steps to `9`. There
    // `10, 11, 12, 30, 30` is right for three tokens, and from `13` and
    // `19` the first run supplies five right ones each.
    assert_eq!(
        spec.speculative_stats(),
        SpeculativeStats {
            verify_steps: 4,
            draft_tokens: 20,
            accepted_tokens: 13,
            unprofitable_steps: 1,
            backoff_steps: 4,
            short_drafts: 0,
        },
        "{label}"
    );
    assert_eq!(plain.speculative_stats(), SpeculativeStats::default());

    // A second turn continues from a cache in which rejected drafts left
    // rows behind.
    let want_more = plain.generate_tokens(&[4, 5], &greedy_run(8)).unwrap();
    let got_more = spec.generate_tokens(&[4, 5], &greedy_run(8)).unwrap();
    assert_eq!(want_more, count_from(6, 8), "{label}: the fixture counts");
    assert_eq!(got_more, want_more, "{label}: continuation");
    assert!(spec.speculative_stats().accepted_tokens > 13, "{label}");

    let mut tokens = prompt;
    tokens.extend(&got);
    tokens.extend([4, 5]);
    tokens.extend(&got_more);
    assert_caches_agree(label, model, &options(5), &mut spec, &tokens);
}

/// What this checks is narrower than equality with plain greedy decoding,
/// which speculative decoding does not promise: on a model whose every
/// choice has a wide margin the two agree, and the cache holds the
/// committed tokens after drafts were rejected.
#[test]
fn speculative_decode_rolls_back_rejected_drafts_and_agrees_with_plain_greedy_on_wide_margins() {
    check_rollback("f32", &counting_llama(), false);
    check_rollback("q4_0", &q4_0(counting_llama()), false);
}

#[test]
fn speculative_decode_rolls_back_in_an_f16_kv_cache() {
    check_rollback("f32, f16 cache", &counting_llama(), true);
    check_rollback("q4_0, f16 cache", &q4_0(counting_llama()), true);
}

/// Fifteen drafts and the anchor make the 16-row block, which for Q4_0
/// weights is the wide `SmallBatchIntDot` variant in every projection and
/// in the head. Both through a generator that returns logits, whose cache
/// can be checked, and through a greedy one, whose decode session ends in
/// the GPU argmax as the verify session does.
#[test]
fn fifteen_accepted_drafts_fill_the_widest_verify_block() {
    for (label, model, greedy) in [
        ("f32", counting_llama(), false),
        ("q4_0", q4_0(counting_llama()), false),
        ("q4_0, greedy", q4_0(counting_llama()), true),
    ] {
        let options = |drafts: usize| GeneratorOptions {
            max_seq_len: 160,
            prefill_block: 4,
            greedy,
            speculative_draft_tokens: drafts,
            ..Default::default()
        };
        let mut plain = Generator::with_options(&model, &options(0)).unwrap();
        // More than a block holds is clamped.
        let mut spec = Generator::with_options(&model, &options(40)).unwrap();
        assert_eq!(spec.speculative_draft_tokens(), 15, "{label}");

        // One lap of the vocabulary and the start of the next: every draft
        // is a copy of the lap before.
        let prompt = count_from(0, 40);
        let want = plain.generate_tokens(&prompt, &greedy_run(64)).unwrap();
        assert_eq!(want, count_from(8, 64), "{label}: the fixture counts");
        let got = spec.generate_tokens(&prompt, &greedy_run(64)).unwrap();
        assert_eq!(got, want, "{label}: tokens");
        assert_eq!(spec.position(), plain.position(), "{label}: position");
        // Each verify step yields 16 tokens, until the budget leaves 15.
        assert_eq!(
            spec.speculative_stats(),
            SpeculativeStats {
                verify_steps: 4,
                draft_tokens: 60,
                accepted_tokens: 60,
                ..Default::default()
            },
            "{label}"
        );

        let want_more = plain.generate_tokens(&[9, 10], &greedy_run(20)).unwrap();
        let got_more = spec.generate_tokens(&[9, 10], &greedy_run(20)).unwrap();
        assert_eq!(got_more, want_more, "{label}: continuation");
        if !greedy {
            let mut tokens = prompt;
            tokens.extend(&got);
            tokens.extend([9, 10]);
            tokens.extend(&got_more);
            assert_caches_agree(label, &model, &options(15), &mut spec, &tokens);
        }
    }
}

/// The verify pass agrees with a draft that is the end-of-generation token
/// and with the drafts after it. Generation must stop in front of it as it
/// does without drafts, and none of those rows may count as cache.
#[test]
fn an_end_of_generation_token_among_accepted_drafts_ends_the_run() {
    let mut model = counting_llama();
    model.metadata.insert(
        "tokenizer.ggml.eos_token_id".to_string(),
        GgufValue::U32(20),
    );
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 96,
        prefill_block: 4,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    let mut plain = Generator::with_options(&model, &options(0)).unwrap();
    let mut spec = Generator::with_options(&model, &options(5)).unwrap();
    let stopping = GenerationOptions {
        max_tokens: 32,
        ..Default::default()
    };

    let prompt = count_from(0, 42);
    let want = plain.generate_tokens(&prompt, &stopping).unwrap();
    assert_eq!(want, count_from(10, 10), "the fixture counts up to 20");
    let got = spec.generate_tokens(&prompt, &stopping).unwrap();
    assert_eq!(got, want);
    // `10` takes `11..=15` with it, and `16` takes `17..=21`: the stop is
    // the fourth draft of five that were all accepted.
    assert_eq!(
        spec.speculative_stats(),
        SpeculativeStats {
            verify_steps: 2,
            draft_tokens: 10,
            accepted_tokens: 10,
            ..Default::default()
        }
    );

    let mut tokens = prompt;
    tokens.extend(&got);
    assert_caches_agree("eog", &model, &options(5), &mut spec, &tokens);
}

/// The cache runs out while there is still a draft to take: the draft is
/// cut to the room there is, and the run ends as it does without drafts,
/// with one last token that has no row.
#[test]
fn a_draft_is_cut_to_the_room_left_in_the_cache() {
    let model = q4_0(counting_llama());
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 48,
        prefill_block: 4,
        greedy: true,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    let mut plain = Generator::with_options(&model, &options(0)).unwrap();
    let mut spec = Generator::with_options(&model, &options(15)).unwrap();

    // Eight rows are free: the anchor and seven drafts of a possible 15.
    let prompt = count_from(0, 40);
    let want = plain.generate_tokens(&prompt, &greedy_run(1000)).unwrap();
    assert_eq!(want, count_from(8, 9), "the fixture counts to a full cache");
    assert_eq!(
        spec.generate_tokens(&prompt, &greedy_run(1000)).unwrap(),
        want
    );
    assert_eq!(spec.position(), 48);
    assert_eq!(plain.position(), 48);
    assert_eq!(
        spec.speculative_stats(),
        SpeculativeStats {
            verify_steps: 1,
            draft_tokens: 7,
            accepted_tokens: 7,
            ..Default::default()
        }
    );

    // Two rows are free: one draft could fit, which is not worth a step.
    plain.reset();
    spec.reset();
    let prompt = count_from(0, 46);
    let want = plain.generate_tokens(&prompt, &greedy_run(1000)).unwrap();
    assert_eq!(want, count_from(14, 3));
    assert_eq!(
        spec.generate_tokens(&prompt, &greedy_run(1000)).unwrap(),
        want
    );
    assert_eq!(spec.position(), 48);
    assert_eq!(spec.speculative_stats(), SpeculativeStats::default());
}

/// Drafts that keep failing are tried less and less often, and drafting
/// picks up again once a probe succeeds.
#[test]
fn drafting_backs_off_from_decoys_and_resumes_when_a_probe_pays() {
    let model = counting_llama();
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 256,
        prefill_block: 4,
        greedy: true,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    let mut plain = Generator::with_options(&model, &options(0)).unwrap();
    let mut spec = Generator::with_options(&model, &options(5)).unwrap();

    // Every counting pair `t, t + 1` once, followed by a token that is not
    // `t + 2`: whenever the drafter is asked, it has a wrong answer.
    let vocab = VOCAB as u32;
    let prompt: Vec<u32> = (0..vocab)
        .flat_map(|t| [t, (t + 1) % vocab, (t + 9) % vocab])
        .collect();
    let want = plain.generate_tokens(&prompt, &greedy_run(64)).unwrap();
    assert_eq!(want, count_from(9, 64), "the fixture counts");
    assert_eq!(
        spec.generate_tokens(&prompt, &greedy_run(64)).unwrap(),
        want
    );
    // Four probes in 64 tokens, each rejected at its first draft, with
    // suspensions of 4, 8 and 16 steps and then 30 of 32: the last two
    // tokens of the budget leave no room for a draft, suspended or not.
    assert_eq!(
        spec.speculative_stats(),
        SpeculativeStats {
            verify_steps: 4,
            draft_tokens: 20,
            accepted_tokens: 0,
            unprofitable_steps: 4,
            backoff_steps: 58,
            short_drafts: 0,
        }
    );

    // By now the generated text holds two laps of right answers, which are
    // more recent and match a longer suffix than the decoys do.
    let want_more = plain.generate_tokens(&[9], &greedy_run(40)).unwrap();
    assert_eq!(
        spec.generate_tokens(&[9], &greedy_run(40)).unwrap(),
        want_more
    );
    let stats = spec.speculative_stats();
    assert_eq!(stats.unprofitable_steps, 4, "{stats:?}");
    assert_eq!(stats.backoff_steps, 60, "{stats:?}");
    assert!(stats.accepted_tokens >= 30, "{stats:?}");
}

/// The verify session is greedy by construction. Options that sample, or
/// that penalize repeats, must not go through it: the generator decodes as
/// one without drafts does.
#[test]
fn a_generator_with_drafts_decodes_normally_when_the_options_are_not_greedy() {
    let model = tiny_llama();
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 64,
        prefill_block: 4,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    let mut plain = Generator::with_options(&model, &options(0)).unwrap();
    let mut spec = Generator::with_options(&model, &options(5)).unwrap();
    assert_eq!(spec.speculative_draft_tokens(), 5);

    // Repetitive, so that the drafter would have something to propose.
    let prompt = [1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
    let sampled = GenerationOptions {
        temperature: 0.8,
        seed: 7,
        ..greedy_run(24)
    };
    let penalized = GenerationOptions {
        repeat_penalty: 1.3,
        ..greedy_run(24)
    };
    for (label, generation) in [("sampled", sampled), ("penalized", penalized)] {
        assert!(!generation.is_greedy());
        plain.reset();
        spec.reset();
        let want = plain.generate_tokens(&prompt, &generation).unwrap();
        let got = spec.generate_tokens(&prompt, &generation).unwrap();
        assert_eq!(got, want, "{label}");
        assert_eq!(spec.position(), plain.position(), "{label}");
        assert_eq!(
            spec.speculative_stats(),
            SpeculativeStats::default(),
            "{label}"
        );
    }
}

/// `generate` and `generate_streaming` run the loop `generate_tokens`
/// does, so they draft too, and the tokens of one verify step still reach
/// the callback one at a time. Stopping the stream inside an accepted run
/// commits what was shown and nothing after it.
#[test]
fn the_text_api_drafts_and_streams_accepted_tokens_one_by_one() {
    let model = counting_llama();
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 96,
        prefill_block: 4,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    // Token `t` is the letter `t` places after `a`, so counting spells the
    // alphabet; the text stays inside it.
    let prompt = "abcdefghijklmnopabcd";
    let generation = greedy_run(12);
    let accepted_two_runs = SpeculativeStats {
        verify_steps: 2,
        draft_tokens: 10,
        accepted_tokens: 10,
        ..Default::default()
    };

    let mut spec = Generator::with_options(&model, &options(5)).unwrap();
    assert_eq!(spec.generate(prompt, &generation).unwrap(), "efghijklmnop");
    assert_eq!(spec.speculative_stats(), accepted_two_runs);
    assert_eq!(spec.position(), prompt.len() + 12);

    spec.reset();
    let mut pieces: Vec<String> = Vec::new();
    spec.generate_streaming(prompt, &generation, |piece| {
        pieces.push(piece.to_string());
        true
    })
    .unwrap();
    assert_eq!(
        pieces,
        ["e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p"]
    );
    assert_eq!(spec.speculative_stats(), accepted_two_runs);

    // `e` is verified with `fghij`, all of them accepted; the caller stops
    // at `g`. `h`, `i` and `j` have rows in the cache that must not count.
    spec.reset();
    let mut seen = String::new();
    spec.generate_streaming(prompt, &generation, |piece| {
        seen.push_str(piece);
        seen.len() < 3
    })
    .unwrap();
    assert_eq!(seen, "efg");
    assert_eq!(spec.speculative_stats().accepted_tokens, 5);
    let vocab = spec.vocab().unwrap();
    let mut tokens = vocab.encode(prompt);
    tokens.extend(vocab.encode_plain("efg"));
    assert_caches_agree("cancelled", &model, &options(5), &mut spec, &tokens);
}

/// `tiny_llama` with a feed-forward 256 wide, the block length of a
/// K-quant, and its down projections stored as Q4_K. All-zero blocks are
/// valid Q4_K and decode to zero weights.
fn tiny_llama_with_q4_k() -> GgufModel {
    const WIDE: usize = 256;
    let mut model = tiny_llama();
    model.metadata.insert(
        "llama.feed_forward_length".to_string(),
        GgufValue::U32(WIDE as u32),
    );
    for layer in 0..LAYERS {
        let mut set = |name: &str, tensor: GgufTensor| {
            model.tensors.insert(format!("blk.{layer}.{name}"), tensor);
        };
        set("ffn_gate.weight", tensor(vec![HIDDEN, WIDE], 40 + layer));
        set("ffn_up.weight", tensor(vec![HIDDEN, WIDE], 50 + layer));
        set(
            "ffn_down.weight",
            GgufTensor::new(vec![WIDE, HIDDEN], GgmlType::Q4K, vec![0; HIDDEN * 144]),
        );
    }
    model
}

/// No small-batch kernel reads K-quant weights, so a verify step over them
/// would cost more than the decode steps it usually replaces. The generator
/// must come up without the verify session and decode as usual.
#[test]
fn k_quant_weights_turn_speculative_decoding_off() {
    let model = tiny_llama_with_q4_k();
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 64,
        prefill_block: 4,
        greedy: true,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    let mut plain = Generator::with_options(&model, &options(0)).unwrap();
    let mut spec = Generator::with_options(&model, &options(5)).unwrap();
    assert_eq!(spec.speculative_draft_tokens(), 0);

    let prompt = [1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
    let want = plain.generate_tokens(&prompt, &greedy_run(24)).unwrap();
    assert_eq!(
        spec.generate_tokens(&prompt, &greedy_run(24)).unwrap(),
        want
    );
    assert_eq!(spec.speculative_stats(), SpeculativeStats::default());
}

/// A Q4_0 file often keeps a few tensors in Q4_1, which the small-batch
/// kernel does not read either. A small share of the work on the scalar
/// kernel must not turn drafting off for the whole model.
#[test]
fn a_few_q4_1_tensors_leave_speculative_decoding_on() {
    let mut model = q4_0(counting_llama());
    // One key projection of 14: under 3% of the quantized product work.
    // All-zero Q4_1 blocks (two f16s and 16 nibble bytes) are zero weights.
    model.tensors.insert(
        "blk.0.attn_k.weight".to_string(),
        GgufTensor::new(
            vec![HIDDEN, KV_DIM],
            GgmlType::Q4_1,
            vec![0; HIDDEN / 32 * KV_DIM * 20],
        ),
    );
    let options = |drafts: usize| GeneratorOptions {
        max_seq_len: 96,
        prefill_block: 4,
        greedy: true,
        speculative_draft_tokens: drafts,
        ..Default::default()
    };
    let mut plain = Generator::with_options(&model, &options(0)).unwrap();
    let mut spec = Generator::with_options(&model, &options(5)).unwrap();
    assert_eq!(spec.speculative_draft_tokens(), 5);

    let prompt = count_from(0, 40);
    let want = plain.generate_tokens(&prompt, &greedy_run(24)).unwrap();
    assert_eq!(want, count_from(8, 24), "the fixture counts");
    assert_eq!(
        spec.generate_tokens(&prompt, &greedy_run(24)).unwrap(),
        want
    );
    let stats = spec.speculative_stats();
    assert_eq!(stats.accepted_tokens, stats.draft_tokens, "{stats:?}");
    assert!(stats.accepted_tokens >= 15, "{stats:?}");
}
