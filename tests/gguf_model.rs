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
    ModelConfig,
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
    let mut model = tiny_llama();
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

#[test]
fn q4_kv_cache_compresses_buffer_6_4x_and_matches_f32_across_gqa_and_splits() {
    use meganeura::Graph;
    use meganeura::compile::{CompileOptions, ShaderEntry, WeightFormat};
    use meganeura::train::{Mode, SessionConfig};

    for &(heads, kv_heads, head_dim, window_size) in &[
        (9u32, 3u32, 64u32, 0u32), // GQA=3 (q_group=3), SmolLM2 shape
        (16, 2, 128, 0),           // GQA=8 (q_group=4), Qwen 3B shape
        (4, 2, 96, 48),            // GQA=2 (q_group=2), non-pow2 head_dim + window
        (4, 4, 256, 0),            // MHA (q_group=1), wide head_dim
    ] {
        let (max_seq, block, steps) = (96usize, 4usize, 16usize);
        let q_dim = (heads * head_dim) as usize;
        let kv_dim = (kv_heads * head_dim) as usize;

        let build = |q4: bool, splits: u32| {
            let mut g = Graph::new();
            let q = g.input("q", &[block, q_dim]);
            let k = g.input("k", &[block, kv_dim]);
            let v = g.input("v", &[block, kv_dim]);
            let pos = g.input_u32("pos", &[1]);
            let valid = g.input_u32("valid", &[1]);
            let kc = if q4 {
                g.parameter_q4("k_cache", &[max_seq, kv_dim])
            } else {
                g.parameter("k_cache", &[max_seq, kv_dim])
            };
            let vc = if q4 {
                g.parameter_q4("v_cache", &[max_seq, kv_dim])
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
            let plan = session.plan();
            let k_ref = plan
                .param_buffers
                .iter()
                .find(|(name, _)| name == "k_cache")
                .unwrap()
                .1;
            let k_bytes = plan.buffers[k_ref.0 as usize];
            let expected_wf = if q4 {
                WeightFormat::Q4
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
                    .any(|d| d.shader == attn_shader && d.weight_format == expected_wf)
            );
            if q4 {
                let zeros = vec![0u8; (max_seq * kv_dim / 32) * 20];
                session.set_parameter_packed("k_cache", &zeros);
                session.set_parameter_packed("v_cache", &zeros);
            } else {
                session.set_parameter("k_cache", &vec![0.0; max_seq * kv_dim]);
                session.set_parameter("v_cache", &vec![0.0; max_seq * kv_dim]);
            }
            (session, k_bytes)
        };

        let q_data: Vec<f32> = (0..block * q_dim)
            .map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.02)
            .collect();
        let k_steps: Vec<Vec<f32>> = (0..steps)
            .map(|s| {
                (0..block * kv_dim)
                    .map(|i| (((i * 23 + s * 13) % 89) as f32 - 44.0) * 0.02)
                    .collect()
            })
            .collect();
        let v_steps: Vec<Vec<f32>> = (0..steps)
            .map(|s| {
                (0..block * kv_dim)
                    .map(|i| (((i * 31 + s * 7) % 83) as f32 - 41.0) * 0.02)
                    .collect()
            })
            .collect();

        for splits in [1u32, 4] {
            let (mut s32, bytes32) = build(false, splits);
            let (mut s4, bytes4) = build(true, splits);
            assert_eq!(
                bytes4 * 32,
                bytes32 * 5,
                "Q4 KV cache must be 5/32 (6.4x smaller) of F32"
            );

            for s in [&mut s32, &mut s4] {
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
            let out4 = s4.read_output(block * q_dim);
            assert!(out4.iter().all(|v| v.is_finite()));
            // 4-bit quantization (16 levels per 32-elem block) has ~3.3% max step error;
            // attention weighted average stays well within 0.05 absolute of F32.
            assert!(
                close(&out4, &out32, 6.0e-2),
                "heads={heads} kv={kv_heads} hd={head_dim} win={window_size} splits={splits}: Q4 KV attention drifted too far from F32"
            );

            // Logical readback of Q4 cache outputs widens packed KV32 blocks cleanly.
            let mut k32_out = vec![0.0f32; max_seq * kv_dim];
            let mut k4_out = vec![0.0f32; max_seq * kv_dim];
            s32.read_output_by_index(1, &mut k32_out);
            s4.read_output_by_index(1, &mut k4_out);
            assert!(
                close(&k4_out, &k32_out, 8.0e-2),
                "read_output_by_index on Q4 K cache drifted from F32"
            );
        }
    }
}

#[test]
fn q4_and_hybrid_kv_cache_generator_runs_and_resets_cleanly() {
    use meganeura::load::gguf::KvCacheFormat;

    // Build a synthetic Llama with head_dim = 32 (divisible by 32 for Q4 KV).
    let (hidden, layers, heads, kv_heads, ffn, vocab) =
        (128usize, 2usize, 4u32, 2u32, 256usize, 32usize);
    let head_dim = hidden / heads as usize;
    let kv_dim = kv_heads as usize * head_dim;
    let mut metadata: HashMap<String, GgufValue> = HashMap::new();
    metadata.insert(
        "general.architecture".into(),
        GgufValue::String("llama".into()),
    );
    metadata.insert(
        "llama.embedding_length".into(),
        GgufValue::U32(hidden as u32),
    );
    metadata.insert("llama.block_count".into(), GgufValue::U32(layers as u32));
    metadata.insert("llama.attention.head_count".into(), GgufValue::U32(heads));
    metadata.insert(
        "llama.attention.head_count_kv".into(),
        GgufValue::U32(kv_heads),
    );
    metadata.insert(
        "llama.feed_forward_length".into(),
        GgufValue::U32(ffn as u32),
    );
    metadata.insert(
        "llama.attention.layer_norm_rms_epsilon".into(),
        GgufValue::F32(1.0e-5),
    );
    metadata.insert("llama.rope.freq_base".into(), GgufValue::F32(10_000.0));
    metadata.insert("llama.context_length".into(), GgufValue::U32(512));
    let tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| GgufValue::String(((FIRST_BYTE + i as u8) as char).to_string()))
        .collect();
    metadata.insert("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens));
    let mut tensors = HashMap::new();
    tensors.insert("token_embd.weight".into(), tensor(vec![hidden, vocab], 1));
    tensors.insert("output_norm.weight".into(), tensor(vec![hidden], 2));
    tensors.insert("output.weight".into(), tensor(vec![hidden, vocab], 3));
    for l in 0..layers {
        let s = 10 + l * 20;
        tensors.insert(format!("blk.{l}.attn_norm.weight"), tensor(vec![hidden], s));
        tensors.insert(
            format!("blk.{l}.attn_q.weight"),
            tensor(vec![hidden, hidden], s + 1),
        );
        tensors.insert(
            format!("blk.{l}.attn_k.weight"),
            tensor(vec![hidden, kv_dim], s + 2),
        );
        tensors.insert(
            format!("blk.{l}.attn_v.weight"),
            tensor(vec![hidden, kv_dim], s + 3),
        );
        tensors.insert(
            format!("blk.{l}.attn_output.weight"),
            tensor(vec![hidden, hidden], s + 4),
        );
        tensors.insert(
            format!("blk.{l}.ffn_norm.weight"),
            tensor(vec![hidden], s + 5),
        );
        tensors.insert(
            format!("blk.{l}.ffn_gate.weight"),
            tensor(vec![hidden, ffn], s + 6),
        );
        tensors.insert(
            format!("blk.{l}.ffn_up.weight"),
            tensor(vec![hidden, ffn], s + 7),
        );
        tensors.insert(
            format!("blk.{l}.ffn_down.weight"),
            tensor(vec![ffn, hidden], s + 8),
        );
    }
    let model = GgufModel { metadata, tensors };

    // Hybrid on a Gemma2-style alternating windowed config must assign F16 to
    // windowed layers and Q4_0 to global layers.
    let mut g_hybrid = meganeura::Graph::new();
    let mut cfg = ModelConfig::from_gguf(&model).unwrap();
    cfg.sliding_window = Some(16);
    cfg.sliding_window_pattern = 2;
    cfg.architecture = meganeura::load::gguf::Architecture::Gemma2;
    let mut model_gemma2 = model.clone();
    for l in 0..layers {
        model_gemma2.tensors.insert(
            format!("blk.{l}.post_attention_norm.weight"),
            tensor(vec![hidden], 200 + l),
        );
        model_gemma2.tensors.insert(
            format!("blk.{l}.post_ffw_norm.weight"),
            tensor(vec![hidden], 210 + l),
        );
    }
    meganeura::load::gguf::graph::build_with_options(
        &mut g_hybrid,
        &model_gemma2,
        &cfg,
        1,
        32,
        meganeura::load::gguf::BuildOptions {
            kv_cache_format: Some(KvCacheFormat::Hybrid),
            ..Default::default()
        },
    )
    .unwrap();
    let find_dtype = |name: &str| {
        g_hybrid
            .nodes()
            .iter()
            .find(|n| matches!(&n.op, meganeura::graph::Op::Parameter { name: n_name } if n_name == name))
            .unwrap()
            .ty
            .dtype
    };
    assert_eq!(find_dtype("cache.0.k"), meganeura::DType::F16);
    assert_eq!(find_dtype("cache.1.k"), meganeura::DType::Q4_0);

    for fmt in [KvCacheFormat::Q4, KvCacheFormat::Hybrid] {
        let mut gen_f32 = Generator::with_options(
            &model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 4,
                kv_cache_format: Some(KvCacheFormat::F32),
                ..Default::default()
            },
        )
        .unwrap();
        let mut gen_q = Generator::with_options(
            &model,
            &GeneratorOptions {
                max_seq_len: 32,
                prefill_block: 4,
                kv_cache_format: Some(fmt),
                ..Default::default()
            },
        )
        .unwrap();

        let logits32 = gen_f32.feed(&[0, 1, 2, 3, 4]).unwrap();
        let logits_q = gen_q.feed(&[0, 1, 2, 3, 4]).unwrap();
        assert!(logits_q.iter().all(|v| v.is_finite()));
        assert!(
            close(&logits_q, &logits32, 0.25),
            "{fmt:?}: logits drifted too far from F32"
        );

        // Resetting caches must leave a clean, repeatable state.
        gen_q.reset();
        let logits_again = gen_q.feed(&[0, 1, 2, 3, 4]).unwrap();
        assert_eq!(
            logits_again, logits_q,
            "{fmt:?}: reset did not reproduce logits"
        );
    }
}
