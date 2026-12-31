/// Transcribe speech with Whisper-tiny using meganeura.
///
/// Downloads weights and the tokenizer from HuggingFace, builds the
/// encoder and the decoder graphs manually, and decodes greedily, a token
/// a run. Without a file, it runs the encoder alone on a synthetic mel
/// spectrogram.
///
/// Usage:
///   cargo run --release --features hf-hub --example whisper -- [speech.wav]
///
/// The file is 16-bit PCM at 16 kHz, of English, 30 seconds at most.
use meganeura::{Graph, Session, data::safetensors::SafeTensorsModel, models::whisper};

const REPO_ID: &str = "openai/whisper-tiny";

/// The tokens that start a transcript of English with no timestamps:
/// `<|startoftranscript|>`, `<|en|>`, `<|transcribe|>`, `<|notimestamps|>`.
const PROMPT: [u32; 4] = [50258, 50259, 50359, 50363];
/// `<|endoftext|>`.
const END: u32 = 50257;

fn main() {
    env_logger::init();

    let config = whisper::Config::whisper_tiny();
    let mel_len = 3000usize; // 30 seconds of audio
    let audio_len = mel_len / 2;
    let layers = config.n_decoder_layers;

    // --- Build graphs ---
    // The encoder, with the keys and values that the decoder attends to:
    // they depend on the audio only, so one run gives them to every token.
    println!("building Whisper-tiny graphs...");
    let mut g = Graph::new();
    let hidden = whisper::build_encoder(&mut g, &config, 1, mel_len as u32);
    let cross = whisper::build_cross_states(&mut g, &config, hidden);
    let mut outputs = vec![hidden];
    outputs.extend(cross.iter().flat_map(|&(k, v)| [k, v]));
    g.set_outputs(outputs);

    println!("compiling...");
    let mut encoder = meganeura::build(&g, meganeura::SessionConfig::inference_from_env()).0;
    println!(
        "  encoder: {} buffers, {} dispatches",
        encoder.plan().buffers.len(),
        encoder.plan().dispatches.len()
    );

    // --- Download and load weights ---
    println!("downloading {} weights...", REPO_ID);
    let model = SafeTensorsModel::download(REPO_ID).expect("download failed");
    let transposed = whisper::transposed_weight_names(&config);
    println!("loading weights...");
    load_weights(&mut encoder, &model, &transposed);

    let Some(path) = std::env::args().nth(1) else {
        // White noise mel spectrogram (not real audio, just tests the pipeline)
        let mel: Vec<f32> = (0..config.n_mels * mel_len)
            .map(|i| ((i * 17 + 5) % 1000) as f32 / 1000.0 - 0.5)
            .collect();
        println!("running encoder on synthetic mel spectrogram...");
        encoder.set_input("mel", &mel);
        encoder.step();
        encoder.wait();
        let output = encoder.read_output(audio_len * config.d_model);
        println!(
            "\nencoder output: [{}, {}] ({} elements)",
            audio_len,
            config.d_model,
            output.len()
        );
        println!(
            "  first 5 values: [{:.4}, {:.4}, {:.4}, {:.4}, {:.4}]",
            output[0], output[1], output[2], output[3], output[4]
        );
        return;
    };

    let mut g = Graph::new();
    let cross = whisper::cross_inputs(&mut g, &config, audio_len);
    let (logits, _, _) = whisper::build_decode_graph(&mut g, &config, &cross);
    g.set_outputs(vec![logits]);
    let mut decoder = meganeura::build(&g, meganeura::SessionConfig::inference_from_env()).0;
    println!(
        "  decoder: {} buffers, {} dispatches",
        decoder.plan().buffers.len(),
        decoder.plan().dispatches.len()
    );
    load_weights(&mut decoder, &model, &transposed);

    println!("loading tokenizer...");
    let api = hf_hub::api::sync::Api::new().expect("failed to create HF API");
    let tokenizer_path = api
        .model(REPO_ID.to_string())
        .get("tokenizer.json")
        .expect("failed to download tokenizer.json");
    let tokenizer =
        tokenizers::Tokenizer::from_file(tokenizer_path).expect("failed to load tokenizer");

    // --- The audio, once ---
    let samples = read_wav(&path);
    println!(
        "{path}: {:.1} s of audio",
        samples.len() as f32 / whisper::SAMPLE_RATE as f32
    );
    let start = std::time::Instant::now();
    let mel = whisper::log_mel_spectrogram(&config, &samples, mel_len);
    println!("  mel spectrogram: {:.0?}", start.elapsed());

    let start = std::time::Instant::now();
    encoder.set_input("mel", &mel);
    encoder.step();
    encoder.wait();
    let mut state = vec![0f32; audio_len * config.d_model];
    for layer in 0..layers {
        for (part, name) in ["k", "v"].into_iter().enumerate() {
            encoder.read_output_by_index(1 + 2 * layer + part, &mut state);
            decoder.set_input(&format!("cross.{layer}.{name}"), &state);
        }
    }
    println!("  encoder: {:.0?}", start.elapsed());

    // --- The transcript, a token a run ---
    let start = std::time::Instant::now();
    let mut tokens = PROMPT.to_vec();
    let mut logits = vec![0f32; config.vocab_size];
    let mut position = 0;
    while position < config.max_target_positions {
        decoder.set_input_u32("token_ids", &[tokens[position]]);
        decoder.set_input_u32("kv_pos", &[position as u32]);
        decoder.step();
        decoder.wait();
        position += 1;
        if position < tokens.len() {
            // Still reading the prompt.
            continue;
        }
        decoder.read_output_by_index(0, &mut logits);
        let (next, _) = (logits.iter().enumerate())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        if next as u32 == END {
            break;
        }
        tokens.push(next as u32);
    }
    let elapsed = start.elapsed();
    println!(
        "  decoder: {elapsed:.0?}, {:.1?} a token",
        elapsed / position as u32
    );

    let text = tokenizer
        .decode(&tokens[PROMPT.len()..], true)
        .expect("failed to decode");
    println!("\n{}", text.trim());
}

/// Store every parameter of the session that the checkpoint has, in
/// meganeura's layout.
fn load_weights(session: &mut Session, model: &SafeTensorsModel, transposed: &[String]) {
    for (name, _) in session.plan().param_buffers.clone() {
        // The graph adds the bias of a convolution as a step of its own.
        let stored = match name.strip_suffix(".fused_bias") {
            Some(conv) => format!("{conv}.bias"),
            None => name.clone(),
        };
        if !model.tensor_info().contains_key(&stored) {
            // The caches of the decoder: written before they are read.
            assert!(name.starts_with("kv_cache."), "{name} is not in the file");
            continue;
        }
        let data = if transposed.contains(&name) {
            model.tensor_f32_auto_transposed(&stored, 0)
        } else {
            model.tensor_f32_auto(&stored)
        };
        let data = data.unwrap_or_else(|e| panic!("{name}: {e}"));
        session.set_parameter(&name, &data);
    }
}

/// The samples of a WAV file of 16-bit PCM at Whisper's rate, its
/// channels averaged.
fn read_wav(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert!(
        bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "{path} is not a WAV file"
    );
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let mut channels = 0;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let len = u32_at(at + 4) as usize;
        let body = at + 8;
        match &bytes[at..at + 4] {
            b"fmt " => {
                assert_eq!(u16_at(body), 1, "{path} is not PCM");
                assert_eq!(u16_at(body + 14), 16, "{path} is not of 16 bits");
                assert_eq!(
                    u32_at(body + 4) as usize,
                    whisper::SAMPLE_RATE,
                    "{path} is not at 16 kHz"
                );
                channels = u16_at(body + 2) as usize;
            }
            b"data" => {
                assert!(channels > 0, "{path} has no format before its data");
                let data = &bytes[body..bytes.len().min(body + len)];
                return data
                    .chunks_exact(2 * channels)
                    .map(|frame| {
                        let sum: f32 = (0..channels)
                            .map(|c| i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]) as f32)
                            .sum();
                        sum / (channels as f32 * 32768.0)
                    })
                    .collect();
            }
            _ => {}
        }
        // Chunks are padded to an even length.
        at = body + len + (len & 1);
    }
    panic!("{path} has no data");
}
