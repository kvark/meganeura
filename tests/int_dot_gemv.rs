//! The Q8_1-activation, integer-dot GEMV against GGML Q4_0 and Meganeura Q8
//! weights.
//!
//! This is the one kernel choice in the crate that changes the numbers: the
//! activation is quantized to 8 bits on top of an already-quantized weight.
//! So it cannot be checked the way every other kernel is, against the f32
//! result — it is not computing that. It is checked against a CPU model of
//! the arithmetic it is *supposed* to do — `vec_dot_q4_0_q8_1` and
//! `vec_dot_q8_0_q8_1` — which pins the layout handling, the -8 bias and
//! the `s8` correction term exactly.
//!
//! A second test bounds the error against the f32 path, so that the
//! quantization is shown to be a small perturbation rather than a wrong
//! answer that happens to agree with a wrong reference.

use meganeura::compile::{CompileOptions, ShaderEntry};
use meganeura::train::{Mode, SessionConfig};
use meganeura::{Graph, Session};

const BLOCK: usize = 32;
const BLOCK_BYTES: usize = 18;
const Q8_BLOCK_BYTES: usize = 36;

/// Which weight encoding a case runs: GGML Q4_0 native storage, Meganeura
/// Q8 (GGML Q8_0 after its host repack), or a GGML K-quant superblock
/// format.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Format {
    Q40,
    Q8,
    Q4K,
    Q5K,
    Q6K,
    Q3K,
}

/// One GGML Q4_0 block: an f16 scale then sixteen nibble bytes, byte `j`
/// carrying element `j` low and element `j + 16` high.
fn q40_block(d: f32, nibbles: &[u8; BLOCK]) -> Vec<u8> {
    let mut out = Vec::with_capacity(BLOCK_BYTES);
    out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    for j in 0..16 {
        out.push((nibbles[j] & 0x0F) | (nibbles[j + 16] << 4));
    }
    out
}

/// A `[k, n]` weight in Meganeura Q8 layout — Meganeura Q8, i.e. GGML Q8_0
/// after its host repack — column-major in blocks the way packing lays it
/// out: all of column 0's blocks, then column 1's. One block is nine words:
/// the f16 scale in the low half of word zero, then the thirty-two int8
/// quants, four per word.
fn q8_weight(k: usize, n: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    let mut rng = crate::support::data::Pcg::new(seed);
    let mut rnd = || rng.next_u32();
    let mut packed = Vec::new();
    // Row-major [k, n] f32 reference, matching what the graph multiplies.
    let mut reference = vec![0.0f32; k * n];
    for col in 0..n {
        for blk in 0..k / BLOCK {
            let d = 0.01 + (rnd() % 13) as f32 * 0.003;
            let mut block = vec![0u8; Q8_BLOCK_BYTES];
            block[0..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            for (e, slot) in block[4..].iter_mut().enumerate() {
                // Pin both ends of the signed range in every block.
                let q: i32 = match e {
                    0 => -127,
                    1 => 127,
                    _ => (rnd() % 255) as i32 - 127,
                };
                *slot = q as i8 as u8;
                // The f16 round trip is what the GPU sees, so round here too.
                let d16 = half::f16::from_f32(d).to_f32();
                reference[(blk * BLOCK + e) * n + col] = d16 * q as f32;
            }
            packed.extend_from_slice(&block);
        }
    }
    (packed, reference)
}

/// A `[k, n]` packed weight in the requested encoding, column-major in
/// blocks the way packing lays it out: all of column 0's blocks, then
/// column 1's — per 256-element superblock for the K-quants.
fn weight(format: Format, k: usize, n: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    match format {
        Format::Q40 => q40_weight(k, n, seed),
        Format::Q8 => q8_weight(k, n, seed),
        Format::Q4K => kquant_weight(format, k, n, seed, 144, q4k_superblock),
        Format::Q5K => kquant_weight(format, k, n, seed, 176, q5k_superblock),
        Format::Q6K => kquant_weight(format, k, n, seed, 210, q6k_superblock),
        Format::Q3K => kquant_weight(format, k, n, seed, 110, q3k_superblock),
    }
}

/// One Q4_K superblock with a realistic spread: per-sub-block scales and
/// mins that actually differ, and quants across the whole nibble range.
fn q4k_superblock(seed: u32) -> Vec<u8> {
    let mut rng = crate::support::data::Pcg::new(seed);
    let mut rnd = || rng.next_u32();
    let mut b = vec![0u8; 144];
    b[0..2].copy_from_slice(&half::f16::from_f32(0.0035).to_bits().to_le_bytes());
    b[2..4].copy_from_slice(&half::f16::from_f32(0.0021).to_bits().to_le_bytes());
    let sc: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    let mn: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    for j in 0..4 {
        b[4 + j] = sc[j] & 63;
        b[8 + j] = mn[j] & 63;
    }
    for j in 4..8 {
        b[8 + j] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
        b[j] |= (sc[j] >> 4) << 6;
        b[4 + j] |= (mn[j] >> 4) << 6;
    }
    for i in 0..128 {
        b[16 + i] = (rnd() % 256) as u8;
    }
    b
}

/// One Q5_K superblock: a spread of scales and mins, plus full-range
/// nibbles and high bits.
fn q5k_superblock(seed: u32) -> Vec<u8> {
    let mut rng = crate::support::data::Pcg::new(seed);
    let mut rnd = || rng.next_u32();
    let mut b = vec![0u8; 176];
    b[0..2].copy_from_slice(&half::f16::from_f32(0.0031).to_bits().to_le_bytes());
    b[2..4].copy_from_slice(&half::f16::from_f32(0.0019).to_bits().to_le_bytes());
    let sc: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    let mn: Vec<u8> = (0..8).map(|_| (rnd() % 64) as u8).collect();
    for j in 0..4 {
        b[4 + j] = sc[j] & 63;
        b[8 + j] = mn[j] & 63;
    }
    for j in 4..8 {
        b[8 + j] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
        b[j] |= (sc[j] >> 4) << 6;
        b[4 + j] |= (mn[j] >> 4) << 6;
    }
    // qh at 16..48 then qs at 48..176.
    for byte in b[16..176].iter_mut() {
        *byte = (rnd() % 256) as u8;
    }
    b
}

/// One Q6_K superblock: full-range ql/qh, int8 scales straddling zero.
fn q6k_superblock(seed: u32) -> Vec<u8> {
    let mut rng = crate::support::data::Pcg::new(seed);
    let mut rnd = || rng.next_u32();
    let mut b = vec![0u8; 210];
    for byte in b[..192].iter_mut() {
        *byte = (rnd() % 256) as u8;
    }
    for byte in b[192..208].iter_mut() {
        *byte = ((rnd() % 80) as i32 - 40) as i8 as u8;
    }
    b[208..210].copy_from_slice(&half::f16::from_f32(0.0012).to_bits().to_le_bytes());
    b
}

/// One Q3_K superblock: full-range hmask, 2-bit quants and packed scales.
fn q3k_superblock(seed: u32) -> Vec<u8> {
    let mut rng = crate::support::data::Pcg::new(seed);
    let mut rnd = || rng.next_u32();
    let mut b = vec![0u8; 110];
    for byte in b[..108].iter_mut() {
        *byte = (rnd() % 256) as u8;
    }
    b[108..110].copy_from_slice(&half::f16::from_f32(0.0042).to_bits().to_le_bytes());
    b
}

/// A `[k, n]` K-quant weight, column-major in superblocks, plus its
/// row-major f32 dequantization.
fn kquant_weight(
    format: Format,
    k: usize,
    n: usize,
    seed: u32,
    bytes: usize,
    build: fn(u32) -> Vec<u8>,
) -> (Vec<u8>, Vec<f32>) {
    let sblocks = k / 256;
    let mut packed = Vec::new();
    let mut reference = vec![0.0f32; k * n];
    for col in 0..n {
        for sb in 0..sblocks {
            let sup = build(seed.wrapping_add((col * sblocks + sb) as u32));
            packed.extend_from_slice(&sup);
            for e in 0..256 {
                reference[(sb * 256 + e) * n + col] = element_weight(format, &sup, 0, e / 32, e);
            }
        }
    }
    assert_eq!(packed.len(), n * sblocks * bytes);
    (packed, reference)
}

/// A `[k, n]` GGML Q4_0 weight, column-major in blocks the way packing lays
/// it out: all of column 0's blocks, then column 1's.
fn q40_weight(k: usize, n: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    let mut rng = crate::support::data::Pcg::new(seed);
    let mut rnd = || rng.next_u32();
    let mut packed = Vec::new();
    // Row-major [k, n] f32 reference, matching what the graph multiplies.
    let mut reference = vec![0.0f32; k * n];
    for col in 0..n {
        for blk in 0..k / BLOCK {
            let d = 0.01 + (rnd() % 13) as f32 * 0.003;
            let mut nibbles = [0u8; BLOCK];
            for (e, slot) in nibbles.iter_mut().enumerate() {
                // Pin both ends of the nibble range in every block.
                *slot = match e {
                    0 => 0,
                    1 => 15,
                    _ => (rnd() % 16) as u8,
                };
            }
            packed.extend_from_slice(&q40_block(d, &nibbles));
            // The f16 round trip is what the GPU sees, so round here too.
            let d16 = half::f16::from_f32(d).to_f32();
            for (e, &q) in nibbles.iter().enumerate() {
                reference[(blk * BLOCK + e) * n + col] = d16 * (f32::from(q) - 8.0);
            }
        }
    }
    packed.resize(packed.len().next_multiple_of(4), 0);
    (packed, reference)
}

/// How far a backend may move a scaled activation before it rounds.
///
/// The kernel computes `a * (1 / (amax / 127))`. A backend is free to
/// reassociate that into `(a / amax) * 127`, and the two differ in the last
/// couple of bits — enough to land on opposite sides of a rounding boundary.
/// Metal in particular compiles with fast math under the pinned Blade. This
/// is generous next to an f32 ULP and still far tighter than one quant step.
const REASSOCIATION_SLACK: f32 = 1.0e-4;

/// Quantizations a backend may legitimately choose for one scaled value.
///
/// Both neighbours, not just one. Association is only half the story: at a
/// tie the two directions are equally correct and backends disagree about
/// which to take — WGSL rounds halves to even, Metal's own `round` takes
/// them away from zero — so a value sitting on a boundary has to admit the
/// rounding the reference did *not* choose. Taking only the upward
/// neighbour left a tie with an empty envelope, which is what failed on
/// Metal at `k=64`.
fn quant_choices(scaled: f32) -> [i32; 3] {
    let quant = |v: f32| (v.round_ties_even() as i32).clamp(-127, 127);
    [
        quant(scaled),
        quant(scaled - REASSOCIATION_SLACK),
        quant(scaled + REASSOCIATION_SLACK),
    ]
}

/// `vec_dot_q4_0_q8_1` / `vec_dot_q8_0_q8_1` on the host, as an envelope
/// rather than one number.
///
/// Returns the nominal result and the range the kernel is allowed to land in.
/// Quantization is a rounding decision, and an activation whose scaled value
/// sits within [`REASSOCIATION_SLACK`] of a half-integer may legitimately
/// round either way depending on how the backend associates the scaling.
/// Every element contributes additively, so summing each one's two possible
/// contributions gives an exact bound rather than a guessed tolerance: the
/// envelope stays tight wherever no element is near a boundary.
fn int_dot_reference(
    format: Format,
    a: &[f32],
    packed: &[u8],
    k: usize,
    n: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let blocks = k / BLOCK;
    let mut nominal = vec![0.0f32; n];
    let mut lo = vec![0.0f32; n];
    let mut hi = vec![0.0f32; n];
    for col in 0..n {
        let (mut acc, mut acc_lo, mut acc_hi) = (0.0f32, 0.0f32, 0.0f32);
        for blk in 0..blocks {
            let chunk = &a[blk * BLOCK..(blk + 1) * BLOCK];
            let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d8 = amax / 127.0;
            let inv = if amax > 0.0 { 1.0 / d8 } else { 0.0 };
            let scaled: Vec<f32> = chunk.iter().map(|v| v * inv).collect();
            let choices: Vec<[i32; 3]> = scaled.iter().map(|&v| quant_choices(v)).collect();
            let q8: Vec<i32> = choices.iter().map(|c| c[0]).collect();

            for e in 0..BLOCK {
                // Q4_0/Q8 have one block per activation block; K-quants
                // address a 256-element superblock per column, and the
                // element's position inside it is the sub-block's 32
                // elements plus the local offset.
                let (at, e_super) = match format {
                    Format::Q40 => ((col * blocks + blk) * BLOCK_BYTES, e),
                    Format::Q8 => ((col * blocks + blk) * Q8_BLOCK_BYTES, e),
                    Format::Q4K => ((col * (blocks / 8) + blk / 8) * 144, (blk % 8) * 32 + e),
                    Format::Q5K => ((col * (blocks / 8) + blk / 8) * 176, (blk % 8) * 32 + e),
                    Format::Q6K => ((col * (blocks / 8) + blk / 8) * 210, (blk % 8) * 32 + e),
                    Format::Q3K => ((col * (blocks / 8) + blk / 8) * 110, (blk % 8) * 32 + e),
                };
                let weight = d8 * element_weight(format, packed, at, e_super / 32, e_super);
                acc += weight * q8[e] as f32;
                let mut low = f32::INFINITY;
                let mut high = f32::NEG_INFINITY;
                for &q in &choices[e] {
                    let contribution = weight * q as f32;
                    low = low.min(contribution);
                    high = high.max(contribution);
                }
                acc_lo += low;
                acc_hi += high;
            }
        }
        nominal[col] = acc;
        lo[col] = acc_lo;
        hi[col] = acc_hi;
    }
    (nominal, lo, hi)
}

/// GGML's `get_scale_min_k4` over the twelve packed scale bytes of a Q4_K
/// or Q5_K superblock, as `(scale, min)` nibble pairs.
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (i32, i32) {
    if j < 4 {
        ((scales[j] & 63) as i32, (scales[j + 4] & 63) as i32)
    } else {
        let sc = ((scales[j + 4] & 0xF) as i32) | (((scales[j - 4] >> 6) as i32) << 4);
        let mn = ((scales[j + 4] >> 4) as i32) | (((scales[j] >> 6) as i32) << 4);
        (sc, mn)
    }
}

/// The dequantized weight for element `e` of the 32-element block `j` that
/// pairs with one Q8_1 activation block. Q4_0/Q8 blocks start at `at`;
/// K-quants address their superblock at `at` and index sub-block `j` inside
/// it. This mirrors GGML's dequantizers — the same reference the K-quant
/// decoders are pinned against — and keeps the f16 round trip the GPU sees.
fn element_weight(format: Format, packed: &[u8], at: usize, j: usize, e: usize) -> f32 {
    match format {
        Format::Q40 => {
            let scale = half::f16::from_le_bytes([packed[at], packed[at + 1]]).to_f32();
            let byte = packed[at + 2 + (e % 16)];
            let nib = if e < 16 { byte & 0x0F } else { byte >> 4 };
            scale * (i32::from(nib) - 8) as f32
        }
        Format::Q8 => {
            let scale = half::f16::from_le_bytes([packed[at], packed[at + 1]]).to_f32();
            scale * i32::from(packed[at + 4 + e] as i8) as f32
        }
        Format::Q4K => {
            let d = half::f16::from_le_bytes([packed[at], packed[at + 1]]).to_f32();
            let dmin = half::f16::from_le_bytes([packed[at + 2], packed[at + 3]]).to_f32();
            let scales = &packed[at + 4..at + 16];
            let (sc, mn) = get_scale_min_k4(j, scales);
            let byte = packed[at + 16 + (e / 64) * 32 + e % 32];
            let q = if (e % 64) < 32 { byte & 0xF } else { byte >> 4 };
            d * sc as f32 * q as f32 - dmin * mn as f32
        }
        Format::Q5K => {
            let d = half::f16::from_le_bytes([packed[at], packed[at + 1]]).to_f32();
            let dmin = half::f16::from_le_bytes([packed[at + 2], packed[at + 3]]).to_f32();
            let scales = &packed[at + 4..at + 16];
            let (sc, mn) = get_scale_min_k4(j, scales);
            let byte = packed[at + 48 + (e / 64) * 32 + e % 32];
            let nib = if (e % 64) < 32 { byte & 0xF } else { byte >> 4 };
            let hi = (packed[at + 16 + e % 32] >> (e / 32)) & 1;
            d * sc as f32 * (nib as i32 + 16 * hi as i32) as f32 - dmin * mn as f32
        }
        Format::Q6K => {
            let d = half::f16::from_le_bytes([packed[at + 208], packed[at + 209]]).to_f32();
            let half = e / 128;
            let within = e % 128;
            let jq = within / 32;
            let l = within % 32;
            let ql = packed[at + half * 64 + l + (jq & 1) * 32];
            let lo = if jq < 2 { ql & 0xF } else { ql >> 4 };
            let qh = packed[at + 128 + half * 32 + l];
            let hi = (qh >> (jq * 2)) & 3;
            let sc = packed[at + 192 + half * 8 + jq * 2 + l / 16] as i8 as i32;
            let q6 = (lo as i32) | ((hi as i32) << 4);
            d * sc as f32 * (q6 - 32) as f32
        }
        Format::Q3K => {
            let d = half::f16::from_le_bytes([packed[at + 108], packed[at + 109]]).to_f32();
            let h = e / 128;
            let jq = (e % 128) / 32;
            let l = e % 32;
            let q2 = (packed[at + 32 + h * 32 + l] >> (jq * 2)) & 3;
            let hbit = (packed[at + l] >> (e / 32)) & 1;
            let idx = e / 16;
            let b = idx % 4;
            let g = idx / 4;
            let src = if g.is_multiple_of(2) { b } else { 4 + b };
            let raw = packed[at + 96 + src];
            let nib = if g < 2 { raw & 0xF } else { raw >> 4 };
            let hi = (packed[at + 96 + 8 + b] >> (g * 2)) & 3;
            let sc = ((nib as i32) | ((hi as i32) << 4)) - 32;
            let quant = q2 as i32 - if hbit == 1 { 0 } else { 4 };
            d * sc as f32 * quant as f32
        }
    }
}

/// Is every output inside the envelope, allowing for float summation noise?
fn within_envelope(got: &[f32], lo: &[f32], hi: &[f32], noise: f32) -> Option<String> {
    assert!(
        got.iter().all(|v| v.is_finite()),
        "the kernel produced a non-finite value"
    );
    for (index, &value) in got.iter().enumerate() {
        if value < lo[index] - noise || value > hi[index] + noise {
            return Some(format!(
                "output {index} = {value} outside [{}, {}] (noise {noise})",
                lo[index], hi[index]
            ));
        }
    }
    None
}

fn run(
    format: Format,
    k: usize,
    n: usize,
    a: &[f32],
    packed: &[u8],
    quantized_activations: bool,
    addend: Option<&[f32]>,
) -> Vec<f32> {
    let mut g = Graph::new();
    let x = g.input("x", &[1, k]);
    let w = match format {
        Format::Q40 => g.parameter_q40("w", &[k, n]),
        Format::Q8 => g.parameter_q8("w", &[k, n]),
        Format::Q4K => g.parameter_q4k("w", &[k, n]),
        Format::Q5K => g.parameter_q5k("w", &[k, n]),
        Format::Q6K => g.parameter_q6k("w", &[k, n]),
        Format::Q3K => g.parameter_q3k("w", &[k, n]),
    };
    let y = g.matmul(x, w);
    let y = if addend.is_some() {
        let d = g.input("d", &[1, n]);
        g.add(y, d)
    } else {
        y
    };
    g.set_outputs(vec![y]);

    let (mut session, _): (Session, _) = meganeura::train::build(
        &g,
        SessionConfig {
            mode: Mode::Inference,
            options: CompileOptions {
                quantized_activations,
                ..CompileOptions::from_env()
            },
            ..crate::support::gpu::config()
        },
    );
    let dispatch = session
        .plan()
        .dispatches
        .iter()
        .find(|d| {
            matches!(
                d.shader,
                ShaderEntry::MatMulGemv | ShaderEntry::MatMulGemvAdd
            )
        })
        .expect("the test graph should compile to one GEMV");
    assert_eq!(
        dispatch.shader,
        if addend.is_some() {
            ShaderEntry::MatMulGemvAdd
        } else {
            ShaderEntry::MatMulGemv
        }
    );
    assert_eq!(dispatch.gemv_int_dot(), quantized_activations);
    session.set_input("x", a);
    if let Some(d) = addend {
        session.set_input("d", d);
    }
    session.set_parameter_packed("w", packed);
    session.step();
    session.wait();
    session.read_output(n)
}

/// Largest absolute difference between two outputs.
///
/// `f32::max` returns the non-NaN operand, so folding differences with it
/// reports an all-NaN output as agreeing perfectly. Check finiteness first
/// rather than letting a kernel that produced nothing pass as exact.
fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().all(|v| v.is_finite()),
        "the kernel produced a non-finite value"
    );
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn activation(k: usize) -> Vec<f32> {
    (0..k)
        .map(|i| ((i * 37 % 61) as f32 - 30.0) * 0.021)
        .collect()
}

/// The kernel must reproduce the integer arithmetic it claims to do.
///
/// Shapes cover an even and an odd block count, because an 18-byte Q4_0
/// block is not a whole word: the nibble reads are word-aligned for odd
/// blocks and straddle two words for even ones, and only an odd block count
/// pads the buffer at all. Meganeura's Q8 block is nine whole words, so its
/// reads are always aligned — the pairing under test is which int8s feed
/// which dot product. The K-quants span 256-element superblocks whose
/// 210- and 110-byte forms are never whole words either, so their shapes
/// cover whole and odd superblock counts per column.
#[test]
fn int_dot_gemv_matches_the_q4_0_q8_1_reference() {
    for format in [
        Format::Q40,
        Format::Q8,
        Format::Q4K,
        Format::Q5K,
        Format::Q6K,
        Format::Q3K,
    ] {
        let shapes: &[(usize, usize)] = match format {
            Format::Q40 | Format::Q8 => &[(64usize, 8usize), (96, 4), (8224, 4)],
            // The envelope only opens where an element sits on a rounding
            // boundary, and each such element contributes up to a full quant
            // step of its weight. At 8192 elements a Q4_K/Q5_K/Q6_K column
            // accumulates enough boundary hits for the envelope to exceed
            // the tightness check below, so the K-quants pin whole and odd
            // superblock counts at a size where the envelope stays tight.
            _ => &[(256usize, 8usize), (512, 4), (768, 4)],
        };
        for (k, n) in shapes {
            let (k, n) = (*k, *n);
            let (packed, _) = weight(format, k, n, (k * n) as u32);
            let a = activation(k);
            let (mut want, mut lo, mut hi) = int_dot_reference(format, &a, &packed, k, n);
            // One representative also exercises the optimizer's fused residual
            // route; keeping it in this table gives the same arithmetic oracle
            // without another near-duplicate test.
            let addend = (format == Format::Q40 && k == 96).then(|| {
                (0..n)
                    .map(|i| (i as f32 - n as f32 * 0.5) * 0.07)
                    .collect::<Vec<_>>()
            });
            if let Some(d) = &addend {
                for ((want, lo), (hi, d)) in want.iter_mut().zip(&mut lo).zip(hi.iter_mut().zip(d))
                {
                    *want += d;
                    *lo += d;
                    *hi += d;
                }
            }
            let got = run(format, k, n, &a, &packed, true, addend.as_deref());

            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(scale > 0.05, "k={k} n={n}: reference is ~zero, {scale}");
            // Inside the envelope the quantizer permits, plus summation noise:
            // both sides accumulate the same integer products, so the only other
            // difference is the order of the f32 block sum.
            if let Some(why) = within_envelope(&got, &lo, &hi, scale * 2.0e-5) {
                panic!("{format:?} k={k} n={n}: {why}");
            }

            // The envelope must not be so wide that it stops meaning anything.
            // It only opens where an element sits on a rounding boundary, and
            // one quant step is small next to the result.
            let widest = lo
                .iter()
                .zip(&hi)
                .map(|(a, b)| b - a)
                .fold(0.0f32, f32::max);
            assert!(
                widest <= scale * 0.05,
                "{format:?} k={k} n={n}: the rounding envelope is {widest} against \
                 scale {scale}, which is too loose to catch a wrong kernel"
            );
        }
    }
}

/// Quantizing the activation must be a small perturbation of the f32 path,
/// not a different answer that merely matches a matching reference.
#[test]
fn int_dot_gemv_stays_close_to_the_full_precision_path() {
    for format in [
        Format::Q40,
        Format::Q8,
        Format::Q4K,
        Format::Q5K,
        Format::Q6K,
        Format::Q3K,
    ] {
        for (k, n) in if format == Format::Q6K {
            vec![(256usize, 4usize)]
        } else {
            vec![(512usize, 16usize)]
        } {
            let (packed, dequant) = weight(format, k, n, 9);
            let a = activation(k);

            let exact: Vec<f32> = (0..n)
                .map(|col| (0..k).map(|i| a[i] * dequant[i * n + col]).sum())
                .collect();
            let scale = exact.iter().fold(0.0f32, |m, v| m.max(v.abs()));

            let full = run(format, k, n, &a, &packed, false, None);
            let quantized = run(format, k, n, &a, &packed, true, None);

            let err = |v: &[f32]| max_abs_diff(v, &exact);
            let full_err = err(&full);
            let quantized_err = err(&quantized);
            eprintln!(
                "{format:?} k={k} n={n} scale={scale:.4} f32-path err={full_err:.6} \
             int-dot err={quantized_err:.6}"
            );

            // The f32 path decodes the same weights, so it should be exact bar
            // summation order.
            assert!(
                full_err <= scale * 1.0e-5,
                "{format:?}: the f32 path drifted from the weights: {full_err}"
            );
            // 8-bit activations over a 32-element block: half a step is 1/254 of
            // the block's peak, and errors across blocks partly cancel. Two
            // percent of full scale covers Q4_0, Q8 and the K-quants whose
            // sub-block scales stay modest. Q6_K quantizes its own sub-block
            // scales to signed int8 reaching ±39 while d stays tiny, so half an
            // activation step against one sub-block can be a large absolute
            // error; a dropped correction term there is still an order of
            // magnitude worse than the bound below.
            let tolerance = match format {
                Format::Q6K => 2.0e-1,
                _ => 2.0e-2,
            };
            assert!(
                quantized_err <= scale * tolerance,
                "{format:?}: int-dot drifted too far: {quantized_err} against scale {scale}"
            );
        }
    }
}

#[test]
fn q6k_sub_block_correction_matches_the_reference() {
    let (k, n) = (256usize, 16usize);
    let a = activation(k);
    // Column `keep` zeroes every scale of its superblock but sub-block
    // `keep`'s, which carries q6 = 17. The exact product is -15 times that
    // sub-block's activation sum, so a misread region shows up immediately.
    let mut packed = Vec::new();
    for keep in 0..n {
        let half = keep / 8;
        let j = (keep % 8) / 2;
        let lbase = (keep % 2) * 16;
        let mut sup = vec![0u8; 210];
        let ql_byte = if j < 2 { 0x01 } else { 0x10 };
        let qlbase = half * 64 + (j & 1) * 32;
        for i in 0..16 {
            sup[qlbase + lbase + i] = ql_byte;
            sup[128 + half * 32 + lbase + i] = 1 << (j * 2);
        }
        sup[192 + keep] = 1;
        sup[208..210].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
        packed.extend_from_slice(&sup);
    }
    let (want, lo, hi) = int_dot_reference(Format::Q6K, &a, &packed, k, n);
    let got = run(Format::Q6K, k, n, &a, &packed, true, None);
    // The envelope is exact: only this sub-block's elements carry
    // weight, and the quantization choices bound the rest. The noise
    // slack covers backend reassociation of the scale, as elsewhere.
    for keep in 0..n {
        let column = keep..keep + 1;
        if let Some(why) = within_envelope(
            &got[column.clone()],
            &lo[column.clone()],
            &hi[column],
            want[keep].abs() * 2.0e-5,
        ) {
            panic!("keep={keep}: {why} (nominal {})", want[keep]);
        }
    }
}

#[test]
fn q3k_sub_block_correction_matches_the_reference() {
    let (k, n) = (256usize, 4usize);
    let a = activation(k);
    // Every sub-block live with a distinct scale: sc[i] = i + 1, encoded as
    // nib | hi<<4 = i + 33. Every element's two-bit quant reads 3 with the
    // hmask bit set, so element e carries weight 3 * (e/16 + 1) * d. The
    // kernel must reproduce the same scale attribution for all sixteen.
    let mut sup = vec![0u8; 110];
    for i in 0..16usize {
        let value = (i + 33) as u32;
        let nib = (value & 0xF) as u8;
        let hi = (value >> 4) as u8;
        let src = if (i / 4) % 2 == 0 { i % 4 } else { 4 + (i % 4) };
        let nib_pos = 96 + src;
        if i / 4 < 2 {
            sup[nib_pos] = (sup[nib_pos] & 0xF0) | nib;
        } else {
            sup[nib_pos] = (sup[nib_pos] & 0x0F) | (nib << 4);
        }
        sup[96 + 8 + (i % 4)] |= hi << ((i / 4) * 2);
        let qsbase = 32 + (i / 8) * 32;
        let lbase = (i % 2) * 16;
        for e in 0..16usize {
            // The qs and hmask bytes are shared across groups, so every
            // sub-block ORs its own bits in.
            sup[qsbase + lbase + e] |= 0x3u8 << (((i % 8) / 2) * 2);
            sup[lbase + e] |= (1 << (i / 2)) as u8;
        }
    }
    sup[108..110].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    let mut packed = Vec::new();
    for _ in 0..n {
        packed.extend_from_slice(&sup);
    }
    let (want, lo, hi) = int_dot_reference(Format::Q3K, &a, &packed, k, n);
    let got = run(Format::Q3K, k, n, &a, &packed, true, None);
    eprintln!("q3k all-live: got[0]={:.6} want[0]={:.6}", got[0], want[0]);
    for e in [0usize, 1, 16, 17, 32, 128, 144, 240] {
        eprintln!(
            "  e={e}: host={:.6}",
            element_weight(Format::Q3K, &sup, 0, e / 32, e)
        );
    }
    if let Some(why) = within_envelope(&got, &lo, &hi, want[0].abs() * 2.0e-5) {
        panic!("{why} (nominal {})", want[0]);
    }
}

// The GGML reference comes from the loader itself, which lives behind the
// `gguf` feature; CI runs the suite with --all-features.
#[cfg(feature = "gguf")]
#[test]
fn host_dequant_matches_ggml() {
    use meganeura::load::gguf::{GgmlType, GgufTensor};

    type SuperblockBuild = fn(u32) -> Vec<u8>;
    let cases: [(Format, GgmlType, SuperblockBuild); 4] = [
        (Format::Q4K, GgmlType::Q4K, q4k_superblock),
        (Format::Q5K, GgmlType::Q5K, q5k_superblock),
        (Format::Q6K, GgmlType::Q6K, q6k_superblock),
        (Format::Q3K, GgmlType::Q3K, q3k_superblock),
    ];
    for (format, ty, build) in cases {
        let sup = build(77);
        let reference = GgufTensor::new(vec![256, 1], ty, sup.clone())
            .to_f32()
            .unwrap();
        for e in [
            0usize, 1, 15, 16, 31, 32, 63, 64, 127, 128, 129, 191, 192, 223, 224, 255,
        ] {
            let mine = element_weight(format, &sup, 0, e / 32, e);
            let ggml = reference[e];
            assert!(
                (mine - ggml).abs() <= 1.0e-9,
                "{format:?}: element {e}: host {mine} vs ggml {ggml}"
            );
        }
    }
}

/// Inactive column/K tails must reach both sharing barriers. All-one inputs
/// keep the RMS reduction exact across widths, so grouping must preserve every
/// output bit, including the fused residual and zero-activation cases.
#[test]
fn grouped_q8_sharing_preserves_tails_norm_and_residual() {
    for (k, n, norm, zero) in [
        (96, 12, false, false),
        (1056, 36, true, false),
        (8224, 4, false, false),
        (96, 4, true, true),
    ] {
        let (packed, _) = q8_weight(k, n, 137);
        let x = if norm {
            vec![if zero { 0.0 } else { 1.0 }; k]
        } else {
            activation(k)
        };
        let norm_weight = activation(k);
        let residual: Vec<_> = (0..n).map(|i| i as f32 / 16.0).collect();
        let mut graph = Graph::new();
        let input = graph.input("x", &[1, k]);
        let input = if norm {
            let weight = graph.parameter("norm", &[k]);
            graph.rms_norm(input, weight, 1e-6)
        } else {
            input
        };
        let weight = graph.parameter_q8("w", &[k, n]);
        let product = graph.matmul(input, weight);
        let output = if norm {
            product
        } else {
            let addend = graph.input("d", &[1, n]);
            graph.add(product, addend)
        };
        graph.set_outputs(vec![output]);
        // Each width's widest grouping fills a 256-thread workgroup.
        for (threads, groups) in [(32, 8), (128, 2)] {
            let mut baseline: Option<Vec<f32>> = None;
            for column_groups in [1, groups] {
                let shape = meganeura::GemvShape {
                    threads,
                    column_groups,
                    bt_rows: 1,
                    reduction: meganeura::GemvReduction::Tree,
                };
                let mut config = crate::support::gpu::inference_config();
                config.options.gemv_shape = Some(shape);
                config.options.quantized_activations = true;
                let mut session = meganeura::build(&graph, config).0;
                let dispatch = session
                    .plan()
                    .dispatches
                    .iter()
                    .find(|d| d.gemv_int_dot())
                    .unwrap();
                assert_eq!(
                    dispatch.kernel,
                    meganeura::compile::Kernel::Gemv {
                        shape,
                        integer_dot: true
                    }
                );
                assert_eq!(dispatch.gemv_rmsnorm.is_some(), norm);
                session.set_input("x", &x);
                if !norm {
                    session.set_input("d", &residual);
                }
                if norm {
                    session.set_parameter("norm", &norm_weight);
                }
                session.set_parameter_packed("w", &packed);
                session.step();
                session.wait();
                let output = session.read_output(n);
                assert!(output.iter().all(|x| x.is_finite()));
                if let Some(want) = &baseline {
                    assert_eq!(
                        output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "k={k}, n={n}, norm={norm}, zero={zero}, shape={shape:?}"
                    );
                } else {
                    baseline = Some(output);
                }
            }
        }
    }
}

#[test]
fn swiglu_fused_int_dot_gemv_matches_unfused_and_composes_with_rmsnorm() {
    let format = Format::Q40;
    {
        for &(k, half_n, with_norm) in &[(64usize, 16usize, false), (576, 64, true)] {
            let wide = half_n * 2;
            let (packed, _) = weight(format, k, wide, 503 + half_n as u32);
            let x = activation(k);
            let norm_w: Vec<f32> = (0..k).map(|i| 0.5 + (i % 11) as f32 * 0.1).collect();

            let mut g = Graph::new();
            let input = g.input("x", &[1, k]);
            let act = if with_norm {
                let nw = g.parameter("norm", &[k]);
                g.rms_norm(input, nw, 1e-6)
            } else {
                input
            };
            let w = match format {
                Format::Q40 => g.parameter_q40("w", &[k, wide]),
                Format::Q8 => g.parameter_q8("w", &[k, wide]),
                _ => unreachable!(),
            };
            let mm = g.matmul(act, w);
            let out = g.swiglu_concat(mm);
            g.set_outputs(vec![out]);

            let mut g_ref = Graph::new();
            let r_in = g_ref.input("x", &[1, k]);
            let r_act = if with_norm {
                let nw = g_ref.parameter("norm", &[k]);
                g_ref.rms_norm(r_in, nw, 1e-6)
            } else {
                r_in
            };
            let r_w = match format {
                Format::Q40 => g_ref.parameter_q40("w", &[k, wide]),
                Format::Q8 => g_ref.parameter_q8("w", &[k, wide]),
                _ => unreachable!(),
            };
            let r_mm = g_ref.matmul(r_act, r_w);
            let r_out = g_ref.swiglu_concat(r_mm);
            // Exposing `r_mm` keeps `SwiGLUConcat` separate while preserving
            // the identical RmsNorm prologue reduction order for the same shape.
            g_ref.set_outputs(vec![r_out, r_mm]);

            let mut shapes = vec![
                meganeura::GemvShape {
                    threads: 32,
                    reduction: meganeura::GemvReduction::Tree,
                    bt_rows: 1,
                    column_groups: 1,
                },
                meganeura::GemvShape {
                    threads: 256,
                    reduction: meganeura::GemvReduction::Tree,
                    bt_rows: 1,
                    column_groups: 1,
                },
            ];
            if meganeura::init_gpu_context()
                .unwrap()
                .capabilities()
                .subgroup_size
                > 0
            {
                // 64 threads exercises wave_count > 1 across both sequential
                // reductions over the single shared `reduce_buf`.
                shapes.push(meganeura::GemvShape {
                    threads: 64,
                    reduction: meganeura::GemvReduction::Subgroup,
                    bt_rows: 1,
                    column_groups: 1,
                });
            }

            for shape in shapes {
                let mut ref_cfg = crate::support::gpu::inference_config();
                ref_cfg.options.quantized_activations = true;
                ref_cfg.options.gemv_shape = Some(shape);
                let (mut ref_session, _) = meganeura::build(&g_ref, ref_cfg);
                assert!(
                    ref_session
                        .plan()
                        .dispatches
                        .iter()
                        .any(|d| d.shader == ShaderEntry::SwiGLUConcat),
                    "reference session should keep SwiGLUConcat separate"
                );
                ref_session.set_input("x", &x);
                if with_norm {
                    ref_session.set_parameter("norm", &norm_w);
                }
                ref_session.set_parameter_packed("w", &packed);
                ref_session.step();
                ref_session.wait();
                let unfused = ref_session.read_output(half_n);

                let mut cfg = crate::support::gpu::inference_config();
                cfg.options.quantized_activations = true;
                cfg.options.gemv_shape = Some(shape);
                let (mut session, _) = meganeura::build(&g, cfg);
                assert!(
                    !session
                        .plan()
                        .dispatches
                        .iter()
                        .any(|d| d.shader == ShaderEntry::SwiGLUConcat),
                    "{format:?} norm={with_norm}: SwiGLUConcat should be folded into GEMV"
                );
                let gemv = session
                    .plan()
                    .dispatches
                    .iter()
                    .find(|d| d.shader == ShaderEntry::MatMulGemv)
                    .expect("fused MatMulGemv");
                assert!(gemv.gemv_swiglu);
                assert_eq!(gemv.gemv_rmsnorm.is_some(), with_norm);
                assert_eq!(gemv.workgroups, [half_n as u32 / 4, 1, 1]);

                session.set_input("x", &x);
                if with_norm {
                    session.set_parameter("norm", &norm_w);
                }
                session.set_parameter_packed("w", &packed);
                session.step();
                session.wait();
                let fused = session.read_output(half_n);
                assert!(fused.iter().all(|v| v.is_finite()));
                let scale = unfused.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
                let max_diff = fused
                    .iter()
                    .zip(&unfused)
                    .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    max_diff <= scale * 1e-5,
                    "{format:?} k={k} half_n={half_n} norm={with_norm} shape={shape:?}: max_diff={max_diff} (scale={scale})"
                );
            }
        }
    }
}

#[test]
fn swiglu_fused_gemv_tunes_cleanly() {
    let (k, half_n) = (128usize, 32usize);
    let mut g = Graph::new();
    let x = g.input("x", &[1, k]);
    let w = g.parameter_q40("w", &[k, half_n * 2]);
    let mm = g.matmul(x, w);
    let out = g.swiglu_concat(mm);
    g.set_outputs(vec![out]);

    let mut cfg = crate::support::gpu::inference_config();
    cfg.options.quantized_activations = true;
    let (mut session, _) = meganeura::build(&g, cfg);
    let report = session
        .tune_with(meganeura::TuneOptions::default())
        .expect("fused SwiGLU GEMV tuning should succeed");
    assert!(
        report.eligible_classes > 0,
        "fused SwiGLU GEMV should enter tuning"
    );
    let gemv = session
        .plan()
        .dispatches
        .iter()
        .find(|d| d.shader == ShaderEntry::MatMulGemv)
        .expect("fused MatMulGemv");
    assert!(gemv.gemv_swiglu);
    assert_eq!(gemv.workgroups, [half_n as u32 / 4, 1, 1]);
}

#[test]
fn swiglu_fusion_skips_externally_visible_intermediate() {
    let (k, half_n) = (64usize, 16usize);
    let mut g = Graph::new();
    let x = g.input("x", &[1, k]);
    let w = g.parameter_q40("w", &[k, half_n * 2]);
    let mm = g.matmul(x, w);
    let out = g.swiglu_concat(mm);
    g.set_outputs(vec![mm, out]);

    let mut cfg = crate::support::gpu::inference_config();
    cfg.options.quantized_activations = true;
    let (session, _) = meganeura::build(&g, cfg);
    assert!(
        session
            .plan()
            .dispatches
            .iter()
            .any(|d| d.shader == ShaderEntry::SwiGLUConcat),
        "must not drop SwiGLUConcat when concat intermediate is a graph output"
    );

    // Q8 stays unfused so grouped Q8 (`column_groups > 1`) remains available to tuning.
    let mut g_q8 = Graph::new();
    let x8 = g_q8.input("x", &[1, k]);
    let w8 = g_q8.parameter_q8("w", &[k, half_n * 2]);
    let mm8 = g_q8.matmul(x8, w8);
    let out8 = g_q8.swiglu_concat(mm8);
    g_q8.set_outputs(vec![out8]);
    let mut cfg8 = crate::support::gpu::inference_config();
    cfg8.options.quantized_activations = true;
    let (session8, _) = meganeura::build(&g_q8, cfg8);
    assert!(
        session8
            .plan()
            .dispatches
            .iter()
            .any(|d| d.shader == ShaderEntry::SwiGLUConcat),
        "Q8 SwiGLUConcat must stay separate to preserve grouped Q8 GEMV tuning"
    );
}

#[test]
fn small_batch_int_dot_matches_model_and_bounds_f32_error() {
    for format in [Format::Q40, Format::Q8] {
        for &(m, k, n, with_addend, zero_row) in &[
            (2usize, 64usize, 5usize, false, false),
            (3, 96, 33, true, true),
            (4, 576, 64, false, false),
            (7, 256, 37, true, false),
            (8, 288, 65, false, true),
        ] {
            let (packed, _) = weight(format, k, n, 409 + m as u32);
            let mut rng = crate::support::data::Pcg::new(71 + m as u32 * 13);
            let mut a: Vec<f32> = (0..m * k)
                .map(|_| ((rng.next_u32() % 2001) as f32 - 1000.0) * 0.002)
                .collect();
            if zero_row {
                for v in &mut a[k..2 * k] {
                    *v = 0.0;
                }
            }
            let addend: Option<Vec<f32>> = with_addend.then(|| {
                (0..m * n)
                    .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
                    .collect()
            });

            let run_batch = |quantized_activations: bool| -> Vec<f32> {
                let mut g = Graph::new();
                let x = g.input("x", &[m, k]);
                let w = match format {
                    Format::Q40 => g.parameter_q40("w", &[k, n]),
                    Format::Q8 => g.parameter_q8("w", &[k, n]),
                    _ => unreachable!(),
                };
                let y = g.matmul(x, w);
                let y = if addend.is_some() {
                    let d = g.input("d", &[m, n]);
                    g.add(y, d)
                } else {
                    y
                };
                g.set_outputs(vec![y]);
                let (mut session, _): (Session, _) = meganeura::train::build(
                    &g,
                    SessionConfig {
                        mode: Mode::Inference,
                        options: CompileOptions {
                            quantized_activations,
                            ..CompileOptions::from_env()
                        },
                        ..crate::support::gpu::config()
                    },
                );
                let expected_shader = if with_addend {
                    ShaderEntry::FusedMatMulAdd
                } else {
                    ShaderEntry::MatMul
                };
                let dispatch = session
                    .plan()
                    .dispatches
                    .iter()
                    .find(|d| d.shader == expected_shader)
                    .unwrap_or_else(|| {
                        panic!("expected {expected_shader:?} for with_addend={with_addend}")
                    });
                assert_eq!(
                    dispatch.is_small_batch_int_dot(),
                    quantized_activations,
                    "{format:?} m={m} k={k} n={n}: unexpected kernel {:?}",
                    dispatch.kernel
                );
                session.set_input("x", &a);
                if let Some(ref d) = addend {
                    session.set_input("d", d);
                }
                session.set_parameter_packed("w", &packed);
                session.step();
                session.wait();
                session.read_output(m * n)
            };

            let got = run_batch(true);
            let f32_out = run_batch(false);
            let mut scale = 0.0f32;
            let mut max_vs_f32 = 0.0f32;
            for r in 0..m {
                let row_a = &a[r * k..(r + 1) * k];
                let (_, mut lo, mut hi) = int_dot_reference(format, row_a, &packed, k, n);
                if let Some(ref d) = addend {
                    for c in 0..n {
                        lo[c] += d[r * n + c];
                        hi[c] += d[r * n + c];
                    }
                }
                let got_row = &got[r * n..(r + 1) * n];
                let noise = 1e-4 * (k as f32).sqrt();
                if let Some(msg) = within_envelope(got_row, &lo, &hi, noise) {
                    panic!("{format:?} m={m} k={k} n={n} row={r}: {msg}");
                }
                for c in 0..n {
                    let fv = f32_out[r * n + c];
                    scale = scale.max(fv.abs());
                    max_vs_f32 = max_vs_f32.max((got_row[c] - fv).abs());
                }
            }
            assert!(
                max_vs_f32 <= scale.max(1e-3) * 0.03,
                "{format:?} m={m} k={k} n={n}: drifted too far from f32 path ({max_vs_f32} vs scale {scale})"
            );
        }
    }
}

#[test]
fn small_batch_int_dot_keeps_unary_epilogue_separate() {
    let (m, k, n) = (4usize, 128usize, 37usize);
    let (packed, _) = weight(Format::Q40, k, n, 911);
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
        .collect();
    let mut g = Graph::new();
    let x = g.input("x", &[m, k]);
    let w = g.parameter_q40("w", &[k, n]);
    let y = g.matmul(x, w);
    let y = g.relu(y);
    g.set_outputs(vec![y]);

    let mut config = crate::support::gpu::inference_config();
    config.options.quantized_activations = true;
    let (mut session, _) = meganeura::build(&g, config);
    let mm = session
        .plan()
        .dispatches
        .iter()
        .find(|d| d.shader == ShaderEntry::MatMul)
        .expect("MatMul dispatch");
    assert!(mm.is_small_batch_int_dot());
    assert!(mm.matmul_epilogue.is_none());

    session.set_input("x", &a);
    session.set_parameter_packed("w", &packed);
    session.step();
    session.wait();
    let got = session.read_output(m * n);
    for r in 0..m {
        let (_, lo, hi) = int_dot_reference(Format::Q40, &a[r * k..(r + 1) * k], &packed, k, n);
        let lo_relu: Vec<f32> = lo.into_iter().map(|v| v.max(0.0)).collect();
        let hi_relu: Vec<f32> = hi.into_iter().map(|v| v.max(0.0)).collect();
        let noise = 1e-4 * (k as f32).sqrt();
        if let Some(msg) = within_envelope(&got[r * n..(r + 1) * n], &lo_relu, &hi_relu, noise) {
            panic!("relu epilogue row={r}: {msg}");
        }
    }
}

/// `embedding_q8` reads token columns of the same `[k, n]` Q8 layout a
/// matmul does, exactly: every block holds both ends of the signed range,
/// and an id past the table reads its last token.
#[test]
fn q8_embedding_gathers_exact_columns() {
    let (hidden, vocab) = (96, 37);
    let (packed, reference) = q8_weight(hidden, vocab, 59);
    let ids = [0u32, 36, 5, 5, 200, 17];
    let mut g = Graph::new();
    let idx = g.input_u32("idx", &[ids.len()]);
    let table = g.parameter_q8("table", &[hidden, vocab]);
    let rows = g.embedding_q8(idx, table);
    g.set_outputs(vec![rows]);
    let mut session = meganeura::build(&g, crate::support::gpu::inference_config()).0;
    session.set_input_u32("idx", &ids);
    session.set_parameter_packed("table", &packed);
    session.step();
    session.wait();
    let got = session.read_output(ids.len() * hidden);
    for (row, &id) in ids.iter().enumerate() {
        let token = (id as usize).min(vocab - 1);
        for h in 0..hidden {
            assert_eq!(
                got[row * hidden + h].to_bits(),
                reference[h * vocab + token].to_bits(),
                "id {id}, element {h}"
            );
        }
    }
}

/// Weight storage of a greedy head under test.
#[derive(Clone, Copy, Debug, PartialEq)]
enum HeadWeight {
    F32,
    F16,
    Packed(Format),
}

/// One greedy head: `x[1, k]`, optionally through an RmsNorm, times a
/// `[k, n]` weight (`[n, k]` when transposed), optionally plus a `[1, n]`
/// bias, into an argmax over the `n` columns.
#[derive(Clone, Copy, Debug)]
struct ArgmaxHead {
    k: usize,
    n: usize,
    weight: HeadWeight,
    transposed: bool,
    norm: bool,
    bias: bool,
    int_dot: bool,
    shape: Option<meganeura::GemvShape>,
}

impl ArgmaxHead {
    fn dense(k: usize, n: usize, weight: HeadWeight, transposed: bool) -> Self {
        Self {
            k,
            n,
            weight,
            transposed,
            norm: false,
            bias: false,
            int_dot: false,
            shape: None,
        }
    }

    fn int_dot(k: usize, n: usize, format: Format) -> Self {
        Self {
            int_dot: true,
            ..Self::dense(k, n, HeadWeight::Packed(format), false)
        }
    }

    fn norm(self) -> Self {
        Self { norm: true, ..self }
    }

    fn bias(self) -> Self {
        Self { bias: true, ..self }
    }

    /// Forward shape: `threads` lanes for each of `column_groups` vec4
    /// column groups.
    fn forward(self, threads: u32, column_groups: u32) -> Self {
        Self {
            shape: Some(meganeura::GemvShape {
                threads,
                column_groups,
                bt_rows: 1,
                reduction: meganeura::GemvReduction::Tree,
            }),
            ..self
        }
    }

    /// Transposed shape: `bt_rows` weight rows per 32-lane workgroup.
    fn rows(self, bt_rows: u32) -> Self {
        Self {
            shape: Some(meganeura::GemvShape {
                threads: 32,
                column_groups: 1,
                bt_rows,
                reduction: meganeura::GemvReduction::Tree,
            }),
            ..self
        }
    }

    /// The head's session. Exposing the logits as an output keeps the
    /// two-pass argmax, which is the reference; the token is the last output.
    fn session(&self, expose_logits: bool) -> Session {
        let (k, n) = (self.k, self.n);
        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let act = if self.norm {
            let nw = g.parameter("norm", &[k]);
            g.rms_norm(x, nw, 1e-6)
        } else {
            x
        };
        let dims = if self.transposed { [n, k] } else { [k, n] };
        let w = match self.weight {
            HeadWeight::F32 => g.parameter("w", &dims),
            HeadWeight::F16 => g.parameter_f16("w", &dims),
            HeadWeight::Packed(Format::Q40) => g.parameter_q40("w", &dims),
            HeadWeight::Packed(Format::Q8) => g.parameter_q8("w", &dims),
            HeadWeight::Packed(Format::Q4K) => g.parameter_q4k("w", &dims),
            HeadWeight::Packed(Format::Q5K) => g.parameter_q5k("w", &dims),
            HeadWeight::Packed(Format::Q6K) => g.parameter_q6k("w", &dims),
            HeadWeight::Packed(Format::Q3K) => g.parameter_q3k("w", &dims),
        };
        let product = if self.transposed {
            g.matmul_bt(act, w)
        } else {
            g.matmul(act, w)
        };
        let logits = if self.bias {
            let b = g.parameter("bias", &[1, n]);
            g.add(product, b)
        } else {
            product
        };
        let tok = g.argmax_inner(logits);
        g.set_outputs(if expose_logits {
            vec![logits, tok]
        } else {
            vec![tok]
        });
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.quantized_activations = self.int_dot;
        cfg.options.gemv_shape = self.shape;
        meganeura::build(&g, cfg).0
    }

    /// Output columns one workgroup's tile covers at `shape`.
    fn tile_columns(&self, shape: meganeura::GemvShape) -> usize {
        if self.transposed {
            shape.bt_rows as usize
        } else {
            4 * shape.column_groups as usize
        }
    }
}

/// Parameter values of an [`ArgmaxHead`]. `columns` is the weight the kernel
/// multiplies by, dequantized, as `[n][k]`: one row per output column.
struct HeadData {
    dense: Option<Vec<f32>>,
    packed: Option<Vec<u8>>,
    norm: Vec<f32>,
    bias: Vec<f32>,
    columns: Vec<Vec<f32>>,
}

impl HeadData {
    fn random(head: &ArgmaxHead, seed: u32) -> Self {
        let (k, n) = (head.k, head.n);
        let norm = (0..k).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let mut rng = crate::support::data::Pcg::new(seed ^ 0x5bd1);
        let bias = (0..n)
            .map(|_| ((rng.next_u32() % 201) as f32 - 100.0) * 1e-3)
            .collect();
        let (dense, packed, columns) = match head.weight {
            HeadWeight::Packed(format) => {
                let (packed, reference) = weight(format, k, n, seed);
                let columns = (0..n)
                    .map(|c| (0..k).map(|i| reference[i * n + c]).collect())
                    .collect();
                (None, Some(packed), columns)
            }
            dense => {
                let mut rng = crate::support::data::Pcg::new(seed);
                let columns: Vec<Vec<f32>> = (0..n)
                    .map(|_| {
                        (0..k)
                            .map(|_| ((rng.next_u32() % 2001) as f32 - 1000.0) * 0.01)
                            .collect()
                    })
                    .collect();
                let mut data = vec![0.0f32; k * n];
                for (c, column) in columns.iter().enumerate() {
                    for (i, &v) in column.iter().enumerate() {
                        data[if head.transposed {
                            c * k + i
                        } else {
                            i * n + c
                        }] = v;
                    }
                }
                if dense == HeadWeight::F16 {
                    let bytes = data
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect();
                    (None, Some(bytes), columns)
                } else {
                    (Some(data), None, columns)
                }
            }
        };
        Self {
            dense,
            packed,
            norm,
            bias,
            columns,
        }
    }

    /// Dense F32 weights with every entry of column `c` at `value(c)`, so an
    /// all-ones activation makes the logit exactly `k * value(c)`.
    fn uniform_columns(head: &ArgmaxHead, value: impl Fn(usize) -> f32) -> Self {
        assert_eq!(head.weight, HeadWeight::F32);
        let (k, n) = (head.k, head.n);
        let mut data = vec![0.0f32; k * n];
        for c in 0..n {
            for i in 0..k {
                data[if head.transposed {
                    c * k + i
                } else {
                    i * n + c
                }] = value(c);
            }
        }
        Self {
            dense: Some(data),
            packed: None,
            norm: vec![1.0; k],
            bias: vec![0.0; n],
            columns: Vec::new(),
        }
    }

    fn upload(&self, head: &ArgmaxHead, session: &mut Session) {
        if let Some(ref dense) = self.dense {
            session.set_parameter("w", dense);
        }
        if let Some(ref packed) = self.packed {
            session.set_parameter_packed("w", packed);
        }
        if head.norm {
            session.set_parameter("norm", &self.norm);
        }
        if head.bias {
            session.set_parameter("bias", &self.bias);
        }
    }

    /// An activation that points at column `c`: the column itself with its
    /// mean removed, so that column's logit is the largest by a wide margin
    /// whatever offset the weight format carries.
    fn aimed_at(&self, c: usize) -> Vec<f32> {
        let column = &self.columns[c];
        let mean = column.iter().sum::<f32>() / column.len() as f32;
        column.iter().map(|v| v - mean).collect()
    }
}

/// The token a session picks for one activation row.
fn head_token(session: &mut Session, x: &[f32]) -> u32 {
    session.set_input("x", x);
    session.step();
    session.wait();
    let mut token = [0.0f32];
    let last = session.plan().output_buffers.len() - 1;
    session.read_output_by_index(last, &mut token);
    token[0] as u32
}

/// The fused GEMV of a head's session, with the merge dispatch reading
/// exactly its pairs and no chunk scan left.
fn fused_head_gemv(session: &Session) -> meganeura::compile::Dispatch {
    let plan = session.plan();
    let fused: Vec<_> = plan.dispatches.iter().filter(|d| d.gemv_argmax).collect();
    assert_eq!(fused.len(), 1, "one fused head: {:#?}", plan.dispatches);
    let splits: Vec<_> = plan
        .dispatches
        .iter()
        .filter(|d| d.shader == ShaderEntry::ArgMaxSplit)
        .collect();
    assert_eq!(splits.len(), 1, "only the merge remains");
    assert_eq!(splits[0].params[..3], [fused[0].workgroups[0], 0, 0]);
    assert_eq!(splits[0].input_buffers, [fused[0].output_buffer]);
    assert_eq!(fused[0].workgroups[1..], [1, 1]);
    assert_eq!(
        plan.buffers[fused[0].output_buffer.0 as usize],
        fused[0].workgroups[0] as usize * 8
    );
    fused[0].clone()
}

/// Run `head` fused and with its logits exposed, on the same parameters and
/// each of `rows`, and require the same token from both. Returns the tokens
/// and the fused GEMV dispatch.
fn assert_fused_head_matches(
    head: &ArgmaxHead,
    data: &HeadData,
    rows: &[Vec<f32>],
) -> (Vec<u32>, meganeura::compile::Dispatch) {
    let mut fused = head.session(false);
    let gemv = fused_head_gemv(&fused);
    let mut reference = head.session(true);
    let plan = reference.plan();
    assert!(
        plan.dispatches.iter().all(|d| !d.gemv_argmax),
        "exposed logits must keep the two-pass argmax: {head:?}"
    );
    assert_eq!(
        plan.dispatches
            .iter()
            .filter(|d| d.shader == ShaderEntry::ArgMaxSplit)
            .count(),
        2,
        "{head:?}"
    );
    data.upload(head, &mut fused);
    data.upload(head, &mut reference);
    let mut tokens = Vec::new();
    for (i, x) in rows.iter().enumerate() {
        let want = head_token(&mut reference, x);
        let got = head_token(&mut fused, x);
        assert_eq!(got, want, "row {i} of {head:?}");
        tokens.push(want);
    }
    (tokens, gemv)
}

/// Rows aimed at each of `targets`, which put the winner where the test
/// wants it, then rows that favour no column. The winner of an unaimed row
/// leads the runner-up by little, so an error in a part of the product (one
/// activation block, say) moves it where an aimed row would not notice.
fn aimed_rows(head: &ArgmaxHead, data: &HeadData, targets: &[usize]) -> Vec<Vec<f32>> {
    let mut rows: Vec<_> = targets.iter().map(|&c| data.aimed_at(c)).collect();
    rows.push(activation(head.k));
    for seed in 0..8 {
        rows.push(crate::support::data::pcg_inputs(
            head.k,
            977 * (seed + 1) + head.n as u32,
        ));
    }
    rows
}

/// A fused GEMV + argmax head must pick the token the two-pass argmax picks
/// from stored logits, for every GEMV form that has a fused kernel: dense
/// `F32` and `F16`, forward and transposed, and packed `Q4_0`, `Q8` (one
/// column group and several) and K-quants on the integer-dot and the
/// F32-activation kernels, with a folded RmsNorm or a fused bias. These rows
/// are longer than 2048 columns, so the argmax is split, and short enough
/// that each fused workgroup covers one tile. A shorter row keeps its
/// single-pass argmax and is not fused.
#[test]
fn fused_matmul_argmax_matches_unfused_across_formats() {
    use Format::{Q3K, Q4K, Q5K, Q6K, Q8, Q40};
    use HeadWeight::{F16, F32, Packed};
    let heads = [
        ArgmaxHead::dense(64, 2052, F32, false),
        ArgmaxHead::dense(64, 2052, F32, false).forward(64, 4),
        ArgmaxHead::dense(64, 2500, F32, false).norm(),
        ArgmaxHead::dense(64, 2500, F32, false).bias(),
        ArgmaxHead::dense(64, 4096, F16, false).forward(256, 1),
        ArgmaxHead::dense(64, 2500, F16, false)
            .forward(32, 8)
            .norm(),
        ArgmaxHead::dense(64, 2051, F32, true),
        ArgmaxHead::dense(64, 2051, F32, true).norm(),
        ArgmaxHead::dense(64, 2051, F32, true).bias(),
        ArgmaxHead::dense(64, 4099, F16, true).rows(2),
        ArgmaxHead::dense(64, 4099, F16, true).rows(4).norm(),
        // The F32-activation decoders of the generic template.
        ArgmaxHead::dense(128, 2400, Packed(Q40), false),
        ArgmaxHead::dense(128, 2400, Packed(Q8), false).norm(),
        ArgmaxHead::dense(256, 2400, Packed(Q6K), false),
        // The integer-dot kernels. Below 8192 columns a norm folds into
        // them, so the fused kernel hoists both it and the quantizer.
        ArgmaxHead::int_dot(128, 2400, Q40),
        ArgmaxHead::int_dot(128, 2400, Q40).norm(),
        ArgmaxHead::int_dot(128, 2400, Q40).bias(),
        ArgmaxHead::int_dot(128, 2400, Q8).forward(256, 1).norm(),
        ArgmaxHead::int_dot(128, 2400, Q8).forward(256, 1).bias(),
        ArgmaxHead::int_dot(128, 4100, Q8).norm(),
        ArgmaxHead::int_dot(128, 2084, Q8).forward(32, 8),
        ArgmaxHead::int_dot(128, 2084, Q8).forward(128, 2).bias(),
        ArgmaxHead::int_dot(256, 2400, Q4K),
        ArgmaxHead::int_dot(256, 2400, Q5K).bias(),
        ArgmaxHead::int_dot(256, 2132, Q6K).norm(),
        ArgmaxHead::int_dot(256, 2400, Q3K),
    ];
    for (i, head) in heads.iter().enumerate() {
        let data = HeadData::random(head, 701 + i as u32);
        let rows = aimed_rows(head, &data, &[0, 3, head.n / 2 + 1, head.n - 1]);
        let (_, gemv) = assert_fused_head_matches(head, &data, &rows);
        let entry = match (head.transposed, head.bias) {
            (false, false) => ShaderEntry::MatMulGemv,
            (false, true) => ShaderEntry::MatMulGemvAdd,
            (true, false) => ShaderEntry::MatMulGemvBT,
            (true, true) => ShaderEntry::MatMulGemvBTAdd,
        };
        assert_eq!(gemv.shader, entry, "{head:?}");
        assert_eq!(gemv.gemv_int_dot(), head.int_dot, "{head:?}");
        assert!(gemv.workgroups[0] <= 2048, "{head:?}");
        if let Some(shape) = head.shape {
            assert_eq!(gemv.gemv_shape(), Some(shape), "{head:?}");
        }
    }

    // At most 2048 columns: one `Reduction(ArgMax)` dispatch, left alone.
    for head in [
        ArgmaxHead::dense(64, 500, F32, false),
        ArgmaxHead::dense(64, 2048, F16, true),
        ArgmaxHead::int_dot(128, 2048, Q8),
        ArgmaxHead::int_dot(128, 516, Q40).norm(),
    ] {
        let session = head.session(false);
        assert!(
            session
                .plan()
                .dispatches
                .iter()
                .all(|d| !d.gemv_argmax && d.shader != ShaderEntry::ArgMaxSplit),
            "{head:?}"
        );
    }
}

/// Fused heads with more tiles than the 2048-workgroup cap: every workgroup
/// strides over several tiles and keeps the best of all of them. The tile
/// counts are not multiples of the cap, so some workgroups run one pass more
/// than others, and the last tile of each head is partly past the row's end.
/// Tokens must match the two-pass argmax, with winners both in the first
/// pass and in later ones.
#[test]
fn fused_matmul_argmax_strides_past_the_part_cap() {
    use Format::{Q6K, Q8, Q40};
    use HeadWeight::{F16, F32, Packed};
    let heads = [
        // 4097 tiles of one vec4 column.
        ArgmaxHead::dense(64, 16_388, F16, false).forward(256, 1),
        ArgmaxHead::dense(64, 16_388, F32, false)
            .forward(256, 1)
            .norm(),
        ArgmaxHead::dense(64, 9000, F32, false)
            .forward(32, 1)
            .bias(),
        // 2501 tiles of four vec4 columns; one column group in the last.
        ArgmaxHead::dense(64, 40_004, F32, false).forward(64, 4),
        // 5003 tiles of one weight row, and 2501 of four with three in the
        // last.
        ArgmaxHead::dense(64, 5003, F32, true).norm(),
        ArgmaxHead::dense(64, 5003, F16, true).bias(),
        ArgmaxHead::dense(64, 10_003, F16, true).rows(4),
        // The F32-activation Q4_0 decoder.
        ArgmaxHead::dense(128, 8212, Packed(Q40), false),
        // Integer-dot kernels with the quantizer hoisted out of the loop.
        ArgmaxHead::int_dot(128, 16_388, Q8).forward(256, 1),
        ArgmaxHead::int_dot(128, 9000, Q8).forward(64, 1).bias(),
        ArgmaxHead::int_dot(128, 40_004, Q8).norm(),
        ArgmaxHead::int_dot(128, 16_420, Q8).forward(128, 2),
        ArgmaxHead::int_dot(128, 16_388, Q40),
        ArgmaxHead::int_dot(128, 8212, Q40).norm(),
        ArgmaxHead::int_dot(256, 8212, Q6K).norm(),
    ];
    for (i, head) in heads.iter().enumerate() {
        let data = HeadData::random(head, 1301 + i as u32);
        let n = head.n;
        let targets = [n - 1, 1, n - 5, n / 3, n - n / 7, 5];
        let (tokens, gemv) =
            assert_fused_head_matches(head, &data, &aimed_rows(head, &data, &targets));
        assert_eq!(gemv.workgroups, [2048, 1, 1], "{head:?}");
        let tile = head.tile_columns(gemv.gemv_shape().unwrap());
        let first_pass = 2048 * tile;
        assert!(n > first_pass && !n.div_ceil(tile).is_multiple_of(2048));
        assert!(
            tokens.iter().any(|&t| t as usize >= first_pass)
                && tokens.iter().any(|&t| (t as usize) < first_pass),
            "winners {tokens:?} must fall on both sides of column {first_pass}: {head:?}"
        );
    }
}

/// The integer-dot kernels hoist the activation quantizer out of the column
/// loop only while it fits: K at most 32 blocks per lane for one column
/// group, 2048 for grouped Q8. Longer rows quantize per tile inside the
/// stride loop, the grouped kernel through workgroup memory indexed by lane.
#[test]
fn fused_matmul_argmax_quantizes_inside_the_stride_loop() {
    use Format::{Q6K, Q8, Q40};
    let heads = [
        // 33 and 40 blocks over 32 lanes; 2053 tiles.
        (ArgmaxHead::int_dot(1056, 8212, Q8).forward(32, 1), true),
        (ArgmaxHead::int_dot(1056, 8212, Q40).forward(32, 1), true),
        (ArgmaxHead::int_dot(1280, 8212, Q6K).forward(32, 1), true),
        // 65 blocks: one more than the grouped Q8 cache holds, quantized by
        // 128 lanes; 2053 tiles of two column groups.
        (ArgmaxHead::int_dot(2080, 16_420, Q8).forward(128, 2), true),
        // The default Q8 shape, four groups of 32 lanes, in one pass.
        (ArgmaxHead::int_dot(2080, 8200, Q8), false),
    ];
    for (i, (head, strided)) in heads.iter().enumerate() {
        let data = HeadData::random(head, 1901 + i as u32);
        let n = head.n;
        let targets = [n - 1, 1, n - 5, n / 3];
        let (tokens, gemv) =
            assert_fused_head_matches(head, &data, &aimed_rows(head, &data, &targets));
        let shape = gemv.gemv_shape().unwrap();
        let blocks = head.k as u32 / 32;
        assert!(
            blocks
                > if shape.column_groups > 1 {
                    64
                } else {
                    shape.threads
                }
        );
        let first_pass = 2048 * head.tile_columns(shape);
        if *strided {
            assert_eq!(gemv.workgroups, [2048, 1, 1], "{head:?}");
            assert!(
                tokens.iter().any(|&t| t as usize >= first_pass)
                    && tokens.iter().any(|&t| (t as usize) < first_pass),
                "winners {tokens:?} must fall on both sides of column {first_pass}: {head:?}"
            );
        } else {
            assert_eq!(shape.column_groups, 4, "{head:?}");
            assert!(n <= first_pass);
        }
    }
}

/// Ties and NaNs where the fused head's parts are grid-strided, so a lower
/// part does not mean a lower column: the lowest column of a tie must win
/// across parts and across the passes of one part, a NaN in column 0 wins as
/// it does in the reference, and any other NaN is skipped.
#[test]
fn fused_matmul_argmax_ties_and_nans_across_parts() {
    use HeadWeight::F32;
    let heads = [
        ArgmaxHead::dense(32, 16_388, F32, false).forward(256, 1),
        ArgmaxHead::dense(32, 40_004, F32, false).forward(64, 4),
        ArgmaxHead::dense(32, 5003, F32, true),
        ArgmaxHead::dense(32, 5003, F32, true).rows(2),
    ];
    for head in &heads {
        let (k, n) = (head.k, head.n);
        let mut fused = head.session(false);
        let gemv = fused_head_gemv(&fused);
        assert_eq!(gemv.workgroups, [2048, 1, 1], "{head:?}");
        let mut reference = head.session(true);
        let tile = head.tile_columns(gemv.gemv_shape().unwrap());
        // Columns of the first pass; column `pass + c` is in the part of
        // column `c`, one pass later.
        let pass = 2048 * tile;
        assert!(n > pass + 8 * tile);
        let ones = vec![1.0f32; k];
        let nan = f32::NAN;
        // Every column is -1 except those in `special`; `x` is the
        // activation and `want` the column both arms must pick.
        let mut check = |name: &str, special: &[(usize, f32)], x: &[f32], want: usize| {
            let value = |c: usize| {
                special
                    .iter()
                    .find(|&&(column, _)| column == c)
                    .map_or(-1.0, |&(_, v)| v)
            };
            let data = HeadData::uniform_columns(head, value);
            data.upload(head, &mut fused);
            data.upload(head, &mut reference);
            let unfused = head_token(&mut reference, x);
            let got = head_token(&mut fused, x);
            assert_eq!(unfused as usize, want, "reference, {name}: {head:?}");
            assert_eq!(got as usize, want, "fused, {name}: {head:?}");
        };
        check("all columns equal", &[], &ones, 0);
        check(
            "tie between a late column of a low part and an early column of a high part",
            &[(100 * tile, 0.25), (pass + 6 * tile, 0.25)],
            &ones,
            100 * tile,
        );
        check(
            "tie between two passes of one part",
            &[(7 * tile + 1, 0.25), (pass + 7 * tile + 1, 0.25)],
            &ones,
            7 * tile + 1,
        );
        check(
            "tie between neighbours in a later pass",
            &[(pass + 3 * tile, 0.5), (pass + 3 * tile + 1, 0.5)],
            &ones,
            pass + 3 * tile,
        );
        check(
            "the larger value in a later pass beats an earlier column",
            &[(5, 0.25), (pass + 5, 0.5)],
            &ones,
            pass + 5,
        );
        check(
            "NaN in column 0 wins over its own part's later pass and other parts",
            &[(0, nan), (pass, 4.0), (pass + 1, 4.0), (9 * tile, 8.0)],
            &ones,
            0,
        );
        check(
            "NaN in column 0 wins over +inf",
            &[(0, nan), (pass + 2 * tile, f32::INFINITY)],
            &ones,
            0,
        );
        check(
            "a NaN past column 0 is skipped in any pass",
            &[
                (2, nan),
                (pass, nan),
                (pass + 2 * tile, nan),
                (pass + 4 * tile + 1, -0.5),
            ],
            &ones,
            pass + 4 * tile + 1,
        );
        let mut nan_row = ones.clone();
        nan_row[3] = nan;
        check("every logit NaN", &[], &nan_row, 0);
    }
}
