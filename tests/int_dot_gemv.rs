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

/// Shared `QuantizeQ8_1` and fused `RmsNormQuantizeQ8_1` activations keep wide
/// Q4_0, Q8 (grouped) and K-quant GEMVs and `SmallBatchIntDot` inside the CPU
/// model's rounding envelope. `prequant_q8_1_matches_inline_bitwise` compares
/// them with the inline quantizer directly.
#[test]
fn prequant_q8_1_matches_inline_across_gemv_and_small_batch() {
    let add_param = |g: &mut Graph, format: Format, name: &str, shape: &[usize]| match format {
        Format::Q40 => g.parameter_q40(name, shape),
        Format::Q8 => g.parameter_q8(name, shape),
        Format::Q4K => g.parameter_q4k(name, shape),
        Format::Q5K => g.parameter_q5k(name, shape),
        Format::Q6K => g.parameter_q6k(name, shape),
        Format::Q3K => g.parameter_q3k(name, shape),
    };

    // 1. Standalone QuantizeQ8_1 across wide Q4_0, Q8 (grouped), Q4_K, and Q6_K.
    for format in [Format::Q40, Format::Q8, Format::Q4K, Format::Q6K] {
        let (k, n) = (256usize, 4096usize);
        let (packed, _) = weight(format, k, n, 401);
        let a = activation(k);
        let (_, lo, hi) = int_dot_reference(format, &a, &packed, k, n);
        let scale = lo
            .iter()
            .chain(&hi)
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1.0);

        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let w = add_param(&mut g, format, "w", &[k, n]);
        let y = g.matmul(x, w);
        g.set_outputs(vec![y]);
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.quantized_activations = true;
        let (mut sess, _) = meganeura::build(&g, cfg);
        assert!(
            sess.plan()
                .dispatches
                .iter()
                .any(|d| d.shader == ShaderEntry::QuantizeQ8_1),
            "{format:?}: expected QuantizeQ8_1 dispatch"
        );
        assert!(
            sess.plan()
                .dispatches
                .iter()
                .any(|d| d.shader == ShaderEntry::MatMulGemv && d.prequant_a),
            "{format:?}: expected prequant_a GEMV"
        );
        sess.set_input("x", &a);
        sess.set_parameter_packed("w", &packed);
        sess.step();
        sess.wait();
        let got = sess.read_output(n);
        if let Some(why) = within_envelope(&got, &lo, &hi, scale * 2.0e-5) {
            panic!("{format:?} prequant GEMV: {why}");
        }
    }

    // 2. Fused RmsNormQuantizeQ8_1 -> wide Q8 GEMV matches CPU RmsNorm + int-dot reference.
    {
        let (k, n) = (256usize, 8192usize);
        let (packed, _) = weight(Format::Q8, k, n, 409);
        let a = activation(k);
        let nw: Vec<f32> = (0..k).map(|i| 0.5 + ((i % 11) as f32) * 0.1).collect();
        let eps = 1e-5f32;
        let rms = (a.iter().map(|v| v * v).sum::<f32>() / k as f32 + eps).sqrt();
        let normed: Vec<f32> = a.iter().zip(&nw).map(|(v, g)| v / rms * g).collect();
        let (_, lo, hi) = int_dot_reference(Format::Q8, &normed, &packed, k, n);
        let scale = lo
            .iter()
            .chain(&hi)
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1.0);

        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let gamma = g.parameter("gamma", &[k]);
        let h = g.rms_norm(x, gamma, eps);
        let w = g.parameter_q8("w", &[k, n]);
        let y = g.matmul(h, w);
        g.set_outputs(vec![y]);
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.quantized_activations = true;
        let (mut sess, _) = meganeura::build(&g, cfg);
        assert!(
            sess.plan()
                .dispatches
                .iter()
                .any(|d| d.shader == ShaderEntry::RmsNormQuantizeQ8_1),
            "expected RmsNormQuantizeQ8_1"
        );
        sess.set_input("x", &a);
        sess.set_parameter("gamma", &nw);
        sess.set_parameter_packed("w", &packed);
        sess.step();
        sess.wait();
        let got = sess.read_output(n);
        if let Some(why) = within_envelope(&got, &lo, &hi, scale * 5.0e-5) {
            panic!("RmsNormQuantizeQ8_1 Q8 GEMV: {why}");
        }
    }

    // 3. SmallBatchIntDot (M=4, N=1024) with pre-quantized Q8_1 matches reference.
    for format in [Format::Q40, Format::Q8] {
        let (m, k, n) = (4usize, 256usize, 1024usize);
        let (packed, _) = weight(format, k, n, 419);
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.03)
            .collect();

        let mut g = Graph::new();
        let x = g.input("x", &[m, k]);
        let w = add_param(&mut g, format, "w", &[k, n]);
        let y = g.matmul(x, w);
        g.set_outputs(vec![y]);
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.quantized_activations = true;
        let (mut sess, _) = meganeura::build(&g, cfg);
        assert!(
            sess.plan()
                .dispatches
                .iter()
                .any(|d| d.shader == ShaderEntry::QuantizeQ8_1),
            "SmallBatchIntDot {format:?}: expected QuantizeQ8_1"
        );
        assert!(
            sess.plan()
                .dispatches
                .iter()
                .any(|d| d.is_small_batch_int_dot() && d.prequant_a),
            "SmallBatchIntDot {format:?}: expected prequant_a"
        );
        sess.set_input("x", &a);
        sess.set_parameter_packed("w", &packed);
        sess.step();
        sess.wait();
        let got = sess.read_output(m * n);
        for r in 0..m {
            let (_, lo, hi) = int_dot_reference(format, &a[r * k..(r + 1) * k], &packed, k, n);
            let scale = lo
                .iter()
                .chain(&hi)
                .fold(0.0f32, |m, &v| m.max(v.abs()))
                .max(1.0);
            if let Some(why) = within_envelope(&got[r * n..(r + 1) * n], &lo, &hi, scale * 2.0e-5) {
                panic!("SmallBatchIntDot {format:?} row={r}: {why}");
            }
        }
    }
}

/// Exact-equality checks between the pre-quantized and the inline path, gated
/// the way `schedule_reduction.rs` gates its own: CI sets
/// `MEGANEURA_SKIP_BIT_EXACT=1` for adapters free to reassociate.
fn skip_bit_exact() -> bool {
    std::env::var("MEGANEURA_SKIP_BIT_EXACT").unwrap_or_default() == "1"
}

/// One product for [`prequant_q8_1_matches_inline_bitwise`]: `[m, k]` rows,
/// optionally normalized, times a packed `[k, n]` weight, optionally plus a
/// residual.
#[derive(Clone, Copy, Debug)]
struct PrequantCase {
    format: Format,
    m: usize,
    k: usize,
    n: usize,
    norm: bool,
    addend: bool,
}

/// Run `case` with the lowering pass (`debug == false`) or without any late
/// fusion (`debug == true`: a plain RmsNorm, an f32 activation and the
/// kernel's inline quantizer), checking the plan is the one meant. Returns
/// the output with the product's kernel and workgroup count.
fn run_prequant_case(
    case: PrequantCase,
    packed: &[u8],
    debug: bool,
) -> (Vec<f32>, (meganeura::compile::Kernel, [u32; 3])) {
    let PrequantCase {
        format,
        m,
        k,
        n,
        norm,
        addend,
    } = case;
    let mut rng = crate::support::data::Pcg::new(977 + (m * 31 + k) as u32);
    let mut x: Vec<f32> = (0..m * k)
        .map(|_| ((rng.next_u32() % 4001) as f32 - 2000.0) * 0.0007)
        .collect();
    // An all-zero block has no scale: both paths must leave it at zero.
    x[(m - 1) * k + 96..(m - 1) * k + 128].fill(0.0);
    let gamma: Vec<f32> = (0..k).map(|i| 0.5 + (i % 11) as f32 * 0.1).collect();
    let residual: Vec<f32> = (0..m * n)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
        .collect();

    let mut g = Graph::new();
    let input = g.input("x", &[m, k]);
    let activation = if norm {
        let weight = g.parameter("gamma", &[k]);
        g.rms_norm(input, weight, 1e-5)
    } else {
        input
    };
    let w = match format {
        Format::Q40 => g.parameter_q40("w", &[k, n]),
        Format::Q8 => g.parameter_q8("w", &[k, n]),
        Format::Q4K => g.parameter_q4k("w", &[k, n]),
        other => unreachable!("{other:?} is not part of this test"),
    };
    let product = g.matmul(activation, w);
    let output = if addend {
        let d = g.input("d", &[m, n]);
        g.add(product, d)
    } else {
        product
    };
    g.set_outputs(vec![output]);

    let mut config = crate::support::gpu::inference_config();
    config.options.quantized_activations = true;
    config.runtime.debug = debug;
    let (mut session, _) = meganeura::build(&g, config);
    let plan = session.plan();
    let count = |entry: ShaderEntry| plan.dispatches.iter().filter(|d| d.shader == entry).count();
    let product = plan
        .dispatches
        .iter()
        .find(|d| d.gemv_int_dot() || d.is_small_batch_int_dot())
        .unwrap_or_else(|| panic!("{case:?}: no integer-dot product"));
    assert_eq!(product.is_small_batch_int_dot(), m > 1, "{case:?}");
    assert!(
        product.gemv_rmsnorm.is_none() && !product.gemv_swiglu,
        "{case:?}"
    );
    assert_eq!(product.prequant_a, !debug, "{case:?} debug={debug}");
    let plain_norms = plan
        .dispatches
        .iter()
        .filter(|d| d.reduction().is_some())
        .count();
    let (standalone, fused) = (
        count(ShaderEntry::QuantizeQ8_1),
        count(ShaderEntry::RmsNormQuantizeQ8_1),
    );
    if debug {
        assert_eq!((standalone, fused), (0, 0), "{case:?}");
        assert_eq!(plain_norms, usize::from(norm), "{case:?}");
    } else {
        // The fused kernel replaces the RmsNorm; without a norm one
        // standalone quantizer feeds the product.
        assert_eq!(
            (standalone, fused),
            (usize::from(!norm), usize::from(norm)),
            "{case:?}"
        );
        assert_eq!(plain_norms, 0, "{case:?}");
    }
    let kernel = (product.kernel.clone(), product.workgroups);
    session.set_input("x", &x);
    if norm {
        session.set_parameter("gamma", &gamma);
    }
    if addend {
        session.set_input("d", &residual);
    }
    session.set_parameter_packed("w", packed);
    session.step();
    session.wait();
    let output = session.read_output(m * n);
    assert!(
        output.iter().all(|v| v.is_finite()),
        "{case:?} debug={debug}: non-finite output"
    );
    (output, kernel)
}

/// A pre-quantized activation gives the outputs the inline quantizer gives.
///
/// The reference is the same graph in a debug session, which runs no late
/// fusion: the generated RmsNorm writes f32 and the product quantizes it
/// inline, at the kernel shape of the session under test. Both paths paste
/// one quantizer fragment, and `RmsNormQuantizeQ8_1` repeats the generated
/// norm step for step, so a Q8_1 record should hold the inline kernel's own
/// `(d8, s8, quants)`. What can still differ is where a compiler is free to
/// contract a product into a sum, and that decides how each case is held:
///
/// - **Q8 weights with no norm: bit for bit.** A block term is
///   `d * (d8 * f32(sumi))`, with nothing to cancel. Its one fusable step is
///   the accumulation, which
///   `grouped_q8_sharing_preserves_tails_norm_and_residual` already holds to
///   the bit between two kernels.
/// - **Q4_0 and Q4_K weights: within `PREQUANT_ULP_TOLERANCE` of the largest
///   output.** Their block terms subtract, `d8 * f32(sumi) - 8 * s8` and
///   `a * (d8 * f32(sumi)) - b * s8`, and a compiler may contract either
///   product into the subtraction. Nothing makes it choose alike in two
///   kernels that differ in everything before that line, and the difference
///   then sits a few ulp below a cancelled term.
/// - **Behind a norm, any weights: the same tolerance.** The generated
///   RmsNorm and the fused kernel both compute `sum += v * v` and
///   `sum * inv_k + eps`, and a driver contracts them differently in the two
///   kernels: Mesa on an Arc B570 moves 80 of 384 Q8 outputs by 1.9e-7 of the
///   largest (M = 4, K = 1536).
///
/// With `MEGANEURA_SKIP_BIT_EXACT=1` the adapter may also reassociate the
/// quantizer or the norm's sum, which can move a value across a rounding
/// boundary; every case is then held to `PREQUANT_REASSOCIATED_TOLERANCE`.
///
/// K is 1536 and 8448: neither is a power of two, so `1 / K` is inexact, and
/// 8448 gives 264 blocks, which takes the standalone quantizer past one
/// workgroup and the fused norm and the 256-lane kernels around their strided
/// loops a second time.
#[test]
fn prequant_q8_1_matches_inline_bitwise() {
    /// Bound on a contraction difference, relative to the largest output:
    /// about 17 ulp of it, and far below one quant rounding the other way.
    const PREQUANT_ULP_TOLERANCE: f32 = 2.0e-6;
    /// Bound where the adapter may reassociate: a few quants per column
    /// rounding the other way.
    const PREQUANT_REASSOCIATED_TOLERANCE: f32 = 1.0e-3;

    let case = |format, m, k, n, norm, addend| PrequantCase {
        format,
        m,
        k,
        n,
        norm,
        addend,
    };
    let formats = [Format::Q8, Format::Q40, Format::Q4K];
    let mut cases = Vec::new();
    for format in formats {
        // A standalone quantizer ahead of a wide GEMV (grouped for Q8).
        cases.push(case(format, 1, 1536, 4096, false, false));
        cases.push(case(format, 1, 8448, 4096, false, false));
        // A norm that does not fold into a fused-add GEMV: the fused
        // quantizer ahead of the single-group kernels.
        cases.push(case(format, 1, 8448, 64, true, true));
    }
    for format in [Format::Q8, Format::Q40] {
        // A norm ahead of a head too wide to fold it.
        cases.push(case(format, 1, 1536, 8192, true, false));
        // SmallBatchIntDot behind the standalone and the fused quantizer.
        cases.push(case(format, 4, 1536, 1024, false, false));
        cases.push(case(format, 8, 8448, 1024, false, true));
        for k in [1536, 8448] {
            cases.push(case(format, 4, k, 96, true, false));
            cases.push(case(format, 8, k, 96, true, true));
        }
    }

    let exact = !skip_bit_exact();
    for case in cases {
        let (packed, _) = weight(case.format, case.k, case.n, 613);
        let (got, kernel) = run_prequant_case(case, &packed, false);
        let (want, inline_kernel) = run_prequant_case(case, &packed, true);
        // One kernel shape in both runs, or the sums differ in order.
        assert_eq!(kernel, inline_kernel, "{case:?}");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.0, "{case:?}: the reference is all zero");
        let differing = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let worst = max_abs_diff(&got, &want) / scale;
        if differing != 0 {
            eprintln!(
                "{case:?}: {differing} of {} outputs differ from inline, at most {worst:e} of the largest",
                got.len()
            );
        }
        if exact && case.format == Format::Q8 && !case.norm {
            assert_eq!(
                differing, 0,
                "{case:?}: pre-quantized Q8 outputs differ from inline, at most {worst:e} of the largest"
            );
        }
        let tolerance = if exact {
            PREQUANT_ULP_TOLERANCE
        } else {
            PREQUANT_REASSOCIATED_TOLERANCE
        };
        assert!(
            worst <= tolerance,
            "{case:?}: pre-quantized outputs are {worst:e} of the largest from inline (limit {tolerance:e})"
        );
    }
}

/// A GEMV the pass rewrote stays in the tuner, as its own class on its Q8_1
/// buffer: every challenger is qualified against the incumbent on valid
/// records, and the tuned plan still computes the product.
#[test]
fn prequant_q8_1_gemv_is_tuned_on_its_record_buffer() {
    for format in [Format::Q8, Format::Q40, Format::Q4K] {
        let (k, n) = (256usize, 4096usize);
        let (packed, _) = weight(format, k, n, 431);
        let a = activation(k);
        let (_, lo, hi) = int_dot_reference(format, &a, &packed, k, n);
        let scale = lo
            .iter()
            .chain(&hi)
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1.0);

        let mut g = Graph::new();
        let x = g.input("x", &[1, k]);
        let w = match format {
            Format::Q40 => g.parameter_q40("w", &[k, n]),
            Format::Q8 => g.parameter_q8("w", &[k, n]),
            Format::Q4K => g.parameter_q4k("w", &[k, n]),
            other => unreachable!("{other:?} is not part of this test"),
        };
        let y = g.matmul(x, w);
        g.set_outputs(vec![y]);
        let mut cfg = crate::support::gpu::inference_config();
        cfg.options.quantized_activations = true;
        let (mut session, _) = meganeura::build(&g, cfg);
        let rewritten = |session: &Session| {
            let plan = session.plan();
            let quantizer = plan
                .dispatches
                .iter()
                .find(|d| d.shader == ShaderEntry::QuantizeQ8_1)
                .unwrap_or_else(|| panic!("{format:?}: no QuantizeQ8_1"));
            let gemv = plan
                .dispatches
                .iter()
                .find(|d| d.gemv_int_dot())
                .unwrap_or_else(|| panic!("{format:?}: no integer-dot GEMV"));
            assert!(gemv.prequant_a, "{format:?}");
            assert_eq!(gemv.input_buffers[0], quantizer.output_buffer, "{format:?}");
            gemv.kernel.clone()
        };
        let initial = rewritten(&session);
        session.set_input("x", &a);
        session.set_parameter_packed("w", &packed);

        let report = session
            .tune_with(meganeura::TuneOptions {
                // A ceiling, not an expectation: CI shares the GPU among
                // concurrent tests, and the checks need the class searched.
                max_time: std::time::Duration::from_secs(60),
                sample_pairs: 4,
                dispatches_per_sample: 1,
                ..crate::support::sequential_tuning()
            })
            .expect("pre-quantized GEMV tuning should succeed");
        // The GEMV is the plan's one tunable dispatch; only the quantizer
        // ahead of it is left out.
        assert_eq!(report.eligible_classes, 1, "{format:?}: {report:?}");
        assert_eq!(report.excluded_dispatches, 1, "{format:?}");
        assert!(!report.time_budget_exhausted, "{format:?}");
        assert!(!report.outcomes.is_empty(), "{format:?}");
        for outcome in &report.outcomes {
            assert!(outcome.class.gemv_prequant, "{format:?}: {outcome:?}");
            assert_eq!(
                outcome.class.binding_bytes[0],
                k / 32 * 40,
                "{format:?}: the class is sized for f32"
            );
            assert!(outcome.qualified, "{format:?}: {outcome:?}");
        }
        // Q8 has grouped challengers as well; each one was compiled with the
        // pre-quantized path and agreed with the incumbent.
        let grouped = report.outcomes.iter().any(|o| {
            matches!(o.candidate, meganeura::MatmulTile::Gemv(shape) if shape.column_groups > 1)
                || matches!(o.initial, meganeura::MatmulTile::Gemv(shape) if shape.column_groups > 1)
        });
        assert_eq!(grouped, format == Format::Q8, "{format:?}");

        let tuned = rewritten(&session);
        session.step();
        session.wait();
        let got = session.read_output(n);
        if let Some(why) = within_envelope(&got, &lo, &hi, scale * 2.0e-5) {
            panic!("{format:?} tuned from {initial:?} to {tuned:?}: {why}");
        }
    }
}
