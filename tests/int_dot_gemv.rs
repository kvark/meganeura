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

#[test]
fn q8_bitplane_vocab_head_matches_exact_q8_gemv_argmax() {
    for &(k, n, target_col) in &[(64usize, 4096usize, 2777usize), (576, 4096, 1337)] {
        let (packed, deq) = q8_weight(k, n, 701 + k as u32);

        let target_row: Vec<f32> = (0..k).map(|i| deq[i * n + target_col]).collect();
        let mut rng = crate::support::data::Pcg::new(907 + k as u32);
        let noise: Vec<f32> = (0..k)
            .map(|_| ((rng.next_u32() % 2001) as f32 - 1000.0) * 0.001)
            .collect();
        let peaked: Vec<f32> = target_row
            .iter()
            .zip(&noise)
            .map(|(t, z)| t * 2.5 + z * 0.5)
            .collect();
        let tight: Vec<f32> = target_row
            .iter()
            .zip(&noise)
            .map(|(t, z)| t * 0.15 + z)
            .collect();
        let zero = vec![0.0f32; k];

        // Baseline: unfused Q8 integer-dot GEMV + host argmax (LANES=32 Tree, matching Stage 2).
        let mut g_base = Graph::new();
        let bx = g_base.input("x", &[1, k]);
        let bw = g_base.parameter_q8("w", &[k, n]);
        let by = g_base.matmul(bx, bw);
        g_base.set_outputs(vec![by]);
        let mut base_cfg = crate::support::gpu::inference_config();
        base_cfg.options.quantized_activations = true;
        base_cfg.options.gemv_shape = Some(meganeura::GemvShape {
            threads: 32,
            reduction: meganeura::GemvReduction::Tree,
            bt_rows: 1,
            column_groups: 1,
        });
        let (mut base_sess, _) = meganeura::build(&g_base, base_cfg);
        base_sess.set_parameter_packed("w", &packed);

        // Ordinary graph: `argmax_inner(matmul(x, w_q8))` automatically fuses
        // into the 2-stage bit-plane vocab head via `fuse_q8_gemv_argmax` + `derived_params`.
        let mut g_bp = Graph::new();
        let x = g_bp.input("x", &[1, k]);
        let w = g_bp.parameter_q8("w", &[k, n]);
        let logits = g_bp.matmul(x, w);
        let best = g_bp.argmax_inner(logits);
        g_bp.set_outputs(vec![best]);
        let (mut bp_sess, _) = meganeura::build(&g_bp, crate::support::gpu::inference_config());
        assert!(
            bp_sess
                .plan()
                .dispatches
                .iter()
                .any(|d| d.shader == meganeura::compile::ShaderEntry::Q8BitplaneStage1),
            "expected ArgMaxInner(MatMul_Q8) to fuse into Q8BitplaneStage1"
        );
        bp_sess.set_parameter_packed("w", &packed);

        for (profile, act) in [
            ("peaked", &peaked),
            ("tight", &tight),
            ("flat_random", &noise),
            ("zero", &zero),
        ] {
            base_sess.set_input("x", act);
            base_sess.step();
            base_sess.wait();
            let logits = base_sess.read_output(n);
            let mut base_idx = 0usize;
            let mut base_val = f32::NEG_INFINITY;
            for (idx, &v) in logits.iter().enumerate() {
                if v > base_val {
                    base_val = v;
                    base_idx = idx;
                }
            }

            bp_sess.set_input("x", act);
            bp_sess.step();
            bp_sess.wait();
            let bp_idx = bp_sess.read_output(1)[0] as usize;
            assert_eq!(
                bp_idx, base_idx,
                "k={k} n={n} {profile}: argmax mismatch bp={bp_idx} vs base=({base_idx}, {base_val})"
            );

            // Verify Stage 1 actually prunes tiles on a peaked vocab head.
            if k == 576 && profile == "peaked" {
                let g_state_buf = bp_sess
                    .plan()
                    .dispatches
                    .iter()
                    .find(|d| d.shader == meganeura::compile::ShaderEntry::Q8BitplaneReduce)
                    .expect("Q8BitplaneReduce dispatch")
                    .input_buffers[0];
                let mut state = [0.0f32; 3];
                bp_sess.read_buffer(g_state_buf, &mut state);
                let survivors = state[1].to_bits();
                let n_tiles = n.div_ceil(16) as u32;
                assert!(
                    survivors >= 1 && survivors < n_tiles / 2,
                    "expected Stage 1 to prune most tiles on peaked N={n}, got {survivors}/{n_tiles}"
                );
            }
        }

        // Also verify the dense `set_parameter` upload path populates the
        // derived bit-plane buffers and preserves the peaked winner.
        if k == 64 {
            bp_sess.set_parameter("w", &deq);
            bp_sess.set_input("x", &peaked);
            bp_sess.step();
            bp_sess.wait();
            assert_eq!(bp_sess.read_output(1)[0] as usize, target_col);
        }
    }
}

/// Regression tests for edge cases in Stage-1 Cauchy-Schwarz pruning:
/// 1. `rho == 0` ties with different block scales (`dw=3, q=8` vs `dw=1, q=24`)
///    must not prune the lowest tied tile due to Stage-1 subtraction rounding.
/// 2. Tiny activations (`1e-24`, whose squares underflow f32) and huge
///    activations (`1e20`, whose squares overflow f32) must not zero/corrupt
///    `||x_q8||_2` and discard a unique winner.
#[test]
fn q8_bitplane_vocab_head_preserves_winner_on_zero_rho_ties_and_extreme_scales() {
    let (k, n) = (32usize, 4096usize);
    let make_packed_two_tiles = |d0: f32, q0: i8, d1: f32, q1: i8| -> Vec<u8> {
        let mut packed = Vec::with_capacity(n * Q8_BLOCK_BYTES);
        for col in 0..n {
            let mut block = vec![0u8; Q8_BLOCK_BYTES];
            if col < 16 {
                block[0..2].copy_from_slice(&half::f16::from_f32(d0).to_bits().to_le_bytes());
                block[4..].fill(q0 as u8);
            } else if col < 32 {
                block[0..2].copy_from_slice(&half::f16::from_f32(d1).to_bits().to_le_bytes());
                block[4..].fill(q1 as u8);
            }
            // Columns 32..n stay zero (scale=0, q=0 -> logit 0.0, below positive winners).
            packed.extend_from_slice(&block);
        }
        packed
    };

    let cases: [(&str, Vec<u8>, Vec<f32>, usize); 3] = [
        (
            "rho_zero_tie",
            make_packed_two_tiles(3.0, 8, 1.0, 24),
            vec![0.01_f32 * 9.0; 32],
            0,
        ),
        (
            "norm_underflow_1e_24",
            make_packed_two_tiles(1.0, 16, 2.0, 15),
            vec![1e-24_f32; 32],
            16,
        ),
        (
            "norm_overflow_1e20",
            make_packed_two_tiles(1.0, 16, 2.0, 15),
            vec![1e20_f32; 32],
            16,
        ),
    ];

    for (name, packed, act, expected_idx) in cases {
        let mut g_base = Graph::new();
        let bx = g_base.input("x", &[1, k]);
        let bw = g_base.parameter_q8("w", &[k, n]);
        let by = g_base.matmul(bx, bw);
        g_base.set_outputs(vec![by]);
        let mut base_cfg = crate::support::gpu::inference_config();
        base_cfg.options.quantized_activations = true;
        base_cfg.options.gemv_shape = Some(meganeura::GemvShape {
            threads: 32,
            reduction: meganeura::GemvReduction::Tree,
            bt_rows: 1,
            column_groups: 1,
        });
        let (mut base_sess, _) = meganeura::build(&g_base, base_cfg);
        base_sess.set_parameter_packed("w", &packed);
        base_sess.set_input("x", &act);
        base_sess.step();
        base_sess.wait();
        let logits = base_sess.read_output(n);
        let mut base_idx = 0usize;
        let mut base_val = f32::NEG_INFINITY;
        for (idx, &v) in logits.iter().enumerate() {
            if v > base_val {
                base_val = v;
                base_idx = idx;
            }
        }
        assert_eq!(base_idx, expected_idx, "{name}: baseline index sanity");

        let mut g_bp = Graph::new();
        let x = g_bp.input("x", &[1, k]);
        let w = g_bp.parameter_q8("w", &[k, n]);
        let logits = g_bp.matmul(x, w);
        let best = g_bp.argmax_inner(logits);
        g_bp.set_outputs(vec![best]);
        let (mut bp_sess, _) = meganeura::build(&g_bp, crate::support::gpu::inference_config());
        assert!(
            bp_sess
                .plan()
                .dispatches
                .iter()
                .any(|d| d.shader == meganeura::compile::ShaderEntry::Q8BitplaneStage1)
        );
        bp_sess.set_parameter_packed("w", &packed);
        bp_sess.set_input("x", &act);
        bp_sess.step();
        bp_sess.wait();
        let bp_idx = bp_sess.read_output(1)[0] as usize;
        assert_eq!(
            bp_idx, base_idx,
            "{name}: argmax mismatch bp={bp_idx} vs base=({base_idx}, {base_val})"
        );
    }
}

/// Q8_0 embedding gather (`embedding_q8`) matches CPU dequantization and shares
/// one Q8_0 weight parameter cleanly with a tied `matmul + argmax_inner`
/// fused into the 2-stage bit-plane vocab head.
#[test]
fn q8_bitplane_tied_embedding_q8_gather_and_greedy_head() {
    let (k, n) = (64usize, 4096usize);
    let (packed, deq) = q8_weight(k, n, 1337);

    // 1. Standalone Q8 embedding gather matches `deq[col * k ..]` (`[k, n]` column `tok`).
    let mut g_emb = Graph::new();
    let idx = g_emb.input_u32("tok", &[3]);
    let tbl = g_emb.parameter_q8("embed", &[k, n]);
    let gathered = g_emb.embedding_q8(idx, tbl);
    g_emb.set_outputs(vec![gathered]);
    let (mut emb_sess, _) = meganeura::build(&g_emb, crate::support::gpu::inference_config());
    emb_sess.set_parameter_packed("embed", &packed);
    let tokens = [0u32, 1234, 4095];
    emb_sess.set_input_u32("tok", &tokens);
    emb_sess.step();
    emb_sess.wait();
    let got = emb_sess.read_output(tokens.len() * k);
    for (row, &tok) in tokens.iter().enumerate() {
        for c in 0..k {
            let want = deq[c * n + tok as usize];
            let actual = got[row * k + c];
            assert!(
                (actual - want).abs() <= 1e-6,
                "tok={tok} c={c}: got {actual} want {want}"
            );
        }
    }

    // 2. Tied `embedding_q8 -> matmul -> argmax_inner` fuses into Q8Bitplane*
    //    and returns the exact same token as full logits argmax.
    let mut g_logits = Graph::new();
    let t0 = g_logits.input_u32("tok", &[1]);
    let w0 = g_logits.parameter_q8("embed", &[k, n]);
    let h0 = g_logits.embedding_q8(t0, w0);
    let y0 = g_logits.matmul(h0, w0);
    g_logits.set_outputs(vec![y0]);
    let (mut base_sess, _) = meganeura::build(&g_logits, crate::support::gpu::inference_config());
    base_sess.set_parameter_packed("embed", &packed);

    let mut g_greedy = Graph::new();
    let t1 = g_greedy.input_u32("tok", &[1]);
    let w1 = g_greedy.parameter_q8("embed", &[k, n]);
    let h1 = g_greedy.embedding_q8(t1, w1);
    let y1 = g_greedy.matmul(h1, w1);
    let best = g_greedy.argmax_inner(y1);
    g_greedy.set_outputs(vec![best]);
    let (mut greedy_sess, _) = meganeura::build(&g_greedy, crate::support::gpu::inference_config());
    assert!(
        greedy_sess
            .plan()
            .dispatches
            .iter()
            .any(|d| d.shader == meganeura::compile::ShaderEntry::Q8BitplaneStage1),
        "expected tied embedding_q8 + matmul + argmax_inner to fuse"
    );
    greedy_sess.set_parameter_packed("embed", &packed);

    for tok in [7u32, 2048, 4095] {
        base_sess.set_input_u32("tok", &[tok]);
        base_sess.step();
        base_sess.wait();
        let logits = base_sess.read_output(n);
        let base_idx = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;

        greedy_sess.set_input_u32("tok", &[tok]);
        greedy_sess.step();
        greedy_sess.wait();
        let greedy_idx = greedy_sess.read_output(1)[0] as usize;
        assert_eq!(greedy_idx, base_idx, "tok={tok}: tied greedy head mismatch");
    }
}
