// K-split GEMV for M=1 against a GGML Q4_0 weight, with the activation row
// quantized to Q8_1 so the inner product uses packed integer arithmetic
// instead of f32 multiply-add. Where the device reports
// `shader_integer_dot_product` the four-byte dot products are the hardware
// `dot4I8Packed` (DP4A); otherwise the exact scalar expansion runs.
//
// The arithmetic is llama.cpp's `vec_dot_q4_0_q8_1`. A Q4_0 block stores
// `value = d4 * (q - 8)` for a nibble `q`, and a Q8_1 block stores int8
// quants with `d8` and `s8 = d8 * sum(q8)`. Over one block:
//
//     sum_i (q4_i - 8) * d4 * q8_i * d8
//   = d4 * (d8 * sum_i(q4_i * q8_i) - 8 * s8)
//
// so the whole 32-element block reduces to eight integer dot products and
// one correction term. `sum_i(q4_i * q8_i)` is exact in i32: the operands
// are bounded by 15 and 127, and 32 such products cannot overflow.
//
// GGML's split-nibble layout is what makes this work. One 4-byte word of
// `qs` holds eight nibbles: four low ones for elements 4i..4i+3 and four
// high ones for elements 16+4i..16+4i+3. Masking gives two int8x4 vectors of
// *consecutive* elements, each of which pairs with one word of the Q8_1
// quants. Meganeura's own Q4, which pairs neighbouring elements in a byte,
// could not feed this without a shuffle.
//
// The activation is quantized in the kernel rather than in a dispatch of its
// own. Each workgroup covers four output columns and every thread takes
// whole 32-element blocks, so a block is quantized once per workgroup and
// reused across its four columns; no workgroup memory and no barrier are
// needed for it. That repeats the work across workgroups the way the
// RmsNorm-fused GEMV repeats its prologue, and for the same reason: the
// activation is a few kilobytes that every workgroup is reading at once.
//
// A dispatch with `prequant_a` set binds Q8_1 records instead, written once
// by `quantize_q8_1.wgsl` or `rmsnorm_quantize_q8_1.wgsl` for every reader of
// the row. The block load then reads `d8`, `s8` and the quants from
// `matrix_a`, and nothing is quantized here.
//
// When a source RmsNorm folds in, the prologue computes `inv_rms` from the
// *unnormalized* row and `a_val` applies the scale on the way to the
// quantizer, so the integer arithmetic sees exactly the row the unfused
// path would have quantized.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    eps_bits: u32,
}

var<storage> matrix_a: array<$MATRIX_A_TYPE>;
$NORM_DECL
var<storage> matrix_b: array<u32>;
var<storage, read_write> matrix_c: array<vec4<f32>>;
$ADDEND_DECL
var<uniform> params: Params;
// Workgroup width; see `matmul_gemv.wgsl`.
const LANES: u32 = $LANESu;

var<workgroup> reduce_buf: array<vec4<f32>, LANES>;

$PACKED_DOT_HELPER

$A_FN_DECL

$WEIGHT_HELPERS

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>$SUBGROUP_ARGS) {
    let col4 = wgid.x;
    let lane = lid.x;
    let n_v4 = params.n / 4u;
    let k = params.k;
$NORM_PROLOGUE
    if col4 >= n_v4 { return; }
    let blocks = k / 32u;

    var acc = vec4<f32>(0.0);
    var blk = lane;
    loop {
        if blk >= blocks { break; }

$LOAD_A_BLOCK

        // Four columns share the quantized block.
        let col = col4 * 4u;
        for (var c = 0u; c < 4u; c++) {
            let byte_base = ((col + c) * blocks + blk) * 18u;
            var sumi = 0;
            for (var i = 0u; i < 4u; i++) {
                let vi = q40_nibbles(byte_base, i);
                // Low nibbles are elements 4i..4i+3, high nibbles are
                // 16+4i..16+4i+3, so they pair with quant words i and 4+i.
                sumi += dot_q4_q8_packed(vi & 0x0F0F0F0Fu, u[i]);
                sumi += dot_q4_q8_packed((vi >> 4u) & 0x0F0F0F0Fu, u[4u + i]);
            }
            acc[c] += q40_scale(byte_base) * (d8 * f32(sumi) - 8.0 * s8);
        }
        blk += LANES;
    }

$REDUCTION
    if lane == 0u {
        matrix_c[col4] = $TOTAL$ADDEND;
    }
}
