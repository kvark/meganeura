// Quantize [M, K] f32 activations into Q8_1 records ([M, (K/32) * 10] u32).
// Each 32-element block stores 10 u32 words:
//   word[0]     = bitcast<u32>(d8)   (f32 scale, amax / 127.0)
//   word[1]     = bitcast<u32>(s8)   (f32 d8 * f32(sum(q)), which removes the
//                                     Q4_0 bias and the K-quant minimum)
//   word[2..10] = 8 packed i8x4 words (int8 quants in [-127, 127])
// The block arithmetic is `q8_1_quantize_block.wgsl`, the fragment the inline
// quantizers of the integer-dot kernels paste as well, so a record holds the
// values an inline kernel would compute from the same f32 block.
struct Params {
    m: u32,
    k: u32,
    _pad0: u32,
    _pad1: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> dst: array<u32>;
var<uniform> params: Params;

// One block per thread. Dispatch: [ceil(K / 32 / 64), M, 1]
@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wgid.y;
    let blk = wgid.x * 64u + lid.x;
    let k = params.k;
    let blocks = k / 32u;
    if row >= params.m || blk >= blocks {
        return;
    }

    let abase = row * k + blk * 32u;
    let out_base = (row * blocks + blk) * 10u;
$Q8_1_QUANTIZE_BLOCK
    dst[out_base] = bitcast<u32>(d8);
    dst[out_base + 1u] = bitcast<u32>(d8 * f32(qsum));
}
