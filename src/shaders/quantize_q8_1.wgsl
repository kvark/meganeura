// Quantize [M, K] f32 activations into compact Q8_1 blocks ([M, (K/32) * 10] u32).
// Each 32-element block stores 10 u32 words:
//   word[0]    = bitcast<u32>(d8)          (f32 scale = amax / 127.0)
//   word[1]    = bitcast<u32>(s8)          (f32 weighted sum = d8 * f32(sum(q)))
//   word[2..10] = 8 packed i8x4 words      (signed int8 quants in [-127, 127])
// Bit-for-bit identical to the inline Q8_1 quantizer in matmul_gemv_*_q8.wgsl.
struct Params {
    m: u32,
    k: u32,
    _pad0: u32,
    _pad1: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> dst: array<u32>;
var<uniform> params: Params;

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
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) {
        amax = max(amax, abs(src[abase + i]));
    }
    let d8 = amax / 127.0;
    let inv = select(0.0, 1.0 / d8, amax > 0.0);

    let out_base = (row * blocks + blk) * 10u;
    var qsum = 0;
    for (var j = 0u; j < 8u; j++) {
        var word = 0u;
        for (var b = 0u; b < 4u; b++) {
            let q = clamp(i32(round(src[abase + j * 4u + b] * inv)), -127, 127);
            qsum += q;
            word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
        }
        dst[out_base + 2u + j] = word;
    }
    dst[out_base] = bitcast<u32>(d8);
    dst[out_base + 1u] = bitcast<u32>(d8 * f32(qsum));
}
