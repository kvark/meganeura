// Fused RmsNorm + Q8_1 quantization: [M, K] f32 + [K] weight -> [M, (K/32) * 10] u32
// records, laid out as `quantize_q8_1.wgsl` describes.
//
// Replaces a plain RmsNorm whose normalized rows only integer-dot consumers
// with a pre-quantized path read: a Q4_0 or Q8 GEMV too wide to fold its norm
// (a vocabulary head, a 12288-wide gate/up product), a fused-add GEMV, or a
// SmallBatchIntDot. The norms of narrower Q/K/V and gate/up GEMVs are folded
// into those GEMVs before this kernel is chosen and never reach it.
//
// The norm repeats the generated RmsNorm (`rmsnorm_kernel` in compile.rs)
// step for step: 256 lanes stride the row, a pairwise tree adds them, and an
// element is `(src * inverseSqrt(sum_sq * inv_k + eps)) * weight`, where
// `inv_k` is the f32 `1 / K` the host computes for that kernel's constant.
// A row shorter than 256 leaves its upper lanes at zero; the tree adds them
// without changing the sum of the generated kernel's narrower tree.
struct Params {
    m: u32,
    k: u32,
    eps_bits: u32,
    inv_k_bits: u32,
}

var<storage> src: array<f32>;
var<storage> weight: array<f32>;
var<storage, read_write> dst: array<u32>;
var<uniform> params: Params;

var<workgroup> red: array<f32, 256>;

// One workgroup per row. Dispatch: [M, 1, 1]
@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wgid.x;
    let tid = lid.x;
    let k = params.k;
    if row >= params.m {
        return;
    }

    let row_base = row * k;
    var sum_sq = 0.0;
    var col = tid;
    loop {
        if col >= k { break; }
        let v = src[row_base + col];
        let sq = v * v;
        sum_sq += sq;
        col += 256u;
    }
    red[tid] = sum_sq;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if stride == 0u { break; }
        if tid < stride {
            red[tid] += red[tid + stride];
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    // A product by the host's reciprocal, as in the generated kernel: a
    // division by `f32(k)` rounds differently when K is not a power of two.
    let mean_sq = red[0] * bitcast<f32>(params.inv_k_bits);
    let inv_rms = inverseSqrt(mean_sq + bitcast<f32>(params.eps_bits));

    let blocks = k / 32u;
    var blk = tid;
    loop {
        if blk >= blocks { break; }
        let abase = blk * 32u;
        var vals: array<f32, 32>;
        for (var i = 0u; i < 32u; i++) {
            let at = abase + i;
            let scaled = src[row_base + at] * inv_rms;
            vals[i] = scaled * weight[at];
        }
        let out_base = (row * blocks + blk) * 10u;
$Q8_1_QUANTIZE_BLOCK
        dst[out_base] = bitcast<u32>(d8);
        dst[out_base + 1u] = bitcast<u32>(d8 * f32(qsum));
        blk += 256u;
    }
}
