// Fused RmsNorm + Q8_1 quantization: [M, K] f32 + [K] weight -> [M, (K/32) * 10] u32.
// One 256-thread workgroup per row computes `inv_rms` once and writes each
// 32-element normalized block directly as a 10-u32 Q8_1 record, avoiding both
// the intermediate f32 buffer and redundant per-workgroup norm/quantization
// across sibling integer-dot GEMV consumers (e.g. Q/K/V, gate/up, lm_head).
struct Params {
    m: u32,
    k: u32,
    eps_bits: u32,
    _pad: u32,
}

var<storage> src: array<f32>;
var<storage> weight: array<f32>;
var<storage, read_write> dst: array<u32>;
var<uniform> params: Params;

var<workgroup> red: array<f32, 256>;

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
    for (var i = tid; i < k; i += 256u) {
        let v = src[row_base + i];
        sum_sq += v * v;
    }
    red[tid] = sum_sq;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if tid < stride {
            red[tid] += red[tid + stride];
        }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(red[0] / f32(k) + bitcast<f32>(params.eps_bits));

    let blocks = k / 32u;
    for (var blk = tid; blk < blocks; blk += 256u) {
        let abase = blk * 32u;
        var vals: array<f32, 32>;
        var amax = 0.0;
        for (var i = 0u; i < 32u; i++) {
            let v = src[row_base + abase + i] * inv_rms * weight[abase + i];
            vals[i] = v;
            amax = max(amax, abs(v));
        }
        let d8 = amax / 127.0;
        let inv = select(0.0, 1.0 / d8, amax > 0.0);
        let out_base = (row * blocks + blk) * 10u;
        var qsum = 0;
        for (var j = 0u; j < 8u; j++) {
            var word = 0u;
            for (var b = 0u; b < 4u; b++) {
                let q = clamp(i32(round(vals[j * 4u + b] * inv)), -127, 127);
                qsum += q;
                word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
            }
            dst[out_base + 2u + j] = word;
        }
        dst[out_base] = bitcast<u32>(d8);
        dst[out_base + 1u] = bitcast<u32>(d8 * f32(qsum));
    }
}
