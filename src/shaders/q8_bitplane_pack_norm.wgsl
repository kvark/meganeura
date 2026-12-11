// Stage 0 of the 2-stage Q8 bit-plane vocab head: quantize the [1, K] f32
// activation row once into Q8_1 (`packed_a`: 10 u32s/block = 8 quant words +
// bitcast(d8) + bitcast(f32(qsum))), compute exact ||x_q8||_2, and initialize
// global pruning state `g_state` ([0]=max_lo ordered i32, [1]=surv_count,
// [2]=bitcast(x_norm)).

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> source: array<f32>;
var<storage, read_write> packed_a: array<u32>;
var<storage, read_write> g_state: array<atomic<i32>>;
var<uniform> params: Params;

var<workgroup> wg_max: array<f32, 256>;
var<workgroup> wg_q: array<i32, 256>;
var<workgroup> wg_sum: array<i32, 256>;
var<workgroup> wg_scale: array<f32, 256>;
var<workgroup> wg_ssq: array<f32, 256>;
var<workgroup> wg_nz: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32) {
    let blocks = params.k / 32u;
    let grp = tid / 32u;
    let lane = tid % 32u;
    let bbase = grp * 32u;
    var local_scale = 0.0;
    var local_ssq = 0.0;
    var local_nz = 0u;

    var tile = 0u;
    loop {
        if tile >= blocks { break; }
        let blk = tile + grp;
        var val = 0.0;
        if blk < blocks {
            val = source[blk * 32u + lane];
        }
        wg_max[bbase + lane] = abs(val);
        workgroupBarrier();
        if lane < 16u { wg_max[bbase + lane] = max(wg_max[bbase + lane], wg_max[bbase + lane + 16u]); }
        workgroupBarrier();
        if lane < 8u { wg_max[bbase + lane] = max(wg_max[bbase + lane], wg_max[bbase + lane + 8u]); }
        workgroupBarrier();
        if lane < 4u { wg_max[bbase + lane] = max(wg_max[bbase + lane], wg_max[bbase + lane + 4u]); }
        workgroupBarrier();
        if lane < 2u { wg_max[bbase + lane] = max(wg_max[bbase + lane], wg_max[bbase + lane + 2u]); }
        workgroupBarrier();
        let amax = max(wg_max[bbase], wg_max[bbase + 1u]);
        let d8 = amax / 127.0;
        let inv = select(0.0, 1.0 / d8, amax > 0.0);
        let q = clamp(i32(round(val * inv)), -127, 127);
        wg_q[bbase + lane] = q;
        wg_sum[bbase + lane] = q;
        if blk < blocks {
            let ax = abs(d8 * f32(q));
            if ax > 0.0 {
                if ax > local_scale {
                    let r = local_scale / ax;
                    local_ssq = local_ssq * (r * r) + 1.0;
                    local_scale = ax;
                } else {
                    let r = ax / local_scale;
                    local_ssq += r * r;
                }
            } else if amax > 0.0 {
                // Subnormal underflow in `d8 * f32(q)` on a nonzero block.
                local_nz = 1u;
            }
        }
        workgroupBarrier();
        if lane < 16u { wg_sum[bbase + lane] += wg_sum[bbase + lane + 16u]; }
        workgroupBarrier();
        if lane < 8u { wg_sum[bbase + lane] += wg_sum[bbase + lane + 8u]; }
        workgroupBarrier();
        if lane < 4u { wg_sum[bbase + lane] += wg_sum[bbase + lane + 4u]; }
        workgroupBarrier();
        if lane < 2u { wg_sum[bbase + lane] += wg_sum[bbase + lane + 2u]; }
        workgroupBarrier();
        if blk < blocks {
            let pbase = blk * 10u;
            if lane == 0u {
                let qsum = wg_sum[bbase] + wg_sum[bbase + 1u];
                packed_a[pbase + 8u] = bitcast<u32>(d8);
                packed_a[pbase + 9u] = bitcast<u32>(f32(qsum));
            }
            if lane < 8u {
                let i = bbase + lane * 4u;
                packed_a[pbase + lane] = (bitcast<u32>(wg_q[i]) & 0xFFu)
                    | ((bitcast<u32>(wg_q[i + 1u]) & 0xFFu) << 8u)
                    | ((bitcast<u32>(wg_q[i + 2u]) & 0xFFu) << 16u)
                    | ((bitcast<u32>(wg_q[i + 3u]) & 0xFFu) << 24u);
            }
        }
        workgroupBarrier();
        tile += 8u;
    }

    wg_scale[tid] = local_scale;
    wg_ssq[tid] = local_ssq;
    wg_nz[tid] = local_nz;
    workgroupBarrier();
    var s = 128u;
    loop {
        if s == 0u { break; }
        if tid < s {
            let s1 = wg_scale[tid];
            let s2 = wg_scale[tid + s];
            let smax = max(s1, s2);
            if smax > 0.0 {
                let r1 = s1 / smax;
                let r2 = s2 / smax;
                wg_scale[tid] = smax;
                wg_ssq[tid] = wg_ssq[tid] * (r1 * r1) + wg_ssq[tid + s] * (r2 * r2);
            }
            wg_nz[tid] |= wg_nz[tid + s];
        }
        workgroupBarrier();
        s >>= 1u;
    }
    if tid == 0u {
        let pos_inf = bitcast<f32>(0x7F800000u);
        let raw_norm = wg_scale[0] * sqrt(wg_ssq[0]);
        // Pure bit check (immune to fast-math): catch NaN, +/-inf, or
        // underflow-to-zero on a nonzero input, and emit +inf so Stage 1
        // bounds stay conservative and Stage 2 evaluates every tile.
        let mag = bitcast<u32>(raw_norm) & 0x7FFFFFFFu;
        let bad_norm = mag >= 0x7F800000u || (mag == 0u && wg_nz[0] != 0u);
        let x_norm = select(raw_norm, pos_inf, bad_norm);
        // float_to_ordered(-inf) = bitcast<i32>(0xFF800000u) ^ 0x7FFFFFFF = -2139095041.
        atomicStore(&g_state[0], -2139095041);
        atomicStore(&g_state[1], 0);
        atomicStore(&g_state[2], bitcast<i32>(x_norm));
    }
}
