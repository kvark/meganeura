// Stage 1 of the 2-stage Q8 bit-plane vocab head: streams ONLY the 4-bit
// high plane (`hi_plane`: 5 u32s/block = 20 bytes/block, 55.6% of Q8_0 DRAM),
// computes exact Cauchy-Schwarz bounds [approx - rho*||x||_2, approx + rho*||x||_2]
// per 16-row tile, stores `tile_hi[tile_id]`, and raises the global lower
// bound `g_state[0]` via ordered-int32 atomicMax.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> packed_a: array<u32>;
var<storage> hi_plane: array<u32>;
var<storage> rho: array<f32>;
var<storage, read_write> tile_hi: array<f32>;
var<storage, read_write> g_state: array<atomic<i32>>;
var<uniform> params: Params;

const LANES: u32 = 32u;
const GROUPS: u32 = 4u;
var<workgroup> red: array<vec4<f32>, LANES * GROUPS>;
var<workgroup> red_abs: array<vec4<f32>, LANES * GROUPS>;
var<workgroup> wg_hi: array<f32, GROUPS>;
var<workgroup> wg_lo: array<f32, GROUPS>;

$PACKED_DOT_HELPER
$NIBBLE4_DOT_HELPER

fn float_to_ordered(f: f32) -> i32 {
    let i = bitcast<i32>(f);
    return select(i ^ 0x7FFFFFFF, i, i >= 0);
}

fn is_nan_bits(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let grp = lid.x / LANES;
    let lane = lid.x % LANES;
    let tile_id = wgid.x;
    let col4 = tile_id * GROUPS + grp;
    let n_v4 = params.n / 4u;
    let blocks = params.k / 32u;

    var acc = vec4<f32>(0.0);
    var abs_acc = vec4<f32>(0.0);
    if col4 < n_v4 {
        var blk = lane;
        loop {
            if blk >= blocks { break; }
            let pbase = blk * 10u;
            var u: array<u32, 8>;
            for (var j = 0u; j < 8u; j++) { u[j] = packed_a[pbase + j]; }
            let d8 = bitcast<f32>(packed_a[pbase + 8u]);
            let qsum = i32(bitcast<f32>(packed_a[pbase + 9u]));
            let col = col4 * 4u;
            for (var c = 0u; c < 4u; c++) {
                let bh = ((col + c) * blocks + blk) * 5u;
                let dw = unpack2x16float(hi_plane[bh] & 0xFFFFu).x;
                let sumi_hi = dot_nibble4_block(
                    hi_plane[bh + 1u], hi_plane[bh + 2u], hi_plane[bh + 3u], hi_plane[bh + 4u], u,
                );
                // Exact i32 high-plane dot product (matches Stage 2 when rho == 0).
                let term = dw * (d8 * f32(16 * sumi_hi - 120 * qsum));
                acc[c] += term;
                abs_acc[c] += abs(term);
            }
            blk += LANES;
        }
    }

    red[lid.x] = acc;
    red_abs[lid.x] = abs_acc;
    workgroupBarrier();
    if lane < 16u { red[lid.x] += red[lid.x + 16u]; red_abs[lid.x] += red_abs[lid.x + 16u]; } workgroupBarrier();
    if lane < 8u { red[lid.x] += red[lid.x + 8u]; red_abs[lid.x] += red_abs[lid.x + 8u]; } workgroupBarrier();
    if lane < 4u { red[lid.x] += red[lid.x + 4u]; red_abs[lid.x] += red_abs[lid.x + 4u]; } workgroupBarrier();
    if lane < 2u { red[lid.x] += red[lid.x + 2u]; red_abs[lid.x] += red_abs[lid.x + 2u]; } workgroupBarrier();

    let neg_inf = bitcast<f32>(0xFF800000u);
    let pos_inf = bitcast<f32>(0x7F800000u);
    if lane == 0u {
        var thi = neg_inf;
        var tlo = neg_inf;
        if col4 < n_v4 {
            let approx = red[lid.x] + red[lid.x + 1u];
            let abs_sum = red_abs[lid.x] + red_abs[lid.x + 1u];
            let xn = bitcast<f32>(atomicLoad(&g_state[2]));
            // Conservative floating-point error margin covering block summation,
            // tree reduction, and FMA rounding differences between Stage 1 and
            // Stage 2 (including rho == 0 ties and catastrophic cancellation).
            let fp_scale = f32(blocks + 8u) * 5.0e-7;
            let col = col4 * 4u;
            for (var c = 0u; c < 4u; c++) {
                let raw_rad = rho[col + c] * xn;
                let rad = raw_rad + fp_scale * (abs_sum[c] + raw_rad) + 1.0e-37;
                let c_hi = approx[c] + rad;
                let c_lo = approx[c] - rad;
                let safe_hi = select(c_hi, pos_inf, is_nan_bits(c_hi));
                let safe_lo = select(c_lo, neg_inf, is_nan_bits(c_lo));
                thi = max(thi, safe_hi);
                tlo = max(tlo, safe_lo);
            }
        }
        wg_hi[grp] = thi;
        wg_lo[grp] = tlo;
    }
    workgroupBarrier();
    if lid.x == 0u {
        let th = max(max(wg_hi[0], wg_hi[1]), max(wg_hi[2], wg_hi[3]));
        let tl = max(max(wg_lo[0], wg_lo[1]), max(wg_lo[2], wg_lo[3]));
        tile_hi[tile_id] = select(th, pos_inf, is_nan_bits(th));
        if !is_nan_bits(tl) {
            atomicMax(&g_state[0], float_to_ordered(tl));
        }
    }
}
