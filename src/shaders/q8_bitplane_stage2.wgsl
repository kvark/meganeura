// Stage 2 of the 2-stage Q8 bit-plane vocab head: skips any 16-row tile whose
// upper bound `tile_hi[tile_id]` falls below the global lower bound `max_lo`.
// Surviving tiles combine `hi_plane` and `lo_plane` in exact i32 arithmetic
// (`16 * sumi_hi + sumi_lo - 128 * qsum == dot(q8_w, q8_a)`) to match standard
// `vec_dot_q8_0_q8_1` without duplicating the Q8 weight tensor.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> packed_a: array<u32>;
var<storage> hi_plane: array<u32>;
var<storage> lo_plane: array<u32>;
var<storage> tile_hi: array<f32>;
var<storage, read_write> g_state: array<atomic<i32>>;
var<storage, read_write> surv_out: array<u32>;
var<uniform> params: Params;

const LANES: u32 = 32u;
const GROUPS: u32 = 4u;
var<workgroup> red: array<vec4<f32>, LANES * GROUPS>;
var<workgroup> wg_best_v: array<f32, GROUPS>;
var<workgroup> wg_best_i: array<u32, GROUPS>;
var<workgroup> wg_skip: u32;

$PACKED_DOT_HELPER
$NIBBLE4_DOT_HELPER

fn ordered_to_float(o: i32) -> f32 {
    return bitcast<f32>(select(o ^ 0x7FFFFFFF, o, o >= 0));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tile_id = wgid.x;
    if lid.x == 0u {
        let max_lo = ordered_to_float(atomicLoad(&g_state[0]));
        let th = tile_hi[tile_id];
        let th_nan = (bitcast<u32>(th) & 0x7FFFFFFFu) > 0x7F800000u;
        let lo_nan = (bitcast<u32>(max_lo) & 0x7FFFFFFFu) > 0x7F800000u;
        wg_skip = select(0u, 1u, !th_nan && !lo_nan && th < max_lo);
    }
    if workgroupUniformLoad(&wg_skip) != 0u { return; }

    let grp = lid.x / LANES;
    let lane = lid.x % LANES;
    let col4 = tile_id * GROUPS + grp;
    let n_v4 = params.n / 4u;
    let blocks = params.k / 32u;

    var acc = vec4<f32>(0.0);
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
                let bl = ((col + c) * blocks + blk) * 4u;
                let dw = unpack2x16float(hi_plane[bh] & 0xFFFFu).x;
                let sumi_hi = dot_nibble4_block(
                    hi_plane[bh + 1u], hi_plane[bh + 2u], hi_plane[bh + 3u], hi_plane[bh + 4u], u,
                );
                let sumi_lo = dot_nibble4_block(
                    lo_plane[bl + 0u], lo_plane[bl + 1u], lo_plane[bl + 2u], lo_plane[bl + 3u], u,
                );
                let sumi = 16 * sumi_hi + sumi_lo - 128 * qsum;
                acc[c] += dw * (d8 * f32(sumi));
            }
            blk += LANES;
        }
    }

    red[lid.x] = acc;
    workgroupBarrier();
    if lane < 16u { red[lid.x] += red[lid.x + 16u]; } workgroupBarrier();
    if lane < 8u { red[lid.x] += red[lid.x + 8u]; } workgroupBarrier();
    if lane < 4u { red[lid.x] += red[lid.x + 4u]; } workgroupBarrier();
    if lane < 2u { red[lid.x] += red[lid.x + 2u]; } workgroupBarrier();

    if lane == 0u {
        var bv = bitcast<f32>(0xFF800000u);
        var bi = 0xFFFFFFFFu;
        if col4 < n_v4 {
            let exact = red[lid.x] + red[lid.x + 1u];
            let col = col4 * 4u;
            for (var c = 0u; c < 4u; c++) {
                let v = exact[c];
                let idx = col + c;
                if v > bv || (v == bv && idx < bi) {
                    bv = v;
                    bi = idx;
                }
            }
        }
        wg_best_v[grp] = bv;
        wg_best_i[grp] = bi;
    }
    workgroupBarrier();
    if lid.x == 0u {
        var bv = wg_best_v[0];
        var bi = wg_best_i[0];
        for (var g = 1u; g < 4u; g++) {
            if wg_best_v[g] > bv || (wg_best_v[g] == bv && wg_best_i[g] < bi) {
                bv = wg_best_v[g];
                bi = wg_best_i[g];
            }
        }
        let slot = u32(atomicAdd(&g_state[1], 1));
        surv_out[slot * 2u] = bi;
        surv_out[slot * 2u + 1u] = bitcast<u32>(bv);
    }
}
