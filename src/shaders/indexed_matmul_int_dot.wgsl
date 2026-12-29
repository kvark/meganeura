// Indexed expert matmul (`mul_mat_id`) with shared Q8_1 activation packing and
// integer dot products for block-quantized weights (Q4_0, Q8_0, Q4_K, Q5_K,
// Q6_K, Q3_K). Each workgroup computes `GROUPS` groups of four output columns
// for one active (token, slot) `ts = wgid.y`, quantizing each K-tile of
// `matrix_a` once into workgroup memory and sharing it across all `GROUPS * 4`
// columns.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    n_expert: u32,
    num_active: u32,
    per_slot_input: u32,
    _pad1: u32,
    _pad2: u32,
}

var<storage> matrix_a: array<f32>;
var<storage> matrix_b: array<u32>;
var<storage> ids: array<u32>;
var<storage, read_write> matrix_c: array<f32>;
var<uniform> params: Params;

const LANES: u32 = $LANESu;
const GROUPS: u32 = $COLUMN_GROUPSu;
const BLOCK_DOT_READS_SUM: bool = $READS_SUM;
var<workgroup> a_scale: array<f32, LANES>;
var<workgroup> a_sum: array<f32, LANES>;
var<workgroup> a_quant: array<u32, 8u * LANES>;
var<workgroup> reduce_buf: array<vec4<f32>, LANES * GROUPS>;

$PACKED_DOT_HELPER
$WEIGHT_HELPERS

@compute @workgroup_size(LANES * GROUPS)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ts = wgid.y;
    if ts >= params.m { return; }

    let column_group = lid.x / LANES;
    let lane = lid.x % LANES;
    let col = (wgid.x * GROUPS + column_group) * 4u;
    let a_row = select(ts / params.num_active, ts, params.per_slot_input != 0u);
    let a_row_base = a_row * params.k;
    let expert = ids[ts];
    let b_row_base = expert * params.n_expert;
    let blocks = params.k / 32u;

    var acc = vec4<f32>(0.0);
    var tile = 0u;
    loop {
        if tile >= blocks { break; }
        let blk = tile + lane;
        if column_group == 0u && blk < blocks {
            let abase = a_row_base + blk * 32u;
            var amax = 0.0;
            for (var i = 0u; i < 32u; i++) {
                amax = max(amax, abs(matrix_a[abase + i]));
            }
            let d8 = amax / 127.0;
            let inv = select(0.0, 1.0 / d8, amax > 0.0);
            var qsum = 0;
            for (var j = 0u; j < 8u; j++) {
                var word = 0u;
                for (var b = 0u; b < 4u; b++) {
                    let q = clamp(i32(round(matrix_a[abase + j * 4u + b] * inv)), -127, 127);
                    qsum += q;
                    word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
                }
                a_quant[j * LANES + lane] = word;
            }
            a_scale[lane] = d8;
            if BLOCK_DOT_READS_SUM {
                a_sum[lane] = d8 * f32(qsum);
            }
        }
        workgroupBarrier();
        if col < params.n_expert && blk < blocks {
            let d8 = a_scale[lane];
            let s8 = a_sum[lane];
            var u: array<u32, 8>;
            for (var j = 0u; j < 8u; j++) {
                u[j] = a_quant[j * LANES + lane];
            }
            for (var c = 0u; c < 4u; c++) {
                if col + c < params.n_expert {
                    acc[c] += $BLOCK_DOT(b_row_base + col + c, blk, &u, d8, s8);
                }
            }
        }
        workgroupBarrier();
        tile += LANES;
    }
$REDUCTION
    if lane == 0u && col < params.n_expert {
        let total = $TOTAL;
        let c_base = ts * params.n_expert + col;
        for (var c = 0u; c < 4u; c++) {
            if col + c < params.n_expert {
                matrix_c[c_base + c] = total[c];
            }
        }
    }
}
