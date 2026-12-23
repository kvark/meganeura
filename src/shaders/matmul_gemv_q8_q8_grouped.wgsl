// Share each K32 activation quantization across several vec4 output groups.
// Only the first contiguous lane group packs A. All groups reach the barriers,
// including inactive output/K tails; each group reduces its own F32 dot sum.
// The single-column-group kernel keeps its existing barrier-free quantizer.
// With `prequant_a` the activation arrives as Q8_1 records: every lane loads
// its block from `matrix_a`, and the packing, its workgroup memory and both
// barriers drop out.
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
const LANES: u32 = $LANESu;
const GROUPS: u32 = $COLUMN_GROUPSu;
$GROUPED_A_SHARED_DECL
var<workgroup> reduce_buf: array<vec4<f32>, LANES * GROUPS>;

$PACKED_DOT_HELPER
$A_FN_DECL

@compute @workgroup_size(LANES * GROUPS)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let column_group = lid.x / LANES;
    let lane = lid.x % LANES;
    let col4 = wgid.x * GROUPS + column_group;
    let n_v4 = params.n / 4u;
    let k = params.k;
$NORM_PROLOGUE
    let blocks = k / 32u;
    var acc = vec4<f32>(0.0);
    var tile = 0u;
    loop {
        if tile >= blocks { break; }
        let blk = tile + lane;
$GROUPED_A_LOAD
        if col4 < n_v4 && blk < blocks {
$GROUPED_A_FETCH
            let col = col4 * 4u;
            for (var c = 0u; c < 4u; c++) {
                let base = ((col + c) * blocks + blk) * 9u;
                var sumi = 0;
                for (var j = 0u; j < 8u; j++) {
                    sumi += dot_q8_q8_packed(matrix_b[base + 1u + j], u[j]);
                }
                acc[c] += unpack2x16float(matrix_b[base] & 0xFFFFu).x * (d8 * f32(sumi));
            }
        }
$GROUPED_A_BARRIER
        tile += LANES;
    }
$REDUCTION
    if lane == 0u && col4 < n_v4 {
        matrix_c[col4] = $TOTAL$ADDEND;
    }
}
