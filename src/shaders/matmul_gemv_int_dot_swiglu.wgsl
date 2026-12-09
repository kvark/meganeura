// Fused Gate+Up dual K-split GEMV + SwiGLU for M=1 against a horizontally
// concatenated GGML Q4_0 weight `[K, 2*half_n]`, where columns `0..half_n`
// hold `gate` and columns `half_n..2*half_n` hold `up`.
//
// Each workgroup quantizes each 32-element activation block once into
// registers, accumulates paired gate and up vec4s, reduces both through one
// shared `reduce_buf` (separated by a barrier), and writes `silu(gate) * up`
// directly to `matrix_c[col4]`.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    eps_bits: u32,
}

var<storage> matrix_a: array<f32>;
$NORM_DECL
var<storage> matrix_b: array<u32>;
var<storage, read_write> matrix_c: array<vec4<f32>>;
var<uniform> params: Params;
const LANES: u32 = $LANESu;

var<workgroup> reduce_buf: array<vec4<f32>, LANES>;

$PACKED_DOT_HELPER
$A_FN_DECL
$WEIGHT_HELPERS

fn q40_col_dot(col: u32, blocks: u32, blk: u32, d8: f32, s8: f32, u: array<u32, 8>) -> f32 {
    let byte_base = (col * blocks + blk) * 18u;
    var sumi = 0;
    for (var i = 0u; i < 4u; i++) {
        let vi = q40_nibbles(byte_base, i);
        sumi += dot_q4_q8_packed(vi & 0x0F0F0F0Fu, u[i]);
        sumi += dot_q4_q8_packed((vi >> 4u) & 0x0F0F0F0Fu, u[4u + i]);
    }
    return q40_scale(byte_base) * (d8 * f32(sumi) - 8.0 * s8);
}

@compute @workgroup_size(LANES)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>$SUBGROUP_ARGS) {
    let col4 = wgid.x;
    let lane = lid.x;
    let half_n = params.n / 2u;
    let half_v4 = half_n / 4u;
    let k = params.k;
$NORM_PROLOGUE
    if col4 >= half_v4 { return; }
    let blocks = k / 32u;

    var acc_gate = vec4<f32>(0.0);
    var acc_up = vec4<f32>(0.0);
    var blk = lane;
    loop {
        if blk >= blocks { break; }

        let abase = blk * 32u;
        var amax = 0.0;
        for (var i = 0u; i < 32u; i++) {
            amax = max(amax, abs(a_val(abase + i)));
        }
        let d8 = amax / 127.0;
        let inv = select(0.0, 1.0 / d8, amax > 0.0);
        var u: array<u32, 8>;
        var qsum = 0;
        for (var j = 0u; j < 8u; j++) {
            var word = 0u;
            for (var b = 0u; b < 4u; b++) {
                let q = clamp(i32(round(a_val(abase + j * 4u + b) * inv)), -127, 127);
                qsum += q;
                word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
            }
            u[j] = word;
        }
        let s8 = d8 * f32(qsum);

        let col = col4 * 4u;
        for (var c = 0u; c < 4u; c++) {
            acc_gate[c] += q40_col_dot(col + c, blocks, blk, d8, s8, u);
            acc_up[c] += q40_col_dot(half_n + col + c, blocks, blk, d8, s8, u);
        }
        blk += LANES;
    }

    var gate = vec4<f32>(0.0);
    {
        let acc = acc_gate;
$REDUCTION
        if lane == 0u {
            gate = $TOTAL;
        }
    }
    workgroupBarrier();
    {
        let acc = acc_up;
$REDUCTION
        if lane == 0u {
            let up = $TOTAL;
            let sig = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-gate));
            matrix_c[col4] = gate * sig * up;
        }
    }
}
