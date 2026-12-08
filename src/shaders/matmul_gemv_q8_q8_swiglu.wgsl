// Fused Gate+Up dual K-split GEMV + SwiGLU for M=1 against a horizontally
// concatenated Meganeura Q8 weight `[K, 2*half_n]`, where columns `0..half_n`
// hold `gate` and columns `half_n..2*half_n` hold `up`.
//
// Each workgroup quantizes each 32-element activation block once into
// registers and reuses it across both the four gate columns and the four
// paired up columns, then applies `silu(gate) * up` and writes `vec4<f32>`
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
        for (var j = 0u; j < 8u; j++) {
            var word = 0u;
            for (var b = 0u; b < 4u; b++) {
                let q = clamp(i32(round(a_val(abase + j * 4u + b) * inv)), -127, 127);
                word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
            }
            u[j] = word;
        }

        let col = col4 * 4u;
        for (var c = 0u; c < 4u; c++) {
            let gb = ((col + c) * blocks + blk) * 9u;
            var sumi_g = 0;
            for (var j = 0u; j < 8u; j++) {
                sumi_g += dot_q8_q8_packed(matrix_b[gb + 1u + j], u[j]);
            }
            acc_gate[c] += unpack2x16float(matrix_b[gb] & 0xFFFFu).x * (d8 * f32(sumi_g));

            let ub = ((half_n + col + c) * blocks + blk) * 9u;
            var sumi_u = 0;
            for (var j = 0u; j < 8u; j++) {
                sumi_u += dot_q8_q8_packed(matrix_b[ub + 1u + j], u[j]);
            }
            acc_up[c] += unpack2x16float(matrix_b[ub] & 0xFFFFu).x * (d8 * f32(sumi_u));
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
