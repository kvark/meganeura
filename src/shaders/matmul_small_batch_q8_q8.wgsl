// Small-batch (M in 2..=8) Q8_1-activation integer-dot matmul against
// Meganeura Q8 (GGML Q8_0 after host repack) weights.
//
// Each 256-thread workgroup covers COLS=32 output columns with LANES=8 K-block
// lanes (256 K-elements per iteration). On each tile of 8 blocks, the first
// `M * LANES` threads cooperatively quantize all M activation rows into
// workgroup memory (`a_q`, `a_d8`), amortizing activation quantization across
// 32 output columns. Then each thread loads its 9-word Q8 weight block once
// into registers and reuses it across all M rows via `dot_q8_q8_packed` (DP4A
// `dot4I8Packed` where supported, exact scalar expansion otherwise).

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> matrix_a: array<f32>;
var<storage> matrix_b: array<u32>;
var<storage, read_write> matrix_c: array<f32>;
$ADDEND_DECL
var<uniform> params: Params;

const LANES: u32 = 8u;
const COLS: u32 = 32u;
const MAX_M: u32 = 8u;

var<workgroup> a_q: array<u32, MAX_M * LANES * 8u>;
var<workgroup> a_d8: array<f32, MAX_M * LANES>;
var<workgroup> red: array<f32, COLS * LANES>;

$PACKED_DOT_HELPER

@compute @workgroup_size(COLS * LANES)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let col_local = tid / LANES;
    let lane = tid % LANES;
    let col = wgid.x * COLS + col_local;
    let m = params.m;
    let n = params.n;
    let k = params.k;
    let blocks = k / 32u;

    let q_row = tid / LANES;
    let q_lane = tid % LANES;

    var acc: array<f32, MAX_M>;
    for (var r = 0u; r < MAX_M; r++) {
        acc[r] = 0.0;
    }

    var tile = 0u;
    loop {
        if tile >= blocks { break; }
        let q_blk = tile + q_lane;
        if q_row < m && q_blk < blocks {
            let abase = q_row * k + q_blk * 32u;
            var amax = 0.0;
            for (var i = 0u; i < 32u; i++) {
                amax = max(amax, abs(matrix_a[abase + i]));
            }
            let d8 = amax / 127.0;
            let inv = select(0.0, 1.0 / d8, amax > 0.0);
            let slot = q_row * LANES + q_lane;
            for (var j = 0u; j < 8u; j++) {
                var word = 0u;
                for (var b = 0u; b < 4u; b++) {
                    let q = clamp(i32(round(matrix_a[abase + j * 4u + b] * inv)), -127, 127);
                    word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
                }
                a_q[slot * 8u + j] = word;
            }
            a_d8[slot] = d8;
        }
        workgroupBarrier();

        let blk = tile + lane;
        if col < n && blk < blocks {
            let base = (col * blocks + blk) * 9u;
            let dw = unpack2x16float(matrix_b[base] & 0xFFFFu).x;
            let w0 = matrix_b[base + 1u];
            let w1 = matrix_b[base + 2u];
            let w2 = matrix_b[base + 3u];
            let w3 = matrix_b[base + 4u];
            let w4 = matrix_b[base + 5u];
            let w5 = matrix_b[base + 6u];
            let w6 = matrix_b[base + 7u];
            let w7 = matrix_b[base + 8u];
            for (var r = 0u; r < m; r++) {
                let slot = r * LANES + lane;
                let base_q = slot * 8u;
                var sumi = dot_q8_q8_packed(w0, a_q[base_q + 0u])
                    + dot_q8_q8_packed(w1, a_q[base_q + 1u]);
                sumi += dot_q8_q8_packed(w2, a_q[base_q + 2u])
                    + dot_q8_q8_packed(w3, a_q[base_q + 3u]);
                sumi += dot_q8_q8_packed(w4, a_q[base_q + 4u])
                    + dot_q8_q8_packed(w5, a_q[base_q + 5u]);
                sumi += dot_q8_q8_packed(w6, a_q[base_q + 6u])
                    + dot_q8_q8_packed(w7, a_q[base_q + 7u]);
                acc[r] += dw * (a_d8[slot] * f32(sumi));
            }
        }
        workgroupBarrier();
        tile += LANES;
    }

    for (var r = 0u; r < m; r++) {
        red[tid] = acc[r];
        workgroupBarrier();
        if lane < 4u {
            red[tid] += red[tid + 4u];
        }
        workgroupBarrier();
        if lane < 2u {
            red[tid] += red[tid + 2u];
        }
        workgroupBarrier();
        if lane == 0u && col < n {
            matrix_c[r * n + col] = (red[tid] + red[tid + 1u])$ADDEND;
        }
        workgroupBarrier();
    }
}
