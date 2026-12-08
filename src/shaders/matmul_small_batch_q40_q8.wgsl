// Small-batch (M in 2..=8) Q8_1-activation integer-dot matmul against GGML
// Q4_0 weights.
//
// Each 256-thread workgroup covers COLS=32 output columns with LANES=8 K-block
// lanes (256 K-elements per iteration). On each tile of 8 blocks, the first
// `M * LANES` threads cooperatively quantize all M activation rows into
// workgroup memory (`a_q`, `a_d8`, `a_s8`), amortizing activation quantization
// across 32 output columns. Then each thread loads its Q4_0 weight block once
// into registers and reuses it across all M rows via `dot_q4_q8_packed` (DP4A
// `dot4I8Packed` where supported, exact scalar expansion otherwise).
//
// Accumulators use a flat scalar `array<f32, MAX_M>` rather than
// `array<vec4<f32>, MAX_M>` to avoid dynamic vector-in-array indexing
// miscompilations observed on Naga/NVIDIA.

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
var<workgroup> a_s8: array<f32, MAX_M * LANES>;
var<workgroup> red: array<f32, COLS * LANES>;

$PACKED_DOT_HELPER

// The f16 scale at the head of the Q4_0 block starting at `byte_base`.
fn q40_scale(byte_base: u32) -> f32 {
    let lo = (matrix_b[byte_base / 4u] >> ((byte_base % 4u) * 8u)) & 0xFFu;
    let at = byte_base + 1u;
    let hi = (matrix_b[at / 4u] >> ((at % 4u) * 8u)) & 0xFFu;
    return unpack2x16float(lo | (hi << 8u)).x;
}

// Nibble word `i` of the block: bytes 2 + 4i .. 2 + 4i + 4.
// See `matmul_gemv_q40_q8.wgsl` for alignment and tail-padding invariants.
fn q40_nibbles(byte_base: u32, i: u32) -> u32 {
    let at = byte_base / 4u + i;
    let lo = matrix_b[at];
    let hi = matrix_b[at + 1u];
    return select((lo >> 16u) | (hi << 16u), hi, (byte_base & 2u) != 0u);
}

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
            var qsum = 0;
            for (var j = 0u; j < 8u; j++) {
                var word = 0u;
                for (var b = 0u; b < 4u; b++) {
                    let q = clamp(i32(round(matrix_a[abase + j * 4u + b] * inv)), -127, 127);
                    qsum += q;
                    word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
                }
                a_q[slot * 8u + j] = word;
            }
            a_d8[slot] = d8;
            a_s8[slot] = d8 * f32(qsum);
        }
        workgroupBarrier();

        let blk = tile + lane;
        if col < n && blk < blocks {
            let byte_base = (col * blocks + blk) * 18u;
            let dw = q40_scale(byte_base);
            let v0 = q40_nibbles(byte_base, 0u);
            let v1 = q40_nibbles(byte_base, 1u);
            let v2 = q40_nibbles(byte_base, 2u);
            let v3 = q40_nibbles(byte_base, 3u);
            let l0 = v0 & 0x0F0F0F0Fu;
            let h0 = (v0 >> 4u) & 0x0F0F0F0Fu;
            let l1 = v1 & 0x0F0F0F0Fu;
            let h1 = (v1 >> 4u) & 0x0F0F0F0Fu;
            let l2 = v2 & 0x0F0F0F0Fu;
            let h2 = (v2 >> 4u) & 0x0F0F0F0Fu;
            let l3 = v3 & 0x0F0F0F0Fu;
            let h3 = (v3 >> 4u) & 0x0F0F0F0Fu;
            for (var r = 0u; r < m; r++) {
                let slot = r * LANES + lane;
                let base_q = slot * 8u;
                var sumi = dot_q4_q8_packed(l0, a_q[base_q + 0u])
                    + dot_q4_q8_packed(h0, a_q[base_q + 4u]);
                sumi += dot_q4_q8_packed(l1, a_q[base_q + 1u])
                    + dot_q4_q8_packed(h1, a_q[base_q + 5u]);
                sumi += dot_q4_q8_packed(l2, a_q[base_q + 2u])
                    + dot_q4_q8_packed(h2, a_q[base_q + 6u]);
                sumi += dot_q4_q8_packed(l3, a_q[base_q + 3u])
                    + dot_q4_q8_packed(h3, a_q[base_q + 7u]);
                acc[r] += dw * (a_d8[slot] * f32(sumi) - 8.0 * a_s8[slot]);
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
