// Small-batch (M in 2..=16) Q8_1-activation integer-dot matmul against GGML
// Q4_0 or Meganeura Q8 weights.
//
// Each 256-thread workgroup covers COLS=32 output columns with LANES=8 K-block
// lanes (256 K-elements per iteration). On each tile of 8 blocks, the first
// `M * LANES` threads cooperatively quantize all M activation rows into
// workgroup memory (`a_q`, `a_d8`, and `a_s8` for Q4_0), amortizing activation
// quantization across 32 output columns. Each thread then loads its weight
// block once into registers and reuses it across all M rows with scalar
// register accumulators (`acc0..acc7`, no dynamic array indexing).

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
const MAX_M: u32 = $MAX_Mu;

var<workgroup> a_q: array<u32, MAX_M * LANES * 8u>;
var<workgroup> a_d8: array<f32, MAX_M * LANES>;
$A_S8_DECL
var<workgroup> red: array<f32, COLS * LANES>;

$PACKED_DOT_HELPER

struct BlockW {
    dw: f32,
    w0: u32,
    w1: u32,
    w2: u32,
    w3: u32,
    w4: u32,
    w5: u32,
    w6: u32,
    w7: u32,
}

$WEIGHT_HELPERS

fn block_row_dot(w: BlockW, lane: u32, r: u32) -> f32 {
    let slot = r * LANES + lane;
    let base_q = slot * 8u;
    var sumi = $DOT_FN(w.w0, a_q[base_q + 0u]) + $DOT_FN(w.w1, a_q[base_q + 1u]);
    sumi += $DOT_FN(w.w2, a_q[base_q + 2u]) + $DOT_FN(w.w3, a_q[base_q + 3u]);
    sumi += $DOT_FN(w.w4, a_q[base_q + 4u]) + $DOT_FN(w.w5, a_q[base_q + 5u]);
    sumi += $DOT_FN(w.w6, a_q[base_q + 6u]) + $DOT_FN(w.w7, a_q[base_q + 7u]);
    return w.dw * ($SCALE_TERM);
}

fn reduce_and_store_row(tid: u32, lane: u32, col: u32, n: u32, r: u32, val: f32) {
    red[tid] = val;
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

    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    var acc4 = 0.0;
    var acc5 = 0.0;
    var acc6 = 0.0;
    var acc7 = 0.0;
$ACC_EXTRA_DECL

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
$QUANT_S8_INIT
            for (var j = 0u; j < 8u; j++) {
                var word = 0u;
                for (var b = 0u; b < 4u; b++) {
                    let q = clamp(i32(round(matrix_a[abase + j * 4u + b] * inv)), -127, 127);
$QUANT_S8_ACCUM
                    word |= (bitcast<u32>(q) & 0xFFu) << (b * 8u);
                }
                a_q[slot * 8u + j] = word;
            }
            a_d8[slot] = d8;
$QUANT_S8_STORE
        }
        workgroupBarrier();

        let blk = tile + lane;
        if col < n && blk < blocks {
            let w = load_block(col, blocks, blk);
            acc0 += block_row_dot(w, lane, 0u);
            if m > 1u { acc1 += block_row_dot(w, lane, 1u); }
            if m > 2u { acc2 += block_row_dot(w, lane, 2u); }
            if m > 3u { acc3 += block_row_dot(w, lane, 3u); }
            if m > 4u { acc4 += block_row_dot(w, lane, 4u); }
            if m > 5u { acc5 += block_row_dot(w, lane, 5u); }
            if m > 6u { acc6 += block_row_dot(w, lane, 6u); }
            if m > 7u { acc7 += block_row_dot(w, lane, 7u); }
$ACC_EXTRA_STEP
        }
        workgroupBarrier();
        tile += LANES;
    }

    reduce_and_store_row(tid, lane, col, n, 0u, acc0);
    if m > 1u { reduce_and_store_row(tid, lane, col, n, 1u, acc1); }
    if m > 2u { reduce_and_store_row(tid, lane, col, n, 2u, acc2); }
    if m > 3u { reduce_and_store_row(tid, lane, col, n, 3u, acc3); }
    if m > 4u { reduce_and_store_row(tid, lane, col, n, 4u, acc4); }
    if m > 5u { reduce_and_store_row(tid, lane, col, n, 5u, acc5); }
    if m > 6u { reduce_and_store_row(tid, lane, col, n, 6u, acc6); }
    if m > 7u { reduce_and_store_row(tid, lane, col, n, 7u, acc7); }
$ACC_EXTRA_STORE
}
