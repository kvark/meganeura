// Small-batch (M in 2..=8) Q8_1-activation integer-dot matmul against GGML
// Q4_0 or Meganeura Q8 weights.
//
// Each 256-thread workgroup covers COLS=32 output columns with LANES=8 K-block
// lanes (256 K-elements per iteration). On each tile of 8 blocks, the first
// `M * LANES` threads cooperatively quantize all M activation rows into
// workgroup memory (`a_q`, `a_d8`, and `a_s8` for Q4_0), amortizing activation
// quantization across 32 output columns. Each thread then loads its weight
// block once into registers and reuses it across all M rows with scalar
// register accumulators (`acc0..acc7`, no dynamic array indexing).
//
// With `prequant_a` the rows arrive as Q8_1 records (`quantize_q8_1.wgsl`):
// each thread reads its block's record from `matrix_a`, and the quantization,
// its workgroup memory and both barriers of a tile drop out.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> matrix_a: array<$MATRIX_A_TYPE>;
var<storage> matrix_b: array<u32>;
var<storage, read_write> matrix_c: array<f32>;
$ADDEND_DECL
var<uniform> params: Params;

const LANES: u32 = 8u;
const COLS: u32 = 32u;
const MAX_M: u32 = 8u;

$SB_A_SHARED_DECL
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

$SB_BLOCK_ROW_DOT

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

    var tile = 0u;
    loop {
        if tile >= blocks { break; }
$SB_TILE_QUANT
        let blk = tile + lane;
        if col < n && blk < blocks {
            let w = load_block(col, blocks, blk);
            acc0 += block_row_dot(w, lane, blk, blocks, 0u);
            if m > 1u { acc1 += block_row_dot(w, lane, blk, blocks, 1u); }
            if m > 2u { acc2 += block_row_dot(w, lane, blk, blocks, 2u); }
            if m > 3u { acc3 += block_row_dot(w, lane, blk, blocks, 3u); }
            if m > 4u { acc4 += block_row_dot(w, lane, blk, blocks, 4u); }
            if m > 5u { acc5 += block_row_dot(w, lane, blk, blocks, 5u); }
            if m > 6u { acc6 += block_row_dot(w, lane, blk, blocks, 6u); }
            if m > 7u { acc7 += block_row_dot(w, lane, blk, blocks, 7u); }
        }
$SB_TILE_BARRIER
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
}
