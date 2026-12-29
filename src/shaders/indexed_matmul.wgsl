// Indexed expert matmul (`mul_mat_id`): for each active (token, slot) `ts`
// in `0..m`, selects expert `e = ids[ts]` and multiplies `matrix_a[a_row]`
// against `matrix_b[e * n .. (e + 1) * n]` (rows of width `k`).
// Supports F32, F16, and every GGML/Meganeura block-quantized weight format.

struct Params {
    // Columns of the whole stack, which the Q4 decoder strides by.
    n: u32,
    slice_n: u32,
    k: u32,
    slots_per_row: u32,
}

var<storage> matrix_a: array<f32>;
var<storage> matrix_b: $B_STORAGE;
var<storage> ids: array<u32>;
var<storage, read_write> matrix_c: array<f32>;
var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;
$WEIGHT_HELPERS
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ts = wgid.y;

    let sub = lid.x / 16u;
    let lane = lid.x % 16u;
    let col = wgid.x * 4u + sub;
    let a_row = ts / params.slots_per_row;
    let expert = ids[ts];
    let b_row = expert * params.slice_n + col;

    var acc = 0.0;
    if col < params.slice_n {
        let a_base = a_row * params.k;
        for (var kk = lane; kk < params.k; kk += 16u) {
            let a = matrix_a[a_base + kk];
            $B_LOAD
            acc += a * b;
        }
    }
    wg_sum[lid.x] = acc;
    workgroupBarrier();

    if lane < 8u { wg_sum[lid.x] += wg_sum[lid.x + 8u]; }
    workgroupBarrier();
    if lane < 4u { wg_sum[lid.x] += wg_sum[lid.x + 4u]; }
    workgroupBarrier();
    if lane < 2u { wg_sum[lid.x] += wg_sum[lid.x + 2u]; }
    workgroupBarrier();
    if lane == 0u && col < params.slice_n {
        matrix_c[ts * params.slice_n + col] = wg_sum[lid.x] + wg_sum[lid.x + 1u];
    }
}
