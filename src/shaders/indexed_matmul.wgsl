// Indexed expert matmul (`mul_mat_id`): for each active (token, slot) `ts`
// in `0..m`, selects expert `e = ids[ts]` and multiplies `matrix_a[a_row]`
// against `matrix_b[e * n_expert .. (e + 1) * n_expert]` (rows of width `k`).
// Supports F32, F16, and every GGML/Meganeura block-quantized weight format.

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
var<storage> matrix_b: $B_STORAGE;
var<storage> ids: array<u32>;
var<storage, read_write> matrix_c: array<f32>;
var<uniform> params: Params;

var<workgroup> wg_sum: array<f32, 64>;
$WEIGHT_HELPERS
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let ts = wgid.y;
    if ts >= params.m { return; }

    let sub = lid.x / 16u;
    let lane = lid.x % 16u;
    let col = wgid.x * 4u + sub;
    let a_row = select(ts / params.num_active, ts, params.per_slot_input != 0u);
    let expert = ids[ts];
    let b_row = expert * params.n_expert + col;

    var acc = 0.0;
    if col < params.n_expert {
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
    if lane == 0u && col < params.n_expert {
        matrix_c[ts * params.n_expert + col] = wg_sum[lid.x] + wg_sum[lid.x + 1u];
    }
}
