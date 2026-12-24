// Weighted reduction over active expert outputs:
// `dst[t, d] = sum_{s=0..k-1} weights[t, s] * expert_out[(t * k + s) * n + d]`.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> expert_out: array<f32>;
var<storage> weights: array<f32>;
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let linear = gid.x;
    let total = params.m * params.n;
    if linear >= total { return; }

    let t = linear / params.n;
    let d = linear - t * params.n;
    let w_base = t * params.k;
    var acc = 0.0;
    for (var s = 0u; s < params.k; s++) {
        acc += weights[w_base + s] * expert_out[(w_base + s) * params.n + d];
    }
    dst[linear] = acc;
}
