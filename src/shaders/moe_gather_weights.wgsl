// Gather expert routing weights `probs[t, ids[t, s]]` for each row `t` and
// optionally renormalize each row to sum to 1 (clamping the denominator to
// F16 normal min 2^-14 to avoid division by zero).

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> probs: array<f32>;
var<storage> ids: array<u32>;
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= params.m { return; }

    let prob_base = row * params.n;
    let out_base = row * params.k;
    var sum = 0.0;
    for (var s = 0u; s < params.k; s++) {
        let e = ids[out_base + s];
        let w = probs[prob_base + e];
        dst[out_base + s] = w;
        sum += w;
    }
    if params._pad != 0u {
        let inv = 1.0 / max(sum, 6.103515625e-5);
        for (var s = 0u; s < params.k; s++) {
            dst[out_base + s] *= inv;
        }
    }
}
