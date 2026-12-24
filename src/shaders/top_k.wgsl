// Select the top-k largest indices per row of `src` ([m, n] f32) into `dst`
// ([m, k] f32 exact integer indices), descending by value with deterministic
// lower-index tie-break.

struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

var<storage> src: array<f32>;
var<storage, read_write> dst: array<f32>;
var<uniform> params: Params;

var<workgroup> wg_val: array<f32, 64>;
var<workgroup> wg_idx: array<u32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wgid.x;
    let tid = lid.x;
    if row >= params.m { return; }

    var chosen: array<u32, 32>;
    let row_base = row * params.n;

    for (var r = 0u; r < params.k; r++) {
        var best_v = -3.4028234e38;
        var best_i = 0xFFFFFFFFu;
        for (var i = tid; i < params.n; i += 64u) {
            var used = false;
            for (var c = 0u; c < r; c++) {
                if chosen[c] == i {
                    used = true;
                }
            }
            if !used {
                let v = src[row_base + i];
                if best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        wg_val[tid] = best_v;
        wg_idx[tid] = best_i;
        workgroupBarrier();

        for (var stride = 32u; stride > 0u; stride >>= 1u) {
            if tid < stride {
                let ov = wg_val[tid + stride];
                let oi = wg_idx[tid + stride];
                let cv = wg_val[tid];
                let ci = wg_idx[tid];
                if oi != 0xFFFFFFFFu
                    && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))
                {
                    wg_val[tid] = ov;
                    wg_idx[tid] = oi;
                }
            }
            workgroupBarrier();
        }

        let winner = wg_idx[0];
        chosen[r] = winner;
        if tid == 0u {
            dst[row * params.k + r] = f32(winner);
        }
        workgroupBarrier();
    }
}
